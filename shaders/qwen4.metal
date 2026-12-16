// One SIMD group per logical row. Offsets are in 32-bit words. The first
// shard is larger than 4 GiB, so never convert its offsets to uint bytes.
struct Batch { uint pos, count, snapshot; };
#define OP(name) kernel void name(device const float *w [[buffer(0)]], \
    device float *a [[buffer(1)]], constant uint *p [[buffer(2)]], \
    constant Batch &b [[buffer(3)]], uint2 group [[thread_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]])
#define PROJECTION(name) kernel void name(device const float *w [[buffer(0)]], \
    device float *a [[buffer(1)]], constant uint *p [[buffer(2)]], \
    uint2 group [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]])
#define row (group.x/32)
#define t group.y
#define idx (row*32+lane)
#define W(n) (w+ulong(p[n]))
inline float sigmoid(float x) { return 1/(1+exp(-x)); }
inline float silu(float x) { return x*sigmoid(x); }
constant float eps = 1e-6f;

// ---------------------------------------------------------------------------
// Weights use the CPU decoder's layout, packed once in place at load:
//   Q4_K, Q5_K, Q8_0: four consecutive rows share a panel per block. Bytes
//     interleave in four-byte groups (row u at offset 4u); Q5_K stores each
//     run of eight five-bit values in five byte planes.
//   F32, BF16: complete groups of four rows interleave 16-byte chunks.
//   IQ1_S, IQ1_M: each block keeps its size; scales and grid indices are
//     re-packed into dense bit fields.
//   IQ2_XXS, IQ2_XS: unchanged.
// rd<F>(w, r, i, cols, rows, v) expands weights 16i..16i+15 of row r, where
// rows counts all rows of the tensor (experts included). Each reader
// reproduces ggml's dequantize_* arithmetic for the original block.
// ---------------------------------------------------------------------------
enum { F_Q4_K, F_Q5_K, F_Q8_0, F_F32, F_BF16, F_IQ1_S, F_IQ1_M, F_IQ2_XXS, F_IQ2_XS };

// Address of float4 c of row r in an interleaved F32 matrix.
inline device const float4 *f32_at(device const float *w, uint r, uint c, uint cols, uint rows) {
    if(r>=(rows&~3u)) return (device const float4 *)(w+ulong(r)*cols)+c;
    return (device const float4 *)(w+ulong(r/4)*4*cols)+4*c+r%4;
}
// Address of the eight bf16 values of 16-byte chunk c of row r.
inline device const ushort *bf16_at(device const float *w, uint r, uint c, uint cols, uint rows) {
    device const ushort *b=(device const ushort *)w;
    if(r>=(rows&~3u)) return b+ulong(r)*cols+8*c;
    return b+ulong(r/4)*4*cols+32*c+8*(r%4);
}

// Six-bit scale and minimum of sub-block sub, row u of a K-quant panel.
inline uchar2 k_scale_min(device const uchar *pn, ushort sub, ushort u) {
    if(sub<4) return uchar2(pn[16+4*sub+u]&63, pn[32+4*sub+u]&63);
    ushort s=sub-4;
    uchar e=pn[48+4*s+u];
    return uchar2((e&0xF)|((pn[16+4*s+u]&0xC0)>>2), (e>>4)|((pn[32+4*s+u]&0xC0)>>2));
}

// Five-bit fields from two adjacent Q5_K planes, four byte lanes at a
// time: pair lanes 0,2 and 1,3 as 16-bit halves of a word, shift once,
// and turn each field into an exact half by OR-ing it into 1024's mantissa.
inline void q5_fields(uint lo, uint hi, ushort shift, thread half4 &f0, thread half4 &f1) {
    uint e02=(lo&0x00FF00FFu)|((hi&0x00FF00FFu)<<8), e13=((lo>>8)&0x00FF00FFu)|(hi&0xFF00FF00u);
    e02>>=shift; e13>>=shift;
    half2 a=as_type<half2>((e02&0x001F001Fu)|0x64006400u)-half2(1024);
    half2 b=as_type<half2>((e13&0x001F001Fu)|0x64006400u)-half2(1024);
    half2 c=as_type<half2>(((e02>>5)&0x001F001Fu)|0x64006400u)-half2(1024);
    half2 d=as_type<half2>(((e13>>5)&0x001F001Fu)|0x64006400u)-half2(1024);
    f0=half4(a.x,b.x,a.y,b.y);
    f1=half4(c.x,d.x,c.y,d.y);
}

// Byte j of the original 12-byte scale array for panel row u.
inline uchar k_scale_byte(device const uchar *pn, ushort j, ushort u) { return pn[16+16*(j/4)+4*(j%4)+u]; }

// Eleven- or twelve-bit field at bit position pos of a byte array.
inline uint bits_at(device const uchar *b, uint pos, uint width) {
    device const uchar *q=b+pos/8;
    uint v=uint(q[0])|(uint(q[1])<<8);
    if(pos%8+width>16) v|=uint(q[2])<<16;
    return (v>>(pos%8))&((1u<<width)-1);
}

template<int F>
inline void rd(device const float *w, uint r, uint i, uint cols, uint rows, thread float4x4 &v) {
    if(F==F_F32) {
        for(ushort j=0;j<4;j++) v[j]=*f32_at(w,r,4*i+j,cols,rows);
    } else if(F==F_BF16) {
        for(ushort h=0;h<2;h++) {
            device const ushort *q=bf16_at(w,r,2*i+h,cols,rows);
            for(ushort j=0;j<8;j++) v[2*h+j/4][j%4]=as_type<float>(uint(q[j])<<16);
        }
    } else if(F==F_Q8_0) {
        uint nb=cols/32, b=i/2, il=i%2, u=r%4;
        device const uchar *pn=(device const uchar *)w+(ulong(r/4)*nb+b)*136;
        float d=*(device const half *)(pn+2*u);
        for(ushort j=0;j<4;j++) v[j]=float4(*(device const char4 *)(pn+8+16*(4*il+j)+4*u))*d;
    } else if(F==F_Q4_K || F==F_Q5_K) {
        constexpr uint size=F==F_Q4_K ? 576 : 704;
        uint nb=cols/256, b=i/16, u=r%4;
        ushort il=i%16, c=il/4, sub=(il/4)*2+(il&3)/2;
        device const uchar *pn=(device const uchar *)w+(ulong(r/4)*nb+b)*size;
        uchar2 sm=k_scale_min(pn,sub,u);
        half dh=*(device const half *)(pn+2*u), mh=*(device const half *)(pn+8+2*u);
        if(F==F_Q4_K) {
            const float d=(il&3)<2 ? float(dh) : float(dh)/16.f;
            const float dl=d*sm[0], ml=float(mh)*sm[1];
            const ushort mask=(il&3)<2 ? 0x0F : 0xF0;
            for(ushort j=0;j<4;j++) {
                uchar4 q=*(device const uchar4 *)(pn+64+128*c+16*(4*(il&1)+j)+4*u);
                for(ushort k=0;k<4;k++) v[j][k]=dl*(q[k]&mask)-ml;
            }
        } else {
            const float d=(il&3)<2 ? float(dh) : float(dh)/16.f;
            const float dl=d*sm[0], ml=float(mh)*sm[1];
            // Values 4*(il&1)..+3 of each byte lane sit in bits 20*(il&1)
            // ..+19 of its 40-bit word: fields 0,1 and 2,3 in plane pairs.
            ushort h=(il>>1)&1, first=(il&1) ? 2 : 0;
            uint plane[3];
            for(ushort k=0;k<3;k++) {
                ushort q=first+k;
                plane[k]=*(device const uint *)(pn+(q<4 ? 64+128*c+16*(4*h+q) : 576+16*(2*c+h))+4*u);
            }
            half4 f[4];
            q5_fields(plane[0],plane[1],(il&1) ? 4 : 0,f[0],f[1]);
            q5_fields(plane[1],plane[2],(il&1) ? 6 : 2,f[2],f[3]);
            const float scale=(il&3)<2 ? 1.f : 16.f;
            for(ushort e=0;e<4;e++) v[e]=dl*(float4(f[e])*scale)-ml;
        }
    } else if(F==F_IQ1_S) {
        uint nb=cols/256;
        device const uchar *b=(device const uchar *)w+(ulong(r)*nb+i/16)*sizeof(block_iq1_s);
        ushort il16=i%16, g=il16/2, il=il16%2;
        uchar nib=(b[2+g%4]>>(4*(g/4)))&15;
        const float d=*(device const half *)b;
        const float dl=d*(2*(nib&7)+1);
        const float ml=dl*((nib&8) ? -1-IQ1S_DELTA : -1+IQ1S_DELTA);
        device const uchar *pair=b+6+11*(g/2);
        uint base=44*(g%2)+11*2*il;
        constant uint8_t *grid1=(constant uint8_t *)(iq1s_grid_gpu+bits_at(pair,base,11));
        constant uint8_t *grid2=(constant uint8_t *)(iq1s_grid_gpu+bits_at(pair,base+11,11));
        for(ushort k=0;k<4;k++) {
            v[0][k]=dl*(grid1[k]&0xf)+ml; v[1][k]=dl*(grid1[k]>>4)+ml;
            v[2][k]=dl*(grid2[k]&0xf)+ml; v[3][k]=dl*(grid2[k]>>4)+ml;
        }
    } else if(F==F_IQ1_M) {
        uint nb=cols/256;
        device const uchar *b=(device const uchar *)w+(ulong(r)*nb+i/16)*sizeof(block_iq1_m);
        ushort il16=i%16, g=il16/2, il=il16%2;
        const float d=*(device const half *)b;
        const float dl=d*(2*bits_at(b+2,6*g+3*il,3)+1);
        uint c1=bits_at(b+8+6*g,24*il,12), c2=bits_at(b+8+6*g,24*il+12,12);
        const float ml1=dl*((c1&0x800) ? -1-IQ1M_DELTA : -1+IQ1M_DELTA);
        const float ml2=dl*((c2&0x800) ? -1-IQ1M_DELTA : -1+IQ1M_DELTA);
        constant uint8_t *grid1=(constant uint8_t *)(iq1s_grid_gpu+(c1&0x7ff));
        constant uint8_t *grid2=(constant uint8_t *)(iq1s_grid_gpu+(c2&0x7ff));
        for(ushort k=0;k<4;k++) {
            v[0][k]=dl*(grid1[k]&0xf)+ml1; v[1][k]=dl*(grid1[k]>>4)+ml1;
            v[2][k]=dl*(grid2[k]&0xf)+ml2; v[3][k]=dl*(grid2[k]>>4)+ml2;
        }
    } else if(F==F_IQ2_XXS) {
        dequantize_iq2_xxs((device const block_iq2_xxs *)w+ulong(r)*(cols/256)+i/16,short(i%16),v);
    } else {
        dequantize_iq2_xs((device const block_iq2_xs *)w+ulong(r)*(cols/256)+i/16,short(i%16),v);
    }
}

// A lane expands only 16 weights at a time. Routed gate/up use a shared
// input. Down uses one input per selected expert.
#define MATRIX(name, F) \
PROJECTION(name) { \
    uint r0=group.x/32; if(r0>=p[4]*p[5]) return; \
    uint cols=p[3], rows=p[4], slot=r0/rows, stride=p[5]; \
    uint expert=stride==1 ? 0 : uint(a[p[6]+8*t+slot]); \
    uint r=expert*rows+r0%rows; \
    device const float4 *x=(device const float4 *)(a+p[1]+(t*p[7]+slot*(p[7]>1))*cols); \
    float sum=0; \
    for (uint i=lane; i<cols/16; i+=32) { \
        float4x4 v; \
        rd<F>(W(0),r,i,cols,stride==1 ? rows : rows*256,v); \
        for (uint j=0;j<4;j++) sum+=dot(v[j],x[i*4+j]); \
    } \
    sum=simd_sum(sum); \
    if (!lane) a[p[2]+t*rows*stride+r0]=sum; \
}
// Reuse a dequantized tile across four adjacent prompt rows. The
// per-token accumulation order is the same as in the scalar kernel.
// A partial final panel repeats the last input and stores only live rows.
#define PROMPT(name, F, width, acc) \
PROJECTION(name) { \
    uint r0=group.x/32; if(r0>=p[4]) return; \
    uint cols=p[3], rows=p[4]; \
    device const float4 *x=(device const float4 *)(a+p[1]+t*width*cols); \
    uint valid=min(uint(width),p[5]-t*width); \
    acc sum=0; \
    for(uint i=lane;i<cols/16;i+=32) { \
        float4x4 v; \
        rd<F>(W(0),r0,i,cols,rows,v); \
        for(uint k=0;k<width;k++) for(uint j=0;j<4;j++) sum[k]+=dot(v[j],x[min(k,valid-1)*(cols/4)+i*4+j]); \
    } \
    sum=simd_sum(sum); \
    if(!lane) for(uint k=0;k<valid;k++) a[p[2]+(t*width+k)*rows+r0]=sum[k]; \
}
PROMPT(mm_q4_k, F_Q4_K, 4, float4)
PROMPT(mm_pair_q4_k, F_Q4_K, 2, float2)
PROMPT(mm_q5_k, F_Q5_K, 4, float4)
PROMPT(mm_pair_q5_k, F_Q5_K, 2, float2)
PROMPT(mm_q8_0, F_Q8_0, 4, float4)
PROMPT(mm_pair_q8_0, F_Q8_0, 2, float2)
PROMPT(mm_f32, F_F32, 4, float4)
PROMPT(mm_pair_f32, F_F32, 2, float2)

// Reuse four tokens across a pair of router rows. Preserve the dot and
// reduction order of mm_f32 so that close expert scores keep their rank.
PROJECTION(mm_router) {
    float sums[4][2]={};
    device const float4 *x=(device const float4 *)(a+p[1])+t*4*512;
    for(ushort k=lane*4;k<512;k+=128) {
        for(ushort j=0;j<4;j++) {
            float4 weights[2]={*f32_at(W(0),row*2,k+j,2048,256),*f32_at(W(0),row*2+1,k+j,2048,256)};
            for(ushort n=0;n<4;n++) {
                float4 v=x[512*n+k+j];
                for(ushort m=0;m<2;m++) sums[n][m]+=dot(weights[m],v);
            }
        }
    }
    for(ushort n=0;n<4;n++) for(ushort m=0;m<2;m++) {
        float s=simd_sum(sums[n][m]);
        if(!lane) a[p[2]+(t*4+n)*256+row*2+m]=s;
    }
}
MATRIX(mv_q4_k, F_Q4_K)
MATRIX(mv_q5_k, F_Q5_K)
MATRIX(mv_q8_0, F_Q8_0)
MATRIX(mv_iq1_s, F_IQ1_S)
MATRIX(mv_iq1_m, F_IQ1_M)
MATRIX(mv_iq2_xxs, F_IQ2_XXS)
MATRIX(mv_iq2_xs, F_IQ2_XS)
MATRIX(mv_f32, F_F32)
MATRIX(mv_bf16, F_BF16)
PROMPT(mm_bf16, F_BF16, 4, float4)
PROMPT(mm_pair_bf16, F_BF16, 2, float2)

OP(embedding) {

    device const block_iq4_nl *src=(device const block_iq4_nl *)(a+p[0])+t*64;
    for (uint i=lane;i<128;i+=32) {
        float4x4 v;
        dequantize_iq4_nl(src+i/2,i%2,v);
        device float4 *dst=(device float4 *)(a+p[1]+t*p[2]+row*2048+i*16);
        for(uint j=0;j<4;j++) dst[j]=v[j];
    }
}

// Reduce one 2048-channel stream across eight SIMD groups. Each lane
// owns two vectors and keeps them alive across the RMS reduction.
kernel void rms(device const float *w [[buffer(0)]], device float *a [[buffer(1)]],
    constant uint *p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]],
    ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]],
    ushort wave [[simdgroup_index_in_threadgroup]]) {
    uint i=(t*p[3]+group.x)*2048+tid*4;
    device float4 *x=(device float4 *)(a+p[0]+i);
    device const float4 *scale=(device const float4 *)(W(1)+group.x*2048+tid*4);
    device float4 *y=(device float4 *)(a+p[2]+i);
    float4 u=x[0], v=x[256];
    float sum=simd_sum(dot(u,u)+dot(v,v));
    threadgroup float partial[8];
    if(!lane) partial[wave]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float inv=rsqrt(simd_sum(lane<8?partial[lane]:0.f)/2048+eps);
    y[0]=u*inv*scale[0];
    y[256]=v*inv*scale[256];
}

OP(norm) {
    uint n=p[3], offset=(t*p[4]+row)*n;
    device float *x=a+p[0]+offset;
    float s=0;
    for(uint i=lane;i<n;i+=32) s+=x[i]*x[i];
    float inv=rsqrt(simd_sum(s)/n+eps);
    for(uint i=lane;i<n;i+=32) {
        float v=x[i]*inv*W(1)[row*p[5]+i];
        if(p[6]) v*=sigmoid(a[p[6]+t*12288+8192+row*128+i]);
        a[p[2]+offset+i]=v;
    }
}

OP(low_rank) { a[p[1]+256*t+idx]=silu(a[p[0]+p[2]*t+idx]*0.25f); }
// The 256-wide mixer has only half a SIMD group of work per output.
// Each half computes two gates and contributes two residual streams.
OP(mix_q4) {
    uint stream=lane/16;
    device const float4 *x=(device const float4 *)(a+p[1]+t*256)+(lane%16)*4;
    float result=0;
    for(ushort k=0;k<2;k++) {
        float4x4 tile;
        rd<F_Q4_K>(W(0),row+2048*(stream+2*k),lane%16,256,8192,tile);
        float v=0;
        for(ushort j=0;j<4;j++) v+=dot(x[j],tile[j]);
        for(ushort j=8;j;j>>=1) v+=simd_shuffle_xor(v,j);
        result+=a[p[2]+t*8192+row+2048*(stream+2*k)]*sigmoid(v);
    }
    result+=simd_shuffle_xor(result,16);
    if(!lane) a[p[3]+t*2048+row]=result*0.25f;
}
OP(mix_streams) {
    float sum=0;
    for(uint j=0;j<4;j++) {
        uint i=t*8192+j*2048+idx;
        sum+=a[p[0]+i]*sigmoid(a[p[1]+i]);
    }
    a[p[2]+t*2048+idx]=sum*0.25f;
}
OP(combine) {
    float gate=2*sigmoid(a[p[2]+260*t+256+idx/2048]*0.25f);
    a[p[0]+8192*t+idx]+=gate*a[p[1]+2048*t+idx%2048];
}
OP(route) {
    if(!t && !lane && p[3]) a[p[3]]=0;
    device float *scores=a+p[0]+256*t;
    float peak=0, denom=0;
    for (uint k=0;k<8;k++) {
        float best=-INFINITY;
        uint id=0;
        for(uint i=lane;i<256;i+=32) if(scores[i]>best) { best=scores[i]; id=i; }
        float mx=simd_max(best);
        uint win=simd_min(best==mx?id:~0u);
        if((win%32)==lane) scores[win]=-INFINITY;
        if(k==0) peak=mx;
        float prob=exp(mx-peak);
        denom+=prob;
        if(!lane) { a[p[1]+8*t+k]=win; a[p[2]+8*t+k]=prob; }
    }
    if(!lane) for(uint k=0;k<8;k++) a[p[2]+8*t+k]/=denom;
}
OP(swiglu) {
    uint i=t*p[2]+idx;
    a[p[0]+i]=silu(a[p[0]+i])*a[p[1]+i];
}
OP(experts) {
    float sum=0;
    for(uint i=0;i<8;i++) sum+=a[p[0]+(t*8+i)*2048+idx]*a[p[1]+t*8+i];
    a[p[2]+t*2048+idx]=sum+sigmoid(a[p[3]+t])*a[p[2]+t*2048+idx];
}

OP(ple_gate) {
    uint off=t*8192+row*2048;
    float s=0;
    for(uint i=lane;i<2048;i+=32) s+=a[p[0]+off+i]*a[p[1]+off+i];
    s=simd_sum(s)*rsqrt(2048.f);
    float gate=sigmoid(sign(s)*sqrt(max(abs(s),eps)));
    for(uint i=lane;i<2048;i+=32) a[p[0]+off+i]=gate*a[p[2]+2048*t+i];
}
OP(ple_conv) {
    device const half *filter=(device const half *)W(3)+idx*4;
    device float *hist=a+p[4]+idx*9;
    for(uint j=0;j<b.count;j++) {
        uint i=j*8192+idx;
        float x=a[p[2]+i];
        float v=hist[0]*filter[0]+hist[3]*filter[1]+hist[6]*filter[2]+x*filter[3];
        a[p[0]+i]+=a[p[1]+i]+silu(v);
        for(uint k=0;k<8;k++) hist[k]=hist[k+1];
        hist[8]=x;
        if(b.snapshot && j==0) for(uint k=0;k<9;k++) hist[p[5]+k]=hist[k];
    }
}
OP(conv) {
    device float *hist=a+p[2]+idx*3;
    float4 filter=*(device const float4 *)(W(1)+idx*4);
    float3 prev=float3(hist[0],hist[1],hist[2]);
    for(uint j=0;j<b.count;j++) {
        float x=a[p[0]+j*12288+idx];
        a[p[3]+j*8192+idx]=silu(dot(filter,float4(prev,x)));
        prev=float3(prev.yz,x);
        if(b.snapshot && j==0) for(uint k=0;k<3;k++) hist[p[4]+k]=prev[k];
    }
    for(uint k=0;k<3;k++) hist[k]=prev[k];
}

OP(delta_prepare) {
    device float4 *qk=(device float4 *)(a+p[0]+8192*t+row*128)+lane;
    float4 v=*qk;
    float inv=rsqrt(simd_sum(dot(v,v))+eps);
    *qk=v*(row<16 ? inv*rsqrt(128.f) : inv);
    if(!lane) {
        device float *coef=a+p[1]+64*t+row;
        float alpha=coef[32]+W(2)[row];
        coef[0]=sigmoid(coef[0]);
        coef[32]=exp(W(3)[row]*(max(alpha,0.f)+log(1+exp(-abs(alpha)))));
    }
}
// Keep one value channel's entire column in registers across the chunk.
OP(delta_net) {
    device float4 *state=(device float4 *)(a+p[2]+128*row)+lane;
    float4 s=*state;
    uint h=row/128;
    for(uint j=0;j<b.count;j++) {
        device float *base=a+p[0]+8192*j;
        device float4 *qk=(device float4 *)(base+(h%16)*128)+lane;
        float4 q=qk[0], k=qk[512];
        float beta=a[p[1]+64*j+h];
        s*=a[p[1]+64*j+32+h];
        s+=k*((base[4096+row]-simd_sum(dot(s,k)))*beta);
        float outval=simd_sum(dot(s,q));
        if(!lane) a[p[3]+4096*j+row]=outval;
        if(b.snapshot && j==0) state[p[4]/4]=s;
    }
    *state=s;
}

// Four adjacent value channels share the same query, key and coefficients.
// Fetch two positions together, then advance each state in sequence.
OP(delta_prompt) {
    uint r=row*4, h=r/128;
    device float4 *state=(device float4 *)(a+p[2]+128*r)+lane;
    float4 s[4];
    for(ushort m=0;m<4;m++) s[m]=state[m*32];
    for(uint j=0;j<b.count;j+=2) {
        float4 q[2],k[2],v[2];
        float decay[2],beta[2];
        for(ushort u=0;u<2;u++) {
            device float *base=a+p[0]+8192*(j+u);
            device float4 *qk=(device float4 *)(base+(h%16)*128)+lane;
            q[u]=qk[0];
            k[u]=qk[512];
            v[u]=*(device float4 *)(base+4096+r);
            beta[u]=a[p[1]+64*(j+u)+h];
            decay[u]=a[p[1]+64*(j+u)+32+h];
        }
        for(ushort u=0;u<2;u++) for(ushort m=0;m<4;m++) {
            s[m]*=decay[u];
            s[m]+=k[u]*((v[u][m]-simd_sum(dot(s[m],k[u])))*beta[u]);
            float result=simd_sum(dot(s[m],q[u]));
            if(!lane) a[p[3]+4096*(j+u)+r+m]=result;
        }
    }
    for(ushort m=0;m<4;m++) state[m*32]=s[m];
}

inline float rotate(float x, float other, uint i, uint pos) {
    if(i>=64) return x;
    float theta=float(pos)*pow(10000000.f,-float(i%32)/32.f);
    return x*cos(theta)+(i<32?-other:other)*sin(theta);
}

OP(rope) {
    uint dim=p[3], off=(t*p[4]+row);
    device float *x=a+p[0]+off*p[5];
    float s=0;
    for(uint i=lane;i<dim;i+=32) s+=x[i]*x[i];
    float inv=rsqrt(simd_sum(s)/dim+eps);
    for(uint i=lane;i<dim;i+=32) {
        uint j=i^32;
        a[p[2]+off*dim+i]=rotate(x[i]*W(1)[i],x[j]*W(1)[j],i,b.pos+t)*inv;
    }
}

// One packed Q8_0 block for every 32 channels. K and V are interleaved
// by position so rejected rows can simply be overwritten on the next step.
OP(cache_kv) {
    device block_q8_0 *cache=(device block_q8_0 *)(a+p[2])+(b.pos+t)*32+row;
    float x=a[p[row/16]+512*t+idx%512];
    float d=simd_max(abs(x))/127;
    if(!lane) cache->d=half(d);
    cache->qs[lane]=d==0?0:char(clamp(rint(x/d),-127.f,127.f));
}

OP(pool_keys) {
    device float *hist=a+p[2];
    device half *keys=(device half *)(a+p[3]);
    float4 sum;
    for(uint j=0;j<b.count;j++) {
        uint pos=b.pos+j;
        for(uint k=0;k<4;k++) {
            uint i=32*k+lane;
            hist[(pos%4)*128+i]=a[p[0]+j*128+i];
            if(b.snapshot && j==0) {
                for(uint r=0;r<4;r++) hist[p[4]+r*128+i]=hist[r*128+i];
            }
            if(pos%4==3) sum[k]=(hist[i]+hist[128+i]+hist[256+i]+hist[384+i])*0.25f;
        }
        if(pos%4!=3) continue;
        float inv=rsqrt(simd_sum(dot(sum,sum))/128+eps);
        for(uint k=0;k<4;k++) sum[k]*=inv*W(1)[32*k+lane];
        for(uint k=0;k<4;k++) keys[(pos/4)*128+32*k+lane]=rotate(sum[k],sum[k^1],32*k+lane,pos-3);
    }
}

OP(pool_scores) {
    if(row>=(b.pos+t+1)/4) return;
    device half4 *keys=(device half4 *)(a+p[1]);
    float4 k=float4(keys[row*32+lane]);
    float s=0;
    for(uint h=0;h<4;h++) {
        device float4 *q=(device float4 *)(a+p[0]+512*t+128*h);
        s+=max(0.f,simd_sum(dot(k,q[lane])));
    }
    if(!lane) a[p[2]+p[3]*t+row]=s;
}

// Nonnegative floats sort in bit order. Select the kth score and prefer
// earlier pools on ties. The last, incomplete pool always stays visible.
kernel void select_pools(device float *a [[buffer(1)]], constant uint *p [[buffer(2)]],
    constant Batch &b [[buffer(3)]], uint2 group [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]],
    uint wave [[simdgroup_index_in_threadgroup]]) {
    uint n=(b.pos+t+1)/4;
    device uint *out=(device uint *)(a+p[1])+513*t;
    if(n<=512) {
        for(uint j=tid;j<=n;j+=512) out[j]=j;
        return;
    }
    device uint *scores=(device uint *)(a+p[0])+p[2]*t;
    // Bias valid scores by one so that padding sorts below a real zero.
    // The cutoff is the 512th largest biased score.
    uint cutoff=0;
    if(n<=16384) {
        uint local[32];
        for(uint j=0;j<32;j++) {
            uint i=tid+j*512;
            local[j]=i<n ? scores[i]+1 : 0;
        }
        threadgroup uint counts[16];
        for(int bit=30;bit>=0;bit--) {
            uint test=cutoff|(1u<<bit), count=0;
            for(uint j=0;j<32;j++) count+=uint(local[j]>=test);
            count=simd_sum(count);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(!lane) counts[wave]=count;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(simd_sum(lane<16 ? counts[lane] : 0u)>=512) cutoff=test;
        }
    } else {
        // Contexts beyond 64K: the same cutoff from four 8-bit radix
        // histograms, each pass reading only scores that match the prefix.
        threadgroup atomic_uint hist[256];
        threadgroup uint chosen[2];
        uint prefix=0, mask=0, rank=512;
        for(int shift=24;shift>=0;shift-=8) {
            if(tid<256) atomic_store_explicit(&hist[tid],0u,memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for(uint j=tid;j<n;j+=512) {
                uint v=scores[j]+1;
                if((v&mask)==prefix) atomic_fetch_add_explicit(&hist[(v>>shift)&255],1u,memory_order_relaxed);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if(!tid) {
                uint bin=255;
                while(rank>atomic_load_explicit(&hist[bin],memory_order_relaxed))
                    rank-=atomic_load_explicit(&hist[bin--],memory_order_relaxed);
                chosen[0]=bin; chosen[1]=rank;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            prefix|=chosen[0]<<shift; mask|=255u<<shift; rank=chosen[1];
        }
        cutoff=prefix;
    }
    if(wave) return;
    uint filled=0;
    for(uint pass=0;pass<2;pass++) {
        for(uint base=0;base<n && filled<512;base+=32) {
            uint j=base+lane;
            uint hit=j<n && (pass==0?scores[j]>cutoff-1:scores[j]==cutoff-1);
            uint r=filled+simd_prefix_exclusive_sum(hit);
            if(hit && r<512) out[r]=j;
            filled+=simd_sum(hit);
        }
    }
    if(!lane) out[512]=n;
}

inline uint visible(uint len) { return min(len/4,512u)*4+len%4; }
inline uint attend_pos(device uint *selected,uint i) { return selected[i/4]*4+i%4; }

// On Apple GPUs, each lane owns two adjacent columns of an 8x8
// fragment. Use the same coordinates as ggml's mul_mv_mma kernels.
inline ushort frag_m(ushort l) { return ((l/4)&4)+((l/2)%4); }
inline ushort frag_n(ushort l) { return ((l/4)&2)*2+(l%2)*2; }
// Score 16 prompt positions against 16 pools. Keep each query head's
// ReLU separate. Only the final sum reaches the selection workspace.
OP(pool_matrix) {
    uint first=row*16;
    if(first>=b.pos/4+(t+1)*4) return;
    uint outkey=first+frag_n(lane);
    device half *keys=(device half *)(a+p[1]);
    float2 scores[4]={};
    for(ushort h=0;h<4;h++) {
        simdgroup_float8x8 sums[4];
        for(ushort j=0;j<4;j++) sums[j]=make_filled_simdgroup_matrix<float,8>(0.f);
        for(ushort k=0;k<128;k+=8) {
            simdgroup_float8x8 qs[2],ks[2];
            for(ushort j=0;j<2;j++) {
                simdgroup_load(qs[j],a+p[0]+(16*t+8*j)*512+h*128+k,512);
                for(ushort f=0;f<2;f++) {
                    uint id=min(outkey+8*j+f,p[3]-1);
                    ks[j].thread_elements()[f]=float(keys[id*128+k+frag_m(lane)]);
                }
            }
            for(ushort j=0;j<4;j++) simdgroup_multiply_accumulate(sums[j],qs[j/2],ks[j%2],sums[j]);
        }
        for(ushort j=0;j<4;j++) for(ushort f=0;f<2;f++)
            scores[j][f]+=max(0.f,sums[j].thread_elements()[f]);
    }
    for(ushort j=0;j<4;j++) for(ushort f=0;f<2;f++) {
        uint id=outkey+(j%2)*8+f;
        if(id<p[3]) a[p[2]+(t*16+(j/2)*8+frag_m(lane))*p[3]+id]=scores[j][f];
    }
}

OP(qk) {
    uint h=row%2, j=(row/2)*8, len=visible(b.pos+t+1);
    if(j>=len) return;
    uint pos=attend_pos((device uint *)(a+p[1])+t*513,min(j+frag_m(lane),len-1));
    device block_q8_0 *k=(device block_q8_0 *)(a+p[2])+pos*32+h*8;
    device float *q=a+p[0]+t*4096+h*2048;
    simdgroup_float8x8 sum=make_filled_simdgroup_matrix<float,8>(0.f);
    for(ushort i=0;i<8;i++) {
        float d=k[i].d;
        for(ushort u=0;u<4;u++) {
            simdgroup_float8x8 key, query;
            for(ushort f=0;f<2;f++) key.thread_elements()[f]=d*k[i].qs[u*8+frag_n(lane)+f];
            simdgroup_load(query,q+32*i+8*u,256,0,true);
            simdgroup_multiply_accumulate(sum,key,query,sum);
        }
    }
    for(ushort f=0;f<2;f++) sum.thread_elements()[f]*=0.0625f;
    simdgroup_store(sum,a+p[3]+(16*t+h*8)*2056+j,2056,0,true);
}
OP(softmax) {
    uint len=visible(b.pos+t+1);
    device float *v=a+p[0]+(16*t+row)*2056;
    if(len+lane<((len+7)&~7u)) v[len+lane]=0;
    float mx=-INFINITY;
    for(uint i=lane;i<len;i+=32) mx=max(mx,v[i]);
    mx=simd_max(mx);
    float sum=0;
    for(uint i=lane;i<len;i+=32) { float x=exp(v[i]-mx); sum+=x; v[i]=x; }
    sum=simd_sum(sum);
    for(uint i=lane;i<len;i+=32) v[i]/=sum;
}
OP(attend) {
    uint part=row/16, h=(row%16)/8, len=visible(b.pos+t+1);
    device block_q8_0 *v=(device block_q8_0 *)(a+p[2])+16+h*8+row%8;
    simdgroup_float8x8 sums[4];
    for(ushort u=0;u<4;u++) sums[u]=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint j=part*8;j<len;j+=8*p[4]) {
        uint pos=attend_pos((device uint *)(a+p[1])+t*513,min(j+frag_m(lane),len-1));
        simdgroup_float8x8 prob;
        simdgroup_load(prob,a+p[0]+(16*t+h*8)*2056+j,2056);
        float d=v[pos*32].d;
        for(ushort u=0;u<4;u++) {
            simdgroup_float8x8 val;
            for(ushort f=0;f<2;f++) val.thread_elements()[f]=d*v[pos*32].qs[u*8+frag_n(lane)+f];
            simdgroup_multiply_accumulate(sums[u],prob,val,sums[u]);
        }
    }
    for(ushort u=0;u<4;u++) simdgroup_store(sums[u],a+p[3]+(t*p[4]+part)*4096+h*2048+(row%8)*32+u*8,256);
}

OP(attention_gate) {
    float sum=0;
    for(uint part=0;part<p[3];part++) sum+=a[p[0]+(t*p[3]+part)*4096+idx];
    a[p[2]+t*4096+idx]=sum*sigmoid(a[p[1]+t*8192+(idx/256)*512+256+idx%256]);
}
OP(join_mtp) {
    uint k=idx%4096;
    a[p[2]+t*16384+idx]=k<2048?a[p[0]+t*2048+k]:a[p[1]+t*8192+(idx/4096)*2048+k-2048];
}

// One SIMD group per expert. Slots are in token order and padded to
// 32 entries. Gate, up and down reuse the same segments.
OP(plan_experts) {
    device uint *plan=(device uint *)(a+p[1]);
    device atomic_uint *cursor=(device atomic_uint *)plan;
    uint count=0;
    for(uint j=lane;j<b.count*8;j+=32) count+=uint(a[p[0]+j]==row);
    count=simd_sum(count);
    if(!count) return;
    uint start=0;
    if(!lane) start=atomic_fetch_add_explicit(cursor,(count+31)/32,memory_order_relaxed);
    start=simd_broadcast_first(start);
    device uint *dst=plan+1+start*32;
    uint found=0;
    for(uint j=0;j<b.count*8 && found<count;j+=32) {
        uint hit=j+lane<b.count*8 && uint(a[p[0]+j+lane])==row;
        uint slot=found+simd_prefix_exclusive_sum(hit);
        if(hit) dst[slot]=j+lane;
        found+=simd_sum(hit);
    }
    if(lane<((-count)&31)) dst[count+lane]=~0u;
}

// Each threadgroup owns one expert segment (or one contiguous dense
// panel) and 64 output rows. Only the current K slice lives in SRAM.
#undef row
#define row group.x


template <ushort tokens, bool routed, int F>
inline void project_tile(device const float *weights, device float *a, constant uint *p,
                         uint2 group, ushort tid, ushort wave, device const uint *slots,
                         threadgroup half *scratch) {
    // Dense groups split both axes. Expert groups split only the output
    // rows so every SIMD group can use the whole list of routed tokens.
    constexpr ushort m=routed ? 2 : 4, n=tokens/(routed ? 8 : 16);
    // A 24-job segment stages the same rows as a 32-job segment, but
    // skips the fourth panel of matrix products.
    constexpr ushort staged=tokens==24 ? 32 : tokens;
    constexpr ushort reads=staged/8, stride=40;
    ushort first_r=routed ? wave*16 : (wave%2)*32;
    ushort first_t=routed ? 0 : (wave/2)*(tokens/2);
    uint cols=p[3], rows=p[4], r0=row*64;
    uint expert=routed ? uint(a[p[5]+slots[0]]) : 0;
    uint input=tid/(128/staged);
    uint slot=routed ? slots[input] : 0;
    uint token=routed ? ((slot==~0u ? 0 : slot)>>p[7]) : t*tokens+input;
    ushort col=(tid%(128/staged))*2*reads;
    device const float *x=a+p[1]+token*cols+col;
    uint wr=expert*rows+min(r0+tid/2,rows-1), total=routed ? rows*256 : rows;
    threadgroup half *sa=scratch, *sb=scratch+64*stride;
    simdgroup_float8x8 sums[m*n];
    for(ushort j=0;j<m*n;j++) sums[j]=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint k=0;k<cols;k+=32) {
        float4x4 tile;
        uint i=k/16+tid%2;
        rd<F>(weights,wr,i,cols,total,tile);
        half2 v[reads];
        for(ushort j=0;j<reads;j++) v[j]=half2(*(device const float2 *)(x+k+2*j));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(ushort j=0;j<4;j++) *(threadgroup half4 *)(sa+stride*(tid/2)+16*(tid%2)+4*j)=half4(tile[j]);
        for(ushort j=0;j<reads;j++) *(threadgroup half2 *)(sb+stride*input+col+2*j)=v[j];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for(ushort j=0;j<32;j+=8) {
            simdgroup_half8x8 wt[m], inp[n];
            for(ushort h=0;h<m;h++) simdgroup_load(wt[h],sa+(first_r+8*h)*stride+j,stride,0,true);
            for(ushort h=0;h<n;h++) simdgroup_load(inp[h],sb+(first_t+8*h)*stride+j,stride);
            for(ushort h=0;h<m*n;h++) simdgroup_multiply_accumulate(sums[h],inp[h/m],wt[h%m],sums[h]);
        }
    }
    for(ushort u=0;u<n;u++) {
        uint out=routed ? slots[8*u+frag_m(tid%32)] : t*tokens+first_t+8*u;
        if(out==~0u) break;
        for(ushort h=0;h<m;h++) {
            uint r=r0+first_r+8*h;
            device float *dst=a+p[2]+out*rows+r;
            if(!routed && r0+64<=rows) simdgroup_store(sums[u*m+h],dst,rows);
            else if(r+frag_n(tid%32)<rows) {
                uint at=(routed ? 0 : frag_m(tid%32)*rows)+frag_n(tid%32);
                for(ushort f=0;f<2;f++) dst[at+f]=sums[u*m+h].thread_elements()[f];
            }
        }
    }
}

#define TILE_KERNEL(name) kernel void name(device const float *w [[buffer(0)]], device float *a [[buffer(1)]], \
    constant uint *p [[buffer(2)]], uint2 group [[threadgroup_position_in_grid]], \
    ushort tid [[thread_index_in_threadgroup]], ushort wave [[simdgroup_index_in_threadgroup]])
#define DENSE(name,F,width) \
TILE_KERNEL(name) { \
    threadgroup half scratch[(64+width)*40]; \
    project_tile<width,false,F>(W(0),a,p,group,tid,wave,nullptr,scratch); \
}
DENSE(tile_q4_k,F_Q4_K,32)
DENSE(tile_q5_k,F_Q5_K,32)
DENSE(tile_q8_0,F_Q8_0,32)
DENSE(tile_bf16,F_BF16,32)
DENSE(tile_wide_q4_k,F_Q4_K,64)
DENSE(tile_wide_q5_k,F_Q5_K,64)
DENSE(tile_wide_q8_0,F_Q8_0,64)
DENSE(tile_wide_bf16,F_BF16,64)

#define EXPERT(name,F) \
TILE_KERNEL(name) { \
    threadgroup half scratch[96*40]; \
    if(t>=as_type<uint>(a[p[6]])) return; \
    device const uint *slots=(device const uint *)(a+p[6])+1+32*t; \
    if(slots[8]==~0u) project_tile<8,true,F>(W(0),a,p,group,tid,wave,slots,scratch); \
    else if(slots[16]==~0u) project_tile<16,true,F>(W(0),a,p,group,tid,wave,slots,scratch); \
    else if(slots[24]==~0u) project_tile<24,true,F>(W(0),a,p,group,tid,wave,slots,scratch); \
    else project_tile<32,true,F>(W(0),a,p,group,tid,wave,slots,scratch); \
}
EXPERT(tile_group_iq1_s,F_IQ1_S)
EXPERT(tile_group_iq1_m,F_IQ1_M)
EXPERT(tile_group_iq2_xxs,F_IQ2_XXS)
EXPERT(tile_group_iq2_xs,F_IQ2_XS)

// ---------------------------------------------------------------------------
// Small-batch projections for decode, MTP verification and prompt chunks of
// fewer than 32 tokens. A threadgroup has eight SIMD groups; SPLIT of them
// share NR rows and divide the columns, so it covers 8/SPLIT row sets.
// Splitting gives short or narrow matrices enough loads in flight. Each
// threadgroup handles a panel of up to W tokens (grid y) that share every
// weight decode. A token's arithmetic does not depend on W or the panel, so
// chunked prefill, replay and verification match ordinary decode exactly.
// p: weights, x, y, cols, rows, tokens.
// ---------------------------------------------------------------------------
#undef row
#undef t
#undef idx
// No reassociation: one- and two-token kernels must round identically.
#pragma METAL fp math_mode(safe)
#define DV_ARGS device const float *w [[buffer(0)]], device float *a [[buffer(1)]], constant uint *p [[buffer(2)]], \
    uint2 tgp [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]]

template<short NR, short SPLIT, short W>
inline void dv_store(device float *a, constant uint *p, thread float (&sum)[W][NR], uint first, uint tok, uint valid,
                     ushort sgi, ushort lane, threadgroup float *part) {
    uint rows=p[4];
    if(SPLIT==1) {
        for(short k=0;k<W;k++) for(short r=0;r<NR;r++) {
            float s=simd_sum(sum[k][r]);
            if(!lane && k<valid && first+r<rows) a[p[2]+(tok+k)*rows+first+r]=s;
        }
        return;
    }
    for(short k=0;k<W;k++) for(short r=0;r<NR;r++) { float s=simd_sum(sum[k][r]); if(!lane) part[(sgi*W+k)*NR+r]=s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(sgi%SPLIT==0 && lane<NR*W) {
        ushort k=lane/NR, r=lane%NR;
        float s=0;
        for(short j=0;j<SPLIT;j++) s+=part[((sgi+j)*W+k)*NR+r];
        if(k<valid && first+r<rows) a[p[2]+(tok+k)*rows+first+r]=s;
    }
}

// Q4_K and Q5_K: eight lanes share a 256-weight block and each reads 16
// bytes of nibbles. A lane's 32 activations are loaded once per block and
// reused for NR rows. Masking the nibbles in place leaves their shifts to
// the per-sub-block scales; minimums use the activation sums.
template<short NR, short SPLIT, short W, bool FIVE>
inline void dv_k(device const float *w, device float *a, constant uint *p, uint2 tg, ushort sgi, ushort lane,
                 threadgroup float *part) {
    // NR is four, so the rows are exactly one panel per block.
    uint cols=p[3], nb=cols/256, first=(tg.x*(8/SPLIT)+sgi/SPLIT)*NR, tok=tg.y*W, valid=min(uint(W),p[5]-tok);
    ushort slice=sgi%SPLIT, ix=lane/8, iq=(lane%8)/4, ir=lane%4;
    constexpr uint size=FIVE ? 704 : 576;
    device const uchar *x=(device const uchar *)(w+ulong(p[0]))+ulong(first/4)*nb*size;
    float sum[W][NR]={};
    if(first<p[4])
    for(uint ib=slice*4+ix; ib<nb; ib+=4*SPLIT) {
        float yl[W][16], yh[W][16]; float4 sy[W];
        for(short k=0;k<W;k++) {
            device const float *y4=a+p[1]+(tok+min(uint(k),valid-1))*cols+ib*256+64*iq+8*ir;
            sy[k]=0;
            for(short i=0;i<8;i++) {
                yl[k][i]=y4[i]; yl[k][i+8]=y4[i+32]; yh[k][i]=y4[i+128]; yh[k][i+8]=y4[i+160];
                sy[k][0]+=yl[k][i]; sy[k][1]+=yl[k][i+8]; sy[k][2]+=yh[k][i]; sy[k][3]+=yh[k][i+8];
            }
        }
        device const uchar *pn=x+ulong(ib)*size;
        // Panel header for all four rows: d, dmin, and the scale, minimum
        // and extra words of sub-blocks 2iq and 2iq+1 (and their +4).
        half4 dh=*(device const half4 *)pn, mh=*(device const half4 *)(pn+8);
        uint sw[2][3];
        for(short e=0;e<2;e++) for(short j=0;j<3;j++) sw[e][j]=*(device const uint *)(pn+16+16*j+4*(2*iq+e));
        for(short r=0;r<NR;r++) {
            // Scale bytes 2iq, 2iq+1 / 4+2iq, 5+2iq / 8+2iq, 9+2iq of row r.
            ushort sc[3];
            for(short j=0;j<3;j++) sc[j]=ushort((sw[0][j]>>(8*r))&255)|ushort(((sw[1][j]>>(8*r))&255)<<8);
            ushort s16[4]={ushort(sc[0]&0x3f3f), ushort(sc[1]&0x3f3f),
                           ushort(((sc[2]>>0)&0x0f0f)|((sc[0]&0xc0c0)>>2)), ushort(((sc[2]>>4)&0x0f0f)|((sc[1]&0xc0c0)>>2))};
            thread const uchar *s8=(thread const uchar *)s16;
            float d=dh[r], m=mh[r];
            if(!FIVE) {
                ushort u[4], v[4];
                for(short n=0;n<2;n++) {
                    uint lo=*(device const uint *)(pn+64+128*iq+16*(2*ir+n)+4*r);
                    uint hi=*(device const uint *)(pn+64+128*(iq+2)+16*(2*ir+n)+4*r);
                    u[2*n]=ushort(lo); u[2*n+1]=ushort(lo>>16); v[2*n]=ushort(hi); v[2*n+1]=ushort(hi>>16);
                }
                for(short k=0;k<W;k++) {
                    float4 a1=0, a2=0;
                    for(short i=0;i<4;i++) {
                        a1[0]+=yl[k][2*i]*(u[i]&0x000F);   a1[1]+=yl[k][2*i+1]*(u[i]&0x0F00);
                        a1[2]+=yl[k][2*i+8]*(u[i]&0x00F0); a1[3]+=yl[k][2*i+9]*(u[i]&0xF000);
                        a2[0]+=yh[k][2*i]*(v[i]&0x000F);   a2[1]+=yh[k][2*i+1]*(v[i]&0x0F00);
                        a2[2]+=yh[k][2*i+8]*(v[i]&0x00F0); a2[3]+=yh[k][2*i+9]*(v[i]&0xF000);
                    }
                    sum[k][r]+=d*((a1[0]+a1[1]/256.f)*s8[0]+(a1[2]+a1[3]/256.f)*s8[1]/16.f+
                                  (a2[0]+a2[1]/256.f)*s8[4]+(a2[2]+a2[3]/256.f)*s8[5]/16.f)-
                               m*(sy[k][0]*s8[2]+sy[k][1]*s8[3]+sy[k][2]*s8[6]+sy[k][3]*s8[7]);
                }
            } else {
                // Five-bit values for bytes 8ir..8ir+7: byte j is field
                // 2ir+j/4 of byte lane j%4, in two planes from (10ir)/8.
                // Index 0/1: chunk iq low/high half, 2/3: chunk iq+2.
                half4 f[4][2];
                ushort q=(10*ir)/8, shift=(10*ir)%8;
                for(short e=0;e<4;e++) {
                    ushort c=iq+2*(e/2), hh=e%2;
                    uint lo=*(device const uint *)(pn+64+128*c+16*(4*hh+q)+4*r);
                    uint hi=*(device const uint *)(pn+(q+1<4 ? 64+128*c+16*(4*hh+q+1) : 576+16*(2*c+hh))+4*r);
                    q5_fields(lo,hi,shift,f[e][0],f[e][1]);
                }
                for(short k=0;k<W;k++) {
                    float4 acc;
                    for(short e=0;e<4;e++) {
                        thread const float *yy=e<2 ? yl[k] : yh[k];
                        ushort o=8*(e%2);
                        acc[e]=dot(float4(f[e][0]),float4(yy[o],yy[o+1],yy[o+2],yy[o+3]))+
                               dot(float4(f[e][1]),float4(yy[o+4],yy[o+5],yy[o+6],yy[o+7]));
                    }
                    sum[k][r]+=d*(acc[0]*s8[0]+acc[1]*s8[1]+acc[2]*s8[4]+acc[3]*s8[5])-
                               m*(sy[k][0]*s8[2]+sy[k][1]*s8[3]+sy[k][2]*s8[6]+sy[k][3]*s8[7]);
                }
            }
        }
    }
    dv_store<NR,SPLIT,W>(a,p,sum,first,tok,valid,sgi,lane,part);
}

// Q8_0: one lane per 32-weight block, activations in registers for NR rows.
template<short NR, short SPLIT, short W>
inline void dv_q8(device const float *w, device float *a, constant uint *p, uint2 tg, ushort sgi, ushort lane,
                  threadgroup float *part) {
    uint cols=p[3], nb=cols/32, first=(tg.x*(8/SPLIT)+sgi/SPLIT)*NR, tok=tg.y*W, valid=min(uint(W),p[5]-tok);
    ushort slice=sgi%SPLIT;
    device const uchar *x=(device const uchar *)(w+ulong(p[0]));
    float sum[W][NR]={};
    if(first<p[4])
    for(uint ib=slice*32+lane; ib<nb; ib+=32*SPLIT) {
        float4 yv[W][8];
        for(short k=0;k<W;k++) {
            device const float4 *y=(device const float4 *)(a+p[1]+(tok+min(uint(k),valid-1))*cols);
            for(short j=0;j<8;j++) yv[k][j]=y[ib*8+j];
        }
        if(NR==4) {
            // One panel: group j holds bytes 4j..4j+3 of rows 0..3.
            device const uchar *pn=x+(ulong(first/4)*nb+ib)*136;
            half4 dh=*(device const half4 *)pn;
            float s[W][4]={};
            for(short j=0;j<8;j++) {
                uint2 lo=*(device const uint2 *)(pn+8+16*j), hi=*(device const uint2 *)(pn+16+16*j);
                uint words[4]={lo.x,lo.y,hi.x,hi.y};
                for(short r=0;r<4;r++) {
                    float4 c=float4(as_type<char4>(words[r]));
                    for(short k=0;k<W;k++) s[k][r]+=dot(c,yv[k][j]);
                }
            }
            for(short k=0;k<W;k++) for(short r=0;r<4;r++) sum[k][r]+=float(dh[r])*s[k][r];
        } else
        for(short r=0;r<NR;r++) {
            uint row4=first+r, u=row4%4;
            device const uchar *pn=x+(ulong(row4/4)*nb+ib)*136;
            float4 c[8];
            for(short j=0;j<8;j++) c[j]=float4(*(device const char4 *)(pn+8+16*j+4*u));
            float d=*(device const half *)(pn+2*u);
            for(short k=0;k<W;k++) {
                float s=0;
                for(short j=0;j<8;j++) s+=dot(c[j],yv[k][j]);
                sum[k][r]+=d*s;
            }
        }
    }
    dv_store<NR,SPLIT,W>(a,p,sum,first,tok,valid,sgi,lane,part);
}

#define DVK(name,NR,SPLIT,W,FIVE) kernel void name(DV_ARGS) { \
    threadgroup float part[8*NR*W]; dv_k<NR,SPLIT,W,FIVE>(w,a,p,tgp,sgi,lane,part); }
#define DVQ8(name,NR,SPLIT,W) kernel void name(DV_ARGS) { \
    threadgroup float part[8*NR*W]; dv_q8<NR,SPLIT,W>(w,a,p,tgp,sgi,lane,part); }
#define DV_FAMILY(W) \
    DVK(dv##W##_q4_k_4_1,4,1,W,false) DVK(dv##W##_q4_k_4_8,4,8,W,false) \
    DVK(dv##W##_q5_k_4_1,4,1,W,true) DVK(dv##W##_q5_k_4_8,4,8,W,true) \
    DVQ8(dv##W##_q8_0_1_8,1,8,W) DVQ8(dv##W##_q8_0_2_8,2,8,W) DVQ8(dv##W##_q8_0_4_8,4,8,W)
DV_FAMILY(1)
DV_FAMILY(2)

// ---------------------------------------------------------------------------
// Fused expert block for fewer than 32 tokens, one token per grid row. The
// shared expert is small and latency-bound on its own, so each dispatch runs
// it beside the routed experts on separate threadgroups:
//   moe_gate: routing, gate/up projections with SwiGLU, shared coefficient
//   moe_down: routed and shared down projections
// Every batch size runs the same code per token.
// ---------------------------------------------------------------------------
#pragma METAL fp math_mode(fast)
#define MOE_ARGS device const float *w [[buffer(0)]], device float *a [[buffer(1)]], constant uint *p [[buffer(2)]], \
    uint2 tgp [[threadgroup_position_in_grid]], ushort sgi [[simdgroup_index_in_threadgroup]], \
    ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]

// Top eight of 256 router scores from registers, with route's tie rules.
inline void moe_select(device const float *scores, ushort lane, threadgroup uint *ids, threadgroup float *probs) {
    float v[8];
    for(short j=0;j<8;j++) v[j]=scores[lane+32*j];
    float peak=0, denom=0;
    for(short k=0;k<8;k++) {
        float best=-INFINITY; uint id=0;
        for(short j=0;j<8;j++) if(v[j]>best) { best=v[j]; id=lane+32*j; }
        float mx=simd_max(best);
        uint win=simd_min(best==mx ? id : ~0u);
        if(win%32==lane) v[win/32]=-INFINITY;
        if(k==0) peak=mx;
        float prob=exp(mx-peak);
        denom+=prob;
        if(!lane) { ids[k]=win; probs[k]=prob; }
    }
    if(!lane) for(short k=0;k<8;k++) probs[k]/=denom;
}

// Convert four small integers exactly by inserting them into the mantissa
// of 1024 in binary16. IQ1 uses one nibble per byte. Bias signed IQ2
// values by 128 so the same trick works for whole bytes.
template<uint mask, int bias>
inline half4 moe_unpack(uint g) {
    half2 even=as_type<half2>((g&mask)|0x64006400u)-half2(1024+bias);
    half2 odd=as_type<half2>(((g>>8)&mask)|0x64006400u)-half2(1024+bias);
    return half4(even.x,odd.x,even.y,odd.y);
}
inline float4 iq1_nibbles(uint g) { return float4(moe_unpack<0x000f000fu,0>(g)); }
inline float4 iq2_bytes(uint g) { return float4(moe_unpack<0x00ff00ffu,128>(g)); }

// The magnitudes are below 128, so adding the low bit after flipping the
// selected bytes cannot carry into a neighboring byte.
inline uint2 iq2_signs(uint2 biased, uint2 mask) {
    return (biased^mask)+(mask&0x01010101u);
}

// Four gate/up pairs per SIMD group. Reuse the activation columns and
// their sums across both projections and keep gate in a register.
inline void moe_routed_iq1_s(device const float *w, device float *a, constant uint *p, uint t, uint tg, ushort sgi,
                             ushort lane, ushort tid, threadgroup uint *tab, threadgroup uint *ids,
                             threadgroup float *probs) {
    if(sgi==0) moe_select(a+p[4]+256*t,lane,ids,probs);
    for(uint i=tid;i<2048;i+=256) tab[i]=iq1s_grid_gpu[i];
    device const float4 *x=(device const float4 *)(a+p[2]+t*2048);
    float4 xr[2][8]; float xs[2];
    for(short k=0;k<2;k++) {
        float4 tot=0;
        for(short j=0;j<8;j++) { xr[k][j]=x[(lane+32*k)*8+j]; tot+=xr[k][j]; }
        xs[k]=dot(tot,float4(1));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(tg==0 && tid<8) { a[p[5]+8*t+tid]=ids[tid]; a[p[6]+8*t+tid]=probs[tid]; }
    uint slot=tg/16, r0=(tg%16)*32+sgi*4, expert=ids[slot];
    float gate=0;
    for(short rr=0;rr<8;rr++) {
        uint r=r0+rr/2;
        device const block_iq1_s *base=(device const block_iq1_s *)W(rr%2)+ulong(expert*512)*8;
        float acc=0;
        for(short k=0;k<2;k++) {
            uint g=lane+32*k, ib=g%8;
            // CPU packing: block+2 holds the scale nibbles of groups ib and
            // ib+4 in one byte; each pair of groups packs its eleven-bit
            // grid indices into 88 bits from block+6.
            device const block_iq1_s *q=base+ulong(r)*8+g/8;
            device const uchar *b=(device const uchar *)q;
            uchar nib=(b[2+ib%4]>>(4*(ib/4)))&15;
            device const uchar *run=b+6+11*(ib/2)+5*(ib%2);
            // Two overlapping unaligned loads cover all 44 bits. The
            // second pair starts at bit 22, six bits into the second load.
            uint shift=4*(ib%2);
            uint lo=as_type<uint>(*(device const packed_uchar4 *)run)>>shift;
            uint hi=as_type<uint>(*(device const packed_uchar4 *)(run+2))>>(shift+6);
            float s=0;
            for(short l=0;l<4;l++) {
                uint gv=tab[((l<2 ? lo : hi)>>(11*(l%2)))&2047];
                s+=dot(iq1_nibbles(gv),xr[k][2*l])+dot(iq1_nibbles(gv>>4),xr[k][2*l+1]);
            }
            float dl=float(q->d)*float(2*(nib&7)+1);
            float ml=dl*((nib&8) ? -1-IQ1S_DELTA : -1+IQ1S_DELTA);
            acc+=dl*s+ml*xs[k];
        }
        acc=simd_sum(acc);
        if(rr%2==0) gate=acc;
        else if(!lane) a[p[3]+t*4096+slot*512+r]=silu(gate)*acc;
    }
}

// A lane reads 16 weights. Each IQ1_M group of eight has a separate
// offset. The two 12-bit codes occupy exactly three bytes.
inline void moe_iq1_m(device const block_iq1_m *block, uint i, thread float4x4 &v) {
    device const uchar *b=(device const uchar *)block;
    float d=float(*(device const half *)b)*(2*bits_at(b+2,3*i,3)+1);
    device const uchar *c=b+8+3*i;
    uint codes=uint(c[0])|(uint(c[1])<<8)|(uint(c[2])<<16);
    for(ushort j=0;j<2;j++) {
        uint h=codes>>(12*j), grid=iq1s_grid_gpu[h&2047];
        float offset=d*((h&0x800) ? -1-IQ1M_DELTA : -1+IQ1M_DELTA);
        v[2*j]=d*iq1_nibbles(grid)+offset;
        v[2*j+1]=d*iq1_nibbles(grid>>4)+offset;
    }
}

// IQ2_XXS shares one scale across 32 weights and stores the grid and
// sign indices separately. IQ2_XS has a scale for each half and packs
// each grid/sign pair into a single ushort.
template<int F>
inline void moe_iq2(device const float *w, uint block, uint i, thread float4x4 &v) {
    uint2 grids, signs;
    float d;
    if(F==F_IQ2_XXS) {
        device const block_iq2_xxs *b=(device const block_iq2_xxs *)w+block;
        device const ushort *q=b->qs+4*(i/2);
        uint g=q[i%2], s=uint(q[2])|(uint(q[3])<<16);
        d=float(b->d)*(0.5f+float(s>>28))*0.25f;
        grids=uint2(g&255,g>>8);
        signs=(uint2(s)>>(uint2(0,7)+14*(i%2)))&127;
    } else {
        device const block_iq2_xs *b=(device const block_iq2_xs *)w+block;
        device const ushort *q=b->qs+2*i;
        d=float(b->d)*(0.5f+float((b->scales[i/2]>>(4*(i%2)))&15))*0.25f;
        uint2 codes=uint2(q[0],q[1]);
        grids=codes&511;
        signs=codes>>9;
    }
    for(ushort j=0;j<2;j++) {
        uint2 grid=as_type<uint2>(F==F_IQ2_XXS ? iq2xxs_grid[grids[j]] : iq2xs_grid[grids[j]]);
        uint2 z=iq2_signs(grid^0x80808080u,as_type<uint2>(ksigns64[signs[j]]));
        v[2*j]=d*iq2_bytes(z.x);
        v[2*j+1]=d*iq2_bytes(z.y);
    }
}

// Reuse each input vector across four rows per SIMD group. Gate and up
// each supply two rows, while down supplies all four from one matrix.
template<int F, bool gated>
inline void moe_four_rows(device const float *w, device const float *up, device const float4 *x,
                          device float *out, uint r, ushort lane) {
    constexpr uint cols=gated ? 2048 : 512;
    float sums[4]={};
    for(uint i=lane;i<cols/16;i+=32) {
        float4x4 input;
        for(ushort j=0;j<4;j++) input[j]=x[i*4+j];
        for(ushort k=0;k<4;k++) {
            float4x4 v;
            device const float *matrix=gated && k>=2 ? up : w;
            uint row=r+(gated ? k%2 : k), block=row*(cols/256)+i/16;
            if(F==F_IQ1_M) moe_iq1_m((device const block_iq1_m *)matrix+block,i%16,v);
            else if(F==F_IQ2_XXS || F==F_IQ2_XS) moe_iq2<F>(matrix,block,i%16,v);
            else rd<F>(matrix,row,i,cols,gated ? 512 : 2048,v);
            for(ushort j=0;j<4;j++) sums[k]+=dot(v[j],input[j]);
        }
    }
    for(ushort k=0;k<4;k++) sums[k]=simd_sum(sums[k]);
    if(!lane) {
        if(gated) for(ushort j=0;j<2;j++) out[j]=silu(sums[j])*sums[2+j];
        else for(ushort j=0;j<4;j++) out[j]=sums[j];
    }
}

// p: routed gate, up, input, activated output, logits, ids, probabilities,
// shared gate, up, activated output, coefficient weights, coefficient.
inline void moe_shared_gate(device const float *w, device float *a, constant uint *p, uint t, uint sg, ushort lane) {
    device const float4 *x=(device const float4 *)(a+p[2]+t*2048);
    if(sg<256) {
        moe_four_rows<F_Q5_K,true>(W(7),W(8),x,a+p[9]+t*512+sg*2,sg*2,lane);
    } else if(sg==256) {
        float sum=0;
        device const float4 *coeff=(device const float4 *)W(10);
        for(uint i=lane*4;i<512;i+=128)
            for(ushort j=0;j<4;j++) sum+=dot(coeff[i+j],x[i+j]);
        sum=simd_sum(sum);
        if(!lane) a[p[11]+t]=sum;
    }
}

kernel void moe_gate_iq1_s(MOE_ARGS) {
    threadgroup uint tab[2048], ids[8];
    threadgroup float probs[8];
    if(tgp.x<128) moe_routed_iq1_s(w,a,p,tgp.y,tgp.x,sgi,lane,tid,tab,ids,probs);
    else moe_shared_gate(w,a,p,tgp.y,(tgp.x-128)*8+sgi,lane);
}

#define MOE_GATE_ROWS(name, F) \
kernel void name(MOE_ARGS) { \
    threadgroup uint ids[8]; threadgroup float probs[8]; \
    uint t=tgp.y, sg=tgp.x*8+sgi; \
    if(tgp.x>=256) { moe_shared_gate(w,a,p,t,sg-2048,lane); return; } \
    if(sgi==0) moe_select(a+p[4]+256*t,lane,ids,probs); \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    if(tgp.x==0 && tid<8) { a[p[5]+8*t+tid]=ids[tid]; a[p[6]+8*t+tid]=probs[tid]; } \
    device const float4 *x=(device const float4 *)(a+p[2]+t*2048); \
    uint slot=sg/256, r=(sg%256)*2; \
    moe_four_rows<F,true>(W(0),W(1),x,a+p[3]+t*4096+sg*2,ids[slot]*512+r,lane); \
}
MOE_GATE_ROWS(moe_gate_iq1_m, F_IQ1_M)
MOE_GATE_ROWS(moe_gate_iq2_xxs, F_IQ2_XXS)

// p: 0 routed down, 1 routed x, 2 routed out, 3 ids, 4 shared down, 5 shared x, 6 shared out.
// Shared rows come first: 512 SIMD groups (64 threadgroups).
inline bool moe_shared_down(device const float *w, device float *a, constant uint *p, uint t, uint tg, ushort sgi,
                            ushort lane) {
    if(tg>=64) return false;
    uint r=(tg*8+sgi)*4;
    device const float4 *x=(device const float4 *)(a+p[5]+t*512);
    moe_four_rows<F_Q5_K,false>(W(4),nullptr,x,a+p[6]+t*2048+r,r,lane);
    return true;
}
kernel void moe_down_iq2_xs(MOE_ARGS) {
    uint t=tgp.y;
    if(moe_shared_down(w,a,p,t,tgp.x,sgi,lane)) return;
    uint sg=(tgp.x-64)*8+sgi, slot=sg/512, r=(sg%512)*4;
    uint expert=uint(a[p[3]+8*t+slot]);
    device const float4 *x=(device const float4 *)(a+p[1]+(t*8+slot)*512);
    moe_four_rows<F_IQ2_XS,false>(W(0),nullptr,x,a+p[2]+(t*8+slot)*2048+r,expert*2048+r,lane);
}
// IQ2_XXS: 256 rows of one expert per threadgroup, grid and sign masks in
// threadgroup memory, sixteen lanes per row with activations in registers.
kernel void moe_down_iq2_xxs(MOE_ARGS) {
    threadgroup uint2 tgrid[256], tsign[128];
    uint t=tgp.y;
    if(moe_shared_down(w,a,p,t,tgp.x,sgi,lane)) return;
    uint tg=tgp.x-64, slot=tg/8, r0=(tg%8)*256+sgi*32;
    tgrid[tid]=as_type<uint2>(iq2xxs_grid[tid])^0x80808080u;
    if(tid<128) tsign[tid]=as_type<uint2>(ksigns64[tid]);
    ushort g=lane%16;
    device const float4 *x=(device const float4 *)(a+p[1]+(t*8+slot)*512)+g*8;
    float4 xr[8];
    for(short j=0;j<8;j++) xr[j]=x[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint expert=uint(a[p[3]+8*t+slot]);
    device const block_iq2_xxs *base=(device const block_iq2_xxs *)(w+ulong(p[0]))+ulong(expert*2048)*2;
    for(uint rr=0; rr<32; rr+=2) {
        uint r=r0+rr+lane/16;
        device const block_iq2_xxs *b=base+ulong(r)*2+g/8;
        device const ushort *q=b->qs+4*(g%8);
        uint ag=uint(q[0])|(uint(q[1])<<16), as=uint(q[2])|(uint(q[3])<<16);
        float s=0;
        for(short l=0;l<4;l++) {
            uint2 z=iq2_signs(tgrid[(ag>>(8*l))&255],tsign[(as>>(7*l))&127]);
            s+=dot(iq2_bytes(z.x),xr[2*l])+dot(iq2_bytes(z.y),xr[2*l+1]);
        }
        float acc=float(b->d)*(0.5f+float(as>>28))*0.25f*s;
        for(ushort o=8;o>0;o/=2) acc+=simd_shuffle_xor(acc,o);
        if(g==0) a[p[2]+(t*8+slot)*2048+r]=acc;
    }
}
