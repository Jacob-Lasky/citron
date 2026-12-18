// Match src/neon/decode.h and iq-neon.h.
// Each lane handles 32 values. Eight lanes reduce one Q8_K block.
#pragma METAL fp math_mode(safe)
#ifndef MOE_ARGS
#define GGML_COMMON_DECL_METAL
#define GGML_COMMON_IMPL_METAL
#include "ggml-common.h"
#endif

enum { IQ1S, IQ1M, IQ2XXS, IQ2XS };

inline float ratio(float a, float b) {
    float inv=1.f/b, q=a*inv;
    return fma(fma(-b,q,a),inv,q);
}

inline float cpu_sigmoid(float x) {
    x=clamp(-x,-80.f,80.f);
    float n=rint(x*1.44269504089f);
    float r=fma(-n,0.69314718056f,x);
    float y=1.f/720;
    y=fma(y,r,1.f/120);
    y=fma(y,r,1.f/24);
    y=fma(y,r,1.f/6);
    y=fma(y,r,0.5f);
    y=fma(y,r,1.f);
    y=fma(y,r,1.f);
    return ratio(1.f,1.f+y*as_type<float>(uint(int(n)+127)<<23));
}

struct Q8 {
    short4 v[8];
    float d;
};

inline void quantize(device const float4 *x, thread Q8 &q) {
    float4 data[8], m=0;
    for (ushort j=0;j<8;j++) {
        data[j]=x[j];
        m=max(m,abs(data[j]));
    }
    float peak=max(max(m.x,m.y),max(m.z,m.w));
    for (ushort i=4;i;i>>=1) peak=max(peak,simd_shuffle_xor(peak,i));
    float sc=peak>0 ? ratio(127.f,peak) : 0;
    q.d=peak>0 ? ratio(1.f,sc) : 0;
    for (ushort j=0;j<8;j++) q.v[j]=short4(rint(data[j]*sc));
}

// Individual products fit in 16 bits. Widen before accumulating.
inline int sum4(int4 v) { return (v.x+v.y)+(v.z+v.w); }

inline int4 iq1_dot(uint code, thread const Q8 &q, ushort j) {
    uint grid=iq1s_grid_gpu[code&2047];
    short offset=(code&2048) ? -9 : -7;
    short4 a=short4(as_type<uchar4>(grid&0x0f0f0f0fu))*8+offset;
    short4 b=short4(as_type<uchar4>((grid>>4)&0x0f0f0f0fu))*8+offset;
    return int4(a*q.v[2*j])+int4(b*q.v[2*j+1]);
}

inline int4 iq2_dot(uint2 grid, uint sign, thread const Q8 &q, ushort j) {
    uint2 mask=as_type<uint2>(ksigns64[sign]);
    uint2 z=(grid^mask)+(mask&0x01010101u);
    return int4(short4(as_type<char4>(z.x))*q.v[2*j])+int4(short4(as_type<char4>(z.y))*q.v[2*j+1]);
}

template<int F>
inline int partial(device const float *w,uint block,ushort i,thread const Q8 &q,thread float &d) {
    if (F==IQ1S) {
        device const uchar *b=(device const uchar *)((device const block_iq1_s *)w+block);
        d=float(*(device const half *)b);
        uint nib=(b[2+i%4]>>(4*(i/4)))&15;
        device const uchar *run=b+6+11*(i/2)+5*(i%2);
        uint shift=4*(i%2);
        uint lo=as_type<uint>(*(device const packed_uchar4 *)run)>>shift;
        uint hi=as_type<uint>(*(device const packed_uchar4 *)(run+2))>>(shift+6);
        int4 s=0;
        for (ushort j=0;j<4;j++)
            s+=iq1_dot((((j<2 ? lo : hi)>>(11*(j%2)))&2047)|((nib&8)<<8),q,j);
        return sum4(s)*int(2*(nib&7)+1);
    }
    if (F==IQ1M) {
        device const uchar *b=(device const uchar *)((device const block_iq1_m *)w+block);
        d=float(*(device const half *)b);
        uint sc=(uint(b[2+6*i/8])|(uint(b[3+6*i/8])<<8))>>(6*i%8);
        int s=0;
        for (ushort l=0;l<2;l++) {
            device const uchar *c=b+8+6*i+3*l;
            uint codes=uint(c[0])|(uint(c[1])<<8)|(uint(c[2])<<16);
            s+=sum4(iq1_dot(codes,q,2*l)+iq1_dot(codes>>12,q,2*l+1))*int(1+2*((sc>>(3*l))&7));
        }
        return s;
    }
    if (F==IQ2XXS) {
        device const block_iq2_xxs *b=(device const block_iq2_xxs *)w+block;
        d=float(b->d);
        device const ushort *p=b->qs+4*i;
        uint mags=uint(p[0])|(uint(p[1])<<16), signs=uint(p[2])|(uint(p[3])<<16);
        int4 s=0;
        for (ushort j=0;j<4;j++)
            s+=iq2_dot(as_type<uint2>(iq2xxs_grid[(mags>>(8*j))&255]),(signs>>(7*j))&127,q,j);
        return sum4(s)*int(1+2*(signs>>28));
    }
    device const block_iq2_xs *b=(device const block_iq2_xs *)w+block;
    d=float(b->d);
    int s=0;
    for (ushort l=0;l<2;l++) {
        int4 v=0;
        for (ushort j=2*l;j<2*l+2;j++) {
            ushort code=b->qs[4*i+j];
            v+=iq2_dot(as_type<uint2>(iq2xs_grid[code&511]),code>>9,q,j);
        }
        s+=sum4(v)*int(1+2*((b->scales[i]>>(4*l))&15));
    }
    return s;
}

// Match the CPU's integer reduction, then apply each block with one FMA in order.
template<int F,bool gate>
inline float project(device const float *w,uint r,thread const Q8 *q,ushort lane) {
    float acc=0;
    for (ushort k=0;k<(gate ? 2 : 1);k++) {
        float d;
        uint block=r*(gate ? 8 : 2)+4*k+((lane/8)%(gate ? 4 : 2));
        int s=partial<F>(w,block,lane%8,q[k],d);
        for (ushort o=4;o;o>>=1) s+=simd_shuffle_xor(s,o);
        for (ushort j=0;j<(gate ? 4 : 2);j++) {
            ushort src=(gate ? 0 : lane&16)+8*j;
            acc=fma(simd_shuffle(d*q[k].d,src),float(simd_shuffle(s,src))*0.125f,acc);
        }
    }
    return acc;
}

template<int F, int N>
inline void gate_q8(device const float *w, device float *a, constant uint *p,
                    uint t, uint tg, ushort sg, ushort lane, uint expert, uint slots) {
    uint slot=tg/(64/N);
    Q8 q[2];
    for (ushort k=0;k<2;k++) quantize((device const float4 *)(a+p[2]+t*2048)+(lane+32*k)*8,q[k]);
    for (ushort j=0;j<N;j++) {
        uint r=((tg%(64/N))*8+sg)*N+j;
        float g=project<F,true>(w+p[0],expert*512+r,q,lane);
        float u=project<F,true>(w+p[1],expert*512+r,q,lane);
        if (!lane) a[p[3]+(slots*t+slot)*512+r]=g*cpu_sigmoid(g)*u;
    }
}

#ifdef MOE_ARGS
// The full GPU decoder runs the shared branch in the same dispatch.
kernel void q8_moe_gate_iq1_s(MOE_ARGS) {
    threadgroup uint ids[8];
    threadgroup float probs[8];
    uint t=tgp.y, tg=tgp.x;
    if (tg>=32) {
        moe_shared_gate(w,a,p,t,(tg-32)*8+sgi,lane);
        return;
    }
    if (!sgi) moe_select(a+p[4]+256*t,lane,ids,probs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tg && tid<8) {
        a[p[5]+8*t+tid]=ids[tid];
        a[p[6]+8*t+tid]=probs[tid];
    }
    gate_q8<IQ1S,16>(w,a,p,t,tg,sgi,lane,ids[tg/4],8);
}
#else
template<int F, int N>
inline void down_q8(device const float *w, device float *a, constant uint *p,
                    uint tg, ushort sg, ushort lane) {
    uint slot=tg/(128/N), expert=uint(a[p[3]+slot]);
    Q8 q;
    quantize((device const float4 *)(a+p[1]+slot*512)+(lane%16)*8,q);
    for (ushort j=0;j<N;j++) {
        uint r=(((tg%(128/N))*8+sg)*N+j)*2+lane/16;
        float v=project<F,false>(w+p[0],expert*2048+r,&q,lane);
        if (!(lane%16)) a[p[2]+slot*2048+r]=v;
    }
}

// When both tokens chose this expert, reuse each weight block and
// its grid lookups. Each component keeps the single-row FMA order.
template<int F,bool gate>
inline float2 project_pair(device const float *w,uint r,thread const Q8 &x,thread const Q8 &y,ushort lane,
                           ushort k,float2 acc) {
    float d;
    uint block=r*(gate ? 8 : 2)+4*k+((lane/8)%(gate ? 4 : 2));
    int2 s;
    s.x=partial<F>(w,block,lane%8,x,d);
    s.y=partial<F>(w,block,lane%8,y,d);
    for (ushort o=4;o;o>>=1) s+=simd_shuffle_xor(s,o);
    for (ushort j=0;j<(gate ? 4 : 2);j++) {
        ushort src=(gate ? 0 : lane&16)+8*j;
        acc=fma(simd_shuffle(d*float2(x.d,y.d),src),float2(simd_shuffle(s,src))*0.125f,acc);
    }
    return acc;
}

template<int F, int N>
inline void hybrid_gate(device const float *w, device float *a, constant uint *p,
                        uint2 tg, ushort sg, ushort lane) {
    uint slot=tg.x/(64/N), count=p[5];
    device const float *ids=a+p[4]+slot;
    if (ids[tg.y*count]<0) return; // CPU handles this slot.
    if (p[6]==1 || ids[0]!=ids[count]) {
        gate_q8<F,N>(w,a,p,tg.y,tg.x,sg,lane,uint(ids[tg.y*count]),count);
        return;
    }

    float2 gate[N/2]={},up[N/2]={};
    uint first=((tg.x%(64/N))*8+sg)*N+tg.y*(N/2);
    for (ushort k=0;k<2;k++) {
        Q8 x,y;
        device const float4 *in=(device const float4 *)(a+p[2])+(lane+32*k)*8;
        quantize(in,x);
        quantize(in+512,y);
        for (ushort j=0;j<N/2;j++) {
            uint row=uint(ids[0])*512+first+j;
            gate[j]=project_pair<F,true>(w+p[0],row,x,y,lane,k,gate[j]);
            up[j]=project_pair<F,true>(w+p[1],row,x,y,lane,k,up[j]);
        }
    }
    for (ushort j=0;j<N/2;j++) {
        uint r=first+j;
        float2 g=gate[j],u=up[j];
        if (!lane) {
            a[p[3]+slot*512+r]=g.x*cpu_sigmoid(g.x)*u.x;
            a[p[3]+(count+slot)*512+r]=g.y*cpu_sigmoid(g.y)*u.y;
        }
    }
}

template<int F, int N>
inline void hybrid_down(device const float *w, device float *a, constant uint *p,
                        uint tg, ushort sg, ushort lane) {
    uint count=p[4], slot=tg/(128/N);
    device const float *ids=a+p[3]+slot%count;
    if (a[p[3]+slot]<0) return;
    if (p[5]==1 || ids[0]!=ids[count]) {
        down_q8<F,N>(w,a,p,tg,sg,lane);
        return;
    }
    uint half_row=slot>=count ? N/2 : 0;
    slot%=count;
    Q8 x,y;
    device const float4 *in=(device const float4 *)(a+p[1]+slot*512)+(lane%16)*8;
    quantize(in,x);
    quantize(in+count*128,y);
    for (ushort j=0;j<N/2;j++) {
        uint r=(((tg%(128/N))*8+sg)*N+j+half_row)*2+lane/16;
        float2 v=project_pair<F,false>(w+p[0],uint(ids[0])*2048+r,x,y,lane,0,0);
        if (!(lane%16)) {
            a[p[2]+slot*2048+r]=v.x;
            a[p[2]+(count+slot)*2048+r]=v.y;
        }
    }
}

// The hybrid decoder supplies selected IDs and handles the shared branch.
#define ARGS device const float *w [[buffer(0)]], device float *a [[buffer(1)]], constant uint *p [[buffer(2)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
#define GATE(NAME,F,N) \
kernel void NAME(ARGS) { \
    if (as_type<uint>(a[0])) return; \
    hybrid_gate<F,N>(w,a,p,tg,sg,lane); \
}
#define DOWN(NAME,F,N) \
kernel void NAME(ARGS) { \
    if (as_type<uint>(a[0])) return; \
    hybrid_down<F,N>(w,a,p,tg.x,sg,lane); \
}
GATE(moe_gate_iq1_s,IQ1S,4)
GATE(moe_gate_iq1_m,IQ1M,2)
GATE(moe_gate_iq2_xxs,IQ2XXS,2)
DOWN(moe_down_iq2_xxs,IQ2XXS,16)
DOWN(moe_down_iq2_xs,IQ2XS,2)
#endif
