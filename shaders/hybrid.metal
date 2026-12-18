// Apple demonstrates MLX_METAL_FAST_SYNCH=1 for GPU-to-CPU synchronization
// at WWDC26: https://developer.apple.com/videos/play/wwdc2026/233/
// Follow MLX's fence kernels for the pragma and system scope (3). Both
// the mailbox flags and the payload need system coherence.
// https://github.com/ml-explore/mlx/blob/main/mlx/backend/metal/kernels/fence.metal
#pragma METAL internals : enable
#include <metal_stdlib>
using namespace metal;
#include "experts-q8.metal"
#include "attention.metal"

inline void system_fence() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));
}

// flags[0] and flags[32] are the request and reply on separate cache lines.
// On timeout skip the remaining dispatches, preserving the last reply and
// its payload until the CPU consumes them and resubmits the missing work.
kernel void acquire_input(volatile coherent(system) device uint *flags [[buffer(0)]],
                          volatile coherent(system) device uint *input [[buffer(1)]],
                          device uint *scratch [[buffer(2)]], constant uint2 &args [[buffer(3)]],
                          uint tid [[thread_index_in_threadgroup]]) {
    uint seq=args.x;
    threadgroup uint ready;
    if (!tid) {
        uint request = 0;
        if (!scratch[0]) {
            for (uint i=0; i<32768; i++) {
                system_fence();
                request = flags[0];
                if (request == seq) break;
            }
        }
        ready = request == seq;
        if (!ready && !scratch[0])
            scratch[0] = seq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!ready) return;
    for (uint i=tid; i<args.y; i+=512)
        scratch[4+i] = input[i];
}

#define STOP_FLAG device const uint &stopped [[buffer(5)]]
kernel void return_output(device const uint *src [[buffer(0)]],
                          volatile coherent(system) device uint *dst [[buffer(1)]],
                          STOP_FLAG, uint i [[thread_position_in_grid]]) {
    if (stopped) return;
    dst[i] = src[i];
    system_fence();
}

kernel void release_output(volatile coherent(system) device uint *flags [[buffer(0)]],
                           device const uint *scratch [[buffer(1)]], constant uint &seq [[buffer(2)]]) {
    if (scratch[0]) return;
    flags[32] = seq;
    system_fence();
}

// Each verifier row has its own selection and causal boundary. Both can
// read the anchor KV, only the second can read the proposal KV.
struct AttentionBatch { uint pos, rows, parts; };

kernel void quantize_queries(device float *q [[buffer(0)]], STOP_FLAG, uint2 gid [[thread_position_in_grid]]) {
    if (stopped) return;
    uint i=gid.y*4096+gid.x;
    float v=q[i], mx=simd_max(abs(v));
    q[i]=mx>0 ? rint(v*ratio(127.f,mx))*(mx*(1.f/127.f)) : 0;
}

#define ATTENTION_ARGS STOP_FLAG, device float *input [[buffer(0)]], device const block_q8_0 *past [[buffer(1)]], \
    device float *scores [[buffer(2)]], constant AttentionBatch &b [[buffer(4)]], uint2 gid [[thread_position_in_grid]]

kernel void hybrid_qk(ATTENTION_ARGS) {
    if (stopped) return;
    device uint *selected=(device uint *)(input+4096*b.rows);
    AttentionKV kv={past,(device const block_q8_0 *)(selected+513*b.rows),b.pos};
    attention_qk(input+gid.y*4096,selected+gid.y*513,kv,scores+gid.y*16*2056,
                 visible(b.pos+gid.y+1),gid.x/32,gid.x%32);
}

// One threadgroup per query head. Zero the padding consumed by the last
// eight-position tile in attention_values.
kernel void hybrid_softmax(STOP_FLAG, device float *scores [[buffer(2)]], constant AttentionBatch &b [[buffer(4)]],
                           uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    if (stopped) return;
    uint len=visible(b.pos+group.y+1);
    device float *v=scores+(group.y*16+group.x)*2056;
    threadgroup float peaks[8], sums[8];
    float p[9], mx=-INFINITY;
    for(uint i=0;i<9;i++) {
        uint j=tid+i*256;
        p[i]=j<len?v[j]:-INFINITY;
        mx=max(mx,p[i]);
    }
    mx=simd_max(mx);
    if(tid%32==0) peaks[tid/32]=mx;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    mx=simd_max(peaks[tid%8]);
    float sum=0;
    for(uint i=0;i<9;i++) sum+=p[i]=exp(p[i]-mx);
    sum=simd_sum(sum);
    if(tid%32==0) sums[tid/32]=sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum=simd_sum(tid%32<8?sums[tid%8]:0.f);
    for(uint i=0;i<9;i++) if(tid+i*256<2056) v[tid+i*256]=p[i]/sum;
}

kernel void hybrid_attend(ATTENTION_ARGS, device float *partial [[buffer(3)]]) {
    if (stopped) return;
    device uint *selected=(device uint *)(input+4096*b.rows);
    AttentionKV kv={past,(device const block_q8_0 *)(selected+513*b.rows),b.pos};
    attention_values(scores+gid.y*16*2056,selected+gid.y*513,kv,partial+gid.y*b.parts*4096,
                     b.parts,visible(b.pos+gid.y+1),gid.x/32,gid.x%32);
}

kernel void hybrid_reduce(STOP_FLAG, volatile coherent(system) device uint *dst [[buffer(0)]],
                          device const float *partial [[buffer(3)]], constant AttentionBatch &b [[buffer(4)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (stopped) return;
    float sum=0;
    for(uint i=0;i<b.parts;i++) sum+=partial[(gid.y*b.parts+i)*4096+gid.x];
    dst[gid.y*4096+gid.x]=as_type<uint>(sum);
    system_fence();
}

// One SIMD group consumes a four-row Q4Panel at a time. Each half handles
// one of two adjacent blocks, four lanes per output and 64 weights per lane.
// Share the weight loads across both verifier rows and accumulate the two
// blocks in NEON k_block order so changing the split preserves the logits.
#pragma METAL fp math_mode(safe)
template <ushort N>
inline void project_q4(device const uint *w, device const uint *input,
                       volatile coherent(system) device float *y, uint idx, ushort lane) {
    uint panel=input[1]/4+idx/32, row=lane%4, j=(lane/4)%4;
    device const uint *weights=w+ulong(input[0])+panel*(8*144);
    float total[N]={};
    for (ushort b=0; b<8; b+=2) {
        uint ib=b+lane/16;
        device const uint *p=weights+ib*144;
        device const uint *x=input+4+ib*73;
        int lo[N]={}, hi[N]={};
        #pragma unroll
        for (ushort k=0; k<8; k++) {
            uint z=p[16+j*32+4*k+row];
            short4 l=short4(as_type<uchar4>(z&0x0f0f0f0fu));
            short4 h=short4(as_type<uchar4>((z>>4)&0x0f0f0f0fu));
            #pragma unroll
            for (ushort r=0; r<N; r++) {
                device const uint *q=x+r*8*73;
                lo[r]+=sum4(int4(l*short4(as_type<char4>(q[1+j*16+k]))));
                hi[r]+=sum4(int4(h*short4(as_type<char4>(q[1+j*16+k+8]))));
            }
        }
        // Unpack the six-bit scales and minima for the two nibbles.
        uint k0=(j%2)*2;
        uint sa=p[4+k0]>>(row*8), sb=p[5+k0]>>(row*8);
        uint ma=p[8+k0]>>(row*8), mb=p[9+k0]>>(row*8);
        if (j>=2) {
            uint a=p[12+k0]>>(row*8), c=p[13+k0]>>(row*8);
            sa=(a&15)|((sa>>2)&48); sb=(c&15)|((sb>>2)&48);
            ma=((a>>4)&15)|((ma>>2)&48); mb=((c>>4)&15)|((mb>>2)&48);
        }
        device const half *f=(device const half *)p;
        #pragma unroll
        for (ushort r=0; r<N; r++) {
            device const uint *q=x+r*8*73;
            short2 a=as_type<short2>(q[65+j*2]), c=as_type<short2>(q[66+j*2]);
            int dots=lo[r]*int(sa&63)+hi[r]*int(sb&63);
            int bias=(a.x+a.y)*int(ma&63)+(c.x+c.y)*int(mb&63);
            dots+=simd_shuffle_xor(dots,4); dots+=simd_shuffle_xor(dots,8);
            bias+=simd_shuffle_xor(bias,4); bias+=simd_shuffle_xor(bias,8);
            float d=float(f[row])*as_type<float>(q[0]), m=float(f[row+4])*as_type<float>(q[0]);
            total[r]=fma(-m,float(bias),total[r]);
            total[r]=fma(d,float(dots),total[r]);
            total[r]=fma(-simd_shuffle_xor(m,16),float(simd_shuffle_xor(bias,16)),total[r]);
            total[r]=fma(simd_shuffle_xor(d,16),float(simd_shuffle_xor(dots,16)),total[r]);
        }
    }
    if (lane<4) {
        for (ushort r=0; r<N; r++)
            y[input[2+r]+4*panel+row]=total[r];
        system_fence();
    }
}

kernel void hybrid_projection(device const uint *w [[buffer(0)]], device const uint *input [[buffer(1)]],
                              volatile coherent(system) device float *y [[buffer(2)]], STOP_FLAG,
                              uint idx [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (!stopped) project_q4<1>(w,input,y,idx,lane);
}

kernel void hybrid_projection_pair(device const uint *w [[buffer(0)]], device const uint *input [[buffer(1)]],
                                   volatile coherent(system) device float *y [[buffer(2)]], STOP_FLAG,
                                   uint idx [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    if (!stopped) project_q4<2>(w,input,y,idx,lane);
}
