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
