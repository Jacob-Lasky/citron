// Optional, compiled separately. MLX's fast Metal fences use the same
// internal system scope. Both the payload and the flags need that scope.
#pragma METAL internals : enable
#include <metal_stdlib>
using namespace metal;

inline void system_fence() {
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, static_cast<thread_scope>(3));
}

// flags[0] and flags[32] are the request and reply on separate cache lines.
// A timeout poisons the rest of this command buffer. Never let an invalid
// request supply weight indices to the following projection kernels.
kernel void acquire_input(volatile coherent(system) device uint *flags [[buffer(0)]],
                          volatile coherent(system) device uint *input [[buffer(1)]],
                          device uint *scratch [[buffer(2)]], constant uint &seq [[buffer(3)]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup uint ready;
    if (!tid) {
        uint request = 0;
        if (!scratch[0]) {
            for (uint i=0; i<524288; i++) {
                system_fence();
                request = flags[0];
                if (request == seq || request == ~0u) break;
            }
        }
        ready = request == seq;
        if (!ready) scratch[0] = 1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=tid; i<2056; i+=512)
        scratch[4+i] = ready ? input[i] : 0;
}

kernel void return_output(device const uint *src [[buffer(0)]],
                          volatile coherent(system) device uint *dst [[buffer(1)]],
                          uint i [[thread_position_in_grid]]) {
    dst[i] = src[i];
    system_fence();
}

kernel void release_output(volatile coherent(system) device uint *flags [[buffer(0)]],
                           device const uint *scratch [[buffer(1)]], constant uint &seq [[buffer(2)]]) {
    flags[32] = scratch[0] ? ~0u : seq;
    system_fence();
}
