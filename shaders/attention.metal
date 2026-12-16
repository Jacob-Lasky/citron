#include <metal_simdgroup_matrix>

inline uint visible(uint len) { return min(len/4,512u)*4+len%4; }
inline uint attend_pos(device uint *selected,uint i) { return selected[i/4]*4+i%4; }

// On Apple GPUs, each lane owns two adjacent columns of an 8x8
// fragment. Use the same coordinates as ggml's mul_mv_mma kernels.
inline ushort frag_m(ushort l) { return ((l/4)&4)+((l/2)%4); }
inline ushort frag_n(ushort l) { return ((l/4)&2)*2+(l%2)*2; }

// Prefill reads every position from the arena. During hybrid decode the
// current rows travel with the queries because the CPU just wrote them.
struct AttentionKV {
    device const block_q8_0 *past, *current;
    uint first;

    device const block_q8_0 *at(uint pos) const {
        return pos<first ? past+pos*32 : current+(pos-first)*32;
    }
};

inline void attention_qk(device float *query_heads, device uint *selected, AttentionKV kv,
                         device float *scores, uint len, uint index, ushort lane) {
    uint h=index%2, j=(index/2)*8;
    if(j>=len) return;
    uint pos=attend_pos(selected,min(j+frag_m(lane),len-1));
    device const block_q8_0 *k=kv.at(pos)+h*8;
    device float *q=query_heads+h*2048;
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
    simdgroup_store(sum,scores+h*8*2056+j,2056,0,true);
}

inline void attention_values(device float *scores, device uint *selected, AttentionKV kv, device float *out,
                             uint parts, uint len, uint index, ushort lane) {
    uint part=index/16, h=(index%16)/8;
    simdgroup_float8x8 sums[4];
    for(ushort u=0;u<4;u++) sums[u]=make_filled_simdgroup_matrix<float,8>(0.f);
    for(uint j=part*8;j<len;j+=8*parts) {
        uint pos=attend_pos(selected,min(j+frag_m(lane),len-1));
        simdgroup_float8x8 prob;
        simdgroup_load(prob,scores+h*8*2056+j,2056);
        device const block_q8_0 *v=kv.at(pos)+16+h*8+index%8;
        float d=v->d;
        for(ushort u=0;u<4;u++) {
            simdgroup_float8x8 val;
            for(ushort f=0;f<2;f++) val.thread_elements()[f]=d*v->qs[u*8+frag_n(lane)+f];
            simdgroup_multiply_accumulate(sums[u],prob,val,sums[u]);
        }
    }
    for(ushort u=0;u<4;u++) simdgroup_store(sums[u],out+part*4096+h*2048+(index%8)*32+u*8,256);
}
