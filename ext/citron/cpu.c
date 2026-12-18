#include "hybrid.h"
#if defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
#include <ruby/thread.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <stdatomic.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/sysctl.h>
#include <math.h>
#include <dispatch/dispatch.h>
#if __has_include(<os/os_sync_wait_on_address.h>)
#include <os/os_sync_wait_on_address.h>
#endif
#include "neon/decode.h"

// Compile the single-token graph once. Offsets stay in words just as in
// the Metal graph. Only the last few instructions depend on requesting logits.
#define OPS(X)                                                                                                         \
    X(mv_q4_k)                                                                                                         \
    X(mv_q5_k)                                                                                                         \
    X(mv_q8_0)                                                                                                         \
    X(mv_bf16)                                                                                                         \
    X(mv_f32)                                                                                                          \
    X(mv_iq1_s)                                                                                                        \
    X(mv_iq1_m)                                                                                                        \
    X(mv_iq2_xs)                                                                                                       \
    X(mv_iq2_xxs)                                                                                                      \
    X(embedding) X(rms) X(norm) X(low_rank) X(mix_streams) X(combine) X(route) X(swiglu) X(experts) X(ple_gate)        \
        X(ple_conv) X(conv) X(delta_prepare) X(delta_net) X(rope) X(cache_kv) X(pool_keys) X(pool_scores)              \
            X(select_pools) X(qk) X(softmax) X(attend) X(attention_gate) X(join_mtp)
#define TAG(x) OP_##x,
#define NAME(x) #x,
enum Op { OPS(TAG) OP_COUNT };
static const char *names[] = {OPS(NAME)};
typedef struct {
    enum Op op;
    uint32_t p[8];
    size_t stride;
    int split; // Start of a validated, independent pair of expert branches.
    unsigned char second, paired, save, independent;
    unsigned projection; // Recurrent layer (1..40) or vocabulary head.
    int mix_q8; // Adjacent RMS and Q8 projection sharing the packed input.
} Command;
typedef struct {
    uint64_t elapsed, wait;
    uint8_t ids[8];
} Trace;
typedef struct CPU CPU;
typedef struct {
    CPU *cpu;
    int id;
    pthread_t thread;
    // At most 65536 pools shared by at least two workers.
    uint16_t pool_counts[2048 + 128];
    int pool_max;
} Worker;
typedef struct {
    int cpu_pairs, gpu[2];
} ExpertPlacement;

struct CPU {
    float *w, *a;
    size_t bytes, arena;
    int cap, nt, created, stop, busy, done;
    unsigned generation;
    pthread_mutex_t lock;
    pthread_cond_t start, finish;
    Worker *workers;
    int primary;
    Command *cmd, *active, *draft, *verify;
    int draft_prompt, draft_total;
    int prompt, total, end, pos;
    const uint32_t *positions;
    float cs[2][2][64];
    block_q8_0 mix_input[2][256];
    // One epoch per cache line. The low bit indicates possible sleepers.
    struct {
        _Alignas(128) atomic_uint epoch;
    } slot[64];
    atomic_uint routed, next, shared;
    pthread_cond_t branch;

    enum { SERIAL, STATIC, DYNAMIC, REJOIN, HELPERS } schedule;
    int force_pair_attention; // FP32 reference for diagnostics
    int profile, steps;
    uint64_t ffn_ns;
    int measure, split_layers;
    Trace *trace;
    enum { LIVE, EMPTY, PACK, SCAN, STREAM, FLAT_DENSE, FLAT_IQ, TILED_IQ, HOT_IQ } probe;
    uint64_t elapsed[OP_COUNT], waited[OP_COUNT];
    void *hybrid;
    double metal_experts;
    int metal_dense, verifier_slots, gpu_count, offload;
    int tuning;
    uint64_t dense_ns;
    ExpertPlacement placement[9];
    const ExpertPlacement *current;
    int expert_slot[2][8]; // Routing rank to execution slot during hybrid verification.
    _Atomic(const Command *) failed_at;
    int shared_memory; // Weights and arena belong to a Metal device.
    uint32_t *pool_scratch; // Candidate scores for pool selection.
    uint64_t ffn_layer_ns[40], ffn_receive_ns[40];
};

// All devices use the same codebooks. Keep them separate from mutable
// per-device state and populate them once when the extension loads.
static _Alignas(128) int8x8_t iq1[4096], iq2[128];

static void check(int ok) {
    if (!ok)
        rb_raise(rb_eArgError, "invalid CPU graph or buffer extent");
}
static void extent(size_t bytes, uint32_t offset, size_t size) {
    check((size_t)offset * 4 <= bytes && size <= bytes - (size_t)offset * 4);
}

static void pack_matrix(CPU *d, const Command *c, void *tmp) {
    const uint32_t *p = c->p;
    int op = c->op, rows = p[4], cols = p[3], routed = p[5] == 8;
    size_t size = c->stride * rows * (routed ? 256 : 1);
    void *w = d->w + p[0];
    switch (op) {
    case OP_mv_q4_k:
    case OP_mv_q5_k:
        k_pack(w, routed ? 256 * rows : rows, cols / 256, tmp, op == OP_mv_q5_k);
        break;
    case OP_mv_q8_0:
        q8_pack(w, rows, cols / 32, tmp);
        break;
    case OP_mv_f32:
    case OP_mv_bf16:
        interleave(w, rows, c->stride, tmp);
        break;
    case OP_mv_iq1_s:
        iq1_s_pack(w, size / sizeof(block_iq1_s));
        break;
    case OP_mv_iq1_m:
        iq1_m_pack(w, size / sizeof(block_iq1_m));
        break;
    default:
        break;
    }
}

static void compile(CPU *d, Command *c, VALUE cmd, void *tmp) {
    VALUE tag = rb_ary_entry(cmd, 0), args = rb_ary_entry(cmd, 3);
    const char *name = StringValueCStr(tag);
    int op = 0;
    while (op < OP_COUNT && strcmp(name, names[op]))
        op++;
    if (op == OP_COUNT)
        rb_raise(rb_eArgError, "unknown CPU kernel %s", name);
    c->op = op;
    StringValue(args);
    check(RSTRING_LEN(args) <= sizeof(c->p) && RSTRING_LEN(args) % 4 == 0);
    uint32_t *p = c->p;
    memcpy(p, RSTRING_PTR(args), RSTRING_LEN(args));
#define A(i, n) extent(d->arena, p[i], (size_t)(n) * 4)
#define W(i, n) extent(d->bytes, p[i], (size_t)(n) * 4)
    if (op <= OP_mv_iq2_xxs) {
        int cols = p[3], rows = p[4], slots = p[5], routed = slots == 8;
        check(cols >= 256 && cols <= 8192 && cols % 256 == 0 && rows > 0 && rows <= 248320 &&
              (rows % 4 == 0 || (rows == 1 && op == OP_mv_f32)) &&
              (routed ? op >= OP_mv_iq1_s || op == OP_mv_q4_k : slots == 1 && op < OP_mv_iq1_s) &&
              (p[7] == 1 || (routed && p[7] == 8)));
        if (routed) {
            check((cols == 2048 && rows == 512 && p[7] == 1) || (cols == 512 && rows == 2048 && p[7] == 8));
            A(6, 8);
        }
        A(1, cols * p[7]);
        A(2, rows * slots);
        static const int block[] = {
            sizeof(block_q4_K),  sizeof(block_q5_K),   8 * sizeof(block_q8_0), 512, 1024, sizeof(block_iq1_s),
            sizeof(block_iq1_m), sizeof(block_iq2_xs), sizeof(block_iq2_xxs)};
        c->stride = cols / 256 * block[op];
        size_t size = c->stride * rows * (routed ? 256 : 1);
        extent(d->bytes, p[0], size);
        if (tmp)
            pack_matrix(d, c, tmp);
        return;
    }
    int pools = (d->cap + 3) / 4;
    switch (op) {
    case OP_embedding:
        check(p[2] == 8192 || p[2] == 2048);
        A(0, 288);
        A(1, p[2]);
        if (p[3]) {
            A(3, 1);
            A(4, 2048);
        }
        break;
    case OP_rms:
        check(p[3] == 4 || p[3] == 1);
        A(0, 2048 * p[3]);
        W(1, 2048 * p[3]);
        A(2, 2048 * p[3]);
        break;
    case OP_join_mtp:
        A(0, 2048);
        A(1, 8192);
        A(2, 16384);
        break;
    case OP_norm:
        if (p[3] == 8192 && p[4] == 1 && p[5] == 8192 && !p[6]) {
            A(0, 8192);
            W(1, 8192);
            A(2, 8192);
            break;
        }
        check(p[3] == 128 && p[4] == 32 && p[5] == 0);
        A(0, 4096);
        W(1, 128);
        A(2, 4096);
        A(6, 12288);
        break;
    case OP_low_rank:
        A(0, 256);
        A(1, 256);
        break;
    case OP_mix_streams:
        A(0, 8192);
        A(1, 8192);
        A(2, 2048);
        break;
    case OP_combine:
        A(0, 8192);
        A(1, 2048);
        A(2, 260);
        break;
    case OP_route:
        A(0, 256);
        A(1, 8);
        A(2, 8);
        break;
    case OP_swiglu:
        check(p[2] == 4096 || p[2] == 512);
        A(0, p[2]);
        A(1, p[2]);
        break;
    case OP_experts:
        A(0, 16384);
        A(1, 8);
        A(2, 2048);
        A(3, 1);
        break;
    case OP_ple_gate:
        A(0, 8192);
        A(1, 8192);
        A(2, 2048);
        break;
    case OP_ple_conv:
        A(0, 8192);
        A(1, 8192);
        A(2, 8192);
        W(3, 16384);
        A(4, 8192 * 9);
        break;
    case OP_conv:
        A(0, 12288);
        W(1, 32768);
        A(2, 8192 * 3);
        A(3, 8192);
        break;
    case OP_delta_prepare:
        A(0, 8192);
        A(1, 64);
        W(2, 32);
        W(3, 32);
        break;
    case OP_delta_net:
        A(0, 8192);
        A(1, 64);
        A(2, 4096 * 128);
        A(3, 4096);
        break;
    case OP_rope:
        check((p[3] == 256 || p[3] == 128) && p[4] <= 16 && p[5] <= 512);
        A(0, p[4] ? (p[4] - 1) * p[5] + p[3] : 0);
        W(1, p[3]);
        A(2, p[3] * p[4]);
        A(6, d->cap * 6);
        d->positions = (const uint32_t *)(d->a + p[6]);
        break;
    case OP_cache_kv:
        A(0, 512);
        A(1, 512);
        A(2, d->cap * 272);
        break;
    case OP_pool_keys:
        A(0, 128);
        W(1, 128);
        A(2, 512);
        A(3, pools * 64);
        break;
    case OP_pool_scores:
        A(0, 512);
        A(1, pools * 64);
        A(2, pools);
        break;
    case OP_select_pools:
        A(0, pools);
        A(1, 513);
        break;
    case OP_qk:
        A(0, 4096);
        A(1, 513);
        A(2, d->cap * 272);
        A(3, 16 * 2056);
        break;
    case OP_softmax:
        A(0, 16 * 2056);
        break;
    case OP_attend:
        A(0, 16 * 2056);
        A(1, 513);
        A(2, d->cap * 272);
        A(3, 4096);
        break;
    case OP_attention_gate:
        A(0, 4096);
        A(1, 8192);
        A(2, 4096);
        break;
    default:
        break;
    }
#undef A
#undef W
}

#include "cpu_probe.h"

// If up is supplied, consume both matrices with the same packed input
// and store just the activated rows in the gate destination.
static void routed_projection(CPU *d, const Command *c, int first, int last, const char *up_weights) {
    const uint32_t *p = c->p;
    int cols = p[3], rows = p[4], nb = cols / 256;
    const char *w = (const char *)(d->w + p[0]);
    const float *x = d->a + p[1];
    float *y = d->a + p[2];
    block_q8_K input[8];
    if (p[7] == 1)
        pack_k(x, input, nb);
    for (int r = first; r < last;) {
        int slot = r / rows, n = (last - r < rows - r % rows ? last - r : rows - r % rows);
        float selected = d->a[p[6] + slot];
        int expert = (selected >= 0 && selected < 256) ? (int)selected : 0;
        size_t offset = (expert * rows + r % rows) * c->stride;
        const void *src = w + offset;
        const void *up = up_weights ? up_weights + offset : NULL;
        if (p[7] == 8)
            pack_k(x + slot * cols, input, nb);
        switch (c->op) {
        case OP_mv_q4_k:
            q4_matvec(n, nb, src, input, y + r);
            break;
        case OP_mv_iq1_s:
            if (up)
                iq1_s_swiglu(n, src, up, input, y + r, iq1);
            else
                iq1_s_matvec(n, nb, src, input, y + r, iq1);
            break;
        case OP_mv_iq1_m:
            if (up)
                iq1_m_swiglu(n, src, up, input, y + r, iq1);
            else
                iq1_m_matvec(n, nb, src, input, y + r, iq1);
            break;
        case OP_mv_iq2_xxs:
            if (up)
                iq2_xxs_swiglu(n, src, up, input, y + r, iq2);
            else
                iq2_xxs_matvec(n, nb, src, input, y + r, iq2);
            break;
        case OP_mv_iq2_xs:
            iq2_xs_matvec(n, nb, src, input, y + r, iq2);
            break;
        default:
            break;
        }
        r += n;
    }
}

// Metal takes the last N/8 of the four-row panels. Worker zero publishes
// the same Q8_K blocks it uses locally, including both rows for verification.
static int cpu_projection_rows(const CPU *d, const Command *c) {
    int rows = c->p[4];
    return c->projection ? rows - rows / 8 * d->metal_dense : rows;
}

static void send_projection(CPU *d, const Command *c, int rows, const block_q8_K *a, const block_q8_K *b) {
    _Static_assert(8 * sizeof(*a) == CITRON_Q8_WORDS * 4, "projection input size");
    citron_hybrid_send_projection(d->hybrid, c->projection, c->p[0], rows, c->p[2], b ? c[1].p[2] : 0, a, b);
}

// Dense projections split four-row panels.
static void projection(CPU *d, const Command *c, int id, int nt) {
    if (d->probe) {
        probe_projection(d, c, id, nt);
        return;
    }
    const uint32_t *p = c->p;
    if (p[5] == 8) {
        int groups = p[4] * 8 / 4;
        routed_projection(d, c, groups * id / nt * 4, groups * (id + 1) / nt * 4, NULL);
        return;
    }
    int cols = p[3], rows = cpu_projection_rows(d, c), nb = cols / 256;
    const char *w = (const char *)(d->w + p[0]);
    const float *x = d->a + p[1];
    float *y = d->a + p[2];
    union {
        block_q8_K k[32];
        block_q8_0 q[256];
        uint16_t bf[8192];
    } input;
    int send = !id && rows != p[4];
    int first = (rows / 4 * id / nt) * 4, last = (rows / 4 * (id + 1) / nt) * 4;
    if (rows == 1)
        last = (id == 0);
    int n = last - first;
    if (!n && !send)
        return;
    const void *src = w + first * c->stride;
    y += first;
    switch (c->op) {
    case OP_mv_q4_k:
        pack_k(x, input.k, nb);
        if (send)
            send_projection(d, c, rows, input.k, NULL);
        q4_matvec(n, nb, src, input.k, y);
        if (send && !citron_hybrid_receive_projection(d->hybrid, c->projection))
            d->failed_at = c;
        break;
    case OP_mv_q5_k:
        pack_k(x, input.k, nb);
        q5_matvec(n, nb, src, input.k, y);
        break;
    case OP_mv_q8_0:
        if (c->mix_q8)
            q8_matvec(n, 256, src, d->mix_input[c->second], y);
        else {
            pack_q8(x, input.q, cols / 32);
            q8_matvec(n, cols / 32, src, input.q, y);
        }
        break;
    case OP_mv_bf16:
        for (int i = 0; i < cols; i += 4)
            vst1_u16(input.bf + i, vreinterpret_u16_bf16(vcvt_bf16_f32(vld1q_f32(x + i))));
        bf16_matvec(n, cols, src, input.bf, y);
        break;
    case OP_mv_f32:
        f32_matvec(n, cols, src, x, y);
        break;
    default:
        break;
    }
}

// Consume a packed four-row panel for both tokens before advancing.
// Keep each row's accumulation order identical to ordinary decoding.
static void verify_projection(CPU *d, const Command *c, const Command *other, int id, int nt) {
    const uint32_t *p = c->p;
    int cols = p[3], rows = cpu_projection_rows(d, c), nb = cols / 256;
    int send = !id && rows != p[4];
    int first = rows / 4 * id / nt * 4, last = rows / 4 * (id + 1) / nt * 4;
    const char *src = (const char *)(d->w + p[0]) + first * c->stride;
    const float *x = d->a + p[1], *z = d->a + other->p[1];
    float *y = d->a + p[2], *v = d->a + other->p[2];
    if (first == last && !send)
        return;
    if (c->op == OP_mv_f32) {
        for (int r = first; r < last; r += 4, src += 4 * c->stride) {
            f32_matvec(4, cols, (const float *)src, x, y + r);
            f32_matvec(4, cols, (const float *)src, z, v + r);
        }
    } else if (c->op == OP_mv_q8_0) {
        const Q8Panel *w = (const Q8Panel *)src;
        for (int r = first; r < last; r += 4, w += 256) {
            q8_matvec(4, 256, w, d->mix_input[0], y + r);
            q8_matvec(4, 256, w, d->mix_input[1], v + r);
        }
    } else {
        block_q8_K a[32], b[32];
        pack_k(x, a, nb);
        pack_k(z, b, nb);
        if (c->op == OP_mv_q4_k) {
            if (send)
                send_projection(d, c, rows, a, b);
            const Q4Panel *w = (const Q4Panel *)src;
            for (int r = first; r < last; r += 4) {
                float32x4_t sum[2] = {0};
                for (int k = 0; k < nb; k++, w++)
                    k_block(w, NULL, a + k, b + k, sum);
                vst1q_f32(y + r, sum[0]);
                vst1q_f32(v + r, sum[1]);
            }
            if (send && !citron_hybrid_receive_projection(d->hybrid, c->projection))
                d->failed_at = c;
        } else {
            const Q5Panel *w = (const Q5Panel *)src;
            for (int r = first; r < last; r += 4) {
                float32x4_t sum[2] = {0};
                for (int k = 0; k < nb; k++, w++)
                    k_block(&w->low, w->high, a + k, b + k, sum);
                vst1q_f32(y + r, sum[0]);
                vst1q_f32(v + r, sum[1]);
            }
        }
    }
}

static void swiglu(CPU *d, const Command *c, int id, int nt) {
    float *gate = d->a + c->p[0], *up = d->a + c->p[1];
    int groups = c->p[2] / 4;
    for (int i = groups * id / nt * 4; i < groups * (id + 1) / nt * 4; i += 4) {
        float32x4_t v = vld1q_f32(gate + i);
        vst1q_f32(gate + i, v * sigmoid4(v) * vld1q_f32(up + i));
    }
}

// Command offsets from route through the merge. For the fused path the
// routed and shared branches must read the same x and have disjoint scratch.
enum { ROUTED_GATE = 1, ROUTED_DOWN = 4, SHARED_GATE = 5, SHARED_DOWN = 8, SHARED_COEFF = 9, MERGE = 10 };

static int split_candidate(const Command *c) {
    if (c->op != OP_route || c[MERGE].op != OP_experts || c[SHARED_COEFF].op != OP_mv_f32 ||
        c[SHARED_COEFF].p[4] != 1 || c[SHARED_COEFF].p[3] != 2048)
        return 0;
    const uint32_t *merge = c[MERGE].p;
    if (merge[0] != c[ROUTED_DOWN].p[2] || merge[1] != c->p[2] || merge[2] != c[SHARED_DOWN].p[2] ||
        merge[3] != c[SHARED_COEFF].p[2])
        return 0;
    size_t x = c[SHARED_COEFF].p[1], cursor = c->p[0];
    if (x + 2048 > cursor || c->p[1] != cursor + 256 || c->p[2] != cursor + 264)
        return 0;
    cursor += 272;
    for (int j = ROUTED_GATE; j <= SHARED_GATE; j += 4) {
        const Command *gate = c + j, *up = c + j + 1, *act = c + j + 2, *down = c + j + 3;
        int routed = j == ROUTED_GATE;
        int width = routed ? 4096 : 512;
        if (act->op != OP_swiglu || act->p[2] != width || act->p[0] != gate->p[2] || act->p[1] != up->p[2] ||
            down->p[1] != act->p[0])
            return 0;
        for (int k = 0; k < 4; k++) {
            if (k == 2)
                continue;
            const Command *m = c + j + k;
            if (routed ? (m->op < OP_mv_iq1_s || m->op > OP_mv_iq2_xxs || m->p[6] != c->p[1]) : m->op != OP_mv_q5_k)
                return 0;
            if (m->p[3] != (k == 3 ? 512 : 2048) || m->p[4] != (k == 3 ? 2048 : 512) || (k != 3 && m->p[1] != x) ||
                m->p[2] != cursor)
                return 0;
            cursor += m->p[4] * m->p[5];
        }
    }
    return cursor == merge[3];
}

// Align common experts before publishing the IDs. The merge still
// consumes the probabilities and results in each token's routing order.
static void align_experts(CPU *d, const Command *c) {
    float *ids[2] = {d->a + c->p[1], d->a + c[MERGE + 1].p[1]};
    int pairs = 0;
    memset(d->expert_slot, -1, sizeof(d->expert_slot));
    for (int i = 0; i < 8; i++)
        for (int j = 0; j < 8; j++)
            if (ids[0][i] == ids[1][j] && d->expert_slot[1][j] < 0) {
                d->expert_slot[0][i] = d->expert_slot[1][j] = pairs++;
                break;
            }
    // Put matches at both ends, leaving unpaired work contiguous.
    d->current = &d->placement[pairs];
    int cpu_pairs = d->current->cpu_pairs;
    for (int r = 0; r < 2; r++) {
        float ordered[8];
        int next = cpu_pairs;
        for (int j = 0; j < 8; j++) {
            int slot = d->expert_slot[r][j];
            if (slot < 0)
                slot = next++;
            else if (slot >= cpu_pairs)
                slot += 8 - pairs;
            d->expert_slot[r][j] = slot;
            ordered[slot] = ids[r][j];
        }
        memcpy(ids[r], ordered, sizeof(ordered));
    }
}

static inline float32x4x2_t transpose_pair(float32x2x4_t v) {
    return vuzpq_f32(vcombine_f32(v.val[0], v.val[1]), vcombine_f32(v.val[2], v.val[3]));
}

#define VERIFY_IQ(name)                                                                                                \
    static void name##_rows(int n, const block_##name *w, const block_##name *up, const block_q8_K *x,                 \
                           const block_q8_K *y, float *a, float *b, const int8x8_t *table) {                           \
        for (int i = 0; i < n; i += 4) {                                                                               \
            float32x2x4_t gate, value;                                                                                 \
            for (int j = 0; j < 4; j++) {                                                                              \
                float32x2_t sum = {0}, u = {0};                                                                        \
                for (int k = 0; k < (up ? 8 : 2); k++) {                                                               \
                    sum = name##_verify(w++, x + k, y + k, sum, table);                                                \
                    if (up)                                                                                            \
                        u = name##_verify(up++, x + k, y + k, u, table);                                               \
                }                                                                                                      \
                gate.val[j] = sum;                                                                                     \
                value.val[j] = u;                                                                                      \
            }                                                                                                          \
            float32x4x2_t g = transpose_pair(gate);                                                                    \
            if (up) {                                                                                                  \
                float32x4x2_t u = transpose_pair(value);                                                               \
                for (int r = 0; r < 2; r++)                                                                            \
                    g.val[r] = g.val[r] * sigmoid4(g.val[r]) * u.val[r];                                               \
            }                                                                                                          \
            vst1q_f32(a + i, g.val[0]);                                                                                \
            vst1q_f32(b + i, g.val[1]);                                                                                \
        }                                                                                                              \
    }
VERIFY_IQ(iq1_s)
VERIFY_IQ(iq1_m)
VERIFY_IQ(iq2_xxs)
VERIFY_IQ(iq2_xs)
#undef VERIFY_IQ

static void verify_routed(CPU *d, const Command *c, int id, int nt) {
    const Command *other = c + MERGE + 1;
    int rows = c->p[4], pairs = d->current->cpu_pairs;
    const char *up = rows == 512 ? (const char *)(d->w + c[1].p[0]) : NULL;
    for (int t = 0; t < 2; t++) {
        int groups = (8 - d->current->gpu[t] - pairs) * rows / 4;
        if (groups) {
            int first = pairs * rows + 4 * (groups * id / nt);
            int last = pairs * rows + 4 * (groups * (id + 1) / nt);
            routed_projection(d, t ? other : c, first, last, up);
        }
    }
    if (!pairs)
        return;
    block_q8_K x[8], y[8];
    if (up) {
        pack_k(d->a + c->p[1], x, 8);
        pack_k(d->a + other->p[1], y, 8);
    }
    int groups = pairs * rows / 4;
    int last = 4 * (groups * (id + 1) / nt);
    for (int r = 4 * (groups * id / nt); r < last;) {
        int slot = r / rows, n = last - r < rows - r % rows ? last - r : rows - r % rows;
        int expert = d->a[c->p[6] + slot];
        if (!up) {
            pack_k(d->a + c->p[1] + slot * 512, x, 2);
            pack_k(d->a + other->p[1] + slot * 512, y, 2);
        }
        size_t offset = (expert * rows + r % rows) * c->stride;
        const void *w = (const char *)(d->w + c->p[0]) + offset;
        const void *u = up ? up + offset : NULL;
        float *a = d->a + c->p[2] + r, *b = d->a + other->p[2] + r;
        switch (c->op) {
        case OP_mv_iq1_s: iq1_s_rows(n, w, u, x, y, a, b, iq1); break;
        case OP_mv_iq1_m: iq1_m_rows(n, w, u, x, y, a, b, iq1); break;
        case OP_mv_iq2_xxs: iq2_xxs_rows(n, w, u, x, y, a, b, iq2); break;
        case OP_mv_iq2_xs: iq2_xs_rows(n, w, NULL, x, y, a, b, iq2); break;
        default: break;
        }
        r += n;
    }
}

static void branch_input(CPU *d, const Command *gate, int id, int nt, int tail) {
    // split_candidate checked the input, IDs and shape for both projections.
    if (!d->probe && gate->op == gate[1].op &&
        (gate->op == OP_mv_iq1_s || gate->op == OP_mv_iq1_m || gate->op == OP_mv_iq2_xxs)) {
        int groups = (4096 - tail) / 4;
        int first = groups * id / nt * 4, last = id == nt ? 4096 : groups * (id + 1) / nt * 4;
        if (first < last)
            routed_projection(d, gate, first, last, (const char *)(d->w + gate[1].p[0]));
        return;
    }
    projection(d, gate, id, nt);
    projection(d, gate + 1, id, nt);
    if (!d->probe)
        swiglu(d, gate + 2, id, nt);
}

static void wait_routed(CPU *d, unsigned target) {
    while (atomic_load_explicit(&d->routed, memory_order_acquire) < target)
        __asm__ volatile("yield");
}

// Hybrid verification has both inputs available before either expert
// branch starts. Read each shared Q5_K panel once for the two rows.
static void shared_input(CPU *d, const Command *c, int id, int nt) {
    if (d->offload && d->active == d->verify) {
        const Command *a = c + SHARED_GATE, *b = a + MERGE + 1;
        verify_projection(d, a, b, id, nt);
        verify_projection(d, a + 1, b + 1, id, nt);
        swiglu(d, a + 2, id, nt);
        swiglu(d, b + 2, id, nt);
    } else {
        branch_input(d, c + SHARED_GATE, id, nt, 0);
    }
}

static void shared_output(CPU *d, const Command *c, int id, int nt) {
    if (d->offload && d->active == d->verify) {
        const Command *b = c + MERGE + 1;
        verify_projection(d, c + SHARED_DOWN, b + SHARED_DOWN, id, nt);
        if (id == nt - 1)
            projection(d, b + SHARED_COEFF, 0, 1);
    } else {
        projection(d, c + SHARED_DOWN, id, nt);
    }
    if (id == nt - 1)
        projection(d, c + SHARED_COEFF, 0, 1);
}

// Above the performance-core count, additional workers sleep between
// shared experts. They participate in two local barriers per layer and
// never hold up the main team on attention or dense projections.
static void shared_workers(CPU *d, int id, int count) {
    unsigned base = 0, ready = 1;
    for (int step = 0; step < d->end; step++) {
        const Command *c = d->active + step;
        if (!c->split || (d->offload && c->second))
            continue;
        pthread_mutex_lock(&d->lock);
        while (atomic_load_explicit(&d->routed, memory_order_acquire) < ready) {
            if (d->failed_at) {
                pthread_mutex_unlock(&d->lock);
                return;
            }
            pthread_cond_wait(&d->branch, &d->lock);
        }
        pthread_mutex_unlock(&d->lock);
        shared_input(d, c, id, count);
        atomic_fetch_add_explicit(&d->shared, 1, memory_order_acq_rel);
        while (atomic_load_explicit(&d->shared, memory_order_acquire) < base + count)
            __asm__ volatile("yield");
        shared_output(d, c, id, count);
        atomic_fetch_add_explicit(&d->shared, 1, memory_order_acq_rel);
        base += 2 * count;
        ready += d->primary + 2;
    }
}

// With seven routed workers on M4 Pro, gate/up takes about 54, 57 and
// 74 us for IQ1_S, IQ1_M and IQ2_XXS. The shared expert takes 55 us.
// Give its worker the last few rows of the eighth expert to fill the gap.
static int shared_gate_rows(const CPU *d, const Command *gate, int nt) {
    if (d->schedule != REJOIN || nt != 8 || d->probe || gate->op != gate[1].op)
        return 0;
    switch (gate->op) {
    case OP_mv_iq1_m:
        return 24;
    case OP_mv_iq2_xxs:
        return 128;
    default:
        return 0;
    }
}

static void split_experts(CPU *d, const Command *c, int id, int nt, unsigned layer) {
    int helpers = d->schedule == HELPERS;
    int gpu = d->offload ? d->gpu_count : 0;
    int rows = 1 + (d->offload && d->active == d->verify);
    CitronExpertRow metal[2];
    int routed = helpers || d->offload ? nt : nt - 1;
    int tail = d->offload ? gpu * 512 : shared_gate_rows(d, c + ROUTED_GATE, nt);
    unsigned base = layer * (routed + 1 + helpers);
    if (id == routed) {
        shared_input(d, c, 0, 1);
        shared_output(d, c, 0, 1);
        if (d->schedule == STATIC)
            return;
        if (tail) {
            // Only this worker reads these rows in the down projection.
            // It needs the selected IDs but no additional barrier.
            wait_routed(d, base + 1);
            branch_input(d, c + ROUTED_GATE, id, routed, tail);
        }
    } else {
        // One publication of selected IDs, then one arrival per routed
        // worker after SwiGLU. The outer barrier joins both branches.
        if (!id) {
            if (d->schedule == DYNAMIC)
                atomic_store_explicit(&d->next, routed, memory_order_relaxed);
            if (helpers) {
                // Shared weights can be read before expert IDs are known.
                pthread_mutex_lock(&d->lock);
                atomic_store_explicit(&d->routed, base + 1, memory_order_release);
                pthread_cond_broadcast(&d->branch);
                pthread_mutex_unlock(&d->lock);
            }
            for (int r = 0; r < rows; r++) {
                const Command *row = c + r * (MERGE + 1);
                if (!d->probe)
                    route(d->a + row->p[0], d->a + row->p[1], d->a + row->p[2]);
                if (gpu)
                    metal[r] = (CitronExpertRow){d->a + row[ROUTED_GATE].p[1], d->a + row->p[1] + 8 - gpu,
                                                d->a + row[ROUTED_DOWN].p[2] + (8 - gpu) * 2048, 0};
            }
            if (rows == 2) {
                align_experts(d, c);
                if (gpu)
                    for (int r = 0; r < 2; r++)
                        metal[r].skip = gpu - d->current->gpu[r];
            }
            atomic_store_explicit(&d->routed, base + 1 + helpers, memory_order_release);
            if (gpu)
                citron_hybrid_send(d->hybrid, layer + 1, metal);
        }
        // Give each hybrid worker the same fraction of both kinds of
        // weights. Shared rows can start before the routed IDs arrive.
        if (d->offload && !helpers)
            shared_input(d, c, id, nt);
        if (id)
            wait_routed(d, base + 1 + helpers);
        if (rows == 2)
            verify_routed(d, c + ROUTED_GATE, id, routed);
        else
            branch_input(d, c + ROUTED_GATE, id, routed, tail);
    }
    // Only the CPU-only, eight-worker helper schedule gives each routed
    // worker a whole expert from gate through down.
    if (d->offload || !helpers || routed != 8) {
        if (id < routed)
            atomic_fetch_add_explicit(&d->routed, 1, memory_order_acq_rel);
        wait_routed(d, base + routed + 1 + helpers);
    }
    if (d->offload) {
        // The last routed slots belong to Metal.
        int groups = (8 - gpu) * 512;
        if (rows == 2)
            verify_routed(d, c + ROUTED_DOWN, id, routed);
        else
            routed_projection(d, c + ROUTED_DOWN, 4 * (groups * id / routed),
                              4 * (groups * (id + 1) / routed), NULL);
        if (!helpers)
            shared_output(d, c, id, nt);
        if (id || !gpu)
            return;
        uint64_t recv_start = d->measure ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
        if (!citron_hybrid_receive(d->hybrid, layer + 1, metal))
            d->failed_at = c;
        if (recv_start)
            d->ffn_receive_ns[layer] = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - recv_start;
    } else if (d->schedule == DYNAMIC) {
        // One initial chunk per routed worker. The shared worker can
        // take any remaining 512-row chunks as soon as it finishes.
        if (id < routed)
            projection(d, c + ROUTED_DOWN, id, 32);
        unsigned chunk;
        while ((chunk = atomic_fetch_add_explicit(&d->next, 1, memory_order_relaxed)) < 32)
            projection(d, c + ROUTED_DOWN, chunk, 32);
    } else {
        projection(d, c + ROUTED_DOWN, id, d->schedule == STATIC ? routed : nt);
    }
    if (helpers && !id) {
        unsigned target = (layer + 1) * 2 * (d->nt - nt);
        while (atomic_load_explicit(&d->shared, memory_order_acquire) < target)
            __asm__ volatile("yield");
    }
}

#if __has_include(<os/os_sync_wait_on_address.h>)
// Keep short waits in userspace. If a worker is descheduled, spinning
// through its entire time slice can keep it from running again.
__attribute__((availability(macos, introduced=14.4)))
static void wait_epoch(atomic_uint *slot, unsigned e) {
    uint64_t start = 0;
    unsigned spins = 0;
    while (atomic_load_explicit(slot, memory_order_acquire) < e) {
        __asm__ volatile("yield");
        if (++spins % 256)
            continue;
        uint64_t now = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
        if (!start)
            start = now;
        if (now - start < 25000)
            continue;

        // Only mark the previous epoch. If the arrival races us, either
        // it sees the bit or the kernel observes that the value changed.
        unsigned previous = e - 2;
        atomic_compare_exchange_strong_explicit(slot, &previous, e - 1, memory_order_relaxed, memory_order_relaxed);
        while (atomic_load_explicit(slot, memory_order_acquire) < e)
            os_sync_wait_on_address(slot, e - 1, sizeof(*slot), OS_SYNC_WAIT_ON_ADDRESS_NONE);
        return;
    }
}
#endif

// Each arrival publishes a worker's writes. A worker entering the next
// operation cannot pass its next barrier until every worker has reached
// this one, so the epochs only need to be reset between tokens.
static void barrier(CPU *d, int id, int nt, unsigned *epoch) {
    unsigned e = (*epoch += 2);
#if __has_include(<os/os_sync_wait_on_address.h>)
    if (__builtin_available(macOS 14.4, *)) {
        atomic_uint *mine = &d->slot[id].epoch;
        if (atomic_exchange_explicit(mine, e, memory_order_release) & 1)
            os_sync_wake_by_address_all(mine, sizeof(*mine), OS_SYNC_WAKE_BY_ADDRESS_NONE);
        for (int j = 0; j < nt; j++)
            wait_epoch(&d->slot[j].epoch, e);
        return;
    }
#endif
    atomic_store_explicit(&d->slot[id].epoch, e, memory_order_release);
    for (int j = 0; j < nt; j++)
        while (atomic_load_explicit(&d->slot[j].epoch, memory_order_acquire) < e)
            __asm__ volatile("yield");
}

// As in select_pools, start with the high 11 bits, then refine the
// cutoff in three 7-bit passes. Each worker filters its own slice.
// Alternate histograms so a writer cannot overtake the previous readers.
static void select_pools_parallel(CPU *d, const uint32_t *bits, uint32_t *ids, int n, int id, int nt, unsigned *epoch) {
    int first = n * id / nt, last = n * (id + 1) / nt;
    uint32_t *cand = d->pool_scratch + first;
    const uint32_t *src = bits + first;
    int m = last - first, rank = 512, above = 0, ties = 0;
    uint32_t cutoff = 0;
    for (int shift = 21; shift >= 0; shift -= 7) {
        int offset = (shift / 7) & 1 ? 0 : 2048;
        int mask = shift == 21 ? 2047 : 127;
        uint16_t *counts = d->workers[id].pool_counts + offset;
        memset(counts, 0, (mask + 1) * sizeof(*counts));
        int top = 0;
        for (int i = 0; i < m; i++) {
            int b = (src[i] >> shift) & mask;
            counts[b]++;
            if (b > top)
                top = b;
        }
        if (shift == 21)
            d->workers[id].pool_max = top;
        barrier(d, id, nt, epoch);

        // Count winners in earlier slices for a stable, disjoint scatter.
        if (shift == 21) {
            for (int j = 0; j < nt; j++)
                if (d->workers[j].pool_max > top)
                    top = d->workers[j].pool_max;
        } else {
            top = mask;
        }
        for (int b = top;; b--) {
            int before = 0;
            for (int j = 0; j < id; j++)
                before += d->workers[j].pool_counts[offset + b];
            int total = before;
            for (int j = id; j < nt; j++)
                total += d->workers[j].pool_counts[offset + b];
            if (total >= rank) {
                cutoff |= (uint32_t)b << shift;
                ties = before;
                break;
            }
            above += before;
            rank -= total;
        }
        if (shift) {
            int k = 0;
            for (int i = 0; i < m; i++) {
                uint32_t v = src[i];
                cand[k] = v;
                k += (v >> shift) == (cutoff >> shift);
            }
            src = cand;
            m = k;
        }
    }
    int equal = 512 - rank + ties;
    for (int i = first; i < last; i++) {
        if (bits[i] > cutoff)
            ids[above++] = i;
        else if (bits[i] == cutoff && equal < 512)
            ids[equal++] = i;
    }
    if (!id)
        ids[512] = n;
}

static void execute(CPU *d, int id) {
    int nt = d->nt;
    if (d->probe == STREAM) {
        size_t bytes = (512UL << 20) / nt / 64 * 64;
        stream_bytes((const char *)d->w + bytes * id, bytes);
        return;
    }
    if (d->probe == TILED_IQ || d->probe == HOT_IQ) {
        for (int i = 0; i < d->end; i++) {
            const Command *c = d->cmd + i;
            if (c->op >= OP_mv_iq1_s && c->op <= OP_mv_iq2_xxs)
                probe_iq(d, c, id);
        }
        return;
    }
    if (d->probe == FLAT_DENSE || d->probe == FLAT_IQ) {
        // Same rows as the serial-branch schedule. Remove all per-matrix
        // barriers and measure one uninterrupted scan per worker.
        for (int step = 0; step < d->end; step++) {
            Command *c = d->cmd + step;
            if (c->op <= OP_mv_iq2_xxs && (c->p[5] == 8) == (d->probe == FLAT_IQ))
                probe_projection(d, c, id, nt);
        }
        return;
    }
    if (d->schedule == HELPERS) {
        nt = d->primary;
        if (id >= nt) {
            shared_workers(d, id - nt, d->nt - nt);
            return;
        }
    }
    unsigned target = 0, layer = 0;
    int profile = d->profile && !d->probe && !id && d->active == d->cmd && d->end == d->total;
    if (profile)
        d->steps++;
    uint64_t begin = 0;
    // Charge late worker wakeup to dispatch instead of the first kernel.
    if (d->trace && d->active == d->cmd && d->end == d->total)
        barrier(d, id, nt, &target);
    int tuning = d->tuning && !id && !d->trace;
    int measure = (d->measure || tuning) && !id && !d->trace;
    // An MTP round starts with the draft head. Include that projection
    // in the same measurement as the following two-row verification.
    if (tuning && d->active != d->verify)
        d->dense_ns = 0;
    unsigned measured = 0;
    if (measure)
        d->ffn_ns = 0;
    Trace *trace = !id && d->active == d->cmd && d->end == d->total ? d->trace : NULL;
    uint64_t t = (trace || profile) ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
    for (int step = 0; step < d->end; step++) {
        Command *c = d->active + step;
        int pos = d->pos + c->second, pools = (pos + 1) / 4;
        int visible = pos < 2051 ? pos + 1 : 2048 + (pos + 1) % 4;
        const uint32_t *p = c->p;
#define A(i) (d->a + p[i])
#define W(i) (d->w + p[i])
#define EACH(i, count) for (int i = (int)(count) * id / nt; i < (int)(count) * (id + 1) / nt; i++)
#define VECTORS(i, count) for (int i = (int)(count) / 4 * id / nt * 4; i < (int)(count) / 4 * (id + 1) / nt * 4; i += 4)
        // The first hybrid request computed both rows. Keep the two
        // reductions in their original slot order.
        if (d->offload && c->split && c->second) {
            step += MERGE - 1;
            continue;
        }
        uint64_t projection_start = tuning && c->projection ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
        if (measure && c->op == OP_route)
            begin = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
        if (measure && begin && c->op == OP_experts) {
            uint64_t elapsed = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - begin;
            d->ffn_ns += elapsed;
            if (c->second && measured)
                d->ffn_layer_ns[measured - 1] += elapsed;
            else if (measured < 40)
                d->ffn_layer_ns[measured++] = elapsed;
            begin = 0;
        }
        if (c->split && (d->offload || d->schedule != SERIAL)) {
            split_experts(d, c, id, nt, layer++);
            step += MERGE - 1;
        } else if (c->paired) {
            verify_projection(d, c, c + 1, id, nt);
            step++;
        } else if (c->op <= OP_mv_iq2_xxs)
            projection(d, c, id, nt);
        else if (d->probe)
            continue;
        else
            switch (c->op) {
            case OP_embedding:
                EACH(j, p[2] / 2048) {
                    float *out = A(1) + j * 2048;
                    if (p[3] && *A(3))
                        memcpy(out, A(4), 2048 * sizeof(float));
                    else
                        iq4_row((const void *)A(0), out, 2048);
                }
                break;
            case OP_join_mtp:
                EACH(j, 8) memcpy(A(2) + 2048 * j, j % 2 ? A(1) + 2048 * (j / 2) : A(0), 2048 * sizeof(float));
                break;
            case OP_rms:
                EACH(h, p[3]) {
                    normalize(A(0) + 2048 * h, W(1) + 2048 * h, A(2) + 2048 * h, 2048, NULL);
                    // The RMS barrier publishes all four packed streams.
                    if (c->mix_q8)
                        pack_q8(A(2) + 2048 * h, d->mix_input[c->second] + 64 * h, 64);
                }
                break;
            case OP_norm:
                if (p[3] == 8192) {
                    if (!id)
                        normalize(A(0), W(1), A(2), 8192, NULL);
                    break;
                }
                EACH(h, 32) normalize(A(0) + 128 * h, W(1), A(2) + 128 * h, 128, A(6) + 8192 + 128 * h);
                break;
            case OP_low_rank:
                VECTORS(i, 256) {
                    float32x4_t v = vld1q_f32(A(0) + i) * 0.25f;
                    vst1q_f32(A(1) + i, v * sigmoid4(v));
                }
                break;
            case OP_mix_streams:
                VECTORS(i, 2048) {
                    float32x4_t sum = {0};
                    for (int j = i; j < 8192; j += 2048)
                        sum = vfmaq_f32(sum, vld1q_f32(A(0) + j), sigmoid4(vld1q_f32(A(1) + j)));
                    vst1q_f32(A(2) + i, sum * 0.25f);
                }
                break;
            case OP_combine:
                for (int j = 0; j < 4; j++) {
                    float gate = 2 * sigmoid(A(2)[256 + j] * 0.25f);
                    EACH(i, 2048) A(0)[2048 * j + i] += gate * A(1)[i];
                }
                break;
            case OP_route:
                if (!id)
                    route(A(0), A(1), A(2));
                break;
            case OP_swiglu:
                swiglu(d, c, id, nt);
                break;
            case OP_experts: {
                float gate = sigmoid(*A(3));
                const float *out[8];
                for (int j = 0; j < 8; j++) {
                    int slot = d->offload && d->active == d->verify ? d->expert_slot[c->second][j] : j;
                    out[j] = A(0) + 2048 * slot;
                }
                VECTORS(i, 2048) {
                    float32x4_t sum = {0};
                    for (int j = 0; j < 8; j++)
                        sum = vfmaq_n_f32(sum, vld1q_f32(out[j] + i), A(1)[j]);
                    vst1q_f32(A(2) + i, vfmaq_n_f32(sum, vld1q_f32(A(2) + i), gate));
                }
                break;
            }
            case OP_ple_gate:
                EACH(j, 4) {
                    float *key = A(0) + 2048 * j;
                    float s = dot(key, A(1) + 2048 * j, 2048) / sqrtf(2048);
                    float gate = sigmoid(s ? copysignf(sqrtf(fmaxf(fabsf(s), 1e-6f)), s) : 0);
                    for (int i = 0; i < 2048; i++)
                        key[i] = gate * A(2)[i];
                }
                break;
            case OP_ple_conv:
                EACH(i, 8192) {
                    const __fp16 *w = (const __fp16 *)W(3) + 4 * i;
                    float *h = A(4) + i * 9, x = A(2)[i];
                    float v = h[0] * w[0] + h[3] * w[1] + h[6] * w[2] + x * w[3];
                    A(0)[i] += A(1)[i] + v * sigmoid(v);
                    memmove(h, h + 1, 8 * sizeof(float));
                    h[8] = x;
                    if (c->save)
                        memcpy(h + p[5], h, 9 * sizeof(float));
                }
                break;
            case OP_conv:
                VECTORS(i, 8192) {
                    float *h = A(2) + 3 * i;
                    float32x4x3_t prev = vld3q_f32(h);
                    float32x4x4_t w = vld4q_f32(W(1) + 4 * i);
                    float32x4_t x = vld1q_f32(A(0) + i), v = x * w.val[3];
                    for (int j = 0; j < 3; j++)
                        v = vfmaq_f32(v, prev.val[j], w.val[j]);
                    vst3q_f32(h, ((float32x4x3_t){{prev.val[1], prev.val[2], x}}));
                    if (c->save)
                        memcpy(h + p[4], h, 12 * sizeof(float));
                    vst1q_f32(A(3) + i, v * sigmoid4(v));
                }
                break;
            case OP_delta_prepare:
                EACH(j, 32) {
                    float *v = A(0) + 128 * j;
                    float inv = (j < 16 ? 1.f / sqrtf(128) : 1.f) / sqrtf(dot(v, v, 128) + 1e-6f);
                    for (int i = 0; i < 128; i++)
                        v[i] *= inv;
                    float alpha = A(1)[32 + j] + W(2)[j];
                    A(1)[j] = sigmoid(A(1)[j]);
                    A(1)[32 + j] = expf(W(3)[j] * (fmaxf(alpha, 0) + log1pf(expf(-fabsf(alpha)))));
                }
                break;
            case OP_delta_net: {
                int first = 4096 * id / nt, last = 4096 * (id + 1) / nt;
                if (c->save) {
                    // Write the anchor directly to rollback storage. The same
                    // worker consumes it for the proposal while it is hot.
                    const uint32_t *b = c[1].p;
                    float *saved = A(2) + p[4];
                    for (int r = first; r < last; r += 32) {
                        int end = r + 32 < last ? r + 32 : last;
                        delta(A(2), saved, A(0), A(1), A(3), r, end);
                        delta(saved, A(2), d->a + b[0], d->a + b[1], d->a + b[3], r, end);
                    }
                    step++;
                } else
                    delta(A(2), A(2), A(0), A(1), A(3), first, last);
                break;
            }
            case OP_rope:
                EACH(h, p[4]) {
                    float *dst = A(2) + h * p[3];
                    normalize(A(0) + h * p[5], W(1), dst, p[3], NULL);
                    rotary(dst, d->cs[c->second][0]);
                }
                break;
            case OP_cache_kv:
                EACH(i, 2) pack_q8(A(i), (block_q8_0 *)A(2) + pos * 32 + 16 * i, 16);
                break;
            case OP_pool_keys:
                if (!id) {
                    float *hist = A(2);
                    memcpy(hist + (pos % 4) * 128, A(0), 512);
                    if (c->save)
                        memcpy(hist + p[4], hist, 512 * sizeof(float));
                    if (pos % 4 == 3) {
                        float x[128];
                        for (int i = 0; i < 128; i++)
                            x[i] = (hist[i] + hist[128 + i] + hist[256 + i] + hist[384 + i]) * 0.25f;
                        normalize(x, W(1), x, 128, NULL);
                        rotary(x, d->cs[c->second][1]);
                        __fp16 *dst = (__fp16 *)A(3) + pos / 4 * 128;
                        for (int i = 0; i < 128; i++)
                            dst[i] = x[i];
                    }
                }
                break;
            case OP_pool_scores:
                if (pools <= 512)
                    continue;
                EACH(j, pools) A(2)[j] = pool_score(A(0), (const __fp16 *)A(1) + 128 * j);
                break;
            case OP_select_pools:
                if (nt > 1 && pools >= 4096)
                    select_pools_parallel(d, (const uint32_t *)A(0), (uint32_t *)A(1), pools, id, nt, &target);
                else if (!id)
                    select_pools(A(0), (uint32_t *)A(1), pools, d->pool_scratch);
                break;
            case OP_qk:
                // Both verifier rows have selected their pools and written KV.
                // Hand them off together, then skip both QK/softmax/V triples.
                if (d->offload && !c->second) {
                    int rows = 1 + (d->active == d->verify);
                    if (!id) {
                        CitronAttentionRow input[2];
                        for (int r = 0; r < rows; r++) {
                            const uint32_t *q = c[3 * r].p;
                            input[r] = (CitronAttentionRow){d->a + q[0], (const uint32_t *)(d->a + q[1]), d->a + q[4]};
                        }
                        if (!citron_hybrid_attention(d->hybrid, layer, input))
                            d->failed_at = c;
                    }
                    step += 3 * rows - 1;
                    break;
                }
                if (visible < 64 || d->force_pair_attention) {
                    EACH(j, 8)
                    attention(A(0), (const uint32_t *)A(1), (const block_q8_0 *)A(2), A(3), A(4), 2 * j, pos);
                    step += 2;
                } else {
                    int groups = (visible + 3) / 4;
                    attention_sdot(A(0), (const uint32_t *)A(1), (const block_q8_0 *)A(2), A(3),
                                   2 * groups * id / nt, 2 * groups * (id + 1) / nt, groups, pos);
                }
                break;
            case OP_softmax:
                EACH(h, 16) attention_softmax(A(0) + h * 2056, visible);
                break;
            case OP_attend:
                EACH(j, 16)
                attention_values(A(0), (const uint32_t *)A(1), (const block_q8_0 *)A(2), A(3), j, visible, pos);
                break;
            case OP_attention_gate:
                VECTORS(i, 4096)
                vst1q_f32(A(2) + i, vld1q_f32(A(0) + i) * sigmoid4(vld1q_f32(A(1) + i / 256 * 512 + 256 + i % 256)));
                break;
            default:
                break;
            }
#undef A
#undef W
#undef EACH
#undef VECTORS
        if (c->independent)
            continue;
        if (trace && c->split && !d->probe) {
            // Preserve the actual IDs before the next layer reuses scratch.
            for (int i = 0; i < 8; i++) {
                float v = d->a[p[1] + i];
                uint8_t selected = (v >= 0 && v < 256) ? (uint8_t)v : 0;
                trace[c - d->cmd + ROUTED_GATE].ids[i] = selected;
                trace[c - d->cmd + ROUTED_GATE + 1].ids[i] = selected;
                trace[c - d->cmd + ROUTED_DOWN].ids[i] = selected;
            }
        }
        uint64_t t2 = (trace || profile) ? clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) : 0;
        if (nt > 1)
            barrier(d, id, nt, &target);
        if (projection_start)
            d->dense_ns += clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW) - projection_start;
        // Stop together at the failing operation's barrier, even if a
        // worker is still leaving the preceding barrier when it fails.
        if (d->hybrid && (c->split || c->op == OP_qk || c->projection) && d->failed_at == c)
            return;
        if (trace || profile) {
            uint64_t t3 = clock_gettime_nsec_np(CLOCK_MONOTONIC_RAW);
            if (trace) {
                trace[c - d->cmd].elapsed += t3 - t;
                trace[c - d->cmd].wait += t3 - t2;
            }
            if (profile) {
                d->elapsed[c->op] += t3 - t;
                d->waited[c->op] += t3 - t2;
            }
            t = t3;
        }
    }
}

// The caller runs worker 0. Keep the other workers alive between calls.
static void *worker_main(void *arg) {
    Worker *w = arg;
    CPU *d = w->cpu;
    pthread_set_qos_class_self_np(w->id >= d->primary ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INTERACTIVE, 0);
    unsigned seen = 0;
    pthread_mutex_lock(&d->lock);
    for (;;) {
        while (!d->stop && seen == d->generation)
            pthread_cond_wait(&d->start, &d->lock);
        if (d->stop)
            break;
        seen = d->generation;
        pthread_mutex_unlock(&d->lock);
        execute(d, w->id);
        pthread_mutex_lock(&d->lock);
        if (++d->done == d->created)
            pthread_cond_signal(&d->finish);
    }
    pthread_mutex_unlock(&d->lock);
    return NULL;
}

static void *forward(void *arg) {
    CPU *d = arg;
    int verify = d->verify && d->active == d->verify;
    // An active hybrid forward uses Metal attention even at zero routed experts.
    d->offload = d->hybrid && (d->active == d->cmd || verify) && !d->probe;
    d->failed_at = NULL;
    // Verification pairs the final two commands. Drafts only share the head.
    int head = d->metal_dense && !d->probe && d->active[d->end - 1 - verify].projection == CITRON_HEAD;
    d->gpu_count = verify ? d->verifier_slots : (int)(d->metal_experts + 0.5);
    if (d->offload || head)
        citron_hybrid_begin(d->hybrid, 1 + verify, d->pos, d->gpu_count, d->metal_dense,
                            !head ? CITRON_SKIP_HEAD : d->offload ? CITRON_WITH_HEAD : CITRON_HEAD_ONLY);
    // Interleaved M-RoPE uses t, h, w in turn. The second triple belongs
    // to the first key in the four-token pool ending at this slot.
    for (int i = 0; d->positions && i < 32; i++) {
        float freq = powf(1e7f, -i / 32.f);
        for (int row = 0; row <= verify; row++)
            for (int j = 0; j < 2; j++) {
                float theta = d->positions[(d->pos + row) * 6 + 3 * j + i % 3] * freq;
                d->cs[row][j][i] = cosf(theta);
                d->cs[row][j][32 + i] = sinf(theta);
            }
    }
    pthread_mutex_lock(&d->lock);
    for (int i = 0; i < d->nt; i++)
        atomic_store(&d->slot[i].epoch, 0);
    atomic_store(&d->routed, 0);
    atomic_store(&d->shared, 0);
    d->done = 0;
    d->generation++;
    pthread_cond_broadcast(&d->start);
    pthread_mutex_unlock(&d->lock);

    execute(d, 0);

    pthread_mutex_lock(&d->lock);
    if (d->failed_at && d->schedule == HELPERS)
        pthread_cond_broadcast(&d->branch);
    while (d->done < d->created)
        pthread_cond_wait(&d->finish, &d->lock);
    pthread_mutex_unlock(&d->lock);
    if ((d->offload || head) && !citron_hybrid_end(d->hybrid))
        return "Metal command buffer failed";
    if (d->failed_at && d->failed_at->projection)
        return "Metal projection reply missing";
    if (d->failed_at)
        return d->failed_at->op == OP_qk ? "Metal attention reply missing" : "Metal expert reply missing";
    return NULL;
}

static void release(void *ptr) {
    CPU *d = ptr;
    pthread_mutex_lock(&d->lock);
    d->stop = 1;
    pthread_cond_broadcast(&d->start);
    pthread_mutex_unlock(&d->lock);
    for (int i = 1; i <= d->created; i++)
        pthread_join(d->workers[i].thread, NULL);
    pthread_cond_destroy(&d->branch);
    pthread_cond_destroy(&d->start);
    pthread_cond_destroy(&d->finish);
    pthread_mutex_destroy(&d->lock);
    if (d->steps)
        for (int i = 0; i < OP_COUNT; i++)
            if (d->elapsed[i])
                fprintf(stderr, "cpu %-15s %7.1f us %7.1f wait\n",
                        i == OP_route && (d->offload || d->schedule != SERIAL) ? "expert_block" : names[i],
                        d->elapsed[i] / 1e3 / d->steps, d->waited[i] / 1e3 / d->steps);
    citron_hybrid_close(d->hybrid);
    free(d->pool_scratch);
    free(d->trace);
    free(d->workers);
    free(d->verify);
    free(d->draft);
    free(d->cmd);
    if (!d->shared_memory) {
        free(d->w);
        free(d->a);
    }
    free(d);
}
static const rb_data_type_t cpu_type = {"Citron::CPUDevice", {NULL, release}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY};
static CPU *device(VALUE self) {
    CPU *d = rb_check_typeddata(self, &cpu_type);
    if (!d || d->busy)
        rb_raise(rb_eIOError, "CPU session closed or busy");
    return d;
}
static VALUE close_cpu(VALUE self) {
    if (RTYPEDDATA_DATA(self)) {
        release(device(self));
        RTYPEDDATA_DATA(self) = NULL;
    }
    return Qnil;
}

static int performance_cores(void) {
    int n;
    size_t size = sizeof(n);
    if (sysctlbyname("hw.perflevel0.physicalcpu", &n, &size, NULL, 0) == 0 && n > 0)
        return n;
    long online = sysconf(_SC_NPROCESSORS_ONLN);
    return online > 0 ? online : 1;
}

static VALUE cpu_threads(VALUE klass) { return INT2NUM(performance_cores()); }

static void set_schedule(CPU *d, const char *name) {
    if (!strcmp(name, "serial"))
        d->schedule = SERIAL;
    else if (d->nt > d->primary && !strcmp(name, "helpers"))
        d->schedule = HELPERS;
    else if (d->nt >= 2 && !strcmp(name, "static"))
        d->schedule = STATIC;
    else if (d->nt >= 2 && d->nt <= 32 && !strcmp(name, "dynamic"))
        d->schedule = DYNAMIC;
    else if (d->nt >= 2 && !strcmp(name, "rejoin"))
        d->schedule = REJOIN;
    else
        rb_raise(rb_eArgError, "invalid CPU expert schedule for %d threads", d->nt);
}

// Diagnostic replay changes the schedule between tokens. Time selection
// through the end of both branches on worker zero, excluding the merge.
static VALUE schedule_cpu(VALUE self, VALUE value) {
    const char *name = StringValueCStr(value);
    CPU *d = device(self);
    if (d->split_layers != 40)
        rb_raise(rb_eArgError, "expert replay requires 40 eligible Qwen4 layers");
    set_schedule(d, name);
    d->measure = 1;
    return value;
}

static VALUE force_pair_attention_cpu(VALUE self, VALUE value) {
    device(self)->force_pair_attention = RTEST(value);
    return value;
}

static VALUE ffn_ns_cpu(VALUE self) { return ULL2NUM(device(self)->ffn_ns); }

static VALUE ffn_layer_ns_cpu(VALUE self) {
    CPU *d = device(self);
    // Receive time includes polling and copying the result. It is part of
    // total branch time and can overlap other workers' projections.
    VALUE times = rb_ary_new_capa(40), receive = rb_ary_new_capa(40);
    for (int i = 0; i < 40; i++) {
        rb_ary_push(times, ULL2NUM(d->ffn_layer_ns[i]));
        rb_ary_push(receive, ULL2NUM(d->offload && d->gpu_count ? d->ffn_receive_ns[i] : 0));
    }
    return rb_ary_new_from_args(2, times, receive);
}

static void link_attention(Command *cmd, int total) {
    for (int i = 0; i < total; i++)
        if (cmd[i].op == OP_qk) {
            // The short sequence path writes a complete result directly.
            check(i + 2 < total && cmd[i + 1].op == OP_softmax && cmd[i + 2].op == OP_attend);
            Command *q = cmd + i;
            check(q[1].p[0] == q->p[3] && q[2].p[0] == q->p[3] && q[2].p[1] == q->p[1] && q[2].p[2] == q->p[2]);
            q->p[4] = q[2].p[3];
        }
}

// Allocate a device and its scheduling state. The caller provides weights
// and arena, then calls start_device.
static CPU *new_device(VALUE klass, VALUE *self, VALUE cap, VALUE threads, VALUE commands, VALUE prefix) {
    Check_Type(commands, T_ARRAY);
    check(RARRAY_LEN(commands) <= 4096);
    // Keep the barrier slots on separate cache lines.
    CPU *d = aligned_alloc(128, (sizeof(*d) + 127) / 128 * 128);
    if (!d)
        rb_memerror();
    memset(d, 0, sizeof(*d));
    atomic_init(&d->routed, 0);
    atomic_init(&d->next, 0);
    atomic_init(&d->shared, 0);
    atomic_init(&d->failed_at, NULL);

    pthread_mutex_init(&d->lock, NULL);
    pthread_cond_init(&d->branch, NULL);
    pthread_cond_init(&d->start, NULL);
    pthread_cond_init(&d->finish, NULL);
    *self = TypedData_Wrap_Struct(klass, &cpu_type, d);
    d->profile = getenv("CITRON_CPU_PROFILE") != NULL;
    d->nt = NUM2INT(threads);
    d->cap = NUM2INT(cap);
    d->total = RARRAY_LEN(commands);
    d->prompt = NUM2INT(prefix);
    check(d->nt >= 1 && d->nt <= 64 && d->cap >= 1 && d->cap <= 262144 && d->prompt >= 0 && d->prompt < d->total);
    int perf = performance_cores();
    d->primary = d->nt < perf ? d->nt : perf;
    d->workers = calloc(d->nt, sizeof(Worker));
    d->active = d->cmd = calloc(d->total, sizeof(Command));
    d->pool_scratch = malloc((d->cap + 3) / 4 * sizeof(uint32_t));
    if (!d->workers || !d->cmd || !d->pool_scratch)
        rb_memerror();
    const char *schedule = getenv("CITRON_CPU_FFN");
    if (schedule)
        set_schedule(d, schedule);
    else if (d->nt > d->primary)
        d->schedule = HELPERS;
    else if (d->nt == 8)
        d->schedule = REJOIN;
    return d;
}

// Compile the graph (packing weights unless they are shared and already in
// the CPU layout), then start the workers.
static void start_device(CPU *d, VALUE commands) {
    check(d->arena > 0 && d->arena <= UINT32_MAX);
    VALUE scratch = rb_str_new(NULL, 4 * 8192 * 4);
    for (int i = 0; i < d->total; i++)
        compile(d, d->cmd + i, rb_ary_entry(commands, i), d->shared_memory ? NULL : RSTRING_PTR(scratch));
    RB_GC_GUARD(scratch);
    for (int i = 0; i + 1 < d->total; i++) {
        Command *c = d->cmd + i;
        if (c->op == OP_rms && c->p[3] == 4 && c[1].op == OP_mv_q8_0 && c[1].p[3] == 8192 && c[1].p[1] == c->p[2])
            c->mix_q8 = c[1].mix_q8 = 1;
    }
    // IQ2 no longer gets a repacking pass. Read one byte per weight
    // page now to reduce page reclaims during sparse expert access.
    size_t page = getpagesize();
    for (size_t i = 0; i < d->bytes; i += page)
        (void)((volatile const uint8_t *)d->w)[i];
    link_attention(d->cmd, d->total);
    // Mark the Q4_K projections before MTP copies the target program.
    // Other weight types keep their original CPU kernels.
    for (int i = 0; i < d->prompt; i++) {
        Command *c = d->cmd + i;
        if (c->op == OP_mv_q4_k && c->p[3] == 2048 && c->p[4] == CITRON_QKV_ROWS)
            c->projection = d->split_layers + 1;
        c->split = i + MERGE < d->prompt && split_candidate(c);
        d->split_layers += c->split;
    }
    Command *head = d->cmd + d->total - 1;
    if (head->op == OP_mv_q4_k && head->p[3] == 2048 && head->p[4] == CITRON_VOCAB_ROWS)
        head->projection = CITRON_HEAD;
    if (d->nt == 1 || !d->split_layers)
        d->schedule = SERIAL;
    for (int i = 1; i < d->nt; i++) {
        Worker *w = d->workers + i;
        w->cpu = d;
        w->id = i;
        int err = pthread_create(&w->thread, NULL, worker_main, w);
        if (err)
            rb_syserr_fail(err, "starting CPU worker");
        d->created++;
    }
}

// A standalone device that reads and packs its own copy of the weights.
static VALUE open_cpu(VALUE klass, VALUE fdv, VALUE ranges, VALUE arena, VALUE cap, VALUE threads, VALUE commands,
                      VALUE prefix) {
    Check_Type(ranges, T_ARRAY);
    int fd = NUM2INT(fdv);
    check(RARRAY_LEN(ranges) % 2 == 0);
    VALUE self;
    CPU *d = new_device(klass, &self, cap, threads, commands, prefix);
    d->arena = NUM2SIZET(arena);
    for (long i = 0; i < RARRAY_LEN(ranges); i += 2) {
        size_t n = NUM2SIZET(rb_ary_entry(ranges, i + 1));
        check(n <= (1ULL << 34) - d->bytes);
        d->bytes += n;
    }
    check(d->arena > 0 && d->arena <= UINT32_MAX);
    d->w = malloc(d->bytes);
    d->a = calloc(1, d->arena);
    if (!d->w || !d->a)
        rb_memerror();
    if (fcntl(fd, F_NOCACHE, 1) < 0)
        rb_sys_fail("F_NOCACHE");
    size_t off = 0;
    for (long i = 0; i < RARRAY_LEN(ranges); i += 2) {
        off_t at = NUM2LL(rb_ary_entry(ranges, i));
        size_t n = NUM2SIZET(rb_ary_entry(ranges, i + 1));
        check(at >= 0 && n <= INT64_MAX - at && n <= d->bytes - off);
        while (n) {
            ssize_t got = pread(fd, (char *)d->w + off, n < (8 << 20) ? n : 8 << 20, at);
            if (got < 0 && errno == EINTR)
                continue;
            if (got < 0)
                rb_sys_fail("reading weights");
            if (!got)
                rb_raise(rb_eEOFError, "short CPU weight file");
            off += got;
            n -= got;
            at += got;
        }
    }
    check(off == d->bytes);
    start_device(d, commands);
    return self;
}

// Decode on the weights and arena of a Metal device. Metal prefills into the
// same memory, and its kernels read the CPU layout, so nothing is copied or
// packed. The Metal device stays alive as long as this one.
static VALUE attach_cpu(VALUE klass, VALUE metal, VALUE cap, VALUE threads, VALUE commands, VALUE prefix) {
    VALUE self;
    CPU *d = new_device(klass, &self, cap, threads, commands, prefix);
    void *w, *a;
    citron_metal_memory(metal, &w, &d->bytes, &a, &d->arena);
    d->w = w;
    d->a = a;
    d->shared_memory = 1;
    rb_ivar_set(self, rb_intern("@metal"), metal);
    start_device(d, commands);
    return self;
}

// A paired evaluation reuses the weights but still has two dot products.
// Estimate its cost at 1.5 singles. In half units a pair costs 3 and a
// single costs 2. Break ties by proximity to the target evaluation count.
static ExpertPlacement nearest_placement(double share, int pairs) {
    int singles = 2 * (8 - pairs);
    double target = share * (3 * pairs + 2 * singles) / 8;
    double best = INFINITY, tie = INFINITY;
    ExpertPlacement result = {0};
    for (int p = 0; p <= pairs; p++) {
        for (int s = 0; s <= singles; s++) {
            double error = fabs(3 * p + 2 * s - target);
            double distance = fabs(2 * p + s - 2 * share);
            if (error < best || (error == best && distance < tie)) {
                best = error;
                tie = distance;
                result = (ExpertPlacement){pairs - p, {p + s / 2, p + (s + 1) / 2}};
            }
        }
    }
    return result;
}

// Metal encodes all layers before routing. Reserve enough slots for the
// largest assignment and skip unused leading slots when publishing IDs.
static void set_split(CPU *d, double experts, int dense, int tuning) {
    d->metal_experts = experts;
    d->metal_dense = dense;
    d->tuning = tuning;
    d->dense_ns = 0;
    d->verifier_slots = 0;
    for (int i = 0; i <= 8; i++) {
        d->placement[i] = nearest_placement(experts, i);
        if (d->placement[i].gpu[1] > d->verifier_slots)
            d->verifier_slots = d->placement[i].gpu[1];
    }
}

static VALUE metal_experts_cpu(VALUE self) { return DBL2NUM(device(self)->metal_experts); }

// Change the next forward's split without rebuilding the Metal pipelines.
static VALUE set_metal_experts_cpu(VALUE self, VALUE count) {
    int n = NUM2INT(count);
    CPU *d = device(self);
    if (!d->hybrid || n < 0 || n > 8)
        rb_raise(rb_eArgError, "expected an active hybrid decoder and 0..8 Metal experts");
    set_split(d, n, n, 0);
    return count;
}

static VALUE configure_split(VALUE self, VALUE experts, VALUE dense, VALUE tuning) {
    CPU *d = device(self);
    double n = NUM2DBL(experts);
    int panels = NUM2INT(dense);
    check(d->hybrid && n >= 0 && n <= 8 && panels >= 0 && panels <= 8 && panels == NUM2DBL(dense));
    set_split(d, n, panels, RTEST(tuning));
    return Qnil;
}

static VALUE split_times(VALUE self) {
    CPU *d = device(self);
    return rb_ary_new_from_args(2, ULL2NUM(d->ffn_ns), ULL2NUM(d->dense_ns));
}

static VALUE enable_metal_experts(VALUE self, VALUE count, VALUE source) {
    CPU *d = device(self);
    int n = NUM2INT(count);
    if (n < 0 || n > 8)
        rb_raise(rb_eArgError, "expected 0..8 Metal experts");
    citron_hybrid_close(d->hybrid);
    d->hybrid = NULL;
    set_split(d, 0, 0, 0);
    if (!n)
        return Qtrue;
    if (!d->shared_memory || d->nt < 2 || d->split_layers != 40)
        return Qfalse;
    CitronExpertLayer layers[40];
    int l = 0;
    uint32_t kv = 0;
    int qkv = 0;
    for (int i = 0; i < d->prompt; i++) {
        const Command *c = d->cmd + i;
        if (c->projection) {
            if (qkv || kv)
                return Qfalse;
            qkv = 1;
        }
        if (c->op == OP_qk) {
            if (kv || qkv || !c->p[2])
                return Qfalse;
            kv = c->p[2];
        }
        if (!c->split)
            continue;
        const Command *gate = d->cmd + i + ROUTED_GATE, *down = d->cmd + i + ROUTED_DOWN;
        if (gate[1].op != gate->op || (gate->op != OP_mv_iq1_s && gate->op != OP_mv_iq1_m && gate->op != OP_mv_iq2_xxs) ||
            (down->op != OP_mv_iq2_xxs && down->op != OP_mv_iq2_xs))
            return Qfalse;
        layers[l++] = (CitronExpertLayer){
            gate->op == OP_mv_iq1_s ? "moe_gate_iq1_s" : gate->op == OP_mv_iq1_m ? "moe_gate_iq1_m" : "moe_gate_iq2_xxs",
            down->op == OP_mv_iq2_xxs ? "moe_down_iq2_xxs" : "moe_down_iq2_xs",
            gate->p[0], gate[1].p[0], down->p[0], kv, qkv};
        kv = qkv = 0;
    }
    if (kv || qkv)
        return Qfalse;
    d->hybrid = citron_hybrid_open(rb_ivar_get(self, rb_intern("@metal")), source, layers);
    if (!d->hybrid)
        return Qfalse;
    set_split(d, n, n, 0);
    return Qtrue;
}

// Save the anchor's live history in the graph's rollback region. KV entries
// are indexed by position so a rejected entry is overwritten on the next step.
static void checkpoint_extent(CPU *d, Command *c, int arg, size_t words) {
    size_t start = (size_t)c->p[arg] + c->p[arg == 4 ? 5 : 4];
    check(start <= UINT32_MAX);
    extent(d->arena, start, words * sizeof(float));
    c->save = 1;
}

static VALUE enable_mtp(VALUE self, VALUE second, VALUE draft, VALUE prefix) {
    CPU *d = device(self);
    Check_Type(second, T_ARRAY);
    Check_Type(draft, T_ARRAY);
    check(!d->verify && !d->draft && RARRAY_LEN(second) == d->total && RARRAY_LEN(draft) <= 256);
    int total = RARRAY_LEN(draft), prompt = NUM2INT(prefix);
    check(prompt > 0 && prompt < total);
    d->draft = calloc(total, sizeof(Command));
    d->verify = calloc(2 * d->total, sizeof(Command));
    if (!d->draft || !d->verify)
        rb_memerror();

    // Four slices of the joined input share eh_proj. The vocabulary
    // projection has already been packed in the target graph.
    VALUE scratch = rb_str_new(NULL, 4 * 8192 * 4);
    for (int i = 0; i < total; i++) {
        Command *c = d->draft + i;
        compile(d, c, rb_ary_entry(draft, i), NULL);
        if (c->op > OP_mv_iq2_xxs)
            continue;
        Command *previous = i == total - 1 ? d->cmd + d->total - 1 : i ? c - 1 : NULL;
        if (previous && previous->op == c->op && previous->p[0] == c->p[0]) {
            check(previous->p[3] == c->p[3] && previous->p[4] == c->p[4] && previous->p[5] == c->p[5]);
            continue;
        }
        check(i != total - 1);
        if (!d->shared_memory)
            pack_matrix(d, c, RSTRING_PTR(scratch));
    }
    RB_GC_GUARD(scratch);
    d->draft[total - 1].projection = d->cmd[d->total - 1].projection;
    link_attention(d->draft, total);

    // Interleave the two rows at command boundaries, keeping fused
    // expert branches and the short-context attention path contiguous.
    for (int i = 0; i < d->total;) {
        Command *a = d->verify + 2 * i;
        int count = d->cmd[i].split ? MERGE + 1 : d->cmd[i].op == OP_qk ? 3 : 1;
        check(i + count <= d->total);
        memcpy(a, d->cmd + i, count * sizeof(Command));
        for (int j = 0; j < count; j++) {
            Command *b = a + count + j;
            compile(d, b, rb_ary_entry(second, i + j), NULL);
            check(a[j].op == b->op);
            if (b->op == OP_qk)
                check(a[j].p[2] == b->p[2]);
            if (b->op <= OP_mv_iq2_xxs)
                check(a[j].p[0] == b->p[0] && a[j].p[3] == b->p[3] && a[j].p[4] == b->p[4] && a[j].p[5] == b->p[5]);
            b->second = 1;
            b->mix_q8 = a[j].mix_q8;
            if (b->mix_q8 && b->op == OP_rms)
                check(b->p[3] == 4);
        }
        a->paired = count == 1 && a->p[5] == 1 && a->p[4] >= 4 &&
                    (a->op == OP_mv_q4_k || a->op == OP_mv_q5_k || a->op == OP_mv_f32 ||
                     (a->op == OP_mv_q8_0 && a->mix_q8));
        if (a->split) {
            check(split_candidate(a + count));
            a[count].split = 1;
        }
        switch (a->op) {
        case OP_ple_conv: checkpoint_extent(d, a, 4, 8192 * 9); break;
        case OP_conv: checkpoint_extent(d, a, 2, 8192 * 3); break;
        case OP_delta_net:
            check(a->p[2] == a[1].p[2]);
            checkpoint_extent(d, a, 2, 4096 * 128);
            break;
        case OP_pool_keys: checkpoint_extent(d, a, 2, 512); break;
        default: break;
        }
        // Independent rows publish together at the second row's barrier.
        a->independent = count == 1 && !a->paired && !a->save;
        i += count;
    }
    link_attention(d->verify, 2 * d->total);
    d->draft_prompt = prompt;
    d->draft_total = total;
    return Qnil;
}

static VALUE run_unlocked(VALUE self) {
    const char *error = rb_thread_call_without_gvl(forward, RTYPEDDATA_DATA(self), NULL, NULL);
    if (error)
        rb_raise(rb_eRuntimeError, "%s", error);
    return Qnil;
}
static VALUE clear_busy(VALUE self) {
    CPU *d = RTYPEDDATA_DATA(self);
    d->probe = LIVE;
    d->active = d->cmd;
    d->busy = 0;
    return Qnil;
}
static VALUE launch(VALUE self, VALUE position, Command *program, int count, int width) {
    CPU *d = device(self);
    int pos = NUM2INT(position);
    check(count > 0 && pos >= 0 && pos <= d->cap - width);
    d->active = program;
    d->pos = pos;
    d->end = count;
    d->busy = 1;
    rb_ensure(run_unlocked, self, clear_busy, self);
    return Qnil;
}

static VALUE run_cpu(VALUE self, VALUE position, VALUE head) {
    CPU *d = device(self);
    return launch(self, position, d->cmd, RTEST(head) ? d->total : d->prompt, 1);
}
static VALUE draft_cpu(VALUE self, VALUE position, VALUE head) {
    CPU *d = device(self);
    return launch(self, position, d->draft, RTEST(head) ? d->draft_total : d->draft_prompt, 1);
}
static VALUE verify_cpu(VALUE self, VALUE position) {
    CPU *d = device(self);
    check(d->draft_total > 0);
    return launch(self, position, d->verify, 2 * d->total, 2);
}

// Opt-in instrumentation. Only control runs bypass graph operations.
// Keep the most recent expert IDs across counter resets.
static VALUE trace_reset(VALUE self) {
    CPU *d = device(self);
    check(d->split_layers == 40 && d->schedule != HELPERS && d->bytes >= (512UL << 20));
    if (!d->trace) {
        d->trace = calloc(d->total, sizeof(*d->trace));
        if (!d->trace)
            rb_memerror();
    }
    for (int i = 0; i < d->total; i++)
        d->trace[i].elapsed = d->trace[i].wait = 0;
    return Qnil;
}
static VALUE trace_data(VALUE self) {
    CPU *d = device(self);
    check(d->trace != NULL);
    VALUE result = rb_ary_new_capa(d->total);
    for (int i = 0; i < d->total; i++) {
        Command *c = d->cmd + i;
        size_t bytes = c->stride * c->p[4] * c->p[5];
        rb_ary_push(result,
                    rb_ary_new_from_args(3, ULL2NUM(d->trace[i].elapsed), ULL2NUM(d->trace[i].wait), SIZET2NUM(bytes)));
    }
    return result;
}
static VALUE probe_cpu(VALUE self, VALUE mode) {
    ID name = SYM2ID(mode);
    CPU *d = device(self);
    check(d->trace != NULL && d->schedule != HELPERS);
    if (name == rb_intern("empty"))
        d->probe = EMPTY;
    else if (name == rb_intern("scan"))
        d->probe = SCAN;
    else if (name == rb_intern("pack"))
        d->probe = PACK;
    else if (d->nt == 8 && name == rb_intern("tiled_iq"))
        d->probe = TILED_IQ;
    else if (d->nt == 8 && name == rb_intern("hot_iq"))
        d->probe = HOT_IQ;
    else if (name == rb_intern("flat_dense"))
        d->probe = FLAT_DENSE;
    else if (name == rb_intern("flat_iq"))
        d->probe = FLAT_IQ;
    else if (name == rb_intern("stream"))
        d->probe = STREAM;
    else
        rb_raise(rb_eArgError, "unknown CPU probe");
    d->end = d->total;
    d->busy = 1;
    return rb_ensure(run_unlocked, self, clear_busy, self);
}

static char *region(VALUE self, VALUE offset, size_t size) {
    CPU *d = device(self);
    size_t off = NUM2SIZET(offset);
    check(off <= d->arena && size <= d->arena - off);
    return (char *)d->a + off;
}
static VALUE read_cpu(VALUE self, VALUE offset, VALUE size) {
    size_t n = NUM2SIZET(size);
    return rb_str_new(region(self, offset, n), n);
}
static VALUE write_cpu(VALUE self, VALUE offset, VALUE data) {
    StringValue(data);
    size_t n = RSTRING_LEN(data);
    memcpy(region(self, offset, n), RSTRING_PTR(data), n);
    return Qnil;
}
static VALUE copy_cpu(VALUE self, VALUE dest, VALUE src, VALUE size) {
    size_t n = NUM2SIZET(size);
    memmove(region(self, dest, n), region(self, src, n), n);
    return Qnil;
}
static VALUE candidates_cpu(VALUE self, VALUE offset, VALUE count, VALUE width, VALUE history, VALUE presence,
                            VALUE repetition) {
    unsigned n = NUM2UINT(count), k = NUM2UINT(width);
    check(k && k <= 64 && k <= n && NUM2SIZET(offset) % 4 == 0);
    return citron_candidates((float *)region(self, offset, n * sizeof(float)), n, k, history, presence, repetition);
}
static VALUE wait_cpu(VALUE self) { return Qnil; }

// Pack matrices into the CPU layout in place, for a weight buffer the CPU
// shares with Metal. Each entry is [word offset, type, rows, cols, routed].
// Work splits into runs of four-row groups (or IQ1 blocks) across cores.
enum { PACK_Q4_K, PACK_Q5_K, PACK_Q8_0, PACK_F32, PACK_BF16, PACK_IQ1_S, PACK_IQ1_M };
typedef struct {
    char *w;
    int kind, rows, cols;
} PackJob;

static size_t pack_row_bytes(int kind, int cols) {
    static const size_t per256[] = {sizeof(block_q4_K), sizeof(block_q5_K), 8 * sizeof(block_q8_0), 1024, 512,
                                    sizeof(block_iq1_s), sizeof(block_iq1_m)};
    return cols / 256 * per256[kind];
}

static void pack_job(const PackJob *j, void *tmp) {
    size_t row = pack_row_bytes(j->kind, j->cols);
    switch (j->kind) {
    case PACK_Q4_K:
    case PACK_Q5_K:
        k_pack(j->w, j->rows, j->cols / 256, tmp, j->kind == PACK_Q5_K);
        break;
    case PACK_Q8_0:
        q8_pack(j->w, j->rows, j->cols / 32, tmp);
        break;
    case PACK_F32:
    case PACK_BF16:
        interleave(j->w, j->rows, row, tmp);
        break;
    case PACK_IQ1_S:
        iq1_s_pack((block_iq1_s *)j->w, (size_t)j->rows * (j->cols / 256));
        break;
    case PACK_IQ1_M:
        iq1_m_pack((block_iq1_m *)j->w, (size_t)j->rows * (j->cols / 256));
        break;
    }
}

void citron_pack_weights(char *base, size_t bytes, VALUE list) {
    static const char *types[] = {"Q4_K", "Q5_K", "Q8_0", "F32", "BF16", "IQ1_S", "IQ1_M"};
    Check_Type(list, T_ARRAY);
    size_t count = 0, cap = 1024;
    PackJob *jobs = malloc(cap * sizeof(PackJob));
    if (!jobs)
        rb_memerror();
    for (long i = 0; i < RARRAY_LEN(list); i++) {
        VALUE e = rb_ary_entry(list, i);
        Check_Type(e, T_ARRAY);
        VALUE name = rb_ary_entry(e, 1);
        const char *type = StringValueCStr(name);
        int kind = 0;
        while (kind < 7 && strcmp(type, types[kind]))
            kind++;
        if (kind == 7)
            continue;
        size_t offset = NUM2SIZET(rb_ary_entry(e, 0)) * 4;
        int rows = NUM2INT(rb_ary_entry(e, 2)), cols = NUM2INT(rb_ary_entry(e, 3));
        if (RTEST(rb_ary_entry(e, 4)))
            rows *= 256;
        if (cols < 256 || cols % 256 || rows < 1 || (rows % 4 && !(kind == PACK_F32 && rows == 1))) {
            free(jobs);
            rb_raise(rb_eArgError, "cannot pack a %s matrix of %d x %d", type, rows, cols);
        }
        size_t row = pack_row_bytes(kind, cols);
        if (offset > bytes || (size_t)rows * row > bytes - offset) {
            free(jobs);
            rb_raise(rb_eArgError, "packed matrix outside the weights");
        }
        // Runs of 256 rows (a multiple of four) keep the cores busy.
        for (int r = 0; r < rows; r += 256) {
            if (count == cap) {
                PackJob *more = realloc(jobs, (cap *= 2) * sizeof(PackJob));
                if (!more) {
                    free(jobs);
                    rb_memerror();
                }
                jobs = more;
            }
            jobs[count++] = (PackJob){base + offset + (size_t)r * row, kind, rows - r < 256 ? rows - r : 256, cols};
        }
    }
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
      void *tmp = malloc(4 * 8192 * 4);
      if (!tmp)
          abort();
      pack_job(jobs + i, tmp);
      free(tmp);
    });
    free(jobs);
}

void citron_init_cpu(VALUE citron) {
    iq1_table(iq1);
    iq2_table(iq2);
    VALUE klass = rb_define_class_under(citron, "CPUDevice", rb_cObject);
    rb_undef_alloc_func(klass);
    rb_define_singleton_method(klass, "performance_cores", cpu_threads, 0);
    rb_define_singleton_method(klass, "open", open_cpu, 7);
    rb_define_singleton_method(klass, "attach", attach_cpu, 5);
    rb_define_method(klass, "close", close_cpu, 0);
    rb_define_method(klass, "read", read_cpu, 2);
    rb_define_method(klass, "write", write_cpu, 2);
    rb_define_method(klass, "candidates", candidates_cpu, 6);
    rb_define_method(klass, "force_pair_attention=", force_pair_attention_cpu, 1);
    rb_define_method(klass, "ffn_ns", ffn_ns_cpu, 0);
    rb_define_method(klass, "ffn_layer_ns", ffn_layer_ns_cpu, 0);
    rb_define_method(klass, "enable_metal_experts", enable_metal_experts, 2);
    rb_define_method(klass, "configure_split", configure_split, 3);
    rb_define_method(klass, "split_times", split_times, 0);
    rb_define_method(klass, "metal_experts", metal_experts_cpu, 0);
    rb_define_method(klass, "metal_experts=", set_metal_experts_cpu, 1);
    rb_define_method(klass, "ffn_schedule=", schedule_cpu, 1);
    rb_define_method(klass, "trace_reset", trace_reset, 0);
    rb_define_method(klass, "trace_data", trace_data, 0);
    rb_define_method(klass, "probe", probe_cpu, 1);
    rb_define_method(klass, "enable_mtp", enable_mtp, 3);
    rb_define_method(klass, "draft", draft_cpu, 2);
    rb_define_method(klass, "verify", verify_cpu, 1);
    rb_define_method(klass, "copy", copy_cpu, 3);
    rb_define_method(klass, "run", run_cpu, 2);
    rb_define_method(klass, "wait", wait_cpu, 0);
}
#else
void citron_init_cpu(VALUE citron) {}
void citron_pack_weights(char *base, size_t bytes, VALUE list) { rb_raise(rb_eNotImpError, "CPU layout needs ARM dot product"); }
#endif
