// Single-token IQ projections for ARM64 with dot product instructions.
// The lookup table is shared by all matrices of the same type.
#pragma once
#define GGML_COMMON_IMPL_C
#include "ggml-common.h"

static inline uint64_t load64(const void *p) {
    uint64_t v;
    memcpy(&v, p, 8);
    return v;
}

// Small sign and magnitude codebooks stay hot in L1.
static void iq2_table(int8x8_t *table) {
    for (int sign = 0; sign < 128; sign++)
        table[sign] = vreinterpret_s8_u64(vcreate_u64(ksigns64[sign])) | 1;
}

// A lane of the result is one complete dot product. Apply four
// independent sub-block scales with a single vector multiply-add.
static inline int32x4_t iq_reduce4(const int32x4_t d[4]) {
    return vpaddq_s32(vpaddq_s32(d[0], d[1]), vpaddq_s32(d[2], d[3]));
}

// Load the eight coefficients as a D register, including the upper
// half of each pair. Scalar grid loads can turn into lane loads here.
static inline int32x4_t signed_dot(const uint64_t *grid, const int8x8_t *signs, unsigned m0, unsigned m1, unsigned s0,
                                   unsigned s1, const int8_t *x) {
    int8x16_t q = vcombine_s8(vld1_s8((const int8_t *)(grid + m0)), vld1_s8((const int8_t *)(grid + m1)));
    int8x16_t sign = vcombine_s8(signs[s0], signs[s1]);
    return vdotq_s32(vdupq_n_s32(0), vmulq_s8(q, sign), vld1q_s8(x));
}

static inline int32x4_t iq2_xs_partial(const block_iq2_xs *w, const block_q8_K *x, const int8x8_t *table, int t,
                                       int32x4_t sum, uint8x8_t sc) {
    int32x4_t dots[4];
    int16x8_t sub = widen8(1 + 2 * sc);
    int32x4_t scale = widen4(t % 2 ? vget_high_s16(sub) : vget_low_s16(sub));
#pragma clang loop unroll(full)
    for (int i = 0; i < 2; i++) {
        int g = 2 * t + i;
        uint64_t v = load64(w->qs + 4 * g);
        dots[i * 2] = signed_dot(iq2xs_grid, table, v & 511, (v >> 16) & 511, (v >> 9) & 127, (v >> 25) & 127,
                                 x->qs + 32 * g);
        dots[i * 2 + 1] = signed_dot(iq2xs_grid, table, (v >> 32) & 511, (v >> 48) & 511, (v >> 41) & 127, v >> 57,
                                     x->qs + 32 * g + 16);
    }
    return vmlaq_s32(sum, iq_reduce4(dots), scale);
}

static inline float iq2_xs_block(const block_iq2_xs *w, const block_q8_K *x, float acc, const int8x8_t *table) {
    int32x4_t sum = vdupq_n_s32(0);
    uint8x8_t sc = vld1_u8(w->scales);
    uint8x8x2_t zip = vzip_u8(sc & 15, sc >> 4);
#pragma clang loop unroll_count(2)
    for (int t = 0; t < 4; t++)
        sum = iq2_xs_partial(w, x, table, t, sum, zip.val[t / 2]);
    return fmaf(half_value(w->d) * x->d, vaddvq_s32(sum) * 0.125f, acc);
}

// The paired kernels use the same partial sums as a single projection.
// Alternate gate and up every four scales so they reuse activation loads
// and independent table lookups can overlap. Keep the outer loop rolled
// to limit register pressure.
//
// The native GGUF group holds four magnitude bytes, four 7-bit sign
// indices, and a shared scale. Reuse one load for all nine fields.
static inline int32x4_t iq2_xxs_partial(const block_iq2_xxs *w, const block_q8_K *x, const int8x8_t *table, int t,
                                        int32x4_t sum) {
    int32x4_t dots[4];
    int32_t scales[4];
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
        int g = t + i;
        uint64_t v = load64(w->qs + 4 * g);
        const int8_t *in = x->qs + 32 * g;
        int32x4_t lo = signed_dot(iq2xxs_grid, table, v & 255, (v >> 8) & 255, (v >> 32) & 127, (v >> 39) & 127, in);
        int32x4_t hi =
            signed_dot(iq2xxs_grid, table, (v >> 16) & 255, (v >> 24) & 255, (v >> 46) & 127, (v >> 53) & 127, in + 16);
        dots[i] = lo + hi;
        scales[i] = 1 + 2 * (v >> 60);
    }
    return vmlaq_s32(sum, iq_reduce4(dots), vld1q_s32(scales));
}

static inline float iq2_xxs_block(const block_iq2_xxs *w, const block_q8_K *x, float acc, const int8x8_t *table) {
    int32x4_t sum = vdupq_n_s32(0);
#pragma clang loop unroll_count(1)
    for (int t = 0; t < 8; t += 4)
        sum = iq2_xxs_partial(w, x, table, t, sum);
    return fmaf(half_value(w->d) * x->d, vaddvq_s32(sum) * 0.125f, acc);
}

static inline float32x2_t iq2_xxs_pair(const block_iq2_xxs *g, const block_iq2_xxs *u, const block_q8_K *x,
                                       float32x2_t acc, const int8x8_t *table) {
    int32x4_t gsum = {0}, usum = {0};
#pragma clang loop unroll_count(1)
    for (int t = 0; t < 8; t += 4) {
        gsum = iq2_xxs_partial(g, x, table, t, gsum);
        usum = iq2_xxs_partial(u, x, table, t, usum);
    }
    acc[0] = fmaf(half_value(g->d) * x->d, vaddvq_s32(gsum) * 0.125f, acc[0]);
    acc[1] = fmaf(half_value(u->d) * x->d, vaddvq_s32(usum) * 0.125f, acc[1]);
    return acc;
}

#define IQ_MATVEC(name)                                                                                                \
    static void name##_matvec(int rows, int blocks, const block_##name *restrict w, const block_q8_K *restrict x,      \
                              float *restrict out, const int8x8_t *table) {                                            \
        for (int r = 0; r < rows; r++) {                                                                               \
            float sum = 0;                                                                                             \
            for (int b = 0; b < blocks; b++)                                                                           \
                sum = name##_block(w++, x + b, sum, table);                                                            \
            out[r] = sum;                                                                                              \
        }                                                                                                              \
    }
IQ_MATVEC(iq2_xs)

static void iq2_xxs_matvec(int rows, int blocks, const block_iq2_xxs *restrict w, const block_q8_K *restrict x,
                           float *restrict out, const int8x8_t *table) {
    // The 512-column down projection has two blocks per row. Pair adjacent
    // rows just as we pair gate and up, reusing x in the same block order.
    if (blocks == 2) {
        for (; rows >= 2; rows -= 2, w += 4, out += 2) {
            float32x2_t sum = {0};
            for (int b = 0; b < 2; b++)
                sum = iq2_xxs_pair(w + b, w + 2 + b, x + b, sum, table);
            vst1_f32(out, sum);
        }
    }
    for (int r = 0; r < rows; r++) {
        float sum = 0;
        for (int b = 0; b < blocks; b++)
            sum = iq2_xxs_block(w++, x + b, sum, table);
        out[r] = sum;
    }
}

// IQ1 uses a ternary grid and a signed 1/8 correction. Store both cases
// exactly in 32 KiB, with a common factor of 1/8 outside the integer sum.
static void iq1_table(int8x8_t *table) {
    for (int i = 0; i < 2048; i++) {
        int8x8_t q = vreinterpret_s8_u64(vcreate_u64(iq1s_grid[i])) * 8;
        table[i] = q + 1;
        table[2048 + i] = q - 1;
    }
}

static inline int32x4_t lookup_dot(const int8x8_t *table, unsigned lo, unsigned hi, const int8_t *x) {
    return vdotq_s32(vdupq_n_s32(0), vcombine_s8(table[lo], table[hi]), vld1q_s8(x));
}

// Each pair of IQ1_S groups packs into 11 bytes. Store the scale
// and correction nibbles for groups i and i+4 in the same byte.
static void iq1_s_pack(block_iq1_s *weights, size_t n) {
    for (size_t i = 0; i < n; i++) {
        block_iq1_s old = weights[i];
        uint8_t *p = (uint8_t *)(weights + i) + 2;
        for (int j = 0; j < 4; j++)
            p[j] = (old.qh[j] >> 12) | ((old.qh[j + 4] >> 8) & 240);
        for (int j = 0; j < 4; j++) {
            uint64_t code[2] = {0};
            for (int k = 0; k < 2; k++) {
                int g = 2 * j + k;
                for (int m = 0; m < 4; m++) {
                    uint64_t idx = old.qs[4 * g + m] | (((old.qh[g] >> (3 * m)) & 7) << 8);
                    code[k] |= idx << (11 * m);
                }
            }
            uint8_t *pair = p + 4 + j * 11;
            memcpy(pair, code, 5);
            uint64_t high = (code[0] >> 40) | (code[1] << 4);
            memcpy(pair + 5, &high, 6);
        }
    }
}

static inline int32x4_t iq1_s_bias(const block_iq1_s *w, const block_q8_K *x, int16x8_t *scale) {
    // Use the +1 grid throughout. For the -1 case correct the sum
    // once per group using the existing 16-element activation sums.
    uint32_t meta;
    memcpy(&meta, (const char *)w + 2, 4);
    uint8x8_t nibble = vreinterpret_u8_u64(vcreate_u64((uint64_t)meta | ((uint64_t)(meta >> 4) << 32)));
    *scale = widen8(1 + 2 * (nibble & 7));
    int16x8_t bias = vpaddq_s16(vld1q_s16(x->bsums), vld1q_s16(x->bsums + 8));
    // The correction fits in int16 (32 * 128 * 2). Widen before scaling.
    bias *= -widen8((nibble & 8) >> 2);
    int32x4_t sum = vmull_s16(vget_low_s16(bias), vget_low_s16(*scale));
    return vmlal_high_s16(sum, bias, *scale);
}

static inline int32x4_t iq1_s_partial(const block_iq1_s *w, const block_q8_K *x, const int8x8_t *table, int t,
                                      int32x4_t sum, int16x8_t scale) {
    int32x4_t dots[4];
#pragma clang loop unroll(full)
    for (int i = 0; i < 4; i++) {
        // Overlap the previous two bytes, staying inside the block.
        uint64_t v = load64((const char *)w + 4 + 22 * t + 11 * i / 2) >> (16 + 4 * (i & 1));
        const int8_t *in = x->qs + t * 128 + i * 32;
        int32x4_t lo = lookup_dot(table, v & 2047, (v >> 11) & 2047, in);
        int32x4_t hi = lookup_dot(table, (v >> 22) & 2047, (v >> 33) & 2047, in + 16);
        dots[i] = lo + hi;
    }
    return vmlaq_s32(sum, iq_reduce4(dots), widen4(t ? vget_high_s16(scale) : vget_low_s16(scale)));
}

static inline float iq1_s_block(const block_iq1_s *w, const block_q8_K *x, float acc, const int8x8_t *table) {
    int16x8_t scale;
    int32x4_t sum = iq1_s_bias(w, x, &scale);
#pragma clang loop unroll_count(1)
    for (int t = 0; t < 2; t++)
        sum = iq1_s_partial(w, x, table, t, sum, scale);
    return fmaf(half_value(w->d) * x->d, vaddvq_s32(sum) * 0.125f, acc);
}

static inline float32x2_t iq1_s_pair(const block_iq1_s *g, const block_iq1_s *u, const block_q8_K *x, float32x2_t acc,
                                     const int8x8_t *table) {
    int16x8_t gscale, uscale;
    int32x4_t gsum = iq1_s_bias(g, x, &gscale);
    int32x4_t usum = iq1_s_bias(u, x, &uscale);
#pragma clang loop unroll_count(1)
    for (int t = 0; t < 2; t++) {
        gsum = iq1_s_partial(g, x, table, t, gsum, gscale);
        usum = iq1_s_partial(u, x, table, t, usum, uscale);
    }
    acc[0] = fmaf(half_value(g->d) * x->d, vaddvq_s32(gsum) * 0.125f, acc[0]);
    acc[1] = fmaf(half_value(u->d) * x->d, vaddvq_s32(usum) * 0.125f, acc[1]);
    return acc;
}

typedef struct {
    uint16_t d;
    uint8_t scales[6], codes[48];
} IQ1M;
_Static_assert(sizeof(IQ1M) == sizeof(block_iq1_m), "IQ1_M size");

static void iq1_m_pack(block_iq1_m *weights, size_t n) {
    for (size_t i = 0; i < n; i++) {
        const block_iq1_m *w = weights + i;
        uint16_t scales[4];
        memcpy(scales, w->scales, 8);
        IQ1M p = {0};
        uint64_t sc = 0;
        for (int j = 0; j < 4; j++) {
            p.d |= (scales[j] >> 12) << (4 * j);
            sc |= (uint64_t)(scales[j] & 4095) << (12 * j);
        }
        memcpy(p.scales, &sc, 6);
        for (int g = 0; g < 8; g++) {
            uint64_t word = 0;
            for (int j = 0; j < 4; j++) {
                unsigned high = (w->qh[2 * g + j / 2] >> (4 * (j % 2))) & 15;
                word |= (uint64_t)(w->qs[4 * g + j] | (high << 8)) << (12 * j);
            }
            memcpy(p.codes + 6 * g, &word, 6);
        }
        memcpy(weights + i, &p, sizeof(p));
    }
}

static inline int32x4_t iq1_m_partial(const block_iq1_m *w, const block_q8_K *x, const int8x8_t *table, int t,
                                      int32x4_t sum, uint64_t header) {
    int32x4_t dots[4];
    int32_t scales[4];
    for (int k = 0; k < 4; k++)
        scales[k] = 1 + 2 * ((header >> (16 + 12 * t + 3 * k)) & 7);
    int32x4_t scale = vld1q_s32(scales);
    for (int i = 0; i < 2; i++) {
        int g = 2 * t + i;
        uint64_t v = load64((const char *)w + 6 + 6 * g);
        dots[i * 2] = lookup_dot(table, (v >> 16) & 4095, (v >> 28) & 4095, x->qs + 32 * g);
        dots[i * 2 + 1] = lookup_dot(table, (v >> 40) & 4095, v >> 52, x->qs + 32 * g + 16);
    }
    return vmlaq_s32(sum, iq_reduce4(dots), scale);
}

static inline float iq1_m_block(const block_iq1_m *w, const block_q8_K *x, float acc, const int8x8_t *table) {
    uint64_t header = load64(w);
    int32x4_t sum = vdupq_n_s32(0);
#pragma clang loop unroll_count(2)
    for (int t = 0; t < 4; t++)
        sum = iq1_m_partial(w, x, table, t, sum, header);
    return fmaf(half_value((uint16_t)header) * x->d, vaddvq_s32(sum) * 0.125f, acc);
}

static inline float32x2_t iq1_m_pair(const block_iq1_m *g, const block_iq1_m *u, const block_q8_K *x, float32x2_t acc,
                                     const int8x8_t *table) {
    uint64_t gheader = load64(g), uheader = load64(u);
    int32x4_t gsum = {0}, usum = {0};
#pragma clang loop unroll_count(1)
    for (int t = 0; t < 4; t++) {
        gsum = iq1_m_partial(g, x, table, t, gsum, gheader);
        usum = iq1_m_partial(u, x, table, t, usum, uheader);
    }
    acc[0] = fmaf(half_value((uint16_t)gheader) * x->d, vaddvq_s32(gsum) * 0.125f, acc[0]);
    acc[1] = fmaf(half_value((uint16_t)uheader) * x->d, vaddvq_s32(usum) * 0.125f, acc[1]);
    return acc;
}

IQ_MATVEC(iq1_s)
IQ_MATVEC(iq1_m)
#undef IQ_MATVEC

// Two verifier inputs against the same block. Keep the partial sums
// adjacent so the inlined grid lookups feed both sets of dot products.
static inline float32x2_t iq1_s_verify(const block_iq1_s *w, const block_q8_K *x, const block_q8_K *y,
                                        float32x2_t acc, const int8x8_t *table) {
    int16x8_t scale;
    int32x4_t a = iq1_s_bias(w, x, &scale), b = iq1_s_bias(w, y, &scale);
#pragma clang loop unroll_count(1)
    for (int t = 0; t < 2; t++) {
        a = iq1_s_partial(w, x, table, t, a, scale);
        b = iq1_s_partial(w, y, table, t, b, scale);
    }
    acc[0] = fmaf(half_value(w->d) * x->d, vaddvq_s32(a) * 0.125f, acc[0]);
    acc[1] = fmaf(half_value(w->d) * y->d, vaddvq_s32(b) * 0.125f, acc[1]);
    return acc;
}

static inline float32x2_t iq1_m_verify(const block_iq1_m *w, const block_q8_K *x, const block_q8_K *y,
                                        float32x2_t acc, const int8x8_t *table) {
    uint64_t header = load64(w);
    int32x4_t a = {0}, b = {0};
#pragma clang loop unroll_count(1)
    for (int t = 0; t < 4; t++) {
        a = iq1_m_partial(w, x, table, t, a, header);
        b = iq1_m_partial(w, y, table, t, b, header);
    }
    acc[0] = fmaf(half_value((uint16_t)header) * x->d, vaddvq_s32(a) * 0.125f, acc[0]);
    acc[1] = fmaf(half_value((uint16_t)header) * y->d, vaddvq_s32(b) * 0.125f, acc[1]);
    return acc;
}

static inline float32x2_t iq2_xxs_verify(const block_iq2_xxs *w, const block_q8_K *x, const block_q8_K *y,
                                        float32x2_t acc, const int8x8_t *table) {
    int32x4_t a = {0}, b = {0};
#pragma clang loop unroll_count(1)
    for (int t = 0; t < 8; t += 4) {
        a = iq2_xxs_partial(w, x, table, t, a);
        b = iq2_xxs_partial(w, y, table, t, b);
    }
    acc[0] = fmaf(half_value(w->d) * x->d, vaddvq_s32(a) * 0.125f, acc[0]);
    acc[1] = fmaf(half_value(w->d) * y->d, vaddvq_s32(b) * 0.125f, acc[1]);
    return acc;
}

static inline float32x2_t iq2_xs_verify(const block_iq2_xs *w, const block_q8_K *x, const block_q8_K *y,
                                        float32x2_t acc, const int8x8_t *table) {
    uint8x8_t sc = vld1_u8(w->scales);
    uint8x8x2_t zip = vzip_u8(sc & 15, sc >> 4);
    int32x4_t a = {0}, b = {0};
#pragma clang loop unroll_count(1)
    for (int t = 0; t < 4; t++) {
        a = iq2_xs_partial(w, x, table, t, a, zip.val[t / 2]);
        b = iq2_xs_partial(w, y, table, t, b, zip.val[t / 2]);
    }
    acc[0] = fmaf(half_value(w->d) * x->d, vaddvq_s32(a) * 0.125f, acc[0]);
    acc[1] = fmaf(half_value(w->d) * y->d, vaddvq_s32(b) * 0.125f, acc[1]);
    return acc;
}
