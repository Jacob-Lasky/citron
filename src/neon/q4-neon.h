// Lossless 4-row Q4_K panel. Each SDOT lane accumulates one output row.
// Each block uses exactly the original 4 * 144 bytes, including metadata.
#pragma once
#include <arm_neon.h>
#include <string.h>
#define GGML_COMMON_DECL_C
#include "ggml-common.h"

typedef struct {
    uint16_t d[4], dmin[4];
    uint8_t scale[16], min[16], extra[16];
    uint8_t qs[4][8][16];
} Q4Panel;
_Static_assert(sizeof(Q4Panel) == 4 * sizeof(block_q4_K), "panel size");

typedef struct {
    Q4Panel low;
    uint8_t high[8][16];
} Q5Panel;
_Static_assert(sizeof(Q5Panel) == 4 * sizeof(block_q5_K), "Q5 panel size");

// Interleave the four rows in-place, using scratch for just this row group.
static void k_pack(void *weights, int rows, int blocks, void *tmp, int five) {
    size_t size = five ? sizeof(block_q5_K) : sizeof(block_q4_K);
    for (int r = 0; r < rows; r += 4) {
        char *src = (char *)weights + size * r * blocks;
        for (int b = 0; b < blocks; b++) {
            Q5Panel *panel = five ? (Q5Panel *)tmp + b : NULL;
            Q4Panel *p = five ? &panel->low : (Q4Panel *)tmp + b;
            for (int i = 0; i < 4; i++) {
                // Both block types have identical scale and minimum metadata.
                const uint8_t *w = (const uint8_t *)src + size * (i * blocks + b);
                memcpy(p->d + i, w, 2);
                memcpy(p->dmin + i, w + 2, 2);
                for (int j = 0; j < 4; j++) {
                    p->scale[4 * j + i] = w[4 + j];
                    p->min[4 * j + i] = w[8 + j];
                    p->extra[4 * j + i] = w[12 + j];
                    if (!five) {
                        for (int k = 0; k < 8; k++)
                            memcpy(p->qs[j][k] + 4 * i, w + 16 + 32 * j + 4 * k, 4);
                        continue;
                    }
                    // Pack eight five-bit fields into five byte planes for each lane.
                    for (int h = 0; h < 2; h++)
                        for (int u = 0; u < 4; u++) {
                            uint64_t bits = 0;
                            for (int k = 0; k < 8; k++) {
                                uint32_t q = (w[48 + 32 * j + 4 * k + u] >> (4 * h)) & 15;
                                q |= ((w[16 + 4 * k + u] >> (2 * j + h)) & 1) << 4;
                                bits |= (uint64_t)q << (5 * k);
                            }
                            for (int k = 0; k < 4; k++)
                                p->qs[j][4 * h + k][4 * i + u] = bits >> (8 * k);
                            panel->high[2 * j + h][4 * i + u] = bits >> 32;
                        }
                }
            }
        }
        memcpy(src, tmp, 4 * blocks * size);
    }
}

static inline int16x8_t widen8(uint8x8_t v) { return vreinterpretq_s16_u16(vmovl_u8(v)); }

static inline int32x4_t widen4(int16x4_t v) { return vmovl_s16(v); }

static inline int32x4_t k_dot16(int32x4_t sum, int8x16x4_t q, const int8_t *x) {
    int8x16_t v = vld1q_s8(x);
    sum = vdotq_laneq_s32(sum, q.val[0], v, 0);
    sum = vdotq_laneq_s32(sum, q.val[1], v, 1);
    sum = vdotq_laneq_s32(sum, q.val[2], v, 2);
    return vdotq_laneq_s32(sum, q.val[3], v, 3);
}

static inline void dot5(const uint8_t planes[][16], const uint8_t *top, const block_q8_K *const x[], int n, int offset,
                        int32x4_t dot[]) {
    uint8x16_t a = vld1q_u8(planes[0]), b = vld1q_u8(planes[1]), c = vld1q_u8(planes[2]), d = vld1q_u8(planes[3]),
               e = vld1q_u8(top);
    int8x16x4_t lo, hi;
    lo.val[0] = vreinterpretq_s8_u8(a & 31);
    lo.val[1] = vreinterpretq_s8_u8(vsriq_n_u8(b << 3, a, 5) & 31);
    lo.val[2] = vreinterpretq_s8_u8((b >> 2) & 31);
    lo.val[3] = vreinterpretq_s8_u8(vsriq_n_u8(c << 1, b, 7) & 31);
    hi.val[0] = vreinterpretq_s8_u8(vsriq_n_u8(d << 4, c, 4) & 31);
    hi.val[1] = vreinterpretq_s8_u8((d >> 1) & 31);
    hi.val[2] = vreinterpretq_s8_u8(vsriq_n_u8(e << 2, d, 6) & 31);
    hi.val[3] = vreinterpretq_s8_u8(e >> 3);
    for (int i = 0; i < n; i++) {
        const int8_t *in = x[i]->qs + offset;
        dot[i] = k_dot16(k_dot16(vdupq_n_s32(0), lo, in), hi, in + 16);
    }
}

// Decode each weight group once for one input or both verifier inputs.
// The optional second input and high planes are known at each call site.
static inline __attribute__((always_inline)) void k_block(const Q4Panel *p, const uint8_t (*high)[16],
                                                           const block_q8_K *first, const block_q8_K *second,
                                                           float32x4_t *sum) {
    const block_q8_K *x[] = {first, second};
    int n = second ? 2 : 1;
    uint8x16_t a = vld1q_u8(p->scale);
    uint8x16_t b = vld1q_u8(p->min);
    uint8x16_t e = vld1q_u8(p->extra);
    uint8x16_t s0 = a & 63, s1 = (e & 15) | ((a >> 2) & 48);
    uint8x16_t m0 = b & 63, m1 = (e >> 4) | ((b >> 2) & 48);
    int16x8_t mins[] = {widen8(vget_low_u8(m0)), widen8(vget_high_u8(m0)), widen8(vget_low_u8(m1)),
                        widen8(vget_high_u8(m1))};
    int16x8_t scales[] = {widen8(vget_low_u8(s0)), widen8(vget_high_u8(s0)), widen8(vget_low_u8(s1)),
                          widen8(vget_high_u8(s1))};
    int16x8_t sx[2];
    int32x4_t bias[2] = {0}, dots[2] = {0};
    for (int i = 0; i < n; i++)
        sx[i] = vpaddq_s16(vld1q_s16(x[i]->bsums), vld1q_s16(x[i]->bsums + 8));
#pragma clang loop unroll(full)
    for (int j = 0; j < 4; j++) {
        int32x4_t lo[2] = {0}, hi[2] = {0};
        if (high) {
            dot5(p->qs[j], high[2 * j], x, n, 64 * j, lo);
            dot5(p->qs[j] + 4, high[2 * j + 1], x, n, 64 * j + 32, hi);
        } else {
            for (int k = 0; k < 8; k += 4) {
                int8x16x4_t low, upper;
                for (int lane = 0; lane < 4; lane++) {
                    uint8x16_t q = vld1q_u8(p->qs[j][k + lane]);
                    low.val[lane] = vreinterpretq_s8_u8(q & 15);
                    upper.val[lane] = vreinterpretq_s8_u8(q >> 4);
                }
                for (int i = 0; i < n; i++) {
                    const int8_t *in = x[i]->qs + 64 * j + 4 * k;
                    lo[i] = k_dot16(lo[i], low, in);
                    hi[i] = k_dot16(hi[i], upper, in + 32);
                }
            }
        }
        int32x4_t sl = widen4(vget_low_s16(scales[j])), sh = widen4(vget_high_s16(scales[j]));
        for (int i = 0; i < n; i++) {
            bias[i] = vmlal_n_s16(bias[i], vget_low_s16(mins[j]), sx[i][2 * j]);
            bias[i] = vmlal_n_s16(bias[i], vget_high_s16(mins[j]), sx[i][2 * j + 1]);
            dots[i] = vmlaq_s32(dots[i], lo[i], sl);
            dots[i] = vmlaq_s32(dots[i], hi[i], sh);
        }
    }
    float32x4_t d = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p->d)));
    float32x4_t m = vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(p->dmin)));
    for (int i = 0; i < n; i++) {
        float32x4_t b = vcvtq_f32_s32(bias[i]), v = vcvtq_f32_s32(dots[i]);
        if (high) {
            sum[i] += vfmaq_f32((-m * x[i]->d) * b, d * x[i]->d, v);
        } else {
            sum[i] = vfmsq_f32(sum[i], m * x[i]->d, b);
            sum[i] = vfmaq_f32(sum[i], d * x[i]->d, v);
        }
    }
}

static void q4_matvec(int rows, int blocks, const Q4Panel *restrict weights, const block_q8_K *restrict x,
                      float *restrict out) {
    for (int r = 0; r < rows; r += 4) {
        float32x4_t sum = vdupq_n_f32(0);
        for (int b = 0; b < blocks; b++)
            k_block(weights++, NULL, x + b, NULL, &sum);
        vst1q_f32(out + r, sum);
    }
}

static void q5_matvec(int rows, int blocks, const Q5Panel *restrict weights, const block_q8_K *restrict x,
                      float *restrict out) {
    for (int r = 0; r < rows; r += 4) {
        float32x4_t sum = vdupq_n_f32(0);
        for (int b = 0; b < blocks; b++, weights++)
            k_block(&weights->low, weights->high, x + b, NULL, &sum);
        vst1q_f32(out + r, sum);
    }
}
