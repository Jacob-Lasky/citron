// Single-position operations for the Qwen4 target graph. Each thread
// owns whole output rows. Only reductions within a row use SIMD lanes.
#pragma once
#include "q4-neon.h"

static inline float half_value(uint16_t bits) {
    __fp16 h;
    memcpy(&h, &bits, 2);
    return h;
}
#include "dense-neon.h"
#include "iq-neon.h"
#include "rows-neon.h"

static inline float dot(const float *x, const float *y, int n) {
    float32x4_t s[4] = {0};
    for (int i = 0; i < n; i += 16)
        for (int j = 0; j < 4; j++)
            s[j] = vfmaq_f32(s[j], vld1q_f32(x + i + 4 * j), vld1q_f32(y + i + 4 * j));
    return vaddvq_f32((s[0] + s[1]) + (s[2] + s[3]));
}

static inline float sigmoid(float x) { return 1 / (1 + expf(-x)); }

// Range reduction to [-ln(2)/2, ln(2)/2], then a degree-six polynomial.
static inline float32x4_t sigmoid4(float32x4_t x) {
    x = vminq_f32(vdupq_n_f32(80), vmaxq_f32(-x, vdupq_n_f32(-80)));
    float32x4_t n = vrndnq_f32(x * 1.44269504089f);
    float32x4_t r = vfmsq_n_f32(x, n, 0.69314718056f);
    float32x4_t y = vdupq_n_f32(1.f / 720);
    y = vfmaq_f32(vdupq_n_f32(1.f / 120), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.f / 24), y, r);
    y = vfmaq_f32(vdupq_n_f32(1.f / 6), y, r);
    y = vfmaq_f32(vdupq_n_f32(0.5f), y, r);
    y = vfmaq_f32(vdupq_n_f32(1), y, r);
    y = vfmaq_f32(vdupq_n_f32(1), y, r);
    return vdupq_n_f32(1) / (1.f + y * vreinterpretq_f32_s32((vcvtq_s32_f32(n) + 127) << 23));
}

// A worker consumes gate and up together. Keep each dot product in the
// original block order, then apply SwiGLU to four rows at a time.
#define IQ_SWIGLU(name)                                                                                                \
    static void name##_swiglu(int rows, const block_##name *gate, const block_##name *up, const block_q8_K *x,         \
                              float *out, const int8x8_t *table) {                                                     \
        for (int r = 0; r < rows; r += 4) {                                                                            \
            float g[4] = {0}, u[4] = {0};                                                                              \
            for (int j = 0; j < 4; j++) {                                                                              \
                float32x2_t pair = {0};                                                                                \
                for (int k = 0; k < 8; k++)                                                                            \
                    pair = name##_pair(gate++, up++, x + k, pair, table);                                              \
                g[j] = pair[0];                                                                                        \
                u[j] = pair[1];                                                                                        \
            }                                                                                                          \
            float32x4_t v = vld1q_f32(g);                                                                              \
            vst1q_f32(out + r, v * sigmoid4(v) * vld1q_f32(u));                                                        \
        }                                                                                                              \
    }
IQ_SWIGLU(iq1_s)
IQ_SWIGLU(iq1_m)
IQ_SWIGLU(iq2_xxs)
#undef IQ_SWIGLU

static inline int8x16_t quant16(const float *x, float scale) {
    int16x4_t a[4];
    for (int j = 0; j < 4; j++)
        a[j] = vmovn_s32(vcvtnq_s32_f32(vld1q_f32(x + 4 * j) * scale));
    return vcombine_s8(vmovn_s16(vcombine_s16(a[0], a[1])), vmovn_s16(vcombine_s16(a[2], a[3])));
}

static inline float absmax(const float *x, int n) {
    float32x4_t m[4] = {0};
    for (int i = 0; i < n; i += 16)
        for (int j = 0; j < 4; j++)
            m[j] = vmaxq_f32(m[j], vabsq_f32(vld1q_f32(x + i + j * 4)));
    return vmaxvq_f32(vmaxq_f32(vmaxq_f32(m[0], m[1]), vmaxq_f32(m[2], m[3])));
}

static inline void pack_k(const float *x, block_q8_K *y, int blocks) {
    for (int b = 0; b < blocks; b++, x += 256, y++) {
        float max = absmax(x, 256), scale = max ? 127.f / max : 0;
        y->d = max ? 1.f / scale : 0;
        for (int j = 0; j < 16; j++) {
            int8x16_t q = quant16(x + 16 * j, scale);
            vst1q_s8(y->qs + 16 * j, q);
            y->bsums[j] = vaddlvq_s8(q);
        }
    }
}

static inline void pack_q8(const float *x, block_q8_0 *y, int blocks) {
    for (int b = 0; b < blocks; b++, x += 32, y++) {
        float max = absmax(x, 32), scale = max ? 127.f / max : 0;
        __fp16 d = max / 127.f;
        memcpy(&y->d, &d, 2);
        for (int j = 0; j < 32; j += 16)
            vst1q_s8(y->qs + j, quant16(x + j, scale));
    }
}

static void normalize(const float *x, const float *w, float *out, int n, const float *gate) {
    float inv = 1.f / sqrtf(dot(x, x, n) / n + 1e-6f);
    for (int i = 0; i < n; i += 4) {
        float32x4_t v = vld1q_f32(x + i) * inv * vld1q_f32(w + i);
        if (gate)
            v *= sigmoid4(vld1q_f32(gate + i));
        vst1q_f32(out + i, v);
    }
}

static void rotary(float *x, const float *cs) {
    for (int i = 0; i < 32; i++) {
        float a = x[i], b = x[i + 32];
        x[i] = a * cs[i] - b * cs[i + 32];
        x[i + 32] = a * cs[i + 32] + b * cs[i];
    }
}

static void delta(const float *state, float *next, const float *qkv, const float *coef, float *out, int first, int last) {
    for (int r = first; r < last; r++) {
        int h = r / 128;
        const float *q = qkv + (h % 16) * 128, *k = q + 2048;
        const float *s = state + r * 128;
        float decay = coef[32 + h];
        float update = (qkv[4096 + r] - dot(s, k, 128) * decay) * coef[h];
        float32x4_t sum[4] = {0};
        for (int i = 0; i < 128; i += 16)
            for (int j = 0; j < 4; j++) {
                int z = i + j * 4;
                float32x4_t v = vfmaq_n_f32(vld1q_f32(s + z) * decay, vld1q_f32(k + z), update);
                vst1q_f32(next + r * 128 + z, v);
                sum[j] = vfmaq_f32(sum[j], v, vld1q_f32(q + z));
            }
        out[r] = vaddvq_f32((sum[0] + sum[1]) + (sum[2] + sum[3]));
    }
}

static inline float max16(const float *x) {
    float32x4_t lo = vmaxnmq_f32(vld1q_f32(x), vld1q_f32(x + 4));
    float32x4_t hi = vmaxnmq_f32(vld1q_f32(x + 8), vld1q_f32(x + 12));
    return vmaxnmvq_f32(vmaxnmq_f32(lo, hi));
}

static void route(float *x, float *ids, float *prob) {
    // Refresh only the winning group. Scan ties in ascending expert order.
    float maxima[16];
    for (int i = 0; i < 16; i++)
        maxima[i] = max16(x + i * 16);
    float peak = 0, sum = 0;
    for (int j = 0; j < 8; j++) {
        int best = 0;
        float high = max16(maxima);
        if (high > x[0]) {
            while (maxima[best / 16] != high)
                best += 16;
            while (x[best] != high)
                best++;
        }
        if (!j)
            peak = x[best];
        ids[j] = best;
        sum += prob[j] = expf(x[best] - peak);
        x[best] = -INFINITY;
        maxima[best / 16] = max16(x + (best & ~15));
    }
    for (int j = 0; j < 8; j++)
        prob[j] /= sum;
}

// Share each expanded key across the four queries. Keep dot's accumulation
// order so rounding cannot change the cutoff for pool selection.
static inline float pool_score(const float *q, const __fp16 *key) {
    float32x4_t sums[4][4] = {0};
    for (int i = 0; i < 128; i += 16) {
        for (int j = 0; j < 4; j++) {
            float32x4_t x = vcvt_f32_f16(vld1_f16(key + i + 4 * j));
            for (int h = 0; h < 4; h++)
                sums[h][j] = vfmaq_f32(sums[h][j], x, vld1q_f32(q + 128 * h + i + 4 * j));
        }
    }
    float score = 0;
    for (int h = 0; h < 4; h++) {
        float32x4_t *s = sums[h];
        score += fmaxf(vaddvq_f32((s[0] + s[1]) + (s[2] + s[3])), 0);
    }
    return score;
}

// Scores are non-negative, so their bit patterns order like the values.
// Find the 512th largest pattern from an 11-bit histogram, then refine only
// the scores in its bin. Emit the larger scores, then the earliest ties,
// each in index order. cand holds n entries of scratch.
static void select_pools(const float *scores, uint32_t *ids, int n, uint32_t *cand) {
    if (n <= 512) {
        for (int i = 0; i <= n; i++)
            ids[i] = i;
        return;
    }
    const uint32_t *bits = (const uint32_t *)scores;
    int counts[2048] = {0}, rank = 512;
    for (int i = 0; i < n; i++)
        counts[bits[i] >> 21]++;
    int bin = 2047;
    while (rank > counts[bin])
        rank -= counts[bin--];
    uint32_t prefix = (uint32_t)bin << 21;
    int m = 0;
    for (int i = 0; i < n; i++) {
        cand[m] = bits[i];
        m += (bits[i] >> 21) == (uint32_t)bin;
    }
    for (int shift = 10, width = 11; shift >= 0; width = 10, shift -= 10) {
        uint32_t mask = (1u << width) - 1;
        memset(counts, 0, sizeof(counts));
        for (int i = 0; i < m; i++)
            counts[(cand[i] >> shift) & mask]++;
        int b = mask;
        while (rank > counts[b])
            rank -= counts[b--];
        int k = 0;
        for (int i = 0; i < m; i++) {
            cand[k] = cand[i];
            k += ((cand[i] >> shift) & mask) == (uint32_t)b;
        }
        m = k;
        prefix |= (uint32_t)b << shift;
    }
    // Exactly 512 - rank scores exceed the cutoff. Stores past them go to
    // ids[512], which is written last.
    int above = 512 - rank, g = 0, e = above;
    for (int i = 0; i < n; i++) {
        uint32_t v = bits[i];
        ids[g == above ? 512 : g] = i;
        g += v > prefix;
        if (v == prefix && e < 512)
            ids[e++] = i;
    }
    ids[512] = n;
}

static inline void expand_q8(const block_q8_0 *src, float *dst) {
    for (int j = 0; j < 8; j++) {
        float d = half_value(src[j].d);
        unpack16(vld1q_s8(src[j].qs), d, dst + 32 * j);
        unpack16(vld1q_s8(src[j].qs + 16), d, dst + 32 * j + 16);
    }
}

// Compute adjacent heads together so each packed KV block is expanded once per pair.
static void attention(const float *q, const uint32_t *selected, const block_q8_0 *kv, float *scores, float *out, int h,
                      int pos) {
    int len = pos + 1;
    float tmp[256], peak[2] = {-INFINITY, -INFINITY};
    int n = len < 2052 ? len : 2048 + len % 4;
    for (int i = 0; i < n; i++) {
        unsigned at = selected[i / 4] * 4 + i % 4;
        if (at > (unsigned)pos)
            at = 0;
        expand_q8(kv + at * 32 + h / 8 * 8, tmp);
        for (int j = 0; j < 2; j++) {
            float v = dot(q + (h + j) * 256, tmp, 256) * 0.0625f;
            scores[(h + j) * 2056 + i] = v;
            peak[j] = fmaxf(peak[j], v);
        }
    }
    for (int j = 0; j < 2; j++) {
        float sum = 0, *s = scores + (h + j) * 2056;
        for (int i = 0; i < n; i++)
            sum += s[i] = expf(s[i] - peak[j]);
        for (int i = 0; i < n; i++)
            s[i] /= sum;
    }
    memset(out + h * 256, 0, 512 * sizeof(float));
    for (int i = 0; i < n; i++) {
        unsigned at = selected[i / 4] * 4 + i % 4;
        if (at > (unsigned)pos)
            at = 0;
        expand_q8(kv + at * 32 + 16 + h / 8 * 8, tmp);
        for (int j = 0; j < 2; j++) {
            float *o = out + (h + j) * 256, v = scores[(h + j) * 2056 + i];
            for (int k = 0; k < 256; k += 4)
                vst1q_f32(o + k, vfmaq_n_f32(vld1q_f32(o + k), vld1q_f32(tmp + k), v));
        }
    }
}

// A selected pool contains four consecutive keys. Expand each key once
// for all eight queries. Keep dot's four accumulators and reduction order.
static void attention_keys(const float *q, const uint32_t *selected, const block_q8_0 *kv, float *scores, int group,
                           int pool, int n, int pos) {
    int count = n - pool * 4;
    if (count > 4)
        count = 4;
    float keys[4][256];
    for (int j = 0; j < count; j++) {
        unsigned at = selected[pool] * 4 + j;
        if (at > (unsigned)pos)
            at = 0;
        expand_q8(kv + at * 32 + group * 8, keys[j]);
    }
    for (int h = group * 8; h < group * 8 + 8; h++) {
        float *s = scores + h * 2056 + pool * 4;
        const float *x = q + h * 256;
        if (count < 4) {
            for (int j = 0; j < count; j++)
                s[j] = dot(x, keys[j], 256) * 0.0625f;
            continue;
        }
        float32x4_t sum[4][4] = {0};
        for (int k = 0; k < 256; k += 16) {
            for (int r = 0; r < 4; r++) {
                float32x4_t v = vld1q_f32(x + k + 4 * r);
                for (int j = 0; j < 4; j++)
                    sum[j][r] = vfmaq_f32(sum[j][r], v, vld1q_f32(keys[j] + k + 4 * r));
            }
        }
        for (int j = 0; j < 4; j++)
            s[j] = vaddvq_f32((sum[j][0] + sum[j][1]) + (sum[j][2] + sum[j][3])) * 0.0625f;
    }
}

// Each SDOT lane scores one query head. Interleave the query bytes once
// per worker and KV head. Keys stay in the cache's native Q8_0 layout.
typedef struct {
    int8x16_t words[8];
    float32x4_t scale;
} QueryPanel;

static void pack_queries(const float *q, QueryPanel panel[8][2]) {
    for (int b = 0; b < 8; b++) {
        for (int g = 0; g < 2; g++) {
            int32x4x4_t lo, hi;
            float scale[4];
            for (int h = 0; h < 4; h++) {
                const float *x = q + (4 * g + h) * 256 + 32 * b;
                float max = absmax(x, 32);
                float inv = max ? 127.f / max : 0;
                scale[h] = max * (0.0625f / 127.f);
                lo.val[h] = vreinterpretq_s32_s8(quant16(x, inv));
                hi.val[h] = vreinterpretq_s32_s8(quant16(x + 16, inv));
            }
            QueryPanel *p = &panel[b][g];
            vst4q_s32((int32_t *)p->words, lo);
            vst4q_s32((int32_t *)(p->words + 4), hi);
            p->scale = vld1q_f32(scale);
        }
    }
}

static inline int32x4_t query_dot(const QueryPanel *p, int8x16_t lo, int8x16_t hi) {
    int32x4_t s = vdupq_n_s32(0);
    s = vdotq_laneq_s32(s, p->words[0], lo, 0);
    s = vdotq_laneq_s32(s, p->words[1], lo, 1);
    s = vdotq_laneq_s32(s, p->words[2], lo, 2);
    s = vdotq_laneq_s32(s, p->words[3], lo, 3);
    s = vdotq_laneq_s32(s, p->words[4], hi, 0);
    s = vdotq_laneq_s32(s, p->words[5], hi, 1);
    s = vdotq_laneq_s32(s, p->words[6], hi, 2);
    return vdotq_laneq_s32(s, p->words[7], hi, 3);
}

static void attention_sdot(const float *q, const uint32_t *selected, const block_q8_0 *kv, float *scores, int first,
                           int last, int pools, int pos) {
    QueryPanel panel[8][2];
    for (int i = first; i < last; i++) {
        int group = i >= pools, pool = i - group * pools;
        if (i == first || i == pools)
            pack_queries(q + group * 2048, panel);
        // Softmax ignores the padding in the final four-position pool.
        const block_q8_0 *keys[4];
        for (int j = 0; j < 4; j++) {
            unsigned at = selected[pool] * 4 + j;
            keys[j] = kv + (at <= (unsigned)pos ? at : 0) * 32 + 8 * group;
        }
        float32x4_t sum[2][4] = {0};
        for (int b = 0; b < 8; b++) {
#pragma clang loop unroll(full)
            for (int j = 0; j < 4; j++) {
                const block_q8_0 *k = keys[j] + b;
                int8x16_t lo = vld1q_s8(k->qs), hi = vld1q_s8(k->qs + 16);
                float d = half_value(k->d);
                for (int g = 0; g < 2; g++) {
                    const QueryPanel *p = &panel[b][g];
                    int32x4_t dot = query_dot(p, lo, hi);
                    sum[g][j] = vfmaq_f32(sum[g][j], vcvtq_f32_s32(dot), p->scale * d);
                }
            }
        }
        for (int g = 0; g < 2; g++) {
            float32x4x4_t rows = vld4q_f32((const float *)sum[g]);
            for (int h = 0; h < 4; h++)
                vst1q_f32(scores + (group * 8 + 4 * g + h) * 2056 + pool * 4, rows.val[h]);
        }
    }
}

static void attention_softmax(float *s, int n) {
    float peak = -INFINITY, sum = 0;
    for (int i = 0; i < n; i++)
        peak = fmaxf(peak, s[i]);
    for (int i = 0; i < n; i++)
        sum += s[i] = expf(s[i] - peak);
    for (int i = 0; i < n; i++)
        s[i] /= sum;
}

// Partition V by channel, so each packed 32-channel block is read once.
// Work on small tiles to keep eight heads' accumulators in registers.
static void attention_values(const float *scores, const uint32_t *selected, const block_q8_0 *kv, float *out, int block,
                             int n, int pos) {
    int h0 = block / 8 * 8;
    out += h0 * 256 + block % 8 * 32;
    scores += h0 * 2056;
    for (int h = 0; h < 8; h++)
        memset(out + h * 256, 0, 32 * sizeof(float));
    for (int i = 0; i < n; i += 64) {
        float values[64][32];
        int count = n - i < 64 ? n - i : 64;
        for (int j = 0; j < count; j++) {
            // Selected pools are sparse. Fetch the next tile while expanding
            // this one, before the eight heads consume the current tile.
            if (i + j + 64 < n) {
                unsigned next = selected[(i + j + 64) / 4] * 4 + j % 4;
                if (next <= (unsigned)pos)
                    __builtin_prefetch(kv + next * 32 + 16 + block);
            }
            unsigned at = selected[(i + j) / 4] * 4 + j % 4;
            if (at > (unsigned)pos)
                at = 0;
            const block_q8_0 *v = kv + at * 32 + 16 + block;
            float d = half_value(v->d);
            unpack16(vld1q_s8(v->qs), d, values[j]);
            unpack16(vld1q_s8(v->qs + 16), d, values[j] + 16);
        }
        for (int k = 0; k < 32; k += 8) {
            float32x4_t sum[8][2];
            for (int h = 0; h < 8; h++)
                for (int r = 0; r < 2; r++)
                    sum[h][r] = vld1q_f32(out + h * 256 + k + 4 * r);
            for (int j = 0; j < count; j++) {
                float32x4_t a = vld1q_f32(values[j] + k), b = vld1q_f32(values[j] + k + 4);
#pragma clang loop unroll(full)
                for (int h = 0; h < 8; h++) {
                    float p = scores[h * 2056 + i + j];
                    sum[h][0] = vfmaq_n_f32(sum[h][0], a, p);
                    sum[h][1] = vfmaq_n_f32(sum[h][1], b, p);
                }
            }
            for (int h = 0; h < 8; h++)
                for (int r = 0; r < 2; r++)
                    vst1q_f32(out + h * 256 + k + 4 * r, sum[h][r]);
        }
    }
}
