// Diagnostic kernels for read-only replay on the live packed allocation.
// Keep the loads observable and consume the tail even for uneven row splits.
#pragma once
static void stream_bytes(const char *src, size_t bytes) {
    uint64x2_t v[4] = {0};
    for (; bytes >= 64; src += 64, bytes -= 64)
        for (int j = 0; j < 4; j++)
            v[j] += vreinterpretq_u64_u8(vld1q_u8((const uint8_t *)src + j * 16));
    uint64_t sum = vaddvq_u64((v[0] + v[1]) + (v[2] + v[3]));
    while (bytes--)
        sum += (uint8_t)*src++;
    __asm__ volatile("" ::"r"(sum));
}

static void probe_pack(enum Op op, const float *x, int cols) {
    union {
        block_q8_K k[32];
        block_q8_0 q[256];
        uint16_t bf[8192];
    } tmp;
    if (op == OP_mv_f32)
        return;
    if (op == OP_mv_q8_0)
        pack_q8(x, tmp.q, cols / 32);
    else if (op == OP_mv_bf16) {
        for (int i = 0; i < cols; i += 4)
            vst1_u16(tmp.bf + i, vreinterpret_u16_bf16(vcvt_bf16_f32(vld1q_f32(x + i))));
    } else
        pack_k(x, tmp.k, cols / 256);
    __asm__ volatile("" ::"r"(&tmp) : "memory");
}

// No outputs, routing, or recurrent state are modified. The pack control
// uses the current scratch contents and the live activation dimensions.
static void probe_projection(CPU *d, const Command *c, int id, int nt) {
    if (d->probe == EMPTY)
        return;
    const uint32_t *p = c->p;
    if (d->probe == PACK && c->mix_q8) {
        // Use the same stream owners as the preceding RMS operation.
        for (int h = 4 * id / nt; h < 4 * (id + 1) / nt; h++)
            probe_pack(c->op, d->a + p[1] + 2048 * h, 2048);
        return;
    }
    int rows = p[4], slots = p[5], groups = rows * slots / 4;
    int first = groups * id / nt * 4, last = groups * (id + 1) / nt * 4;
    if (rows == 1)
        last = id == 0;
    if (first == last)
        return;
    if (d->probe == PACK) {
        int begin = p[7] == 1 ? 0 : first / rows, end = p[7] == 1 ? 1 : (last - 1) / rows + 1;
        for (int i = begin; i < end; i++)
            probe_pack(c->op, d->a + p[1] + i * p[3], p[3]);
        return;
    }
    const char *w = (const char *)(d->w + p[0]);
    for (int r = first; r < last;) {
        int expert = slots == 1 ? 0 : d->trace[c - d->cmd].ids[r / rows];
        int n = rows - r % rows;
        if (n > last - r)
            n = last - r;
        stream_bytes(w + (expert * rows + r % rows) * c->stride, n * c->stride);
        r += n;
    }
}

// Hold the dot count, SDOT kernels, and number of calls fixed. Compare
// eight distinct tiles with eight passes over the first tile, cutting
// unique IQ weight bytes by 8x. Only the diagnostic scratch is written.
static void probe_iq(CPU *d, const Command *c, int id) {
    int rows = c->p[4] / 8, blocks = c->p[3] / 256;
    int expert = d->trace[c - d->cmd].ids[id];
    const char *w = (const char *)(d->w + c->p[0]) + expert * c->p[4] * c->stride;
    block_q8_K x[8];
    float out[256];
    pack_k(d->a + c->p[1] + (c->p[7] == 1 ? 0 : id * c->p[3]), x, blocks);
    for (int i = 0; i < 8; i++) {
        const void *src = w + (d->probe == HOT_IQ ? 0 : i) * rows * c->stride;
        switch (c->op) {
        case OP_mv_iq1_s:
            iq1_s_matvec(rows, blocks, src, x, out, iq1);
            break;
        case OP_mv_iq1_m:
            iq1_m_matvec(rows, blocks, src, x, out, iq1);
            break;
        case OP_mv_iq2_xs:
            iq2_xs_matvec(rows, blocks, src, x, out, iq2);
            break;
        case OP_mv_iq2_xxs:
            iq2_xxs_matvec(rows, blocks, src, x, out, iq2);
            break;
        default:
            break;
        }
        __asm__ volatile("" ::"r"(out) : "memory");
    }
}
