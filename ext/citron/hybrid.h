#pragma once
#include "bindings.h"

// Word offsets and projection kernels for one layer of the packed model.
typedef struct {
    const char *gate, *down;
    uint32_t gate_offset, up_offset, down_offset, kv_offset;
    int qkv;
} CitronExpertLayer;

enum { CITRON_QKV_ROWS = 12288, CITRON_VOCAB_ROWS = 248320, CITRON_HEAD = 41, CITRON_Q8_WORDS = 8 * 73 };

enum CitronHeadMode { CITRON_SKIP_HEAD, CITRON_WITH_HEAD, CITRON_HEAD_ONLY };

typedef struct {
    const float *query;
    const uint32_t *selected;
    float *output;
} CitronAttentionRow;

typedef struct {
    const float *input, *ids;
    float *output;
    int skip; // Number of leading slots assigned to the CPU.
} CitronExpertRow;

void *citron_hybrid_open(VALUE metal, VALUE source, const CitronExpertLayer *layers);
void citron_hybrid_close(void *hybrid);
void citron_hybrid_begin(void *hybrid, int rows, int pos, int count, int dense, enum CitronHeadMode head);
void citron_hybrid_send_projection(void *hybrid, unsigned task, uint32_t weight, uint32_t first, uint32_t y, uint32_t y2,
                                   const void *a, const void *b);
int citron_hybrid_receive_projection(void *hybrid, unsigned task);
int citron_hybrid_attention(void *hybrid, unsigned layer, const CitronAttentionRow *input);
void citron_hybrid_send(void *hybrid, unsigned seq, const CitronExpertRow *rows);
int citron_hybrid_receive(void *hybrid, unsigned seq, const CitronExpertRow *rows);
int citron_hybrid_end(void *hybrid);
