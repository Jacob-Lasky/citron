#pragma once
#include "bindings.h"

// Word offsets and projection kernels for one layer of the packed model.
typedef struct {
    const char *gate, *down;
    uint32_t gate_offset, up_offset, down_offset, kv_offset;
} CitronExpertLayer;

typedef struct {
    const float *query;
    const uint32_t *selected;
    float *output;
} CitronAttentionRow;

void *citron_hybrid_open(VALUE metal, VALUE source, const CitronExpertLayer *layers, int count);
void citron_hybrid_close(void *hybrid);
void citron_hybrid_begin(void *hybrid, int rows, int pos, int quantize);
int citron_hybrid_attention(void *hybrid, unsigned layer, const CitronAttentionRow *input);
void citron_hybrid_send(void *hybrid, unsigned seq, const float *input, const float *ids);
int citron_hybrid_receive(void *hybrid, unsigned seq, float *output);
int citron_hybrid_end(void *hybrid);
