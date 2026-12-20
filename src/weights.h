#pragma once
#include "ggml.h"

void citri_bf16_planes(const ggml_bf16_t *src, ggml_fp16_t *dest, size_t count);
void *citri_map_weights(int fd, size_t bytes);
void citri_unmap_weights(void *base, size_t bytes);
int citri_gather_rows(const uint8_t *table, int type, int cols, uint32_t rows,
                   const uint32_t *ids, int count, int copies, float *out, int prefetch);
void citri_ple_rows(const uint32_t *ids, size_t count, uint32_t *history, size_t depth,
                 const uint64_t *multipliers, const uint32_t *offsets, const uint32_t *sizes,
                 size_t per_gram, uint32_t eos, uint32_t *rows);
int citri_compact_tiles(int type,const uint8_t *src,uint32_t *dst,int cols,int rows);
