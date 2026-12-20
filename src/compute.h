#pragma once
#include <vulkan/vulkan.h>

typedef struct Compute Compute;
void citri_free(Compute *c);
void citri_workspace_masks(Compute *c, uint32_t private_mask, uint32_t shared_mask);
int citri_add_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values);
int citri_add_wave32_variant(Compute *c, const uint32_t *code, size_t length, uint32_t count, const uint32_t *values);
int citri_add_matrix_kernel(Compute *c, const uint32_t *code, size_t length, int single_wave);
int citri_add_kernel(Compute *c, const uint32_t *code, size_t length);
int citri_create(Compute **out, uint32_t bytes, const uint32_t *code, size_t length, Compute *parent, int gpu_index, char device_error[VK_MAX_PHYSICAL_DEVICE_NAME_SIZE + 128], int profile_decode, uint32_t host_table_bytes, uint32_t shared_buffers, uint32_t workspace_bytes);
uint32_t citri_mapped_bytes(Compute *c);
void *citri_mapped(Compute *c);
const char *citri_device_name(Compute *c);
void citri_dispatch(Compute *c, const uint32_t params[4], uint32_t groups);
void citri_record_grid(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth);
void citri_record_grid_unjoined(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups, uint32_t batch, uint32_t depth);
void citri_record(Compute *c, uint32_t kernel, const uint32_t params[16], uint32_t groups);
int citri_upload(Compute *c);
int citri_upload_region(Compute *c, Compute *owner, uint32_t offset);
int citri_transfer_kv(Compute *c, uint32_t offset, uint32_t scratch, uint32_t bytes, int upload);
int citri_compact_staging(Compute *c,const uint64_t *ranges,uint32_t count);
uint32_t citri_host_table_offset(Compute *c);
void *citri_transfer_address(Compute *c,uint64_t offset,uint32_t bytes);
void citri_input(Compute *c, uint64_t offset, uint32_t bytes);
void citri_inputs(Compute *c, const uint64_t *offsets, const uint32_t *bytes, unsigned n);
void citri_output(Compute *c, uint64_t offset, uint32_t bytes);
int citri_finish(Compute *c);
int citri_run(Compute *c);
int citri_last_times(Compute *c, double *ms, uint32_t capacity);
int citri_last_ticks(Compute *c, double *ns, uint32_t capacity);
int citri_bind_shared_buffer(Compute *dst, uint32_t binding, Compute *src);
void citri_link(Compute *dst, Compute *src, uint64_t input, uint64_t output, uint32_t bytes);
int citri_begin_prompt(Compute *c);
int citri_begin_extra(Compute *c, unsigned slot);
void citri_local_copies(Compute *c, const VkBufferCopy *copies, uint32_t count);
int citri_run_chain(Compute **groups, uint32_t count, int mode);
int citri_run_draft(Compute *c, uint32_t inject_mode);
int citri_run_target(Compute **groups, uint32_t count, int head, uint32_t mode, int restore, int checkpoint);
