#pragma once
#include <ruby.h>
#include <stdint.h>

/* A view retains its owner. Closing a mapping invalidates all derived views. */
VALUE citri_buffer(void *address, size_t size, VALUE owner, int mapped_file);
VALUE citri_buffer_slice(VALUE buffer, size_t offset, size_t length);
void citri_buffer_close(VALUE buffer);
const void *citri_buffer_input(VALUE value, size_t bytes);
void *citri_buffer_output(VALUE value, size_t bytes);
void citri_transfer_file(int fd, int64_t pos, char *p, size_t left, int restore, int *busy);
void citri_init_compute(VALUE citri);
void citri_init_weights(VALUE citri);
void citri_init_vocab(VALUE citri);
void citri_init_vision(VALUE citri);
const struct llama_model *citri_vocab_model(VALUE vocab);
