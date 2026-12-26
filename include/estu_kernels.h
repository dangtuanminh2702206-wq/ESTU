#ifndef ESTU_KERNELS_H
#define ESTU_KERNELS_H
#include "estu_runtime.h"

void estu_dense_spike_profiled(estu_runtime_t *r, const uint8_t *x, const int8_t *w,
                               int32_t *current, int inputs, int outputs);
void estu_dense_integer_profiled(estu_runtime_t *r, const int16_t *x, const int8_t *w,
                                 int32_t *current, int inputs, int outputs);
void estu_qk_profiled(estu_runtime_t *r, const uint8_t *q, const uint8_t *k, int length,
                      int8_t *out);
void estu_attention_profiled(estu_runtime_t *r, const int8_t *scores, const int8_t *values,
                             int length, int32_t *current);
void estu_sum_profiled(estu_runtime_t *r, const void *a, const uint8_t *b, int16_t *out, int count,
                       int spike_left);
void estu_lif_profiled(estu_runtime_t *r, const int32_t *current, void *state, uint8_t *spikes,
                       int count, int16_t beta, int32_t threshold, int bits);
#endif
