#ifndef ESTU_OPERATORS_H
#define ESTU_OPERATORS_H
#include "estu_types.h"

/* Dense: input [in_dim], weight [out_dim,in_dim] -> current [out_dim]. */
void estu_dense_spike(const uint8_t *input, const int8_t *weights, int32_t *current, int in_dim,
                      int out_dim);
void estu_dense_integer(const int16_t *input, const int8_t *weights, int32_t *current, int in_dim,
                        int out_dim);
/* Q [16] và K [length,16] -> score [length], mỗi score trong 0..16. */
void estu_qk(const uint8_t *query, const uint8_t *keys, int length, int8_t *scores);
/* score [length] nhân V [length,16] -> current [16]. */
void estu_attention_v(const int8_t *scores, const int8_t *values, int length, int32_t *current);
void estu_sum_spikes(const uint8_t *a, const uint8_t *b, int16_t *output, int count);
void estu_sum_residual(const int16_t *a, const uint8_t *b, int16_t *output, int count);
#endif
