#ifndef ESTU_LIF_H
#define ESTU_LIF_H
#include "estu_types.h"

/* Một current cho mỗi neuron. beta là hệ số tích hợp Q12, threshold là Q6. */
void estu_lif_int16(const int32_t *current, int16_t *state, uint8_t *spikes, int count,
                    int16_t beta, int32_t threshold);
void estu_lif_int32(const int32_t *current, int32_t *state, uint8_t *spikes, int count,
                    int16_t beta, int32_t threshold);
#endif
