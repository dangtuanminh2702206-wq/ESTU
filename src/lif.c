#include "../include/estu_kernels.h"
#include "../include/estu_lif.h"

void estu_lif_int16(const int32_t *current, int16_t *state, uint8_t *spikes, int count,
                    int16_t beta, int32_t threshold) {
    estu_lif_profiled(NULL, current, state, spikes, count, beta, threshold, 16);
}
void estu_lif_int32(const int32_t *current, int32_t *state, uint8_t *spikes, int count,
                    int16_t beta, int32_t threshold) {
    estu_lif_profiled(NULL, current, state, spikes, count, beta, threshold, 32);
}
