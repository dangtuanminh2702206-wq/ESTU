#include "../include/estu_kernels.h"
#include "../include/estu_operators.h"

/* API cũ dùng cùng kernel của model, bỏ qua profiling khi runtime=NULL. */
void estu_dense_spike(const uint8_t *x, const int8_t *w, int32_t *out, int inputs, int outputs) {
    estu_dense_spike_profiled(NULL, x, w, out, inputs, outputs);
}
void estu_dense_integer(const int16_t *x, const int8_t *w, int32_t *out, int inputs, int outputs) {
    estu_dense_integer_profiled(NULL, x, w, out, inputs, outputs);
}
void estu_qk(const uint8_t *q, const uint8_t *k, int length, int8_t *out) {
    estu_qk_profiled(NULL, q, k, length, out);
}
void estu_attention_v(const int8_t *scores, const int8_t *values, int length, int32_t *out) {
    estu_attention_profiled(NULL, scores, values, length, out);
}
void estu_sum_spikes(const uint8_t *a, const uint8_t *b, int16_t *out, int count) {
    estu_sum_profiled(NULL, a, b, out, count, 1);
}
void estu_sum_residual(const int16_t *a, const uint8_t *b, int16_t *out, int count) {
    estu_sum_profiled(NULL, a, b, out, count, 0);
}
