#ifndef ESTU_PE_ARRAY_H
#define ESTU_PE_ARRAY_H

#include "estu_runtime.h"

/* Hàng PE giữ các đầu ra độc lập; cột và SIMD lane chia chiều cộng dồn.
 * Hàm thực sự tính dữ liệu, đồng thời đếm các hoạt động trong vòng lặp.
 * Gọi estu_compute_event trước mỗi tile để nối execution trace với PE trace. */
void estu_pe_trace_header(FILE *stream);
void estu_pe_dense(estu_runtime_t *runtime, const void *input, const int8_t *weight,
                   int32_t *accumulator, int rows, int reduction, int spike_input);
void estu_pe_qk(estu_runtime_t *runtime, const uint8_t *query, const uint8_t *key,
                int8_t *output, int rows);
void estu_pe_attention(estu_runtime_t *runtime, const int8_t *scores,
                       const int8_t *values, int32_t *accumulator, int history, int dims);

#endif
