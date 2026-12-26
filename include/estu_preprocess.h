#ifndef ESTU_PREPROCESS_H
#define ESTU_PREPROCESS_H
#include "estu_types.h"

/* raw [T,C] -> spikes [T,2*C]. Cột 2*c là positive, 2*c+1 là negative.
 * scale<=0 dùng max_abs của cửa sổ raw. Bản CLI cung cấp scale của fixture.
 * Kiểm tra toàn bộ input trước khi ghi output. Thành công trả 0, lỗi trả -1. */
int estu_raw_to_spikes(const float *raw, uint8_t *spikes, int timesteps, int channels,
                       const int8_t *delta, float scale);
#endif
