#include "../include/estu_preprocess.h"
#include <math.h>
#include <stddef.h>

/* Giống np.round: trường hợp đúng n+0.5 chọn số nguyên chẵn gần nhất. */
static int32_t quantize(float value) {
    if (value >= 127.0f)
        return 127;
    if (value <= -128.0f)
        return -128;
    float lower = floorf(value);
    float fraction = value - lower;
    if (fraction > 0.5f || (fraction == 0.5f && fmodf(lower, 2.0f) != 0))
        lower += 1;
    return (int32_t)lower;
}

int estu_raw_to_spikes(const float *raw, uint8_t *spikes, int timesteps, int channels,
                       const int8_t *delta, float scale) {
    if (!raw || !spikes || !delta || timesteps < 1 || timesteps > NUM_TIMESTEPS || channels < 1 ||
        channels > 32 || !isfinite(scale))
        return -1;
    size_t count = (size_t)timesteps * (size_t)channels;
    float maximum = 0;
    for (size_t i = 0; i < count; i++) {
        if (!isfinite(raw[i]))
            return -1;
        if (fabsf(raw[i]) > maximum)
            maximum = fabsf(raw[i]);
    }
    for (int c = 0; c < channels; c++)
        if (delta[c] <= 0)
            return -1;
    if (scale <= 0)
        scale = maximum > 0 ? 127.0f / maximum : 1.0f;
    if (!isfinite(scale))
        return -1;

    int32_t previous[32] = {0};
    for (int t = 0; t < timesteps; t++) {
        for (int c = 0; c < channels; c++) {
            int32_t sample = quantize(raw[t * channels + c] * scale);
            uint8_t positive = sample > previous[c] + delta[c];
            uint8_t negative = sample < previous[c] - delta[c];
            if (positive)
                previous[c] += delta[c];
            if (negative)
                previous[c] -= delta[c];
            int index = (t * channels + c) * 2;
            spikes[index] = positive;
            spikes[index + 1] = negative;
        }
    }
    return 0;
}
