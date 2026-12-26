#ifndef ESTU_CONFIG_H
#define ESTU_CONFIG_H

#include <stdint.h>

/* Cấu hình mạng được đối chiếu với IntegerSpikeTransformer.ipynb. */
#define NUM_TIMESTEPS 200
#define NUM_CHANNELS 16
#define INPUT_DIM 32
#define EMB_DIM 64
#define NUM_HEADS 4
#define HEAD_DIM 16
#define MLP_HIDDEN 128
#define NUM_CLASSES 13
#define MAX_SEQ_LEN 200
#define NUM_LAYERS 9

#define DECAY_FRAC_BITS 12
#define VOLT_FRAC_BITS 6
#define DEFAULT_DECAY 2048
#define DEFAULT_THRESHOLD 64
#define CLASS_THRESHOLD 4

/* Giữ các tên macro cũ để chương trình gọi API có thể biên dịch lại. */
#define FLOAT_TO_DECAY(value) ((int16_t)((value) * 4096))
#define FLOAT_TO_THRESHOLD(value) ((int32_t)((value) * 64))

enum estu_layer {
    LAYER_EMB_PROJ,
    LAYER_EMB_RPE,
    LAYER_QUERY,
    LAYER_KEY,
    LAYER_VALUE,
    LAYER_OUT_PROJ,
    LAYER_MLP1,
    LAYER_MLP2,
    LAYER_CLASSIFIER
};

#endif
