#ifndef ESTU_WORKSPACE_H
#define ESTU_WORKSPACE_H
#include "estu_types.h"

/* Backing storage tồn tại cả inference, không dùng địa chỉ local đã hết lifetime. */
struct estu_workspace {
    int32_t current[MLP_HIDDEN], attention_current[HEAD_DIM];
    uint8_t emb0[EMB_DIM], emb1[EMB_DIM], query[EMB_DIM];
    int16_t input_vector[EMB_DIM], residual1[EMB_DIM], residual2[EMB_DIM];
    int8_t scores[NUM_HEADS][MAX_SEQ_LEN];
    uint8_t attention_out[NUM_HEADS][HEAD_DIM], projection[EMB_DIM];
    uint8_t mlp1[MLP_HIDDEN], mlp2[EMB_DIM], classes[NUM_CLASSES];
    uint8_t input_snapshot[NUM_TIMESTEPS][INPUT_DIM];
};
#endif
