#ifndef ESTU_TYPES_H
#define ESTU_TYPES_H

#include "estu_config.h"
#include <stdint.h>

/* Mỗi weight nằm trong ma trận row-major [output][input]. */
typedef struct {
    int8_t emb_proj[EMB_DIM][INPUT_DIM];
    int8_t emb_rpe[EMB_DIM][EMB_DIM];
    int8_t query[EMB_DIM][EMB_DIM];
    int8_t key[EMB_DIM][EMB_DIM];
    int8_t value[EMB_DIM][EMB_DIM];
    int8_t proj_out[EMB_DIM][EMB_DIM];
    int8_t mlp1[MLP_HIDDEN][EMB_DIM];
    int8_t mlp2[EMB_DIM][MLP_HIDDEN];
    int8_t classifier[NUM_CLASSES][EMB_DIM];
    float layer_scales[NUM_LAYERS];
    int32_t thresholds[NUM_LAYERS];
} estu_weights_t;

/* Potential theo Q6, được ghi lại sau bước phát spike/reset. */
typedef struct {
    int16_t v_emb0[EMB_DIM], v_emb1[EMB_DIM];
    int16_t v_q[EMB_DIM], v_k[EMB_DIM];
    int16_t v_v[NUM_HEADS][HEAD_DIM];
    /* Notebook cập nhật cùng một vector theo thứ tự head 0, 1, 2, 3. */
    int16_t v_attn[HEAD_DIM];
    int16_t v_proj[EMB_DIM], v_mlp1[MLP_HIDDEN], v_mlp2[EMB_DIM];
    int32_t v_class[NUM_CLASSES];
} estu_neuron_state_t;

typedef struct {
    uint8_t k_hist[NUM_HEADS][MAX_SEQ_LEN][HEAD_DIM];
    int8_t v_hist[NUM_HEADS][MAX_SEQ_LEN][HEAD_DIM];
    int current_len;
} estu_attention_state_t;

typedef struct {
    int spike_counts[NUM_CLASSES];
    int predicted_class;
} estu_output_t;

#endif
