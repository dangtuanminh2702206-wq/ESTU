#ifndef ESTU_MODEL_H
#define ESTU_MODEL_H
#include "estu_runtime.h"
#include "estu_types.h"
#include <stdio.h>

void estu_reset_state(estu_neuron_state_t *state, estu_attention_state_t *attention);
int estu_run_timestep_profiled(const estu_weights_t *weights, estu_neuron_state_t *state,
                               estu_attention_state_t *attention, const uint8_t input[INPUT_DIM],
                               int t, estu_output_t *output, FILE *checkpoint,
                               estu_runtime_t *runtime);
/* t phải trùng current_len. Input spike nằm trong 0/1.
 * Trả 0 khi hoàn thành, -1 nếu dữ liệu không hợp lệ.
 * Timestep bị từ chối giữ nguyên state và spike_counts. */
int estu_run_timestep(const estu_weights_t *weights, estu_neuron_state_t *state,
                      estu_attention_state_t *attention, const uint8_t input[INPUT_DIM], int t,
                      estu_output_t *output);
/* Phiên bản quan sát cùng luồng tính toán, nhận FILE checkpoint có thể NULL. */
int estu_run_timestep_debug(const estu_weights_t *weights, estu_neuron_state_t *state,
                            estu_attention_state_t *attention, const uint8_t input[INPUT_DIM],
                            int t, estu_output_t *output, FILE *checkpoint);
int estu_run_inference(const estu_weights_t *weights, const uint8_t input[NUM_TIMESTEPS][INPUT_DIM],
                       int timesteps, estu_output_t *output);
/* Chọn kênh nhiều spike nhất. Khi hòa giữ chỉ số nhỏ nhất để tương thích bản cũ. */
int estu_predict(const int counts[NUM_CLASSES]);
#endif
