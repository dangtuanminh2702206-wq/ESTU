#include "../include/estu_kernels.h"
#include "../include/estu_model.h"
#include "../include/estu_report.h"
#include "../include/estu_workspace.h"
#include <limits.h>
#include <stdlib.h>
#include <string.h>

void estu_reset_state(estu_neuron_state_t *state, estu_attention_state_t *attention) {
    memset(state, 0, sizeof(*state));
    memset(attention, 0, sizeof(*attention));
}
static int bind_model(estu_runtime_t *r, const estu_weights_t *w, estu_neuron_state_t *s,
                      estu_attention_state_t *a, estu_workspace_t *x) {
    if (!r)
        return 0;
    const struct {
        const char *name;
        const void *base;
        size_t bytes;
        int writable;
    } tensors[] = {{"W_emb_proj", w->emb_proj, sizeof(w->emb_proj), 0},
                   {"W_emb_rpe", w->emb_rpe, sizeof(w->emb_rpe), 0},
                   {"W_query", w->query, sizeof(w->query), 0},
                   {"W_key", w->key, sizeof(w->key), 0},
                   {"W_value", w->value, sizeof(w->value), 0},
                   {"W_out", w->proj_out, sizeof(w->proj_out), 0},
                   {"W_mlp1", w->mlp1, sizeof(w->mlp1), 0},
                   {"W_mlp2", w->mlp2, sizeof(w->mlp2), 0},
                   {"W_class", w->classifier, sizeof(w->classifier), 0},
                   {"potential_emb0", s->v_emb0, sizeof(s->v_emb0), 1},
                   {"potential_emb1", s->v_emb1, sizeof(s->v_emb1), 1},
                   {"potential_q", s->v_q, sizeof(s->v_q), 1},
                   {"potential_k", s->v_k, sizeof(s->v_k), 1},
                   {"potential_v", s->v_v, sizeof(s->v_v), 1},
                   {"potential_attention_shared", s->v_attn, sizeof(s->v_attn), 1},
                   {"potential_projection", s->v_proj, sizeof(s->v_proj), 1},
                   {"potential_mlp1", s->v_mlp1, sizeof(s->v_mlp1), 1},
                   {"potential_mlp2", s->v_mlp2, sizeof(s->v_mlp2), 1},
                   {"potential_class", s->v_class, sizeof(s->v_class), 1},
                   {"K_history", a->k_hist, sizeof(a->k_hist), 1},
                   {"V_history", a->v_hist, sizeof(a->v_hist), 1},
                   {"current", x->current, sizeof(x->current), 1},
                   {"attention_current", x->attention_current, sizeof(x->attention_current), 1},
                   {"embedding0", x->emb0, sizeof(x->emb0), 1},
                   {"embedding1", x->emb1, sizeof(x->emb1), 1},
                   {"X", x->input_vector, sizeof(x->input_vector), 1},
                   {"Q", x->query, sizeof(x->query), 1},
                   {"QK_scores", x->scores, sizeof(x->scores), 1},
                   {"attention_output", x->attention_out, sizeof(x->attention_out), 1},
                   {"projection", x->projection, sizeof(x->projection), 1},
                   {"residual1", x->residual1, sizeof(x->residual1), 1},
                   {"mlp1", x->mlp1, sizeof(x->mlp1), 1},
                   {"mlp2", x->mlp2, sizeof(x->mlp2), 1},
                   {"residual2", x->residual2, sizeof(x->residual2), 1},
                   {"class_spikes", x->classes, sizeof(x->classes), 1}};
    for (size_t i = 0; i < sizeof(tensors) / sizeof(tensors[0]); i++)
        if (estu_register_tensor(r, tensors[i].name, tensors[i].base, tensors[i].bytes,
                                 tensors[i].writable))
            return -1;
    return 0;
}
/* Observer không tạo traffic, thay đổi LRU hoặc ghi ngược vào DRAM. */
static void checkpoint_lif(estu_runtime_t *r, FILE *file, int t, int op, int head,
                           const uint8_t *spikes, const int16_t *state, int n) {
    if (!file)
        return;
    uint8_t out[128];
    int16_t potential[128];
    estu_peek_tensor(r, spikes, out, (size_t)n);
    estu_peek_tensor(r, state, potential, (size_t)n * 2);
    estu_checkpoint_spikes(file, t, op, head, out, potential, n);
}
static void checkpoint_integer(estu_runtime_t *r, FILE *file, int t, int op, int head,
                               const void *values, int n, int width) {
    if (!file)
        return;
    if (width == 1) {
        int8_t out[200];
        estu_peek_tensor(r, values, out, (size_t)n);
        estu_checkpoint_i8(file, t, op, head, out, n);
    } else {
        int16_t out[128];
        estu_peek_tensor(r, values, out, (size_t)n * 2);
        estu_checkpoint_i16(file, t, op, head, out, n);
    }
}
static void dense_lif(estu_runtime_t *r, const void *input, const int8_t *weights, int inputs,
                      int outputs, int spike_input, int32_t *current, void *state, uint8_t *spikes,
                      int32_t threshold, int bits) {
    estu_count_call(r, F_DENSE_LIF);
    if (spike_input)
        estu_dense_spike_profiled(r, input, weights, current, inputs, outputs);
    else
        estu_dense_integer_profiled(r, input, weights, current, inputs, outputs);
    estu_lif_profiled(r, current, state, spikes, outputs, DEFAULT_DECAY, threshold, bits);
}
static void decode_output(estu_runtime_t *r, const uint8_t *classes, estu_output_t *output) {
    uint8_t spikes[NUM_CLASSES];
    estu_load_tensor(r, classes, spikes, 1, NUM_CLASSES, 1, NUM_CLASSES, "spike");
    estu_compute_event(r, F_DECODE, "1x13", "-", "1x13_counts");
    for (int c = 0; c < NUM_CLASSES; c++)
        if (spikes[c]) {
            output->spike_counts[c]++;
            if (r)
                r->op[25].decode_add++;
        }
}
int estu_run_timestep_profiled(const estu_weights_t *w, estu_neuron_state_t *s,
                               estu_attention_state_t *a, const uint8_t input[INPUT_DIM], int t,
                               estu_output_t *output, FILE *checkpoint, estu_runtime_t *r) {
    if (!w || !s || !a || !input || !output || t < 0 || t >= MAX_SEQ_LEN || t != a->current_len ||
        (r && (r->failed || r->timesteps != (uint64_t)t)))
        return -1;
    for (int i = 0; i < INPUT_DIM; i++)
        if (input[i] > 1)
            return -1;
    for (int c = 0; c < NUM_CLASSES; c++)
        if (output->spike_counts[c] < 0 || output->spike_counts[c] == INT_MAX)
            return -1;
    estu_workspace_t *x = r ? r->workspace : calloc(1, sizeof(*x));
    if (!x)
        return -1;
    if (bind_model(r, w, s, a, x)) {
        if (!r) free(x);
        return -1;
    }
    /* Driver chuẩn bị input DRAM của timestep trước lần load đầu tiên. */
    memcpy(x->input_snapshot[t], input, INPUT_DIM);
    char input_name[32];
    snprintf(input_name, sizeof(input_name), "input_%03d", t);
    if (estu_register_tensor(r, input_name, x->input_snapshot[t], INPUT_DIM, 0)) {
        if (!r) free(x);
        return -1;
    }

    /* Op0–2: embedding và residual tạo X integer. */
    estu_runtime_position(r, t, 0, -1);
    dense_lif(r, x->input_snapshot[t], (const int8_t *)w->emb_proj, 32, 64, 1, x->current,
              s->v_emb0, x->emb0, w->thresholds[LAYER_EMB_PROJ], 16);
    checkpoint_lif(r, checkpoint, t, 0, -1, x->emb0, s->v_emb0, 64);
    estu_runtime_position(r, t, 1, -1);
    dense_lif(r, x->emb0, (const int8_t *)w->emb_rpe, 64, 64, 1, x->current, s->v_emb1, x->emb1,
              w->thresholds[LAYER_EMB_RPE], 16);
    checkpoint_lif(r, checkpoint, t, 1, -1, x->emb1, s->v_emb1, 64);
    estu_runtime_position(r, t, 2, -1);
    estu_sum_profiled(r, x->emb0, x->emb1, x->input_vector, 64, 1);
    checkpoint_integer(r, checkpoint, t, 2, -1, x->input_vector, 64, 2);

    /* Op3: Query; op4–7: Key từng head ghi ngay vào history. */
    estu_runtime_position(r, t, 3, -1);
    dense_lif(r, x->input_vector, (const int8_t *)w->query, 64, 64, 0, x->current, s->v_q, x->query,
              w->thresholds[LAYER_QUERY], 16);
    checkpoint_lif(r, checkpoint, t, 3, -1, x->query, s->v_q, 64);
    for (int h = 0; h < 4; h++) {
        estu_runtime_position(r, t, 4 + h, h);
        dense_lif(r, x->input_vector, (const int8_t *)w->key + h * 16 * 64, 64, 16, 0, x->current,
                  s->v_k + h * 16, a->k_hist[h][t], w->thresholds[LAYER_KEY], 16);
        checkpoint_lif(r, checkpoint, t, 4 + h, h, a->k_hist[h][t], s->v_k + h * 16, 16);
    }
    /* Op8–11: Q nhân K history; chiều history tăng từ 1 đến 200. */
    for (int h = 0; h < 4; h++) {
        estu_runtime_position(r, t, 8 + h, h);
        estu_qk_profiled(r, x->query + h * 16, &a->k_hist[h][0][0], t + 1, x->scores[h]);
        checkpoint_integer(r, checkpoint, t, 8 + h, h, x->scores[h], t + 1, 1);
    }
    /* Op12–15: Value history. */
    for (int h = 0; h < 4; h++) {
        estu_runtime_position(r, t, 12 + h, h);
        dense_lif(r, x->input_vector, (const int8_t *)w->value + h * 16 * 64, 64, 16, 0, x->current,
                  s->v_v[h], (uint8_t *)a->v_hist[h][t], w->thresholds[LAYER_VALUE], 16);
        checkpoint_lif(r, checkpoint, t, 12 + h, h, (uint8_t *)a->v_hist[h][t], s->v_v[h], 16);
    }
    /* Op16–19: score×V, dùng chung potential attention theo notebook. */
    for (int h = 0; h < 4; h++) {
        estu_runtime_position(r, t, 16 + h, h);
        estu_attention_profiled(r, x->scores[h], &a->v_hist[h][0][0], t + 1, x->attention_current);
        estu_lif_profiled(r, x->attention_current, s->v_attn, x->attention_out[h], 16,
                          DEFAULT_DECAY, 64, 16);
        checkpoint_lif(r, checkpoint, t, 16 + h, h, x->attention_out[h], s->v_attn, 16);
    }
    /* Op20–21: bốn head ghép liên tiếp; các giá trị đều là spike 0/1. */
    estu_runtime_position(r, t, 20, -1);
    dense_lif(r, &x->attention_out[0][0], (const int8_t *)w->proj_out, 64, 64, 1, x->current,
              s->v_proj, x->projection, w->thresholds[LAYER_OUT_PROJ], 16);
    checkpoint_lif(r, checkpoint, t, 20, -1, x->projection, s->v_proj, 64);
    estu_runtime_position(r, t, 21, -1);
    estu_sum_profiled(r, x->input_vector, x->projection, x->residual1, 64, 0);
    checkpoint_integer(r, checkpoint, t, 21, -1, x->residual1, 64, 2);
    /* Op22–24: MLP và residual. */
    estu_runtime_position(r, t, 22, -1);
    dense_lif(r, x->residual1, (const int8_t *)w->mlp1, 64, 128, 0, x->current, s->v_mlp1, x->mlp1,
              w->thresholds[LAYER_MLP1], 16);
    checkpoint_lif(r, checkpoint, t, 22, -1, x->mlp1, s->v_mlp1, 128);
    estu_runtime_position(r, t, 23, -1);
    dense_lif(r, x->mlp1, (const int8_t *)w->mlp2, 128, 64, 1, x->current, s->v_mlp2, x->mlp2,
              w->thresholds[LAYER_MLP2], 16);
    checkpoint_lif(r, checkpoint, t, 23, -1, x->mlp2, s->v_mlp2, 64);
    estu_runtime_position(r, t, 24, -1);
    estu_sum_profiled(r, x->residual1, x->mlp2, x->residual2, 64, 0);
    checkpoint_integer(r, checkpoint, t, 24, -1, x->residual2, 64, 2);
    /* Op25: classifier potential int32. */
    estu_runtime_position(r, t, 25, -1);
    dense_lif(r, x->residual2, (const int8_t *)w->classifier, 64, 13, 0, x->current, s->v_class,
              x->classes, w->thresholds[LAYER_CLASSIFIER], 32);
    if (checkpoint) {
        uint8_t spikes[13];
        int32_t potential[13];
        estu_peek_tensor(r, x->classes, spikes, 13);
        estu_peek_tensor(r, s->v_class, potential, sizeof(potential));
        estu_checkpoint_class(checkpoint, t, spikes, potential);
    }
    decode_output(r, x->classes, output);
    a->current_len = t + 1;
    if (!r)
        free(x);
    if (r)
        r->timesteps++;
    return r && r->failed ? -1 : 0;
}
int estu_run_timestep_debug(const estu_weights_t *w, estu_neuron_state_t *s,
                            estu_attention_state_t *a, const uint8_t input[32], int t,
                            estu_output_t *out, FILE *checkpoint) {
    return estu_run_timestep_profiled(w, s, a, input, t, out, checkpoint, NULL);
}
int estu_run_timestep(const estu_weights_t *w, estu_neuron_state_t *s, estu_attention_state_t *a,
                      const uint8_t input[32], int t, estu_output_t *out) {
    return estu_run_timestep_debug(w, s, a, input, t, out, NULL);
}
int estu_predict(const int counts[NUM_CLASSES]) {
    int winner = 0;
    for (int c = 1; c < NUM_CLASSES; c++)
        if (counts[c] > counts[winner])
            winner = c;
    return winner;
}
int estu_run_inference(const estu_weights_t *weights, const uint8_t input[NUM_TIMESTEPS][INPUT_DIM],
                       int timesteps, estu_output_t *output) {
    if (!weights || !input || !output || timesteps < 1 || timesteps > NUM_TIMESTEPS)
        return -1;
    for (int t = 0; t < timesteps; t++)
        for (int i = 0; i < INPUT_DIM; i++)
            if (input[t][i] > 1)
                return -1;
    estu_attention_state_t *attention = calloc(1, sizeof(*attention));
    if (!attention)
        return -1;
    estu_neuron_state_t state;
    estu_reset_state(&state, attention);
    estu_output_t result = {0};
    for (int t = 0; t < timesteps; t++)
        if (estu_run_timestep(weights, &state, attention, input[t], t, &result)) {
            free(attention);
            return -1;
        }
    free(attention);
    result.predicted_class = estu_predict(result.spike_counts);
    *output = result;
    return 0;
}
