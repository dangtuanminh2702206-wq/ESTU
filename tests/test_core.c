#include "../include/estu_functional.h"
#include "../include/estu_lif.h"
#include "../include/estu_operators.h"
#include <assert.h>
#include <math.h>
#include <string.h>

static void test_operators(void) {
    const uint8_t spikes[3] = {1, 0, 1};
    const int8_t weights[3] = {5, -7, -3};
    const int16_t integers[3] = {2, -1, 3};
    int32_t current[HEAD_DIM];
    estu_dense_spike(spikes, weights, current, 3, 1);
    assert(current[0] == 2);
    estu_dense_integer(integers, weights, current, 3, 1);
    assert(current[0] == 8);
    uint8_t q[HEAD_DIM] = {1, 1, 1};
    uint8_t k[HEAD_DIM] = {1, 0, 1, 1};
    int8_t score[3];
    estu_qk(q, k, 1, score);
    assert(score[0] == 2);
    int8_t values[3 * HEAD_DIM] = {0};
    values[0] = values[2 * HEAD_DIM] = 1;
    const int8_t scores[3] = {2, 3, 4};
    estu_attention_v(scores, values, 3, current);
    assert(current[0] == 6 && current[1] == 0);
    int16_t result[3];
    estu_sum_spikes(spikes, spikes, result, 3);
    assert(result[0] == 2 && result[1] == 0 && result[2] == 2);
    estu_sum_residual(integers, spikes, result, 3);
    assert(result[0] == 3 && result[1] == -1 && result[2] == 4);
    puts("PASS Dense, Sum, QK and attention with hand-calculated examples.");
}

static void test_lif(void) {
    const int32_t current[4] = {1, 1, 2, 0};
    const int16_t expected[4] = {32, 48, 0, 0};
    int16_t state = 0;
    uint8_t spike = 0;
    for (int t = 0; t < 4; t++) {
        estu_lif_int16(current + t, &state, &spike, 1, DEFAULT_DECAY, 64);
        assert(state == expected[t] && spike == (t == 2));
    }
    const int32_t zero = 0, equal = 2, edge = 1024, large = 32768;
    state = -3;
    estu_lif_int16(&zero, &state, &spike, 1, DEFAULT_DECAY, 64);
    assert(state == -1 && spike == 0);
    state = 0;
    estu_lif_int16(&equal, &state, &spike, 1, DEFAULT_DECAY, 64);
    assert(state == 0 && spike == 1);
    state = 0;
    estu_lif_int16(&edge, &state, &spike, 1, DEFAULT_DECAY, 64);
    assert(state == -32768 && spike == 0);
    int32_t state32 = 0;
    estu_lif_int32(&large, &state32, &spike, 1, DEFAULT_DECAY, 64);
    assert(state32 == 0 && spike == 0);
    state32 = INT32_MIN;
    estu_lif_int32(&zero, &state32, &spike, 1, DEFAULT_DECAY, 64);
    assert(state32 == 0);
    puts("PASS LIF sequence, equality/reset, negative voltage, int16 narrowing and int32 wrap.");
}

static void test_preprocess(void) {
    const int8_t delta[1] = {2};
    const float raw[4] = {2.5f, -2.5f, 3.5f, -3.5f};
    uint8_t spikes[8] = {0};
    assert(estu_raw_to_spikes(raw, spikes, 4, 1, delta, 1.0f) == 0);
    const uint8_t expected[8] = {0, 0, 0, 0, 1, 0, 0, 1};
    assert(memcmp(spikes, expected, sizeof(expected)) == 0);
    uint8_t before[8];
    memcpy(before, spikes, sizeof(before));
    const float invalid[1] = {NAN};
    assert(estu_raw_to_spikes(invalid, spikes, 1, 1, delta, 1) == -1);
    assert(memcmp(spikes, before, sizeof(before)) == 0);
    assert(estu_raw_to_spikes(raw, spikes, 4, 33, delta, 1) == -1);
    puts("PASS raw quantization ties-to-even and rejected non-finite/dimension input.");
}

/* Hai ngưỡng này phân biệt vi mã với phép cắt phần lẻ của notebook.
 * Với beta = 2048, u = v_old/2 + 32*I. Chọn v_old chẵn để đặt u đúng biên. */
static void test_microcode_thresholds(void) {
    static estu_weights_t weights;
    assert(estu_load_weights(&weights, "data") == 0);
    const int layers[] = {LAYER_OUT_PROJ, LAYER_MLP1};
    const int thresholds[] = {3820, 4610}; /* instr_mem.txt, op20 và op22 */
    for (int i = 0; i < 2; ++i) {
        int theta = weights.thresholds[layers[i]];
        assert(theta == thresholds[i]);
        int32_t current = theta / 32;
        for (int u = theta - 1; u <= theta; ++u) {
            int16_t state = (int16_t)(2 * (u - 32 * current));
            uint8_t spike = 0;
            estu_lif_int16(&current, &state, &spike, 1, DEFAULT_DECAY, theta);
            assert(spike == (u == theta));
            assert(state == (spike ? 0 : u));
        }
    }
    puts("PASS microcode op20/op22 thresholds, subthreshold state and reset at equality.");
}

static void test_state(void) {
    static estu_weights_t weights;
    static estu_neuron_state_t state, state_before;
    static estu_attention_state_t attention, attention_before;
    estu_output_t output = {0}, output_before;
    uint8_t spikes[INPUT_DIM] = {0};
    assert(estu_load_weights(&weights, "data") == 0);
    estu_reset_state(&state, &attention);
    assert(estu_run_timestep(&weights, &state, &attention, spikes, 1, &output) == -1);
    state_before = state;
    attention_before = attention;
    output_before = output;
    spikes[INPUT_DIM - 1] = 2;
    assert(estu_run_timestep(&weights, &state, &attention, spikes, 0, &output) == -1);
    assert(!memcmp(&state, &state_before, sizeof(state)));
    assert(!memcmp(&attention, &attention_before, sizeof(attention)));
    assert(!memcmp(&output, &output_before, sizeof(output)));
    spikes[INPUT_DIM - 1] = 0;
    assert(estu_run_timestep(&weights, &state, &attention, spikes, 0, &output) == 0);
    estu_reset_state(&state, &attention);
    assert(!memcmp(&state, &state_before, sizeof(state)));
    assert(!memcmp(&attention, &attention_before, sizeof(attention)));
    static uint8_t stream[NUM_TIMESTEPS][INPUT_DIM];
    static uint8_t first[NUM_CLASSES];
    assert(estu_load_input(stream, "data/input_spikes.bin") == 0);
    static float raw[NUM_TIMESTEPS * NUM_CHANNELS];
    static uint8_t encoded[NUM_TIMESTEPS][INPUT_DIM];
    const int8_t delta[NUM_CHANNELS] = {8, 9, 7, 9, 9, 6, 7, 7, 7, 9, 8, 7, 9, 6, 8, 6};
    assert(estu_load_raw(raw, "readable_txt/raw_input.txt", NUM_TIMESTEPS, NUM_CHANNELS) == 0);
    assert(estu_raw_to_spikes(raw, &encoded[0][0], NUM_TIMESTEPS, NUM_CHANNELS, delta,
                              127.0f / 39.0f) == 0);
    assert(!memcmp(stream, encoded, sizeof(stream)));
    assert(estu_run_timestep(&weights, &state, &attention, stream[0], 0, &output) == 0);
    for (int c = 0; c < NUM_CLASSES; c++)
        first[c] = (uint8_t)output.spike_counts[c];
    estu_output_t complete = {0};
    const uint8_t (*input)[INPUT_DIM] = (const uint8_t (*)[INPUT_DIM])stream;
    assert(estu_run_inference(&weights, input, 1, &complete) == 0);
    for (int c = 0; c < NUM_CLASSES; c++)
        assert(complete.spike_counts[c] == first[c]);
    /* API C không gắn runtime cũng phải cho đúng đủ 200 bước như bản CLI. */
    const int expected_counts[NUM_CLASSES] = {0, 2, 0, 0, 4, 0, 4, 0, 0, 2, 0, 1, 0};
    assert(estu_run_inference(&weights, input, NUM_TIMESTEPS, &complete) == 0);
    for (int c = 0; c < NUM_CLASSES; c++)
        assert(complete.spike_counts[c] == expected_counts[c]);
    assert(complete.predicted_class == 4); /* Lớp 4 và 6 cùng phát 4 spike. */
    puts("PASS public inference API at T=200, all spike counts and tie-breaking.");
    assert(estu_run_inference(&weights, input, 201, &complete) == -1);
    puts("PASS timestep ordering, atomic input validation, reset and inference API.");
    puts("PASS raw preprocessing matches all 6400 official encoded input bits.");
}

int main(void) {
    test_operators();
    test_lif();
    test_preprocess();
    test_microcode_thresholds();
    test_state();
    return 0;
}
