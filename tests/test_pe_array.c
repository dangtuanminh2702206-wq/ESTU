#include "../include/estu_pe_array.h"
#include <assert.h>
#include <string.h>

static void setup(estu_runtime_t *r, int rows, int cols, int mac_lanes, int and_lanes) {
    memset(r, 0, sizeof(*r));
    r->config = estu_default_execution_config();
    r->config.pe_rows = rows;
    r->config.pe_cols = cols;
    r->config.mac_lanes_per_pe = mac_lanes;
    r->config.and_lanes_per_pe = and_lanes;
    strcpy(r->config.config_id, "pe_unit");
    r->head = -1;
}

static void test_hand_calculated_dense(void) {
    estu_runtime_t r;
    const int16_t x[5] = {2, -1, 3, 4, 0};
    const int8_t w[10] = {1, 2, -1, 3, 4, -2, 1, 2, 0, -1};
    int32_t acc[2] = {5, -2};
    setup(&r, 2, 2, 2, 1);
    estu_pe_dense(&r, x, w, acc, 2, 5, 0);
    assert(acc[0] == 14 && acc[1] == -1);
    assert(r.op[0].mul == 10 && r.op[0].add == 10 && !r.op[0].skipped_zero);
    const estu_arch_metrics_t *a = &r.op[0].arch;
    assert(a->pe_dispatch_calls == 1 && a->pe_compute_steps == 2);
    assert(a->pe_active_slots == 10 && a->pe_idle_slots == 6);
    assert(a->pe_potential_ops == 10 && a->pe_reduction_adds == 6);
    assert(a->buffer_to_pe_bytes == 38 && a->pe_to_buffer_bytes == 8);
    assert(a->local_read_bytes == 38 && a->local_write_bytes == 8);

    const uint8_t spikes[5] = {1, 0, 1, 1, 0};
    setup(&r, 2, 2, 2, 1);
    acc[0] = 5;
    acc[1] = -2;
    estu_pe_dense(&r, spikes, w, acc, 2, 5, 1);
    assert(acc[0] == 8 && acc[1] == -2);
    assert(r.op[0].mul == 0 && r.op[0].add == 6 && r.op[0].skipped_zero == 4);
    a = &r.op[0].arch;
    assert(a->pe_active_slots == 6 && a->pe_idle_slots == 10);
    assert(a->pe_skipped_zero == 4 && a->pe_reduction_adds == 4);
    assert(a->buffer_to_pe_bytes == 28 && a->pe_to_buffer_bytes == 8);

    /* r == NULL is the same arithmetic without instrumentation. */
    acc[0] = 5;
    acc[1] = -2;
    estu_pe_dense(NULL, x, w, acc, 2, 5, 0);
    assert(acc[0] == 14 && acc[1] == -1);
    puts("PASS PE Dense hand arithmetic, incoming accumulators, tail/zero slots and bytes.");
}

static void test_lane_width_and_classifier_tail(void) {
    /* Ví dụ 3 đầu ra x 5 reduction: 4 bước, 15 active, 17 idle. */
    {
        const int16_t input[5] = {1, 2, 3, 4, 5};
        const int8_t weights[15] = {1, 1, 1, 1, 1, 2, 2, 2, 2, 2, -1, -1, -1, -1, -1};
        int32_t output[3] = {0};
        estu_runtime_t r;
        setup(&r, 2, 2, 2, 1);
        estu_pe_dense(&r, input, weights, output, 3, 5, 0);
        assert(output[0] == 15 && output[1] == 30 && output[2] == -15);
        assert(r.op[0].arch.pe_compute_steps == 4 && r.op[0].arch.pe_active_slots == 15);
        assert(r.op[0].arch.pe_idle_slots == 17 && r.op[0].arch.pe_reduction_adds == 9);
    }
    const int16_t x[7] = {1, 2, -1, 3, -2, 0, 4}; /* sum == 7 */
    int8_t w[13 * 7];
    for (int row = 0; row < 13; row++)
        for (int k = 0; k < 7; k++)
            w[row * 7 + k] = (int8_t)(row - 6);
    for (int lanes = 1; lanes <= 4; lanes *= 2) {
        estu_runtime_t r;
        setup(&r, 16, 2, lanes, 1);
        int32_t result[13] = {0};
        estu_pe_dense(&r, x, w, result, 13, 7, 0);
        for (int row = 0; row < 13; row++)
            assert(result[row] == 7 * (row - 6));
        const estu_arch_metrics_t *a = &r.op[0].arch;
        uint64_t steps = (uint64_t)((7 + 2 * lanes - 1) / (2 * lanes));
        assert(a->pe_compute_steps == steps && a->pe_active_slots == 91);
        assert(a->pe_idle_slots == steps * 16 * 2 * (uint64_t)lanes - 91);
        assert(a->pe_potential_ops == 91 && r.op[0].mul == 91 && r.op[0].add == 91);
        assert(a->buffer_to_pe_bytes == 13 * 7 * 3 + 13 * 4);
        assert(a->pe_to_buffer_bytes == 13 * 4);
    }
    puts("PASS PE SIMD widths 1/2/4 and 13-output tail on a 16-row array.");
}

static void test_qk_and_lanes(void) {
    uint8_t q[16] = {1, 1, 0, 1};
    uint8_t k[3 * 16] = {0};
    k[0] = k[1] = 1;                /* dot == 2 */
    k[16 + 1] = k[16 + 3] = 1;      /* dot == 2 */
    for (int d = 0; d < 16; d++)
        k[32 + d] = 1;             /* dot == 3 */
    for (int lanes = 1; lanes <= 4; lanes *= 2) {
        estu_runtime_t r;
        int8_t out[3] = {-1, -1, -1};
        setup(&r, 2, 3, 4, lanes);
        estu_pe_qk(&r, q, k, out, 3);
        assert(out[0] == 2 && out[1] == 2 && out[2] == 3);
        assert(r.op[0].bit_and == 48 && r.op[0].add == 48 && r.op[0].popcount16 == 3);
        assert(!r.op[0].mul && !r.op[0].skipped_zero);
        const estu_arch_metrics_t *a = &r.op[0].arch;
        uint64_t steps = (uint64_t)(2 * ((16 + 3 * lanes - 1) / (3 * lanes)));
        assert(a->pe_compute_steps == steps && a->pe_active_slots == 48);
        assert(a->pe_idle_slots == steps * 2 * 3 * (uint64_t)lanes - 48);
        assert(a->buffer_to_pe_bytes == 96 && a->pe_to_buffer_bytes == 3);
    }
    puts("PASS PE QK AND lanes 1/2/4, zero bits still compute AND/add, byte output.");
}

static void test_attention_and_trace(void) {
    estu_runtime_t r;
    setup(&r, 2, 1, 2, 1);
    const int8_t scores[3] = {2, -3, 4};
    const int8_t values[6] = {1, 0, 0, 1, 1, 1};
    int32_t result[2] = {1, 2};
    r.pe_trace = tmpfile();
    assert(r.pe_trace);
    estu_pe_trace_header(r.pe_trace);
    r.t = 3;
    r.operation = 2;
    r.tile_index = 17;
    estu_pe_attention(&r, scores, values, result, 3, 2);
    assert(result[0] == 7 && result[1] == 3);
    const estu_op_metrics_t *m = &r.op[2];
    assert(m->mul == 4 && m->add == 4 && m->skipped_zero == 2);
    assert(m->arch.pe_compute_steps == 2 && m->arch.pe_active_slots == 4);
    assert(m->arch.pe_idle_slots == 4 && m->arch.pe_potential_ops == 6);
    assert(m->arch.buffer_to_pe_bytes == 20 && m->arch.pe_to_buffer_bytes == 8);
    assert(r.pe_trace_rows == 1);
    rewind(r.pe_trace);
    char line[1024];
    assert(fgets(line, sizeof(line), r.pe_trace) && strstr(line, "config_id,dataflow"));
    assert(fgets(line, sizeof(line), r.pe_trace));
    assert(strstr(line, ",3,2,-1,17,attention,0,2,0,3,2,1,2,4,4,6,2,2,20,8,20,8,0\n"));
    assert(!fgets(line, sizeof(line), r.pe_trace));
    fclose(r.pe_trace);
    puts("PASS PE Attention zero masks, live accumulation and one real dispatch trace event.");
}

int main(void) {
    test_hand_calculated_dense();
    test_lane_width_and_classifier_tail();
    test_qk_and_lanes();
    test_attention_and_trace();
    return 0;
}
