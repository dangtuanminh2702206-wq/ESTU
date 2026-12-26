#include "../include/estu_dataflow.h"
#include "../include/estu_kernels.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static estu_execution_config_t config(estu_dataflow_t flow, size_t local) {
    estu_execution_config_t c = estu_default_execution_config();
    c.dataflow = flow; c.tile_m = 2; c.tile_k = 2; c.history_tile = 1;
    c.local_buffer_bytes = local;
    return c;
}
static void dense_case(estu_dataflow_t flow, size_t local, int readonly,
                        uint64_t loads, uint64_t stores, uint64_t spills) {
    int16_t input[5] = {-2, 0, 3, -1, 4};
    int8_t weight[20 * 5];
    int32_t output[20] = {0}, expected[20] = {0}, actual[20];
    for (int row = 0; row < 20; row++) for (int k = 0; k < 5; k++) {
        weight[row * 5 + k] = (int8_t)(row + k - 3);
        expected[row] += (int32_t)input[k] * weight[row * 5 + k];
    }
    estu_execution_config_t c = config(flow, local);
    estu_runtime_t *r = estu_runtime_create(&c, NULL);
    assert(r);
    assert(!estu_register_tensor(r, "x", input, sizeof(input), 0));
    assert(!estu_register_tensor(r, "w", weight, sizeof(weight), !readonly));
    assert(!estu_register_tensor(r, "y", output, sizeof(output), 1));
    estu_dense_integer_profiled(r, input, weight, output, 5, 20);
    estu_peek_tensor(r, output, actual, sizeof(actual));
    assert(!r->failed && !memcmp(actual, expected, sizeof(expected)));
    estu_op_metrics_t *m = &r->op[0];
    assert(m->calls[F_LOAD] == loads && m->calls[F_STORE] == stores);
    assert(m->calls[F_DENSE_INTEGER_TILE] == 30 && m->mul == 100 && m->add == 100);
    assert(m->arch.psum_spills == spills && m->arch.psum_reloads == spills);
    assert(m->arch.psum_read_bytes == spills * 8 && m->arch.psum_write_bytes == spills * 8);
    assert(m->arch.local_peak <= local);
    if (flow == ESTU_IS) assert(m->arch.input_reuse == 27);
    if (flow == ESTU_WS && readonly && local >= 128) {
        uint64_t old_loads = m->calls[F_LOAD];
        estu_dense_integer_profiled(r, input, weight, output, 5, 20);
        assert(m->calls[F_LOAD] - old_loads == 30 && m->arch.weight_reuse == 30);
        estu_peek_tensor(r, output, actual, sizeof(actual));
        assert(!memcmp(actual, expected, sizeof(expected)));
        estu_dataflow_invalidate_weights(r);
        old_loads = m->calls[F_LOAD];
        estu_dense_integer_profiled(r, input, weight, output, 5, 20);
        assert(m->calls[F_LOAD] - old_loads == 60 && m->arch.weight_reuse == 30);
    }
    if (flow == ESTU_WS && !readonly) {
        /* Ghi qua cache, sau đó tính lại cùng địa chỉ. WS phải lấy dữ liệu mới. */
        const int8_t changed = (int8_t)(weight[0] + 1);
        expected[0] += input[0];
        estu_store_tensor(r, weight, &changed, 1, 1, 1, 1, "i8");
        uint64_t before = m->calls[F_LOAD];
        estu_dense_integer_profiled(r, input, weight, output, 5, 20);
        estu_peek_tensor(r, output, actual, sizeof(actual));
        assert(!r->failed && !memcmp(actual, expected, sizeof(expected)));
        assert(m->calls[F_LOAD] - before == 60 && m->arch.weight_reuse == 0);
        puts("PASS WS reloads modified data on the second call (60 loads, no stale tile).");
    }
    assert(!estu_runtime_finish(r));
    estu_runtime_destroy(r);
}
static void attention_case(size_t local, uint64_t loads, uint64_t stores, uint64_t spills) {
    int8_t score[5] = {1, 2, 3, 4, 5}, value[5 * 16];
    int32_t output[16] = {0}, expected[16] = {0}, actual[16];
    for (int t = 0; t < 5; t++) for (int d = 0; d < 16; d++) {
        value[t * 16 + d] = (int8_t)((t + d) % 2);
        expected[d] += score[t] * value[t * 16 + d];
    }
    estu_execution_config_t c = config(ESTU_IS, local);
    estu_runtime_t *r = estu_runtime_create(&c, NULL);
    assert(r);
    assert(!estu_register_tensor(r, "score", score, sizeof(score), 0));
    assert(!estu_register_tensor(r, "value", value, sizeof(value), 1));
    assert(!estu_register_tensor(r, "out", output, sizeof(output), 1));
    estu_attention_profiled(r, score, value, 5, output);
    estu_peek_tensor(r, output, actual, sizeof(actual));
    assert(!r->failed && !memcmp(actual, expected, sizeof(actual)));
    estu_op_metrics_t *m = &r->op[0];
    assert(m->calls[F_LOAD] == loads && m->calls[F_STORE] == stores);
    assert(m->calls[F_ATTENTION_TILE] == 40 && m->mul == 40 && m->add == 40);
    assert(m->arch.input_reuse == 35 && m->arch.psum_spills == spills &&
           m->arch.psum_reloads == spills && m->arch.local_peak <= local);
    estu_runtime_destroy(r);
}
static void qk_case(estu_dataflow_t flow, uint64_t loads) {
    uint8_t query[16], keys[5 * 16];
    int8_t output[5] = {0}, actual[5];
    memset(query, 1, sizeof(query)); memset(keys, 1, sizeof(keys));
    estu_execution_config_t c = config(flow, 64);
    estu_runtime_t *r = estu_runtime_create(&c, NULL);
    assert(r);
    assert(!estu_register_tensor(r, "q", query, sizeof(query), 1));
    assert(!estu_register_tensor(r, "k", keys, sizeof(keys), 1));
    assert(!estu_register_tensor(r, "s", output, sizeof(output), 1));
    estu_qk_profiled(r, query, keys, 5, output);
    estu_peek_tensor(r, output, actual, sizeof(actual));
    for (int i = 0; i < 5; i++) assert(actual[i] == 16);
    assert(!r->failed && r->op[0].calls[F_LOAD] == loads);
    assert(!r->op[0].arch.weight_reuse);
    assert(r->op[0].arch.input_reuse == ((flow == ESTU_IS || flow == ESTU_BASELINE) ? 4u : 0u));
    estu_runtime_destroy(r);
}
static void ws_variable_lru(void) {
    int8_t weight[80], staging[24];
    for (int i = 0; i < 80; i++) weight[i] = (int8_t)i;
    estu_execution_config_t c = config(ESTU_WS, 64);
    estu_runtime_t *r = estu_runtime_create(&c, NULL);
    assert(r && !estu_register_tensor(r, "w", weight, sizeof(weight), 0));
    const int8_t *p = estu_dataflow_load_weights(r, weight, staging, 2, 8, 8, 8); /* A16 */
    assert(!memcmp(p, weight, 16));
    estu_dataflow_load_weights(r, weight + 16, staging, 3, 8, 8, 8); /* B24 */
    estu_dataflow_load_weights(r, weight, staging, 2, 8, 8, 8); /* refresh A */
    estu_dataflow_load_weights(r, weight + 40, staging, 2, 8, 8, 8); /* C16, full64 */
    estu_dataflow_load_weights(r, weight + 56, staging, 1, 8, 8, 8); /* D8 evicts B */
    assert(r->op[0].calls[F_LOAD] == 4 && r->op[0].arch.local_peak == 64);
    estu_dataflow_load_weights(r, weight, staging, 2, 8, 8, 8);
    estu_dataflow_load_weights(r, weight + 40, staging, 2, 8, 8, 8);
    estu_dataflow_load_weights(r, weight + 56, staging, 1, 8, 8, 8);
    assert(r->op[0].arch.weight_reuse == 4);
    p = estu_dataflow_load_weights(r, weight + 16, staging, 3, 8, 8, 8); /* B miss, evict A */
    assert(!memcmp(p, weight + 16, 24));
    assert(r->op[0].calls[F_LOAD] == 5);
    estu_dataflow_load_weights(r, weight, staging, 2, 8, 8, 8);
    assert(r->op[0].calls[F_LOAD] == 6 && !r->failed);
    estu_dataflow_invalidate_weights(r);
    /* Same pointer with a different shape/stride is a distinct tile key. */
    estu_dataflow_load_weights(r, weight, staging, 2, 8, 8, 8);
    estu_dataflow_load_weights(r, weight, staging, 1, 16, 16, 8);
    assert(r->op[0].calls[F_LOAD] == 8);
    /* A later stage needs 64 bytes: every retained weight must leave first. */
    estu_scratch_used(r, 64);
    estu_dataflow_load_weights(r, weight, staging, 2, 8, 8, 8);
    assert(r->op[0].calls[F_LOAD] == 9 && r->op[0].arch.local_peak == 64);
    estu_runtime_destroy(r);
}
int main(void) {
    estu_execution_config_t c = config(ESTU_IS, 64);
    assert(estu_dataflow_required_bytes(&c) == 33);
    c.tile_m = 32; c.tile_k = 128; c.local_buffer_bytes = 4416;
    assert(!estu_execution_config_valid(&c));
    dense_case(ESTU_BASELINE, 64, 1, 60, 10, 0);
    dense_case(ESTU_OS, 64, 1, 60, 10, 0);
    dense_case(ESTU_IS, 128, 1, 33, 10, 0);
    dense_case(ESTU_IS, 64, 1, 53, 30, 20);
    dense_case(ESTU_WS, 128, 1, 60, 10, 0);
    dense_case(ESTU_WS, 64, 1, 60, 10, 0);
    dense_case(ESTU_WS, 128, 0, 60, 10, 0);
    attention_case(128, 45, 8, 0);
    attention_case(64, 77, 40, 32);
    for (int flow = ESTU_BASELINE; flow <= ESTU_OS; flow++)
        qk_case((estu_dataflow_t)flow, (flow == ESTU_BASELINE || flow == ESTU_IS) ? 6 : 10);
    ws_variable_lru();
    puts("PASS real IS/WS/OS schedules, exact hand-matrix calls, true psum spills, bounded local "
         "storage, immutable WS reuse/invalidation and mutable K/V safety.");
    return 0;
}
