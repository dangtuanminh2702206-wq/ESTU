#include "../include/estu_buffer.h"
#include "../include/estu_kernels.h"
#include "../include/estu_model.h"
#include <assert.h>
#include <limits.h>
#include <string.h>

static void test_cache(void) {
    uint8_t dram[192] = {0}, value;
    estu_buffer_t *b = estu_buffer_create(128, 64);
    assert(b);
    int id = estu_buffer_register(b, "test", dram, sizeof(dram), 1);
    assert(id == 0);
    assert(estu_buffer_register(b, "same", dram, sizeof(dram), 1) == id);
    assert(estu_buffer_register(b, "alias", dram + 1, 32, 1) == -1);
    const size_t sequence[] = {0, 64, 0, 128, 0, 64};
    for (size_t i = 0; i < 6; i++)
        assert(estu_buffer_read(b, id, sequence[i], &value, 1, 0) == 0);
    const estu_dram_metrics_t *m = estu_buffer_op_metrics(b, 0);
    assert(m->fills == 4 && m->misses == 4 && m->hits == 2 && m->evictions == 2);
    assert(m->read_bytes == 256 && m->write_bytes == 0);
    value = 7;
    assert(estu_buffer_write(b, id, 64, &value, 1, 1) == 0 && dram[64] == 0);
    estu_dram_metrics_t before = *estu_buffer_op_metrics(b, 1);
    value = 0;
    assert(estu_buffer_peek(b, dram + 64, &value, 1) == 0 && value == 7);
    assert(!memcmp(&before, estu_buffer_op_metrics(b, 1), sizeof(before)));
    assert(estu_buffer_flush(b) == 0 && dram[64] == 7);
    assert(estu_buffer_op_metrics(b, 1)->write_bytes == 64);
    assert(estu_buffer_flush(b) == 0 && estu_buffer_op_metrics(b, 1)->write_bytes == 64);
    assert(estu_buffer_read(b, id, 192, &value, 1, 0) == -1);
    estu_buffer_destroy(b);

    uint8_t tail[3] = {1, 2, 3};
    b = estu_buffer_create(64, 64);
    id = estu_buffer_register(b, "tail", tail, 3, 1);
    value = 9;
    assert(estu_buffer_write(b, id, 2, &value, 1, 2) == 0 && tail[2] == 3);
    assert(estu_buffer_op_metrics(b, 2)->read_bytes == 3); /* write allocate */
    assert(estu_buffer_flush(b) == 0 && tail[2] == 9);
    assert(estu_buffer_op_metrics(b, 2)->write_bytes == 3);
    estu_buffer_destroy(b);

    b = estu_buffer_create(64, 64);
    id = estu_buffer_register(b, "readonly", tail, 3, 0);
    assert(estu_buffer_write(b, id, 0, &value, 1, 0) == -1);
    assert(estu_buffer_op_metrics(b, 0)->fills == 0);
    estu_buffer_destroy(b);
    puts("PASS hand-checked LRU order, dirty writeback, write allocation, tail lines and observer "
         "isolation.");
}

static void test_dense_metrics(void) {
    const uint8_t input[3] = {1, 0, 1};
    const int8_t weight[3] = {5, -7, -3};
    for (int capacity = 64; capacity <= 128; capacity += 64) {
        int32_t current = 0;
        estu_execution_config_t c = estu_default_execution_config();
        c.tile_m = 2; c.tile_k = 2; c.history_tile = 2; c.buffer_bytes = (size_t)capacity;
        estu_runtime_t *r = estu_runtime_create(&c, NULL);
        assert(r);
        assert(!estu_register_tensor(r, "x", input, 3, 0));
        assert(!estu_register_tensor(r, "w", weight, 3, 0));
        assert(!estu_register_tensor(r, "current", &current, 4, 1));
        estu_runtime_position(r, 0, 0, -1);
        estu_dense_spike_profiled(r, input, weight, &current, 3, 1);
        assert(!estu_runtime_finish(r) && current == 2);
        assert(r->op[0].calls[F_DENSE_SPIKE] == 1);
        assert(r->op[0].calls[F_DENSE_SPIKE_TILE] == 2);
        assert(r->op[0].calls[F_LOAD] == 4 && r->op[0].calls[F_STORE] == 1);
        assert(r->op[0].calls[F_READ_ELEMENT] == 6 && r->op[0].read_bytes == 6);
        assert(r->op[0].write_elements == 1 && r->op[0].write_bytes == 4);
        assert(r->op[0].add == 2 && r->op[0].skipped_zero == 1 && r->op[0].mul == 0);
        const estu_dram_metrics_t *m = estu_buffer_op_metrics(r->buffer, 0);
        assert(m->read_bytes == (capacity == 64 ? 16u : 10u));
        assert(m->write_bytes == 4);
        estu_runtime_destroy(r);
    }
    puts("PASS actual tiled Dense data path, call counts and modeled DRAM bytes for two cache "
         "capacities.");
}

static void test_lif_metrics(void) {
    const struct {
        int32_t x, old, threshold, state;
        int bits, spike, sub;
    } cases[] = {{1, 0, 64, 32, 16, 0, 5},        {0, -3, 64, -1, 16, 0, 8},
                 {1024, 0, 64, -32768, 16, 0, 6}, {2, 0, 64, 0, 16, 1, 5},
                 {1, 0, 0, 32, 16, 0, 5},         {32768, 0, 64, 0, 32, 0, 5},
                 {0, INT32_MIN, 64, 0, 32, 0, 6}, {-1, 0, 64, -32, 16, 0, 8}};
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int32_t state32 = cases[i].old, x = cases[i].x;
        int16_t state16 = (int16_t)cases[i].old;
        uint8_t spike = 0;
        void *state = cases[i].bits == 16 ? (void *)&state16 : (void *)&state32;
        size_t width = cases[i].bits == 16 ? 2 : 4;
        estu_execution_config_t c = estu_default_execution_config();
        estu_runtime_t *r = estu_runtime_create(&c, NULL);
        assert(r);
        assert(!estu_register_tensor(r, "current", &x, 4, 0));
        assert(!estu_register_tensor(r, "state", state, width, 1));
        assert(!estu_register_tensor(r, "spike", &spike, 1, 1));
        estu_lif_profiled(r, &x, state, &spike, 1, 2048, cases[i].threshold, cases[i].bits);
        assert(!estu_runtime_finish(r));
        assert(spike == cases[i].spike &&
               (cases[i].bits == 16 ? state16 : state32) == cases[i].state);
        const estu_lif_metrics_t *m = &r->op[0].lif;
        assert(m->mul == 3 && m->add == 1 && m->sub == (uint64_t)cases[i].sub);
        assert(m->div == 5 && m->bit_and == 4 && m->shift == 4 && m->wraps == 4);
        assert(m->compare == (cases[i].threshold > 0 ? 6u : 5u));
        assert(m->logical_and == 1 && m->select == 1);
        assert(r->op[0].calls[F_LIF_NEURON] == 1 && r->op[0].calls[F_WRAP] == 4);
        estu_runtime_destroy(r);
    }
    puts("PASS LIF arithmetic/bit/compare/short-circuit counts, negative values and int16/int32 "
         "wrap.");
}
int main(void) {
    test_cache();
    test_dense_metrics();
    test_lif_metrics();
    return 0;
}
