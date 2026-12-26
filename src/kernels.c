#include "../include/estu_kernels.h"
#include "../include/estu_dataflow.h"
#include "../include/estu_pe_array.h"
#include <string.h>

static int minimum(int a, int b) {
    return a < b ? a : b;
}
static int dimensions_valid(estu_runtime_t *r, int a, int maximum_a, int b, int maximum_b) {
    int valid = a >= 0 && a <= maximum_a && b >= 0 && b <= maximum_b;
    if (!valid && r)
        r->failed = 1;
    return valid;
}
static void shape(char text[32], int rows, int cols) {
    snprintf(text, 32, "%dx%d", rows, cols);
}

static void compute_dense_spike_tile(estu_runtime_t *r, const uint8_t *x, const int8_t *w,
                                     int32_t *acc, int rows, int reduction) {
    char a[32], b[32], out[32];
    shape(a, 1, reduction);
    shape(b, rows, reduction);
    shape(out, rows, 1);
    estu_compute_event(r, F_DENSE_SPIKE_TILE, a, b, out);
    estu_pe_dense(r, x, w, acc, rows, reduction, 1);
}
static void compute_dense_integer_tile(estu_runtime_t *r, const int16_t *x, const int8_t *w,
                                       int32_t *acc, int rows, int reduction) {
    char a[32], b[32], out[32];
    shape(a, 1, reduction);
    shape(b, rows, reduction);
    shape(out, rows, 1);
    estu_compute_event(r, F_DENSE_INTEGER_TILE, a, b, out);
    estu_pe_dense(r, x, w, acc, rows, reduction, 0);
}

/* A tile's accumulator remains live until all reduction chunks have run (OS).
 * IS instead keeps one input chunk live across the output tiles. If the complete
 * accumulator vector does not fit, only the current output tile is local and
 * unfinished sums are really stored to/reloaded from the registered output. */
static void dense_profiled(estu_runtime_t *r, const void *x, const int8_t *w,
                           int32_t *current, int inputs, int outputs, int spike) {
    if (!dimensions_valid(r, inputs, 128, outputs, 128)) return;
    estu_count_call(r, spike ? F_DENSE_SPIKE : F_DENSE_INTEGER);
    estu_execution_config_t c = r ? r->config : estu_default_execution_config();
    int16_t input_storage[128];
    void *input = input_storage;
    int8_t weight[32 * 128];
    int32_t full_acc[128] = {0};
    size_t width = spike ? 1 : 2;
    int is = c.dataflow == ESTU_IS;
    size_t max_staging = (size_t)minimum(c.tile_k, inputs) *
                         (width + (size_t)minimum(c.tile_m, outputs));
    int retain_all = !r || max_staging + (size_t)outputs * 4 <= c.local_buffer_bytes;
    if (is) {
        /* IS: giữ input[k:k+tile_k], lần lượt dùng cho tất cả output tile.
         * Thiếu chỗ giữ cả vector acc thì ghi partial sum ra tensor current;
         * lượt k tiếp theo đọc lại tensor đó, nên traffic tăng có căn cứ. */
        estu_dataflow_event(r, retain_all ? "retain_all" : "spill_schedule", "psum",
                            1, outputs, (size_t)outputs * 4);
        for (int k = 0; k < inputs; k += c.tile_k) {
            int count = minimum(c.tile_k, inputs - k);
            size_t active_acc = (size_t)(retain_all ? outputs : minimum(c.tile_m, outputs)) * 4;
            estu_scratch_used(r, (size_t)count * (width + (size_t)minimum(c.tile_m, outputs)) + active_acc);
            estu_load_tensor(r, (const unsigned char *)x + (size_t)k * width, input,
                             1, count, width, (size_t)count * width, spike ? "spike" : "i16");
            for (int row = 0; row < outputs; row += c.tile_m) {
                int rows = minimum(c.tile_m, outputs - row);
                int32_t tile_acc[32] = {0};
                int32_t *acc = retain_all ? full_acc + row : tile_acc;
                estu_scratch_used(r, (size_t)count * (width + (size_t)rows) + active_acc);
                if (row) estu_dataflow_input_reuse(r, "input", 1, count, (size_t)count * width);
                if (!retain_all && k) {
                    estu_load_tensor(r, current + row, acc, 1, rows, 4, (size_t)rows * 4, "i32");
                    estu_dataflow_psum(r, 1, rows);
                }
                estu_load_tensor(r, w + row * inputs + k, weight, rows, count, 1,
                                 (size_t)inputs, "i8");
                if (spike) compute_dense_spike_tile(r, input, weight, acc, rows, count);
                else compute_dense_integer_tile(r, input, weight, acc, rows, count);
                if (!retain_all || k + count == inputs) {
                    estu_store_tensor(r, current + row, acc, 1, rows, 4, (size_t)rows * 4, "i32");
                    if (k + count < inputs) estu_dataflow_psum(r, 0, rows);
                }
            }
        }
        if (!inputs) {
            for (int row = 0; row < outputs; row += c.tile_m) {
                int rows = minimum(c.tile_m, outputs - row);
                estu_store_tensor(r, current + row, full_acc + row, 1, rows, 4, (size_t)rows * 4, "i32");
            }
        }
        return;
    }
    for (int row = 0; row < outputs; row += c.tile_m) {
        /* Baseline/OS: giữ một output tile qua toàn bộ trục K.
         * WS dùng cùng thứ tự này nhưng thử lấy W đã giữ từ các lần gọi trước. */
        int rows = minimum(c.tile_m, outputs - row);
        int32_t acc[32] = {0};
        for (int k = 0; k < inputs; k += c.tile_k) {
            int count = minimum(c.tile_k, inputs - k);
            size_t active = (size_t)count * width + (size_t)rows * 4;
            /* Baseline order and load/store call counts match the original C model. */
            estu_scratch_used(r, active + (c.dataflow == ESTU_WS ? 0 : (size_t)rows * (size_t)count));
            estu_load_tensor(r, (const unsigned char *)x + (size_t)k * width, input,
                             1, count, width, (size_t)count * width, spike ? "spike" : "i16");
            const int8_t *weights = estu_dataflow_load_weights(r, w + row * inputs + k,
                                                               weight, rows, count,
                                                               (size_t)inputs, active);
            if (spike) compute_dense_spike_tile(r, input, weights, acc, rows, count);
            else compute_dense_integer_tile(r, input, weights, acc, rows, count);
        }
        estu_store_tensor(r, current + row, acc, 1, rows, 4, (size_t)rows * 4, "i32");
    }
}

void estu_dense_spike_profiled(estu_runtime_t *r, const uint8_t *x, const int8_t *w,
                               int32_t *current, int inputs, int outputs) {
    dense_profiled(r, x, w, current, inputs, outputs, 1);
}

void estu_dense_integer_profiled(estu_runtime_t *r, const int16_t *x, const int8_t *w,
                                 int32_t *current, int inputs, int outputs) {
    dense_profiled(r, x, w, current, inputs, outputs, 0);
}

static void compute_qk_tile(estu_runtime_t *r, const uint8_t q[16], const uint8_t *k, int rows,
                            int8_t *out) {
    char a[32], result[32];
    shape(a, rows, 16);
    shape(result, rows, 1);
    estu_compute_event(r, F_QK_TILE, "1x16", a, result);
    estu_pe_qk(r, q, k, out, rows);
}
void estu_qk_profiled(estu_runtime_t *r, const uint8_t *q, const uint8_t *k, int length,
                      int8_t *out) {
    if (!dimensions_valid(r, length, 200, 0, 0))
        return;
    estu_count_call(r, F_QK);
    int tile = r ? r->config.history_tile : 32;
    estu_dataflow_t flow = r ? r->config.dataflow : ESTU_BASELINE;
    uint8_t query[16], keys[200 * 16];
    int8_t scores[200];
    int keep_query = flow == ESTU_BASELINE || flow == ESTU_IS;
    estu_scratch_used(r, 16 + (size_t)minimum(tile, length) * 17);
    if (keep_query || !length) estu_load_tensor(r, q, query, 1, 16, 1, 16, "spike");
    /* K history thay đổi khi có token mới; tuyệt đối không cache như W bất biến.
     * Mỗi tile K chỉ sống trong lần gọi hiện tại, không có WS hit giả. */
    for (int start = 0; start < length; start += tile) {
        int rows = minimum(tile, length - start);
        estu_scratch_used(r, 16 + (size_t)rows * 17);
        if (!keep_query) estu_load_tensor(r, q, query, 1, 16, 1, 16, "spike");
        else if (start) estu_dataflow_input_reuse(r, "query", 1, 16, 16);
        estu_load_tensor(r, k + start * 16, keys, rows, 16, 1, 16, "spike");
        if (flow == ESTU_WS)
            estu_dataflow_event(r, "ephemeral", "keys", rows, 16, (size_t)rows * 16);
        compute_qk_tile(r, query, keys, rows, scores);
        estu_store_tensor(r, out + start, scores, 1, rows, 1, (size_t)rows, "i8");
    }
}

static void compute_attention_tile(estu_runtime_t *r, const int8_t *scores, const int8_t *values,
                                   int history, int dims, int32_t *acc) {
    char a[32], b[32], out[32];
    shape(a, 1, history);
    shape(b, history, dims);
    shape(out, 1, dims);
    estu_compute_event(r, F_ATTENTION_TILE, a, b, out);
    estu_pe_attention(r, scores, values, acc, history, dims);
}
void estu_attention_profiled(estu_runtime_t *r, const int8_t *scores, const int8_t *values,
                             int length, int32_t *current) {
    if (!dimensions_valid(r, length, 200, 0, 0))
        return;
    estu_count_call(r, F_ATTENTION);
    estu_execution_config_t c = r ? r->config : estu_default_execution_config();
    int8_t score[200], value[200 * 16];
    if (c.dataflow == ESTU_IS) {
        /* IS của Attention giữ score history tile, dùng lại cho các output dim.
         * Cơ chế spill/reload giống Dense khi không giữ được đủ 16 phần tử acc. */
        int dims_max = minimum(c.tile_m, 16);
        size_t stage = (size_t)minimum(c.history_tile, length) * ((size_t)dims_max + 1);
        int retain_all = !r || stage + 16 * 4 <= c.local_buffer_bytes;
        int32_t full_acc[16] = {0};
        estu_dataflow_event(r, retain_all ? "retain_all" : "spill_schedule", "psum", 1, 16, 64);
        for (int start = 0; start < length; start += c.history_tile) {
            int rows = minimum(c.history_tile, length - start);
            size_t acc_bytes = (size_t)(retain_all ? 16 : dims_max) * 4;
            estu_scratch_used(r, (size_t)rows * ((size_t)dims_max + 1) + acc_bytes);
            estu_load_tensor(r, scores + start, score, 1, rows, 1, (size_t)rows, "i8");
            for (int d = 0; d < 16; d += c.tile_m) {
                int dims = minimum(c.tile_m, 16 - d);
                int32_t tile_acc[32] = {0};
                int32_t *acc = retain_all ? full_acc + d : tile_acc;
                estu_scratch_used(r, (size_t)rows * ((size_t)dims + 1) + acc_bytes);
                if (d) estu_dataflow_input_reuse(r, "score", 1, rows, (size_t)rows);
                if (!retain_all && start) {
                    estu_load_tensor(r, current + d, acc, 1, dims, 4, (size_t)dims * 4, "i32");
                    estu_dataflow_psum(r, 1, dims);
                }
                estu_load_tensor(r, values + start * 16 + d, value, rows, dims, 1, 16, "spike");
                compute_attention_tile(r, score, value, rows, dims, acc);
                if (!retain_all || start + rows == length) {
                    estu_store_tensor(r, current + d, acc, 1, dims, 4, (size_t)dims * 4, "i32");
                    if (start + rows < length) estu_dataflow_psum(r, 0, dims);
                }
            }
        }
        if (!length) {
            for (int d = 0; d < 16; d += c.tile_m) {
                int dims = minimum(c.tile_m, 16 - d);
                estu_store_tensor(r, current + d, full_acc + d, 1, dims, 4, (size_t)dims * 4, "i32");
            }
        }
        return;
    }
    for (int d = 0; d < 16; d += c.tile_m) {
        int dims = minimum(c.tile_m, 16 - d);
        int32_t acc[32] = {0};
        for (int start = 0; start < length; start += c.history_tile) {
            int rows = minimum(c.history_tile, length - start);
            estu_scratch_used(r, (size_t)rows * ((size_t)dims + 1) + (size_t)dims * 4);
            estu_load_tensor(r, scores + start, score, 1, rows, 1, (size_t)rows, "i8");
            estu_load_tensor(r, values + start * 16 + d, value, rows, dims, 1, 16, "spike");
            if (c.dataflow == ESTU_WS)
                estu_dataflow_event(r, "ephemeral", "values", rows, dims, (size_t)rows * (size_t)dims);
            compute_attention_tile(r, score, value, rows, dims, acc);
        }
        estu_store_tensor(r, current + d, acc, 1, dims, 4, (size_t)dims * 4, "i32");
    }
}

static void compute_sum_tile(estu_runtime_t *r, const void *a, const uint8_t *b, int16_t *out,
                             int count, int spike_left) {
    char s[32];
    shape(s, 1, count);
    estu_compute_event(r, F_SUM_TILE, s, s, s);
    estu_op_metrics_t *m = estu_current_metrics(r);
    for (int i = 0; i < count; i++) {
        int value = spike_left ? ((const uint8_t *)a)[i] : ((const int16_t *)a)[i];
        out[i] = (int16_t)(value + b[i]);
        if (m)
            m->add++;
    }
}
void estu_sum_profiled(estu_runtime_t *r, const void *a, const uint8_t *b, int16_t *out, int count,
                       int spike_left) {
    if (!dimensions_valid(r, count, 128, 0, 0))
        return;
    estu_count_call(r, spike_left ? F_SUM_SPIKES : F_SUM_RESIDUAL);
    int tile = r ? r->config.tile_m : 8;
    uint8_t left_s[32], right[32];
    int16_t left_i[32], values[32];
    size_t width = spike_left ? 1 : 2;
    for (int i = 0; i < count; i += tile) {
        int n = minimum(tile, count - i);
        void *left = spike_left ? (void *)left_s : (void *)left_i;
        estu_scratch_used(r, (size_t)n * (width + 3));
        estu_load_tensor(r, (const unsigned char *)a + (size_t)i * width, left, 1, n, width,
                         (size_t)n * width, spike_left ? "spike" : "i16");
        estu_load_tensor(r, b + i, right, 1, n, 1, (size_t)n, "spike");
        compute_sum_tile(r, left, right, values, n, spike_left);
        estu_store_tensor(r, out + i, values, 1, n, 2, (size_t)n * 2, "i16");
    }
}

static int32_t wrap_signed(estu_runtime_t *r, int64_t value, int bits) {
    estu_count_call(r, F_WRAP);
    estu_op_metrics_t *m = estu_current_metrics(r);
    if (m) {
        m->lif.wraps++;
        m->lif.shift++;
        m->lif.sub++;
        m->lif.bit_and++;
        m->lif.div++;
        m->lif.compare++;
    }
    uint64_t modulus = UINT64_C(1) << bits;
    int64_t low = (int64_t)((uint64_t)value & (modulus - 1));
    if (low >= (int64_t)(modulus / 2)) {
        low -= (int64_t)modulus;
        if (m)
            m->lif.sub++;
    }
    return (int32_t)low;
}
static uint8_t lif_neuron(estu_runtime_t *r, int32_t current, int32_t *state, int16_t beta,
                          int32_t threshold, int bits) {
    estu_count_call(r, F_LIF_NEURON);
    estu_op_metrics_t *m = estu_current_metrics(r);
    if (m) {
        m->lif.mul += 3;
        m->lif.add++;
        m->lif.sub++;
        m->lif.div++;
        m->lif.compare += threshold > 0 ? 2 : 1;
        m->lif.logical_and++;
        m->lif.select++;
    }
    int32_t x = wrap_signed(r, current, bits), old = wrap_signed(r, *state, bits);
    int64_t numerator = (int64_t)old * (4096 - beta) + (int64_t)x * 64 * beta;
    int32_t candidate = wrap_signed(r, wrap_signed(r, numerator, 32) / 4096, bits);
    uint8_t spike = threshold > 0 && candidate >= threshold;
    *state = spike ? 0 : candidate;
    return spike;
}
static void compute_lif_tile(estu_runtime_t *r, const int32_t *current, void *state,
                             uint8_t *spikes, int count, int16_t beta, int32_t threshold,
                             int bits) {
    char s[32];
    shape(s, 1, count);
    estu_compute_event(r, F_LIF_TILE, s, s, s);
    for (int i = 0; i < count; i++) {
        int32_t voltage = bits == 16 ? ((int16_t *)state)[i] : ((int32_t *)state)[i];
        spikes[i] = lif_neuron(r, current[i], &voltage, beta, threshold, bits);
        if (bits == 16)
            ((int16_t *)state)[i] = (int16_t)voltage;
        else
            ((int32_t *)state)[i] = voltage;
    }
}
void estu_lif_profiled(estu_runtime_t *r, const int32_t *current, void *state, uint8_t *spikes,
                       int count, int16_t beta, int32_t threshold, int bits) {
    if (!dimensions_valid(r, count, 128, 0, 0) || (bits != 16 && bits != 32)) {
        if (r)
            r->failed = 1;
        return;
    }
    estu_count_call(r, bits == 16 ? F_LIF16 : F_LIF32);
    int tile = r ? r->config.tile_m : 8;
    int32_t input[32], state32[32];
    int16_t state16[32];
    uint8_t output[32];
    size_t width = bits == 16 ? 2 : 4;
    for (int i = 0; i < count; i += tile) {
        int n = minimum(tile, count - i);
        void *voltage = bits == 16 ? (void *)state16 : (void *)state32;
        estu_scratch_used(r, (size_t)n * (5 + width));
        estu_load_tensor(r, current + i, input, 1, n, 4, (size_t)n * 4, "i32");
        estu_load_tensor(r, (unsigned char *)state + (size_t)i * width, voltage, 1, n, width,
                         (size_t)n * width, bits == 16 ? "i16" : "i32");
        compute_lif_tile(r, input, voltage, output, n, beta, threshold, bits);
        estu_store_tensor(r, (unsigned char *)state + (size_t)i * width, voltage, 1, n, width,
                          (size_t)n * width, bits == 16 ? "i16" : "i32");
        estu_store_tensor(r, spikes + i, output, 1, n, 1, (size_t)n, "spike");
    }
}
