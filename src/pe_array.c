#include "../include/estu_pe_array.h"
#include <inttypes.h>
#include <limits.h>

typedef enum { PE_DENSE_SPIKE, PE_DENSE_INTEGER, PE_QK, PE_ATTENTION } pe_kind_t;

static const char *const kind_name[] = {"dense_spike", "dense_integer", "qk", "attention"};
static const char *const flow_name[] = {"baseline", "IS", "WS", "OS"};

void estu_pe_trace_header(FILE *stream) {
    if (stream)
        fputs("config_id,dataflow,t,op,head,tile,kind,output_start,output_count,"
              "reduction_start,reduction_count,pe_rows,pe_cols,lanes,active_slots,idle_slots,"
              "potential_ops,skipped_zero,steps,buffer_to_pe_bytes,pe_to_buffer_bytes,"
              "local_read_bytes,local_write_bytes,reduction_adds\n", stream);
}

static int pe_minimum(int a, int b) {
    return a < b ? a : b;
}

/* Current trong mô hình nằm trong miền i32. Biến tạm i64 tránh tràn có dấu
 * trong lúc gộp các lane/cột trước khi ghi current i32. */
static int32_t operand(pe_kind_t kind, const void *input, const void *other,
                       int output, int reduction, int outputs, int width, int *skipped) {
    *skipped = 0;
    if (kind == PE_DENSE_SPIKE) {
        uint8_t x = ((const uint8_t *)input)[reduction];
        int8_t w = ((const int8_t *)other)[output * width + reduction];
        *skipped = x == 0;
        return *skipped ? 0 : w;
    }
    if (kind == PE_DENSE_INTEGER) {
        int16_t x = ((const int16_t *)input)[reduction];
        int8_t w = ((const int8_t *)other)[output * width + reduction];
        return (int32_t)x * w;
    }
    if (kind == PE_QK)
        return ((const uint8_t *)input)[reduction] &
               ((const uint8_t *)other)[output * 16 + reduction];
    int8_t score = ((const int8_t *)input)[reduction];
    int8_t value = ((const int8_t *)other)[reduction * outputs + output];
    *skipped = value == 0;
    return *skipped ? 0 : (int32_t)score * value;
}

static void dispatch(estu_runtime_t *r, pe_kind_t kind, const void *input, const void *other,
                      int32_t *acc, int8_t *qk_output, int outputs, int reduction) {
    estu_execution_config_t c = r ? r->config : estu_default_execution_config();
    int lanes = kind == PE_QK ? c.and_lanes_per_pe : c.mac_lanes_per_pe;
    if (outputs < 0 || reduction < 0 || !input || !other ||
        (kind == PE_QK ? !qk_output : !acc) || c.pe_rows < 1 || c.pe_cols < 1 ||
        lanes < 1 || c.pe_cols > INT_MAX / lanes ||
        c.dataflow < ESTU_BASELINE || c.dataflow > ESTU_OS) {
        if (r)
            r->failed = 1;
        return;
    }
    estu_op_metrics_t *m = estu_current_metrics(r);
    estu_arch_metrics_t totals = {0};
    totals.pe_dispatch_calls = 1;
    int span = c.pe_cols * lanes;
    const uint64_t slots = (uint64_t)c.pe_rows * (uint64_t)span;
    for (int first = 0; first < outputs; first += c.pe_rows) {
        int count = pe_minimum(c.pe_rows, outputs - first);
        /* Mỗi nhóm hàng PE xử lý count đầu ra. QK tạo score mới từ số 0,
         * còn Dense/Attention tiếp tục current do caller truyền vào. */
        int32_t qk_acc[200] = {0};
        if (kind == PE_QK && count > 200) {
            if (r)
                r->failed = 1;
            return;
        }
        for (int start = 0; start < reduction; start += span) {
            /* Một bước đồng bộ lý tưởng giao tối đa cols*lanes phần tử
             * reduction cho mỗi hàng. Bước cuối có thể thiếu phần tử. */
            int width = pe_minimum(span, reduction - start);
            uint64_t active = 0, skipped = 0, reductions = 0;
            for (int row = 0; row < count; row++) {
                int64_t group_sum = 0;
                int have_column = 0;
                for (int col = 0; col < c.pe_cols; col++) {
                    int64_t column_sum = 0;
                    int have_lane = 0;
                    for (int lane = 0; lane < lanes; lane++) {
                        int k = start + col * lanes + lane;
                        if (k >= reduction)
                            continue; /* Vị trí đuôi không đọc ra ngoài tensor. */
                        int skip;
                        int32_t product = operand(kind, input, other, first + row, k,
                                                  outputs, reduction, &skip);
                        if (skip) {
                            skipped++;
                            if (m)
                                m->skipped_zero++;
                            continue;
                        }
                        if (have_lane) {
                            /* Gộp kết quả lane trong cùng một PE. */
                            column_sum += product;
                            reductions++;
                        } else {
                            column_sum = product;
                            have_lane = 1;
                        }
                        active++;
                        if (m) {
                            m->add++;
                            if (kind == PE_DENSE_INTEGER || kind == PE_ATTENTION)
                                m->mul++;
                            else if (kind == PE_QK)
                                m->bit_and++;
                        }
                    }
                    if (have_lane) {
                        if (have_column) {
                            /* Gộp kết quả các cột PE của cùng một đầu ra. */
                            group_sum += column_sum;
                            reductions++;
                        } else {
                            group_sum = column_sum;
                            have_column = 1;
                        }
                    }
                }
                if (have_column) {
                    int32_t *destination = kind == PE_QK ? qk_acc + row : acc + first + row;
                    *destination = (int32_t)((int64_t)*destination + group_sum);
                }
            }
            const uint64_t potential = (uint64_t)count * (uint64_t)width;
            /* Unicast: mỗi cặp hợp lệ nhận đủ hai operand, kể cả dữ liệu
             * để kiểm tra bỏ qua số 0. Chưa mô phỏng multicast giữa PE. */
            const uint64_t operands = potential * (kind == PE_DENSE_INTEGER ? 3u : 2u);
            const uint64_t initial = start == 0 && kind != PE_QK ? (uint64_t)count * 4 : 0;
            const uint64_t final = start + width == reduction
                                       ? (uint64_t)count * (kind == PE_QK ? 1u : 4u)
                                       : 0;
            const uint64_t incoming = operands + initial;
            {
                estu_arch_metrics_t *a = &totals;
                a->pe_compute_steps++;
                a->pe_active_slots += active;
                /* Idle gồm vị trí đuôi và phép bị bỏ qua vì số 0.
                 * Bỏ qua số 0 không làm nén lịch bước trong mô hình này. */
                a->pe_idle_slots += slots - active;
                a->pe_potential_ops += potential;
                a->pe_skipped_zero += skipped;
                a->pe_reduction_adds += reductions;
                a->buffer_to_pe_bytes += incoming;
                a->pe_to_buffer_bytes += final;
                a->local_read_bytes += incoming;
                a->local_write_bytes += final;
            }
        }
        if (kind == PE_QK)
            for (int row = 0; row < count; row++) {
                qk_output[first + row] = (int8_t)qk_acc[row];
                if (m)
                    m->popcount16++;
            }
    }
    if (m) {
        estu_arch_metrics_t *a = &m->arch;
        a->pe_dispatch_calls += totals.pe_dispatch_calls;
        a->pe_compute_steps += totals.pe_compute_steps;
        a->pe_active_slots += totals.pe_active_slots;
        a->pe_idle_slots += totals.pe_idle_slots;
        a->pe_potential_ops += totals.pe_potential_ops;
        a->pe_skipped_zero += totals.pe_skipped_zero;
        a->pe_reduction_adds += totals.pe_reduction_adds;
        a->buffer_to_pe_bytes += totals.buffer_to_pe_bytes;
        a->pe_to_buffer_bytes += totals.pe_to_buffer_bytes;
        a->local_read_bytes += totals.local_read_bytes;
        a->local_write_bytes += totals.local_write_bytes;
    }
    /* Xuất ngay một sự kiện cho dispatch vừa tính xong. Số bước/vị trí/byte
     * được cộng từ vòng lặp thật ở trên, không suy ra từ báo cáo cuối. */
    if (r && r->pe_trace) {
        int written = fprintf(
            r->pe_trace,
            "%s,%s,%d,%d,%d,%" PRIu64 ",%s,0,%d,0,%d,%d,%d,%d,"
            "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ","
            "%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
            c.config_id, flow_name[c.dataflow], r->t, r->operation, r->head,
            r->tile_index, kind_name[kind], outputs, reduction, c.pe_rows, c.pe_cols,
            lanes, totals.pe_active_slots, totals.pe_idle_slots, totals.pe_potential_ops,
            totals.pe_skipped_zero, totals.pe_compute_steps, totals.buffer_to_pe_bytes,
            totals.pe_to_buffer_bytes, totals.local_read_bytes, totals.local_write_bytes,
            totals.pe_reduction_adds);
        if (written < 0)
            r->failed = 1;
        else
            r->pe_trace_rows++;
    }
}

void estu_pe_dense(estu_runtime_t *r, const void *x, const int8_t *w, int32_t *acc,
                   int rows, int reduction, int spike_input) {
    dispatch(r, spike_input ? PE_DENSE_SPIKE : PE_DENSE_INTEGER, x, w, acc, NULL,
             rows, reduction);
}

void estu_pe_qk(estu_runtime_t *r, const uint8_t *q, const uint8_t *k, int8_t *out, int rows) {
    dispatch(r, PE_QK, q, k, NULL, out, rows, 16);
}

void estu_pe_attention(estu_runtime_t *r, const int8_t *scores, const int8_t *values,
                       int32_t *acc, int history, int dims) {
    dispatch(r, PE_ATTENTION, scores, values, acc, NULL, dims, history);
}
