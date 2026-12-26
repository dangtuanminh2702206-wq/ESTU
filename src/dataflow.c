#include "../include/estu_dataflow.h"
#include "../include/estu_buffer.h"
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

typedef struct weight_tile {
    /* Một entry giữ đúng một tile W bất biến. Source + shape + stride phân biệt
     * các vùng trọng số; tuổi age dùng để loại entry ít dùng gần đây nhất. */
    const int8_t *source;
    int rows, cols;
    size_t stride, bytes;
    uint64_t age;
    int8_t *data;
    struct weight_tile *next;
} weight_tile_t;
struct estu_dataflow_state {
    weight_tile_t *weights;
    size_t resident_bytes, working_bytes;
    uint64_t clock;
};

const char *estu_dataflow_name(estu_dataflow_t flow) {
    static const char *const names[] = {"baseline", "IS", "WS", "OS"};
    return flow >= ESTU_BASELINE && flow <= ESTU_OS ? names[flow] : "invalid";
}
static size_t larger(size_t a, size_t b) { return a > b ? a : b; }
size_t estu_dataflow_required_bytes(const estu_execution_config_t *c) {
    if (!c || c->tile_m < 1 || c->tile_k < 1 || c->history_tile < 1) return 0;
    size_t m = (size_t)c->tile_m, k = (size_t)c->tile_k, h = (size_t)c->history_tile;
    size_t d = m < 16 ? m : 16;
    size_t dense = m * k + 2 * k + 4 * m;
    size_t attention = h * (d + 1) + 4 * d;
    return larger(larger(dense, attention), larger(16 + 17 * h, 9 * m));
}
void estu_dataflow_trace_header(FILE *f) {
    if (f) fputs("t,op,head,dataflow,event,role,tile_index,rows,cols,bytes,resident_bytes,"
                 "working_bytes,local_capacity_bytes,config_id,tensor,offset_bytes,stride_bytes\n", f);
}
static void dataflow_event(estu_runtime_t *r, const char *event, const char *role,
                           int rows, int cols, size_t bytes, const void *source, size_t stride) {
    if (!r || !r->dataflow_trace) return;
    estu_dataflow_state_t *s = r->dataflow_state;
    const char *tensor = "-";
    size_t offset = 0;
    int region;
    if (source && estu_buffer_view(r->buffer, source,
                                  rows ? (size_t)(rows - 1) * stride + (size_t)cols : 0,
                                  &region, &offset, &tensor)) {
        tensor = "unregistered";
        r->failed = 1;
    }
    fprintf(r->dataflow_trace, "%d,%d,%d,%s,%s,%s,%" PRIu64 ",%d,%d,%zu,%zu,%zu,%zu,%s,%s,%zu,%zu\n",
            r->t, r->operation, r->head, estu_dataflow_name(r->config.dataflow), event, role,
            r->tile_index, rows, cols, bytes, s ? s->resident_bytes : 0,
            s ? s->working_bytes : 0, r->config.local_buffer_bytes, r->config.config_id,
            tensor, offset, stride);
    r->dataflow_trace_rows++;
    if (ferror(r->dataflow_trace)) r->failed = 1;
}
void estu_dataflow_event(estu_runtime_t *r, const char *event, const char *role,
                         int rows, int cols, size_t bytes) {
    dataflow_event(r, event, role, rows, cols, bytes, NULL, 0);
}
int estu_dataflow_create(estu_runtime_t *r) {
    if (!r) return -1;
    r->dataflow_state = calloc(1, sizeof(*r->dataflow_state));
    return r->dataflow_state ? 0 : -1;
}
static void remove_tile(estu_runtime_t *r, weight_tile_t **link, const char *event) {
    weight_tile_t *tile = *link;
    *link = tile->next;
    r->dataflow_state->resident_bytes -= tile->bytes;
    dataflow_event(r, event, "weight", tile->rows, tile->cols, tile->bytes,
                   tile->source, tile->stride);
    free(tile->data);
    free(tile);
}
void estu_dataflow_invalidate_weights(estu_runtime_t *r) {
    if (!r || !r->dataflow_state) return;
    while (r->dataflow_state->weights)
        remove_tile(r, &r->dataflow_state->weights, "invalidate");
}
void estu_dataflow_destroy(estu_runtime_t *r) {
    if (!r) return;
    estu_dataflow_invalidate_weights(r);
    free(r->dataflow_state);
    r->dataflow_state = NULL;
}
static void evict_until(estu_runtime_t *r, size_t working, size_t incoming) {
    estu_dataflow_state_t *s = r->dataflow_state;
    while (s->weights && s->resident_bytes + working + incoming > r->config.local_buffer_bytes) {
        weight_tile_t **oldest = &s->weights;
        for (weight_tile_t **p = &s->weights; *p; p = &(*p)->next)
            if ((*p)->age < (*oldest)->age) oldest = p;
        remove_tile(r, oldest, "evict");
    }
}
void estu_dataflow_scratch(estu_runtime_t *r, size_t working) {
    if (!r || !r->dataflow_state) return;
    estu_dataflow_state_t *s = r->dataflow_state;
    s->working_bytes = working;
    evict_until(r, working, 0);
    /* Dữ liệu đang tính và trọng số được giữ lại cùng dùng MỘT local buffer.
     * Không cho WS giữ miễn phí trọng số bên ngoài dung lượng cấu hình. */
    size_t total = working + s->resident_bytes;
    estu_op_metrics_t *m = estu_current_metrics(r);
    m->arch.allocated_storage = r->config.local_buffer_bytes;
    if (total > m->arch.local_peak) m->arch.local_peak = total;
    if (total > r->config.local_buffer_bytes) r->failed = 1;
}
const int8_t *estu_dataflow_load_weights(estu_runtime_t *r, const int8_t *source,
                                        int8_t *fallback, int rows, int cols, size_t stride,
                                        size_t active) {
    size_t bytes = (size_t)rows * (size_t)cols;
    size_t span = rows ? (size_t)(rows - 1) * stride + (size_t)cols : 0;
    if (!r || r->config.dataflow != ESTU_WS || !r->dataflow_state ||
        !estu_buffer_readonly_view(r->buffer, source, span)) {
        estu_scratch_used(r, active + bytes);
        estu_load_tensor(r, source, fallback, rows, cols, 1, stride, "i8");
        return fallback;
    }
    estu_dataflow_state_t *s = r->dataflow_state;
    estu_scratch_used(r, active);
    /* Phải chừa chỗ cho input/accumulator trước khi tìm tile tái sử dụng.
     * Nếu thiếu chỗ, tile cũ đã bị đẩy ra và phải load lại thật. */
    for (weight_tile_t *tile = s->weights; tile; tile = tile->next) {
        if (tile->source == source && tile->rows == rows && tile->cols == cols &&
            tile->stride == stride) {
            tile->age = ++s->clock;
            estu_current_metrics(r)->arch.weight_reuse++;
            dataflow_event(r, "reuse", "weight", rows, cols, bytes, source, stride);
            return tile->data;
        }
    }
    evict_until(r, active, bytes);
    if (active + bytes > r->config.local_buffer_bytes) {
        r->failed = 1;
        memset(fallback, 0, bytes);
        return fallback;
    }
    weight_tile_t *tile = calloc(1, sizeof(*tile));
    if (!tile || !(tile->data = malloc(bytes ? bytes : 1))) {
        free(tile);
        r->failed = 1;
        memset(fallback, 0, bytes);
        return fallback;
    }
    /* Nạp trực tiếp vào payload được giữ lại; không tạo một bản sao tile nữa. */
    tile->source = source; tile->rows = rows; tile->cols = cols;
    tile->stride = stride; tile->bytes = bytes; tile->age = ++s->clock;
    tile->next = s->weights; s->weights = tile; s->resident_bytes += bytes;
    estu_load_tensor(r, source, tile->data, rows, cols, 1, stride, "i8");
    estu_dataflow_scratch(r, active);
    dataflow_event(r, "retain", "weight", rows, cols, bytes, source, stride);
    return tile->data;
}
void estu_dataflow_psum(estu_runtime_t *r, int reload, int count) {
    if (!r) return;
    estu_arch_metrics_t *m = &estu_current_metrics(r)->arch;
    size_t bytes = (size_t)count * 4;
    if (reload) { m->psum_reloads++; m->psum_read_bytes += bytes; }
    else { m->psum_spills++; m->psum_write_bytes += bytes; }
    estu_dataflow_event(r, reload ? "reload" : "spill", "psum", 1, count, bytes);
}
void estu_dataflow_input_reuse(estu_runtime_t *r, const char *role, int rows, int cols,
                               size_t bytes) {
    if (!r) return;
    estu_current_metrics(r)->arch.input_reuse++;
    estu_dataflow_event(r, "reuse", role, rows, cols, bytes);
}
