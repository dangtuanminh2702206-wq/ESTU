#include "../include/estu_buffer.h"
#include "../include/estu_runtime.h"
#include "../include/estu_workspace.h"
#include "../include/estu_dataflow.h"
#include "../include/estu_pe_array.h"
#include <errno.h>
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <direct.h>
#else
#include <sys/stat.h>
#endif

const char *const ESTU_FUNCTION_NAMES[F_COUNT] = {"estu_dense_spike_profiled",
                                                  "estu_dense_integer_profiled",
                                                  "estu_qk_profiled",
                                                  "estu_attention_profiled",
                                                  "estu_sum_profiled",
                                                  "estu_sum_profiled",
                                                  "estu_lif_profiled",
                                                  "estu_lif_profiled",
                                                  "compute_dense_spike_tile",
                                                  "compute_dense_integer_tile",
                                                  "compute_qk_tile",
                                                  "compute_attention_tile",
                                                  "compute_sum_tile",
                                                  "compute_lif_tile",
                                                  "lif_neuron",
                                                  "wrap_signed",
                                                  "estu_load_tensor",
                                                  "estu_store_tensor",
                                                  "read_element",
                                                  "write_element",
                                                  "decode_output",
                                                  "dense_lif"};

estu_execution_config_t estu_default_execution_config(void) {
    return (estu_execution_config_t){.tile_m = 8, .tile_k = 32, .history_tile = 32,
        .buffer_bytes = 4096, .line_bytes = 64, .dataflow = ESTU_BASELINE,
        .pe_rows = 1, .pe_cols = 1, .mac_lanes_per_pe = 1, .and_lanes_per_pe = 1,
        .local_buffer_bytes = 8192, .config_id = "manual"};
}
int estu_execution_config_valid(const estu_execution_config_t *c) {
    if (!c || !(c->tile_m >= 1 && c->tile_m <= 32 && c->tile_k >= 1 && c->tile_k <= 128 &&
           c->history_tile >= 1 && c->history_tile <= 200 && c->line_bytes == 64 &&
           c->buffer_bytes >= 64 && c->buffer_bytes <= 65536 && c->buffer_bytes % 64 == 0 &&
           c->dataflow >= ESTU_BASELINE && c->dataflow <= ESTU_OS &&
           c->pe_rows >= 1 && c->pe_rows <= 16 && c->pe_cols >= 1 && c->pe_cols <= 16 &&
           (c->mac_lanes_per_pe == 1 || c->mac_lanes_per_pe == 2 || c->mac_lanes_per_pe == 4) &&
           (c->and_lanes_per_pe == 1 || c->and_lanes_per_pe == 2 || c->and_lanes_per_pe == 4) &&
           c->local_buffer_bytes >= 64 && c->local_buffer_bytes <= 65536 &&
           c->local_buffer_bytes % 64 == 0))
        return 0;
    size_t length = 0;
    for (; length < sizeof(c->config_id) && c->config_id[length]; length++) {
        unsigned char ch = (unsigned char)c->config_id[length];
        if (!((ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') ||
              (ch >= '0' && ch <= '9') || ch == '_' || ch == '-'))
            return 0;
    }
    return length > 0 && length < sizeof(c->config_id) &&
           c->local_buffer_bytes >= estu_dataflow_required_bytes(c);
}

static FILE *related_trace(const char *path, const char *name) {
    const char *last = strrchr(path, '/'), *back = strrchr(path, '\\');
    if (back && (!last || back > last)) last = back;
    size_t prefix = last ? (size_t)(last - path + 1) : 0;
    char output[1024];
    if (prefix + strlen(name) >= sizeof(output)) return NULL;
    memcpy(output, path, prefix);
    strcpy(output + prefix, name);
    /* Tránh tự ghi đè execution trace nếu người dùng đặt tên trùng. */
    return strcmp(output, path) ? fopen(output, "w") : NULL;
}
estu_runtime_t *estu_runtime_create(const estu_execution_config_t *config, const char *trace_path) {
    if (!estu_execution_config_valid(config))
        return NULL;
    estu_runtime_t *r = calloc(1, sizeof(*r));
    if (!r)
        return NULL;
    r->config = *config;
    r->head = -1;
    r->workspace = calloc(1, sizeof(*r->workspace));
    r->buffer = estu_buffer_create(config->buffer_bytes, config->line_bytes);
    if (trace_path) {
        r->trace = fopen(trace_path, "w");
        if (r->trace)
            fputs("t,op,head,stage,function,tensor,rows,cols,dtype,offset_bytes,stride_bytes,"
                  "elements,logical_bytes,a_shape,b_shape,out_shape,config_id,dataflow,tensor_role,"
                  "tile_index,pe_rows,pe_cols,mac_lanes,and_lanes\n",
                  r->trace);
        r->pe_trace = related_trace(trace_path, "pe_trace.csv");
        r->dataflow_trace = related_trace(trace_path, "dataflow_trace.csv");
        if (r->pe_trace) estu_pe_trace_header(r->pe_trace);
        if (r->dataflow_trace) estu_dataflow_trace_header(r->dataflow_trace);
    }
    if (!r->workspace || !r->buffer ||
        (trace_path && (!r->trace || !r->pe_trace || !r->dataflow_trace)) ||
        estu_dataflow_create(r)) {
        estu_runtime_destroy(r);
        return NULL;
    }
    return r;
}
int estu_runtime_finish(estu_runtime_t *r) {
    if (!r)
        return -1;
    if (r->buffer && estu_buffer_flush(r->buffer))
        r->failed = 1;
    if (r->trace) {
        int failed = ferror(r->trace);
        failed |= fclose(r->trace) != 0;
        r->trace = NULL;
        if (failed)
            r->failed = 1;
    }
    FILE **extra[] = {&r->pe_trace, &r->dataflow_trace};
    for (size_t i = 0; i < sizeof(extra) / sizeof(extra[0]); i++) {
        if (*extra[i]) {
            int failed = ferror(*extra[i]);
            failed |= fclose(*extra[i]) != 0;
            *extra[i] = NULL;
            if (failed) r->failed = 1;
        }
    }
    return r->failed ? -1 : 0;
}
void estu_runtime_destroy(estu_runtime_t *r) {
    if (r) {
        estu_runtime_finish(r);
        estu_dataflow_destroy(r);
        estu_buffer_destroy(r->buffer);
        free(r->workspace);
        free(r);
    }
}
void estu_runtime_position(estu_runtime_t *r, int t, int op, int head) {
    if (r) {
        r->t = t;
        r->operation = op;
        r->head = head;
    }
}
estu_op_metrics_t *estu_current_metrics(estu_runtime_t *r) {
    return r ? &r->op[r->operation] : NULL;
}
void estu_count_call(estu_runtime_t *r, estu_function_t function) {
    if (r)
        r->op[r->operation].calls[function]++;
}
void estu_scratch_used(estu_runtime_t *r, size_t bytes) {
    if (r && bytes > r->op[r->operation].scratch_peak)
        r->op[r->operation].scratch_peak = bytes;
    estu_dataflow_scratch(r, bytes);
}
int estu_register_tensor(estu_runtime_t *r, const char *name, const void *base, size_t bytes,
                         int write) {
    if (!r)
        return 0;
    int id = estu_buffer_register(r->buffer, name, base, bytes, write);
    if (id < 0) {
        fprintf(stderr, "Invalid/overlapping model tensor: %s.\n", name);
        r->failed = 1;
        return -1;
    }
    return 0;
}

static void read_element(estu_runtime_t *r, int region, size_t offset, void *out, size_t width) {
    estu_count_call(r, F_READ_ELEMENT);
    estu_op_metrics_t *m = estu_current_metrics(r);
    if (!m) return;
    m->read_elements++;
    m->read_bytes += width;
    if (estu_buffer_read(r->buffer, region, offset, out, width, r->operation))
        r->failed = 1;
}
static void write_element(estu_runtime_t *r, int region, size_t offset, const void *in,
                          size_t width) {
    estu_count_call(r, F_WRITE_ELEMENT);
    estu_op_metrics_t *m = estu_current_metrics(r);
    if (!m) return;
    m->write_elements++;
    m->write_bytes += width;
    if (estu_buffer_write(r->buffer, region, offset, in, width, r->operation))
        r->failed = 1;
}

static const char *tensor_role(const char *name) {
    if (!strncmp(name, "W_", 2)) return "weight";
    if (!strncmp(name, "input_", 6)) return "input";
    if (!strncmp(name, "potential_", 10)) return "state";
    if (!strcmp(name, "K_history")) return "key_history";
    if (!strcmp(name, "V_history")) return "value_history";
    if (!strcmp(name, "Q")) return "query";
    if (!strcmp(name, "QK_scores")) return "score";
    if (strstr(name, "current")) return "accumulator";
    return "activation";
}

static void tensor_transfer(estu_runtime_t *r, void *dram, void *local, int rows, int cols,
                            size_t width, size_t stride, const char *dtype, int write) {
    if (rows < 0 || cols < 0 || !width || width > 4 || rows > 200 || cols > 200 ||
        stride < (size_t)cols * width || ((!dram || !local) && rows && cols)) {
        if (r)
            r->failed = 1;
        return;
    }
    size_t elements = (size_t)rows * (size_t)cols;
    if (rows > 1 && stride > (SIZE_MAX - (size_t)cols * width) / (size_t)(rows - 1)) {
        if (r)
            r->failed = 1;
        return;
    }
    if (!r) {
        for (int row = 0; row < rows; row++) {
            unsigned char *d = (unsigned char *)dram + (size_t)row * stride;
            unsigned char *b = (unsigned char *)local + (size_t)row * (size_t)cols * width;
            if (write)
                memcpy(d, b, (size_t)cols * width);
            else
                memcpy(b, d, (size_t)cols * width);
        }
        return;
    }
    if (r->failed) {
        if (!write)
            memset(local, 0, elements * width);
        return;
    }
    size_t span = rows && cols ? (size_t)(rows - 1) * stride + (size_t)cols * width : 0;
    int region;
    size_t offset;
    const char *name;
    if (estu_buffer_view(r->buffer, dram, span, &region, &offset, &name)) {
        fputs("Tensor request outside registered backing storage.\n", stderr);
        r->failed = 1;
        if (!write)
            memset(local, 0, elements * width);
        return;
    }
    estu_function_t fn = write ? F_STORE : F_LOAD;
    estu_count_call(r, fn);
    /* Tầng shared buffer <-> local: cùng transfer với logical bytes,
     * báo riêng để không cộng trùng với DRAM hoặc element wrappers. */
    if (write) r->op[r->operation].arch.local_read_bytes += elements * width;
    else r->op[r->operation].arch.local_write_bytes += elements * width;
    if (r->trace) {
        fprintf(r->trace, "%d,%d,%d,%s,%s,%s,%d,%d,%s,%zu,%zu,%zu,%zu,,,,%s,%s,%s,%" PRIu64
                          ",%d,%d,%d,%d\n", r->t, r->operation,
                r->head, write ? "write" : "load", ESTU_FUNCTION_NAMES[fn], name, rows, cols, dtype,
                offset, stride, elements, elements * width, r->config.config_id,
                estu_dataflow_name(r->config.dataflow), tensor_role(name), r->tile_index,
                r->config.pe_rows, r->config.pe_cols, r->config.mac_lanes_per_pe,
                r->config.and_lanes_per_pe);
        r->trace_rows++;
        if (ferror(r->trace))
            r->failed = 1;
    }
    for (int row = 0; row < rows; row++) {
        for (int col = 0; col < cols; col++) {
            size_t address = offset + (size_t)row * stride + (size_t)col * width;
            unsigned char *data =
                (unsigned char *)local + ((size_t)row * (size_t)cols + (size_t)col) * width;
            if (write)
                write_element(r, region, address, data, width);
            else
                read_element(r, region, address, data, width);
        }
    }
}
void estu_load_tensor(estu_runtime_t *r, const void *source, void *out, int rows, int cols,
                      size_t width, size_t stride, const char *dtype) {
    tensor_transfer(r, (void *)source, out, rows, cols, width, stride, dtype, 0);
}
void estu_store_tensor(estu_runtime_t *r, void *destination, const void *in, int rows, int cols,
                       size_t width, size_t stride, const char *dtype) {
    tensor_transfer(r, destination, (void *)in, rows, cols, width, stride, dtype, 1);
}
void estu_compute_event(estu_runtime_t *r, estu_function_t function, const char *a, const char *b,
                        const char *out) {
    estu_count_call(r, function);
    if (r) r->tile_index++;
    if (r && r->trace) {
        fprintf(r->trace, "%d,%d,%d,compute,%s,-,0,0,-,0,0,0,0,%s,%s,%s,%s,%s,compute,%" PRIu64
                          ",%d,%d,%d,%d\n", r->t, r->operation,
                r->head, ESTU_FUNCTION_NAMES[function], a, b, out, r->config.config_id,
                estu_dataflow_name(r->config.dataflow), r->tile_index, r->config.pe_rows,
                r->config.pe_cols, r->config.mac_lanes_per_pe, r->config.and_lanes_per_pe);
        r->trace_rows++;
        if (ferror(r->trace))
            r->failed = 1;
    }
}
void estu_peek_tensor(estu_runtime_t *r, const void *source, void *out, size_t bytes) {
    if (r) {
        if (estu_buffer_peek(r->buffer, source, out, bytes))
            r->failed = 1;
    } else {
        memcpy(out, source, bytes);
    }
}

int estu_make_directory(const char *path) {
    char copy[1024];
    size_t length = strlen(path);
    if (!length || length >= sizeof(copy))
        return -1;
    memcpy(copy, path, length + 1);
    for (size_t i = 1; i <= length; i++) {
        if (copy[i] != '/' && copy[i] != '\\' && copy[i] != '\0')
            continue;
        char saved = copy[i];
        copy[i] = '\0';
#ifdef _WIN32
        int status = _mkdir(copy);
#else
        int status = mkdir(copy, 0777);
#endif
        copy[i] = saved;
        if (status && errno != EEXIST)
            return -1;
    }
    return 0;
}
