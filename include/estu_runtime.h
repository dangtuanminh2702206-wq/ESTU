#ifndef ESTU_RUNTIME_H
#define ESTU_RUNTIME_H

#include "estu_types.h"
#include <stddef.h>
#include <stdio.h>

typedef enum {
    F_DENSE_SPIKE,
    F_DENSE_INTEGER,
    F_QK,
    F_ATTENTION,
    F_SUM_SPIKES,
    F_SUM_RESIDUAL,
    F_LIF16,
    F_LIF32,
    F_DENSE_SPIKE_TILE,
    F_DENSE_INTEGER_TILE,
    F_QK_TILE,
    F_ATTENTION_TILE,
    F_SUM_TILE,
    F_LIF_TILE,
    F_LIF_NEURON,
    F_WRAP,
    F_LOAD,
    F_STORE,
    F_READ_ELEMENT,
    F_WRITE_ELEMENT,
    F_DECODE,
    F_DENSE_LIF,
    F_COUNT
} estu_function_t;

typedef struct {
    uint64_t mul, add, sub, div, bit_and, shift, compare, logical_and, select, wraps;
} estu_lif_metrics_t;

/* Số liệu kiến trúc giả định; tách khỏi số phép toán hữu ích của ESTU. */
typedef struct {
    uint64_t pe_compute_steps, pe_dispatch_calls, pe_active_slots, pe_idle_slots;
    uint64_t pe_potential_ops, pe_reduction_adds, pe_skipped_zero;
    uint64_t input_reuse, weight_reuse;
    uint64_t local_read_bytes, local_write_bytes, buffer_to_pe_bytes, pe_to_buffer_bytes;
    uint64_t psum_spills, psum_reloads, psum_read_bytes, psum_write_bytes;
    size_t local_peak, allocated_storage;
} estu_arch_metrics_t;

typedef struct {
    uint64_t calls[F_COUNT];
    uint64_t mul, add, bit_and, popcount16, skipped_zero, decode_add;
    uint64_t read_elements, write_elements, read_bytes, write_bytes;
    estu_lif_metrics_t lif;
    size_t scratch_peak;
    estu_arch_metrics_t arch;
} estu_op_metrics_t;

typedef enum { ESTU_BASELINE, ESTU_IS, ESTU_WS, ESTU_OS } estu_dataflow_t;
typedef struct {
    int tile_m, tile_k, history_tile;
    size_t buffer_bytes, line_bytes;
    estu_dataflow_t dataflow;
    int pe_rows, pe_cols, mac_lanes_per_pe, and_lanes_per_pe;
    size_t local_buffer_bytes;
    char config_id[64];
} estu_execution_config_t;

typedef struct estu_buffer estu_buffer_t;
typedef struct estu_workspace estu_workspace_t;
typedef struct estu_dataflow_state estu_dataflow_state_t;
typedef struct estu_runtime {
    estu_execution_config_t config;
    estu_buffer_t *buffer;
    estu_workspace_t *workspace;
    estu_op_metrics_t op[26];
    FILE *trace;
    FILE *pe_trace, *dataflow_trace;
    estu_dataflow_state_t *dataflow_state;
    uint64_t pe_trace_rows, dataflow_trace_rows, tile_index;
    uint64_t trace_rows, timesteps;
    int t, operation, head, failed;
    double cpu_seconds;
} estu_runtime_t;

extern const char *const ESTU_FUNCTION_NAMES[F_COUNT];
estu_execution_config_t estu_default_execution_config(void);
int estu_execution_config_valid(const estu_execution_config_t *config);
estu_runtime_t *estu_runtime_create(const estu_execution_config_t *config, const char *trace_path);
int estu_runtime_finish(estu_runtime_t *runtime);
void estu_runtime_destroy(estu_runtime_t *runtime);
void estu_runtime_position(estu_runtime_t *runtime, int t, int op, int head);
void estu_count_call(estu_runtime_t *runtime, estu_function_t function);
estu_op_metrics_t *estu_current_metrics(estu_runtime_t *runtime);
void estu_scratch_used(estu_runtime_t *runtime, size_t bytes);
int estu_register_tensor(estu_runtime_t *runtime, const char *name, const void *base, size_t bytes,
                         int writable);

/* stride tính bằng byte giữa hai hàng. Mọi giá trị thực sự đi qua cache/buffer. */
void estu_load_tensor(estu_runtime_t *runtime, const void *source, void *buffer, int rows, int cols,
                      size_t width, size_t stride, const char *dtype);
void estu_store_tensor(estu_runtime_t *runtime, void *destination, const void *buffer, int rows,
                       int cols, size_t width, size_t stride, const char *dtype);
void estu_compute_event(estu_runtime_t *runtime, estu_function_t function, const char *a_shape,
                        const char *b_shape, const char *out_shape);
/* Quan sát không tạo traffic, không thay đổi LRU và không ghi ngược vào DRAM. */
void estu_peek_tensor(estu_runtime_t *runtime, const void *source, void *buffer, size_t bytes);
int estu_runtime_write_reports(estu_runtime_t *runtime, const char *directory);
int estu_make_directory(const char *path);
#endif
