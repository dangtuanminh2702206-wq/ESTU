#ifndef ESTU_DATAFLOW_H
#define ESTU_DATAFLOW_H
#include "estu_runtime.h"

/* Local capacity counts active tensor payload and persistent immutable weight payload.
 * Host-side metadata and unused C array capacity are not accelerator buffer bytes. */
int estu_dataflow_create(estu_runtime_t *runtime);
void estu_dataflow_destroy(estu_runtime_t *runtime);
void estu_dataflow_invalidate_weights(estu_runtime_t *runtime);
const char *estu_dataflow_name(estu_dataflow_t dataflow);
size_t estu_dataflow_required_bytes(const estu_execution_config_t *config);
void estu_dataflow_scratch(estu_runtime_t *runtime, size_t working_bytes);
void estu_dataflow_trace_header(FILE *file);
void estu_dataflow_event(estu_runtime_t *runtime, const char *event, const char *role,
                         int rows, int cols, size_t bytes);
/* Returned payload is valid until the next scratch/residency operation.
 * fallback is used for non-WS schedules or ineligible writable tensors. */
const int8_t *estu_dataflow_load_weights(estu_runtime_t *runtime, const int8_t *source,
                                        int8_t *fallback, int rows, int cols, size_t stride,
                                        size_t active_bytes);
void estu_dataflow_psum(estu_runtime_t *runtime, int reload, int count);
void estu_dataflow_input_reuse(estu_runtime_t *runtime, const char *role, int rows, int cols,
                               size_t bytes);
#endif
