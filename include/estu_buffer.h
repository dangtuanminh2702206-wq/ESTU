#ifndef ESTU_BUFFER_H
#define ESTU_BUFFER_H
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>

typedef struct {
    uint64_t read_bytes, write_bytes, fills, writebacks, hits, misses, evictions;
} estu_dram_metrics_t;
typedef struct estu_buffer estu_buffer_t;
estu_buffer_t *estu_buffer_create(size_t capacity, size_t line_bytes);
void estu_buffer_destroy(estu_buffer_t *buffer);
int estu_buffer_register(estu_buffer_t *buffer, const char *name, const void *base, size_t bytes,
                         int writable);
int estu_buffer_view(estu_buffer_t *buffer, const void *pointer, size_t span, int *region,
                     size_t *offset, const char **name);
/* Chỉ tensor đã đăng ký read-only mới được giữ lâu trong WS local storage. */
int estu_buffer_readonly_view(estu_buffer_t *buffer, const void *pointer, size_t span);
int estu_buffer_read(estu_buffer_t *buffer, int region, size_t offset, void *data, size_t bytes,
                     int op);
int estu_buffer_write(estu_buffer_t *buffer, int region, size_t offset, const void *data,
                      size_t bytes, int op);
int estu_buffer_peek(estu_buffer_t *buffer, const void *source, void *data, size_t bytes);
int estu_buffer_flush(estu_buffer_t *buffer);
const estu_dram_metrics_t *estu_buffer_op_metrics(const estu_buffer_t *buffer, int op);
int estu_buffer_report(const estu_buffer_t *buffer, FILE *file);
#endif
