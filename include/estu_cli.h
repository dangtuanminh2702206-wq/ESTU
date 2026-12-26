#ifndef ESTU_CLI_H
#define ESTU_CLI_H
#include "estu_runtime.h"

typedef struct {
    const char *data_directory, *input_mode, *raw_path, *output_path, *checkpoint_path;
    int timesteps;
    float raw_scale;
    const char *stats_directory, *trace_path;
    int trace_enabled;
    estu_execution_config_t execution;
} estu_options_t;

/* Trả 0 khi hợp lệ, 1 khi --help, -1 khi thiếu/sai tham số. */
int estu_parse_options(int argc, char **argv, estu_options_t *options);
void estu_usage(const char *program);
#endif
