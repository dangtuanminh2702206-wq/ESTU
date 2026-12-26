#include "../include/estu_buffer.h"
#include "../include/estu_cli.h"
#include "../include/estu_functional.h"
#include "../include/estu_dataflow.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>

/* Các mảng lớn dùng static, tránh phụ thuộc vào dung lượng stack của caller. */
static estu_weights_t weights;
static estu_neuron_state_t neurons;
static estu_attention_state_t attention;
static estu_output_t output;
static uint8_t input_stream[NUM_TIMESTEPS][INPUT_DIM];

static int prepare_input(const estu_options_t *options) {
    const int8_t delta[NUM_CHANNELS] = {8, 9, 7, 9, 9, 6, 7, 7, 7, 9, 8, 7, 9, 6, 8, 6};
    char raw_default[1024], binary_path[1024];
    if (estu_path(raw_default, sizeof(raw_default), options->data_directory,
                  estu_data_files[ESTU_FILE_RAW_INPUT]) ||
        estu_path(binary_path, sizeof(binary_path), options->data_directory, estu_data_files[ESTU_FILE_INPUT_SPIKES]))
        return -1;
    const char *raw = options->raw_path ? options->raw_path : raw_default;
    int use_raw = !strcmp(options->input_mode, "raw");
    if (!strcmp(options->input_mode, "auto")) {
        FILE *probe = fopen(raw, "r");
        if (probe) {
            use_raw = 1;
            if (fclose(probe))
                return -1;
        } else if (errno != ENOENT) {
            perror(raw);
            return -1;
        }
    }
    if (!strcmp(options->input_mode, "auto")) {
        if (use_raw)
            printf("Input auto -> raw: %s (preferred). Binary ignored: %s. Use --input binary to select it.\n",
                   raw, binary_path);
        else
            printf("Input auto -> binary: %s (raw file missing: %s).\n", binary_path, raw);
    }
    if (use_raw) {
        float values[NUM_TIMESTEPS * NUM_CHANNELS];
        printf("Raw input: %s\nDelta modulation scale: %.8f\n", raw, options->raw_scale);
        if (estu_load_raw(values, raw, options->timesteps, NUM_CHANNELS) ||
            estu_raw_to_spikes(values, &input_stream[0][0], options->timesteps, NUM_CHANNELS, delta,
                               options->raw_scale))
            return -1;
    } else {
        printf("Binary input: %s\n", binary_path);
        if (estu_load_input(input_stream, binary_path))
            return -1;
    }
    return 0;
}

static int inference(const estu_options_t *options, FILE *csv, FILE *checkpoint,
                     estu_runtime_t *runtime) {
    estu_reset_state(&neurons, &attention);
    memset(&output, 0, sizeof(output));
    if ((csv && estu_output_header(csv)) || (checkpoint && estu_checkpoint_header(checkpoint)))
        return -1;
    double start = estu_cpu_seconds();
    for (int t = 0; t < options->timesteps; t++) {
        int before[NUM_CLASSES];
        memcpy(before, output.spike_counts, sizeof(before));
        if (estu_run_timestep_profiled(&weights, &neurons, &attention, input_stream[t], t, &output,
                                       checkpoint, runtime))
            return -1;
        if ((csv && estu_output_row(csv, t, before, &output)) || (checkpoint && ferror(checkpoint)))
            return -1;
        if ((t + 1) % 50 == 0 || t + 1 == options->timesteps)
            printf("Timestep %3d/%d completed.\n", t + 1, options->timesteps);
    }
    if (estu_runtime_finish(runtime))
        return -1;
    double end = estu_cpu_seconds();
    runtime->cpu_seconds = start >= 0 && end >= start ? end - start : 0;
    if (start >= 0 && end >= start)
        printf("Process CPU time, inference loop including requested CSV: %.6f seconds.\n",
               end - start);
    output.predicted_class = estu_predict(output.spike_counts);
    return 0;
}

int main(int argc, char **argv) {
    estu_options_t options;
    int parsed = estu_parse_options(argc, argv, &options);
    if (parsed) {
        estu_usage(argv[0]);
        return parsed == 1 ? 0 : 2;
    }
    printf("ESTU Functional C Model\nData: %s\nTimesteps: %d\n", options.data_directory,
           options.timesteps);
    if (estu_load_weights(&weights, options.data_directory))
        return 2;
    estu_print_parameters(&weights);
    if (prepare_input(&options)) {
        fputs("Failed to prepare input.\n", stderr);
        return 2;
    }
    FILE *csv = NULL, *checkpoint = NULL;
    estu_runtime_t *runtime = NULL;
    char default_output[1024], default_trace[1024];
    int result = 2;
    if (estu_make_directory(options.stats_directory) ||
        estu_path(default_output, sizeof(default_output), options.stats_directory, "output.csv") ||
        estu_path(default_trace, sizeof(default_trace), options.stats_directory,
                  "execution_trace.csv")) {
        fputs("Cannot prepare report directory.\n", stderr);
        goto cleanup;
    }
    if (!options.output_path)
        options.output_path = default_output;
    if (options.output_path) {
        csv = fopen(options.output_path, "w");
        if (!csv) {
            perror(options.output_path);
            goto cleanup;
        }
    }
    if (options.checkpoint_path) {
        checkpoint = fopen(options.checkpoint_path, "w");
        if (!checkpoint) {
            perror(options.checkpoint_path);
            goto cleanup;
        }
    }
    const char *trace_path =
        options.trace_enabled ? (options.trace_path ? options.trace_path : default_trace) : NULL;
    if ((trace_path && !strcmp(trace_path, options.output_path)) ||
        (trace_path && options.checkpoint_path && !strcmp(trace_path, options.checkpoint_path)))
        goto cleanup;
    runtime = estu_runtime_create(&options.execution, trace_path);
    if (!runtime) {
        fputs("Cannot allocate software execution buffer.\n", stderr);
        goto cleanup;
    }
    printf("Compute tiles M=%d K=%d history=%d; software LRU buffer=%zu bytes, line=64.\n",
           options.execution.tile_m, options.execution.tile_k, options.execution.history_tile,
           options.execution.buffer_bytes);
    printf("Dataflow=%s; hypothetical PE array=%dx%d, MAC/add lanes=%d, AND lanes=%d; "
           "local capacity=%zu bytes. PE steps are ideal scheduling steps, not FPGA cycles.\n",
           estu_dataflow_name(options.execution.dataflow), options.execution.pe_rows,
           options.execution.pe_cols, options.execution.mac_lanes_per_pe,
           options.execution.and_lanes_per_pe, options.execution.local_buffer_bytes);
    if (inference(&options, csv, checkpoint, runtime) ||
        estu_runtime_write_reports(runtime, options.stats_directory)) {
        fputs("Inference or CSV write failed.\n", stderr);
        goto cleanup;
    }
    estu_print_results(&output);
    estu_print_voltages(&neurons);
    uint64_t read_bytes = 0, write_bytes = 0;
    for (int op = 0; op < 26; op++) {
        const estu_dram_metrics_t *m = estu_buffer_op_metrics(runtime->buffer, op);
        read_bytes += m->read_bytes;
        write_bytes += m->write_bytes;
    }
    printf("Modeled DRAM -> buffer: %.6f MB; buffer -> DRAM: %.6f MB.\nReports: %s\n",
           (double)read_bytes / 1e6, (double)write_bytes / 1e6, options.stats_directory);
    result = 0;
cleanup:
    estu_runtime_destroy(runtime);
    if (csv && fclose(csv))
        result = 2;
    if (checkpoint && fclose(checkpoint))
        result = 2;
    return result;
}
