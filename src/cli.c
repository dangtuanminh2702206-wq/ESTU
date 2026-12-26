#include "../include/estu_cli.h"
#include "../include/estu_config.h"
#include "../include/estu_io.h"
#include <errno.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#ifdef _WIN32
#include <direct.h>
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#else
#include <sys/stat.h>
#include <unistd.h>
#endif

/* Kiểm tra đường dẫn TRƯỚC khi fopen: hai stream không được cùng ghi một file.
 * Chuẩn hóa cả ./, ../ và chữ hoa/thường của đường dẫn Windows. */
static int normalized_path(const char *path, char out[1024]) {
#ifdef _WIN32
    if (!_fullpath(out, path, 1024)) return -1;
    for (char *p = out; *p; p++) {
        if (*p == '/') *p = '\\';
        *p = (char)tolower((unsigned char)*p);
    }
#else
    char joined[2048], cwd[1024];
    if (!getcwd(cwd, sizeof(cwd))) return -1;
    int n = snprintf(joined, sizeof(joined), "%s%s%s",
                     path[0] == '/' ? "" : cwd, path[0] == '/' ? "" : "/", path);
    if (n < 0 || (size_t)n >= sizeof(joined)) return -1;
    strcpy(out, "/");
    for (char *part = strtok(joined, "/"); part; part = strtok(NULL, "/")) {
        if (!strcmp(part, ".")) continue;
        if (!strcmp(part, "..")) {
            char *last = strrchr(out, '/');
            if (last && last != out) *last = '\0';
            else out[1] = '\0';
            continue;
        }
        size_t used = strlen(out), more = strlen(part);
        if (used + more + 2 > 1024) return -1;
        if (used > 1) strcat(out, "/");
        strcat(out, part);
    }
#endif
    return 0;
}

/* Hai tên khác nhau vẫn có thể trỏ tới cùng một file (hard link, symlink). */
#ifdef _WIN32
static int file_info(const char *path, BY_HANDLE_FILE_INFORMATION *info) {
    HANDLE file = CreateFileA(path, 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                              NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (file == INVALID_HANDLE_VALUE)
        return 0;
    int ok = GetFileInformationByHandle(file, info);
    CloseHandle(file);
    return ok;
}
#endif

static int same_file(const char *a, const char *b) {
#ifdef _WIN32
    BY_HANDLE_FILE_INFORMATION left, right;
    return file_info(a, &left) && file_info(b, &right) &&
           left.dwVolumeSerialNumber == right.dwVolumeSerialNumber &&
           left.nFileIndexHigh == right.nFileIndexHigh && left.nFileIndexLow == right.nFileIndexLow;
#else
    struct stat left, right;
    return !stat(a, &left) && !stat(b, &right) && left.st_dev == right.st_dev &&
           left.st_ino == right.st_ino;
#endif
}

static int protects_input(const char *input, char paths[][1024], char normalized[][1024], int count) {
    char source[1024];
    if (normalized_path(input, source))
        return 0;
    for (int i = 0; i < count; i++) {
        if (!strcmp(normalized[i], source) || same_file(paths[i], input)) {
            fprintf(stderr, "Refusing to overwrite input: %s -> %s\n", paths[i], input);
            return 0;
        }
    }
    return 1;
}

static int output_paths_valid(const estu_options_t *o) {
    const char *const reports[] = {"op_stats.csv", "function_calls.csv", "memory_calls.csv",
        "lif_stats.csv", "dram_traffic.csv", "summary.txt", "summary.json", "pe_stats.csv",
        "dataflow_stats.csv", "reuse_stats.csv"};
    char paths[16][1024], normalized[16][1024], execution[1024];
    int count = 0, n;
    for (size_t i = 0; i < sizeof(reports) / sizeof(reports[0]); i++) {
        n = snprintf(paths[count], sizeof(paths[count]), "%s/%s", o->stats_directory, reports[i]);
        if (n < 0 || (size_t)n >= sizeof(paths[count])) return 0;
        count++;
    }
    n = o->output_path ? snprintf(paths[count], sizeof(paths[count]), "%s", o->output_path)
                      : snprintf(paths[count], sizeof(paths[count]), "%s/output.csv", o->stats_directory);
    if (n < 0 || (size_t)n >= sizeof(paths[count])) return 0;
    count++;
    if (o->checkpoint_path) {
        n = snprintf(paths[count], sizeof(paths[count]), "%s", o->checkpoint_path);
        if (n < 0 || (size_t)n >= sizeof(paths[count])) return 0;
        count++;
    }
    if (o->trace_enabled) {
        n = o->trace_path ? snprintf(execution, sizeof(execution), "%s", o->trace_path)
                         : snprintf(execution, sizeof(execution), "%s/execution_trace.csv", o->stats_directory);
        if (n < 0 || (size_t)n >= sizeof(execution)) return 0;
        strcpy(paths[count++], execution);
        const char *last = strrchr(execution, '/'), *back = strrchr(execution, '\\');
        if (back && (!last || back > last)) last = back;
        size_t prefix = last ? (size_t)(last - execution + 1) : 0;
        const char *const extra[] = {"pe_trace.csv", "dataflow_trace.csv"};
        for (int i = 0; i < 2; i++) {
            if (prefix >= sizeof(paths[count]) ||
                strlen(extra[i]) >= sizeof(paths[count]) - prefix) return 0;
            memcpy(paths[count], execution, prefix);
            strcpy(paths[count] + prefix, extra[i]);
            count++;
        }
    }
    for (int i = 0; i < count; i++) {
        if (normalized_path(paths[i], normalized[i])) return 0;
        for (int j = 0; j < i; j++)
            if (!strcmp(normalized[i], normalized[j]) || same_file(paths[i], paths[j])) {
                fprintf(stderr, "Output/report paths overlap: %s and %s\n", paths[i], paths[j]);
                return 0;
            }
    }
    /* Kiểm tra trước mọi fopen(..., "w"), kể cả các báo cáo có tên mặc định. */
    for (int i = 0; i < ESTU_FILE_COUNT; i++) {
        char input[1024];
        if (estu_path(input, sizeof(input), o->data_directory, estu_data_files[i]) ||
            !protects_input(input, paths, normalized, count))
            return 0;
    }
    return !o->raw_path || protects_input(o->raw_path, paths, normalized, count);
}

void estu_usage(const char *program) {
    printf("Usage: %s [data_directory] [1..200] [options]\n"
           "  --input auto|binary|raw   Default: auto, prefer raw when available\n"
           "  --raw PATH               One row per step, 16 finite numbers per row\n"
           "  --scale VALUE            Raw quantization scale, default 127/39\n"
           "  --output PATH            Write per-timestep output CSV\n"
           "  --checkpoints PATH       Write all op outputs and potentials\n",
           program);
    puts("  --tile-m 1..32            Output neurons/dimensions per compute block\n"
         "  --tile-k 1..128           Reduction width per Dense block\n"
         "  --history-tile 1..200     History rows per QK/Attention block\n"
         "  --buffer-kb 1..64         Software LRU buffer data capacity\n"
         "  --dataflow baseline|is|ws|os\n"
         "  --pe-rows 1..16           Output rows mapped in parallel\n"
         "  --pe-cols 1..16           Reduction columns mapped in parallel\n"
         "  --mac-lanes 1|2|4         MAC/add lanes per PE\n"
         "  --and-lanes 1|2|4         AND lanes per PE for QK\n"
         "  --local-buffer-kb 1..64   Local staging + resident weights capacity\n"
         "  --config-id NAME         CSV-safe identifier, letters/digits/_/-\n"
         "  --stats-dir PATH         Reports directory, default results\n"
         "  --trace PATH             Full load/compute/write trace\n"
         "  --no-trace               Disable per-call trace; counters remain enabled");
}

static int bounded_integer(const char *text, int maximum) {
    char *end;
    errno = 0;
    long value = strtol(text, &end, 10);
    return errno || text == end || *end || value < 1 || value > maximum ? -1 : (int)value;
}

static int parse_count(const char *text) {
    char *end;
    errno = 0;
    long count = strtol(text, &end, 10);
    if (errno || text == end || *end || count < 1 || count > NUM_TIMESTEPS)
        return -1;
    return (int)count;
}

int estu_parse_options(int argc, char **argv, estu_options_t *options) {
    *options = (estu_options_t){.data_directory = "data",
                                .input_mode = "auto",
                                .timesteps = NUM_TIMESTEPS,
                                .raw_scale = 127.0f / 39.0f,
                                .stats_directory = "results",
                                .trace_enabled = 1,
                                .execution = estu_default_execution_config()};
    int positional = 0;
    for (int i = 1; i < argc; i++) {
        const char *arg = argv[i];
        if (!*arg)
            return -1;
        if (!strcmp(arg, "--help"))
            return 1;
        if (!strcmp(arg, "--no-trace")) {
            options->trace_enabled = 0;
            continue;
        }
        if (arg[0] != '-') {
            if (positional == 0)
                options->data_directory = arg;
            else if (positional == 1)
                options->timesteps = parse_count(arg);
            else
                return -1;
            positional++;
            continue;
        }
        if (i + 1 >= argc)
            return -1;
        const char *value = argv[++i];
        if (!*value || !strncmp(value, "--", 2))
            return -1;
        if (!strcmp(arg, "--input"))
            options->input_mode = value;
        else if (!strcmp(arg, "--raw")) {
            options->raw_path = value;
            options->input_mode = "raw";
        } else if (!strcmp(arg, "--output"))
            options->output_path = value;
        else if (!strcmp(arg, "--checkpoints"))
            options->checkpoint_path = value;
        else if (!strcmp(arg, "--stats-dir"))
            options->stats_directory = value;
        else if (!strcmp(arg, "--trace")) {
            options->trace_path = value;
            options->trace_enabled = 1;
        } else if (!strcmp(arg, "--tile-m"))
            options->execution.tile_m = bounded_integer(value, 32);
        else if (!strcmp(arg, "--tile-k"))
            options->execution.tile_k = bounded_integer(value, 128);
        else if (!strcmp(arg, "--history-tile"))
            options->execution.history_tile = bounded_integer(value, 200);
        else if (!strcmp(arg, "--pe-rows"))
            options->execution.pe_rows = bounded_integer(value, 16);
        else if (!strcmp(arg, "--pe-cols"))
            options->execution.pe_cols = bounded_integer(value, 16);
        else if (!strcmp(arg, "--mac-lanes"))
            options->execution.mac_lanes_per_pe = bounded_integer(value, 4);
        else if (!strcmp(arg, "--and-lanes"))
            options->execution.and_lanes_per_pe = bounded_integer(value, 4);
        else if (!strcmp(arg, "--local-buffer-kb")) {
            int kb = bounded_integer(value, 64);
            if (kb < 0) return -1;
            options->execution.local_buffer_bytes = (size_t)kb * 1024;
        } else if (!strcmp(arg, "--config-id")) {
            if (strlen(value) >= sizeof(options->execution.config_id)) return -1;
            strcpy(options->execution.config_id, value);
        } else if (!strcmp(arg, "--dataflow")) {
            if (!strcmp(value, "baseline")) options->execution.dataflow = ESTU_BASELINE;
            else if (!strcmp(value, "is")) options->execution.dataflow = ESTU_IS;
            else if (!strcmp(value, "ws")) options->execution.dataflow = ESTU_WS;
            else if (!strcmp(value, "os")) options->execution.dataflow = ESTU_OS;
            else return -1;
        }
        else if (!strcmp(arg, "--buffer-kb")) {
            int kb = bounded_integer(value, 64);
            if (kb < 0)
                return -1;
            options->execution.buffer_bytes = (size_t)kb * 1024;
        } else if (!strcmp(arg, "--scale")) {
            char *end;
            errno = 0;
            options->raw_scale = strtof(value, &end);
            if (errno || end == value || *end || !isfinite(options->raw_scale) ||
                options->raw_scale <= 0)
                return -1;
        } else {
            return -1;
        }
    }
    if (options->timesteps < 1 ||
        (strcmp(options->input_mode, "auto") && strcmp(options->input_mode, "raw") &&
         strcmp(options->input_mode, "binary")))
        return -1;
    if (!estu_execution_config_valid(&options->execution))
        return -1;
    return output_paths_valid(options) ? 0 : -1;
}
