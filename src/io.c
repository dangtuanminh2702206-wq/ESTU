#include "../include/estu_io.h"
#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

_Static_assert(sizeof(float) == 4 && FLT_RADIX == 2 && FLT_MANT_DIG == 24,
               "layer_scales.bin requires IEEE-754 binary32.");

const char *const estu_data_files[ESTU_FILE_COUNT] = {
    [ESTU_FILE_WEIGHT_EMB_PROJ] = "weights_emb_proj.bin",
    [ESTU_FILE_WEIGHT_EMB_RPE] = "weights_emb_rpe.bin",
    [ESTU_FILE_WEIGHT_Q] = "weights_Q.bin",
    [ESTU_FILE_WEIGHT_K] = "weights_K.bin",
    [ESTU_FILE_WEIGHT_V] = "weights_V.bin",
    [ESTU_FILE_WEIGHT_O] = "weights_O.bin",
    [ESTU_FILE_WEIGHT_MLP1] = "weights_MLP1.bin",
    [ESTU_FILE_WEIGHT_MLP2] = "weights_MLP2.bin",
    [ESTU_FILE_WEIGHT_CLASS] = "weights_class.bin",
    [ESTU_FILE_LAYER_SCALES] = "layer_scales.bin",
    [ESTU_FILE_INPUT_SPIKES] = "input_spikes.bin",
    [ESTU_FILE_RAW_INPUT] = "../readable_txt/raw_input.txt",
};

int estu_path(char *output, size_t capacity, const char *directory, const char *name) {
    int length = snprintf(output, capacity, "%s/%s", directory, name);
    return length < 0 || (size_t)length >= capacity ? -1 : 0;
}

static int load_binary(const char *path, void *output, size_t size) {
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return -1;
    }
    size_t received = fread(output, 1, size, file);
    int extra = fgetc(file);
    int failed = received != size || extra != EOF || ferror(file);
    if (failed)
        fprintf(stderr, "Invalid binary size: %s, expected %zu bytes, read %zu%s.\n", path, size,
                received, extra == EOF ? "" : " plus extra data");
    failed |= fclose(file) != 0;
    return failed ? -1 : 0;
}

static int load_matrix(const char *directory, const char *name, void *matrix, size_t bytes) {
    char path[1024];
    if (estu_path(path, sizeof(path), directory, name)) {
        fputs("Data path is too long.\n", stderr);
        return -1;
    }
    return load_binary(path, matrix, bytes);
}

static int load_scales(estu_weights_t *weights, const char *directory) {
    uint8_t bytes[NUM_LAYERS * 4];
    if (load_matrix(directory, estu_data_files[ESTU_FILE_LAYER_SCALES], bytes, sizeof(bytes)))
        return -1;
    for (int layer = 0; layer < NUM_LAYERS; layer++) {
        const uint8_t *p = bytes + layer * 4;
        uint32_t bits = (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) |
                        ((uint32_t)p[3] << 24);
        float scale;
        memcpy(&scale, &bits, sizeof(scale));
        double threshold = (double)scale * (layer == LAYER_CLASSIFIER ? 4.0 : 64.0);
        /* Vi mã ESTU dùng 3820 (op20) và 4610 (op22). Notebook cắt phần lẻ
         * thành 3819 và 4609. Các ngưỡng dưới đây được tính từ scale của tệp. */
        double rounded = floor(threshold + 0.5);
        int32_t limit = layer == LAYER_CLASSIFIER ? INT32_MAX : INT16_MAX;
        if (!isfinite(scale) || scale <= 0 || rounded < 1 || rounded > limit) {
            fprintf(stderr, "Invalid layer scale at index %d.\n", layer);
            return -1;
        }
        weights->layer_scales[layer] = scale;
        weights->thresholds[layer] = (int32_t)rounded;
    }
    return 0;
}

int estu_load_weights(estu_weights_t *weights, const char *directory) {
    if (!weights || !directory)
        return -1;
    /* Chỉ cập nhật model khi tất cả file đã đọc và kiểm tra thành công. */
    estu_weights_t temporary = {0};
    if (load_matrix(directory, estu_data_files[ESTU_FILE_WEIGHT_EMB_PROJ], temporary.emb_proj,
                    sizeof(temporary.emb_proj)) ||
        load_matrix(directory, estu_data_files[ESTU_FILE_WEIGHT_EMB_RPE], temporary.emb_rpe,
                    sizeof(temporary.emb_rpe)) ||
        load_matrix(directory, estu_data_files[ESTU_FILE_WEIGHT_Q], temporary.query, sizeof(temporary.query)) ||
        load_matrix(directory, estu_data_files[ESTU_FILE_WEIGHT_K], temporary.key, sizeof(temporary.key)) ||
        load_matrix(directory, estu_data_files[ESTU_FILE_WEIGHT_V], temporary.value, sizeof(temporary.value)) ||
        load_matrix(directory, estu_data_files[ESTU_FILE_WEIGHT_O], temporary.proj_out, sizeof(temporary.proj_out)) ||
        load_matrix(directory, estu_data_files[ESTU_FILE_WEIGHT_MLP1], temporary.mlp1, sizeof(temporary.mlp1)) ||
        load_matrix(directory, estu_data_files[ESTU_FILE_WEIGHT_MLP2], temporary.mlp2, sizeof(temporary.mlp2)) ||
        load_matrix(directory, estu_data_files[ESTU_FILE_WEIGHT_CLASS], temporary.classifier,
                    sizeof(temporary.classifier)) ||
        load_scales(&temporary, directory))
        return -1;
    *weights = temporary;
    return 0;
}

int estu_load_input(uint8_t spikes[NUM_TIMESTEPS][INPUT_DIM], const char *path) {
    if (!spikes || !path)
        return -1;
    uint8_t temporary[NUM_TIMESTEPS][INPUT_DIM];
    if (load_binary(path, temporary, sizeof(temporary)))
        return -1;
    for (int t = 0; t < NUM_TIMESTEPS; t++)
        for (int i = 0; i < INPUT_DIM; i++)
            if (temporary[t][i] > 1) {
                fprintf(stderr, "Invalid input spike: t=%d channel=%d value=%u.\n", t, i,
                        (unsigned)temporary[t][i]);
                return -1;
            }
    memcpy(spikes, temporary, sizeof(temporary));
    return 0;
}

int estu_load_raw(float *values, const char *path, int timesteps, int channels) {
    if (!values || !path || timesteps < 1 || timesteps > NUM_TIMESTEPS || channels < 1 ||
        channels > 32)
        return -1;
    FILE *file = fopen(path, "r");
    if (!file) {
        perror(path);
        return -1;
    }
    size_t count = (size_t)timesteps * (size_t)channels;
    float *temporary = malloc(count * sizeof(*temporary));
    if (!temporary) {
        fclose(file);
        return -1;
    }
    /* Một dòng ứng với một timestep. Không lấy cột thiếu từ dòng kế tiếp.
     * Chỉ đọc đúng T dòng để cho phép kiểm tra tiền tố của mẫu dài hơn. */
    int failed = 0;
    for (int t = 0; t < timesteps && !failed; t++) {
        int column = 0;
        int ch = fgetc(file);
        while (ch != EOF && ch != '\n') {
            if (isspace((unsigned char)ch)) {
                ch = fgetc(file);
                continue;
            }
            if (column == channels) {
                fprintf(stderr, "Raw input line %d: expected %d columns, found extra data.\n",
                        t + 1, channels);
                failed = 1;
                break;
            }
            char token[128], *end;
            size_t length = 0;
            do {
                if (length == sizeof(token) - 1 || ch == 0) {
                    fprintf(stderr, "Raw input token too long or invalid at line %d, column %d.\n",
                            t + 1, column + 1);
                    failed = 1;
                    break;
                }
                token[length++] = (char)ch;
                ch = fgetc(file);
            } while (ch != EOF && !isspace((unsigned char)ch));
            if (failed)
                break;
            token[length] = '\0';
            errno = 0;
            float value = strtof(token, &end);
            if (errno || end == token || *end || !isfinite(value)) {
                fprintf(stderr, "Invalid raw input token at line %d, column %d.\n", t + 1, column + 1);
                failed = 1;
                break;
            }
            temporary[t * channels + column++] = value;
        }
        if (!failed && column != channels) {
            fprintf(stderr, "Raw input missing data at line %d: expected %d columns, found %d.\n",
                    t + 1, channels, column);
            failed = 1;
        }
    }
    failed |= ferror(file) != 0;
    failed |= fclose(file) != 0;
    if (!failed)
        memcpy(values, temporary, count * sizeof(*temporary));
    free(temporary);
    return failed ? -1 : 0;
}
