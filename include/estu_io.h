#ifndef ESTU_IO_H
#define ESTU_IO_H
#include "estu_types.h"
#include <stddef.h>

/* Dùng chung tên file khi nạp model và kiểm tra đường dẫn xuất. */
enum {
    ESTU_FILE_WEIGHT_EMB_PROJ,
    ESTU_FILE_WEIGHT_EMB_RPE,
    ESTU_FILE_WEIGHT_Q,
    ESTU_FILE_WEIGHT_K,
    ESTU_FILE_WEIGHT_V,
    ESTU_FILE_WEIGHT_O,
    ESTU_FILE_WEIGHT_MLP1,
    ESTU_FILE_WEIGHT_MLP2,
    ESTU_FILE_WEIGHT_CLASS,
    ESTU_FILE_LAYER_SCALES,
    ESTU_FILE_INPUT_SPIKES,
    ESTU_FILE_RAW_INPUT,
    ESTU_FILE_COUNT
};
extern const char *const estu_data_files[ESTU_FILE_COUNT];

/* Thành công trả 0, lỗi trả -1 và in vị trí dữ liệu lỗi vào stderr. */
int estu_load_weights(estu_weights_t *weights, const char *directory);
int estu_load_input(uint8_t spikes[NUM_TIMESTEPS][INPUT_DIM], const char *path);
int estu_load_raw(float *values, const char *path, int timesteps, int channels);
/* Tạo đường dẫn directory/name, kiểm tra dung lượng buffer. */
int estu_path(char *output, size_t capacity, const char *directory, const char *name);
#endif
