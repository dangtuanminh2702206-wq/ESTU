#ifndef ESTU_REPORT_H
#define ESTU_REPORT_H
#include "estu_types.h"
#include <stdio.h>

void estu_print_results(const estu_output_t *output);
void estu_print_voltages(const estu_neuron_state_t *state);
void estu_print_parameters(const estu_weights_t *weights);
double estu_cpu_seconds(void);
int estu_checkpoint_header(FILE *file);
void estu_checkpoint_i16(FILE *file, int t, int op, int head, const int16_t *values, int count);
void estu_checkpoint_i8(FILE *file, int t, int op, int head, const int8_t *values, int count);
void estu_checkpoint_spikes(FILE *file, int t, int op, int head, const uint8_t *spikes,
                            const int16_t *potential, int count);
void estu_checkpoint_class(FILE *file, int t, const uint8_t spikes[NUM_CLASSES],
                           const int32_t potential[NUM_CLASSES]);
int estu_output_header(FILE *file);
int estu_output_row(FILE *file, int t, const int before[NUM_CLASSES], const estu_output_t *after);
#endif
