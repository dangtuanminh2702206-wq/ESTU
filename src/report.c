#include "../include/estu_report.h"
#include <inttypes.h>
#include <time.h>
#ifdef _WIN32
#include <windows.h>
#endif

void estu_print_parameters(const estu_weights_t *weights) {
    const char *names[NUM_LAYERS] = {"EmbProj", "EmbRPE", "Query", "Key",  "Value",
                                     "OutProj", "MLP1",   "MLP2",  "Class"};
    for (int i = 0; i < NUM_LAYERS; i++)
        printf("  %-8s scale=%10.5f threshold_q6=%" PRId32 "\n", names[i], weights->layer_scales[i],
               weights->thresholds[i]);
}

void estu_print_results(const estu_output_t *output) {
    int total = 0;
    for (int c = 0; c < NUM_CLASSES; c++) {
        total += output->spike_counts[c];
        printf("Class %2d: %4d spikes%s\n", c, output->spike_counts[c],
               c == output->predicted_class ? "  <<< PREDICTED" : "");
    }
    printf("Predicted class: %d\nTotal class spikes: %d\n", output->predicted_class, total);
    printf("Tie rule: keep the lowest channel index among channels with equal maximum count.\n");
}

static void print_i16(const char *name, const int16_t *values, int count) {
    printf("%-7s", name);
    for (int i = 0; i < count; i++)
        printf(" %6d", (int)values[i]);
    puts(" ...");
}

void estu_print_voltages(const estu_neuron_state_t *state) {
    puts("Final potential in Q6 (first 8 neurons of each layer):");
    print_i16("Emb0", state->v_emb0, 8);
    print_i16("Emb1", state->v_emb1, 8);
    print_i16("Q", state->v_q, 8);
    print_i16("K", state->v_k, 8);
    for (int h = 0; h < NUM_HEADS; h++) {
        char name[16];
        snprintf(name, sizeof(name), "V[%d]", h);
        print_i16(name, state->v_v[h], 8);
    }
    print_i16("Attn", state->v_attn, 8);
    print_i16("Proj", state->v_proj, 8);
    print_i16("MLP1", state->v_mlp1, 8);
    print_i16("MLP2", state->v_mlp2, 8);
    printf("Class  ");
    for (int c = 0; c < NUM_CLASSES; c++)
        printf(" %6" PRId32, state->v_class[c]);
    putchar('\n');
}

double estu_cpu_seconds(void) {
#ifdef _WIN32
    FILETIME created, ended, kernel, user;
    if (!GetProcessTimes(GetCurrentProcess(), &created, &ended, &kernel, &user))
        return -1;
    uint64_t kernel_ticks = ((uint64_t)kernel.dwHighDateTime << 32) | kernel.dwLowDateTime;
    uint64_t user_ticks = ((uint64_t)user.dwHighDateTime << 32) | user.dwLowDateTime;
    return (double)(kernel_ticks + user_ticks) / 10000000.0;
#else
    clock_t ticks = clock();
    return ticks == (clock_t)-1 ? -1 : (double)ticks / CLOCKS_PER_SEC;
#endif
}

static void checkpoint_row(FILE *file, int t, int op, const char *kind, int head, int index,
                           const char *type, int32_t value) {
    int length = op >= 8 && op <= 11 ? t + 1 : 1;
    fprintf(file, "%d,%d,%s,%d,%d,%d,%s,%" PRId32 "\n", t, op, kind, head, index, length, type,
            value);
}

int estu_checkpoint_header(FILE *file) {
    return fputs("t,op,kind,head,index,valid_length,dtype,value\n", file) < 0 ? -1 : 0;
}

void estu_checkpoint_i16(FILE *file, int t, int op, int head, const int16_t *values, int count) {
    if (file)
        for (int i = 0; i < count; i++)
            checkpoint_row(file, t, op, "output", head, i, "INT", values[i]);
}

void estu_checkpoint_i8(FILE *file, int t, int op, int head, const int8_t *values, int count) {
    if (file)
        for (int i = 0; i < count; i++)
            checkpoint_row(file, t, op, "output", head, i, "INT", values[i]);
}

void estu_checkpoint_spikes(FILE *file, int t, int op, int head, const uint8_t *spikes,
                            const int16_t *potential, int count) {
    if (!file)
        return;
    for (int i = 0; i < count; i++)
        checkpoint_row(file, t, op, "output", head, i, "SPIKE", spikes[i]);
    for (int i = 0; i < count; i++)
        checkpoint_row(file, t, op, "potential", head, i, "INT", potential[i]);
}

void estu_checkpoint_class(FILE *file, int t, const uint8_t spikes[NUM_CLASSES],
                           const int32_t potential[NUM_CLASSES]) {
    if (!file)
        return;
    for (int i = 0; i < NUM_CLASSES; i++)
        checkpoint_row(file, t, 25, "output", -1, i, "SPIKE", spikes[i]);
    for (int i = 0; i < NUM_CLASSES; i++)
        checkpoint_row(file, t, 25, "potential", -1, i, "INT", potential[i]);
}

int estu_output_header(FILE *file) {
    fputs("t", file);
    for (int c = 0; c < NUM_CLASSES; c++)
        fprintf(file, ",class%d", c);
    return fputc('\n', file) == EOF ? -1 : 0;
}

int estu_output_row(FILE *file, int t, const int before[NUM_CLASSES], const estu_output_t *after) {
    fprintf(file, "%d", t);
    for (int c = 0; c < NUM_CLASSES; c++)
        fprintf(file, ",%d", after->spike_counts[c] - before[c]);
    return fputc('\n', file) == EOF ? -1 : 0;
}
