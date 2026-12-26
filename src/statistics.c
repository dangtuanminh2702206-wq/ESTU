#include "../include/estu_buffer.h"
#include "../include/estu_runtime.h"
#include "../include/estu_workspace.h"
#include "../include/estu_dataflow.h"
#include <inttypes.h>
#include <string.h>

enum { METRICS = 55 };
static const char *const metric_names[METRICS] = {"kernel_mul",
                                                  "kernel_add",
                                                  "kernel_and",
                                                  "logical_popcount16",
                                                  "skipped_zero",
                                                  "decoder_add",
                                                  "lif_calls",
                                                  "lif_mul",
                                                  "lif_add",
                                                  "lif_sub",
                                                  "lif_div",
                                                  "lif_bit_and",
                                                  "lif_shift",
                                                  "lif_compare",
                                                  "lif_logical_and",
                                                  "lif_select",
                                                  "lif_wraps",
                                                  "total_mul",
                                                  "total_add",
                                                  "total_bit_and",
                                                  "compute_function_calls",
                                                  "load_calls",
                                                  "write_calls",
                                                  "element_read_calls",
                                                  "element_write_calls",
                                                  "logical_read_bytes",
                                                  "logical_write_bytes",
                                                  "dram_read_bytes",
                                                  "dram_write_bytes",
                                                  "cache_hits",
                                                  "cache_misses",
                                                  "line_fills",
                                                  "writebacks",
                                                  "evictions",
                                                  "scratch_active_peak_bytes",
                                                  "compute_tile_calls",
                                                  "pe_compute_steps", "pe_dispatch_calls",
                                                  "pe_active_slots", "pe_idle_slots",
                                                  "pe_potential_ops", "pe_reduction_adds",
                                                  "pe_skipped_zero", "input_reuse_count",
                                                  "weight_reuse_count", "local_buffer_read_bytes",
                                                  "local_buffer_write_bytes", "buffer_to_pe_bytes",
                                                  "pe_to_buffer_bytes", "partial_sum_spill_count",
                                                  "partial_sum_reload_count", "partial_sum_read_bytes",
                                                  "partial_sum_write_bytes", "local_buffer_peak_bytes",
                                                  "allocated_storage_bytes"};
static void metric_values(const estu_op_metrics_t *m, const estu_dram_metrics_t *d,
                          uint64_t v[METRICS]) {
    uint64_t calls = 0, tiles = 0;
    for (int f = 0; f < F_COUNT; f++)
        if (f < F_LOAD || f >= F_DECODE)
            calls += m->calls[f];
    for (int f = F_DENSE_SPIKE_TILE; f <= F_LIF_TILE; f++)
        tiles += m->calls[f];
    const estu_lif_metrics_t *l = &m->lif;
    const uint64_t values[METRICS] = {m->mul,
                                      m->add,
                                      m->bit_and,
                                      m->popcount16,
                                      m->skipped_zero,
                                      m->decode_add,
                                      m->calls[F_LIF_NEURON],
                                      l->mul,
                                      l->add,
                                      l->sub,
                                      l->div,
                                      l->bit_and,
                                      l->shift,
                                      l->compare,
                                      l->logical_and,
                                      l->select,
                                      l->wraps,
                                      m->mul + l->mul,
                                      m->add + l->add + m->decode_add,
                                      m->bit_and + l->bit_and,
                                      calls,
                                      m->calls[F_LOAD],
                                      m->calls[F_STORE],
                                      m->read_elements,
                                      m->write_elements,
                                      m->read_bytes,
                                      m->write_bytes,
                                      d->read_bytes,
                                      d->write_bytes,
                                      d->hits,
                                      d->misses,
                                      d->fills,
                                      d->writebacks,
                                      d->evictions,
                                      (uint64_t)m->scratch_peak,
                                      tiles,
                                      m->arch.pe_compute_steps, m->arch.pe_dispatch_calls,
                                      m->arch.pe_active_slots, m->arch.pe_idle_slots,
                                      m->arch.pe_potential_ops, m->arch.pe_reduction_adds,
                                      m->arch.pe_skipped_zero, m->arch.input_reuse,
                                      m->arch.weight_reuse, m->arch.local_read_bytes,
                                      m->arch.local_write_bytes, m->arch.buffer_to_pe_bytes,
                                      m->arch.pe_to_buffer_bytes, m->arch.psum_spills,
                                      m->arch.psum_reloads, m->arch.psum_read_bytes,
                                      m->arch.psum_write_bytes, (uint64_t)m->arch.local_peak,
                                      (uint64_t)m->arch.allocated_storage};
    memcpy(v, values, sizeof(values));
}
static FILE *open_report(const char *directory, const char *name) {
    char path[1024];
    int n = snprintf(path, sizeof(path), "%s/%s", directory, name);
    return n < 0 || (size_t)n >= sizeof(path) ? NULL : fopen(path, "w");
}
static int close_report(FILE *file) {
    if (!file)
        return 0;
    int failed = ferror(file) != 0;
    failed |= fclose(file) != 0;
    return failed ? -1 : 0;
}

/* Báo cáo riêng giúp mở CSV dễ hơn; không cộng lại với op_stats. */
static int architecture_reports(estu_runtime_t *r, const char *directory) {
    FILE *pe = open_report(directory, "pe_stats.csv");
    FILE *flow = open_report(directory, "dataflow_stats.csv");
    FILE *reuse = open_report(directory, "reuse_stats.csv");
    if (!pe || !flow || !reuse) {
        close_report(pe); close_report(flow); close_report(reuse);
        return -1;
    }
    fputs("op,pe_compute_steps,pe_dispatch_calls,pe_active_slots,pe_idle_slots,pe_potential_ops,"
          "pe_skipped_zero,pe_reduction_adds,pe_utilization,buffer_to_pe_bytes,pe_to_buffer_bytes\n", pe);
    fputs("op,dataflow,input_reuse_count,weight_reuse_count,local_buffer_read_bytes,"
          "local_buffer_write_bytes,partial_sum_spill_count,partial_sum_reload_count,"
          "partial_sum_read_bytes,partial_sum_write_bytes,local_buffer_peak_bytes,"
          "allocated_storage_bytes\n", flow);
    fputs("op,input_reuse_count,weight_reuse_count,partial_sum_spill_count,partial_sum_reload_count\n", reuse);
    for (int op = 0; op < 26; op++) {
        const estu_arch_metrics_t *a = &r->op[op].arch;
        uint64_t slots = a->pe_active_slots + a->pe_idle_slots;
        fprintf(pe, "%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                    ",%" PRIu64 ",%.12f,%" PRIu64 ",%" PRIu64 "\n", op,
                a->pe_compute_steps, a->pe_dispatch_calls, a->pe_active_slots, a->pe_idle_slots,
                a->pe_potential_ops, a->pe_skipped_zero, a->pe_reduction_adds,
                slots ? (double)a->pe_active_slots / (double)slots : 0,
                a->buffer_to_pe_bytes, a->pe_to_buffer_bytes);
        fprintf(flow, "%d,%s,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                      ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%zu,%zu\n", op,
                estu_dataflow_name(r->config.dataflow), a->input_reuse, a->weight_reuse,
                a->local_read_bytes, a->local_write_bytes, a->psum_spills, a->psum_reloads,
                a->psum_read_bytes, a->psum_write_bytes, a->local_peak, a->allocated_storage);
        fprintf(reuse, "%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n", op,
                a->input_reuse, a->weight_reuse, a->psum_spills, a->psum_reloads);
    }
    int failed = close_report(pe);
    failed |= close_report(flow);
    failed |= close_report(reuse);
    return failed ? -1 : 0;
}

int estu_runtime_write_reports(estu_runtime_t *r, const char *directory) {
    if (!r || estu_runtime_finish(r) || estu_make_directory(directory))
        return -1;
    FILE *ops = open_report(directory, "op_stats.csv");
    FILE *functions = open_report(directory, "function_calls.csv");
    FILE *memory = open_report(directory, "memory_calls.csv");
    FILE *lif = open_report(directory, "lif_stats.csv");
    FILE *traffic = open_report(directory, "dram_traffic.csv");
    FILE *summary = open_report(directory, "summary.txt");
    FILE *json = open_report(directory, "summary.json");
    if (!ops || !functions || !memory || !lif || !traffic || !summary || !json) {
        close_report(ops); close_report(functions); close_report(memory); close_report(lif);
        close_report(traffic); close_report(summary); close_report(json);
        return -1;
    }
    fputs("op", ops);
    for (int i = 0; i < METRICS; i++)
        fprintf(ops, ",%s", metric_names[i]);
    fputc('\n', ops);
    fputs("op,function,calls\n", functions);
    fprintf(functions, "-3,estu_run_timestep_profiled,%" PRIu64 "\n", r->timesteps);
    fputs("op,level,function,direction,calls,elements,logical_bytes\n", memory);
    fputs("op,calls,mul,add,sub,div,bit_and,shift,compare,logical_and,select,wraps\n", lif);
    uint64_t totals[METRICS] = {0};
    for (int op = 0; op < 26; op++) {
        const estu_op_metrics_t *m = &r->op[op];
        const estu_dram_metrics_t *d = estu_buffer_op_metrics(r->buffer, op);
        uint64_t values[METRICS];
        metric_values(m, d, values);
        fprintf(ops, "%d", op);
        for (int i = 0; i < METRICS; i++) {
            fprintf(ops, ",%" PRIu64, values[i]);
            if (i == 34 || i == 53 || i == 54) {
                if (values[i] > totals[i])
                    totals[i] = values[i];
            } else
                totals[i] += values[i];
        }
        fputc('\n', ops);
        for (int f = 0; f < F_COUNT; f++)
            if (m->calls[f])
                fprintf(functions, "%d,%s,%" PRIu64 "\n", op, ESTU_FUNCTION_NAMES[f], m->calls[f]);
        fprintf(memory, "%d,block,estu_load_tensor,read,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n", op,
                m->calls[F_LOAD], m->read_elements, m->read_bytes);
        fprintf(memory, "%d,block,estu_store_tensor,write,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                op, m->calls[F_STORE], m->write_elements, m->write_bytes);
        fprintf(memory, "%d,element,read_element,read,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n", op,
                m->calls[F_READ_ELEMENT], m->read_elements, m->read_bytes);
        fprintf(memory, "%d,element,write_element,write,%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n", op,
                m->calls[F_WRITE_ELEMENT], m->write_elements, m->write_bytes);
        const estu_lif_metrics_t *l = &m->lif;
        fprintf(lif,
                "%d,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 "\n",
                op, m->calls[F_LIF_NEURON], l->mul, l->add, l->sub, l->div, l->bit_and, l->shift,
                l->compare, l->logical_and, l->select, l->wraps);
    }
    int failed = estu_buffer_report(r->buffer, traffic);
    failed |= architecture_reports(r, directory);
    const estu_execution_config_t *c = &r->config;
    fprintf(summary,
            "model=software_fully_associative_LRU_write_back_write_allocate\n"
            "timesteps=%" PRIu64 "\ntile_m=%d\ntile_k=%d\nhistory_tile=%d\n"
            "buffer_bytes=%zu\nline_bytes=%zu\noperation_invocations=%" PRIu64 "\n",
            r->timesteps, c->tile_m, c->tile_k, c->history_tile, c->buffer_bytes, c->line_bytes,
            r->timesteps * 26);
    fprintf(json,
            "{\n  \"model\": \"software_fully_associative_LRU_write_back_write_allocate\",\n"
            "  \"timesteps\": %" PRIu64 ",\n  \"tile_m\": %d,\n  \"tile_k\": %d,\n"
            "  \"history_tile\": %d,\n  \"buffer_bytes\": %zu,\n  \"line_bytes\": %zu,\n",
            r->timesteps, c->tile_m, c->tile_k, c->history_tile, c->buffer_bytes, c->line_bytes);
    fprintf(json, "  \"config_id\": \"%s\",\n  \"dataflow\": \"%s\",\n"
                  "  \"pe_rows\": %d,\n  \"pe_cols\": %d,\n"
                  "  \"mac_lanes_per_pe\": %d,\n  \"and_lanes_per_pe\": %d,\n"
                  "  \"local_buffer_bytes\": %zu,\n", c->config_id,
            estu_dataflow_name(c->dataflow), c->pe_rows, c->pe_cols, c->mac_lanes_per_pe,
            c->and_lanes_per_pe, c->local_buffer_bytes);
    fprintf(summary, "config_id=%s\ndataflow=%s\npe_rows=%d\npe_cols=%d\nmac_lanes=%d\n"
                     "and_lanes=%d\nlocal_buffer_bytes=%zu\n", c->config_id,
            estu_dataflow_name(c->dataflow), c->pe_rows, c->pe_cols, c->mac_lanes_per_pe,
            c->and_lanes_per_pe, c->local_buffer_bytes);
    for (int i = 0; i < METRICS; i++) {
        fprintf(summary, "%s=%" PRIu64 "\n", metric_names[i], totals[i]);
        fprintf(json, "  \"%s\": %" PRIu64 ",\n", metric_names[i], totals[i]);
    }
    uint64_t slots = totals[38] + totals[39];
    double utilization = slots ? (double)totals[38] / (double)slots : 0;
    fprintf(json, "  \"pe_utilization\": %.12f,\n  \"pe_trace_rows\": %" PRIu64
                  ",\n  \"dataflow_trace_rows\": %" PRIu64 ",\n",
            utilization, r->pe_trace_rows, r->dataflow_trace_rows);
    fprintf(summary, "pe_utilization=%.12f\npe_trace_rows=%" PRIu64
                     "\ndataflow_trace_rows=%" PRIu64 "\n",
            utilization, r->pe_trace_rows, r->dataflow_trace_rows);
    fprintf(summary,
            "dram_read_MB=%.9f\ndram_write_MB=%.9f\ntrace_rows=%" PRIu64
            "\nworkspace_backing_bytes=%zu\nkernel_local_array_reserved_max_bytes=4992\n"
            "cpu_seconds_with_trace_and_checkpoints=%.9f\n",
            (double)totals[27] / 1e6, (double)totals[28] / 1e6, r->trace_rows,
            sizeof(estu_workspace_t), r->cpu_seconds);
    fprintf(json,
            "  \"dram_read_MB\": %.9f,\n  \"dram_write_MB\": %.9f,\n"
            "  \"trace_rows\": %" PRIu64 ",\n  \"workspace_backing_bytes\": %zu,\n"
            "  \"cpu_seconds_with_trace_and_checkpoints\": %.9f\n}\n",
            (double)totals[27] / 1e6, (double)totals[28] / 1e6, r->trace_rows,
            sizeof(estu_workspace_t), r->cpu_seconds);
    fputs("MB uses 1000000 bytes. DRAM values are software-model transfers, including dirty final "
          "flush.\n"
          "Logical bytes count requested elements once, not element + block twice. CPU time is not "
          "FPGA latency.\n",
          summary);
    fputs("PE steps are ideal issue groups for Dense/QK/Attention, not FPGA clock cycles. "
          "Sum/LIF/decoder retain scalar schedules. PE reduction adds describe a non-additive "
          "subset of mapped accumulation work. Spikes occupy one byte; no implicit bit packing.\n", summary);
    failed |= close_report(ops) != 0;
    failed |= close_report(functions) != 0;
    failed |= close_report(memory) != 0;
    failed |= close_report(lif) != 0;
    failed |= close_report(traffic) != 0;
    failed |= close_report(summary) != 0;
    failed |= close_report(json) != 0;
    return failed ? -1 : 0;
}
