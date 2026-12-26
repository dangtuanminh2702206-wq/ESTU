#include "../include/estu_buffer.h"
#include <inttypes.h>
#include <stdlib.h>
#include <string.h>

#define MAX_REGIONS 512
typedef struct {
    unsigned char *base;
    size_t bytes;
    char name[64];
    int writable;
    estu_dram_metrics_t metrics;
} Region;
typedef struct {
    int valid, dirty, region, writer;
    size_t line;
    uint64_t used;
    unsigned char *data;
} CacheLine;
struct estu_buffer {
    Region regions[MAX_REGIONS];
    int region_count;
    CacheLine *lines;
    unsigned char *storage;
    size_t line_bytes, line_count, last;
    uint64_t clock;
    estu_dram_metrics_t op[26];
};

estu_buffer_t *estu_buffer_create(size_t capacity, size_t line_bytes) {
    if (!line_bytes || capacity < line_bytes || capacity % line_bytes)
        return NULL;
    estu_buffer_t *b = calloc(1, sizeof(*b));
    if (!b)
        return NULL;
    b->line_count = capacity / line_bytes;
    b->line_bytes = line_bytes;
    b->lines = calloc(b->line_count, sizeof(*b->lines));
    b->storage = malloc(capacity);
    if (!b->lines || !b->storage) {
        estu_buffer_destroy(b);
        return NULL;
    }
    for (size_t i = 0; i < b->line_count; i++)
        b->lines[i].data = b->storage + i * line_bytes;
    return b;
}

void estu_buffer_destroy(estu_buffer_t *b) {
    if (b) {
        free(b->storage);
        free(b->lines);
        free(b);
    }
}

int estu_buffer_register(estu_buffer_t *b, const char *name, const void *base, size_t bytes,
                         int writable) {
    if (!b || !base || !name || !bytes || strlen(name) >= sizeof(b->regions[0].name))
        return -1;
    uintptr_t start = (uintptr_t)base;
    if (bytes > UINTPTR_MAX - start)
        return -1;
    for (int i = 0; i < b->region_count; i++) {
        Region *r = &b->regions[i];
        uintptr_t first = (uintptr_t)r->base;
        if (first == start && r->bytes == bytes && r->writable == writable)
            return i;
        if (start < first + r->bytes && first < start + bytes)
            return -1; /* Không tạo hai cache tag khác nhau cho cùng vùng dữ liệu. */
    }
    if (b->region_count == MAX_REGIONS)
        return -1;
    int id = b->region_count++;
    Region *r = &b->regions[id];
    r->base = (unsigned char *)base;
    r->bytes = bytes;
    r->writable = writable;
    memcpy(r->name, name, strlen(name) + 1);
    return id;
}

int estu_buffer_view(estu_buffer_t *b, const void *pointer, size_t span, int *region,
                     size_t *offset, const char **name) {
    if (!b || !pointer || !region || !offset)
        return -1;
    uintptr_t p = (uintptr_t)pointer;
    for (int i = 0; i < b->region_count; i++) {
        Region *r = &b->regions[i];
        uintptr_t first = (uintptr_t)r->base;
        if (p >= first && p - first <= r->bytes && span <= r->bytes - (p - first)) {
            *region = i;
            *offset = (size_t)(p - first);
            if (name)
                *name = r->name;
            return 0;
        }
    }
    return -1;
}

int estu_buffer_readonly_view(estu_buffer_t *b, const void *pointer, size_t span) {
    int region;
    size_t offset;
    return !estu_buffer_view(b, pointer, span, &region, &offset, NULL) &&
           !b->regions[region].writable;
}

static size_t valid_line_bytes(const estu_buffer_t *b, const CacheLine *line) {
    size_t remaining = b->regions[line->region].bytes - line->line * b->line_bytes;
    return remaining < b->line_bytes ? remaining : b->line_bytes;
}

static void writeback(estu_buffer_t *b, CacheLine *line) {
    if (!line->valid || !line->dirty)
        return;
    Region *r = &b->regions[line->region];
    size_t bytes = valid_line_bytes(b, line);
    memcpy(r->base + line->line * b->line_bytes, line->data, bytes);
    r->metrics.write_bytes += bytes;
    r->metrics.writebacks++;
    b->op[line->writer].write_bytes += bytes;
    b->op[line->writer].writebacks++;
    line->dirty = 0;
}

static CacheLine *fetch_line(estu_buffer_t *b, int region, size_t number, int op) {
    CacheLine *last = &b->lines[b->last];
    if (last->valid && last->region == region && last->line == number) {
        last->used = ++b->clock;
        b->op[op].hits++;
        b->regions[region].metrics.hits++;
        return last;
    }
    size_t victim = 0;
    for (size_t i = 0; i < b->line_count; i++) {
        CacheLine *line = &b->lines[i];
        if (line->valid && line->region == region && line->line == number) {
            b->last = i;
            line->used = ++b->clock;
            b->op[op].hits++;
            b->regions[region].metrics.hits++;
            return line;
        }
        if (!line->valid || (b->lines[victim].valid && line->used < b->lines[victim].used))
            victim = i;
    }
    CacheLine *line = &b->lines[victim];
    if (line->valid) {
        b->op[op].evictions++;
        b->regions[line->region].metrics.evictions++;
        writeback(b, line);
    }
    line->valid = 1;
    line->dirty = 0;
    line->region = region;
    line->line = number;
    line->used = ++b->clock;
    b->last = victim;
    size_t bytes = valid_line_bytes(b, line);
    memcpy(line->data, b->regions[region].base + number * b->line_bytes, bytes);
    b->op[op].read_bytes += bytes;
    b->op[op].fills++;
    b->op[op].misses++;
    b->regions[region].metrics.read_bytes += bytes;
    b->regions[region].metrics.fills++;
    b->regions[region].metrics.misses++;
    return line;
}

static int transfer(estu_buffer_t *b, int region, size_t offset, void *data, size_t bytes, int op,
                    int write) {
    if (!b || region < 0 || region >= b->region_count || op < 0 || op >= 26 || (!data && bytes) ||
        offset > b->regions[region].bytes || bytes > b->regions[region].bytes - offset ||
        (write && !b->regions[region].writable))
        return -1;
    unsigned char *p = data;
    while (bytes) {
        size_t number = offset / b->line_bytes, within = offset % b->line_bytes;
        size_t count = b->line_bytes - within;
        if (count > bytes)
            count = bytes;
        CacheLine *line = fetch_line(b, region, number, op);
        if (write) {
            memcpy(line->data + within, p, count);
            line->dirty = 1;
            line->writer = op;
        } else {
            memcpy(p, line->data + within, count);
        }
        offset += count;
        p += count;
        bytes -= count;
    }
    return 0;
}

int estu_buffer_read(estu_buffer_t *b, int region, size_t offset, void *data, size_t bytes,
                     int op) {
    return transfer(b, region, offset, data, bytes, op, 0);
}
int estu_buffer_write(estu_buffer_t *b, int region, size_t offset, const void *data, size_t bytes,
                      int op) {
    return transfer(b, region, offset, (void *)data, bytes, op, 1);
}

int estu_buffer_peek(estu_buffer_t *b, const void *source, void *data, size_t bytes) {
    int region;
    size_t offset;
    if (!b || (!data && bytes) || estu_buffer_view(b, source, bytes, &region, &offset, NULL))
        return -1;
    unsigned char *out = data;
    while (bytes) {
        size_t number = offset / b->line_bytes, within = offset % b->line_bytes;
        size_t count = b->line_bytes - within;
        if (count > bytes)
            count = bytes;
        const unsigned char *src = b->regions[region].base + offset;
        for (size_t i = 0; i < b->line_count; i++) {
            const CacheLine *line = &b->lines[i];
            if (line->valid && line->region == region && line->line == number) {
                src = line->data + within;
                break;
            }
        }
        memcpy(out, src, count);
        out += count;
        offset += count;
        bytes -= count;
    }
    return 0;
}

int estu_buffer_flush(estu_buffer_t *b) {
    if (!b)
        return -1;
    for (size_t i = 0; i < b->line_count; i++)
        writeback(b, &b->lines[i]);
    return 0;
}
const estu_dram_metrics_t *estu_buffer_op_metrics(const estu_buffer_t *b, int op) {
    return &b->op[op];
}
int estu_buffer_report(const estu_buffer_t *b, FILE *file) {
    fputs("tensor,storage_bytes,dram_read_bytes,dram_write_bytes,line_fills,writebacks,hits,misses,"
          "evictions\n",
          file);
    for (int i = 0; i < b->region_count; i++) {
        const Region *r = &b->regions[i];
        const estu_dram_metrics_t *m = &r->metrics;
        fprintf(file,
                "%s,%zu,%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64 ",%" PRIu64
                ",%" PRIu64 "\n",
                r->name, r->bytes, m->read_bytes, m->write_bytes, m->fills, m->writebacks, m->hits,
                m->misses, m->evictions);
    }
    return ferror(file) ? -1 : 0;
}
