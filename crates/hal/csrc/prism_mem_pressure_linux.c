#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#include "prism_mem_pressure.h"

struct PrismMemPressureHandle {
    uint32_t initialized;
};

static int parse_psi_avg10_line(const char* line, const char* prefix, float* out_avg10) {
    size_t plen = strlen(prefix);
    if (strncmp(line, prefix, plen) != 0) {
        return 0;
    }
    const char* p = strstr(line, "avg10=");
    if (!p) {
        return 0;
    }
    char* end = NULL;
    float v = strtof(p + 6, &end);
    if (end == p + 6) {
        return 0;
    }
    *out_avg10 = (v >= 0.0f) ? v : 0.0f;
    return 1;
}

int prism_mem_pressure_init(PrismMemPressureHandle** out_handle) {
    if (!out_handle) {
        return PRISM_MEM_PRESSURE_ERR_INVALID;
    }
    *out_handle = NULL;
    PrismMemPressureHandle* h = (PrismMemPressureHandle*)calloc(1u, sizeof(PrismMemPressureHandle));
    if (!h) {
        return PRISM_MEM_PRESSURE_ERR_NOMEM;
    }
    h->initialized = 1u;
    *out_handle = h;
    return PRISM_MEM_PRESSURE_OK;
}

int prism_mem_pressure_poll(
    PrismMemPressureHandle* handle,
    PrismMemoryPressureSnapshot* out_snapshot
) {
    if (!handle || handle->initialized == 0u || !out_snapshot) {
        return PRISM_MEM_PRESSURE_ERR_INVALID;
    }
    memset(out_snapshot, 0, sizeof(*out_snapshot));

    uint64_t total_bytes = 0u;
    uint64_t avail_bytes = 0u;
    int have_total = 0;
    int have_avail = 0;

    FILE* meminfo = fopen("/proc/meminfo", "r");
    if (meminfo) {
        char line[256];
        while (fgets(line, sizeof(line), meminfo) != NULL) {
            unsigned long long val_kb = 0ull;
            if (!have_total && sscanf(line, "MemTotal: %llu kB", &val_kb) == 1) {
                total_bytes = (uint64_t)val_kb * 1024ull;
                have_total = 1;
            } else if (!have_avail && sscanf(line, "MemAvailable: %llu kB", &val_kb) == 1) {
                avail_bytes = (uint64_t)val_kb * 1024ull;
                have_avail = 1;
            }
            if (have_total && have_avail) {
                break;
            }
        }
        fclose(meminfo);
    }
    if (!have_total) {
        long pages = sysconf(_SC_PHYS_PAGES);
        long page_sz = sysconf(_SC_PAGE_SIZE);
        if (pages > 0 && page_sz > 0) {
            total_bytes = (uint64_t)pages * (uint64_t)page_sz;
        }
    }
    if (!have_avail) {
        long av_pages = sysconf(_SC_AVPHYS_PAGES);
        long page_sz = sysconf(_SC_PAGE_SIZE);
        if (av_pages >= 0 && page_sz > 0) {
            avail_bytes = (uint64_t)av_pages * (uint64_t)page_sz;
        }
    }

    float some_avg10 = 0.0f;
    float full_avg10 = 0.0f;
    int have_psi = 0;
    FILE* psi = fopen("/proc/pressure/memory", "r");
    if (psi) {
        char line[256];
        while (fgets(line, sizeof(line), psi) != NULL) {
            if (parse_psi_avg10_line(line, "some ", &some_avg10)) {
                have_psi = 1;
            } else if (parse_psi_avg10_line(line, "full ", &full_avg10)) {
                have_psi = 1;
            }
        }
        fclose(psi);
    }

    uint32_t level = (uint32_t)PRISM_MEMORY_PRESSURE_NORMAL;
    uint32_t low_sig = 0u;
    if (full_avg10 >= 10.0f || some_avg10 >= 35.0f ||
        (total_bytes > 0u && avail_bytes * 100u <= total_bytes * 5u)) {
        level = (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL;
        low_sig = 1u;
    } else if (full_avg10 >= 1.5f || some_avg10 >= 10.0f ||
               (total_bytes > 0u && avail_bytes * 100u <= total_bytes * 15u)) {
        level = (uint32_t)PRISM_MEMORY_PRESSURE_WARNING;
    }

    out_snapshot->level = level;
    out_snapshot->low_memory_signaled = low_sig;
    out_snapshot->available_bytes = avail_bytes;
    out_snapshot->total_bytes = total_bytes;
    out_snapshot->psi_some_avg10 = some_avg10;
    out_snapshot->psi_full_avg10 = full_avg10;
    out_snapshot->gpu_budget_bytes = 0u;
    out_snapshot->gpu_current_usage_bytes = 0u;
    out_snapshot->budget_changed = 0u;
    out_snapshot->reserved = 0u;
    snprintf(
        out_snapshot->source_tag,
        sizeof(out_snapshot->source_tag),
        "%s",
        have_psi ? "linux_psi_meminfo" : "linux_meminfo"
    );
    return PRISM_MEM_PRESSURE_OK;
}

void prism_mem_pressure_destroy(PrismMemPressureHandle* handle) {
    free(handle);
}
