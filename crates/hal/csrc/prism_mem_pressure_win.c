#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "prism_mem_pressure.h"

struct PrismMemPressureHandle {
    HANDLE low_mem_handle;
};

int prism_mem_pressure_init(PrismMemPressureHandle** out_handle) {
    if (!out_handle) {
        return PRISM_MEM_PRESSURE_ERR_INVALID;
    }
    *out_handle = NULL;
    PrismMemPressureHandle* h = (PrismMemPressureHandle*)calloc(1u, sizeof(PrismMemPressureHandle));
    if (!h) {
        return PRISM_MEM_PRESSURE_ERR_NOMEM;
    }
    h->low_mem_handle = CreateMemoryResourceNotification(LowMemoryResourceNotification);
    *out_handle = h;
    return PRISM_MEM_PRESSURE_OK;
}

int prism_mem_pressure_poll(
    PrismMemPressureHandle* handle,
    PrismMemoryPressureSnapshot* out_snapshot
) {
    if (!handle || !out_snapshot) {
        return PRISM_MEM_PRESSURE_ERR_INVALID;
    }
    memset(out_snapshot, 0, sizeof(*out_snapshot));

    MEMORYSTATUSEX ms;
    memset(&ms, 0, sizeof(ms));
    ms.dwLength = sizeof(ms);
    if (GlobalMemoryStatusEx(&ms)) {
        out_snapshot->total_bytes = (uint64_t)ms.ullTotalPhys;
        out_snapshot->available_bytes = (uint64_t)ms.ullAvailPhys;
    }

    BOOL low_mem = FALSE;
    int has_notif = 0;
    if (handle->low_mem_handle != NULL &&
        QueryMemoryResourceNotification(handle->low_mem_handle, &low_mem)) {
        has_notif = 1;
        out_snapshot->low_memory_signaled = (low_mem != FALSE) ? 1u : 0u;
    }

    uint32_t level = (uint32_t)PRISM_MEMORY_PRESSURE_NORMAL;
    if (out_snapshot->low_memory_signaled != 0u || ms.dwMemoryLoad >= 92u ||
        (out_snapshot->total_bytes > 0u &&
         out_snapshot->available_bytes * 100u <= out_snapshot->total_bytes * 5u)) {
        level = (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL;
    } else if (ms.dwMemoryLoad >= 82u ||
               (out_snapshot->total_bytes > 0u &&
                out_snapshot->available_bytes * 100u <= out_snapshot->total_bytes * 15u)) {
        level = (uint32_t)PRISM_MEMORY_PRESSURE_WARNING;
    }
    out_snapshot->level = level;
    snprintf(
        out_snapshot->source_tag,
        sizeof(out_snapshot->source_tag),
        "%s",
        has_notif ? "windows_low_mem_notify" : "windows_global_mem"
    );
    return PRISM_MEM_PRESSURE_OK;
}

void prism_mem_pressure_destroy(PrismMemPressureHandle* handle) {
    if (!handle) {
        return;
    }
    if (handle->low_mem_handle != NULL) {
        CloseHandle(handle->low_mem_handle);
        handle->low_mem_handle = NULL;
    }
    free(handle);
}
