#ifndef PRISM_MEM_PRESSURE_H
#define PRISM_MEM_PRESSURE_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_MEM_PRESSURE_OK 0
#define PRISM_MEM_PRESSURE_ERR_INVALID (-1)
#define PRISM_MEM_PRESSURE_ERR_UNSUPPORTED (-2)
#define PRISM_MEM_PRESSURE_ERR_NOMEM (-3)

#define PRISM_MEM_PRESSURE_GPU_WARN_PCT 80u
#define PRISM_MEM_PRESSURE_GPU_CRIT_PCT 90u

typedef enum PrismMemoryPressureLevel {
    PRISM_MEMORY_PRESSURE_NORMAL = 0,
    PRISM_MEMORY_PRESSURE_WARNING = 1,
    PRISM_MEMORY_PRESSURE_CRITICAL = 2
} PrismMemoryPressureLevel;

typedef struct PrismMemoryPressureSnapshot {
    uint32_t level;
    uint32_t low_memory_signaled;
    uint64_t available_bytes;
    uint64_t total_bytes;
    float psi_some_avg10;
    float psi_full_avg10;
    char source_tag[32];
    uint64_t gpu_budget_bytes;
    uint64_t gpu_current_usage_bytes;
    uint32_t budget_changed;
    uint32_t reserved;
} PrismMemoryPressureSnapshot;

typedef struct PrismMemPressureHandle PrismMemPressureHandle;

int prism_mem_pressure_init(PrismMemPressureHandle** out_handle);
int prism_mem_pressure_poll(
    PrismMemPressureHandle* handle,
    PrismMemoryPressureSnapshot* out_snapshot
);
void prism_mem_pressure_destroy(PrismMemPressureHandle* handle);

#ifdef __cplusplus
}
#endif

#endif /* PRISM_MEM_PRESSURE_H */
