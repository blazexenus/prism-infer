#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <TargetConditionals.h>
#include <dispatch/dispatch.h>
#include <dlfcn.h>
#include <mach/mach.h>
#include <os/proc.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include "prism_mem_pressure.h"

@interface PrismMacMemPressureBox : NSObject {
@public
    _Atomic uint32_t atomicLevel;
    _Atomic uint32_t lowMemSignaled;
    _Atomic uint64_t lastGpuBudgetBytes;
    _Atomic uint32_t lastEffectiveLevel;
    _Atomic uint32_t hasPolledOnce;
}
@property (nonatomic, strong, nullable) dispatch_queue_t queue;
@property (nonatomic, strong, nullable) dispatch_source_t source;
@end

@implementation PrismMacMemPressureBox
- (instancetype)init {
    self = [super init];
    if (self != nil) {
        atomic_init(&atomicLevel, (uint32_t)PRISM_MEMORY_PRESSURE_NORMAL);
        atomic_init(&lowMemSignaled, 0u);
        atomic_init(&lastGpuBudgetBytes, 0u);
        atomic_init(&lastEffectiveLevel, (uint32_t)PRISM_MEMORY_PRESSURE_NORMAL);
        atomic_init(&hasPolledOnce, 0u);
    }
    return self;
}
@end

struct PrismMemPressureHandle {
    void* retained_box;
};

static id<MTLDevice> cached_default_metal_device(void) {
    static dispatch_once_t once_token;
    static id<MTLDevice> cached_device = nil;
    dispatch_once(&once_token, ^{
        cached_device = MTLCreateSystemDefaultDevice();
    });
    return cached_device;
}

static int u64_pct_at_least(uint64_t num, uint64_t den, uint64_t pct) {
    if (den == 0u) {
        return 0;
    }
    if (num >= den) {
        return 1;
    }
    uint64_t q = den / 100u;
    uint64_t r = den % 100u;
    uint64_t thresh = q * pct + (r * pct) / 100u;
    return (num >= thresh) ? 1 : 0;
}

static uint32_t map_dispatch_pressure_flags(unsigned long flags) {
    if ((flags & DISPATCH_MEMORYPRESSURE_CRITICAL) != 0ul) {
        return (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL;
    }
    if ((flags & DISPATCH_MEMORYPRESSURE_WARN) != 0ul) {
        return (uint32_t)PRISM_MEMORY_PRESSURE_WARNING;
    }
    return (uint32_t)PRISM_MEMORY_PRESSURE_NORMAL;
}

static size_t query_proc_available_memory_safe(void) {
#if TARGET_OS_IPHONE
    return os_proc_available_memory();
#else
    typedef size_t (*OsProcAvailFn)(void);
    OsProcAvailFn fn = (OsProcAvailFn)dlsym(RTLD_DEFAULT, "os_proc_available_memory");
    return fn ? fn() : 0u;
#endif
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
    @autoreleasepool {
        PrismMacMemPressureBox* box = [[PrismMacMemPressureBox alloc] init];
        dispatch_queue_t q = dispatch_queue_create("dev.prism-infer.mem_pressure", DISPATCH_QUEUE_SERIAL);
        if (box == nil || q == nil) {
            free(h);
            return PRISM_MEM_PRESSURE_ERR_NOMEM;
        }
        unsigned long mask = DISPATCH_MEMORYPRESSURE_NORMAL |
                             DISPATCH_MEMORYPRESSURE_WARN |
                             DISPATCH_MEMORYPRESSURE_CRITICAL;
        dispatch_source_t src = dispatch_source_create(DISPATCH_SOURCE_TYPE_MEMORYPRESSURE, 0, mask, q);
        if (src == nil) {
            free(h);
            return PRISM_MEM_PRESSURE_ERR_UNSUPPORTED;
        }
        box.queue = q;
        box.source = src;
        __weak PrismMacMemPressureBox* weak_box = box;
        dispatch_source_set_event_handler(src, ^{
            PrismMacMemPressureBox* strong_box = weak_box;
            if (strong_box == nil) return;
            unsigned long data = dispatch_source_get_data(src);
            uint32_t lvl = map_dispatch_pressure_flags(data);
            atomic_store_explicit(&strong_box->atomicLevel, lvl, memory_order_release);
            atomic_store_explicit(
                &strong_box->lowMemSignaled,
                (lvl == (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL) ? 1u : 0u,
                memory_order_release);
        });
        dispatch_activate(src);
        h->retained_box = (void*)CFBridgingRetain(box);
    }
    *out_handle = h;
    return PRISM_MEM_PRESSURE_OK;
}

int prism_mem_pressure_poll(
    PrismMemPressureHandle* handle,
    PrismMemoryPressureSnapshot* out_snapshot
) {
    if (!handle || !handle->retained_box || !out_snapshot) {
        return PRISM_MEM_PRESSURE_ERR_INVALID;
    }
    memset(out_snapshot, 0, sizeof(*out_snapshot));
    @autoreleasepool {
        PrismMacMemPressureBox* box = (__bridge PrismMacMemPressureBox*)handle->retained_box;
        uint32_t lvl = atomic_load_explicit(&box->atomicLevel, memory_order_acquire);
        uint32_t sig = atomic_load_explicit(&box->lowMemSignaled, memory_order_acquire);
        if (box.source != nil) {
            unsigned long cur_data = dispatch_source_get_data(box.source);
            if (cur_data != 0ul) {
                uint32_t cur_lvl = map_dispatch_pressure_flags(cur_data);
                if (cur_lvl > lvl) lvl = cur_lvl;
                if (cur_lvl == (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL) sig = 1u;
            }
        }

        uint64_t total_bytes = 0u;
        size_t len = sizeof(total_bytes);
        if (sysctlbyname("hw.memsize", &total_bytes, &len, NULL, 0) != 0) {
            total_bytes = 0u;
        }

        uint64_t avail_bytes = (uint64_t)query_proc_available_memory_safe();
        mach_port_t host = mach_host_self();
        vm_size_t page_size = 0;
        vm_statistics64_data_t vm_stat;
        mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
        if (host_page_size(host, &page_size) == KERN_SUCCESS &&
            host_statistics64(host, HOST_VM_INFO64, (host_info64_t)&vm_stat, &count) == KERN_SUCCESS) {
            uint64_t free_like = ((uint64_t)vm_stat.free_count +
                                  (uint64_t)vm_stat.inactive_count +
                                  (uint64_t)vm_stat.purgeable_count) * (uint64_t)page_size;
            if (avail_bytes == 0u || (total_bytes > 0u && free_like < avail_bytes)) {
                avail_bytes = free_like;
            }
        }
        mach_port_deallocate(mach_task_self(), host);

        if (total_bytes > 0u && avail_bytes > total_bytes) {
            avail_bytes = total_bytes;
        }
        if (total_bytes > 0u) {
            if (avail_bytes * 100u <= total_bytes * 4u && lvl < (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL) {
                lvl = (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL;
                sig = 1u;
            } else if (avail_bytes * 100u <= total_bytes * 12u && lvl < (uint32_t)PRISM_MEMORY_PRESSURE_WARNING) {
                lvl = (uint32_t)PRISM_MEMORY_PRESSURE_WARNING;
            }
        }

        uint64_t gpu_budget = 0u;
        uint64_t gpu_usage = 0u;
        uint32_t budget_changed = 0u;
        id<MTLDevice> mtl_dev = cached_default_metal_device();
        if (mtl_dev != nil) {
            gpu_budget = (uint64_t)[mtl_dev recommendedMaxWorkingSetSize];
            if (@available(macOS 10.13, *)) {
                gpu_usage = (uint64_t)[mtl_dev currentAllocatedSize];
            }
            if (gpu_budget > 0u) {
                if (u64_pct_at_least(gpu_usage, gpu_budget, PRISM_MEM_PRESSURE_GPU_CRIT_PCT)) {
                    if (lvl < (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL) {
                        lvl = (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL;
                    }
                    sig = 1u;
                } else if (u64_pct_at_least(gpu_usage, gpu_budget, PRISM_MEM_PRESSURE_GPU_WARN_PCT)) {
                    if (lvl < (uint32_t)PRISM_MEMORY_PRESSURE_WARNING) {
                        lvl = (uint32_t)PRISM_MEMORY_PRESSURE_WARNING;
                    }
                }
            }
            uint32_t prev_polled = atomic_exchange_explicit(&box->hasPolledOnce, 1u, memory_order_acq_rel);
            uint64_t prev_budget = atomic_exchange_explicit(&box->lastGpuBudgetBytes, gpu_budget, memory_order_acq_rel);
            uint32_t prev_lvl = atomic_exchange_explicit(&box->lastEffectiveLevel, lvl, memory_order_acq_rel);
            if (prev_polled == 0u) {
                budget_changed = (lvl != (uint32_t)PRISM_MEMORY_PRESSURE_NORMAL && gpu_budget > 0u) ? 1u : 0u;
            } else if (gpu_budget != prev_budget || lvl != prev_lvl) {
                budget_changed = 1u;
            }
        }

        out_snapshot->level = lvl;
        out_snapshot->low_memory_signaled = sig;
        out_snapshot->available_bytes = avail_bytes;
        out_snapshot->total_bytes = total_bytes;
        out_snapshot->gpu_budget_bytes = gpu_budget;
        out_snapshot->gpu_current_usage_bytes = gpu_usage;
        out_snapshot->budget_changed = budget_changed;
        out_snapshot->reserved = 0u;
        snprintf(
            out_snapshot->source_tag,
            sizeof(out_snapshot->source_tag),
            "%s",
            (mtl_dev != nil) ? "macos_dispatch_metal" : "macos_dispatch_pressure"
        );
    }
    return PRISM_MEM_PRESSURE_OK;
}

void prism_mem_pressure_destroy(PrismMemPressureHandle* handle) {
    if (!handle) return;
    @autoreleasepool {
        if (handle->retained_box != NULL) {
            PrismMacMemPressureBox* box =
                (PrismMacMemPressureBox*)CFBridgingRelease(handle->retained_box);
            if (box.source != nil) {
                dispatch_source_cancel(box.source);
                box.source = nil;
            }
            box.queue = nil;
            handle->retained_box = NULL;
        }
    }
    free(handle);
}
