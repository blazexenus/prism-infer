#import <CoreFoundation/CoreFoundation.h>
#import <Foundation/Foundation.h>
#import <IOKit/IOKitLib.h>
#import <IOKit/storage/IOMedia.h>
#import <IOKit/storage/IOStorageDeviceCharacteristics.h>
#import <IOKit/storage/IOStorageProtocolCharacteristics.h>
#import <Metal/Metal.h>

#include <dispatch/dispatch.h>
#include <errno.h>
#include <fcntl.h>
#include <libgen.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mount.h>
#include <sys/param.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include "prism_async_storage.h"
#include "prism_io_cancel_table.h"

@interface PrismMacOpenFile : NSObject
@property (nonatomic, assign) int fd;
@property (nonatomic, assign) uint64_t fileSize;
@property (nonatomic, strong, nullable) id ioHandle;
@end

@implementation PrismMacOpenFile
- (void)dealloc {
    if (_fd >= 0) {
        close(_fd);
        _fd = -1;
    }
}
@end

@interface PrismMacArena : NSObject
@property (nonatomic, assign) uint64_t handle;
@property (nonatomic, assign) uintptr_t baseAddr;
@property (nonatomic, assign) size_t byteLen;
@property (nonatomic, strong, nullable) id<MTLBuffer> mtlBuf;
@end

@implementation PrismMacArena
@end

static pthread_mutex_t g_mac_state_mutex = PTHREAD_MUTEX_INITIALIZER;
static NSMutableDictionary<NSNumber*, PrismMacOpenFile*>* g_open_files = nil;
static NSMutableArray<PrismMacArena*>* g_arenas = nil;
static uint64_t g_next_file_handle = 1;
static uint64_t g_next_arena_handle = 1;

static PrismIoCancelTable g_mac_cancel_table = PRISM_IO_CANCEL_TABLE_INIT;

static pthread_once_t g_mtl_io_once = PTHREAD_ONCE_INIT;
static id<MTLDevice> g_mtl_io_device = nil;
static id g_mtl_io_queue_high = nil;
static id g_mtl_io_queue_normal = nil;
static id g_mtl_io_queue_low = nil;

#define PRISM_MAC_CQ_OVERFLOW_CAP 1024u

static pthread_mutex_t g_cq_mutex = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_cq_cond = PTHREAD_COND_INITIALIZER;
static PrismDirectReadCompletion* g_cq_ring = NULL;
static uint32_t g_cq_cap = 0;
static uint32_t g_cq_head = 0;
static uint32_t g_cq_count = 0;
static uint32_t g_cq_inflight_reserved = 0;
static PrismDirectReadCompletion g_cq_overflow[PRISM_MAC_CQ_OVERFLOW_CAP];
static uint32_t g_cq_overflow_head = 0;
static uint32_t g_cq_overflow_count = 0;

static void init_metal_io_once(void) {
    @autoreleasepool {
        g_mtl_io_device = MTLCreateSystemDefaultDevice();
        if (g_mtl_io_device == nil) {
            return;
        }
        if (@available(macOS 13.0, *)) {
            MTLIOCommandQueueDescriptor* high_desc = [[MTLIOCommandQueueDescriptor alloc] init];
            high_desc.type = MTLIOCommandQueueTypeConcurrent;
            high_desc.priority = MTLIOPriorityHigh;
            high_desc.maxCommandsInFlight = 64;
            NSError* high_err = nil;
            id<MTLIOCommandQueue> high_q =
                [g_mtl_io_device newIOCommandQueueWithDescriptor:high_desc error:&high_err];
            if (high_q != nil && high_err == nil) {
                g_mtl_io_queue_high = high_q;
            }

            MTLIOCommandQueueDescriptor* norm_desc = [[MTLIOCommandQueueDescriptor alloc] init];
            norm_desc.type = MTLIOCommandQueueTypeConcurrent;
            norm_desc.priority = MTLIOPriorityNormal;
            norm_desc.maxCommandsInFlight = 64;
            NSError* norm_err = nil;
            id<MTLIOCommandQueue> norm_q =
                [g_mtl_io_device newIOCommandQueueWithDescriptor:norm_desc error:&norm_err];
            if (norm_q != nil && norm_err == nil) {
                g_mtl_io_queue_normal = norm_q;
            }

            MTLIOCommandQueueDescriptor* low_desc = [[MTLIOCommandQueueDescriptor alloc] init];
            low_desc.type = MTLIOCommandQueueTypeConcurrent;
            low_desc.priority = MTLIOPriorityLow;
            low_desc.maxCommandsInFlight = 32;
            NSError* low_err = nil;
            id<MTLIOCommandQueue> low_q =
                [g_mtl_io_device newIOCommandQueueWithDescriptor:low_desc error:&low_err];
            if (low_q != nil && low_err == nil) {
                g_mtl_io_queue_low = low_q;
            }
        }
    }
}

static id select_metal_io_queue(uint32_t priority) {
    if (priority == PRISM_IO_PRIO_READ_AHEAD && g_mtl_io_queue_low != nil) {
        return g_mtl_io_queue_low;
    }
    if (priority == PRISM_IO_PRIO_STREAMED && g_mtl_io_queue_normal != nil) {
        return g_mtl_io_queue_normal;
    }
    if (g_mtl_io_queue_high != nil) {
        return g_mtl_io_queue_high;
    }
    if (g_mtl_io_queue_normal != nil) {
        return g_mtl_io_queue_normal;
    }
    return g_mtl_io_queue_low;
}

static dispatch_queue_t select_gcd_io_queue(uint32_t priority) {
    if (priority == PRISM_IO_PRIO_DUE_PARKED) {
        return dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0);
    }
    if (priority == PRISM_IO_PRIO_STREAMED) {
        return dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);
    }
    return dispatch_get_global_queue(QOS_CLASS_UTILITY, 0);
}

static void ensure_mac_tables_locked(void) {
    if (g_open_files == nil) {
        g_open_files = [[NSMutableDictionary alloc] init];
    }
    if (g_arenas == nil) {
        g_arenas = [[NSMutableArray alloc] init];
    }
}

static int ensure_mac_cq_capacity_locked(uint32_t min_cap) {
    if (min_cap <= g_cq_cap) {
        return PRISM_STORAGE_OK;
    }
    uint32_t new_cap = (g_cq_cap == 0u) ? 256u : g_cq_cap;
    while (new_cap < min_cap) {
        if (new_cap > (UINT32_MAX / 2u)) {
            new_cap = min_cap;
            break;
        }
        new_cap *= 2u;
    }
    PrismDirectReadCompletion* new_ring =
        (PrismDirectReadCompletion*)calloc(new_cap, sizeof(PrismDirectReadCompletion));
    if (new_ring == NULL && new_cap > min_cap) {
        new_cap = min_cap;
        new_ring =
            (PrismDirectReadCompletion*)calloc(new_cap, sizeof(PrismDirectReadCompletion));
    }
    if (new_ring == NULL) {
        return PRISM_STORAGE_ERR_NOMEM;
    }
    for (uint32_t i = 0; i < g_cq_count; ++i) {
        uint32_t idx = (g_cq_head + i) % g_cq_cap;
        new_ring[i] = g_cq_ring[idx];
    }
    free(g_cq_ring);
    g_cq_ring = new_ring;
    g_cq_cap = new_cap;
    g_cq_head = 0u;
    return PRISM_STORAGE_OK;
}

static int reserve_mac_cq_slots(uint32_t count) {
    pthread_mutex_lock(&g_cq_mutex);
    uint64_t needed64 =
        (uint64_t)g_cq_count + (uint64_t)g_cq_inflight_reserved + (uint64_t)count;
    if (needed64 > (uint64_t)UINT32_MAX ||
        ensure_mac_cq_capacity_locked((uint32_t)needed64) != PRISM_STORAGE_OK) {
        pthread_mutex_unlock(&g_cq_mutex);
        return PRISM_STORAGE_ERR_NOMEM;
    }
    g_cq_inflight_reserved += count;
    pthread_mutex_unlock(&g_cq_mutex);
    return PRISM_STORAGE_OK;
}

static int push_completion(uint64_t user_tag, uint64_t bytes_read, int32_t status) {
    pthread_mutex_lock(&g_cq_mutex);
    if (g_cq_inflight_reserved > 0u) {
        g_cq_inflight_reserved -= 1u;
    }
    if (g_cq_count == g_cq_cap) {
        uint32_t try_cap = (g_cq_cap == 0u)
            ? 256u
            : ((g_cq_cap <= (UINT32_MAX / 2u)) ? (g_cq_cap * 2u) : (g_cq_cap + 1u));
        if (ensure_mac_cq_capacity_locked(try_cap) != PRISM_STORAGE_OK) {
            (void)ensure_mac_cq_capacity_locked(g_cq_cap + 1u);
        }
    }
    int rc = PRISM_STORAGE_OK;
    if (g_cq_count < g_cq_cap) {
        uint32_t tail = (g_cq_head + g_cq_count) % g_cq_cap;
        g_cq_ring[tail].user_tag = user_tag;
        g_cq_ring[tail].bytes_read = bytes_read;
        g_cq_ring[tail].status = status;
        g_cq_ring[tail].reserved = 0u;
        g_cq_count += 1u;
    } else if (g_cq_overflow_count < PRISM_MAC_CQ_OVERFLOW_CAP) {
        uint32_t otail = (g_cq_overflow_head + g_cq_overflow_count) % PRISM_MAC_CQ_OVERFLOW_CAP;
        g_cq_overflow[otail].user_tag = user_tag;
        g_cq_overflow[otail].bytes_read = bytes_read;
        g_cq_overflow[otail].status = status;
        g_cq_overflow[otail].reserved = 0u;
        g_cq_overflow_count += 1u;
    } else {
        rc = PRISM_STORAGE_ERR_NOMEM;
    }
    pthread_cond_broadcast(&g_cq_cond);
    pthread_mutex_unlock(&g_cq_mutex);
    return rc;
}

static void mac_emit_completion(uint64_t user_tag, uint64_t bytes_read, int32_t status, void* ctx) {
    (void)ctx;
    push_completion(user_tag, bytes_read, status);
}

static int is_aligned_storage_ptr(const void* ptr) {
    return (((uintptr_t)ptr) % (uintptr_t)PRISM_STORAGE_ALIGN_BYTES) == 0;
}

static int is_aligned_storage_u64(uint64_t val) {
    return (val % (uint64_t)PRISM_STORAGE_ALIGN_BYTES) == 0;
}

static PrismMacArena* find_arena_for_slice_locked(const void* dst_ptr, uint64_t byte_len) {
    uintptr_t start = (uintptr_t)dst_ptr;
    if (byte_len > (uint64_t)(UINTPTR_MAX - start)) {
        return nil;
    }
    uintptr_t end = start + (uintptr_t)byte_len;
    for (PrismMacArena* arena in g_arenas) {
        uintptr_t a_start = arena.baseAddr;
        uintptr_t a_end = a_start + (uintptr_t)arena.byteLen;
        if (start >= a_start && end <= a_end && arena.mtlBuf != nil) {
            return arena;
        }
    }
    return nil;
}

static int mac_open_direct(const char* path_utf8, uint64_t* out_file_handle) {
    if (path_utf8 == NULL || out_file_handle == NULL || path_utf8[0] == '\0') {
        return PRISM_STORAGE_ERR_INVALID;
    }
    *out_file_handle = 0;

    int fd = open(path_utf8, O_RDONLY);
    if (fd < 0) {
        return (errno == ENOENT) ? PRISM_STORAGE_ERR_NOT_FOUND : PRISM_STORAGE_ERR_IO;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return PRISM_STORAGE_ERR_INVALID;
    }

    if (fcntl(fd, F_NOCACHE, 1) != 0) {
        if (errno != ENOTTY && errno != ENOTSUP) {
            close(fd);
            return PRISM_STORAGE_ERR_IO;
        }
    }

    pthread_once(&g_mtl_io_once, init_metal_io_once);

    id io_handle = nil;
    @autoreleasepool {
        if (@available(macOS 14.0, *)) {
            if (g_mtl_io_device != nil && g_mtl_io_queue_high != nil) {
                NSString* ns_path = [NSString stringWithUTF8String:path_utf8];
                if (ns_path != nil) {
                    NSURL* url = [NSURL fileURLWithPath:ns_path];
                    NSError* err = nil;
                    id<MTLIOFileHandle> h =
                        [g_mtl_io_device newIOFileHandleWithURL:url error:&err];
                    if (h != nil && err == nil) {
                        io_handle = h;
                    }
                }
            }
        }
    }

    PrismMacOpenFile* entry = [[PrismMacOpenFile alloc] init];
    entry.fd = fd;
    entry.fileSize = (st.st_size > 0) ? (uint64_t)st.st_size : 0;
    entry.ioHandle = io_handle;

    pthread_mutex_lock(&g_mac_state_mutex);
    ensure_mac_tables_locked();
    uint64_t handle = g_next_file_handle++;
    g_open_files[@(handle)] = entry;
    pthread_mutex_unlock(&g_mac_state_mutex);

    *out_file_handle = handle;
    return PRISM_STORAGE_OK;
}

static int mac_register_pinned_arena(
    void* base_ptr,
    size_t byte_len,
    uint64_t* out_arena_handle
) {
    if (out_arena_handle == NULL) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    if (base_ptr == NULL && byte_len == 0) {
        uint64_t target = *out_arena_handle;
        if (target == 0) {
            return PRISM_STORAGE_ERR_INVALID;
        }
        pthread_mutex_lock(&g_mac_state_mutex);
        if (g_arenas != nil) {
            for (NSUInteger i = 0; i < g_arenas.count; ++i) {
                if (g_arenas[i].handle == target) {
                    [g_arenas removeObjectAtIndex:i];
                    break;
                }
            }
        }
        pthread_mutex_unlock(&g_mac_state_mutex);
        *out_arena_handle = 0;
        return PRISM_STORAGE_OK;
    }
    if (base_ptr == NULL || byte_len == 0) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    if (!is_aligned_storage_ptr(base_ptr) || !is_aligned_storage_u64((uint64_t)byte_len)) {
        return PRISM_STORAGE_ERR_UNALIGNED;
    }

    pthread_once(&g_mtl_io_once, init_metal_io_once);

    id<MTLBuffer> mtl_buf = nil;
    @autoreleasepool {
        if (g_mtl_io_device != nil) {
            mtl_buf = [g_mtl_io_device
                newBufferWithBytesNoCopy:base_ptr
                                  length:(NSUInteger)byte_len
                                 options:MTLResourceStorageModeShared
                             deallocator:nil];
        }
    }

    PrismMacArena* arena = [[PrismMacArena alloc] init];
    arena.baseAddr = (uintptr_t)base_ptr;
    arena.byteLen = byte_len;
    arena.mtlBuf = mtl_buf;

    pthread_mutex_lock(&g_mac_state_mutex);
    ensure_mac_tables_locked();
    uint64_t handle = g_next_arena_handle++;
    arena.handle = handle;
    [g_arenas addObject:arena];
    pthread_mutex_unlock(&g_mac_state_mutex);

    *out_arena_handle = handle;
    return PRISM_STORAGE_OK;
}

static int mac_submit_batch_read(const PrismDirectReadReq* reqs, uint32_t count) {
    if (reqs == NULL && count > 0) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    if (count == 0) {
        return PRISM_STORAGE_OK;
    }

    for (uint32_t i = 0; i < count; ++i) {
        if (reqs[i].dst_ptr == NULL || reqs[i].byte_len == 0 ||
            reqs[i].priority > PRISM_IO_PRIO_READ_AHEAD) {
            return PRISM_STORAGE_ERR_INVALID;
        }
        if (!is_aligned_storage_ptr(reqs[i].dst_ptr) ||
            !is_aligned_storage_u64(reqs[i].file_offset) ||
            !is_aligned_storage_u64(reqs[i].byte_len)) {
            return PRISM_STORAGE_ERR_UNALIGNED;
        }
    }

    NSMutableArray<PrismMacOpenFile*>* resolved_files =
        [NSMutableArray arrayWithCapacity:(NSUInteger)count];
    NSMutableArray<id>* resolved_arenas = [NSMutableArray arrayWithCapacity:(NSUInteger)count];

    pthread_mutex_lock(&g_mac_state_mutex);
    ensure_mac_tables_locked();
    for (uint32_t i = 0; i < count; ++i) {
        PrismMacOpenFile* entry = g_open_files[@(reqs[i].file_handle)];
        if (entry == nil) {
            pthread_mutex_unlock(&g_mac_state_mutex);
            return PRISM_STORAGE_ERR_INVALID;
        }
        [resolved_files addObject:entry];
        PrismMacArena* arena = find_arena_for_slice_locked(reqs[i].dst_ptr, reqs[i].byte_len);
        [resolved_arenas addObject:(arena != nil) ? (id)arena : (id)[NSNull null]];
    }
    pthread_mutex_unlock(&g_mac_state_mutex);

    if (reserve_mac_cq_slots(count) != PRISM_STORAGE_OK) {
        return PRISM_STORAGE_ERR_NOMEM;
    }

    for (uint32_t tier = PRISM_IO_PRIO_DUE_PARKED; tier <= PRISM_IO_PRIO_READ_AHEAD; ++tier) {
        for (uint32_t i = 0; i < count; ++i) {
            if (reqs[i].priority != tier) {
                continue;
            }
            PrismMacOpenFile* entry = resolved_files[i];
            id arena_obj = resolved_arenas[i];
            PrismMacArena* arena = (arena_obj != [NSNull null]) ? (PrismMacArena*)arena_obj : nil;

            uint64_t offset = reqs[i].file_offset;
            uint64_t byte_len = reqs[i].byte_len;
            void* dst_ptr = reqs[i].dst_ptr;
            uint64_t user_tag = reqs[i].user_tag;
            id selected_mtl_q = select_metal_io_queue(tier);

            int can_use_metal_io = 0;
            if (@available(macOS 14.0, *)) {
                if (selected_mtl_q != nil && entry.ioHandle != nil && offset < entry.fileSize &&
                    byte_len <= (entry.fileSize - offset)) {
                    can_use_metal_io = 1;
                }
            }

            if (can_use_metal_io) {
                if (@available(macOS 14.0, *)) {
                    @autoreleasepool {
                        id<MTLIOCommandQueue> queue = (id<MTLIOCommandQueue>)selected_mtl_q;
                        id<MTLIOFileHandle> io_handle = (id<MTLIOFileHandle>)entry.ioHandle;
                        id<MTLIOCommandBuffer> cmd_buf = [queue commandBuffer];
                        if (cmd_buf != nil) {
                            if (arena != nil && arena.mtlBuf != nil) {
                                NSUInteger buf_off =
                                    (NSUInteger)((uintptr_t)dst_ptr - arena.baseAddr);
                                [cmd_buf loadBuffer:arena.mtlBuf
                                             offset:buf_off
                                               size:(NSUInteger)byte_len
                                       sourceHandle:io_handle
                                 sourceHandleOffset:(NSUInteger)offset];
                            } else {
                                [cmd_buf loadBytes:dst_ptr
                                              size:(NSUInteger)byte_len
                                      sourceHandle:io_handle
                                sourceHandleOffset:(NSUInteger)offset];
                            }
                            dispatch_queue_t fallback_q = select_gcd_io_queue(tier);
                            PrismIoCancelEntry* req =
                                prism_io_cancel_register(&g_mac_cancel_table, user_tag, 1u, NULL);
                            if (req == NULL) {
                                push_completion(user_tag, 0u, PRISM_STORAGE_ERR_NOMEM);
                                continue;
                            }
                            if (prism_io_cancel_is_requested(req)) {
                                prism_io_cancel_finish(
                                    &g_mac_cancel_table, req, 0u, PRISM_STORAGE_ERR_CANCELLED,
                                    mac_emit_completion, NULL);
                                prism_io_cancel_release(req);
                                continue;
                            }
                            [cmd_buf addCompletedHandler:^(id<MTLIOCommandBuffer> completed) {
                                if (prism_io_cancel_is_requested(req)) {
                                    prism_io_cancel_finish(
                                        &g_mac_cancel_table, req, 0u, PRISM_STORAGE_ERR_CANCELLED,
                                        mac_emit_completion, NULL);
                                    prism_io_cancel_release(req);
                                    return;
                                }
                                if (completed.status == MTLIOStatusComplete) {
                                    prism_io_cancel_finish(
                                        &g_mac_cancel_table, req, byte_len, PRISM_STORAGE_OK,
                                        mac_emit_completion, NULL);
                                    prism_io_cancel_release(req);
                                } else {
                                    if (!prism_io_cancel_transition_to_worker(
                                            &g_mac_cancel_table, req)) {
                                        prism_io_cancel_finish(
                                            &g_mac_cancel_table, req, 0u,
                                            PRISM_STORAGE_ERR_CANCELLED,
                                            mac_emit_completion, NULL);
                                        prism_io_cancel_release(req);
                                        return;
                                    }
                                    dispatch_async(fallback_q, ^{
                                        if (!prism_io_cancel_try_start(req)) {
                                            prism_io_cancel_finish(
                                                &g_mac_cancel_table, req, 0u,
                                                PRISM_STORAGE_ERR_CANCELLED,
                                                mac_emit_completion, NULL);
                                            prism_io_cancel_release(req);
                                            return;
                                        }
                                        uint64_t actual = 0;
                                        int rc = prism_io_pread_exact_cancellable(
                                            entry.fd, dst_ptr, byte_len, offset, req, &actual);
                                        prism_io_cancel_finish(
                                            &g_mac_cancel_table, req, actual, rc,
                                            mac_emit_completion, NULL);
                                        prism_io_cancel_release(req);
                                    });
                                }
                            }];
                            [cmd_buf commit];
                            continue;
                        }
                    }
                }
            }

            dispatch_queue_t q = select_gcd_io_queue(tier);
            PrismIoCancelEntry* req =
                prism_io_cancel_register(&g_mac_cancel_table, user_tag, 0u, NULL);
            if (req == NULL) {
                push_completion(user_tag, 0u, PRISM_STORAGE_ERR_NOMEM);
                continue;
            }
            dispatch_async(q, ^{
                if (!prism_io_cancel_try_start(req)) {
                    prism_io_cancel_finish(
                        &g_mac_cancel_table, req, 0u, PRISM_STORAGE_ERR_CANCELLED,
                        mac_emit_completion, NULL);
                    prism_io_cancel_release(req);
                    return;
                }
                uint64_t actual = 0;
                int rc = prism_io_pread_exact_cancellable(
                    entry.fd, dst_ptr, byte_len, offset, req, &actual);
                prism_io_cancel_finish(
                    &g_mac_cancel_table, req, actual, rc, mac_emit_completion, NULL);
                prism_io_cancel_release(req);
            });
        }
    }

    return PRISM_STORAGE_OK;
}

static int mac_poll_completions(
    PrismDirectReadCompletion* out_completions,
    uint32_t max_count,
    uint32_t min_wait,
    uint32_t timeout_ms,
    uint32_t* out_completed_count
) {
    if (out_completions == NULL || max_count == 0 || out_completed_count == NULL) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    *out_completed_count = 0;

    uint32_t target_wait = (min_wait > max_count) ? max_count : min_wait;
    struct timespec mono_deadline;
    clock_gettime(CLOCK_MONOTONIC, &mono_deadline);
    mono_deadline.tv_sec += (time_t)(timeout_ms / 1000u);
    long add_ns = (long)(timeout_ms % 1000u) * 1000000L;
    mono_deadline.tv_nsec += add_ns;
    if (mono_deadline.tv_nsec >= 1000000000L) {
        mono_deadline.tv_sec += 1;
        mono_deadline.tv_nsec -= 1000000000L;
    }

    pthread_mutex_lock(&g_cq_mutex);
    while ((g_cq_count + g_cq_overflow_count) < target_wait) {
        if (timeout_ms == 0) {
            break;
        }
        struct timespec mono_now;
        clock_gettime(CLOCK_MONOTONIC, &mono_now);
        int64_t rem_sec = (int64_t)mono_deadline.tv_sec - (int64_t)mono_now.tv_sec;
        int64_t rem_nsec = (int64_t)mono_deadline.tv_nsec - (int64_t)mono_now.tv_nsec;
        if (rem_nsec < 0) {
            rem_sec -= 1;
            rem_nsec += 1000000000LL;
        }
        if (rem_sec < 0 || (rem_sec == 0 && rem_nsec <= 0)) {
            break;
        }
        struct timespec rel_ts;
        rel_ts.tv_sec = (time_t)rem_sec;
        rel_ts.tv_nsec = (long)rem_nsec;
        int wait_rc = pthread_cond_timedwait_relative_np(&g_cq_cond, &g_cq_mutex, &rel_ts);
        if (wait_rc == ETIMEDOUT) {
            break;
        }
    }

    uint32_t drain = (g_cq_count < max_count) ? g_cq_count : max_count;
    for (uint32_t i = 0; i < drain; ++i) {
        uint32_t idx = (g_cq_head + i) % g_cq_cap;
        out_completions[i] = g_cq_ring[idx];
    }
    if (drain > 0) {
        g_cq_head = (g_cq_head + drain) % g_cq_cap;
        g_cq_count -= drain;
    }
    uint32_t rem_cap = max_count - drain;
    uint32_t od = (g_cq_overflow_count < rem_cap) ? g_cq_overflow_count : rem_cap;
    for (uint32_t i = 0; i < od; ++i) {
        uint32_t idx = (g_cq_overflow_head + i) % PRISM_MAC_CQ_OVERFLOW_CAP;
        out_completions[drain + i] = g_cq_overflow[idx];
    }
    if (od > 0) {
        g_cq_overflow_head = (g_cq_overflow_head + od) % PRISM_MAC_CQ_OVERFLOW_CAP;
        g_cq_overflow_count -= od;
        drain += od;
    }
    pthread_mutex_unlock(&g_cq_mutex);

    *out_completed_count = drain;
    return PRISM_STORAGE_OK;
}

static int mac_close_direct(uint64_t file_handle) {
    if (file_handle == 0) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    pthread_mutex_lock(&g_mac_state_mutex);
    if (g_open_files == nil) {
        pthread_mutex_unlock(&g_mac_state_mutex);
        return PRISM_STORAGE_ERR_NOT_FOUND;
    }
    NSNumber* key = @(file_handle);
    PrismMacOpenFile* entry = g_open_files[key];
    if (entry == nil) {
        pthread_mutex_unlock(&g_mac_state_mutex);
        return PRISM_STORAGE_ERR_NOT_FOUND;
    }
    [g_open_files removeObjectForKey:key];
    pthread_mutex_unlock(&g_mac_state_mutex);
    return PRISM_STORAGE_OK;
}

static int cfstring_equals_cstr(CFTypeRef val, const char* expected) {
    if (val == NULL || CFGetTypeID(val) != CFStringGetTypeID()) {
        return 0;
    }
    char buf[128];
    if (!CFStringGetCString((CFStringRef)val, buf, sizeof(buf), kCFStringEncodingUTF8)) {
        return 0;
    }
    return strcmp(buf, expected) == 0;
}

static void inspect_iokit_storage_service(
    const char* bsd_name,
    int* out_rotational,
    int* out_solid_state,
    int* out_nvme_bus,
    int* out_sata_or_usb,
    uint32_t* out_sector_size
) {
    if (bsd_name == NULL || bsd_name[0] == '\0') {
        return;
    }
    CFMutableDictionaryRef matching = IOBSDNameMatching(MACH_PORT_NULL, 0, bsd_name);
    if (matching == NULL) {
        return;
    }
    io_service_t root = IOServiceGetMatchingService(MACH_PORT_NULL, matching);
    if (root == IO_OBJECT_NULL) {
        return;
    }

    io_object_t queue[64];
    int q_head = 0;
    int q_tail = 0;
    queue[q_tail++] = root;

    while (q_head < q_tail) {
        io_object_t node = queue[q_head++];

        CFStringRef cls = IOObjectCopyClass(node);
        if (cls != NULL) {
            char cls_buf[128];
            if (CFStringGetCString(cls, cls_buf, sizeof(cls_buf), kCFStringEncodingUTF8)) {
                if (strstr(cls_buf, "NVMe") != NULL || strstr(cls_buf, "ANS") != NULL) {
                    *out_nvme_bus = 1;
                }
            }
            CFRelease(cls);
        }
        if (IOObjectConformsTo(node, "IONVMeController") ||
            IOObjectConformsTo(node, "IONVMeBlockStorageDevice")) {
            *out_nvme_bus = 1;
        }

        if (out_sector_size != NULL && *out_sector_size == 0u) {
            CFTypeRef blk_prop = IORegistryEntryCreateCFProperty(
                node, CFSTR(kIOMediaPreferredBlockSizeKey), kCFAllocatorDefault, 0);
            if (blk_prop != NULL) {
                if (CFGetTypeID(blk_prop) == CFNumberGetTypeID()) {
                    int64_t blk_val = 0;
                    if (CFNumberGetValue((CFNumberRef)blk_prop, kCFNumberSInt64Type, &blk_val) &&
                        blk_val >= 512 && blk_val <= 65536) {
                        *out_sector_size = (uint32_t)blk_val;
                    }
                }
                CFRelease(blk_prop);
            }
        }

        CFTypeRef dev_chars = IORegistryEntryCreateCFProperty(
            node, CFSTR(kIOPropertyDeviceCharacteristicsKey), kCFAllocatorDefault, 0);
        if (dev_chars != NULL) {
            if (CFGetTypeID(dev_chars) == CFDictionaryGetTypeID()) {
                CFTypeRef medium = CFDictionaryGetValue(
                    (CFDictionaryRef)dev_chars, CFSTR(kIOPropertyMediumTypeKey));
                if (cfstring_equals_cstr(medium, kIOPropertyMediumTypeRotationalKey)) {
                    *out_rotational = 1;
                } else if (cfstring_equals_cstr(medium, kIOPropertyMediumTypeSolidStateKey)) {
                    *out_solid_state = 1;
                }
            }
            CFRelease(dev_chars);
        }

        CFTypeRef proto_chars = IORegistryEntryCreateCFProperty(
            node, CFSTR(kIOPropertyProtocolCharacteristicsKey), kCFAllocatorDefault, 0);
        if (proto_chars != NULL) {
            if (CFGetTypeID(proto_chars) == CFDictionaryGetTypeID()) {
                CFTypeRef bus = CFDictionaryGetValue(
                    (CFDictionaryRef)proto_chars,
                    CFSTR(kIOPropertyPhysicalInterconnectTypeKey));
                if (cfstring_equals_cstr(bus, kIOPropertyPhysicalInterconnectTypePCIExpress) ||
                    cfstring_equals_cstr(bus, kIOPropertyPhysicalInterconnectTypePCI) ||
                    cfstring_equals_cstr(bus, kIOPropertyPhysicalInterconnectTypeAppleFabric)) {
                    *out_nvme_bus = 1;
                } else if (bus != NULL && CFGetTypeID(bus) == CFStringGetTypeID()) {
                    char bus_buf[128];
                    if (CFStringGetCString(
                            (CFStringRef)bus, bus_buf, sizeof(bus_buf), kCFStringEncodingUTF8)) {
                        if (strstr(bus_buf, "SATA") != NULL ||
                            strstr(bus_buf, "ATAPI") != NULL ||
                            strstr(bus_buf, "USB") != NULL) {
                            *out_sata_or_usb = 1;
                        } else if (strstr(bus_buf, "NVMe") != NULL ||
                                   strstr(bus_buf, "PCI") != NULL ||
                                   strstr(bus_buf, "Apple Fabric") != NULL) {
                            *out_nvme_bus = 1;
                        }
                    }
                }
            }
            CFRelease(proto_chars);
        }

        io_iterator_t parents = IO_OBJECT_NULL;
        if (IORegistryEntryGetParentIterator(node, kIOServicePlane, &parents) == KERN_SUCCESS) {
            io_object_t parent = IO_OBJECT_NULL;
            while ((parent = IOIteratorNext(parents)) != IO_OBJECT_NULL) {
                if (q_tail < 64) {
                    queue[q_tail++] = parent;
                } else {
                    IOObjectRelease(parent);
                }
            }
            IOObjectRelease(parents);
        }
        IOObjectRelease(node);
    }
}

static int statfs_nearest_existing(const char* path_utf8, struct statfs* out_sfs) {
    char candidate[PATH_MAX];
    size_t len = strlen(path_utf8);
    if (len == 0 || len >= sizeof(candidate)) {
        return -1;
    }
    memcpy(candidate, path_utf8, len + 1);

    for (int depth = 0; depth < 64; ++depth) {
        if (statfs(candidate, out_sfs) == 0) {
            return 0;
        }
        if (errno != ENOENT && errno != ENOTDIR) {
            return -1;
        }
        char* slash = strrchr(candidate, '/');
        if (slash == NULL) {
            return statfs(".", out_sfs);
        }
        if (slash == candidate) {
            candidate[1] = '\0';
            return statfs(candidate, out_sfs);
        }
        *slash = '\0';
    }
    return -1;
}

static int mac_probe_storage_tier(const char* path_utf8, PrismStorageProbeInfo* out_info) {
    if (path_utf8 == NULL || out_info == NULL || path_utf8[0] == '\0') {
        return PRISM_STORAGE_ERR_INVALID;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = PRISM_STORAGE_ABI_VERSION;
    out_info->tier_kind = PRISM_STORAGE_TIER_UNKNOWN;
    out_info->sector_size_bytes = 4096u;

    pthread_once(&g_mtl_io_once, init_metal_io_once);
    out_info->supports_direct_storage = (g_mtl_io_queue_high != nil) ? 1u : 0u;

    struct statfs sfs;
    if (statfs_nearest_existing(path_utf8, &sfs) != 0) {
        return (errno == ENOENT) ? PRISM_STORAGE_ERR_NOT_FOUND : PRISM_STORAGE_ERR_IO;
    }

    snprintf(out_info->fs_type, sizeof(out_info->fs_type), "%s", sfs.f_fstypename);
    if (sfs.f_iosize >= 512 && sfs.f_iosize <= 65536) {
        out_info->sector_size_bytes = (uint32_t)sfs.f_iosize;
    } else if (sfs.f_bsize >= 512 && sfs.f_bsize <= 65536) {
        out_info->sector_size_bytes = (uint32_t)sfs.f_bsize;
    }

    int is_net = 0;
    if (strcmp(sfs.f_fstypename, "smbfs") == 0 ||
        strcmp(sfs.f_fstypename, "nfs") == 0 ||
        strcmp(sfs.f_fstypename, "afpfs") == 0 ||
        strcmp(sfs.f_fstypename, "cifs") == 0 ||
        strcmp(sfs.f_fstypename, "webdav") == 0 ||
        strcmp(sfs.f_fstypename, "osxfuse") == 0 ||
        strcmp(sfs.f_fstypename, "macfuse") == 0) {
        is_net = 1;
    } else if ((sfs.f_flags & MNT_LOCAL) == 0 &&
               strcmp(sfs.f_fstypename, "devfs") != 0 &&
               strcmp(sfs.f_fstypename, "autofs") != 0 &&
               strcmp(sfs.f_fstypename, "synthfs") != 0) {
        is_net = 1;
    }

    if (is_net) {
        out_info->is_network_mount = 1;
        out_info->tier_kind = PRISM_STORAGE_TIER_NETWORK_SHARE;
        out_info->supports_direct_io = 0;
        out_info->est_seq_read_mbps = 150.0;
        return PRISM_STORAGE_OK;
    }

    int found_rotational = 0;
    int found_solid_state = 0;
    int found_nvme_bus = 0;
    int found_sata_or_usb = 0;
    uint32_t found_sector_size = 0u;

    if (strncmp(sfs.f_mntfromname, "/dev/", 5) == 0) {
        char bsd_name[128];
        snprintf(bsd_name, sizeof(bsd_name), "%s", sfs.f_mntfromname + 5);
        for (int tries = 0; tries < 4 && bsd_name[0] != '\0'; ++tries) {
            inspect_iokit_storage_service(
                bsd_name,
                &found_rotational,
                &found_solid_state,
                &found_nvme_bus,
                &found_sata_or_usb,
                &found_sector_size);
            if (found_rotational || found_nvme_bus || found_sata_or_usb) {
                break;
            }
            char* last_s = strrchr(bsd_name, 's');
            if (last_s != NULL && last_s > bsd_name + 4 && last_s[1] >= '0' && last_s[1] <= '9') {
                *last_s = '\0';
            } else {
                break;
            }
        }
    }

    if (found_sector_size >= 512u && found_sector_size <= 65536u) {
        out_info->sector_size_bytes = found_sector_size;
    }

    out_info->supports_direct_io = 1;
    if (found_rotational) {
        out_info->is_rotational = 1;
        out_info->tier_kind = PRISM_STORAGE_TIER_HDD_ROTATIONAL;
        out_info->est_seq_read_mbps = 180.0;
    } else if (found_nvme_bus) {
        out_info->tier_kind = PRISM_STORAGE_TIER_NVME_LOCAL;
        out_info->est_seq_read_mbps = 6500.0;
    } else if (found_sata_or_usb) {
        out_info->tier_kind = PRISM_STORAGE_TIER_SATA_SSD;
        out_info->est_seq_read_mbps = 550.0;
    } else if (found_solid_state) {
        out_info->tier_kind = PRISM_STORAGE_TIER_SATA_SSD;
        out_info->est_seq_read_mbps = 550.0;
    } else if (strcmp(sfs.f_fstypename, "apfs") == 0 && (sfs.f_flags & MNT_LOCAL) != 0) {
        out_info->tier_kind = PRISM_STORAGE_TIER_NVME_LOCAL;
        out_info->est_seq_read_mbps = 5000.0;
    }

    return PRISM_STORAGE_OK;
}

static int32_t mac_cancel_batch(const uint64_t* user_tags, uint32_t count) {
    return prism_io_cancel_batch(
        &g_mac_cancel_table, user_tags, count, NULL, mac_emit_completion, NULL);
}

static const PrismAsyncStorageVTable g_mac_storage_vtable = {
    PRISM_STORAGE_ABI_VERSION,
    0u,
    mac_open_direct,
    mac_register_pinned_arena,
    mac_submit_batch_read,
    mac_poll_completions,
    mac_close_direct,
    mac_probe_storage_tier,
    mac_cancel_batch
};

const PrismAsyncStorageVTable* prism_hal_async_storage_vtable(void) {
    return &g_mac_storage_vtable;
}
