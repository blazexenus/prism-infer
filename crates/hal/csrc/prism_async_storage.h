#ifndef PRISM_ASYNC_STORAGE_H
#define PRISM_ASYNC_STORAGE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Phase 2D ABI 210 cross-platform Async Direct-IO HAL (`PrismAsyncStorageVTable`).
 */
#define PRISM_STORAGE_ABI_VERSION 210u
#define PRISM_STORAGE_ALIGN_BYTES 16384u

#define PRISM_STORAGE_OK 0
#define PRISM_STORAGE_ERR_INVALID (-1)
#define PRISM_STORAGE_ERR_UNALIGNED (-2)
#define PRISM_STORAGE_ERR_IO (-3)
#define PRISM_STORAGE_ERR_UNSUPPORTED (-4)
#define PRISM_STORAGE_ERR_NOMEM (-5)
#define PRISM_STORAGE_ERR_NOT_FOUND (-6)
#define PRISM_STORAGE_ERR_CANCELLED (-125)
#define PRISM_IO_ERR_CANCELLED PRISM_STORAGE_ERR_CANCELLED

typedef enum PrismStorageTierKind {
    PRISM_STORAGE_TIER_NVME_LOCAL = 0,
    PRISM_STORAGE_TIER_SATA_SSD = 1,
    PRISM_STORAGE_TIER_HDD_ROTATIONAL = 2,
    PRISM_STORAGE_TIER_NETWORK_SHARE = 3,
    PRISM_STORAGE_TIER_UNKNOWN = 4
} PrismStorageTierKind;

typedef struct PrismStorageProbeInfo {
    uint32_t abi_version;
    uint32_t tier_kind;               /* PrismStorageTierKind */
    uint32_t sector_size_bytes;
    uint32_t supports_direct_io;
    uint32_t supports_direct_storage; /* Win DirectStorage / Mac MTLIOCommandQueue / Linux io_uring */
    uint32_t is_rotational;
    uint32_t is_network_mount;
    uint32_t reserved;
    double est_seq_read_mbps;
    char fs_type[32];
} PrismStorageProbeInfo;

typedef enum PrismIoPriority {
    PRISM_IO_PRIO_DUE_PARKED = 0,
    PRISM_IO_PRIO_STREAMED = 1,
    PRISM_IO_PRIO_READ_AHEAD = 2
} PrismIoPriority;

typedef struct PrismDirectReadReq {
    uint64_t file_handle;
    uint64_t file_offset;
    void* dst_ptr;
    uint64_t byte_len;
    uint64_t user_tag;
    uint32_t priority; /* PrismIoPriority: 0=DueParked, 1=Streamed, 2=ReadAhead */
    uint32_t reserved;
} PrismDirectReadReq;

typedef struct PrismDirectReadCompletion {
    uint64_t user_tag;
    uint64_t bytes_read;
    int32_t status; /* PRISM_STORAGE_OK (0) or negative error code */
    uint32_t reserved;
} PrismDirectReadCompletion;

typedef struct PrismAsyncStorageVTable {
    uint32_t abi_version;
    uint32_t reserved;
    int (*open_direct)(const char* path_utf8, uint64_t* out_file_handle);
    /*
     * Registers a 16KB-aligned host staging arena for zero-copy/pinned async Direct-IO.
     * Convention for cleanup: passing `base_ptr == NULL && byte_len == 0` with a non-zero
     * `*out_arena_handle` unregisters that arena handle and zeroes `*out_arena_handle`.
     */
    int (*register_pinned_arena)(void* base_ptr, size_t byte_len, uint64_t* out_arena_handle);
    int (*submit_batch_read)(const PrismDirectReadReq* reqs, uint32_t count);
    int (*poll_completions)(
        PrismDirectReadCompletion* out_completions,
        uint32_t max_count,
        uint32_t min_wait,
        uint32_t timeout_ms,
        uint32_t* out_completed_count
    );
    int (*close_direct)(uint64_t file_handle);
    int (*probe_storage_tier)(const char* path_utf8, PrismStorageProbeInfo* out_info);
    int32_t (*cancel_batch)(const uint64_t* user_tags, uint32_t count);
} PrismAsyncStorageVTable;

const PrismAsyncStorageVTable* prism_hal_async_storage_vtable(void);

#ifdef __cplusplus
}
#endif

#endif /* PRISM_ASYNC_STORAGE_H */
