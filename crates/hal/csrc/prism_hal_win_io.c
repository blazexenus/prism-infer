#ifndef _WIN32_WINNT
#define _WIN32_WINNT 0x0601
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <winioctl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "prism_async_storage.h"

#define PRISM_WIN_IOCP_KEY_READ ((ULONG_PTR)1u)
#define PRISM_WIN_IOCP_KEY_EOF ((ULONG_PTR)2u)
#define PRISM_WIN_IOCP_KEY_ERR ((ULONG_PTR)3u)

typedef struct PrismWinFileEntry {
    uint64_t handle_id;
    HANDLE h_file;
    uint64_t file_size;
    volatile LONG ref_count;
    struct PrismWinFileEntry* next;
} PrismWinFileEntry;

typedef struct PrismWinIoCtx {
    OVERLAPPED ov;
    PrismWinFileEntry* entry;
    uint64_t user_tag;
    int32_t sync_status;
    volatile LONG cancel_requested;
    struct PrismWinIoCtx* prev;
    struct PrismWinIoCtx* next;
} PrismWinIoCtx;

static INIT_ONCE g_win_init_once = INIT_ONCE_STATIC_INIT;
static HANDLE g_iocp = NULL;
static CRITICAL_SECTION g_win_lock;
static PrismWinFileEntry* g_win_files = NULL;
static PrismWinIoCtx* g_win_active_ctxs = NULL;
static PrismWinIoCtx* g_win_fallback_head = NULL;
static PrismWinIoCtx* g_win_fallback_tail = NULL;
static uint64_t g_win_next_handle = 1u;

static BOOL CALLBACK init_win_storage_once(
    PINIT_ONCE init_once,
    PVOID param,
    PVOID* context
) {
    (void)init_once;
    (void)param;
    (void)context;
    InitializeCriticalSection(&g_win_lock);
    g_iocp = CreateIoCompletionPort(INVALID_HANDLE_VALUE, NULL, 0, 0);
    return (g_iocp != NULL) ? TRUE : FALSE;
}

static int ensure_win_init(void) {
    if (!InitOnceExecuteOnce(&g_win_init_once, init_win_storage_once, NULL, NULL)) {
        return PRISM_STORAGE_ERR_IO;
    }
    return (g_iocp != NULL) ? PRISM_STORAGE_OK : PRISM_STORAGE_ERR_IO;
}

static int is_aligned_storage_ptr(const void* ptr) {
    return (((uintptr_t)ptr) % (uintptr_t)PRISM_STORAGE_ALIGN_BYTES) == 0;
}

static int is_aligned_storage_u64(uint64_t val) {
    return (val % (uint64_t)PRISM_STORAGE_ALIGN_BYTES) == 0;
}

static WCHAR* utf8_to_wide_alloc(const char* utf8) {
    if (utf8 == NULL || utf8[0] == '\0') {
        return NULL;
    }
    int needed = MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, NULL, 0);
    if (needed <= 0) {
        return NULL;
    }
    WCHAR* out = (WCHAR*)malloc((size_t)needed * sizeof(WCHAR));
    if (out == NULL) {
        return NULL;
    }
    if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, utf8, -1, out, needed) <= 0) {
        free(out);
        return NULL;
    }
    return out;
}

static void release_win_file_entry(PrismWinFileEntry* entry) {
    if (entry == NULL) {
        return;
    }
    if (InterlockedDecrement(&entry->ref_count) == 0) {
        if (entry->h_file != INVALID_HANDLE_VALUE && entry->h_file != NULL) {
            CloseHandle(entry->h_file);
            entry->h_file = INVALID_HANDLE_VALUE;
        }
        free(entry);
    }
}

static void link_win_ctx_locked(PrismWinIoCtx* ctx) {
    ctx->prev = NULL;
    ctx->next = g_win_active_ctxs;
    if (g_win_active_ctxs != NULL) {
        g_win_active_ctxs->prev = ctx;
    }
    g_win_active_ctxs = ctx;
}

static void unlink_win_ctx_locked(PrismWinIoCtx* ctx) {
    if (ctx->prev != NULL) {
        ctx->prev->next = ctx->next;
    } else if (g_win_active_ctxs == ctx) {
        g_win_active_ctxs = ctx->next;
    }
    if (ctx->next != NULL) {
        ctx->next->prev = ctx->prev;
    }
    ctx->prev = NULL;
    ctx->next = NULL;
}

static void push_win_fallback_locked(PrismWinIoCtx* ctx) {
    ctx->prev = NULL;
    ctx->next = NULL;
    if (g_win_fallback_tail != NULL) {
        g_win_fallback_tail->next = ctx;
        g_win_fallback_tail = ctx;
    } else {
        g_win_fallback_head = ctx;
        g_win_fallback_tail = ctx;
    }
}

static PrismWinIoCtx* pop_win_fallback_locked(void) {
    PrismWinIoCtx* ctx = g_win_fallback_head;
    if (ctx != NULL) {
        g_win_fallback_head = ctx->next;
        if (g_win_fallback_head == NULL) {
            g_win_fallback_tail = NULL;
        }
        ctx->next = NULL;
    }
    return ctx;
}

static PrismWinFileEntry* lookup_and_retain_win_file(uint64_t handle_id) {
    PrismWinFileEntry* found = NULL;
    EnterCriticalSection(&g_win_lock);
    for (PrismWinFileEntry* cur = g_win_files; cur != NULL; cur = cur->next) {
        if (cur->handle_id == handle_id) {
            InterlockedIncrement(&cur->ref_count);
            found = cur;
            break;
        }
    }
    LeaveCriticalSection(&g_win_lock);
    return found;
}

static int win_open_direct(const char* path_utf8, uint64_t* out_file_handle) {
    if (path_utf8 == NULL || out_file_handle == NULL || path_utf8[0] == '\0') {
        return PRISM_STORAGE_ERR_INVALID;
    }
    *out_file_handle = 0;

    if (ensure_win_init() != PRISM_STORAGE_OK) {
        return PRISM_STORAGE_ERR_IO;
    }

    WCHAR* wpath = utf8_to_wide_alloc(path_utf8);
    if (wpath == NULL) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    for (WCHAR* p = wpath; *p != L'\0'; ++p) {
        if (*p == L'/') {
            *p = L'\\';
        }
    }

    HANDLE h_file = CreateFileW(
        wpath,
        GENERIC_READ,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        NULL,
        OPEN_EXISTING,
        FILE_FLAG_NO_BUFFERING | FILE_FLAG_OVERLAPPED,
        NULL
    );
    free(wpath);

    if (h_file == INVALID_HANDLE_VALUE) {
        DWORD err = GetLastError();
        if (err == ERROR_FILE_NOT_FOUND || err == ERROR_PATH_NOT_FOUND) {
            return PRISM_STORAGE_ERR_NOT_FOUND;
        }
        return PRISM_STORAGE_ERR_IO;
    }

    LARGE_INTEGER fsize;
    if (!GetFileSizeEx(h_file, &fsize) || fsize.QuadPart < 0) {
        CloseHandle(h_file);
        return PRISM_STORAGE_ERR_IO;
    }

    PrismWinFileEntry* entry = (PrismWinFileEntry*)calloc(1, sizeof(PrismWinFileEntry));
    if (entry == NULL) {
        CloseHandle(h_file);
        return PRISM_STORAGE_ERR_NOMEM;
    }
    entry->h_file = h_file;
    entry->file_size = (uint64_t)fsize.QuadPart;
    entry->ref_count = 1;

    EnterCriticalSection(&g_win_lock);
    uint64_t hid = g_win_next_handle++;
    entry->handle_id = hid;
    if (CreateIoCompletionPort(h_file, g_iocp, PRISM_WIN_IOCP_KEY_READ, 0) == NULL) {
        LeaveCriticalSection(&g_win_lock);
        CloseHandle(h_file);
        free(entry);
        return PRISM_STORAGE_ERR_IO;
    }
    entry->next = g_win_files;
    g_win_files = entry;
    LeaveCriticalSection(&g_win_lock);

    *out_file_handle = hid;
    return PRISM_STORAGE_OK;
}

static int win_register_pinned_arena(
    void* base_ptr,
    size_t byte_len,
    uint64_t* out_arena_handle
) {
    if (out_arena_handle == NULL) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    if (base_ptr == NULL && byte_len == 0) {
        *out_arena_handle = 0;
        return PRISM_STORAGE_OK;
    }
    if (base_ptr == NULL || byte_len == 0) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    if (!is_aligned_storage_ptr(base_ptr) || !is_aligned_storage_u64((uint64_t)byte_len)) {
        return PRISM_STORAGE_ERR_UNALIGNED;
    }
    if (ensure_win_init() != PRISM_STORAGE_OK) {
        return PRISM_STORAGE_ERR_IO;
    }
    EnterCriticalSection(&g_win_lock);
    uint64_t aid = g_win_next_handle++;
    LeaveCriticalSection(&g_win_lock);
    *out_arena_handle = aid;
    return PRISM_STORAGE_OK;
}

static int win_submit_batch_read(const PrismDirectReadReq* reqs, uint32_t count) {
    if (reqs == NULL && count > 0) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    if (count == 0) {
        return PRISM_STORAGE_OK;
    }
    if (ensure_win_init() != PRISM_STORAGE_OK) {
        return PRISM_STORAGE_ERR_IO;
    }

    for (uint32_t i = 0; i < count; ++i) {
        if (reqs[i].dst_ptr == NULL || reqs[i].byte_len == 0 ||
            reqs[i].byte_len > 0xFFFFFFFFULL ||
            reqs[i].priority > PRISM_IO_PRIO_READ_AHEAD) {
            return PRISM_STORAGE_ERR_INVALID;
        }
        if (!is_aligned_storage_ptr(reqs[i].dst_ptr) ||
            !is_aligned_storage_u64(reqs[i].file_offset) ||
            !is_aligned_storage_u64(reqs[i].byte_len)) {
            return PRISM_STORAGE_ERR_UNALIGNED;
        }
    }

    PrismWinFileEntry** resolved =
        (PrismWinFileEntry**)calloc(count, sizeof(PrismWinFileEntry*));
    if (resolved == NULL) {
        return PRISM_STORAGE_ERR_NOMEM;
    }
    for (uint32_t i = 0; i < count; ++i) {
        resolved[i] = lookup_and_retain_win_file(reqs[i].file_handle);
        if (resolved[i] == NULL) {
            for (uint32_t j = 0; j < i; ++j) {
                release_win_file_entry(resolved[j]);
            }
            free(resolved);
            return PRISM_STORAGE_ERR_INVALID;
        }
    }

    PrismWinIoCtx** ctxs = (PrismWinIoCtx**)calloc(count, sizeof(PrismWinIoCtx*));
    if (ctxs == NULL) {
        for (uint32_t i = 0; i < count; ++i) {
            release_win_file_entry(resolved[i]);
        }
        free(resolved);
        return PRISM_STORAGE_ERR_NOMEM;
    }
    for (uint32_t i = 0; i < count; ++i) {
        ctxs[i] = (PrismWinIoCtx*)calloc(1, sizeof(PrismWinIoCtx));
        if (ctxs[i] == NULL) {
            for (uint32_t j = 0; j < i; ++j) {
                free(ctxs[j]);
            }
            free(ctxs);
            for (uint32_t j = 0; j < count; ++j) {
                release_win_file_entry(resolved[j]);
            }
            free(resolved);
            return PRISM_STORAGE_ERR_NOMEM;
        }
        ctxs[i]->entry = resolved[i];
        ctxs[i]->user_tag = reqs[i].user_tag;
        ctxs[i]->ov.Offset = (DWORD)(reqs[i].file_offset & 0xFFFFFFFFULL);
        ctxs[i]->ov.OffsetHigh = (DWORD)((reqs[i].file_offset >> 32) & 0xFFFFFFFFULL);
    }
    free(resolved);
    resolved = NULL;

    for (uint32_t tier = PRISM_IO_PRIO_DUE_PARKED; tier <= PRISM_IO_PRIO_READ_AHEAD; ++tier) {
        for (uint32_t i = 0; i < count; ++i) {
            if (reqs[i].priority != tier) {
                continue;
            }
            PrismWinIoCtx* ctx = ctxs[i];
            if (ctx == NULL) {
                continue;
            }
            ctxs[i] = NULL;

            EnterCriticalSection(&g_win_lock);
            link_win_ctx_locked(ctx);
            LONG cancelled_before_read = InterlockedCompareExchange(&ctx->cancel_requested, 0, 0);
            LeaveCriticalSection(&g_win_lock);

            if (cancelled_before_read != 0) {
                ctx->sync_status = PRISM_STORAGE_ERR_CANCELLED;
                if (!PostQueuedCompletionStatus(g_iocp, 0, PRISM_WIN_IOCP_KEY_ERR, &ctx->ov)) {
                    EnterCriticalSection(&g_win_lock);
                    unlink_win_ctx_locked(ctx);
                    PrismWinFileEntry* rel_entry = ctx->entry;
                    ctx->entry = NULL;
                    push_win_fallback_locked(ctx);
                    LeaveCriticalSection(&g_win_lock);
                    release_win_file_entry(rel_entry);
                }
                continue;
            }

            BOOL ok = ReadFile(
                ctx->entry->h_file,
                reqs[i].dst_ptr,
                (DWORD)reqs[i].byte_len,
                NULL,
                &ctx->ov
            );
            if (!ok) {
                DWORD err = GetLastError();
                if (err != ERROR_IO_PENDING) {
                    ULONG_PTR key = (err == ERROR_HANDLE_EOF)
                        ? PRISM_WIN_IOCP_KEY_EOF
                        : PRISM_WIN_IOCP_KEY_ERR;
                    ctx->sync_status = (err == ERROR_HANDLE_EOF)
                        ? PRISM_STORAGE_OK
                        : PRISM_STORAGE_ERR_IO;
                    if (!PostQueuedCompletionStatus(g_iocp, 0, key, &ctx->ov)) {
                        EnterCriticalSection(&g_win_lock);
                        unlink_win_ctx_locked(ctx);
                        PrismWinFileEntry* rel_entry = ctx->entry;
                        ctx->entry = NULL;
                        push_win_fallback_locked(ctx);
                        LeaveCriticalSection(&g_win_lock);
                        release_win_file_entry(rel_entry);
                    }
                }
            }
        }
    }

    free(ctxs);
    return PRISM_STORAGE_OK;
}

static int win_poll_completions(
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

    if (ensure_win_init() != PRISM_STORAGE_OK) {
        return PRISM_STORAGE_ERR_IO;
    }

    uint32_t target_wait = (min_wait > max_count) ? max_count : min_wait;
    uint32_t collected = 0;
    ULONGLONG start_tick = GetTickCount64();

    while (collected < max_count) {
        EnterCriticalSection(&g_win_lock);
        while (collected < max_count) {
            PrismWinIoCtx* fb = pop_win_fallback_locked();
            if (fb == NULL) {
                break;
            }
            LONG cancelled = InterlockedCompareExchange(&fb->cancel_requested, 0, 0);
            out_completions[collected].user_tag = fb->user_tag;
            out_completions[collected].bytes_read = 0u;
            out_completions[collected].status = (cancelled != 0)
                ? PRISM_STORAGE_ERR_CANCELLED
                : fb->sync_status;
            out_completions[collected].reserved = 0u;
            collected += 1u;
            free(fb);
        }
        LeaveCriticalSection(&g_win_lock);
        if (collected >= max_count) {
            break;
        }

        DWORD wait_ms = 0;
        if (collected < target_wait) {
            ULONGLONG elapsed = GetTickCount64() - start_tick;
            if (elapsed >= (ULONGLONG)timeout_ms) {
                break;
            }
            wait_ms = (DWORD)((ULONGLONG)timeout_ms - elapsed);
        }

        OVERLAPPED_ENTRY stack_entries[64];
        uint32_t remain = max_count - collected;
        ULONG batch_cap = (remain < 64u) ? (ULONG)remain : 64u;
        ULONG removed = 0;

        BOOL ok = GetQueuedCompletionStatusEx(
            g_iocp, stack_entries, batch_cap, &removed, wait_ms, FALSE);
        if (!ok) {
            DWORD err = GetLastError();
            if (err == WAIT_TIMEOUT || collected > 0u) {
                break;
            }
            return PRISM_STORAGE_ERR_IO;
        }
        if (removed == 0) {
            break;
        }

        for (ULONG i = 0; i < removed; ++i) {
            PrismWinIoCtx* ctx = (PrismWinIoCtx*)stack_entries[i].lpOverlapped;
            if (ctx == NULL) {
                continue;
            }
            EnterCriticalSection(&g_win_lock);
            unlink_win_ctx_locked(ctx);
            LONG cancelled = InterlockedCompareExchange(&ctx->cancel_requested, 0, 0);
            LeaveCriticalSection(&g_win_lock);

            uint64_t bytes_read = 0;
            int32_t status = PRISM_STORAGE_OK;
            if (cancelled != 0) {
                bytes_read = 0;
                status = PRISM_STORAGE_ERR_CANCELLED;
            } else if (stack_entries[i].lpCompletionKey == PRISM_WIN_IOCP_KEY_EOF) {
                bytes_read = 0;
                status = PRISM_STORAGE_OK;
            } else if (stack_entries[i].lpCompletionKey == PRISM_WIN_IOCP_KEY_ERR) {
                bytes_read = 0;
                status = ctx->sync_status;
            } else {
                DWORD xfer = 0;
                BOOL ov_ok = GetOverlappedResult(ctx->entry->h_file, &ctx->ov, &xfer, FALSE);
                if (ov_ok) {
                    bytes_read = (uint64_t)xfer;
                    status = PRISM_STORAGE_OK;
                } else {
                    DWORD ov_err = GetLastError();
                    if (ov_err == ERROR_HANDLE_EOF) {
                        bytes_read = (uint64_t)xfer;
                        status = PRISM_STORAGE_OK;
                    } else if (ov_err == ERROR_OPERATION_ABORTED) {
                        bytes_read = 0;
                        status = PRISM_STORAGE_ERR_CANCELLED;
                    } else {
                        bytes_read = 0;
                        status = PRISM_STORAGE_ERR_IO;
                    }
                }
            }

            out_completions[collected].user_tag = ctx->user_tag;
            out_completions[collected].bytes_read = bytes_read;
            out_completions[collected].status = status;
            out_completions[collected].reserved = 0;
            collected += 1;

            release_win_file_entry(ctx->entry);
            free(ctx);
        }

        if (collected >= target_wait && removed < batch_cap) {
            break;
        }
    }

    *out_completed_count = collected;
    return PRISM_STORAGE_OK;
}

static int win_close_direct(uint64_t file_handle) {
    if (file_handle == 0 || ensure_win_init() != PRISM_STORAGE_OK) {
        return PRISM_STORAGE_ERR_INVALID;
    }

    PrismWinFileEntry* removed = NULL;
    EnterCriticalSection(&g_win_lock);
    PrismWinFileEntry** link = &g_win_files;
    while (*link != NULL) {
        if ((*link)->handle_id == file_handle) {
            removed = *link;
            *link = removed->next;
            removed->next = NULL;
            break;
        }
        link = &(*link)->next;
    }
    LeaveCriticalSection(&g_win_lock);

    if (removed == NULL) {
        return PRISM_STORAGE_ERR_NOT_FOUND;
    }
    release_win_file_entry(removed);
    return PRISM_STORAGE_OK;
}

static int probe_direct_storage_dll(void) {
    HMODULE h_mod = LoadLibraryA("dstorage.dll");
    if (h_mod != NULL) {
        FreeLibrary(h_mod);
        return 1;
    }
    return 0;
}

static void query_volume_storage_properties(
    const WCHAR* vol_root,
    int* out_seek_penalty,
    STORAGE_BUS_TYPE* out_bus_type
) {
    WCHAR vol_name[MAX_PATH];
    WCHAR dev_path[MAX_PATH];
    dev_path[0] = L'\0';

    if (GetVolumeNameForVolumeMountPointW(vol_root, vol_name, MAX_PATH)) {
        size_t vlen = wcslen(vol_name);
        if (vlen > 0 && vol_name[vlen - 1] == L'\\') {
            vol_name[vlen - 1] = L'\0';
        }
        wcsncpy_s(dev_path, MAX_PATH, vol_name, _TRUNCATE);
    } else if (vol_root[0] != L'\0' && vol_root[1] == L':') {
        _snwprintf_s(dev_path, MAX_PATH, _TRUNCATE, L"\\\\.\\%c:", vol_root[0]);
    }

    if (dev_path[0] == L'\0') {
        return;
    }

    HANDLE h_vol = CreateFileW(
        dev_path,
        0,
        FILE_SHARE_READ | FILE_SHARE_WRITE,
        NULL,
        OPEN_EXISTING,
        0,
        NULL
    );
    if (h_vol == INVALID_HANDLE_VALUE) {
        return;
    }

    STORAGE_PROPERTY_QUERY seek_query;
    memset(&seek_query, 0, sizeof(seek_query));
    seek_query.PropertyId = StorageDeviceSeekPenaltyProperty;
    seek_query.QueryType = PropertyStandardQuery;
    DEVICE_SEEK_PENALTY_DESCRIPTOR seek_desc;
    memset(&seek_desc, 0, sizeof(seek_desc));
    DWORD returned = 0;
    if (DeviceIoControl(
            h_vol,
            IOCTL_STORAGE_QUERY_PROPERTY,
            &seek_query,
            sizeof(seek_query),
            &seek_desc,
            sizeof(seek_desc),
            &returned,
            NULL) &&
        returned >= sizeof(DEVICE_SEEK_PENALTY_DESCRIPTOR)) {
        *out_seek_penalty = seek_desc.IncursSeekPenalty ? 1 : 0;
    }

    STORAGE_PROPERTY_QUERY dev_query;
    memset(&dev_query, 0, sizeof(dev_query));
    dev_query.PropertyId = StorageDeviceProperty;
    dev_query.QueryType = PropertyStandardQuery;
    uint8_t dev_buf[512];
    memset(dev_buf, 0, sizeof(dev_buf));
    returned = 0;
    if (DeviceIoControl(
            h_vol,
            IOCTL_STORAGE_QUERY_PROPERTY,
            &dev_query,
            sizeof(dev_query),
            dev_buf,
            sizeof(dev_buf),
            &returned,
            NULL) &&
        returned >= sizeof(STORAGE_DEVICE_DESCRIPTOR)) {
        const STORAGE_DEVICE_DESCRIPTOR* desc = (const STORAGE_DEVICE_DESCRIPTOR*)dev_buf;
        *out_bus_type = desc->BusType;
    }

    CloseHandle(h_vol);
}

static int win_probe_storage_tier(const char* path_utf8, PrismStorageProbeInfo* out_info) {
    if (path_utf8 == NULL || out_info == NULL || path_utf8[0] == '\0') {
        return PRISM_STORAGE_ERR_INVALID;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = PRISM_STORAGE_ABI_VERSION;
    out_info->tier_kind = PRISM_STORAGE_TIER_UNKNOWN;
    out_info->sector_size_bytes = 4096u;
    out_info->supports_direct_storage = (uint32_t)probe_direct_storage_dll();

    WCHAR* wpath = utf8_to_wide_alloc(path_utf8);
    if (wpath == NULL) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    for (WCHAR* p = wpath; *p != L'\0'; ++p) {
        if (*p == L'/') {
            *p = L'\\';
        }
    }

    int is_verbatim_unc =
        (wpath[0] == L'\\' && wpath[1] == L'\\' && wpath[2] == L'?' && wpath[3] == L'\\' &&
         (wpath[4] == L'U' || wpath[4] == L'u') &&
         (wpath[5] == L'N' || wpath[5] == L'n') &&
         (wpath[6] == L'C' || wpath[6] == L'c') &&
         wpath[7] == L'\\');
    if (is_verbatim_unc ||
        (wpath[0] == L'\\' && wpath[1] == L'\\' &&
         !(wpath[2] == L'?' && wpath[3] == L'\\') &&
         !(wpath[2] == L'.' && wpath[3] == L'\\'))) {
        free(wpath);
        out_info->is_network_mount = 1;
        out_info->tier_kind = PRISM_STORAGE_TIER_NETWORK_SHARE;
        out_info->supports_direct_io = 0;
        out_info->est_seq_read_mbps = 150.0;
        snprintf(out_info->fs_type, sizeof(out_info->fs_type), "smb_unc");
        return PRISM_STORAGE_OK;
    }

    WCHAR* probe_wpath = wpath;
    if (wpath[0] == L'\\' && wpath[1] == L'\\' && wpath[2] == L'?' && wpath[3] == L'\\' &&
        wpath[4] != L'\0' && wpath[5] == L':') {
        probe_wpath = wpath + 4;
    }

    WCHAR vol_root[MAX_PATH];
    vol_root[0] = L'\0';
    if (!GetVolumePathNameW(probe_wpath, vol_root, MAX_PATH)) {
        WCHAR* slash = wcsrchr(probe_wpath, L'\\');
        if (slash != NULL) {
            *slash = L'\0';
            GetVolumePathNameW(probe_wpath, vol_root, MAX_PATH);
        }
    }
    free(wpath);

    if (vol_root[0] == L'\0') {
        return PRISM_STORAGE_ERR_NOT_FOUND;
    }

    UINT drive_type = GetDriveTypeW(vol_root);
    if (drive_type == DRIVE_REMOTE) {
        out_info->is_network_mount = 1;
        out_info->tier_kind = PRISM_STORAGE_TIER_NETWORK_SHARE;
        out_info->supports_direct_io = 0;
        out_info->est_seq_read_mbps = 150.0;
        snprintf(out_info->fs_type, sizeof(out_info->fs_type), "remote");
        return PRISM_STORAGE_OK;
    }

    WCHAR fs_name[64];
    fs_name[0] = L'\0';
    if (GetVolumeInformationW(vol_root, NULL, 0, NULL, NULL, NULL, fs_name, 64)) {
        WideCharToMultiByte(
            CP_UTF8, 0, fs_name, -1, out_info->fs_type, (int)sizeof(out_info->fs_type), NULL, NULL);
    }

    DWORD spc = 0;
    DWORD bps = 0;
    DWORD free_clusters = 0;
    DWORD total_clusters = 0;
    if (GetDiskFreeSpaceW(vol_root, &spc, &bps, &free_clusters, &total_clusters) && bps > 0) {
        out_info->sector_size_bytes = (uint32_t)bps;
    }

    int seek_penalty = -1;
    STORAGE_BUS_TYPE bus_type = BusTypeUnknown;
    query_volume_storage_properties(vol_root, &seek_penalty, &bus_type);

    out_info->supports_direct_io = 1;
    if (seek_penalty == 1) {
        out_info->is_rotational = 1;
        out_info->tier_kind = PRISM_STORAGE_TIER_HDD_ROTATIONAL;
        out_info->est_seq_read_mbps = 180.0;
    } else if (bus_type == BusTypeNvme) {
        out_info->tier_kind = PRISM_STORAGE_TIER_NVME_LOCAL;
        out_info->est_seq_read_mbps = 6500.0;
    } else if (seek_penalty == 0 || bus_type == BusTypeSata || bus_type == BusTypeAtapi ||
               bus_type == BusTypeUsb) {
        out_info->tier_kind = PRISM_STORAGE_TIER_SATA_SSD;
        out_info->est_seq_read_mbps = 550.0;
    }

    return PRISM_STORAGE_OK;
}

static int win_tag_in_batch(uint64_t tag, const uint64_t* user_tags, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        if (user_tags[i] == tag) {
            return 1;
        }
    }
    return 0;
}

static int32_t win_cancel_batch(const uint64_t* user_tags, uint32_t count) {
    if (user_tags == NULL && count > 0u) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    if (count == 0u || ensure_win_init() != PRISM_STORAGE_OK) {
        return PRISM_STORAGE_OK;
    }

    EnterCriticalSection(&g_win_lock);
    for (PrismWinIoCtx* cur = g_win_active_ctxs; cur != NULL; cur = cur->next) {
        if (win_tag_in_batch(cur->user_tag, user_tags, count)) {
            InterlockedExchange(&cur->cancel_requested, 1);
            if (cur->entry != NULL && cur->entry->h_file != INVALID_HANDLE_VALUE) {
                (void)CancelIoEx(cur->entry->h_file, &cur->ov);
            }
        }
    }
    for (PrismWinIoCtx* cur = g_win_fallback_head; cur != NULL; cur = cur->next) {
        if (win_tag_in_batch(cur->user_tag, user_tags, count)) {
            InterlockedExchange(&cur->cancel_requested, 1);
        }
    }
    LeaveCriticalSection(&g_win_lock);
    return PRISM_STORAGE_OK;
}

static const PrismAsyncStorageVTable g_win_storage_vtable = {
    PRISM_STORAGE_ABI_VERSION,
    0u,
    win_open_direct,
    win_register_pinned_arena,
    win_submit_batch_read,
    win_poll_completions,
    win_close_direct,
    win_probe_storage_tier,
    win_cancel_batch
};

const PrismAsyncStorageVTable* prism_hal_async_storage_vtable(void) {
    return &g_win_storage_vtable;
}
