#ifndef PRISM_IO_CANCEL_TABLE_H
#define PRISM_IO_CANCEL_TABLE_H

#include <errno.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <unistd.h>

#include "prism_async_storage.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PRISM_IO_REQ_PENDING    0u
#define PRISM_IO_REQ_RUNNING    1u
#define PRISM_IO_REQ_DONE       2u
#define PRISM_IO_CANCEL_BUCKETS 256u
#define PRISM_IO_PREAD_CHUNK    262144u

typedef void (*PrismIoCancelEmitFn)(
    uint64_t user_tag,
    uint64_t bytes_read,
    int32_t status,
    void* ctx
);
typedef void (*PrismIoCancelActiveCb)(void* aux);

typedef struct PrismIoCancelEntry {
    uint64_t user_tag;
    _Atomic uint32_t state;
    _Atomic uint32_t cancel_requested;
    _Atomic uint32_t completion_emitted;
    _Atomic uint32_t ref_count;
    uint32_t external_async;
    void* aux;
    struct PrismIoCancelEntry* next;
} PrismIoCancelEntry;

typedef struct PrismIoCancelTable {
    pthread_mutex_t mutex;
    PrismIoCancelEntry* buckets[PRISM_IO_CANCEL_BUCKETS];
} PrismIoCancelTable;

#define PRISM_IO_CANCEL_TABLE_INIT { PTHREAD_MUTEX_INITIALIZER, { NULL } }

static inline uint32_t prism_io_cancel_hash(uint64_t tag) {
    return (uint32_t)((tag ^ (tag >> 32)) % PRISM_IO_CANCEL_BUCKETS);
}

static inline void prism_io_cancel_release(PrismIoCancelEntry* e) {
    if (e != NULL && atomic_fetch_sub_explicit(&e->ref_count, 1u, memory_order_acq_rel) == 1u) {
        free(e);
    }
}

static inline PrismIoCancelEntry* prism_io_cancel_register(
    PrismIoCancelTable* tbl,
    uint64_t user_tag,
    uint32_t external_async,
    void* aux
) {
    PrismIoCancelEntry* e = (PrismIoCancelEntry*)calloc(1, sizeof(PrismIoCancelEntry));
    if (e == NULL) {
        return NULL;
    }
    e->user_tag = user_tag;
    atomic_init(&e->state, PRISM_IO_REQ_PENDING);
    atomic_init(&e->cancel_requested, 0u);
    atomic_init(&e->completion_emitted, 0u);
    atomic_init(&e->ref_count, 2u);
    e->external_async = external_async;
    e->aux = aux;

    uint32_t b = prism_io_cancel_hash(user_tag);
    pthread_mutex_lock(&tbl->mutex);
    e->next = tbl->buckets[b];
    tbl->buckets[b] = e;
    pthread_mutex_unlock(&tbl->mutex);
    return e;
}

static inline int prism_io_cancel_remove_locked(PrismIoCancelTable* tbl, PrismIoCancelEntry* e) {
    uint32_t b = prism_io_cancel_hash(e->user_tag);
    PrismIoCancelEntry** link = &tbl->buckets[b];
    while (*link != NULL) {
        if (*link == e) {
            *link = e->next;
            e->next = NULL;
            return 1;
        }
        link = &(*link)->next;
    }
    return 0;
}

static inline void prism_io_cancel_unregister(PrismIoCancelTable* tbl, PrismIoCancelEntry* e) {
    if (e == NULL) {
        return;
    }
    pthread_mutex_lock(&tbl->mutex);
    int removed = prism_io_cancel_remove_locked(tbl, e);
    pthread_mutex_unlock(&tbl->mutex);
    if (removed) {
        prism_io_cancel_release(e);
    }
}

static inline int prism_io_cancel_is_requested(PrismIoCancelEntry* e) {
    return e != NULL &&
           atomic_load_explicit(&e->cancel_requested, memory_order_acquire) != 0u;
}

static inline int prism_io_cancel_try_start(PrismIoCancelEntry* e) {
    if (e == NULL) {
        return 1;
    }
    uint32_t expected = PRISM_IO_REQ_PENDING;
    if (!atomic_compare_exchange_strong_explicit(
            &e->state,
            &expected,
            PRISM_IO_REQ_RUNNING,
            memory_order_acq_rel,
            memory_order_acquire) ||
        atomic_load_explicit(&e->cancel_requested, memory_order_acquire) != 0u) {
        atomic_store_explicit(&e->state, PRISM_IO_REQ_DONE, memory_order_release);
        return 0;
    }
    return 1;
}

static inline int prism_io_cancel_transition_to_worker(
    PrismIoCancelTable* tbl,
    PrismIoCancelEntry* e
) {
    if (e == NULL) {
        return 1;
    }
    pthread_mutex_lock(&tbl->mutex);
    if (atomic_load_explicit(&e->cancel_requested, memory_order_acquire) != 0u) {
        pthread_mutex_unlock(&tbl->mutex);
        return 0;
    }
    e->external_async = 0u;
    e->aux = NULL;
    atomic_store_explicit(&e->state, PRISM_IO_REQ_PENDING, memory_order_release);
    pthread_mutex_unlock(&tbl->mutex);
    return 1;
}

static inline void prism_io_cancel_finish(
    PrismIoCancelTable* tbl,
    PrismIoCancelEntry* e,
    uint64_t bytes_read,
    int32_t status,
    PrismIoCancelEmitFn emit_fn,
    void* emit_ctx
) {
    if (e == NULL) {
        return;
    }
    atomic_store_explicit(&e->state, PRISM_IO_REQ_DONE, memory_order_release);
    pthread_mutex_lock(&tbl->mutex);
    int removed = prism_io_cancel_remove_locked(tbl, e);
    pthread_mutex_unlock(&tbl->mutex);
    if (removed) {
        prism_io_cancel_release(e);
    }
    if (atomic_exchange_explicit(&e->completion_emitted, 1u, memory_order_acq_rel) == 0u &&
        emit_fn != NULL) {
        if (atomic_load_explicit(&e->cancel_requested, memory_order_acquire) != 0u) {
            emit_fn(e->user_tag, 0u, PRISM_STORAGE_ERR_CANCELLED, emit_ctx);
        } else {
            emit_fn(e->user_tag, bytes_read, status, emit_ctx);
        }
    }
}

static inline int32_t prism_io_cancel_batch(
    PrismIoCancelTable* tbl,
    const uint64_t* user_tags,
    uint32_t count,
    PrismIoCancelActiveCb on_external_cb,
    PrismIoCancelEmitFn emit_fn,
    void* emit_ctx
) {
    if (user_tags == NULL && count > 0u) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    if (count == 0u) {
        return PRISM_STORAGE_OK;
    }

    uint64_t stack_tags[64];
    uint64_t* heap_tags = NULL;
    uint64_t* early_tags = stack_tags;
    uint32_t early_cap = 64u;
    if (count > 64u) {
        heap_tags = (uint64_t*)calloc(count, sizeof(uint64_t));
        if (heap_tags != NULL) {
            early_tags = heap_tags;
            early_cap = count;
        }
    }
    uint32_t early_count = 0u;

    pthread_mutex_lock(&tbl->mutex);
    for (uint32_t i = 0; i < count; ++i) {
        uint64_t tag = user_tags[i];
        uint32_t b = prism_io_cancel_hash(tag);
        PrismIoCancelEntry** link = &tbl->buckets[b];
        while (*link != NULL) {
            PrismIoCancelEntry* cur = *link;
            if (cur->user_tag != tag) {
                link = &cur->next;
                continue;
            }
            atomic_store_explicit(&cur->cancel_requested, 1u, memory_order_release);
            if (cur->external_async != 0u) {
                if (on_external_cb != NULL && cur->aux != NULL) {
                    on_external_cb(cur->aux);
                }
                link = &cur->next;
                continue;
            }
            uint32_t expected = PRISM_IO_REQ_PENDING;
            if (early_count < early_cap &&
                atomic_compare_exchange_strong_explicit(
                    &cur->state,
                    &expected,
                    PRISM_IO_REQ_DONE,
                    memory_order_acq_rel,
                    memory_order_acquire)) {
                if (atomic_exchange_explicit(&cur->completion_emitted, 1u, memory_order_acq_rel) == 0u) {
                    early_tags[early_count++] = cur->user_tag;
                }
                *link = cur->next;
                cur->next = NULL;
                prism_io_cancel_release(cur);
            } else {
                link = &cur->next;
            }
        }
    }
    pthread_mutex_unlock(&tbl->mutex);

    if (emit_fn != NULL) {
        for (uint32_t i = 0; i < early_count; ++i) {
            emit_fn(early_tags[i], 0u, PRISM_STORAGE_ERR_CANCELLED, emit_ctx);
        }
    }
    free(heap_tags);
    return PRISM_STORAGE_OK;
}

static inline int prism_io_pread_exact_cancellable(
    int fd,
    void* dst_ptr,
    uint64_t byte_len,
    uint64_t file_offset,
    PrismIoCancelEntry* cancel_entry,
    uint64_t* out_bytes_read
) {
    uint8_t* dst = (uint8_t*)dst_ptr;
    uint64_t total = 0u;
    while (total < byte_len) {
        if (prism_io_cancel_is_requested(cancel_entry)) {
            *out_bytes_read = 0u;
            return PRISM_STORAGE_ERR_CANCELLED;
        }
        uint64_t rem = byte_len - total;
        size_t chunk = (rem > (uint64_t)PRISM_IO_PREAD_CHUNK)
            ? (size_t)PRISM_IO_PREAD_CHUNK
            : (size_t)rem;
        ssize_t n = pread(fd, dst + total, chunk, (off_t)(file_offset + total));
        if (n > 0) {
            total += (uint64_t)n;
        } else if (n == 0) {
            break;
        } else if (errno == EINTR) {
            continue;
        } else {
            *out_bytes_read = total;
            return PRISM_STORAGE_ERR_IO;
        }
    }
    *out_bytes_read = total;
    return PRISM_STORAGE_OK;
}

#ifdef __cplusplus
}
#endif

#endif /* PRISM_IO_CANCEL_TABLE_H */
