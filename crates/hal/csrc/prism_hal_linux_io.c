#define _GNU_SOURCE

#include <errno.h>
#include <fcntl.h>
#include <limits.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/statfs.h>
#include <sys/syscall.h>
#include <time.h>
#include <unistd.h>

#ifdef __linux__
#include <linux/magic.h>
#include <poll.h>
#include <sys/eventfd.h>
#include <sys/mman.h>
#include <sys/sysmacros.h>
#if defined(__has_include)
#if __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#define PRISM_HAVE_LINUX_IO_URING 1
#endif
#endif
#endif

#include "prism_async_storage.h"

#ifndef SMB2_MAGIC_NUMBER
#define SMB2_MAGIC_NUMBER 0xFE534D42u
#endif
#ifndef CIFS_MAGIC_NUMBER
#define CIFS_MAGIC_NUMBER 0xFF534D42u
#endif
#ifndef SMB_SUPER_MAGIC
#define SMB_SUPER_MAGIC 0x517Bu
#endif
#ifndef NFS_SUPER_MAGIC
#define NFS_SUPER_MAGIC 0x6969u
#endif
#ifndef TMPFS_MAGIC
#define TMPFS_MAGIC 0x01021994u
#endif
#ifndef RAMFS_MAGIC
#define RAMFS_MAGIC 0x858458F6u
#endif
#ifndef FUSE_SUPER_MAGIC
#define FUSE_SUPER_MAGIC 0x65735546u
#endif

#define PRISM_IO_PRIO_COUNT 3u
#define PRISM_URING_ENTRIES 1024u
#define PRISM_LINUX_MAX_READ_CHUNK 0x7ffff000u

#if defined(__GNUC__) || defined(__clang__)
#define PRISM_ATOMIC_LOAD_ACQ_U32(ptr) __atomic_load_n((ptr), __ATOMIC_ACQUIRE)
#define PRISM_ATOMIC_STORE_REL_U32(ptr, val) __atomic_store_n((ptr), (val), __ATOMIC_RELEASE)
#define PRISM_ATOMIC_LOAD_ACQ_I32(ptr) __atomic_load_n((ptr), __ATOMIC_ACQUIRE)
#define PRISM_ATOMIC_STORE_REL_I32(ptr, val) __atomic_store_n((ptr), (val), __ATOMIC_RELEASE)
#else
static inline uint32_t prism_atomic_load_acq_u32(const volatile uint32_t* p) {
    uint32_t v = *p;
    atomic_thread_fence(memory_order_acquire);
    return v;
}
static inline void prism_atomic_store_rel_u32(volatile uint32_t* p, uint32_t v) {
    atomic_thread_fence(memory_order_release);
    *p = v;
}
static inline int prism_atomic_load_acq_i32(const volatile int* p) {
    int v = *p;
    atomic_thread_fence(memory_order_acquire);
    return v;
}
static inline void prism_atomic_store_rel_i32(volatile int* p, int v) {
    atomic_thread_fence(memory_order_release);
    *p = v;
}
#define PRISM_ATOMIC_LOAD_ACQ_U32(ptr) prism_atomic_load_acq_u32(ptr)
#define PRISM_ATOMIC_STORE_REL_U32(ptr, val) prism_atomic_store_rel_u32((ptr), (val))
#define PRISM_ATOMIC_LOAD_ACQ_I32(ptr) prism_atomic_load_acq_i32(ptr)
#define PRISM_ATOMIC_STORE_REL_I32(ptr, val) prism_atomic_store_rel_i32((ptr), (val))
#endif

typedef struct PrismLinuxFileEntry {
    uint64_t handle_id;
    int fd;
    int ref_count;
    struct PrismLinuxFileEntry* next;
} PrismLinuxFileEntry;

typedef struct PrismLinuxReadJob {
    PrismLinuxFileEntry* entry;
    uint64_t file_offset;
    void* dst_ptr;
    uint64_t byte_len;
    uint64_t bytes_done;
    uint64_t user_tag;
    uint32_t priority;
    struct PrismLinuxReadJob* next;
} PrismLinuxReadJob;

static pthread_mutex_t g_linux_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_linux_work_cond = PTHREAD_COND_INITIALIZER;
static pthread_cond_t g_linux_cq_cond = PTHREAD_COND_INITIALIZER;
static pthread_once_t g_linux_cq_cond_once = PTHREAD_ONCE_INIT;
static pthread_once_t g_linux_workers_once = PTHREAD_ONCE_INIT;
static pthread_once_t g_linux_uring_once = PTHREAD_ONCE_INIT;

static void init_linux_cq_cond_once(void) {
#ifdef __linux__
    pthread_condattr_t attr;
    if (pthread_condattr_init(&attr) == 0) {
        if (pthread_condattr_setclock(&attr, CLOCK_MONOTONIC) == 0) {
            pthread_cond_init(&g_linux_cq_cond, &attr);
        }
        pthread_condattr_destroy(&attr);
    }
#endif
}

static PrismLinuxFileEntry* g_linux_files = NULL;
static uint64_t g_linux_next_handle = 1u;

static PrismLinuxReadJob* g_job_head[PRISM_IO_PRIO_COUNT] = { NULL, NULL, NULL };
static PrismLinuxReadJob* g_job_tail[PRISM_IO_PRIO_COUNT] = { NULL, NULL, NULL };

static PrismDirectReadCompletion* g_cq_ring = NULL;
static uint32_t g_cq_cap = 0;
static uint32_t g_cq_head = 0;
static uint32_t g_cq_count = 0;

#if defined(__linux__) && defined(PRISM_HAVE_LINUX_IO_URING)
#ifndef __NR_io_uring_setup
#define __NR_io_uring_setup 425
#endif
#ifndef __NR_io_uring_enter
#define __NR_io_uring_enter 426
#endif
#ifndef __NR_io_uring_register
#define __NR_io_uring_register 427
#endif

typedef struct PrismUringReqCtx {
    PrismLinuxFileEntry* entry;
    uint64_t file_offset;
    void* dst_ptr;
    uint64_t byte_len;
    uint64_t bytes_done;
    uint64_t user_tag;
    uint32_t priority;
} PrismUringReqCtx;

typedef struct PrismUringState {
    int enabled;
    int sq_degraded;
    int ring_fd;
    int wake_efd;
    void* sq_ring_ptr;
    size_t sq_ring_sz;
    void* cq_ring_ptr;
    size_t cq_ring_sz;
    struct io_uring_sqe* sqes;
    size_t sqes_sz;
    uint32_t* sq_head;
    uint32_t* sq_tail;
    uint32_t sq_ring_mask;
    uint32_t sq_ring_entries;
    uint32_t* sq_array;
    uint32_t* cq_head;
    uint32_t* cq_tail;
    uint32_t cq_ring_mask;
    struct io_uring_cqe* cqes;
} PrismUringState;

static pthread_mutex_t g_uring_sq_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_mutex_t g_uring_cq_lock = PTHREAD_MUTEX_INITIALIZER;
static PrismUringState g_uring = {
    0, 0, -1, -1, NULL, 0, NULL, 0, NULL, 0, NULL, NULL, 0, 0, NULL, NULL, NULL, 0, NULL
};

static int sys_io_uring_setup(uint32_t entries, struct io_uring_params* params) {
    return (int)syscall(__NR_io_uring_setup, entries, params);
}

static int sys_io_uring_enter(
    int fd,
    uint32_t to_submit,
    uint32_t min_complete,
    uint32_t flags,
    sigset_t* sig
) {
    return (int)syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, sig, (size_t)0);
}

static int sys_io_uring_register(int fd, unsigned int opcode, void* arg, unsigned int nr_args) {
    return (int)syscall(__NR_io_uring_register, fd, opcode, arg, nr_args);
}

static void init_io_uring_once(void) {
    int wake_efd = eventfd(0, EFD_NONBLOCK | EFD_CLOEXEC);
    if (wake_efd < 0) {
        return;
    }

    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
    int ring_fd = sys_io_uring_setup(PRISM_URING_ENTRIES, &params);
    if (ring_fd < 0) {
        close(wake_efd);
        return;
    }

    size_t sq_ring_sz =
        (size_t)params.sq_off.array + (size_t)params.sq_entries * sizeof(uint32_t);
    size_t cq_ring_sz =
        (size_t)params.cq_off.cqes + (size_t)params.cq_entries * sizeof(struct io_uring_cqe);
    int single_mmap = ((params.features & IORING_FEAT_SINGLE_MMAP) != 0u) ? 1 : 0;
    if (single_mmap) {
        if (cq_ring_sz > sq_ring_sz) {
            sq_ring_sz = cq_ring_sz;
        }
        cq_ring_sz = sq_ring_sz;
    }

    void* sq_ptr = mmap(
        NULL,
        sq_ring_sz,
        PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE,
        ring_fd,
        IORING_OFF_SQ_RING
    );
    if (sq_ptr == MAP_FAILED) {
        close(ring_fd);
        close(wake_efd);
        return;
    }

    void* cq_ptr = sq_ptr;
    if (!single_mmap) {
        cq_ptr = mmap(
            NULL,
            cq_ring_sz,
            PROT_READ | PROT_WRITE,
            MAP_SHARED | MAP_POPULATE,
            ring_fd,
            IORING_OFF_CQ_RING
        );
        if (cq_ptr == MAP_FAILED) {
            munmap(sq_ptr, sq_ring_sz);
            close(ring_fd);
            close(wake_efd);
            return;
        }
    }

    size_t sqes_sz = (size_t)params.sq_entries * sizeof(struct io_uring_sqe);
    struct io_uring_sqe* sqes = (struct io_uring_sqe*)mmap(
        NULL,
        sqes_sz,
        PROT_READ | PROT_WRITE,
        MAP_SHARED | MAP_POPULATE,
        ring_fd,
        IORING_OFF_SQES
    );
    if (sqes == MAP_FAILED) {
        if (!single_mmap) {
            munmap(cq_ptr, cq_ring_sz);
        }
        munmap(sq_ptr, sq_ring_sz);
        close(ring_fd);
        close(wake_efd);
        return;
    }

    if (sys_io_uring_register(ring_fd, IORING_REGISTER_EVENTFD, &wake_efd, 1u) < 0 ||
        (sys_io_uring_enter(ring_fd, 0u, 0u, 0u, NULL) < 0 && errno != EINTR)) {
        munmap(sqes, sqes_sz);
        if (!single_mmap) {
            munmap(cq_ptr, cq_ring_sz);
        }
        munmap(sq_ptr, sq_ring_sz);
        close(ring_fd);
        close(wake_efd);
        return;
    }

    uint8_t* sq_bytes = (uint8_t*)sq_ptr;
    uint8_t* cq_bytes = (uint8_t*)cq_ptr;

    g_uring.ring_fd = ring_fd;
    g_uring.wake_efd = wake_efd;
    g_uring.sq_ring_ptr = sq_ptr;
    g_uring.sq_ring_sz = sq_ring_sz;
    g_uring.cq_ring_ptr = cq_ptr;
    g_uring.cq_ring_sz = cq_ring_sz;
    g_uring.sqes = sqes;
    g_uring.sqes_sz = sqes_sz;
    g_uring.sq_head = (uint32_t*)(sq_bytes + params.sq_off.head);
    g_uring.sq_tail = (uint32_t*)(sq_bytes + params.sq_off.tail);
    g_uring.sq_ring_mask = *(const uint32_t*)(sq_bytes + params.sq_off.ring_mask);
    g_uring.sq_ring_entries = *(const uint32_t*)(sq_bytes + params.sq_off.ring_entries);
    g_uring.sq_array = (uint32_t*)(sq_bytes + params.sq_off.array);
    g_uring.cq_head = (uint32_t*)(cq_bytes + params.cq_off.head);
    g_uring.cq_tail = (uint32_t*)(cq_bytes + params.cq_off.tail);
    g_uring.cq_ring_mask = *(const uint32_t*)(cq_bytes + params.cq_off.ring_mask);
    g_uring.cqes = (struct io_uring_cqe*)(cq_bytes + params.cq_off.cqes);
    PRISM_ATOMIC_STORE_REL_I32(&g_uring.enabled, 1);
}
#endif

static int is_aligned_storage_ptr(const void* ptr) {
    return (((uintptr_t)ptr) % (uintptr_t)PRISM_STORAGE_ALIGN_BYTES) == 0;
}

static int is_aligned_storage_u64(uint64_t val) {
    return (val % (uint64_t)PRISM_STORAGE_ALIGN_BYTES) == 0;
}

static void release_linux_file_entry_locked(PrismLinuxFileEntry* entry) {
    entry->ref_count -= 1;
    if (entry->ref_count <= 0) {
        if (entry->fd >= 0) {
            close(entry->fd);
            entry->fd = -1;
        }
        free(entry);
    }
}

static PrismLinuxFileEntry* lookup_and_retain_linux_file_locked(uint64_t handle_id) {
    for (PrismLinuxFileEntry* cur = g_linux_files; cur != NULL; cur = cur->next) {
        if (cur->handle_id == handle_id) {
            cur->ref_count += 1;
            return cur;
        }
    }
    return NULL;
}

static void signal_wake_eventfd(void) {
#if defined(__linux__) && defined(PRISM_HAVE_LINUX_IO_URING)
    if (PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.enabled) && g_uring.wake_efd >= 0) {
        uint64_t one = 1u;
        ssize_t wr = write(g_uring.wake_efd, &one, sizeof(one));
        (void)wr;
    }
#endif
}

static void drain_wake_eventfd(void) {
#if defined(__linux__) && defined(PRISM_HAVE_LINUX_IO_URING)
    if (g_uring.wake_efd >= 0) {
        uint64_t val = 0;
        for (;;) {
            ssize_t rd = read(g_uring.wake_efd, &val, sizeof(val));
            if (rd > 0) {
                continue;
            }
            if (rd < 0 && errno == EINTR) {
                continue;
            }
            break;
        }
    }
#endif
}

static void push_completion_locked(uint64_t user_tag, uint64_t bytes_read, int32_t status) {
    if (g_cq_count == g_cq_cap) {
        uint32_t new_cap = (g_cq_cap == 0) ? 256u : (g_cq_cap * 2u);
        PrismDirectReadCompletion* new_ring =
            (PrismDirectReadCompletion*)calloc(new_cap, sizeof(PrismDirectReadCompletion));
        if (new_ring == NULL) {
            return;
        }
        for (uint32_t i = 0; i < g_cq_count; ++i) {
            uint32_t idx = (g_cq_head + i) % g_cq_cap;
            new_ring[i] = g_cq_ring[idx];
        }
        free(g_cq_ring);
        g_cq_ring = new_ring;
        g_cq_cap = new_cap;
        g_cq_head = 0;
    }
    uint32_t tail = (g_cq_head + g_cq_count) % g_cq_cap;
    g_cq_ring[tail].user_tag = user_tag;
    g_cq_ring[tail].bytes_read = bytes_read;
    g_cq_ring[tail].status = status;
    g_cq_ring[tail].reserved = 0;
    g_cq_count += 1;
    pthread_cond_broadcast(&g_linux_cq_cond);
    signal_wake_eventfd();
}

static int pread_exact(
    int fd,
    void* dst_ptr,
    uint64_t byte_len,
    uint64_t file_offset,
    uint64_t* out_bytes_read
) {
    uint8_t* dst = (uint8_t*)dst_ptr;
    uint64_t total = 0;
    while (total < byte_len) {
        uint64_t rem = byte_len - total;
        size_t chunk = (rem > (uint64_t)PRISM_LINUX_MAX_READ_CHUNK)
            ? (size_t)PRISM_LINUX_MAX_READ_CHUNK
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

static PrismLinuxReadJob* pop_next_priority_job_locked(void) {
    for (uint32_t tier = 0; tier < PRISM_IO_PRIO_COUNT; ++tier) {
        PrismLinuxReadJob* job = g_job_head[tier];
        if (job != NULL) {
            g_job_head[tier] = job->next;
            if (g_job_head[tier] == NULL) {
                g_job_tail[tier] = NULL;
            }
            job->next = NULL;
            return job;
        }
    }
    return NULL;
}

static void push_priority_job_locked(PrismLinuxReadJob* job) {
    uint32_t tier = (job->priority < PRISM_IO_PRIO_COUNT) ? job->priority : PRISM_IO_PRIO_DUE_PARKED;
    job->next = NULL;
    if (g_job_tail[tier] != NULL) {
        g_job_tail[tier]->next = job;
    } else {
        g_job_head[tier] = job;
    }
    g_job_tail[tier] = job;
}

static void* linux_io_worker_main(void* arg) {
    (void)arg;
    for (;;) {
        pthread_mutex_lock(&g_linux_lock);
        PrismLinuxReadJob* job = NULL;
        while ((job = pop_next_priority_job_locked()) == NULL) {
            pthread_cond_wait(&g_linux_work_cond, &g_linux_lock);
        }
        int fd = job->entry->fd;
        pthread_mutex_unlock(&g_linux_lock);

        uint64_t chunk_bytes = 0;
        uint8_t* dst = (uint8_t*)job->dst_ptr + job->bytes_done;
        uint64_t remain = job->byte_len - job->bytes_done;
        int rc = pread_exact(fd, dst, remain, job->file_offset + job->bytes_done, &chunk_bytes);
        uint64_t total_read = job->bytes_done + chunk_bytes;

        pthread_mutex_lock(&g_linux_lock);
        push_completion_locked(job->user_tag, total_read, rc);
        release_linux_file_entry_locked(job->entry);
        pthread_mutex_unlock(&g_linux_lock);

        free(job);
    }
    return NULL;
}

static void start_linux_workers_once(void) {
    pthread_once(&g_linux_cq_cond_once, init_linux_cq_cond_once);
    for (int i = 0; i < 4; ++i) {
        pthread_t tid;
        if (pthread_create(&tid, NULL, linux_io_worker_main, NULL) == 0) {
            pthread_detach(tid);
        }
    }
}

static void enqueue_fallback_job(
    PrismLinuxFileEntry* entry,
    uint64_t file_offset,
    void* dst_ptr,
    uint64_t byte_len,
    uint64_t bytes_done,
    uint64_t user_tag,
    uint32_t priority
) {
    pthread_once(&g_linux_workers_once, start_linux_workers_once);
    PrismLinuxReadJob* job = (PrismLinuxReadJob*)calloc(1, sizeof(PrismLinuxReadJob));
    if (job == NULL) {
        pthread_mutex_lock(&g_linux_lock);
        push_completion_locked(user_tag, bytes_done, PRISM_STORAGE_ERR_NOMEM);
        release_linux_file_entry_locked(entry);
        pthread_mutex_unlock(&g_linux_lock);
        return;
    }
    job->entry = entry;
    job->file_offset = file_offset;
    job->dst_ptr = dst_ptr;
    job->byte_len = byte_len;
    job->bytes_done = bytes_done;
    job->user_tag = user_tag;
    job->priority = priority;

    pthread_mutex_lock(&g_linux_lock);
    push_priority_job_locked(job);
    pthread_cond_broadcast(&g_linux_work_cond);
    pthread_mutex_unlock(&g_linux_lock);
}

#if defined(__linux__) && defined(PRISM_HAVE_LINUX_IO_URING)
static void uring_fill_read_sqe(struct io_uring_sqe* sqe, PrismUringReqCtx* ctx) {
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_READ;
    sqe->flags = 0;
    sqe->ioprio = 0;
    sqe->fd = ctx->entry->fd;
    sqe->off = ctx->file_offset + ctx->bytes_done;
    sqe->addr = (uint64_t)(uintptr_t)((uint8_t*)ctx->dst_ptr + ctx->bytes_done);
    uint64_t remain = ctx->byte_len - ctx->bytes_done;
    sqe->len = (remain > (uint64_t)PRISM_LINUX_MAX_READ_CHUNK)
        ? PRISM_LINUX_MAX_READ_CHUNK
        : (uint32_t)remain;
    sqe->user_data = (uint64_t)(uintptr_t)ctx;
}

static int uring_submit_one_or_fallback(PrismUringReqCtx* ctx) {
    if (!PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.enabled) ||
        PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.sq_degraded)) {
        return -1;
    }

    pthread_mutex_lock(&g_uring_sq_lock);
    if (!PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.enabled) ||
        PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.sq_degraded)) {
        pthread_mutex_unlock(&g_uring_sq_lock);
        return -1;
    }
    uint32_t head = PRISM_ATOMIC_LOAD_ACQ_U32(g_uring.sq_head);
    uint32_t tail = *g_uring.sq_tail;
    if ((tail - head) >= g_uring.sq_ring_entries) {
        pthread_mutex_unlock(&g_uring_sq_lock);
        return -1;
    }

    uint32_t idx = tail & g_uring.sq_ring_mask;
    uring_fill_read_sqe(&g_uring.sqes[idx], ctx);
    g_uring.sq_array[idx] = idx;
    PRISM_ATOMIC_STORE_REL_U32(g_uring.sq_tail, tail + 1u);

    int rc = 0;
    do {
        rc = sys_io_uring_enter(g_uring.ring_fd, 1u, 0u, 0u, NULL);
    } while (rc < 0 && errno == EINTR);

    pthread_mutex_unlock(&g_uring_sq_lock);

    if (rc < 0) {
        /* sq_tail was already published to the kernel ring; mark SQ degraded and do not free/double-complete ctx. */
        PRISM_ATOMIC_STORE_REL_I32(&g_uring.sq_degraded, 1);
    }
    return 0;
}

typedef struct PrismReapedCqeItem {
    PrismUringReqCtx* ctx;
    int32_t res;
} PrismReapedCqeItem;

static void uring_reap_cqes(void) {
    if (!PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.enabled)) {
        return;
    }

    for (;;) {
        PrismReapedCqeItem batch[64];
        uint32_t batch_len = 0;

        pthread_mutex_lock(&g_uring_cq_lock);
        if (!PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.enabled)) {
            pthread_mutex_unlock(&g_uring_cq_lock);
            return;
        }
        uint32_t head = *g_uring.cq_head;
        uint32_t tail = PRISM_ATOMIC_LOAD_ACQ_U32(g_uring.cq_tail);
        while (head != tail && batch_len < 64u) {
            struct io_uring_cqe* cqe = &g_uring.cqes[head & g_uring.cq_ring_mask];
            batch[batch_len].ctx = (PrismUringReqCtx*)(uintptr_t)cqe->user_data;
            batch[batch_len].res = cqe->res;
            batch_len += 1u;
            head += 1u;
        }
        if (batch_len > 0u) {
            PRISM_ATOMIC_STORE_REL_U32(g_uring.cq_head, head);
        }
        pthread_mutex_unlock(&g_uring_cq_lock);

        if (batch_len == 0u) {
            break;
        }

        for (uint32_t i = 0; i < batch_len; ++i) {
            PrismUringReqCtx* ctx = batch[i].ctx;
            int32_t res = batch[i].res;
            if (ctx == NULL) {
                continue;
            }

            if (res == -EINTR || res == -EAGAIN) {
                if (uring_submit_one_or_fallback(ctx) != 0) {
                    enqueue_fallback_job(
                        ctx->entry,
                        ctx->file_offset,
                        ctx->dst_ptr,
                        ctx->byte_len,
                        ctx->bytes_done,
                        ctx->user_tag,
                        ctx->priority
                    );
                    free(ctx);
                }
                continue;
            }

            if (res == -EINVAL || res == -ENOSYS || res == -EOPNOTSUPP || res == -EPERM) {
                enqueue_fallback_job(
                    ctx->entry,
                    ctx->file_offset,
                    ctx->dst_ptr,
                    ctx->byte_len,
                    ctx->bytes_done,
                    ctx->user_tag,
                    ctx->priority
                );
                free(ctx);
                continue;
            }

            if (res < 0) {
                pthread_mutex_lock(&g_linux_lock);
                push_completion_locked(ctx->user_tag, ctx->bytes_done, PRISM_STORAGE_ERR_IO);
                release_linux_file_entry_locked(ctx->entry);
                pthread_mutex_unlock(&g_linux_lock);
                free(ctx);
                continue;
            }

            if (res == 0) {
                pthread_mutex_lock(&g_linux_lock);
                push_completion_locked(ctx->user_tag, ctx->bytes_done, PRISM_STORAGE_OK);
                release_linux_file_entry_locked(ctx->entry);
                pthread_mutex_unlock(&g_linux_lock);
                free(ctx);
                continue;
            }

            ctx->bytes_done += (uint64_t)res;
            if (ctx->bytes_done < ctx->byte_len) {
                if (uring_submit_one_or_fallback(ctx) != 0) {
                    enqueue_fallback_job(
                        ctx->entry,
                        ctx->file_offset,
                        ctx->dst_ptr,
                        ctx->byte_len,
                        ctx->bytes_done,
                        ctx->user_tag,
                        ctx->priority
                    );
                    free(ctx);
                }
                continue;
            }

            pthread_mutex_lock(&g_linux_lock);
            push_completion_locked(ctx->user_tag, ctx->bytes_done, PRISM_STORAGE_OK);
            release_linux_file_entry_locked(ctx->entry);
            pthread_mutex_unlock(&g_linux_lock);
            free(ctx);
        }
    }
}
#endif

static int linux_open_direct(const char* path_utf8, uint64_t* out_file_handle) {
    if (path_utf8 == NULL || out_file_handle == NULL || path_utf8[0] == '\0') {
        return PRISM_STORAGE_ERR_INVALID;
    }
    *out_file_handle = 0;

    int fd = open(path_utf8, O_RDONLY | O_DIRECT);
    if (fd < 0 && (errno == EINVAL || errno == EOPNOTSUPP)) {
        fd = open(path_utf8, O_RDONLY);
        if (fd >= 0) {
            int fadv_rc = posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            (void)fadv_rc;
        }
    }
    if (fd < 0) {
        return (errno == ENOENT) ? PRISM_STORAGE_ERR_NOT_FOUND : PRISM_STORAGE_ERR_IO;
    }

    struct stat st;
    if (fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        close(fd);
        return PRISM_STORAGE_ERR_INVALID;
    }

    PrismLinuxFileEntry* entry = (PrismLinuxFileEntry*)calloc(1, sizeof(PrismLinuxFileEntry));
    if (entry == NULL) {
        close(fd);
        return PRISM_STORAGE_ERR_NOMEM;
    }
    entry->fd = fd;
    entry->ref_count = 1;

    pthread_mutex_lock(&g_linux_lock);
    uint64_t hid = g_linux_next_handle++;
    entry->handle_id = hid;
    entry->next = g_linux_files;
    g_linux_files = entry;
    pthread_mutex_unlock(&g_linux_lock);

    *out_file_handle = hid;
    return PRISM_STORAGE_OK;
}

static int linux_register_pinned_arena(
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
    pthread_mutex_lock(&g_linux_lock);
    uint64_t aid = g_linux_next_handle++;
    pthread_mutex_unlock(&g_linux_lock);
    *out_arena_handle = aid;
    return PRISM_STORAGE_OK;
}

static int linux_submit_batch_read(const PrismDirectReadReq* reqs, uint32_t count) {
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

#if defined(__linux__) && defined(PRISM_HAVE_LINUX_IO_URING)
    pthread_once(&g_linux_uring_once, init_io_uring_once);
#endif

    pthread_mutex_lock(&g_linux_lock);
    PrismLinuxFileEntry** entries =
        (PrismLinuxFileEntry**)calloc(count, sizeof(PrismLinuxFileEntry*));
    if (entries == NULL) {
        pthread_mutex_unlock(&g_linux_lock);
        return PRISM_STORAGE_ERR_NOMEM;
    }
    for (uint32_t i = 0; i < count; ++i) {
        entries[i] = lookup_and_retain_linux_file_locked(reqs[i].file_handle);
        if (entries[i] == NULL) {
            for (uint32_t j = 0; j < i; ++j) {
                release_linux_file_entry_locked(entries[j]);
            }
            free(entries);
            pthread_mutex_unlock(&g_linux_lock);
            return PRISM_STORAGE_ERR_INVALID;
        }
    }
    pthread_mutex_unlock(&g_linux_lock);

#if defined(__linux__) && defined(PRISM_HAVE_LINUX_IO_URING)
    if (PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.enabled) &&
        !PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.sq_degraded)) {
        PrismUringReqCtx** ctxs =
            (PrismUringReqCtx**)calloc(count, sizeof(PrismUringReqCtx*));
        if (ctxs == NULL) {
            pthread_mutex_lock(&g_linux_lock);
            for (uint32_t i = 0; i < count; ++i) {
                release_linux_file_entry_locked(entries[i]);
            }
            pthread_mutex_unlock(&g_linux_lock);
            free(entries);
            return PRISM_STORAGE_ERR_NOMEM;
        }

        for (uint32_t i = 0; i < count; ++i) {
            ctxs[i] = (PrismUringReqCtx*)calloc(1, sizeof(PrismUringReqCtx));
            if (ctxs[i] == NULL) {
                pthread_mutex_lock(&g_linux_lock);
                for (uint32_t j = 0; j < i; ++j) {
                    free(ctxs[j]);
                }
                for (uint32_t j = 0; j < count; ++j) {
                    release_linux_file_entry_locked(entries[j]);
                }
                pthread_mutex_unlock(&g_linux_lock);
                free(ctxs);
                free(entries);
                return PRISM_STORAGE_ERR_NOMEM;
            }
            ctxs[i]->entry = entries[i];
            ctxs[i]->file_offset = reqs[i].file_offset;
            ctxs[i]->dst_ptr = reqs[i].dst_ptr;
            ctxs[i]->byte_len = reqs[i].byte_len;
            ctxs[i]->bytes_done = 0;
            ctxs[i]->user_tag = reqs[i].user_tag;
            ctxs[i]->priority = reqs[i].priority;
        }

        uint32_t staged_count = 0;

        pthread_mutex_lock(&g_uring_sq_lock);
        if (PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.enabled) &&
            !PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.sq_degraded)) {
            uint32_t head = PRISM_ATOMIC_LOAD_ACQ_U32(g_uring.sq_head);
            uint32_t tail = *g_uring.sq_tail;
            uint32_t sq_avail = (g_uring.sq_ring_entries > (tail - head))
                ? (g_uring.sq_ring_entries - (tail - head))
                : 0u;

            for (uint32_t tier = PRISM_IO_PRIO_DUE_PARKED;
                 tier <= PRISM_IO_PRIO_READ_AHEAD && staged_count < sq_avail;
                 ++tier) {
                for (uint32_t i = 0; i < count && staged_count < sq_avail; ++i) {
                    if (ctxs[i] == NULL || ctxs[i]->priority != tier) {
                        continue;
                    }
                    uint32_t idx = (tail + staged_count) & g_uring.sq_ring_mask;
                    uring_fill_read_sqe(&g_uring.sqes[idx], ctxs[i]);
                    g_uring.sq_array[idx] = idx;
                    staged_count += 1u;
                    ctxs[i] = NULL;
                }
            }

            if (staged_count > 0u) {
                PRISM_ATOMIC_STORE_REL_U32(g_uring.sq_tail, tail + staged_count);
                uint32_t remaining = staged_count;
                while (remaining > 0u) {
                    int enter_rc = sys_io_uring_enter(g_uring.ring_fd, remaining, 0u, 0u, NULL);
                    if (enter_rc < 0) {
                        if (errno == EINTR) {
                            continue;
                        }
                        /* sq_tail is already published: mark ring degraded and never free/double-complete active SQEs. */
                        PRISM_ATOMIC_STORE_REL_I32(&g_uring.sq_degraded, 1);
                        break;
                    }
                    if (enter_rc == 0) {
                        break;
                    }
                    uint32_t consumed = (uint32_t)enter_rc;
                    remaining = (consumed >= remaining) ? 0u : (remaining - consumed);
                }
            }
        }
        pthread_mutex_unlock(&g_uring_sq_lock);

        for (uint32_t tier = PRISM_IO_PRIO_DUE_PARKED; tier <= PRISM_IO_PRIO_READ_AHEAD; ++tier) {
            for (uint32_t i = 0; i < count; ++i) {
                PrismUringReqCtx* rem = ctxs[i];
                if (rem != NULL && rem->priority == tier) {
                    enqueue_fallback_job(
                        rem->entry,
                        rem->file_offset,
                        rem->dst_ptr,
                        rem->byte_len,
                        rem->bytes_done,
                        rem->user_tag,
                        rem->priority
                    );
                    free(rem);
                    ctxs[i] = NULL;
                }
            }
        }

        free(ctxs);
        free(entries);
        return PRISM_STORAGE_OK;
    }
#endif

    pthread_once(&g_linux_workers_once, start_linux_workers_once);
    PrismLinuxReadJob** jobs = (PrismLinuxReadJob**)calloc(count, sizeof(PrismLinuxReadJob*));
    if (jobs == NULL) {
        pthread_mutex_lock(&g_linux_lock);
        for (uint32_t i = 0; i < count; ++i) {
            release_linux_file_entry_locked(entries[i]);
        }
        pthread_mutex_unlock(&g_linux_lock);
        free(entries);
        return PRISM_STORAGE_ERR_NOMEM;
    }
    for (uint32_t i = 0; i < count; ++i) {
        jobs[i] = (PrismLinuxReadJob*)calloc(1, sizeof(PrismLinuxReadJob));
        if (jobs[i] == NULL) {
            pthread_mutex_lock(&g_linux_lock);
            for (uint32_t j = 0; j < i; ++j) {
                free(jobs[j]);
            }
            for (uint32_t j = 0; j < count; ++j) {
                release_linux_file_entry_locked(entries[j]);
            }
            pthread_mutex_unlock(&g_linux_lock);
            free(jobs);
            free(entries);
            return PRISM_STORAGE_ERR_NOMEM;
        }
        jobs[i]->entry = entries[i];
        jobs[i]->file_offset = reqs[i].file_offset;
        jobs[i]->dst_ptr = reqs[i].dst_ptr;
        jobs[i]->byte_len = reqs[i].byte_len;
        jobs[i]->bytes_done = 0;
        jobs[i]->user_tag = reqs[i].user_tag;
        jobs[i]->priority = reqs[i].priority;
    }

    pthread_mutex_lock(&g_linux_lock);
    for (uint32_t i = 0; i < count; ++i) {
        push_priority_job_locked(jobs[i]);
    }
    pthread_cond_broadcast(&g_linux_work_cond);
    pthread_mutex_unlock(&g_linux_lock);

    free(jobs);
    free(entries);
    return PRISM_STORAGE_OK;
}

static int compute_remaining_ms(const struct timespec* deadline) {
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    int64_t sec_diff = (int64_t)deadline->tv_sec - (int64_t)now.tv_sec;
    int64_t nsec_diff = (int64_t)deadline->tv_nsec - (int64_t)now.tv_nsec;
    int64_t total_ms = sec_diff * 1000LL + (nsec_diff + 999999LL) / 1000000LL;
    if (total_ms <= 0) {
        return 0;
    }
    if (total_ms > (int64_t)INT_MAX) {
        return INT_MAX;
    }
    return (int)total_ms;
}

static int linux_poll_completions(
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

    pthread_once(&g_linux_cq_cond_once, init_linux_cq_cond_once);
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

#if defined(__linux__) && defined(PRISM_HAVE_LINUX_IO_URING)
    pthread_once(&g_linux_uring_once, init_io_uring_once);
    for (;;) {
        uring_reap_cqes();

        pthread_mutex_lock(&g_linux_lock);
        if (g_cq_count >= target_wait || timeout_ms == 0 ||
            compute_remaining_ms(&mono_deadline) <= 0) {
            break;
        }
        int efd = g_uring.wake_efd;
        int uring_on = PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.enabled);
        if (!uring_on || efd < 0) {
            int wait_rc = pthread_cond_timedwait(&g_linux_cq_cond, &g_linux_lock, &mono_deadline);
            if (g_cq_count >= target_wait || wait_rc == ETIMEDOUT) {
                break;
            }
            pthread_mutex_unlock(&g_linux_lock);
            continue;
        }
        pthread_mutex_unlock(&g_linux_lock);

        drain_wake_eventfd();
        uring_reap_cqes();

        pthread_mutex_lock(&g_linux_lock);
        if (g_cq_count >= target_wait) {
            break;
        }
        int rem_ms = compute_remaining_ms(&mono_deadline);
        if (rem_ms <= 0) {
            break;
        }
        pthread_mutex_unlock(&g_linux_lock);

        struct pollfd pfd;
        pfd.fd = efd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int prc = poll(&pfd, 1, rem_ms);
        if (prc < 0 && errno != EINTR) {
            pthread_mutex_lock(&g_linux_lock);
            break;
        }
        if (prc > 0 && (pfd.revents & (POLLERR | POLLNVAL)) != 0) {
            pthread_mutex_lock(&g_linux_lock);
            break;
        }
    }
#else
#ifdef __linux__
    pthread_mutex_lock(&g_linux_lock);
    while (g_cq_count < target_wait) {
        if (timeout_ms == 0) {
            break;
        }
        int wait_rc = pthread_cond_timedwait(&g_linux_cq_cond, &g_linux_lock, &mono_deadline);
        if (wait_rc == ETIMEDOUT) {
            break;
        }
    }
#else
    struct timespec real_deadline;
    clock_gettime(CLOCK_REALTIME, &real_deadline);
    real_deadline.tv_sec += (time_t)(timeout_ms / 1000u);
    real_deadline.tv_nsec += add_ns;
    if (real_deadline.tv_nsec >= 1000000000L) {
        real_deadline.tv_sec += 1;
        real_deadline.tv_nsec -= 1000000000L;
    }
    pthread_mutex_lock(&g_linux_lock);
    while (g_cq_count < target_wait) {
        if (timeout_ms == 0) {
            break;
        }
        int wait_rc = pthread_cond_timedwait(&g_linux_cq_cond, &g_linux_lock, &real_deadline);
        if (wait_rc == ETIMEDOUT) {
            break;
        }
    }
#endif
#endif

    uint32_t drain = (g_cq_count < max_count) ? g_cq_count : max_count;
    for (uint32_t i = 0; i < drain; ++i) {
        uint32_t idx = (g_cq_head + i) % g_cq_cap;
        out_completions[i] = g_cq_ring[idx];
    }
    if (drain > 0) {
        g_cq_head = (g_cq_head + drain) % g_cq_cap;
        g_cq_count -= drain;
    }
    pthread_mutex_unlock(&g_linux_lock);

    *out_completed_count = drain;
    return PRISM_STORAGE_OK;
}

static int linux_close_direct(uint64_t file_handle) {
    if (file_handle == 0) {
        return PRISM_STORAGE_ERR_INVALID;
    }
    pthread_mutex_lock(&g_linux_lock);
    PrismLinuxFileEntry* removed = NULL;
    PrismLinuxFileEntry** link = &g_linux_files;
    while (*link != NULL) {
        if ((*link)->handle_id == file_handle) {
            removed = *link;
            *link = removed->next;
            removed->next = NULL;
            break;
        }
        link = &(*link)->next;
    }
    if (removed != NULL) {
        release_linux_file_entry_locked(removed);
    }
    pthread_mutex_unlock(&g_linux_lock);

    return (removed != NULL) ? PRISM_STORAGE_OK : PRISM_STORAGE_ERR_NOT_FOUND;
}

static int read_sysfs_small(const char* sysfs_path, char* buf, size_t cap) {
    FILE* f = fopen(sysfs_path, "r");
    if (f == NULL) {
        return -1;
    }
    size_t n = fread(buf, 1, cap - 1, f);
    fclose(f);
    buf[n] = '\0';
    return 0;
}

static int resolve_existing_path(const char* path_utf8, struct stat* out_st, struct statfs* out_sfs) {
    char candidate[PATH_MAX];
    size_t len = strlen(path_utf8);
    if (len == 0 || len >= sizeof(candidate)) {
        return -1;
    }
    memcpy(candidate, path_utf8, len + 1);

    for (int depth = 0; depth < 64; ++depth) {
        if (stat(candidate, out_st) == 0 && statfs(candidate, out_sfs) == 0) {
            return 0;
        }
        if (errno != ENOENT && errno != ENOTDIR) {
            return -1;
        }
        char* slash = strrchr(candidate, '/');
        if (slash == NULL) {
            if (stat(".", out_st) == 0 && statfs(".", out_sfs) == 0) {
                return 0;
            }
            return -1;
        }
        if (slash == candidate) {
            candidate[1] = '\0';
            if (stat(candidate, out_st) == 0 && statfs(candidate, out_sfs) == 0) {
                return 0;
            }
            return -1;
        }
        *slash = '\0';
    }
    return -1;
}

static int probe_io_uring_supported(void) {
#if defined(__linux__) && defined(PRISM_HAVE_LINUX_IO_URING)
    pthread_once(&g_linux_uring_once, init_io_uring_once);
    return (PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.enabled) &&
            !PRISM_ATOMIC_LOAD_ACQ_I32(&g_uring.sq_degraded)) ? 1 : 0;
#else
    return 0;
#endif
}

static int linux_probe_storage_tier(const char* path_utf8, PrismStorageProbeInfo* out_info) {
    if (path_utf8 == NULL || out_info == NULL || path_utf8[0] == '\0') {
        return PRISM_STORAGE_ERR_INVALID;
    }
    memset(out_info, 0, sizeof(*out_info));
    out_info->abi_version = PRISM_STORAGE_ABI_VERSION;
    out_info->tier_kind = PRISM_STORAGE_TIER_UNKNOWN;
    out_info->sector_size_bytes = 4096u;
    out_info->supports_direct_storage = (uint32_t)probe_io_uring_supported();

    struct stat st;
    struct statfs sfs;
    if (resolve_existing_path(path_utf8, &st, &sfs) != 0) {
        return (errno == ENOENT) ? PRISM_STORAGE_ERR_NOT_FOUND : PRISM_STORAGE_ERR_IO;
    }

    if (sfs.f_bsize > 0) {
        out_info->sector_size_bytes = (uint32_t)sfs.f_bsize;
    }

    uint64_t fs_magic = (uint64_t)sfs.f_type;
    if (fs_magic == SMB2_MAGIC_NUMBER || fs_magic == CIFS_MAGIC_NUMBER ||
        fs_magic == SMB_SUPER_MAGIC || fs_magic == NFS_SUPER_MAGIC) {
        out_info->is_network_mount = 1;
        out_info->tier_kind = PRISM_STORAGE_TIER_NETWORK_SHARE;
        out_info->supports_direct_io = 0;
        out_info->est_seq_read_mbps = 150.0;
        snprintf(
            out_info->fs_type,
            sizeof(out_info->fs_type),
            "%s",
            (fs_magic == NFS_SUPER_MAGIC) ? "nfs" : "smb_cifs"
        );
        return PRISM_STORAGE_OK;
    }

    if (fs_magic == TMPFS_MAGIC || fs_magic == RAMFS_MAGIC) {
        snprintf(out_info->fs_type, sizeof(out_info->fs_type), "tmpfs");
        out_info->supports_direct_io = 0;
        out_info->tier_kind = PRISM_STORAGE_TIER_UNKNOWN;
        return PRISM_STORAGE_OK;
    }

    snprintf(out_info->fs_type, sizeof(out_info->fs_type), "linux_fs");
    if (fs_magic == FUSE_SUPER_MAGIC) {
        snprintf(out_info->fs_type, sizeof(out_info->fs_type), "fuse");
    }
    out_info->supports_direct_io = 1;

    unsigned int maj = major(st.st_dev);
    unsigned int min = minor(st.st_dev);
    char sysfs_path[256];
    char val_buf[128];
    val_buf[0] = '\0';

    snprintf(sysfs_path, sizeof(sysfs_path), "/sys/dev/block/%u:%u/queue/logical_block_size", maj, min);
    if (read_sysfs_small(sysfs_path, val_buf, sizeof(val_buf)) != 0) {
        snprintf(
            sysfs_path, sizeof(sysfs_path), "/sys/dev/block/%u:%u/../queue/logical_block_size", maj, min);
        (void)read_sysfs_small(sysfs_path, val_buf, sizeof(val_buf));
    }
    unsigned long lbs = strtoul(val_buf, NULL, 10);
    if (lbs >= 512ul && lbs <= 65536ul) {
        out_info->sector_size_bytes = (uint32_t)lbs;
    }

    val_buf[0] = '\0';
    snprintf(sysfs_path, sizeof(sysfs_path), "/sys/dev/block/%u:%u/queue/rotational", maj, min);
    if (read_sysfs_small(sysfs_path, val_buf, sizeof(val_buf)) != 0) {
        snprintf(sysfs_path, sizeof(sysfs_path), "/sys/dev/block/%u:%u/../queue/rotational", maj, min);
        (void)read_sysfs_small(sysfs_path, val_buf, sizeof(val_buf));
    }

    if (val_buf[0] == '1') {
        out_info->is_rotational = 1;
        out_info->tier_kind = PRISM_STORAGE_TIER_HDD_ROTATIONAL;
        out_info->est_seq_read_mbps = 180.0;
        return PRISM_STORAGE_OK;
    }

    if (val_buf[0] == '0') {
        char link_src[128];
        char link_dst[PATH_MAX];
        snprintf(link_src, sizeof(link_src), "/sys/dev/block/%u:%u", maj, min);
        if (realpath(link_src, link_dst) != NULL && strstr(link_dst, "/nvme") != NULL) {
            out_info->tier_kind = PRISM_STORAGE_TIER_NVME_LOCAL;
            out_info->est_seq_read_mbps = 6500.0;
        } else {
            out_info->tier_kind = PRISM_STORAGE_TIER_SATA_SSD;
            out_info->est_seq_read_mbps = 550.0;
        }
    }

    return PRISM_STORAGE_OK;
}

static const PrismAsyncStorageVTable g_linux_storage_vtable = {
    PRISM_STORAGE_ABI_VERSION,
    0u,
    linux_open_direct,
    linux_register_pinned_arena,
    linux_submit_batch_read,
    linux_poll_completions,
    linux_close_direct,
    linux_probe_storage_tier
};

const PrismAsyncStorageVTable* prism_hal_async_storage_vtable(void) {
    return &g_linux_storage_vtable;
}
