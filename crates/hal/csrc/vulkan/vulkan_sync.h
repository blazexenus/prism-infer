#ifndef PRISM_VULKAN_SYNC_H
#define PRISM_VULKAN_SYNC_H

/*
 * Cross-platform mutex hierarchy & atomic readiness helpers for `prism_hal_vulkan`.
 *
 * Lock acquisition order (strictly acyclic to prevent deadlock):
 *   1. Per-model lock (`VkGraphModel.model_lock`) -> protects command recording & per-model state.
 *   2. Device/global lock (`g_vk_dev_mutex`)      -> protects g_vk init, buffer table, staging, pipelines.
 *   3. Model registry lock (`g_vk_models_mutex`)  -> protects g_vk_graph_models[] slot & ref_count.
 *   4. Queue lock (`g_vk_queue_mutex`)            -> held only around vkQueueSubmit / wait-idle drain.
 *
 * Note: vk_graph_acquire_model unlocks g_vk_models_mutex before taking model_lock, and
 * vk_graph_create releases g_vk_dev_mutex before taking model_lock (Phase 2).
 */

#ifdef _WIN32
#define PRISM_VK_EXPORT __declspec(dllexport)
typedef CRITICAL_SECTION PrismVkMutex;
static INIT_ONCE g_vk_mutex_once = INIT_ONCE_STATIC_INIT;
static PrismVkMutex g_vk_dev_mutex;
static PrismVkMutex g_vk_queue_mutex;
static PrismVkMutex g_vk_models_mutex;

static BOOL CALLBACK vk_init_mutex_cb(PINIT_ONCE once, PVOID p, PVOID* c) {
    (void)once; (void)p; (void)c;
    InitializeCriticalSection(&g_vk_dev_mutex);
    InitializeCriticalSection(&g_vk_queue_mutex);
    InitializeCriticalSection(&g_vk_models_mutex);
    return TRUE;
}
static void vk_ensure_global_mutexes(void) {
    InitOnceExecuteOnce(&g_vk_mutex_once, vk_init_mutex_cb, NULL, NULL);
}
static void vk_dev_lock(void) { vk_ensure_global_mutexes(); EnterCriticalSection(&g_vk_dev_mutex); }
static void vk_dev_unlock(void) { LeaveCriticalSection(&g_vk_dev_mutex); }
static void vk_queue_lock(void) { vk_ensure_global_mutexes(); EnterCriticalSection(&g_vk_queue_mutex); }
static void vk_queue_unlock(void) { LeaveCriticalSection(&g_vk_queue_mutex); }
static void vk_models_lock(void) { vk_ensure_global_mutexes(); EnterCriticalSection(&g_vk_models_mutex); }
static void vk_models_unlock(void) { LeaveCriticalSection(&g_vk_models_mutex); }
static int vk_mutex_init(PrismVkMutex* m) { InitializeCriticalSection(m); return 0; }
static void vk_mutex_destroy(PrismVkMutex* m) { DeleteCriticalSection(m); }
static void vk_mutex_lock(PrismVkMutex* m) { EnterCriticalSection(m); }
static void vk_mutex_unlock(PrismVkMutex* m) { LeaveCriticalSection(m); }
#else
#include <pthread.h>
#if defined(__GNUC__) || defined(__clang__)
#define PRISM_VK_EXPORT __attribute__((visibility("default")))
#else
#define PRISM_VK_EXPORT
#endif
typedef pthread_mutex_t PrismVkMutex;
static PrismVkMutex g_vk_dev_mutex = PTHREAD_MUTEX_INITIALIZER;
static PrismVkMutex g_vk_queue_mutex = PTHREAD_MUTEX_INITIALIZER;
static PrismVkMutex g_vk_models_mutex = PTHREAD_MUTEX_INITIALIZER;

static void vk_dev_lock(void) { pthread_mutex_lock(&g_vk_dev_mutex); }
static void vk_dev_unlock(void) { pthread_mutex_unlock(&g_vk_dev_mutex); }
static void vk_queue_lock(void) { pthread_mutex_lock(&g_vk_queue_mutex); }
static void vk_queue_unlock(void) { pthread_mutex_unlock(&g_vk_queue_mutex); }
static void vk_models_lock(void) { pthread_mutex_lock(&g_vk_models_mutex); }
static void vk_models_unlock(void) { pthread_mutex_unlock(&g_vk_models_mutex); }
static int vk_mutex_init(PrismVkMutex* m) { return (pthread_mutex_init(m, NULL) == 0) ? 0 : -1; }
static void vk_mutex_destroy(PrismVkMutex* m) { (void)pthread_mutex_destroy(m); }
static void vk_mutex_lock(PrismVkMutex* m) { (void)pthread_mutex_lock(m); }
static void vk_mutex_unlock(PrismVkMutex* m) { (void)pthread_mutex_unlock(m); }
#endif

static inline int vk_atomic_load_int(volatile int* p) {
#if defined(_MSC_VER)
    _Static_assert(sizeof(int) == sizeof(long), "int/long size mismatch for Interlocked");
    return (int)InterlockedOr((volatile long*)p, 0L);
#elif defined(__GNUC__) || defined(__clang__)
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
#else
    return *p;
#endif
}

static inline void vk_atomic_store_int(volatile int* p, int val) {
#if defined(_MSC_VER)
    _Static_assert(sizeof(int) == sizeof(long), "int/long size mismatch for Interlocked");
    (void)InterlockedExchange((volatile long*)p, (long)val);
#elif defined(__GNUC__) || defined(__clang__)
    __atomic_store_n(p, val, __ATOMIC_RELEASE);
#else
    *p = val;
#endif
}

#endif /* PRISM_VULKAN_SYNC_H */
