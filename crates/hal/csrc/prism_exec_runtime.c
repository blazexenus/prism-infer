#if !defined(_WIN32) && !defined(_POSIX_C_SOURCE)
#define _POSIX_C_SOURCE 200809L
#endif

#include "prism_hal.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
typedef CRITICAL_SECTION PrismRtMutex;
typedef CONDITION_VARIABLE PrismRtCond;
static INIT_ONCE g_rt_init_once = INIT_ONCE_STATIC_INIT;
static PrismRtMutex g_rt_mutex;
static BOOL CALLBACK rt_init_win_cb(PINIT_ONCE once, PVOID param, PVOID* ctx) {
    (void)once; (void)param; (void)ctx;
    InitializeCriticalSection(&g_rt_mutex);
    return TRUE;
}
static void rt_global_lock(void) {
    InitOnceExecuteOnce(&g_rt_init_once, rt_init_win_cb, NULL, NULL);
    EnterCriticalSection(&g_rt_mutex);
}
static void rt_global_unlock(void) { LeaveCriticalSection(&g_rt_mutex); }
static void rt_mutex_init(PrismRtMutex* m) { InitializeCriticalSection(m); }
static void rt_mutex_destroy(PrismRtMutex* m) { DeleteCriticalSection(m); }
static void rt_mutex_lock(PrismRtMutex* m) { EnterCriticalSection(m); }
static void rt_mutex_unlock(PrismRtMutex* m) { LeaveCriticalSection(m); }
static void rt_cond_init(PrismRtCond* c) { InitializeConditionVariable(c); }
static void rt_cond_destroy(PrismRtCond* c) { (void)c; }
static void rt_cond_wait(PrismRtCond* c, PrismRtMutex* m) { SleepConditionVariableCS(c, m, INFINITE); }
static void rt_cond_broadcast(PrismRtCond* c) { WakeAllConditionVariable(c); }
static uint64_t rt_entropy_seed(void) {
    LARGE_INTEGER ctr;
    QueryPerformanceCounter(&ctr);
    return ((uint64_t)GetCurrentProcessId() << 32) ^ (uint64_t)ctr.QuadPart;
}
#else
#include <pthread.h>
#include <time.h>
#include <unistd.h>
typedef pthread_mutex_t PrismRtMutex;
typedef pthread_cond_t PrismRtCond;
static pthread_mutex_t g_rt_mutex = PTHREAD_MUTEX_INITIALIZER;
static void rt_global_lock(void) { pthread_mutex_lock(&g_rt_mutex); }
static void rt_global_unlock(void) { pthread_mutex_unlock(&g_rt_mutex); }
static void rt_mutex_init(PrismRtMutex* m) { pthread_mutex_init(m, NULL); }
static void rt_mutex_destroy(PrismRtMutex* m) { pthread_mutex_destroy(m); }
static void rt_mutex_lock(PrismRtMutex* m) { pthread_mutex_lock(m); }
static void rt_mutex_unlock(PrismRtMutex* m) { pthread_mutex_unlock(m); }
static void rt_cond_init(PrismRtCond* c) { pthread_cond_init(c, NULL); }
static void rt_cond_destroy(PrismRtCond* c) { pthread_cond_destroy(c); }
static void rt_cond_wait(PrismRtCond* c, PrismRtMutex* m) { pthread_cond_wait(c, m); }
static void rt_cond_broadcast(PrismRtCond* c) { pthread_cond_broadcast(c); }
static uint64_t rt_entropy_seed(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ((uint64_t)getpid() << 32) ^ ((uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec);
}
#endif

#define PRISM_EXEC_MAX_OPS 65536u
#define PRISM_EXEC_MAX_PLANS 1024u
#define PRISM_COMM_MAX_RANKS 64
#define PRISM_COMM_MAX_GROUPS 256u
#define PRISM_COMM_MAX_HANDLES 1024u

typedef struct PrismCompiledPlanEntry {
    uint64_t handle;
    const PrismHalVTable* vtable;
    uint32_t num_layers;
    uint32_t gemm_crossover;
    uint32_t num_ops;
    PrismExecOpDesc* ops;
} PrismCompiledPlanEntry;

typedef struct PrismSharedCommGroup {
    uint8_t uid[16];
    int32_t nranks;
    int32_t ref_count;
    uint64_t registered_mask;
    PrismRtMutex mutex;
    PrismRtCond cond;
    int32_t arrived;
    uint64_t generation;
    int32_t epoch_op;
    int32_t epoch_err;
    size_t expected_len;
    float* rank_inouts[PRISM_COMM_MAX_RANKS];
    const float* gather_ins[PRISM_COMM_MAX_RANKS];
    float* gather_outs[PRISM_COMM_MAX_RANKS];
    float* staging;
    size_t staging_cap;
} PrismSharedCommGroup;

typedef struct PrismCommRankEntry {
    uint64_t handle;
    PrismSharedCommGroup* group;
    int32_t rank;
    int32_t dev_id;
} PrismCommRankEntry;

static PrismCompiledPlanEntry* g_exec_plans[PRISM_EXEC_MAX_PLANS];
static uint64_t g_next_plan_handle = 1u;
static PrismSharedCommGroup* g_comm_groups[PRISM_COMM_MAX_GROUPS];
static PrismCommRankEntry* g_comm_handles[PRISM_COMM_MAX_HANDLES];
static uint64_t g_next_comm_handle = 1u;
static uint64_t g_uid_seq = 1u;

static uint64_t rt_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ull;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static int ensure_staging_f32(PrismSharedCommGroup* g, size_t elems) {
    if (elems <= g->staging_cap && g->staging != NULL) return PRISM_HAL_OK;
    if (elems > ((size_t)-1) / sizeof(float)) return PRISM_HAL_ERR_NOMEM;
    float* next = (float*)realloc(g->staging, elems * sizeof(float));
    if (!next) return PRISM_HAL_ERR_NOMEM;
    g->staging = next;
    g->staging_cap = elems;
    return PRISM_HAL_OK;
}

static PrismCommRankEntry* comm_lookup_unlocked(uint64_t comm_handle) {
    for (size_t i = 0; i < PRISM_COMM_MAX_HANDLES; ++i) {
        if (g_comm_handles[i] && g_comm_handles[i]->handle == comm_handle) {
            return g_comm_handles[i];
        }
    }
    return NULL;
}

int prism_hal_comm_generate_uid(uint8_t out_uid_16b[16]) {
    if (!out_uid_16b) return PRISM_HAL_ERR_INVALID;
    rt_global_lock();
    uint64_t seq = g_uid_seq++;
    rt_global_unlock();
    uint64_t seed = rt_entropy_seed();
    uint64_t hi = rt_splitmix64(seed ^ seq);
    uint64_t lo = rt_splitmix64(seed + (seq * 0xD6E8FEB86659FD93ull));
    for (int i = 0; i < 8; ++i) {
        out_uid_16b[i] = (uint8_t)((hi >> ((7 - i) * 8)) & 0xFFu);
        out_uid_16b[8 + i] = (uint8_t)((lo >> ((7 - i) * 8)) & 0xFFu);
    }
    out_uid_16b[6] = (uint8_t)((out_uid_16b[6] & 0x0Fu) | 0x40u);
    out_uid_16b[8] = (uint8_t)((out_uid_16b[8] & 0x3Fu) | 0x80u);
    return PRISM_HAL_OK;
}

int prism_hal_comm_init_rank(
    uint64_t* out_comm_handle, int32_t nranks, const uint8_t uid_16b[16], int32_t rank, int32_t dev_id
) {
    if (!out_comm_handle || !uid_16b || nranks < 1 || nranks > PRISM_COMM_MAX_RANKS ||
        rank < 0 || rank >= nranks || dev_id < 0) {
        return PRISM_HAL_ERR_INVALID;
    }
    *out_comm_handle = 0u;
    rt_global_lock();
    PrismSharedCommGroup* group = NULL;
    size_t free_group = PRISM_COMM_MAX_GROUPS;
    for (size_t i = 0; i < PRISM_COMM_MAX_GROUPS; ++i) {
        if (g_comm_groups[i]) {
            if (memcmp(g_comm_groups[i]->uid, uid_16b, 16) == 0) {
                group = g_comm_groups[i];
                break;
            }
        } else if (free_group == PRISM_COMM_MAX_GROUPS) {
            free_group = i;
        }
    }
    uint64_t rank_bit = 1ull << (uint32_t)rank;
    int created_group = 0;
    if (!group) {
        if (free_group == PRISM_COMM_MAX_GROUPS) { rt_global_unlock(); return PRISM_HAL_ERR_NOMEM; }
        group = (PrismSharedCommGroup*)calloc(1u, sizeof(PrismSharedCommGroup));
        if (!group) { rt_global_unlock(); return PRISM_HAL_ERR_NOMEM; }
        memcpy(group->uid, uid_16b, 16);
        group->nranks = nranks;
        rt_mutex_init(&group->mutex);
        rt_cond_init(&group->cond);
        g_comm_groups[free_group] = group;
        created_group = 1;
    } else if (group->nranks != nranks || (group->registered_mask & rank_bit) != 0ull) {
        rt_global_unlock();
        return PRISM_HAL_ERR_INVALID;
    }

    size_t free_slot = PRISM_COMM_MAX_HANDLES;
    for (size_t i = 0; i < PRISM_COMM_MAX_HANDLES; ++i) {
        if (!g_comm_handles[i]) { free_slot = i; break; }
    }
    PrismCommRankEntry* entry = (free_slot < PRISM_COMM_MAX_HANDLES)
        ? (PrismCommRankEntry*)calloc(1u, sizeof(PrismCommRankEntry)) : NULL;
    if (!entry) {
        if (created_group) {
            g_comm_groups[free_group] = NULL;
            rt_cond_destroy(&group->cond);
            rt_mutex_destroy(&group->mutex);
            free(group);
        }
        rt_global_unlock();
        return PRISM_HAL_ERR_NOMEM;
    }

    uint64_t handle = g_next_comm_handle++;
    if (handle == 0u) handle = g_next_comm_handle++;
    entry->handle = handle;
    entry->group = group;
    entry->rank = rank;
    entry->dev_id = dev_id;
    group->ref_count += 1;
    group->registered_mask |= rank_bit;
    g_comm_handles[free_slot] = entry;
    rt_global_unlock();
    *out_comm_handle = handle;
    return PRISM_HAL_OK;
}

void prism_hal_comm_destroy(uint64_t comm_handle) {
    if (comm_handle == 0u) return;
    rt_global_lock();
    PrismCommRankEntry* entry = NULL;
    for (size_t i = 0; i < PRISM_COMM_MAX_HANDLES; ++i) {
        if (g_comm_handles[i] && g_comm_handles[i]->handle == comm_handle) {
            entry = g_comm_handles[i];
            g_comm_handles[i] = NULL;
            break;
        }
    }
    if (entry) {
        PrismSharedCommGroup* group = entry->group;
        free(entry);
        if (group && --group->ref_count <= 0) {
            for (size_t i = 0; i < PRISM_COMM_MAX_GROUPS; ++i) {
                if (g_comm_groups[i] == group) { g_comm_groups[i] = NULL; break; }
            }
            rt_cond_destroy(&group->cond);
            rt_mutex_destroy(&group->mutex);
            free(group->staging);
            free(group);
        }
    }
    rt_global_unlock();
}

static int comm_fetch_group(uint64_t handle, PrismSharedCommGroup** out_g, int32_t* out_rank, int32_t* out_n) {
    rt_global_lock();
    PrismCommRankEntry* entry = comm_lookup_unlocked(handle);
    if (!entry || !entry->group) {
        rt_global_unlock();
        return PRISM_HAL_ERR_INVALID;
    }
    *out_g = entry->group;
    *out_rank = entry->rank;
    *out_n = entry->group->nranks;
    rt_global_unlock();
    return PRISM_HAL_OK;
}

int prism_hal_comm_all_reduce_sum_f32(uint64_t comm_handle, float* inout, size_t len) {
    if (comm_handle == 0u || !inout || len == 0u) return PRISM_HAL_ERR_INVALID;
    PrismSharedCommGroup* g = NULL;
    int32_t rank = 0, nranks = 0;
    if (comm_fetch_group(comm_handle, &g, &rank, &nranks) != PRISM_HAL_OK) return PRISM_HAL_ERR_INVALID;
    if (nranks == 1) return PRISM_HAL_OK;

    rt_mutex_lock(&g->mutex);
    uint64_t my_gen = g->generation;
    if (g->arrived == 0) {
        g->epoch_op = 1; g->epoch_err = PRISM_HAL_OK; g->expected_len = len;
    } else if (g->epoch_op != 1 || g->expected_len != len) {
        g->epoch_err = PRISM_HAL_ERR_INVALID;
    }
    g->rank_inouts[rank] = inout;
    g->arrived += 1;

    int rc = PRISM_HAL_OK;
    if (g->arrived < nranks) {
        while (g->generation == my_gen) rt_cond_wait(&g->cond, &g->mutex);
        rc = g->epoch_err;
    } else {
        rc = g->epoch_err;
        if (rc == PRISM_HAL_OK) rc = ensure_staging_f32(g, len);
        if (rc == PRISM_HAL_OK) {
            memset(g->staging, 0, len * sizeof(float));
            for (int32_t r = 0; r < nranks; ++r) {
                const float* src = g->rank_inouts[r];
                if (!src) { rc = PRISM_HAL_ERR_COMM; break; }
                for (size_t i = 0; i < len; ++i) g->staging[i] += src[i];
            }
            if (rc == PRISM_HAL_OK) {
                for (int32_t r = 0; r < nranks; ++r) memcpy(g->rank_inouts[r], g->staging, len * sizeof(float));
            }
        }
        g->epoch_err = rc;
        g->arrived = 0;
        g->generation += 1u;
        rt_cond_broadcast(&g->cond);
    }
    rt_mutex_unlock(&g->mutex);
    return rc;
}

int prism_hal_comm_all_gather_f32(
    uint64_t comm_handle, const float* in_local, float* out_gathered, size_t local_len
) {
    if (comm_handle == 0u || !in_local || !out_gathered || local_len == 0u) return PRISM_HAL_ERR_INVALID;
    PrismSharedCommGroup* g = NULL;
    int32_t rank = 0, nranks = 0;
    if (comm_fetch_group(comm_handle, &g, &rank, &nranks) != PRISM_HAL_OK) return PRISM_HAL_ERR_INVALID;
    if (local_len > ((size_t)-1) / (size_t)nranks) return PRISM_HAL_ERR_NOMEM;
    if (nranks == 1) {
        if (out_gathered != in_local) memcpy(out_gathered, in_local, local_len * sizeof(float));
        return PRISM_HAL_OK;
    }

    rt_mutex_lock(&g->mutex);
    uint64_t my_gen = g->generation;
    if (g->arrived == 0) {
        g->epoch_op = 2; g->epoch_err = PRISM_HAL_OK; g->expected_len = local_len;
    } else if (g->epoch_op != 2 || g->expected_len != local_len) {
        g->epoch_err = PRISM_HAL_ERR_INVALID;
    }
    g->gather_ins[rank] = in_local;
    g->gather_outs[rank] = out_gathered;
    g->arrived += 1;

    int rc = PRISM_HAL_OK;
    if (g->arrived < nranks) {
        while (g->generation == my_gen) rt_cond_wait(&g->cond, &g->mutex);
        rc = g->epoch_err;
    } else {
        rc = g->epoch_err;
        size_t total_len = (size_t)nranks * local_len;
        if (rc == PRISM_HAL_OK) rc = ensure_staging_f32(g, total_len);
        if (rc == PRISM_HAL_OK) {
            for (int32_t r = 0; r < nranks; ++r) {
                if (!g->gather_ins[r] || !g->gather_outs[r]) { rc = PRISM_HAL_ERR_COMM; break; }
                memcpy(g->staging + ((size_t)r * local_len), g->gather_ins[r], local_len * sizeof(float));
            }
            if (rc == PRISM_HAL_OK) {
                for (int32_t r = 0; r < nranks; ++r) {
                    memcpy(g->gather_outs[r], g->staging, total_len * sizeof(float));
                }
            }
        }
        g->epoch_err = rc;
        g->arrived = 0;
        g->generation += 1u;
        rt_cond_broadcast(&g->cond);
    }
    rt_mutex_unlock(&g->mutex);
    return rc;
}

int prism_exec_plan_compile_with_vtable(
    const PrismHalVTable* vtable, const PrismExecPlanDesc* desc, uint64_t* out_plan_handle
) {
    if (!vtable || !desc || !out_plan_handle) return PRISM_HAL_ERR_INVALID;
    *out_plan_handle = 0u;
    if (desc->abi_version != PRISM_HAL_ABI_VERSION) return PRISM_HAL_ERR_ABI_MISMATCH;
    if (desc->num_ops == 0u || desc->num_ops > PRISM_EXEC_MAX_OPS || !desc->ops) return PRISM_HAL_ERR_INVALID;
    for (uint32_t i = 0; i < desc->num_ops; ++i) {
        if (desc->ops[i].op_kind > (uint32_t)PRISM_EXEC_OP_MTP_DRAFT_STEP) return PRISM_HAL_ERR_INVALID;
    }
    PrismCompiledPlanEntry* plan = (PrismCompiledPlanEntry*)calloc(1u, sizeof(PrismCompiledPlanEntry));
    if (!plan) return PRISM_HAL_ERR_NOMEM;
    plan->ops = (PrismExecOpDesc*)malloc((size_t)desc->num_ops * sizeof(PrismExecOpDesc));
    if (!plan->ops) { free(plan); return PRISM_HAL_ERR_NOMEM; }
    memcpy(plan->ops, desc->ops, (size_t)desc->num_ops * sizeof(PrismExecOpDesc));
    plan->vtable = vtable;
    plan->num_layers = desc->num_layers;
    plan->gemm_crossover = desc->gemm_crossover;
    plan->num_ops = desc->num_ops;

    rt_global_lock();
    size_t slot = PRISM_EXEC_MAX_PLANS;
    for (size_t i = 0; i < PRISM_EXEC_MAX_PLANS; ++i) {
        if (!g_exec_plans[i]) { slot = i; break; }
    }
    if (slot == PRISM_EXEC_MAX_PLANS) {
        rt_global_unlock();
        free(plan->ops); free(plan);
        return PRISM_HAL_ERR_NOMEM;
    }
    uint64_t handle = g_next_plan_handle++;
    if (handle == 0u) handle = g_next_plan_handle++;
    plan->handle = handle;
    g_exec_plans[slot] = plan;
    rt_global_unlock();
    *out_plan_handle = handle;
    return PRISM_HAL_OK;
}

static void seed_hidden_out(const PrismExecStepArgs* args, size_t total_elems, int* has_written_out) {
    if (!(*has_written_out) && args->hidden_in && args->hidden_in != args->hidden_out) {
        memcpy(args->hidden_out, args->hidden_in, total_elems * sizeof(float));
        *has_written_out = 1;
    }
}

static int exec_run_rmsnorm_step(
    const PrismHalVTable* vt, const PrismExecOpDesc* op, const PrismExecStepArgs* args, const float* src, float eps
) {
    if (!vt->rmsnorm_f32) return PRISM_HAL_ERR_UNSUPPORTED;
    float stack_w[256];
    float* alloc_w = NULL;
    const float* weight_ptr = args->norm_weight;
    if (!weight_ptr || (op->flags & PRISM_EXEC_FLAG_UNIT_OFFSET) != 0u) {
        float* tmp = (args->dim <= 256u) ? stack_w : (float*)malloc((size_t)args->dim * sizeof(float));
        if (!tmp) return PRISM_HAL_ERR_NOMEM;
        if (args->dim > 256u) alloc_w = tmp;
        for (uint32_t i = 0; i < args->dim; ++i) {
            tmp[i] = args->norm_weight ? (1.0f + args->norm_weight[i]) : 1.0f;
        }
        weight_ptr = tmp;
    }
    int rc = PRISM_HAL_OK;
    for (uint32_t t = 0; t < args->token_count && rc == PRISM_HAL_OK; ++t) {
        size_t off = (size_t)t * (size_t)args->dim;
        rc = vt->rmsnorm_f32(args->dim, src + off, weight_ptr, eps, args->hidden_out + off);
    }
    free(alloc_w);
    return rc;
}

int prism_exec_plan_run_common(uint64_t plan_handle, const PrismExecStepArgs* args) {
    if (plan_handle == 0u || !args || args->dim == 0u || args->token_count == 0u || !args->hidden_out) {
        return PRISM_HAL_ERR_INVALID;
    }
    if ((size_t)args->dim > ((size_t)-1) / (size_t)args->token_count) return PRISM_HAL_ERR_INVALID;
    size_t total_elems = (size_t)args->dim * (size_t)args->token_count;
    float eps = (args->eps > 0.0f && isfinite(args->eps)) ? args->eps : 1e-6f;

    rt_global_lock();
    const PrismHalVTable* vt = NULL;
    PrismExecOpDesc* ops_copy = NULL;
    uint32_t num_ops = 0u;
    for (size_t i = 0; i < PRISM_EXEC_MAX_PLANS; ++i) {
        if (g_exec_plans[i] && g_exec_plans[i]->handle == plan_handle) {
            vt = g_exec_plans[i]->vtable;
            num_ops = g_exec_plans[i]->num_ops;
            ops_copy = (PrismExecOpDesc*)malloc((size_t)num_ops * sizeof(PrismExecOpDesc));
            if (ops_copy) memcpy(ops_copy, g_exec_plans[i]->ops, (size_t)num_ops * sizeof(PrismExecOpDesc));
            break;
        }
    }
    rt_global_unlock();
    if (!vt) { free(ops_copy); return PRISM_HAL_ERR_INVALID; }
    if (!ops_copy) return PRISM_HAL_ERR_NOMEM;

    if (args->out_ops_executed) *args->out_ops_executed = 0u;
    uint64_t executed = 0u;
    int has_written_out = 0;
    int rc = PRISM_HAL_OK;

    for (uint32_t i = 0; i < num_ops && rc == PRISM_HAL_OK; ++i) {
        const PrismExecOpDesc* op = &ops_copy[i];
        const float* src = has_written_out ? args->hidden_out
            : (args->hidden_in ? args->hidden_in : args->hidden_out);
        switch ((PrismExecOpKind)op->op_kind) {
            case PRISM_EXEC_OP_EMBED_LOOKUP:
                seed_hidden_out(args, total_elems, &has_written_out);
                has_written_out = 1;
                executed += 1u;
                break;
            case PRISM_EXEC_OP_RMS_NORM:
                rc = exec_run_rmsnorm_step(vt, op, args, src, eps);
                if (rc == PRISM_HAL_OK) { has_written_out = 1; executed += 1u; }
                break;
            case PRISM_EXEC_OP_ACT_MUL_QUANT:
                if ((op->flags & PRISM_EXEC_FLAG_USE_GELU) != 0u) {
                    rc = vt->gelu_f32 ? vt->gelu_f32(total_elems, src, args->hidden_out) : PRISM_HAL_ERR_UNSUPPORTED;
                } else {
                    const float* up_buf = args->residual_buf ? args->residual_buf : src;
                    rc = vt->silu_mul_f32
                        ? vt->silu_mul_f32(total_elems, src, up_buf, args->hidden_out) : PRISM_HAL_ERR_UNSUPPORTED;
                }
                if (rc == PRISM_HAL_OK) { has_written_out = 1; executed += 1u; }
                break;
            case PRISM_EXEC_OP_ALL_REDUCE_SUM:
                seed_hidden_out(args, total_elems, &has_written_out);
                if (args->comm_handle != 0u) {
                    rc = vt->all_reduce_sum_f32
                        ? vt->all_reduce_sum_f32(args->comm_handle, args->hidden_out, total_elems)
                        : PRISM_HAL_ERR_UNSUPPORTED;
                } else if (op->param0 > 1u) {
                    rc = PRISM_HAL_ERR_COMM;
                }
                if (rc == PRISM_HAL_OK) executed += 1u;
                break;
            case PRISM_EXEC_OP_HYPER_CONN_INJECT:
                seed_hidden_out(args, total_elems, &has_written_out);
                if (args->residual_buf) {
                    for (size_t j = 0; j < total_elems; ++j) args->hidden_out[j] += args->residual_buf[j];
                    has_written_out = 1;
                }
                executed += 1u;
                break;
            case PRISM_EXEC_OP_LM_HEAD_LOGITS:
                seed_hidden_out(args, total_elems, &has_written_out);
                if ((op->flags & PRISM_EXEC_FLAG_APPLY_SOFTMAX) != 0u && args->aux_buf) {
                    if (!vt->softmax_f32) { rc = PRISM_HAL_ERR_UNSUPPORTED; }
                    for (uint32_t t = 0u; t < args->token_count && rc == PRISM_HAL_OK; ++t) {
                        size_t off = (size_t)t * (size_t)args->dim;
                        rc = vt->softmax_f32(args->dim, args->hidden_out + off, args->aux_buf + off);
                    }
                }
                if (rc == PRISM_HAL_OK) executed += 1u;
                break;
            case PRISM_EXEC_OP_HYPER_CONN_MIX:
            case PRISM_EXEC_OP_LINEAR_DISPATCH:
            case PRISM_EXEC_OP_ATTENTION_FULL:
            case PRISM_EXEC_OP_GDN_RECURRENT_STEP:
            case PRISM_EXEC_OP_MLA_ATTENTION_STEP:
            case PRISM_EXEC_OP_MAMBA2_SSM_STEP:
            case PRISM_EXEC_OP_PLE_LOOKUP_AND_GATE:
            case PRISM_EXEC_OP_MOE_EXPERT_CACHE_STEP:
            case PRISM_EXEC_OP_MTP_DRAFT_STEP:
                rc = PRISM_HAL_ERR_UNSUPPORTED;
                break;
            default:
                rc = PRISM_HAL_ERR_INVALID;
                break;
        }
    }
    if (args->out_ops_executed) *args->out_ops_executed = executed;
    free(ops_copy);
    return rc;
}

void prism_exec_plan_destroy_common(uint64_t plan_handle) {
    if (plan_handle == 0u) return;
    rt_global_lock();
    for (size_t i = 0; i < PRISM_EXEC_MAX_PLANS; ++i) {
        if (g_exec_plans[i] && g_exec_plans[i]->handle == plan_handle) {
            free(g_exec_plans[i]->ops);
            free(g_exec_plans[i]);
            g_exec_plans[i] = NULL;
            break;
        }
    }
    rt_global_unlock();
}
