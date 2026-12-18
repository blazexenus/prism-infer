#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif

#include <windows.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "prism_mem_pressure.h"

typedef struct PrismDxgiGuid {
    uint32_t Data1;
    uint16_t Data2;
    uint16_t Data3;
    uint8_t Data4[8];
} PrismDxgiGuid;

typedef struct PrismDxgiQueryVideoMemoryInfo {
    uint64_t Budget;
    uint64_t CurrentUsage;
    uint64_t AvailableForReservation;
    uint64_t CurrentReservation;
} PrismDxgiQueryVideoMemoryInfo;

typedef struct PrismDxgiAdapterDesc1 {
    WCHAR Description[128];
    UINT VendorId;
    UINT DeviceId;
    UINT SubSysId;
    UINT Revision;
    SIZE_T DedicatedVideoMemory;
    SIZE_T DedicatedSystemMemory;
    SIZE_T SharedSystemMemory;
    LUID AdapterLuid;
    UINT Flags;
} PrismDxgiAdapterDesc1;

typedef struct PrismDxgiFactory4Vtbl {
    HRESULT (WINAPI *QueryInterface)(void* This, const PrismDxgiGuid* riid, void** ppvObject);
    ULONG (WINAPI *AddRef)(void* This);
    ULONG (WINAPI *Release)(void* This);
    void* slot3;
    void* slot4;
    void* slot5;
    void* slot6;
    void* slot7;
    void* slot8;
    void* slot9;
    void* slot10;
    void* slot11;
    HRESULT (WINAPI *EnumAdapters1)(void* This, UINT Adapter, void** ppAdapter);
    BOOL (WINAPI *IsCurrent)(void* This);
} PrismDxgiFactory4Vtbl;

typedef struct PrismDxgiFactory4Obj {
    const PrismDxgiFactory4Vtbl* lpVtbl;
} PrismDxgiFactory4Obj;

typedef struct PrismDxgiAdapter3Vtbl {
    HRESULT (WINAPI *QueryInterface)(void* This, const PrismDxgiGuid* riid, void** ppvObject);
    ULONG (WINAPI *AddRef)(void* This);
    ULONG (WINAPI *Release)(void* This);
    void* slot3;
    void* slot4;
    void* slot5;
    void* slot6;
    void* slot7;
    void* slot8;
    void* slot9;
    HRESULT (WINAPI *GetDesc1)(void* This, PrismDxgiAdapterDesc1* pDesc);
    void* slot11;
    void* slot12;
    void* slot13;
    HRESULT (WINAPI *QueryVideoMemoryInfo)(
        void* This,
        UINT NodeIndex,
        INT MemorySegmentGroup,
        PrismDxgiQueryVideoMemoryInfo* pVideoMemoryInfo
    );
    void* slot15;
    HRESULT (WINAPI *RegisterVideoMemoryBudgetChangeNotificationEvent)(
        void* This,
        HANDLE hEvent,
        DWORD* pdwCookie
    );
    void (WINAPI *UnregisterVideoMemoryBudgetChangeNotification)(void* This, DWORD dwCookie);
} PrismDxgiAdapter3Vtbl;

typedef struct PrismDxgiAdapter3Obj {
    const PrismDxgiAdapter3Vtbl* lpVtbl;
} PrismDxgiAdapter3Obj;

static const PrismDxgiGuid PRISM_IID_IDXGIFACTORY4 = {
    0x1bc6ea02u, 0xef36u, 0x464fu, { 0xbfu, 0x0cu, 0x21u, 0xcau, 0x39u, 0xe5u, 0x16u, 0x8au }
};

static const PrismDxgiGuid PRISM_IID_IDXGIADAPTER3 = {
    0x645967a4u, 0x1392u, 0x4310u, { 0xa7u, 0x98u, 0x80u, 0x53u, 0xceu, 0x3eu, 0x93u, 0xfdu }
};

#define PRISM_DXGI_ADAPTER_FLAG_SOFTWARE 2u
#define PRISM_DXGI_SEGMENT_GROUP_LOCAL 0
#define PRISM_DXGI_SEGMENT_GROUP_NON_LOCAL 1

typedef HRESULT (WINAPI *PrismCreateDXGIFactory1Fn)(const PrismDxgiGuid* riid, void** ppFactory);

struct PrismMemPressureHandle {
    HANDLE low_mem_handle;
    HMODULE dxgi_dll;
    PrismDxgiAdapter3Obj* dxgi_adapter3;
    HANDLE budget_event;
    DWORD budget_cookie;
    int has_budget_cookie;
    uint64_t last_gpu_budget_bytes;
    int has_polled_gpu_budget;
};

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

static void init_dxgi_budget_monitor(PrismMemPressureHandle* h) {
    HMODULE dxgi = LoadLibraryA("dxgi.dll");
    if (dxgi == NULL) {
        return;
    }
    FARPROC raw_proc = GetProcAddress(dxgi, "CreateDXGIFactory1");
    if (raw_proc == NULL) {
        FreeLibrary(dxgi);
        return;
    }
    PrismCreateDXGIFactory1Fn create_factory = NULL;
    memcpy(&create_factory, &raw_proc, sizeof(create_factory));

    void* factory_raw = NULL;
    HRESULT hr = create_factory(&PRISM_IID_IDXGIFACTORY4, &factory_raw);
    if (FAILED(hr) || factory_raw == NULL) {
        FreeLibrary(dxgi);
        return;
    }
    PrismDxgiFactory4Obj* factory4 = (PrismDxgiFactory4Obj*)factory_raw;

    PrismDxgiAdapter3Obj* best_adapter3 = NULL;
    SIZE_T best_vram = 0;
    int best_is_hw = 0;

    for (UINT idx = 0; idx < 16u; ++idx) {
        void* adapter_raw = NULL;
        HRESULT enum_hr = factory4->lpVtbl->EnumAdapters1(factory4, idx, &adapter_raw);
        if (FAILED(enum_hr) || adapter_raw == NULL) {
            break;
        }
        void* adapter3_raw = NULL;
        PrismDxgiAdapter3Obj* adapter1 = (PrismDxgiAdapter3Obj*)adapter_raw;
        HRESULT qi_hr = adapter1->lpVtbl->QueryInterface(
            adapter1, &PRISM_IID_IDXGIADAPTER3, &adapter3_raw);
        if (SUCCEEDED(qi_hr) && adapter3_raw != NULL) {
            PrismDxgiAdapter3Obj* cand = (PrismDxgiAdapter3Obj*)adapter3_raw;
            PrismDxgiAdapterDesc1 desc;
            memset(&desc, 0, sizeof(desc));
            int is_hw = 1;
            SIZE_T vram = 0;
            if (SUCCEEDED(cand->lpVtbl->GetDesc1(cand, &desc))) {
                is_hw = ((desc.Flags & PRISM_DXGI_ADAPTER_FLAG_SOFTWARE) == 0u) ? 1 : 0;
                vram = desc.DedicatedVideoMemory;
            }
            if (best_adapter3 == NULL || (is_hw && (!best_is_hw || vram > best_vram))) {
                if (best_adapter3 != NULL) {
                    best_adapter3->lpVtbl->Release(best_adapter3);
                }
                best_adapter3 = cand;
                best_is_hw = is_hw;
                best_vram = vram;
            } else {
                cand->lpVtbl->Release(cand);
            }
        }
        adapter1->lpVtbl->Release(adapter1);
    }

    factory4->lpVtbl->Release(factory4);

    if (best_adapter3 == NULL) {
        FreeLibrary(dxgi);
        return;
    }

    h->dxgi_dll = dxgi;
    h->dxgi_adapter3 = best_adapter3;

    HANDLE evt = CreateEventW(NULL, FALSE, FALSE, NULL);
    if (evt != NULL) {
        DWORD cookie = 0u;
        HRESULT reg_hr = best_adapter3->lpVtbl->RegisterVideoMemoryBudgetChangeNotificationEvent(
            best_adapter3, evt, &cookie);
        if (SUCCEEDED(reg_hr)) {
            h->budget_event = evt;
            h->budget_cookie = cookie;
            h->has_budget_cookie = 1;
        } else {
            CloseHandle(evt);
        }
    }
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
    h->low_mem_handle = CreateMemoryResourceNotification(LowMemoryResourceNotification);
    init_dxgi_budget_monitor(h);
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
    BOOL ms_ok = GlobalMemoryStatusEx(&ms);
    if (ms_ok) {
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
    if (out_snapshot->low_memory_signaled != 0u || (ms_ok && ms.dwMemoryLoad >= 92u) ||
        (out_snapshot->total_bytes > 0u &&
         out_snapshot->available_bytes * 100u <= out_snapshot->total_bytes * 5u)) {
        level = (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL;
    } else if ((ms_ok && ms.dwMemoryLoad >= 82u) ||
               (out_snapshot->total_bytes > 0u &&
                out_snapshot->available_bytes * 100u <= out_snapshot->total_bytes * 15u)) {
        level = (uint32_t)PRISM_MEMORY_PRESSURE_WARNING;
    }

    int has_dxgi = 0;
    if (handle->dxgi_adapter3 != NULL) {
        PrismDxgiQueryVideoMemoryInfo mem_info;
        memset(&mem_info, 0, sizeof(mem_info));
        HRESULT qhr = handle->dxgi_adapter3->lpVtbl->QueryVideoMemoryInfo(
            handle->dxgi_adapter3, 0u, PRISM_DXGI_SEGMENT_GROUP_LOCAL, &mem_info);
        if (FAILED(qhr) || mem_info.Budget == 0u) {
            memset(&mem_info, 0, sizeof(mem_info));
            qhr = handle->dxgi_adapter3->lpVtbl->QueryVideoMemoryInfo(
                handle->dxgi_adapter3, 0u, PRISM_DXGI_SEGMENT_GROUP_NON_LOCAL, &mem_info);
        }
        if (SUCCEEDED(qhr)) {
            has_dxgi = 1;
            out_snapshot->gpu_budget_bytes = mem_info.Budget;
            out_snapshot->gpu_current_usage_bytes = mem_info.CurrentUsage;

            uint32_t event_fired = 0u;
            if (handle->budget_event != NULL &&
                WaitForSingleObject(handle->budget_event, 0u) == WAIT_OBJECT_0) {
                event_fired = 1u;
            }
            uint32_t budget_dropped = 0u;
            if (handle->has_polled_gpu_budget && mem_info.Budget != handle->last_gpu_budget_bytes) {
                out_snapshot->budget_changed = 1u;
                if (mem_info.Budget < handle->last_gpu_budget_bytes) {
                    budget_dropped = 1u;
                }
            }
            if (event_fired != 0u) {
                out_snapshot->budget_changed = 1u;
            }
            handle->last_gpu_budget_bytes = mem_info.Budget;
            handle->has_polled_gpu_budget = 1;

            if (mem_info.Budget > 0u) {
                if (u64_pct_at_least(
                        mem_info.CurrentUsage,
                        mem_info.Budget,
                        PRISM_MEM_PRESSURE_GPU_CRIT_PCT)) {
                    if (level < (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL) {
                        level = (uint32_t)PRISM_MEMORY_PRESSURE_CRITICAL;
                    }
                    out_snapshot->low_memory_signaled = 1u;
                } else if (u64_pct_at_least(
                               mem_info.CurrentUsage,
                               mem_info.Budget,
                               PRISM_MEM_PRESSURE_GPU_WARN_PCT) ||
                           (budget_dropped != 0u &&
                            u64_pct_at_least(mem_info.CurrentUsage, mem_info.Budget, 70u))) {
                    if (level < (uint32_t)PRISM_MEMORY_PRESSURE_WARNING) {
                        level = (uint32_t)PRISM_MEMORY_PRESSURE_WARNING;
                    }
                }
            }
        }
    }

    out_snapshot->level = level;
    const char* tag = "windows_global_mem";
    if (has_dxgi && has_notif) {
        tag = "windows_dxgi_low_mem";
    } else if (has_dxgi) {
        tag = "windows_dxgi_budget";
    } else if (has_notif) {
        tag = "windows_low_mem_notify";
    }
    snprintf(out_snapshot->source_tag, sizeof(out_snapshot->source_tag), "%s", tag);
    return PRISM_MEM_PRESSURE_OK;
}

void prism_mem_pressure_destroy(PrismMemPressureHandle* handle) {
    if (!handle) {
        return;
    }
    if (handle->dxgi_adapter3 != NULL) {
        if (handle->has_budget_cookie) {
            handle->dxgi_adapter3->lpVtbl->UnregisterVideoMemoryBudgetChangeNotification(
                handle->dxgi_adapter3, handle->budget_cookie);
            handle->has_budget_cookie = 0;
        }
        handle->dxgi_adapter3->lpVtbl->Release(handle->dxgi_adapter3);
        handle->dxgi_adapter3 = NULL;
    }
    if (handle->budget_event != NULL) {
        CloseHandle(handle->budget_event);
        handle->budget_event = NULL;
    }
    if (handle->dxgi_dll != NULL) {
        FreeLibrary(handle->dxgi_dll);
        handle->dxgi_dll = NULL;
    }
    if (handle->low_mem_handle != NULL) {
        CloseHandle(handle->low_mem_handle);
        handle->low_mem_handle = NULL;
    }
    free(handle);
}
