//! Native GGML block-quantized GEMV / row dot-product kernels
//! (`F32`, `F16`, `BF16`, `Q4_0`, `Q4_1`, `Q5_0`, `Q5_1`, `Q8_0`, `Q2_K`, `Q3_K`, `Q4_K`,
//! `Q5_K`, `Q6_K`, `IQ2_XXS`, `IQ2_XS`, `IQ3_XXS`, `IQ1_S`, `IQ4_NL`, `IQ3_S`, `IQ2_S`,
//! `IQ4_XS`, `IQ1_M`, `TQ1_0`, `TQ2_0`, `MXFP4`).
//!
//! Enables direct zero-double-quantization execution of `.gguf` weights over `ReadOnlyMmap`
//! without expanding model weights to `Vec<f32>` in RAM or re-quantizing through WHT.

mod dequant;
mod dot;
mod iq_tables;

pub use dequant::dequant_ggml_row;

use std::cell::{Cell, UnsafeCell};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::thread::JoinHandle;

use crate::HalError;
use dot::dot_ggml_row;
use iq_tables::{IQ1S_DELTA, KMASK_IQ2XS};

const GGML_POOL_MAX_THREADS: usize = 16;
const GGML_WORKER_SPIN_ITERS: usize = 128;
const GGML_CALLER_SPIN_ITERS: usize = 256;

std::thread_local! {
    static IN_GGML_POOL_WORKER: Cell<bool> = const { Cell::new(false) };
}

#[derive(Clone, Copy)]
struct SyncMutPtr<T>(*mut T);

// SAFETY: Callers using `SyncMutPtr` partition `[0, total_items)` into disjoint indices
// per worker range `[start, end)` and synchronize via `GgmlThreadPool::parallel_for`.
unsafe impl<T> Send for SyncMutPtr<T> {}
// SAFETY: Disjoint index partitioning ensures no two threads mutate the same element.
unsafe impl<T> Sync for SyncMutPtr<T> {}

#[derive(Clone, Copy)]
struct ActivePoolJob {
    fn_ptr: unsafe fn(*const (), usize, usize),
    ctx_ptr: *const (),
    total_items: usize,
    active_threads: usize,
}

struct PoolShared {
    dispatch_lock: Mutex<()>,
    generation: AtomicU64,
    pending_workers: AtomicUsize,
    parked_workers: AtomicUsize,
    wake_mutex: Mutex<()>,
    wake_cvar: Condvar,
    caller_parked: AtomicBool,
    done_mutex: Mutex<()>,
    done_cvar: Condvar,
    shutdown: AtomicBool,
    job: UnsafeCell<Option<ActivePoolJob>>,
    worker_panic: Mutex<Option<Box<dyn std::any::Any + Send + 'static>>>,
}

// SAFETY: `job` is written solely while holding `dispatch_lock` and after all previous
// workers reached `pending_workers == 0`, then published via `SeqCst` store to `gen`.
unsafe impl Send for PoolShared {}
// SAFETY: Workers only read `job` after observing the matching `gen` and before decrementing `pending_workers`.
unsafe impl Sync for PoolShared {}

struct GgmlThreadPool {
    shared: Arc<PoolShared>,
    workers: Vec<JoinHandle<()>>,
}

impl GgmlThreadPool {
    fn global() -> &'static Self {
        static POOL: OnceLock<GgmlThreadPool> = OnceLock::new();
        POOL.get_or_init(Self::new)
    }

    fn new() -> Self {
        let max_threads = std::thread::available_parallelism()
            .map(std::num::NonZeroUsize::get)
            .unwrap_or(1)
            .min(GGML_POOL_MAX_THREADS);
        let shared = Arc::new(PoolShared {
            dispatch_lock: Mutex::new(()),
            generation: AtomicU64::new(0),
            pending_workers: AtomicUsize::new(0),
            parked_workers: AtomicUsize::new(0),
            wake_mutex: Mutex::new(()),
            wake_cvar: Condvar::new(),
            caller_parked: AtomicBool::new(false),
            done_mutex: Mutex::new(()),
            done_cvar: Condvar::new(),
            shutdown: AtomicBool::new(false),
            job: UnsafeCell::new(None),
            worker_panic: Mutex::new(None),
        });
        let desired_workers = max_threads.saturating_sub(1);
        let mut workers = Vec::with_capacity(desired_workers);
        for worker_idx in 0..desired_workers {
            let worker_shared = Arc::clone(&shared);
            if let Ok(handle) = std::thread::Builder::new()
                .name(format!("prism-ggml-w{worker_idx}"))
                .spawn(move || worker_loop(worker_shared, worker_idx))
            {
                workers.push(handle);
            }
        }
        Self { shared, workers }
    }

    #[inline]
    fn thread_count(&self) -> usize {
        self.workers.len() + 1
    }

    fn parallel_for<F>(&self, total_items: usize, f: F)
    where
        F: Fn(usize, usize) + Sync,
    {
        if total_items == 0 {
            return;
        }
        let worker_count = self.workers.len();
        if worker_count == 0 || IN_GGML_POOL_WORKER.with(Cell::get) {
            f(0, total_items);
            return;
        }
        let _dispatch_guard = self
            .shared
            .dispatch_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let stale_panic = self
            .shared
            .worker_panic
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        drop(stale_panic);

        struct ReentrancyGuard(bool);
        impl Drop for ReentrancyGuard {
            fn drop(&mut self) {
                IN_GGML_POOL_WORKER.with(|flag| flag.set(self.0));
            }
        }
        let prev_in_worker = IN_GGML_POOL_WORKER.with(|flag| {
            let prev = flag.get();
            flag.set(true);
            prev
        });
        let _reentrancy_guard = ReentrancyGuard(prev_in_worker);

        unsafe fn trampoline<F: Fn(usize, usize) + Sync>(
            ctx: *const (),
            start: usize,
            end: usize,
        ) {
            // SAFETY: `ctx` points to the live stack-pinned `f` until `CompletionGuard::drop`
            // observes `pending_workers == 0`.
            let func = unsafe { &*ctx.cast::<F>() };
            func(start, end);
        }

        let active_threads = worker_count + 1;
        let chunk_size = total_items.div_ceil(active_threads);
        let job = ActivePoolJob {
            fn_ptr: trampoline::<F>,
            ctx_ptr: (&raw const f).cast::<()>(),
            total_items,
            active_threads,
        };

        // SAFETY: Holding `dispatch_lock` and previous `pending_workers == 0` guarantees
        // exclusive write access to `shared.job`.
        unsafe {
            *self.shared.job.get() = Some(job);
        }
        self.shared
            .pending_workers
            .store(worker_count, Ordering::Release);
        let next_gen = self.shared.generation.load(Ordering::Relaxed).wrapping_add(1);
        self.shared.generation.store(next_gen, Ordering::SeqCst);
        if self.shared.parked_workers.load(Ordering::SeqCst) > 0
            && let Ok(_wake_guard) = self.shared.wake_mutex.lock()
        {
            self.shared.wake_cvar.notify_all();
        }

        struct CompletionGuard<'a> {
            shared: &'a PoolShared,
        }
        impl Drop for CompletionGuard<'_> {
            fn drop(&mut self) {
                wait_for_pool_workers(self.shared);
                // SAFETY: `pending_workers == 0` and caller holds `dispatch_lock`,
                // so no worker can observe `shared.job` until the next `generation` store.
                unsafe {
                    *self.shared.job.get() = None;
                }
            }
        }
        let completion_guard = CompletionGuard {
            shared: &self.shared,
        };

        let end0 = chunk_size.min(total_items);
        if end0 > 0 {
            f(0, end0);
        }
        drop(completion_guard);
        if !std::thread::panicking() {
            let worker_panic = self
                .shared
                .worker_panic
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .take();
            if let Some(payload) = worker_panic {
                std::panic::resume_unwind(payload);
            }
        }
    }
}

impl Drop for GgmlThreadPool {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        if let Ok(_g) = self.shared.wake_mutex.lock() {
            self.shared.wake_cvar.notify_all();
        }
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

fn wait_for_pool_workers(shared: &PoolShared) {
    for _ in 0..GGML_CALLER_SPIN_ITERS {
        if shared.pending_workers.load(Ordering::Acquire) == 0 {
            return;
        }
        std::hint::spin_loop();
    }
    if let Ok(mut guard) = shared.done_mutex.lock() {
        shared.caller_parked.store(true, Ordering::SeqCst);
        while shared.pending_workers.load(Ordering::SeqCst) != 0 {
            let Ok(next_guard) = shared.done_cvar.wait(guard) else {
                break;
            };
            guard = next_guard;
        }
        shared.caller_parked.store(false, Ordering::Release);
    }
    while shared.pending_workers.load(Ordering::Acquire) != 0 {
        std::thread::yield_now();
    }
}

fn worker_loop(shared: Arc<PoolShared>, worker_idx: usize) {
    IN_GGML_POOL_WORKER.with(|flag| flag.set(true));
    let mut seen_gen: u64 = 0;
    let tid = worker_idx + 1;
    loop {
        let mut target_gen = seen_gen.wrapping_add(1);
        let mut got_work = false;
        for _ in 0..GGML_WORKER_SPIN_ITERS {
            if shared.shutdown.load(Ordering::Acquire) {
                return;
            }
            if shared.generation.load(Ordering::Acquire) == target_gen {
                got_work = true;
                break;
            }
            std::hint::spin_loop();
        }
        if !got_work {
            let Ok(mut guard) = shared.wake_mutex.lock() else {
                return;
            };
            shared.parked_workers.fetch_add(1, Ordering::SeqCst);
            while shared.generation.load(Ordering::SeqCst) == seen_gen {
                if shared.shutdown.load(Ordering::Acquire) {
                    shared.parked_workers.fetch_sub(1, Ordering::Relaxed);
                    return;
                }
                let Ok(next_guard) = shared.wake_cvar.wait(guard) else {
                    shared.parked_workers.fetch_sub(1, Ordering::Relaxed);
                    return;
                };
                guard = next_guard;
            }
            shared.parked_workers.fetch_sub(1, Ordering::Relaxed);
            target_gen = shared.generation.load(Ordering::Acquire);
        }
        seen_gen = target_gen;

        // SAFETY: `gen` was stored with SeqCst after writing `shared.job`, and the caller
        // retains `dispatch_lock` until `pending_workers` reaches 0.
        let job_opt = unsafe { *shared.job.get() };
        if let Some(job) = job_opt {
            let chunk_size = job.total_items.div_ceil(job.active_threads);
            let start = (tid * chunk_size).min(job.total_items);
            let end = ((tid + 1) * chunk_size).min(job.total_items);
            if start < end
                && let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    // SAFETY: `job.fn_ptr` and `job.ctx_ptr` are valid until `pending_workers`
                    // reaches 0, and `[start, end)` is disjoint across all threads.
                    unsafe { (job.fn_ptr)(job.ctx_ptr, start, end) };
                }))
            {
                let mut slot = shared
                    .worker_panic
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if slot.is_none() {
                    *slot = Some(payload);
                }
            }
        }

        if shared.pending_workers.fetch_sub(1, Ordering::SeqCst) == 1
            && shared.caller_parked.load(Ordering::SeqCst)
            && let Ok(_g) = shared.done_mutex.lock()
        {
            shared.done_cvar.notify_one();
        }
    }
}

/// Supported native GGML block formats for direct `LinearStorage::GgmlQuant` and Full-GPU Graph execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GgmlQuantKind {
    F32,
    F16,
    Bf16,
    Q40,
    Q41,
    Q50,
    Q51,
    Q80,
    Q2K,
    Q3K,
    Q4K,
    Q5K,
    Q6K,
    Iq2Xxs,
    Iq2Xs,
    Iq3Xxs,
    Iq1S,
    Iq4Nl,
    Iq3S,
    Iq2S,
    Iq4Xs,
    Iq1M,
    Tq10,
    Tq20,
    Mxfp4,
}

impl GgmlQuantKind {
    /// Returns the frozen internal ABI index passed to `prism_hal_gemv_ggml_resident` (`0..=24`).
    #[must_use]
    pub const fn as_abi_u32(self) -> u32 {
        match self {
            Self::F16 => 0,
            Self::Bf16 => 1,
            Self::Q40 => 2,
            Self::Q80 => 3,
            Self::Q4K => 4,
            Self::Q6K => 5,
            Self::F32 => 6,
            Self::Q50 => 7,
            Self::Q51 => 8,
            Self::Q3K => 9,
            Self::Q5K => 10,
            Self::Iq4Nl => 11,
            Self::Iq4Xs => 12,
            Self::Mxfp4 => 13,
            Self::Q41 => 14,
            Self::Q2K => 15,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq3S => 20,
            Self::Iq2S => 21,
            Self::Iq1M => 22,
            Self::Tq10 => 23,
            Self::Tq20 => 24,
        }
    }

    /// Returns the standard upstream GGML type ID (`ggml_type` enum in `ggml.h`).
    #[must_use]
    pub const fn ggml_type_id(self) -> u32 {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::Q40 => 2,
            Self::Q41 => 3,
            Self::Q50 => 6,
            Self::Q51 => 7,
            Self::Q80 => 8,
            Self::Q2K => 10,
            Self::Q3K => 11,
            Self::Q4K => 12,
            Self::Q5K => 13,
            Self::Q6K => 14,
            Self::Iq2Xxs => 16,
            Self::Iq2Xs => 17,
            Self::Iq3Xxs => 18,
            Self::Iq1S => 19,
            Self::Iq4Nl => 20,
            Self::Iq3S => 21,
            Self::Iq2S => 22,
            Self::Iq4Xs => 23,
            Self::Iq1M => 29,
            Self::Bf16 => 30,
            Self::Tq10 => 34,
            Self::Tq20 => 35,
            Self::Mxfp4 => 39,
        }
    }

    /// Resolves a standard upstream GGML type ID (`ggml_type` enum) into [`GgmlQuantKind`].
    #[must_use]
    pub const fn from_ggml_type_id(id: u32) -> Option<Self> {
        match id {
            0 => Some(Self::F32),
            1 => Some(Self::F16),
            2 => Some(Self::Q40),
            3 => Some(Self::Q41),
            6 => Some(Self::Q50),
            7 => Some(Self::Q51),
            8 => Some(Self::Q80),
            10 => Some(Self::Q2K),
            11 => Some(Self::Q3K),
            12 => Some(Self::Q4K),
            13 => Some(Self::Q5K),
            14 => Some(Self::Q6K),
            16 => Some(Self::Iq2Xxs),
            17 => Some(Self::Iq2Xs),
            18 => Some(Self::Iq3Xxs),
            19 => Some(Self::Iq1S),
            20 => Some(Self::Iq4Nl),
            21 => Some(Self::Iq3S),
            22 => Some(Self::Iq2S),
            23 => Some(Self::Iq4Xs),
            29 => Some(Self::Iq1M),
            30 => Some(Self::Bf16),
            34 => Some(Self::Tq10),
            35 => Some(Self::Tq20),
            39 => Some(Self::Mxfp4),
            _ => None,
        }
    }

    #[must_use]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32 | Self::F16 | Self::Bf16 => 1,
            Self::Q40
            | Self::Q41
            | Self::Q50
            | Self::Q51
            | Self::Q80
            | Self::Iq4Nl
            | Self::Mxfp4 => 32,
            Self::Q2K
            | Self::Q3K
            | Self::Q4K
            | Self::Q5K
            | Self::Q6K
            | Self::Iq2Xxs
            | Self::Iq2Xs
            | Self::Iq3Xxs
            | Self::Iq1S
            | Self::Iq3S
            | Self::Iq2S
            | Self::Iq4Xs
            | Self::Iq1M
            | Self::Tq10
            | Self::Tq20 => 256,
        }
    }

    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::F32 => 4,
            Self::F16 | Self::Bf16 => 2,
            Self::Q40 | Self::Iq4Nl => 18,
            Self::Q41 => 20,
            Self::Q50 => 22,
            Self::Q51 => 24,
            Self::Q80 => 34,
            Self::Q2K => 84,
            Self::Q3K | Self::Iq3S => 110,
            Self::Q4K => 144,
            Self::Q5K => 176,
            Self::Q6K => 210,
            Self::Iq2Xxs | Self::Tq20 => 66,
            Self::Iq2Xs => 74,
            Self::Iq3Xxs => 98,
            Self::Iq1S => 50,
            Self::Iq2S => 82,
            Self::Iq4Xs => 136,
            Self::Iq1M => 56,
            Self::Tq10 => 54,
            Self::Mxfp4 => 17,
        }
    }

    pub fn row_bytes(self, in_dim: usize) -> Result<usize, HalError> {
        let be = self.block_elems();
        if in_dim == 0 || !in_dim.is_multiple_of(be) {
            return Err(HalError::InvalidArgument(format!(
                "GGML {self:?} requires non-zero in_dim divisible by {be}, got {in_dim}"
            )));
        }
        (in_dim / be)
            .checked_mul(self.block_bytes())
            .ok_or_else(|| HalError::InvalidArgument("GGML row_bytes overflow".to_owned()))
    }
}

#[inline]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e: i32 = -14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= !0x0400;
            sign | (((e + 127) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 {
        sign | 0x7F80_0000 | (mant << 13)
    } else {
        sign | ((exp + 112) << 23) | (mant << 13)
    };
    f32::from_bits(f_bits)
}

#[inline]
pub(super) fn read_f16_le(blk: &[u8], off: usize) -> f32 {
    f16_bits_to_f32(u16::from_le_bytes([blk[off], blk[off + 1]]))
}

#[inline]
pub(super) fn bf16_bits_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
pub(super) fn e8m0_to_fp32_half(x: u8) -> f32 {
    let bits = if x < 2 {
        0x0020_0000_u32 << u32::from(x)
    } else {
        u32::from(x - 1) << 23
    };
    f32::from_bits(bits)
}

#[inline]
fn decode_q4k_scale_min(j: usize, scales: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (scales[j] & 63, scales[j + 4] & 63)
    } else {
        let d = (scales[j + 4] & 0x0F) | ((scales[j - 4] >> 6) << 4);
        let m = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
        (d, m)
    }
}

#[inline]
pub(super) fn decode_qk_chunk_scales(
    d: f32,
    dmin: f32,
    chunk: usize,
    sc: &[u8; 12],
) -> (f32, f32, f32, f32) {
    let (sc1, m1) = decode_q4k_scale_min(chunk * 2, sc);
    let (sc2, m2) = decode_q4k_scale_min(chunk * 2 + 1, sc);
    (
        d * f32::from(sc1),
        dmin * f32::from(m1),
        d * f32::from(sc2),
        dmin * f32::from(m2),
    )
}

#[inline]
pub(super) fn decode_q3k_scales(blk: &[u8]) -> [i8; 16] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0F0F_0F0F;
    let mut aux = [0u32; 4];
    aux[0] = u32::from_le_bytes([blk[96], blk[97], blk[98], blk[99]]);
    aux[1] = u32::from_le_bytes([blk[100], blk[101], blk[102], blk[103]]);
    aux[2] = u32::from_le_bytes([blk[104], blk[105], blk[106], blk[107]]);
    let tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4);
    aux[3] = ((aux[1] >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4);
    aux[0] = (aux[0] & KMASK2) | ((tmp & KMASK1) << 4);
    aux[1] = (aux[1] & KMASK2) | (((tmp >> 2) & KMASK1) << 4);
    let mut sc = [0i8; 16];
    for (i, word) in aux.iter().enumerate() {
        let b = word.to_le_bytes();
        for j in 0..4 {
            sc[i * 4 + j] = b[j] as i8;
        }
    }
    sc
}

#[inline]
pub(super) fn decode_iq4xs_sub_scale(d: f32, scales_h: u16, scales_l: &[u8], ib: usize) -> f32 {
    let ls = i32::from((scales_l[ib / 2] >> (4 * (ib % 2))) & 0x0F)
        | (((i32::from(scales_h) >> (2 * ib)) & 3) << 4);
    d * (ls - 32) as f32
}

#[inline]
pub(super) fn decode_q5_pair(byte: u8, qh: u32, j: usize) -> (u32, u32) {
    let xh0 = ((qh >> j) & 1) << 4;
    let xh1 = ((qh >> (j + 16)) & 1) << 4;
    (u32::from(byte & 0x0F) | xh0, u32::from(byte >> 4) | xh1)
}

#[inline]
pub(super) fn decode_q6k_quad(ql_h: &[u8], qh_byte: u8, l: usize) -> [i8; 4] {
    [
        ((ql_h[l] & 0x0F) | ((qh_byte & 3) << 4)) as i8 - 32,
        ((ql_h[l + 32] & 0x0F) | (((qh_byte >> 2) & 3) << 4)) as i8 - 32,
        ((ql_h[l] >> 4) | (((qh_byte >> 4) & 3) << 4)) as i8 - 32,
        ((ql_h[l + 32] >> 4) | (((qh_byte >> 6) & 3) << 4)) as i8 - 32,
    ]
}

#[inline]
pub(super) fn iq2_signed_val(grid_u64: u64, signs: u8, j: usize) -> f32 {
    let mag = f32::from(((grid_u64 >> (8 * j)) & 0xFF) as u8);
    if (signs & KMASK_IQ2XS[j]) != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
pub(super) fn iq3_signed_val(
    grid_u32: u32,
    signs: u8,
    j_in_half: usize,
    sign_bit_idx: usize,
) -> f32 {
    let mag = f32::from(((grid_u32 >> (8 * j_in_half)) & 0xFF) as u8);
    if (signs & KMASK_IQ2XS[sign_bit_idx]) != 0 {
        -mag
    } else {
        mag
    }
}

#[inline]
pub(super) fn iq1s_grid_elem(grid_u32: u32, j: usize) -> f32 {
    let shift = (j & 3) * 8 + (j >> 2) * 4;
    (((grid_u32 >> shift) & 0x0F) as i32 - 1) as f32
}

#[inline]
pub(super) fn decode_iq1m_header(blk: &[u8]) -> (f32, [u16; 4]) {
    let sc = [
        u16::from_le_bytes([blk[48], blk[49]]),
        u16::from_le_bytes([blk[50], blk[51]]),
        u16::from_le_bytes([blk[52], blk[53]]),
        u16::from_le_bytes([blk[54], blk[55]]),
    ];
    let scale_u16 =
        (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
    (f16_bits_to_f32(scale_u16), sc)
}

#[inline]
pub(super) fn decode_iq1m_sub(
    d: f32,
    sc: &[u16; 4],
    qs_ib: &[u8],
    qh_ib: &[u8],
    ib: usize,
) -> (f32, f32, [usize; 4], [f32; 4]) {
    let word = sc[ib / 2];
    let sh = 6 * (ib % 2);
    let dl1 = d * (2 * ((word >> sh) & 0x7) + 1) as f32;
    let dl2 = d * (2 * ((word >> (sh + 3)) & 0x7) + 1) as f32;
    let idx = [
        usize::from(qs_ib[0]) | ((usize::from(qh_ib[0]) << 8) & 0x700),
        usize::from(qs_ib[1]) | ((usize::from(qh_ib[0]) << 4) & 0x700),
        usize::from(qs_ib[2]) | ((usize::from(qh_ib[1]) << 8) & 0x700),
        usize::from(qs_ib[3]) | ((usize::from(qh_ib[1]) << 4) & 0x700),
    ];
    let delta = [
        if (qh_ib[0] & 0x08) != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        },
        if (qh_ib[0] & 0x80) != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        },
        if (qh_ib[1] & 0x08) != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        },
        if (qh_ib[1] & 0x80) != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        },
    ];
    (dl1, dl2, idx, delta)
}

#[inline]
pub(super) fn tq1_trit(byte: u8, pow3: u8) -> f32 {
    let q = byte.wrapping_mul(pow3);
    let xi = ((u16::from(q) * 3) >> 8) as i32;
    (xi - 1) as f32
}

/// Tiled native GGML projection over `(row_tile, m_tile)` with L1-friendly weight row reuse
/// (`m_tile = 4`), joined via the persistent GGML worker pool.
pub fn gemm_ggml_cpu_simd(
    kind: GgmlQuantKind,
    m: usize,
    out_dim: usize,
    in_dim: usize,
    raw: &[u8],
    a: &[f32],
    c: &mut [f32],
) -> Result<(), HalError> {
    const TILE_ROWS: usize = 32;
    const TILE_M: usize = 4;
    let rb = kind.row_bytes(in_dim)?;
    if m == 0 || out_dim == 0 || in_dim == 0
        || rb.checked_mul(out_dim).is_none_or(|len| len > raw.len())
        || m.checked_mul(in_dim).is_none_or(|len| len > a.len())
        || m.checked_mul(out_dim).is_none_or(|len| len > c.len())
    {
        return Err(HalError::InvalidArgument("invalid GGML projection dimensions".to_owned()));
    }
    let output = SyncMutPtr(c.as_mut_ptr());
    let failed = AtomicBool::new(false);
    let simd_tile = |row: usize, rows: usize, b: usize| -> bool {
        let dst = output;
        let x = &a[b * in_dim..(b + 1) * in_dim];
        let weights = &raw[row * rb..(row + rows) * rb];
        // SAFETY: buffer bounds were checked above; workers own disjoint `[start, end)` rows.
        let rc = unsafe {
            super::prism_hal_cpu_gemv_ggml_simd(
                kind.ggml_type_id(), rows, in_dim, x.as_ptr(), weights.as_ptr(), dst.0.add(b * out_dim + row),
            )
        };
        if rc != 0 { failed.store(true, Ordering::Relaxed); }
        rc == 0
    };
    let run_m_tile = |row_tile: usize, rows: usize, m_start: usize, m_cur: usize| -> bool {
        if m_cur == 1 { return simd_tile(row_tile, rows, m_start); }
        (0..rows).all(|r| (m_start..m_start + m_cur).all(|b| simd_tile(row_tile + r, 1, b)))
    };
    let run = |start: usize, end: usize| {
        for row_tile in (start..end).step_by(TILE_ROWS) {
            let rows = TILE_ROWS.min(end - row_tile);
            for m_start in (0..m).step_by(TILE_M) {
                if !run_m_tile(row_tile, rows, m_start, TILE_M.min(m - m_start)) { return; }
            }
        }
    };
    if out_dim >= 64 && out_dim.saturating_mul(in_dim) >= 65_536 {
        GgmlThreadPool::global().parallel_for(out_dim, run);
    } else {
        run(0, out_dim);
    }
    if failed.load(Ordering::Relaxed) {
        return gemm_ggml_raw(kind, m, out_dim, in_dim, raw, a, c);
    }
    Ok(())
}

/// Computes `y[out_dim] = W_ggml[out_dim, in_dim] * x[in_dim]` directly from raw GGML blocks.
pub fn gemv_ggml_raw(
    kind: GgmlQuantKind,
    out_dim: usize,
    in_dim: usize,
    raw_weights: &[u8],
    x: &[f32],
    y: &mut [f32],
) -> Result<(), HalError> {
    if out_dim == 0 || x.len() < in_dim || y.len() < out_dim {
        return Err(HalError::InvalidArgument(
            "gemv_ggml_raw dimension mismatch".to_owned(),
        ));
    }
    let rb = kind.row_bytes(in_dim)?;
    let total_bytes = out_dim
        .checked_mul(rb)
        .ok_or_else(|| HalError::InvalidArgument("gemv_ggml_raw byte size overflow".to_owned()))?;
    if raw_weights.len() < total_bytes {
        return Err(HalError::InvalidArgument(format!(
            "gemv_ggml_raw weight buffer {} < expected {total_bytes}",
            raw_weights.len()
        )));
    }
    let x_in = &x[..in_dim];
    let pool = GgmlThreadPool::global();
    if pool.thread_count() > 1 && out_dim >= 64 && out_dim.saturating_mul(in_dim) >= 65_536 {
        let y_ptr = SyncMutPtr(y.as_mut_ptr());
        pool.parallel_for(out_dim, move |row_start, row_end| {
            let ptr = y_ptr;
            // SAFETY: `parallel_for` partitions `0..out_dim` into disjoint `[row_start, row_end)`
            // ranges and joins all workers before returning.
            let out_slice =
                unsafe { std::slice::from_raw_parts_mut(ptr.0.add(row_start), row_end - row_start) };
            for (local_idx, out_slot) in out_slice.iter_mut().enumerate() {
                let row_idx = row_start + local_idx;
                let row_bytes = &raw_weights[row_idx * rb..(row_idx + 1) * rb];
                *out_slot = dot_ggml_row(kind, row_bytes, x_in);
            }
        });
    } else {
        for (row_idx, out_slot) in y.iter_mut().take(out_dim).enumerate() {
            let row_bytes = &raw_weights[row_idx * rb..(row_idx + 1) * rb];
            *out_slot = dot_ggml_row(kind, row_bytes, x_in);
        }
    }
    Ok(())
}

/// Computes `C[m, out_dim] = A[m, in_dim] * W_ggml[out_dim, in_dim]^T` directly from raw GGML blocks.
pub fn gemm_ggml_raw(
    kind: GgmlQuantKind,
    m: usize,
    out_dim: usize,
    in_dim: usize,
    raw_weights: &[u8],
    a: &[f32],
    c: &mut [f32],
) -> Result<(), HalError> {
    if m == 0
        || out_dim == 0
        || a.len() < m.saturating_mul(in_dim)
        || c.len() < m.saturating_mul(out_dim)
    {
        return Err(HalError::InvalidArgument(
            "gemm_ggml_raw dimension mismatch".to_owned(),
        ));
    }
    if m == 1 {
        return gemv_ggml_raw(
            kind,
            out_dim,
            in_dim,
            raw_weights,
            &a[..in_dim],
            &mut c[..out_dim],
        );
    }
    let rb = kind.row_bytes(in_dim)?;
    let total_bytes = out_dim
        .checked_mul(rb)
        .ok_or_else(|| HalError::InvalidArgument("gemm_ggml_raw byte size overflow".to_owned()))?;
    if raw_weights.len() < total_bytes {
        return Err(HalError::InvalidArgument(format!(
            "gemm_ggml_raw weight buffer {} < expected {total_bytes}",
            raw_weights.len()
        )));
    }
    let total_tasks = m.checked_mul(out_dim).ok_or_else(|| {
        HalError::InvalidArgument("gemm_ggml_raw output dimension overflow".to_owned())
    })?;
    let pool = GgmlThreadPool::global();
    if pool.thread_count() > 1
        && total_tasks >= 64
        && total_tasks.saturating_mul(in_dim) >= 65_536
    {
        let c_ptr = SyncMutPtr(c.as_mut_ptr());
        pool.parallel_for(total_tasks, move |start, end| {
            let ptr = c_ptr;
            let mut idx = start;
            while idx < end {
                let b = idx / out_dim;
                let row_start = idx % out_dim;
                let count = (end - idx).min(out_dim - row_start);
                let x_in = &a[b * in_dim..(b + 1) * in_dim];
                // SAFETY: `parallel_for` partitions `0..m*out_dim` into disjoint `[start, end)`
                // ranges, so each `b * out_dim + row_start..+count` slice is uniquely owned.
                let out_slice = unsafe {
                    std::slice::from_raw_parts_mut(ptr.0.add(b * out_dim + row_start), count)
                };
                for (local_idx, out_slot) in out_slice.iter_mut().enumerate() {
                    let row_idx = row_start + local_idx;
                    let row_bytes = &raw_weights[row_idx * rb..(row_idx + 1) * rb];
                    *out_slot = dot_ggml_row(kind, row_bytes, x_in);
                }
                idx += count;
            }
        });
    } else {
        for b in 0..m {
            let x_in = &a[b * in_dim..(b + 1) * in_dim];
            let c_out = &mut c[b * out_dim..(b + 1) * out_dim];
            for (row_idx, out_slot) in c_out.iter_mut().enumerate() {
                let row_bytes = &raw_weights[row_idx * rb..(row_idx + 1) * rb];
                *out_slot = dot_ggml_row(kind, row_bytes, x_in);
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{GgmlQuantKind, dequant_ggml_row, gemv_ggml_raw, iq_tables};

    #[repr(C)]
    struct PrismGgmlIqTableBlobC {
        iq2xxs_grid: [u64; 256],
        iq2xs_grid: [u64; 512],
        iq2s_grid: [u64; 1024],
        iq3xxs_grid: [u32; 256],
        iq3s_grid: [u32; 512],
        iq1s_grid_gpu: [u32; 2048],
        ksigns_iq2xs: [u8; 128],
        kmask_iq2xs: [u8; 8],
        kvalues_iq4nl: [i8; 16],
        kvalues_mxfp4: [i8; 16],
        reserved_pad: [u8; 8],
    }

    unsafe extern "C" {
        fn prism_hal_cpu_gemv_ggml_abi_simd(
            abi_kind: u32,
            out_dim: usize,
            in_dim: usize,
            x: *const f32,
            raw_w: *const u8,
            y: *mut f32,
        ) -> std::ffi::c_int;
        fn prism_hal_cpu_iq_table_blob() -> *const PrismGgmlIqTableBlobC;
        fn prism_hal_cpu_gemm_f32_tiled(
            m: usize, n: usize, k: usize, a: *const f32, b: *const f32, c: *mut f32, trans_b: std::ffi::c_int,
        ) -> std::ffi::c_int;
    }

    const ALL_25_KINDS: [(GgmlQuantKind, u32, u32, usize, usize); 25] = [
        (GgmlQuantKind::F16, 0, 1, 1, 2),
        (GgmlQuantKind::Bf16, 1, 30, 1, 2),
        (GgmlQuantKind::Q40, 2, 2, 32, 18),
        (GgmlQuantKind::Q80, 3, 8, 32, 34),
        (GgmlQuantKind::Q4K, 4, 12, 256, 144),
        (GgmlQuantKind::Q6K, 5, 14, 256, 210),
        (GgmlQuantKind::F32, 6, 0, 1, 4),
        (GgmlQuantKind::Q50, 7, 6, 32, 22),
        (GgmlQuantKind::Q51, 8, 7, 32, 24),
        (GgmlQuantKind::Q3K, 9, 11, 256, 110),
        (GgmlQuantKind::Q5K, 10, 13, 256, 176),
        (GgmlQuantKind::Iq4Nl, 11, 20, 32, 18),
        (GgmlQuantKind::Iq4Xs, 12, 23, 256, 136),
        (GgmlQuantKind::Mxfp4, 13, 39, 32, 17),
        (GgmlQuantKind::Q41, 14, 3, 32, 20),
        (GgmlQuantKind::Q2K, 15, 10, 256, 84),
        (GgmlQuantKind::Iq2Xxs, 16, 16, 256, 66),
        (GgmlQuantKind::Iq2Xs, 17, 17, 256, 74),
        (GgmlQuantKind::Iq3Xxs, 18, 18, 256, 98),
        (GgmlQuantKind::Iq1S, 19, 19, 256, 50),
        (GgmlQuantKind::Iq3S, 20, 21, 256, 110),
        (GgmlQuantKind::Iq2S, 21, 22, 256, 82),
        (GgmlQuantKind::Iq1M, 22, 29, 256, 56),
        (GgmlQuantKind::Tq10, 23, 34, 256, 54),
        (GgmlQuantKind::Tq20, 24, 35, 256, 66),
    ];

    fn make_test_blocks(kind: GgmlQuantKind, out_dim: usize, in_dim: usize, seed: usize) -> Vec<u8> {
        let rb = kind.row_bytes(in_dim).unwrap_or(0);
        let mut raw = vec![0u8; out_dim * rb];
        for (idx, byte) in raw.iter_mut().enumerate() {
            *byte = ((idx * 37 + seed * 13 + 7) & 0xFF) as u8;
        }
        if kind == GgmlQuantKind::F32 {
            for (slot, chunk) in raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let val = ((slot as f32) * 0.125) - 2.0;
                chunk.copy_from_slice(&val.to_le_bytes());
            }
            return raw;
        }
        if kind == GgmlQuantKind::F16 {
            for (slot, chunk) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let sign = if slot % 3 == 0 { 0x8000u16 } else { 0u16 };
                let bits = sign | (0x3400 + ((slot * 17) as u16 & 0x07FF));
                chunk.copy_from_slice(&bits.to_le_bytes());
            }
            return raw;
        }
        if kind == GgmlQuantKind::Bf16 {
            for (slot, chunk) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let val = (((slot % 19) as f32) - 9.0) * 0.25;
                let top = (val.to_bits() >> 16) as u16;
                chunk.copy_from_slice(&top.to_le_bytes());
            }
            return raw;
        }
        let be = kind.block_elems();
        let bb = kind.block_bytes();
        let nb = in_dim / be;
        let scales_f16: [[u8; 2]; 4] = [
            [0x00, 0x38], // +0.5
            [0x00, 0xB8], // -0.5
            [0x00, 0x00], // 0.0
            [0x00, 0x34], // +0.25
        ];
        for row in 0..out_dim {
            for b in 0..nb {
                let blk = &mut raw[row * rb + b * bb..row * rb + (b + 1) * bb];
                let sc_pair = scales_f16[(row + b + seed) % scales_f16.len()];
                match kind {
                    GgmlQuantKind::Mxfp4 => blk[0] = 126 + ((row + b) % 4) as u8,
                    GgmlQuantKind::Q2K => {
                        blk[80] = sc_pair[0];
                        blk[81] = sc_pair[1];
                        blk[82] = 0x00;
                        blk[83] = 0x34;
                    }
                    GgmlQuantKind::Q3K => {
                        blk[108] = sc_pair[0];
                        blk[109] = sc_pair[1];
                    }
                    GgmlQuantKind::Q41 | GgmlQuantKind::Q51 | GgmlQuantKind::Q4K | GgmlQuantKind::Q5K => {
                        blk[0] = sc_pair[0];
                        blk[1] = sc_pair[1];
                        blk[2] = 0x00;
                        blk[3] = if (row + b) % 2 == 0 { 0x34 } else { 0xB4 };
                    }
                    GgmlQuantKind::Q6K => {
                        blk[208] = sc_pair[0];
                        blk[209] = sc_pair[1];
                    }
                    GgmlQuantKind::Iq1M => {
                        // Set finite f16 bits in top nibbles of scales[0..4] (u16s at 48..56)
                        let s_bits = u16::from_le_bytes(sc_pair);
                        for k in 0..4 {
                            let off = 48 + k * 2;
                            let low = u16::from_le_bytes([blk[off], blk[off + 1]]) & 0x0FFF;
                            let nib = (s_bits >> (k * 4)) & 0x000F;
                            let word = low | (nib << 12);
                            blk[off..off + 2].copy_from_slice(&word.to_le_bytes());
                        }
                    }
                    GgmlQuantKind::Tq10 => {
                        // Clamp qs bytes to valid 0..243 range and qh to 0..81
                        for qb in &mut blk[0..48] {
                            *qb %= 243;
                        }
                        for qb in &mut blk[48..52] {
                            *qb %= 81;
                        }
                    }
                    GgmlQuantKind::Tq20 => {
                        blk[64] = sc_pair[0];
                        blk[65] = sc_pair[1];
                    }
                    _ => {
                        blk[0] = sc_pair[0];
                        blk[1] = sc_pair[1];
                    }
                }
                if kind == GgmlQuantKind::Tq10 {
                    blk[52] = sc_pair[0];
                    blk[53] = sc_pair[1];
                }
            }
        }
        raw
    }

    #[test]
    fn all_25_ggml_type_ids_abi_and_layouts_roundtrip() {
        assert_eq!(ALL_25_KINDS.len(), 25);
        for (idx, &(kind, abi, ggml_id, elems, bytes)) in ALL_25_KINDS.iter().enumerate() {
            assert_eq!(abi, idx as u32, "{kind:?} abi mismatch");
            assert_eq!(kind.as_abi_u32(), abi);
            assert_eq!(kind.ggml_type_id(), ggml_id);
            assert_eq!(GgmlQuantKind::from_ggml_type_id(ggml_id), Some(kind));
            assert_eq!(kind.block_elems(), elems);
            assert_eq!(kind.block_bytes(), bytes);
        }
        assert_eq!(GgmlQuantKind::from_ggml_type_id(999), None);
    }

    #[test]
    fn c_iq_table_blob_matches_rust_bit_for_bit() -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(size_of::<PrismGgmlIqTableBlobC>(), 25_776);
        let ptr = unsafe { prism_hal_cpu_iq_table_blob() };
        assert!(!ptr.is_null());
        let blob = unsafe { &*ptr };
        assert_eq!(blob.iq2xxs_grid, iq_tables::IQ2XXS_GRID);
        assert_eq!(blob.iq2xs_grid, iq_tables::IQ2XS_GRID);
        assert_eq!(blob.iq2s_grid, iq_tables::IQ2S_GRID);
        assert_eq!(blob.iq3xxs_grid, iq_tables::IQ3XXS_GRID);
        assert_eq!(blob.iq3s_grid, iq_tables::IQ3S_GRID);
        assert_eq!(blob.iq1s_grid_gpu, iq_tables::IQ1S_GRID_GPU);
        assert_eq!(blob.ksigns_iq2xs, iq_tables::KSIGNS_IQ2XS);
        assert_eq!(blob.kmask_iq2xs, iq_tables::KMASK_IQ2XS);
        assert_eq!(blob.kvalues_iq4nl, iq_tables::KVALUES_IQ4NL);
        assert_eq!(blob.kvalues_mxfp4, iq_tables::KVALUES_MXFP4);
        Ok(())
    }

    #[test]
    fn all_25_ggml_formats_dequant_rust_dot_and_c_simd_agree()
    -> Result<(), Box<dyn std::error::Error>> {
        let cpu_dev = crate::HalDevice::initialize(prism_protocol::AccelBackend::Cpu, None)?;
        for &(kind, abi, ggml_id, _, _) in &ALL_25_KINDS {
            let in_dim = kind.block_elems().max(256);
            let rb = kind.row_bytes(in_dim)?;
            let out_dim = 5usize;
            let mut raw = make_test_blocks(kind, out_dim, in_dim, 3);
            // Exercise edge cases on row 4: max grid indices, all-1 sign bits, parity bit, zero/negative scales
            if !matches!(
                kind,
                GgmlQuantKind::F32 | GgmlQuantKind::F16 | GgmlQuantKind::Bf16 | GgmlQuantKind::Tq10
            ) {
                let row4 = &mut raw[4 * rb..5 * rb];
                for b in row4.iter_mut() {
                    *b = 0xFF;
                }
                let bb = kind.block_bytes();
                for b_idx in 0..(in_dim / kind.block_elems()) {
                    let blk = &mut row4[b_idx * bb..(b_idx + 1) * bb];
                    let neg_half = [0x00u8, 0xB8u8];
                    match kind {
                        GgmlQuantKind::Mxfp4 => blk[0] = 127,
                        GgmlQuantKind::Q2K => {
                            blk[80..82].copy_from_slice(&neg_half);
                            blk[82..84].copy_from_slice(&[0x00, 0x00]);
                        }
                        GgmlQuantKind::Q3K => blk[108..110].copy_from_slice(&neg_half),
                        GgmlQuantKind::Q41 | GgmlQuantKind::Q51 | GgmlQuantKind::Q4K | GgmlQuantKind::Q5K => {
                            blk[0..2].copy_from_slice(&neg_half);
                            blk[2..4].copy_from_slice(&[0x00, 0x38]);
                        }
                        GgmlQuantKind::Q6K => blk[208..210].copy_from_slice(&neg_half),
                        GgmlQuantKind::Iq1M => {
                            for k in 0..4 {
                                let off = 48 + k * 2;
                                let nib = (0xB800u16 >> (k * 4)) & 0x000F;
                                let word = 0x0FFFu16 | (nib << 12);
                                blk[off..off + 2].copy_from_slice(&word.to_le_bytes());
                            }
                        }
                        GgmlQuantKind::Tq20 => blk[64..66].copy_from_slice(&neg_half),
                        _ => blk[0..2].copy_from_slice(&neg_half),
                    }
                }
            } else if kind == GgmlQuantKind::Tq10 {
                let row4 = &mut raw[4 * rb..5 * rb];
                let bb = kind.block_bytes();
                for b_idx in 0..(in_dim / kind.block_elems()) {
                    let blk = &mut row4[b_idx * bb..(b_idx + 1) * bb];
                    blk[0..48].fill(242);
                    blk[48..52].fill(80);
                    blk[52..54].copy_from_slice(&[0x00, 0xB8]);
                }
            }
            let x: Vec<f32> = (0..in_dim)
                .map(|i| (((i % 17) as f32) - 8.0) * 0.125)
                .collect();

            let mut y_rust = vec![0.0_f32; out_dim];
            gemv_ggml_raw(kind, out_dim, in_dim, &raw, &x, &mut y_rust)?;

            let mut y_c_type = vec![0.0_f32; out_dim];
            let rc_type = unsafe {
                crate::prism_hal_cpu_gemv_ggml_simd(
                    ggml_id,
                    out_dim,
                    in_dim,
                    x.as_ptr(),
                    raw.as_ptr(),
                    y_c_type.as_mut_ptr(),
                )
            };
            assert_eq!(rc_type, 0, "C SIMD failed ggml_type={ggml_id} ({kind:?})");

            let mut y_c_abi = vec![0.0_f32; out_dim];
            let rc_abi = unsafe {
                prism_hal_cpu_gemv_ggml_abi_simd(
                    abi,
                    out_dim,
                    in_dim,
                    x.as_ptr(),
                    raw.as_ptr(),
                    y_c_abi.as_mut_ptr(),
                )
            };
            assert_eq!(rc_abi, 0, "C SIMD ABI failed abi={abi} ({kind:?})");

            let mut y_wrap = vec![0.0_f32; out_dim];
            cpu_dev.gemv_ggml_cpu_simd(kind, out_dim, in_dim, &raw, &x, &mut y_wrap)?;

            let mut deq = vec![0.0_f32; in_dim];
            for row in 0..out_dim {
                dequant_ggml_row(kind, in_dim, &raw[row * rb..(row + 1) * rb], &mut deq)?;
                let expected: f32 = deq.iter().zip(&x).map(|(w, xv)| w * xv).sum();
                assert!(
                    expected.is_finite(),
                    "{kind:?} row {row} expected non-finite"
                );
                assert!(
                    (y_rust[row] - expected).abs() < 1e-4,
                    "{kind:?} row {row} rust_dot={} != deq_dot={expected}",
                    y_rust[row]
                );
                assert!(
                    (y_c_type[row] - expected).abs() < 1e-4,
                    "{kind:?} row {row} c_type_dot={} != deq_dot={expected}",
                    y_c_type[row]
                );
                assert!(
                    (y_c_abi[row] - expected).abs() < 1e-4,
                    "{kind:?} row {row} c_abi_dot={} != deq_dot={expected}",
                    y_c_abi[row]
                );
                assert!(
                    (y_wrap[row] - expected).abs() < 1e-4,
                    "{kind:?} row {row} wrap_dot={} != deq_dot={expected}",
                    y_wrap[row]
                );
            }
        }
        Ok(())
    }

    #[test]
    fn tiled_ggml_matches_scalar_on_partial_tiles_and_rejects_short_buffers()
    -> Result<(), Box<dyn std::error::Error>> {
        let (rows, cols, batch) = (259, 512, 9);
        let a: Vec<_> = (0..batch * cols).map(|i| ((i % 19) as f32 - 9.0) / 13.0).collect();
        for kind in [GgmlQuantKind::Q4K, GgmlQuantKind::Q6K, GgmlQuantKind::Q40, GgmlQuantKind::Q80] {
            let raw = make_test_blocks(kind, rows, cols, 13);
            let mut tiled = vec![f32::NAN; rows * batch];
            let mut reference = vec![0.0; rows * batch];
            super::gemm_ggml_raw(kind, batch, rows, cols, &raw, &a, &mut reference)?;
            super::gemm_ggml_cpu_simd(kind, batch, rows, cols, &raw, &a, &mut tiled)?;
            for (idx, (&got, want)) in tiled.iter().zip(reference).enumerate() {
                let tol = if kind == GgmlQuantKind::Q6K { 0.003 } else { 0.0001 } * (1.0 + want.abs());
                assert!((got - want).abs() < tol, "{kind:?} idx={idx}: {got} vs {want}");
            }
            assert!(super::gemm_ggml_cpu_simd(kind, batch, rows, cols, &raw[1..], &a, &mut tiled).is_err());
        }
        Ok(())
    }

    #[test]
    fn tiled_sgemm_matches_cpu_reference_and_rejects_invalid_args()
    -> Result<(), Box<dyn std::error::Error>> {
        let cpu_dev = crate::HalDevice::initialize(prism_protocol::AccelBackend::Cpu, None)?;
        for &(m, n, k) in &[(1usize, 1usize, 1usize), (3, 5, 7), (4, 8, 64), (17, 33, 131), (69, 137, 263)] {
            let a: Vec<f32> = (0..m * k).map(|i| (((i * 7) % 23) as f32 - 11.0) * 0.05).collect();
            let b: Vec<f32> = (0..n * k).map(|i| (((i * 11) % 19) as f32 - 9.0) * 0.05).collect();
            for trans_b in [false, true] {
                let mut expected = vec![0.0_f32; m * n];
                let mut got = vec![f32::NAN; m * n];
                cpu_dev.gemm_f32(crate::GemmShape { m, n, k, trans_b }, &a, &b, &mut expected)?;
                let rc = unsafe {
                    prism_hal_cpu_gemm_f32_tiled(m, n, k, a.as_ptr(), b.as_ptr(), got.as_mut_ptr(), i32::from(trans_b))
                };
                assert_eq!(rc, 0, "tiled SGEMM failed m={m} n={n} k={k} trans_b={trans_b}");
                let max_abs_diff = got.iter().zip(&expected).fold(0.0_f32, |acc, (g, e)| acc.max((g - e).abs()));
                assert!(max_abs_diff < 1e-4, "m={m} n={n} k={k} trans_b={trans_b} max_abs_diff={max_abs_diff}");
            }
        }
        let mut dummy = [0.0_f32; 4];
        assert_eq!(unsafe { prism_hal_cpu_gemm_f32_tiled(0, 2, 2, dummy.as_ptr(), dummy.as_ptr(), dummy.as_mut_ptr(), 0) }, -1);
        assert_eq!(unsafe { prism_hal_cpu_gemm_f32_tiled(2, 2, 2, std::ptr::null(), dummy.as_ptr(), dummy.as_mut_ptr(), 0) }, -1);
        Ok(())
    }

    #[test]
    fn q6k_small_matrix_simd_matches_raw_and_c_gemv_parity()
    -> Result<(), Box<dyn std::error::Error>> {
        let (rows, cols, batch) = (37, 256, 7);
        let raw = make_test_blocks(GgmlQuantKind::Q6K, rows, cols, 19);
        let a: Vec<f32> = (0..batch * cols).map(|i| ((i % 23) as f32 - 11.0) * 0.0625).collect();
        let mut c_simd = vec![f32::NAN; batch * rows];
        let mut c_raw = vec![0.0_f32; batch * rows];
        super::gemm_ggml_cpu_simd(GgmlQuantKind::Q6K, batch, rows, cols, &raw, &a, &mut c_simd)?;
        super::gemm_ggml_raw(GgmlQuantKind::Q6K, batch, rows, cols, &raw, &a, &mut c_raw)?;
        let max_abs_diff = c_simd.iter().zip(&c_raw).fold(0.0_f32, |acc, (g, w)| acc.max((g - w).abs()));
        assert!(max_abs_diff < 1e-4, "Q6K small-matrix parity max_abs_diff={max_abs_diff}");
        let mut y_c = vec![0.0_f32; rows];
        let rc = unsafe {
            crate::prism_hal_cpu_gemv_ggml_simd(GgmlQuantKind::Q6K.ggml_type_id(), rows, cols, a.as_ptr(), raw.as_ptr(), y_c.as_mut_ptr())
        };
        assert_eq!(rc, 0);
        let batch0_diff = c_simd[..rows].iter().zip(&y_c).fold(0.0_f32, |acc, (g, y)| acc.max((g - y).abs()));
        assert!(batch0_diff < 1e-6, "Q6K batch 0 vs C SIMD GEMV diff={batch0_diff}");
        Ok(())
    }

    #[test]
    fn persistent_pool_gemv_and_gemm_match_scalar_across_repeated_and_concurrent_calls()
    -> Result<(), Box<dyn std::error::Error>> {
        use super::dot::dot_ggml_row;
        use super::gemm_ggml_raw;
        use std::sync::Arc;

        let kind = GgmlQuantKind::Q80;
        let out_dim = 256;
        let in_dim = 512;
        let m = 4;
        let rb = kind.row_bytes(in_dim)?;
        let mut raw = vec![0u8; out_dim * rb];
        for (i, b) in raw.iter_mut().enumerate() {
            *b = ((i.wrapping_mul(37) ^ (i >> 3)) & 0xFF) as u8;
        }
        // Set valid F16 scale bytes (0x3C00 = 1.0) at each 34-byte Q8_0 block header.
        for row in 0..out_dim {
            for blk in 0..(in_dim / 32) {
                let off = row * rb + blk * 34;
                raw[off] = 0x00;
                raw[off + 1] = 0x3C;
            }
        }

        let mut a = vec![0.0_f32; m * in_dim];
        for (i, v) in a.iter_mut().enumerate() {
            *v = ((i % 29) as f32 - 14.0) * 0.05;
        }

        let mut expected_c = vec![0.0_f32; m * out_dim];
        for b in 0..m {
            let x_in = &a[b * in_dim..(b + 1) * in_dim];
            for row in 0..out_dim {
                expected_c[b * out_dim + row] =
                    dot_ggml_row(kind, &raw[row * rb..(row + 1) * rb], x_in);
            }
        }

        for _ in 0..8 {
            let mut y = vec![0.0_f32; out_dim];
            gemv_ggml_raw(kind, out_dim, in_dim, &raw, &a[..in_dim], &mut y)?;
            for row in 0..out_dim {
                assert!(
                    (y[row] - expected_c[row]).abs() < 1e-5,
                    "gemv row {row}: {} != {}",
                    y[row],
                    expected_c[row]
                );
            }

            let mut c = vec![0.0_f32; m * out_dim];
            gemm_ggml_raw(kind, m, out_dim, in_dim, &raw, &a, &mut c)?;
            for idx in 0..c.len() {
                assert!(
                    (c[idx] - expected_c[idx]).abs() < 1e-5,
                    "gemm idx {idx}: {} != {}",
                    c[idx],
                    expected_c[idx]
                );
            }
        }

        let raw_arc = Arc::new(raw);
        let a_arc = Arc::new(a);
        let expected_arc = Arc::new(expected_c);
        let mut handles = Vec::new();
        for tid in 0..4 {
            let raw_c = Arc::clone(&raw_arc);
            let a_c = Arc::clone(&a_arc);
            let exp_c = Arc::clone(&expected_arc);
            handles.push(std::thread::spawn(move || -> Result<(), String> {
                for iter in 0..4 {
                    if (tid + iter) % 2 == 0 {
                        let mut y = vec![0.0_f32; out_dim];
                        gemv_ggml_raw(kind, out_dim, in_dim, &raw_c, &a_c[..in_dim], &mut y)
                            .map_err(|e| e.to_string())?;
                        for row in 0..out_dim {
                            if (y[row] - exp_c[row]).abs() >= 1e-5 {
                                return Err(format!("concurrent gemv mismatch at row {row}"));
                            }
                        }
                    } else {
                        let mut c = vec![0.0_f32; m * out_dim];
                        gemm_ggml_raw(kind, m, out_dim, in_dim, &raw_c, &a_c, &mut c)
                            .map_err(|e| e.to_string())?;
                        for idx in 0..c.len() {
                            if (c[idx] - exp_c[idx]).abs() >= 1e-5 {
                                return Err(format!("concurrent gemm mismatch at idx {idx}"));
                            }
                        }
                    }
                }
                Ok(())
            }));
        }
        for handle in handles {
            let res = handle
                .join()
                .map_err(|_| "concurrent ggml worker thread panicked".to_owned())?;
            res.map_err(std::io::Error::other)?;
        }
        Ok(())
    }

    #[test]
    fn thread_pool_propagates_worker_and_main_panics_and_recovers_parallelism()
    -> Result<(), Box<dyn std::error::Error>> {
        use std::collections::HashSet;
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicUsize, Ordering};

        let pool = super::GgmlThreadPool::new();
        let threads = pool.thread_count();
        let total = threads * 8;

        // 1. Main-thread panic must wait for workers, poison `dispatch_lock`, and propagate.
        let main_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            pool.parallel_for(total, |start, _end| {
                if start == 0 {
                    panic!("main chunk boom");
                }
            });
        }));
        let Err(main_err) = main_res else {
            return Err("expected main-thread panic to propagate".into());
        };
        let has_main_msg = main_err
            .downcast_ref::<&str>()
            .is_some_and(|s| s.contains("main chunk boom"))
            || main_err
                .downcast_ref::<String>()
                .is_some_and(|s| s.contains("main chunk boom"));
        assert!(has_main_msg, "unexpected main panic payload");

        // 2. Worker-thread panic (when workers exist) must be captured and rethrown on caller.
        if threads >= 2 {
            let worker_res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                pool.parallel_for(total, |start, _end| {
                    if start > 0 {
                        panic!("worker chunk boom");
                    }
                });
            }));
            let Err(worker_err) = worker_res else {
                return Err("expected worker-thread panic to propagate".into());
            };
            let has_worker_msg = worker_err
                .downcast_ref::<&str>()
                .is_some_and(|s| s.contains("worker chunk boom"))
                || worker_err
                    .downcast_ref::<String>()
                    .is_some_and(|s| s.contains("worker chunk boom"));
            assert!(has_worker_msg, "unexpected worker panic payload");
        }

        // 3. Subsequent normal job must recover from poisoned `dispatch_lock` without deadlocking
        //    and continue using all worker threads.
        let completed = AtomicUsize::new(0);
        let seen_threads = Mutex::new(HashSet::new());
        pool.parallel_for(total, |start, end| {
            completed.fetch_add(end - start, Ordering::Relaxed);
            let mut guard = seen_threads
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.insert(std::thread::current().id());
        });
        assert_eq!(completed.load(Ordering::Relaxed), total);
        let worker_threads_used = seen_threads
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .len();
        if threads >= 2 {
            assert!(
                worker_threads_used >= 2,
                "expected multi-threaded recovery after poison, saw {worker_threads_used} threads"
            );
        }
        Ok(())
    }
}
