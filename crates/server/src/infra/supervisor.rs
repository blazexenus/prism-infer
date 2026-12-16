//! HA Supervisors:
//! - `ShmSupervisor`: master/worker SHM 3-second heartbeat self-healing & orphan handle reaper
//! - `DeviceHealthGuard`: multi-device `HalDeviceHealth` thermal/ECC quarantine guard (Fail-Closed)

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use prism_hal::shm::ShmRegion;
use prism_hal::{HalDevice, HalDeviceHealth, HalError};

pub use crate::domain::supervisor::*;

const FNV1A_OFFSET_BASIS: u32 = 0x811c_9dc5;
const FNV1A_PRIME: u32 = 0x0100_0193;
const SHM_HASH_MASK: u32 = 0x00FF_FFFF;
const WEIGHT_HEALTHY: u32 = 100;
const WEIGHT_THROTTLED: u32 = 25;
static SHM_INSTANCE_SEQ: AtomicU64 = AtomicU64::new(1);
static LEASE_ID_SEQ: AtomicU64 = AtomicU64::new(1);

pub type RecoveryCallback = Arc<dyn Fn(&ShmRecoveryContext) -> Result<(), String> + Send + Sync>;

/// Reads a snapshot of `ShmControlBlock` from `ShmRegion` via volatile/atomic loads (no `&[u8]` data race).
pub fn read_shm_control_block(shm: &ShmRegion) -> Result<ShmControlBlock, SupervisorError> {
    let mut hdr = [0u8; SHM_HEADER_BYTES];
    shm.read_bytes_volatile(0, &mut hdr)
        .map_err(|e| SupervisorError::Shm(e.to_string()))?;
    let mut block = ShmControlBlock::decode_from(&hdr)?;
    block.generation = shm
        .read_u64_atomic(SHM_GEN_OFFSET)
        .map_err(|e| SupervisorError::Shm(e.to_string()))?;
    block.last_heartbeat_unix_ms = shm
        .read_u64_atomic(SHM_HEARTBEAT_OFFSET)
        .map_err(|e| SupervisorError::Shm(e.to_string()))?;
    let flags = shm
        .read_u32_atomic(SHM_FLAGS_WORD_OFFSET)
        .map_err(|e| SupervisorError::Shm(e.to_string()))?;
    block.state = (flags & 0xFF) as u8;
    block.device_lost = ((flags >> 8) & 0xFF) != 0;
    Ok(block)
}

struct DeviceSlotState {
    record: DeviceHealthRecord,
    ecc_latched: bool,
    last_checked_at: Instant,
}

/// Multi-device health guard enforcing Fail-Closed thermal & ECC quarantine.
pub struct DeviceHealthGuard {
    thresholds: DeviceHealthThresholds,
    slots: RwLock<BTreeMap<i32, DeviceSlotState>>,
}

impl DeviceHealthGuard {
    #[must_use]
    pub fn with_devices(device_ids: &[i32], thresholds: DeviceHealthThresholds) -> Self {
        let now = Instant::now();
        let stale = now
            .checked_sub(Duration::from_millis(thresholds.probe_interval_ms + 1))
            .unwrap_or(now);
        let slots = device_ids
            .iter()
            .map(|&id| {
                (
                    id,
                    DeviceSlotState {
                        record: DeviceHealthRecord::quarantined(
                            id,
                            QuarantineReason::ProbeFailed,
                            "probe pending".to_owned(),
                        ),
                        ecc_latched: false,
                        last_checked_at: stale,
                    },
                )
            })
            .collect();
        Self {
            thresholds,
            slots: RwLock::new(slots),
        }
    }

    #[must_use]
    pub fn discover_from_hal(device: &HalDevice, thresholds: DeviceHealthThresholds) -> Self {
        let mut ids = vec![0i32];
        for dev_id in 1..MAX_PROBE_DEVICE_INDEX {
            if device.query_device_health_for(dev_id).is_ok() {
                ids.push(dev_id);
            } else {
                break;
            }
        }
        let guard = Self::with_devices(&ids, thresholds);
        guard.refresh(device, true);
        guard
    }

    pub fn refresh(&self, device: &HalDevice, force: bool) {
        let interval = Duration::from_millis(self.thresholds.probe_interval_ms);
        let ids: Vec<i32> = self
            .slots
            .read()
            .map(|g| {
                g.iter()
                    .filter(|(_, s)| force || s.last_checked_at.elapsed() >= interval)
                    .map(|(&id, _)| id)
                    .collect()
            })
            .unwrap_or_default();
        for id in ids {
            self.evaluate_health(id, device.query_device_health_for(id));
        }
    }

    pub fn evaluate_health(
        &self,
        device_id: i32,
        probe: Result<HalDeviceHealth, HalError>,
    ) -> DeviceHealthRecord {
        let now = Instant::now();
        let Ok(mut guard) = self.slots.write() else {
            return DeviceHealthRecord::quarantined(
                device_id,
                QuarantineReason::ProbeFailed,
                "health lock poisoned".to_owned(),
            );
        };
        let slot = guard.entry(device_id).or_insert_with(|| DeviceSlotState {
            record: DeviceHealthRecord::quarantined(
                device_id,
                QuarantineReason::ProbeFailed,
                "uninitialized".to_owned(),
            ),
            ecc_latched: false,
            last_checked_at: now,
        });
        slot.last_checked_at = now;
        let Ok(h) = probe else {
            let msg = probe
                .err()
                .map(|e| e.to_string())
                .unwrap_or_else(|| "probe failed".to_owned());
            set_quarantined(&mut slot.record, QuarantineReason::ProbeFailed, msg.clone());
            tracing::error!(device_id, error = %msg, "device quarantined: health probe failed");
            return slot.record.clone();
        };
        slot.record.temp_celsius = h.temp_celsius;
        slot.record.ecc_uncorrected_errors = h.ecc_uncorrected_errors;
        slot.record.vram_used_bytes = h.vram_used_bytes;
        slot.record.vram_total_bytes = h.vram_total_bytes;
        slot.record.throttled = h.throttled;
        slot.record.driver_healthy = h.healthy;
        if h.ecc_uncorrected_errors > self.thresholds.max_ecc_uncorrected {
            slot.ecc_latched = true;
        }
        let ceiling = self.thresholds.max_temp_celsius - self.thresholds.thermal_hysteresis_celsius;
        let over_temp = !h.temp_celsius.is_finite()
            || h.temp_celsius >= self.thresholds.max_temp_celsius
            || (slot.record.quarantine_reason == Some(QuarantineReason::ThermalLimitExceeded)
                && h.temp_celsius > ceiling);
        if slot.ecc_latched {
            set_quarantined(
                &mut slot.record,
                QuarantineReason::EccUncorrectedError,
                format!(
                    "ecc_uncorrected={} > {}",
                    h.ecc_uncorrected_errors, self.thresholds.max_ecc_uncorrected
                ),
            );
            tracing::error!(
                device_id,
                ecc = h.ecc_uncorrected_errors,
                "device quarantined: ECC error"
            );
        } else if !h.healthy {
            set_quarantined(
                &mut slot.record,
                QuarantineReason::DriverUnhealthy,
                "driver reported unhealthy".to_owned(),
            );
        } else if over_temp {
            set_quarantined(
                &mut slot.record,
                QuarantineReason::ThermalLimitExceeded,
                format!(
                    "temp_c={:.1} >= {:.1}",
                    h.temp_celsius, self.thresholds.max_temp_celsius
                ),
            );
            tracing::warn!(
                device_id,
                temp_c = h.temp_celsius,
                "device quarantined: thermal limit"
            );
        } else if self.thresholds.quarantine_on_throttle && h.throttled {
            set_quarantined(
                &mut slot.record,
                QuarantineReason::ThermalThrottled,
                "thermal throttling quarantine".to_owned(),
            );
        } else {
            slot.record.status = if h.throttled {
                DeviceHealthStatus::ThrottledDegraded
            } else {
                DeviceHealthStatus::Healthy
            };
            slot.record.dispatchable = true;
            slot.record.routing_weight = if h.throttled {
                WEIGHT_THROTTLED
            } else {
                WEIGHT_HEALTHY
            };
            slot.record.quarantine_reason = None;
            slot.record.detail = h
                .throttled
                .then(|| "thermal throttling active: routing weight reduced".to_owned());
        }
        slot.record.clone()
    }

    pub fn clear_quarantine(&self, device_id: i32) {
        if let Ok(mut g) = self.slots.write()
            && let Some(s) = g.get_mut(&device_id)
        {
            s.ecc_latched = false;
            s.record.quarantine_reason = None;
            s.record.detail = None;
        }
    }

    pub fn select_healthy_device(&self) -> Result<i32, SupervisorError> {
        let guard = self
            .slots
            .read()
            .map_err(|_| SupervisorError::Internal("health lock poisoned".to_owned()))?;
        guard
            .values()
            .filter(|s| s.record.dispatchable)
            .max_by_key(|s| (s.record.routing_weight, std::cmp::Reverse(s.record.device_id)))
            .map(|s| s.record.device_id)
            .ok_or_else(|| {
                guard
                    .values()
                    .find_map(|s| {
                        s.record.quarantine_reason.map(|r| {
                            SupervisorError::DeviceQuarantined {
                                device_id: Some(s.record.device_id),
                                reason: r,
                                detail: s.record.detail.clone().unwrap_or_default(),
                            }
                        })
                    })
                    .unwrap_or_else(|| SupervisorError::DeviceQuarantined {
                        device_id: None,
                        reason: QuarantineReason::NoHealthyDevice,
                        detail: "no dispatchable devices".to_owned(),
                    })
            })
    }

    pub fn ensure_device_dispatchable(&self, device_id: i32) -> Result<u32, SupervisorError> {
        let guard = self
            .slots
            .read()
            .map_err(|_| SupervisorError::Internal("health lock poisoned".to_owned()))?;
        let slot = guard
            .get(&device_id)
            .ok_or_else(|| SupervisorError::DeviceQuarantined {
                device_id: Some(device_id),
                reason: QuarantineReason::ProbeFailed,
                detail: "device not registered".to_owned(),
            })?;
        if slot.record.dispatchable {
            Ok(slot.record.routing_weight)
        } else {
            Err(SupervisorError::DeviceQuarantined {
                device_id: Some(device_id),
                reason: slot
                    .record
                    .quarantine_reason
                    .unwrap_or(QuarantineReason::DriverUnhealthy),
                detail: slot
                    .record
                    .detail
                    .clone()
                    .unwrap_or_else(|| "device quarantined".to_owned()),
            })
        }
    }

    #[must_use]
    pub fn snapshot(&self) -> Vec<DeviceHealthRecord> {
        self.slots
            .read()
            .map(|g| g.values().map(|s| s.record.clone()).collect())
            .unwrap_or_default()
    }
}

fn set_quarantined(rec: &mut DeviceHealthRecord, reason: QuarantineReason, detail: String) {
    rec.status = DeviceHealthStatus::Quarantined;
    rec.dispatchable = false;
    rec.routing_weight = 0;
    rec.quarantine_reason = Some(reason);
    rec.detail = Some(detail);
}

struct WorkerSlot {
    worker_id: String,
    device_id: i32,
    role: ShmWorkerRole,
    models: Vec<String>,
    dispatchable: AtomicBool,
    inner: Mutex<WorkerInner>,
}

struct WorkerInner {
    state: ShmWorkerState,
    generation: u64,
    shm_name: Option<String>,
    shm: Option<ShmRegion>,
    last_heartbeat_at: Instant,
    last_shm_heartbeat_ms: u64,
    recovery_count: u64,
    reclaimed_orphan_handles: u64,
    last_recovery_duration_ms: Option<u64>,
    last_error: Option<String>,
    active_cancels: BTreeMap<u64, Arc<AtomicBool>>,
}

pub struct ShmRequestLease {
    slot: Arc<WorkerSlot>,
    lease_id: u64,
    active_leases: Arc<AtomicU64>,
}

impl Drop for ShmRequestLease {
    fn drop(&mut self) {
        self.active_leases.fetch_sub(1, Ordering::AcqRel);
        if let Ok(mut inner) = self.slot.inner.lock() {
            inner.active_cancels.remove(&self.lease_id);
        }
    }
}

/// Master/Worker SHM 3-second heartbeat self-healing supervisor & orphan handle reaper.
pub struct ShmSupervisor {
    instance_id: u64,
    config: ShmSupervisorConfig,
    workers: RwLock<BTreeMap<String, Arc<WorkerSlot>>>,
    recovery_cb: RwLock<Option<RecoveryCallback>>,
    total_reclaimed_orphans: AtomicU64,
    recovery_success_total: AtomicU64,
    recovery_failures_total: AtomicU64,
    active_leases: Arc<AtomicU64>,
}

impl Default for ShmSupervisor {
    fn default() -> Self {
        Self::new(ShmSupervisorConfig::default())
    }
}

impl ShmSupervisor {
    #[must_use]
    pub fn new(config: ShmSupervisorConfig) -> Self {
        Self {
            instance_id: SHM_INSTANCE_SEQ.fetch_add(1, Ordering::Relaxed),
            config: ShmSupervisorConfig {
                shm_ring_bytes: config.shm_ring_bytes.max(SHM_HEADER_BYTES),
                ..config
            },
            workers: RwLock::new(BTreeMap::new()),
            recovery_cb: RwLock::new(None),
            total_reclaimed_orphans: AtomicU64::new(0),
            recovery_success_total: AtomicU64::new(0),
            recovery_failures_total: AtomicU64::new(0),
            active_leases: Arc::new(AtomicU64::new(0)),
        }
    }

    pub fn set_recovery_callback(&self, cb: RecoveryCallback) {
        if let Ok(mut g) = self.recovery_cb.write() {
            *g = Some(cb);
        }
    }

    pub fn register_worker(
        &self,
        worker_id: &str,
        device_id: i32,
        models: Vec<String>,
    ) -> Result<String, SupervisorError> {
        let shm_name = make_shm_name(self.instance_id, worker_id, 1);
        let now_unix = unix_now_ms();
        let region = create_initialized_shm(
            &shm_name,
            self.config.shm_ring_bytes,
            device_id,
            1,
            now_unix,
        )?;
        self.insert_slot(
            worker_id,
            device_id,
            ShmWorkerRole::SubprocessShm,
            models,
            Some((shm_name.clone(), region)),
            now_unix,
        )?;
        Ok(shm_name)
    }

    pub fn register_in_process_worker(
        &self,
        worker_id: &str,
        device_id: i32,
    ) -> Result<(), SupervisorError> {
        self.insert_slot(
            worker_id,
            device_id,
            ShmWorkerRole::InProcess,
            Vec::new(),
            None,
            unix_now_ms(),
        )
    }

    fn insert_slot(
        &self,
        worker_id: &str,
        device_id: i32,
        role: ShmWorkerRole,
        models: Vec<String>,
        shm_pair: Option<(String, ShmRegion)>,
        now_unix: u64,
    ) -> Result<(), SupervisorError> {
        let (shm_name, shm) = match shm_pair {
            Some((n, r)) => (Some(n), Some(r)),
            None => (None, None),
        };
        let slot = Arc::new(WorkerSlot {
            worker_id: worker_id.to_owned(),
            device_id,
            role,
            models,
            dispatchable: AtomicBool::new(true),
            inner: Mutex::new(WorkerInner {
                state: ShmWorkerState::Healthy,
                generation: 1,
                shm_name,
                shm,
                last_heartbeat_at: Instant::now(),
                last_shm_heartbeat_ms: now_unix,
                recovery_count: 0,
                reclaimed_orphan_handles: 0,
                last_recovery_duration_ms: None,
                last_error: None,
                active_cancels: BTreeMap::new(),
            }),
        });
        self.workers
            .write()
            .map_err(|_| SupervisorError::Internal("workers lock poisoned".to_owned()))?
            .insert(worker_id.to_owned(), slot);
        Ok(())
    }

    pub fn record_heartbeat(&self, worker_id: &str) -> Result<(), SupervisorError> {
        let slot = self.get_slot(worker_id)?;
        let mut inner = slot
            .inner
            .lock()
            .map_err(|_| SupervisorError::Internal("worker lock poisoned".to_owned()))?;
        if inner.state != ShmWorkerState::Healthy {
            return Err(SupervisorError::WorkerUnavailable {
                worker_id: worker_id.to_owned(),
                state: inner.state,
                reason: "heartbeat rejected".to_owned(),
            });
        }
        let now_unix = unix_now_ms();
        inner.last_heartbeat_at = Instant::now();
        let active_gen = inner.generation;
        if let Some(shm) = inner.shm.as_ref()
            && let Ok(ctrl) = read_shm_control_block(shm)
            && ctrl.generation == active_gen
            && let Err(err) = shm.write_u64_atomic(SHM_HEARTBEAT_OFFSET, now_unix)
        {
            tracing::warn!(worker_id, error = %err, "failed to persist atomic SHM heartbeat");
        }
        Ok(())
    }

    pub fn report_device_lost(&self, worker_id: &str, reason: &str) {
        let Ok(slot) = self.get_slot(worker_id) else {
            return;
        };
        if let Ok(mut inner) = slot.inner.lock() {
            trip_slot(&slot, &mut inner, ShmWorkerState::DeviceLost, reason.to_owned());
            tracing::error!(
                worker_id,
                reason,
                "worker reported device lost; tripping active requests"
            );
        }
    }

    #[must_use]
    pub fn detect_unhealthy_workers(&self, now: Instant) -> Vec<String> {
        let mut need_heal = Vec::new();
        for slot in self.all_slots() {
            let Ok(mut inner) = slot.inner.lock() else {
                continue;
            };
            if matches!(
                inner.state,
                ShmWorkerState::Recovering | ShmWorkerState::Faulted
            ) {
                continue;
            }
            if inner.state == ShmWorkerState::DeviceLost {
                need_heal.push(slot.worker_id.clone());
                continue;
            }
            if slot.role != ShmWorkerRole::SubprocessShm {
                continue;
            }
            if let Err(reason) = poll_worker_shm(&mut inner, now) {
                trip_slot(&slot, &mut inner, ShmWorkerState::DeviceLost, reason);
                need_heal.push(slot.worker_id.clone());
            } else if now.saturating_duration_since(inner.last_heartbeat_at)
                > self.config.heartbeat_timeout
            {
                trip_slot(
                    &slot,
                    &mut inner,
                    ShmWorkerState::HeartbeatTimeout,
                    format!(
                        "heartbeat timeout > {}ms",
                        self.config.heartbeat_timeout.as_millis()
                    ),
                );
                need_heal.push(slot.worker_id.clone());
            }
        }
        need_heal
    }

    pub fn check_and_heal(&self) -> Vec<String> {
        let targets = self.detect_unhealthy_workers(Instant::now());
        for id in &targets {
            let _ = self.recover_worker(id);
        }
        targets
    }

    pub fn recover_worker(&self, worker_id: &str) -> Result<(), SupervisorError> {
        let slot = self.get_slot(worker_id)?;
        let recovery_start = Instant::now();
        let (device_id, next_gen, next_name) = {
            let mut inner = slot
                .inner
                .lock()
                .map_err(|_| SupervisorError::Internal("worker lock poisoned".to_owned()))?;
            if inner.state == ShmWorkerState::Healthy {
                return Ok(());
            }
            if inner.state == ShmWorkerState::Recovering {
                return Err(SupervisorError::WorkerUnavailable {
                    worker_id: worker_id.to_owned(),
                    state: ShmWorkerState::Recovering,
                    reason: "recovery in progress".to_owned(),
                });
            }
            trip_slot(
                &slot,
                &mut inner,
                ShmWorkerState::Recovering,
                "recovering worker".to_owned(),
            );
            if inner.shm.take().is_some() {
                inner.reclaimed_orphan_handles += 1;
                self.total_reclaimed_orphans.fetch_add(1, Ordering::Relaxed);
            }
            inner.shm_name = None;
            let next_gen = inner.generation.saturating_add(1);
            let next_name = (slot.role == ShmWorkerRole::SubprocessShm)
                .then(|| make_shm_name(self.instance_id, worker_id, next_gen));
            (slot.device_id, next_gen, next_name)
        };
        let mut fresh_shm = match next_name.as_deref() {
            Some(name) => match create_initialized_shm(
                name,
                self.config.shm_ring_bytes,
                device_id,
                next_gen,
                unix_now_ms(),
            ) {
                Ok(r) => Some(r),
                Err(err) => {
                    self.fail_recovery(&slot, next_gen, None, err.to_string());
                    return Err(err);
                }
            },
            None => None,
        };
        if let Some(cb) = self.recovery_cb.read().ok().and_then(|g| g.clone()) {
            let ctx = ShmRecoveryContext {
                worker_id: worker_id.to_owned(),
                device_id,
                generation: next_gen,
                shm_name: next_name.clone(),
                shm_bytes: self.config.shm_ring_bytes,
                deadline: self.config.recovery_deadline,
            };
            if let Err(err) = cb(&ctx) {
                self.fail_recovery(&slot, next_gen, fresh_shm.take(), err.clone());
                return Err(SupervisorError::WorkerUnavailable {
                    worker_id: worker_id.to_owned(),
                    state: ShmWorkerState::Faulted,
                    reason: err,
                });
            }
        }
        let elapsed = recovery_start.elapsed();
        if elapsed > self.config.recovery_deadline {
            let msg = format!(
                "recovery exceeded {}ms deadline ({}ms)",
                self.config.recovery_deadline.as_millis(),
                elapsed.as_millis()
            );
            self.fail_recovery(&slot, next_gen, fresh_shm.take(), msg.clone());
            return Err(SupervisorError::WorkerUnavailable {
                worker_id: worker_id.to_owned(),
                state: ShmWorkerState::Faulted,
                reason: msg,
            });
        }
        let now_unix = unix_now_ms();
        let elapsed_ms = elapsed.as_millis() as u64;
        if let Ok(mut inner) = slot.inner.lock() {
            inner.generation = next_gen;
            inner.shm = fresh_shm;
            inner.shm_name = next_name;
            inner.state = ShmWorkerState::Healthy;
            inner.last_heartbeat_at = Instant::now();
            inner.last_shm_heartbeat_ms = now_unix;
            inner.recovery_count += 1;
            inner.last_recovery_duration_ms = Some(elapsed_ms);
            inner.last_error = None;
        }
        slot.dispatchable.store(true, Ordering::Release);
        self.recovery_success_total.fetch_add(1, Ordering::Relaxed);
        tracing::info!(
            worker_id,
            device_id,
            generation = next_gen,
            elapsed_ms,
            "SHM worker self-healed"
        );
        Ok(())
    }

    fn fail_recovery(
        &self,
        slot: &Arc<WorkerSlot>,
        attempted_gen: u64,
        partial_shm: Option<ShmRegion>,
        err: String,
    ) {
        let reclaimed = u64::from(partial_shm.is_some());
        drop(partial_shm);
        if reclaimed > 0 {
            self.total_reclaimed_orphans
                .fetch_add(reclaimed, Ordering::Relaxed);
        }
        slot.dispatchable.store(false, Ordering::Release);
        self.recovery_failures_total.fetch_add(1, Ordering::Relaxed);
        if let Ok(mut inner) = slot.inner.lock() {
            inner.generation = attempted_gen;
            inner.reclaimed_orphan_handles += reclaimed;
            inner.state = ShmWorkerState::Faulted;
            inner.last_error = Some(err.clone());
        }
        tracing::error!(worker_id = %slot.worker_id, error = %err, "SHM worker recovery failed; Fail-Closed");
    }

    pub fn bind_request_cancel(
        &self,
        model_id: Option<&str>,
        hg: Option<&DeviceHealthGuard>,
        cancel: Arc<AtomicBool>,
    ) -> Result<(i32, ShmRequestLease), SupervisorError> {
        let (slot, target_dev) = self.select_worker_and_device(model_id, hg)?;
        let mut inner = slot
            .inner
            .lock()
            .map_err(|_| SupervisorError::Internal("worker lock poisoned".to_owned()))?;
        if inner.state != ShmWorkerState::Healthy || !slot.dispatchable.load(Ordering::Acquire) {
            return Err(SupervisorError::WorkerUnavailable {
                worker_id: slot.worker_id.clone(),
                state: inner.state,
                reason: inner
                    .last_error
                    .clone()
                    .unwrap_or_else(|| "worker not healthy".to_owned()),
            });
        }
        let lease_id = LEASE_ID_SEQ.fetch_add(1, Ordering::Relaxed);
        inner.active_cancels.insert(lease_id, cancel);
        self.active_leases.fetch_add(1, Ordering::AcqRel);
        Ok((
            target_dev,
            ShmRequestLease {
                slot: Arc::clone(&slot),
                lease_id,
                active_leases: Arc::clone(&self.active_leases),
            },
        ))
    }

    #[must_use]
    pub fn active_request_leases(&self) -> usize {
        self.active_leases.load(Ordering::Acquire) as usize
    }

    #[must_use]
    pub fn snapshot(&self) -> ShmSupervisorSnapshot {
        let now = Instant::now();
        let (mut healthy, mut recovering, mut faulted) = (0usize, 0usize, 0usize);
        let mut workers = Vec::new();
        for slot in self.all_slots() {
            if let Ok(inner) = slot.inner.lock() {
                let disp = inner.state == ShmWorkerState::Healthy
                    && slot.dispatchable.load(Ordering::Acquire);
                match inner.state {
                    ShmWorkerState::Healthy => healthy += 1,
                    ShmWorkerState::Recovering => recovering += 1,
                    _ => faulted += 1,
                }
                workers.push(ShmWorkerSnapshot {
                    worker_id: slot.worker_id.clone(),
                    device_id: slot.device_id,
                    role: slot.role,
                    shm_name: inner.shm_name.clone(),
                    generation: inner.generation,
                    state: inner.state,
                    dispatchable: disp,
                    last_heartbeat_age_ms: now
                        .saturating_duration_since(inner.last_heartbeat_at)
                        .as_millis() as u64,
                    recovery_count: inner.recovery_count,
                    reclaimed_orphan_handles: inner.reclaimed_orphan_handles,
                    last_recovery_duration_ms: inner.last_recovery_duration_ms,
                    last_error: inner.last_error.clone(),
                });
            }
        }
        let overall_state = if workers.is_empty() || (faulted > 0 && healthy == 0) {
            ShmOverallState::Faulted
        } else if recovering > 0 || faulted > 0 {
            ShmOverallState::Recovering
        } else {
            ShmOverallState::Healthy
        };
        ShmSupervisorSnapshot {
            overall_state,
            heartbeat_timeout_ms: self.config.heartbeat_timeout.as_millis() as u64,
            recovery_deadline_ms: self.config.recovery_deadline.as_millis() as u64,
            total_workers: workers.len(),
            healthy_workers: healthy,
            recovering_workers: recovering,
            faulted_workers: faulted,
            reclaimed_orphan_handles: self.total_reclaimed_orphans.load(Ordering::Acquire),
            recovery_success_total: self.recovery_success_total.load(Ordering::Acquire),
            recovery_failures_total: self.recovery_failures_total.load(Ordering::Acquire),
            active_request_leases: self.active_request_leases(),
            workers,
        }
    }

    fn select_worker_and_device(
        &self,
        model_id: Option<&str>,
        hg: Option<&DeviceHealthGuard>,
    ) -> Result<(Arc<WorkerSlot>, i32), SupervisorError> {
        let slots = self.all_slots();
        if slots.is_empty() {
            return Err(SupervisorError::WorkerUnavailable {
                worker_id: "none".to_owned(),
                state: ShmWorkerState::Faulted,
                reason: "no supervised workers registered".to_owned(),
            });
        }
        if let Some(mid) = model_id
            && let Some(bound) = slots
                .iter()
                .find(|s| s.worker_id == mid || s.models.iter().any(|m| m == mid))
        {
            if !bound.dispatchable.load(Ordering::Acquire) {
                let st = bound
                    .inner
                    .lock()
                    .map(|g| g.state)
                    .unwrap_or(ShmWorkerState::Faulted);
                return Err(SupervisorError::WorkerUnavailable {
                    worker_id: bound.worker_id.clone(),
                    state: st,
                    reason: "bound worker unavailable".to_owned(),
                });
            }
            return Ok((Arc::clone(bound), check_slot_device_health(bound, hg)?.0));
        }
        let mut last_health_err = None;
        let mut best: Option<(u32, Arc<WorkerSlot>, i32)> = None;
        for s in slots.iter().filter(|s| s.dispatchable.load(Ordering::Acquire)) {
            match check_slot_device_health(s, hg) {
                Ok((dev, w)) if best.as_ref().is_none_or(|b| w > b.0) => {
                    best = Some((w, Arc::clone(s), dev))
                }
                Ok(_) => {}
                Err(e) => last_health_err = Some(e),
            }
        }
        if let Some((_, s, dev)) = best {
            return Ok((s, dev));
        }
        if let Some(err) = last_health_err {
            return Err(err);
        }
        let st = slots[0]
            .inner
            .lock()
            .map(|g| g.state)
            .unwrap_or(ShmWorkerState::Faulted);
        Err(SupervisorError::WorkerUnavailable {
            worker_id: slots[0].worker_id.clone(),
            state: st,
            reason: "all workers unavailable".to_owned(),
        })
    }

    fn get_slot(&self, worker_id: &str) -> Result<Arc<WorkerSlot>, SupervisorError> {
        self.workers
            .read()
            .map_err(|_| SupervisorError::Internal("workers lock poisoned".to_owned()))?
            .get(worker_id)
            .cloned()
            .ok_or_else(|| SupervisorError::WorkerUnavailable {
                worker_id: worker_id.to_owned(),
                state: ShmWorkerState::Faulted,
                reason: "unknown worker_id".to_owned(),
            })
    }

    fn all_slots(&self) -> Vec<Arc<WorkerSlot>> {
        self.workers
            .read()
            .map(|g| g.values().cloned().collect())
            .unwrap_or_default()
    }
}

fn trip_slot(slot: &WorkerSlot, inner: &mut WorkerInner, state: ShmWorkerState, reason: String) {
    slot.dispatchable.store(false, Ordering::Release);
    inner.state = state;
    inner.last_error = Some(reason);
    for (_, flag) in std::mem::take(&mut inner.active_cancels) {
        flag.store(true, Ordering::Release);
    }
}

fn check_slot_device_health(
    slot: &WorkerSlot,
    hg: Option<&DeviceHealthGuard>,
) -> Result<(i32, u32), SupervisorError> {
    let Some(guard) = hg else {
        return Ok((slot.device_id, WEIGHT_HEALTHY));
    };
    if slot.role == ShmWorkerRole::InProcess {
        let dev = guard.select_healthy_device()?;
        Ok((dev, guard.ensure_device_dispatchable(dev)?))
    } else {
        Ok((
            slot.device_id,
            guard.ensure_device_dispatchable(slot.device_id)?,
        ))
    }
}

fn create_initialized_shm(
    name: &str,
    len: usize,
    device_id: i32,
    generation: u64,
    now_unix: u64,
) -> Result<ShmRegion, SupervisorError> {
    let mut region = ShmRegion::create(name, len).map_err(|e| SupervisorError::Shm(e.to_string()))?;
    ShmControlBlock {
        abi_version: SHM_PROTOCOL_VERSION,
        device_id,
        generation,
        last_heartbeat_unix_ms: now_unix,
        worker_pid: std::process::id(),
        state: ShmWorkerState::Healthy as u8,
        device_lost: false,
        ring_cursors: [0; 4],
    }
    .encode_into(region.as_mut_slice())?;
    Ok(region)
}

fn poll_worker_shm(inner: &mut WorkerInner, now: Instant) -> Result<(), String> {
    let Some(shm) = inner.shm.as_ref() else {
        return Ok(());
    };
    let ctrl = read_shm_control_block(shm).map_err(|e| e.to_string())?;
    if ctrl.generation != inner.generation {
        return Err(format!(
            "SHM generation mismatch: {} != {}",
            ctrl.generation, inner.generation
        ));
    }
    if ctrl.device_lost {
        return Err("SHM worker signaled HAL_ERR_DEVICE_LOST".to_owned());
    }
    if ctrl.last_heartbeat_unix_ms > inner.last_shm_heartbeat_ms {
        inner.last_shm_heartbeat_ms = ctrl.last_heartbeat_unix_ms;
        inner.last_heartbeat_at = now;
    }
    Ok(())
}

fn make_shm_name(instance_id: u64, worker_id: &str, generation: u64) -> String {
    let hash = worker_id
        .as_bytes()
        .iter()
        .fold(FNV1A_OFFSET_BASIS, |h, &b| {
            (h ^ u32::from(b)).wrapping_mul(FNV1A_PRIME)
        });
    format!(
        "/p2_{:04x}_{:04x}_{:06x}_{:x}",
        std::process::id() & 0xFFFF,
        instance_id & 0xFFFF,
        hash & SHM_HASH_MASK,
        generation
    )
}

fn unix_now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample(temp: f32, throttled: bool, ecc: u64) -> HalDeviceHealth {
        HalDeviceHealth {
            temp_celsius: temp,
            ecc_uncorrected_errors: ecc,
            vram_used_bytes: 1024,
            vram_total_bytes: 8192,
            throttled,
            healthy: ecc == 0,
        }
    }

    #[test]
    fn health_guard_and_shm_supervisor_enforce_fail_closed_and_heal()
    -> Result<(), Box<dyn std::error::Error>> {
        let guard = DeviceHealthGuard::with_devices(&[0, 1], DeviceHealthThresholds::default());
        assert!(guard.select_healthy_device().is_err());
        guard.evaluate_health(0, Ok(sample(65.0, false, 0)));
        guard.evaluate_health(1, Ok(sample(70.0, true, 0)));
        assert_eq!(guard.select_healthy_device()?, 0);
        assert_eq!(
            guard
                .evaluate_health(0, Ok(sample(90.0, true, 0)))
                .quarantine_reason,
            Some(QuarantineReason::ThermalLimitExceeded)
        );
        assert_eq!(guard.select_healthy_device()?, 1);
        assert_eq!(
            guard
                .evaluate_health(1, Ok(sample(60.0, false, 1)))
                .quarantine_reason,
            Some(QuarantineReason::EccUncorrectedError)
        );
        assert!(guard.select_healthy_device().is_err());
        assert_eq!(
            guard.evaluate_health(1, Ok(sample(55.0, false, 0))).status,
            DeviceHealthStatus::Quarantined
        );
        assert_eq!(
            guard.evaluate_health(0, Ok(sample(80.0, false, 0))).status,
            DeviceHealthStatus::Healthy
        );
        assert_eq!(guard.select_healthy_device()?, 0);

        let sup = ShmSupervisor::new(ShmSupervisorConfig {
            heartbeat_timeout: Duration::from_millis(35),
            recovery_deadline: Duration::from_millis(3_000),
            shm_ring_bytes: 4096,
        });
        let shm_v1 = sup.register_worker("w0", 0, vec!["m-a".to_owned()])?;
        sup.register_worker("w1", 1, vec!["m-b".to_owned()])?;
        let cancel_a = Arc::new(AtomicBool::new(false));
        let (_dev, lease) = sup.bind_request_cancel(Some("m-a"), None, Arc::clone(&cancel_a))?;
        std::thread::sleep(Duration::from_millis(55));
        sup.record_heartbeat("w1")?;
        assert_eq!(sup.check_and_heal(), vec!["w0".to_owned()]);
        assert!(cancel_a.load(Ordering::Acquire));
        drop(lease);
        assert_eq!(sup.active_request_leases(), 0);
        assert!(ShmRegion::open(&shm_v1, 4096).is_err());
        assert_eq!(sup.snapshot().recovery_success_total, 1);

        let tight = ShmSupervisor::new(ShmSupervisorConfig {
            heartbeat_timeout: Duration::from_millis(50),
            recovery_deadline: Duration::from_millis(15),
            shm_ring_bytes: 4096,
        });
        let shm_name = tight.register_worker("w0", 0, vec!["m0".to_owned()])?;
        let mut view = ShmRegion::open(&shm_name, 4096)?;
        let mut ctrl = ShmControlBlock::decode_from(view.as_slice())?;
        ctrl.device_lost = true;
        ctrl.encode_into(view.as_mut_slice())?;
        drop(view);
        tight.set_recovery_callback(Arc::new(|_| {
            std::thread::sleep(Duration::from_millis(25));
            Ok(())
        }));
        assert_eq!(tight.check_and_heal(), vec!["w0".to_owned()]);
        assert_eq!(tight.snapshot().recovery_failures_total, 1);
        assert!(
            tight
                .bind_request_cancel(Some("m0"), None, Arc::new(AtomicBool::new(false)))
                .is_err()
        );
        Ok(())
    }
}
