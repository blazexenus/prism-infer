//! Supervisor domain types, device health thresholds/records, and SHM control block layouts.

#![expect(clippy::disallowed_macros)]

use std::time::Duration;

use serde::{Deserialize, Serialize};

pub const DEFAULT_HEARTBEAT_TIMEOUT_MS: u64 = 3_000;
pub const DEFAULT_RECOVERY_DEADLINE_MS: u64 = 3_000;
pub const DEFAULT_HEALTH_PROBE_INTERVAL_MS: u64 = 1_000;
pub const DEFAULT_SHM_RING_BYTES: usize = 64 * 1024;
pub const DEFAULT_MAX_TEMP_CELSIUS: f32 = 88.0;
pub const DEFAULT_THERMAL_HYSTERESIS_CELSIUS: f32 = 5.0;
pub const DEFAULT_MAX_ECC_UNCORRECTED: u64 = 0;
pub const MAX_PROBE_DEVICE_INDEX: i32 = 16;
pub const RETRY_AFTER_UNAVAILABLE_SECS: &str = "2";
pub const SHM_MAGIC: [u8; 8] = *b"PRSMSHM2";
pub const SHM_PROTOCOL_VERSION: u32 = 200;
pub const SHM_HEADER_BYTES: usize = 128;
pub const SHM_GEN_OFFSET: usize = 16;
pub const SHM_HEARTBEAT_OFFSET: usize = 24;
pub const SHM_FLAGS_WORD_OFFSET: usize = 36;
pub const SHM_RING_CURSOR_OFFSET: usize = 64;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SupervisorError {
    WorkerUnavailable {
        worker_id: String,
        state: ShmWorkerState,
        reason: String,
    },
    DeviceQuarantined {
        device_id: Option<i32>,
        reason: QuarantineReason,
        detail: String,
    },
    Shm(String),
    Internal(String),
}

impl std::fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::WorkerUnavailable {
                worker_id,
                state,
                reason,
            } => {
                write!(f, "worker '{worker_id}' unavailable ({state:?}): {reason}")
            }
            Self::DeviceQuarantined {
                device_id,
                reason,
                detail,
            } => {
                write!(
                    f,
                    "device {device_id:?} quarantined ({reason:?}): {detail}"
                )
            }
            Self::Shm(msg) => write!(f, "SHM error: {msg}"),
            Self::Internal(msg) => write!(f, "supervisor internal error: {msg}"),
        }
    }
}

impl std::error::Error for SupervisorError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DeviceHealthStatus {
    Healthy,
    ThrottledDegraded,
    Quarantined,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum QuarantineReason {
    ThermalLimitExceeded,
    EccUncorrectedError,
    DriverUnhealthy,
    ThermalThrottled,
    ProbeFailed,
    NoHealthyDevice,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceHealthThresholds {
    pub max_temp_celsius: f32,
    pub thermal_hysteresis_celsius: f32,
    pub max_ecc_uncorrected: u64,
    pub quarantine_on_throttle: bool,
    pub probe_interval_ms: u64,
}

impl Default for DeviceHealthThresholds {
    fn default() -> Self {
        Self {
            max_temp_celsius: DEFAULT_MAX_TEMP_CELSIUS,
            thermal_hysteresis_celsius: DEFAULT_THERMAL_HYSTERESIS_CELSIUS,
            max_ecc_uncorrected: DEFAULT_MAX_ECC_UNCORRECTED,
            quarantine_on_throttle: false,
            probe_interval_ms: DEFAULT_HEALTH_PROBE_INTERVAL_MS,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
pub struct DeviceHealthRecord {
    pub device_id: i32,
    pub status: DeviceHealthStatus,
    pub dispatchable: bool,
    pub routing_weight: u32,
    pub temp_celsius: f32,
    pub ecc_uncorrected_errors: u64,
    pub vram_used_bytes: u64,
    pub vram_total_bytes: u64,
    pub throttled: bool,
    pub driver_healthy: bool,
    pub quarantine_reason: Option<QuarantineReason>,
    pub detail: Option<String>,
}

impl DeviceHealthRecord {
    #[must_use]
    pub fn quarantined(device_id: i32, reason: QuarantineReason, detail: String) -> Self {
        Self {
            device_id,
            status: DeviceHealthStatus::Quarantined,
            dispatchable: false,
            routing_weight: 0,
            temp_celsius: 0.0,
            ecc_uncorrected_errors: 0,
            vram_used_bytes: 0,
            vram_total_bytes: 0,
            throttled: false,
            driver_healthy: false,
            quarantine_reason: Some(reason),
            detail: Some(detail),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
#[repr(u8)]
pub enum ShmWorkerState {
    Healthy = 0,
    HeartbeatTimeout = 1,
    DeviceLost = 2,
    Recovering = 3,
    Faulted = 4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShmWorkerRole {
    InProcess,
    SubprocessShm,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ShmOverallState {
    Healthy,
    Recovering,
    Faulted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SupervisorOverallStatus {
    Healthy,
    Degraded,
    Recovering,
    Unhealthy,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShmControlBlock {
    pub abi_version: u32,
    pub device_id: i32,
    pub generation: u64,
    pub last_heartbeat_unix_ms: u64,
    pub worker_pid: u32,
    pub state: u8,
    pub device_lost: bool,
    pub ring_cursors: [u64; 4],
}

impl ShmControlBlock {
    /// Encodes the control block in-place without zeroing `SHM_MAGIC` mid-flight, writing
    /// `SHM_MAGIC` last on initial setup so concurrent volatile readers never observe torn magic.
    pub fn encode_into(&self, dst: &mut [u8]) -> Result<(), SupervisorError> {
        if dst.len() < SHM_HEADER_BYTES {
            return Err(SupervisorError::Shm(format!(
                "SHM slice {} < {SHM_HEADER_BYTES}",
                dst.len()
            )));
        }
        dst[8..12].copy_from_slice(&self.abi_version.to_le_bytes());
        dst[12..16].copy_from_slice(&self.device_id.to_le_bytes());
        dst[16..24].copy_from_slice(&self.generation.to_le_bytes());
        dst[24..32].copy_from_slice(&self.last_heartbeat_unix_ms.to_le_bytes());
        dst[32..36].copy_from_slice(&self.worker_pid.to_le_bytes());
        dst[36] = self.state;
        dst[37] = u8::from(self.device_lost);
        dst[38..64].fill(0);
        for (i, v) in self.ring_cursors.iter().enumerate() {
            let off = SHM_RING_CURSOR_OFFSET + i * 8;
            dst[off..off + 8].copy_from_slice(&v.to_le_bytes());
        }
        dst[96..SHM_HEADER_BYTES].fill(0);
        if dst[0..8] != SHM_MAGIC {
            dst[0..8].copy_from_slice(&SHM_MAGIC);
        }
        Ok(())
    }

    pub fn decode_from(src: &[u8]) -> Result<Self, SupervisorError> {
        if src.len() < SHM_HEADER_BYTES || src[0..8] != SHM_MAGIC {
            return Err(SupervisorError::Shm("invalid SHM header".to_owned()));
        }
        Ok(Self {
            abi_version: u32::from_le_bytes(read_arr(&src[8..12])?),
            device_id: i32::from_le_bytes(read_arr(&src[12..16])?),
            generation: u64::from_le_bytes(read_arr(&src[16..24])?),
            last_heartbeat_unix_ms: u64::from_le_bytes(read_arr(&src[24..32])?),
            worker_pid: u32::from_le_bytes(read_arr(&src[32..36])?),
            state: src[36],
            device_lost: src[37] != 0,
            ring_cursors: [
                u64::from_le_bytes(read_arr(&src[64..72])?),
                u64::from_le_bytes(read_arr(&src[72..80])?),
                u64::from_le_bytes(read_arr(&src[80..88])?),
                u64::from_le_bytes(read_arr(&src[88..96])?),
            ],
        })
    }
}

fn read_arr<const N: usize>(b: &[u8]) -> Result<[u8; N], SupervisorError> {
    b.try_into()
        .map_err(|_| SupervisorError::Shm("bad slice".to_owned()))
}

#[derive(Debug, Clone)]
pub struct ShmRecoveryContext {
    pub worker_id: String,
    pub device_id: i32,
    pub generation: u64,
    pub shm_name: Option<String>,
    pub shm_bytes: usize,
    pub deadline: Duration,
}

#[derive(Debug, Clone)]
pub struct ShmSupervisorConfig {
    pub heartbeat_timeout: Duration,
    pub recovery_deadline: Duration,
    pub shm_ring_bytes: usize,
}

impl Default for ShmSupervisorConfig {
    fn default() -> Self {
        Self {
            heartbeat_timeout: Duration::from_millis(DEFAULT_HEARTBEAT_TIMEOUT_MS),
            recovery_deadline: Duration::from_millis(DEFAULT_RECOVERY_DEADLINE_MS),
            shm_ring_bytes: DEFAULT_SHM_RING_BYTES,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
pub struct ShmWorkerSnapshot {
    pub worker_id: String,
    pub device_id: i32,
    pub role: ShmWorkerRole,
    pub shm_name: Option<String>,
    pub generation: u64,
    pub state: ShmWorkerState,
    pub dispatchable: bool,
    pub last_heartbeat_age_ms: u64,
    pub recovery_count: u64,
    pub reclaimed_orphan_handles: u64,
    pub last_recovery_duration_ms: Option<u64>,
    pub last_error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, utoipa::ToSchema, schemars::JsonSchema)]
pub struct ShmSupervisorSnapshot {
    pub overall_state: ShmOverallState,
    pub heartbeat_timeout_ms: u64,
    pub recovery_deadline_ms: u64,
    pub total_workers: usize,
    pub healthy_workers: usize,
    pub recovering_workers: usize,
    pub faulted_workers: usize,
    pub reclaimed_orphan_handles: u64,
    pub recovery_success_total: u64,
    pub recovery_failures_total: u64,
    pub active_request_leases: usize,
    pub workers: Vec<ShmWorkerSnapshot>,
}
