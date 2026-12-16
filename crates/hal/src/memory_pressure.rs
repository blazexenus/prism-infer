//! Safe Rust OS native memory-pressure probe & monitor (`csrc/prism_mem_pressure.h`).
//!
//! Backs shared desktop dynamic yielding (macOS `DISPATCH_SOURCE_TYPE_MEMORYPRESSURE` +
//! `sysctl`/`host_statistics64`, Windows `CreateMemoryResourceNotification` + `GlobalMemoryStatusEx`,
//! Linux `/proc/pressure/memory` PSI + `/proc/meminfo`).

use std::ffi::{c_char, c_int};
use std::ptr::NonNull;
use std::sync::Mutex;

use crate::HalError;
use crate::ffi::decode_c_str;

const MEM_PRESSURE_OK: c_int = 0;
const MEM_PRESSURE_ERR_INVALID: c_int = -1;
const MEM_PRESSURE_ERR_UNSUPPORTED: c_int = -2;

/// OS-reported host memory pressure severity tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[repr(u32)]
pub enum OsMemoryPressureLevel {
    #[default]
    Normal = 0,
    Warning = 1,
    Critical = 2,
}

impl OsMemoryPressureLevel {
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn from_raw(raw: u32) -> Self {
        match raw {
            1 => Self::Warning,
            2 => Self::Critical,
            _ => Self::Normal,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Warning => "warning",
            Self::Critical => "critical",
        }
    }

    #[must_use]
    pub const fn requires_yield(self) -> bool {
        !matches!(self, Self::Normal)
    }
}

/// Snapshot returned by [`OsMemoryPressureMonitor::poll`] and [`probe_os_memory_pressure`].
#[derive(Debug, Clone, PartialEq)]
pub struct OsMemoryPressureSnapshot {
    pub level: OsMemoryPressureLevel,
    pub available_bytes: u64,
    pub total_bytes: u64,
    pub psi_some_avg10: f32,
    pub psi_full_avg10: f32,
    pub low_memory_signaled: bool,
    pub source_tag: String,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
struct PrismMemoryPressureSnapshotRaw {
    level: u32,
    low_memory_signaled: u32,
    available_bytes: u64,
    total_bytes: u64,
    psi_some_avg10: f32,
    psi_full_avg10: f32,
    source_tag: [c_char; 32],
}

impl Default for PrismMemoryPressureSnapshotRaw {
    fn default() -> Self {
        Self {
            level: 0,
            low_memory_signaled: 0,
            available_bytes: 0,
            total_bytes: 0,
            psi_some_avg10: 0.0,
            psi_full_avg10: 0.0,
            source_tag: [0; 32],
        }
    }
}

#[repr(C)]
struct PrismMemPressureHandleOpaque {
    _private: [u8; 0],
}

#[cfg(any(target_os = "macos", target_os = "windows", target_os = "linux"))]
unsafe extern "C" {
    fn prism_mem_pressure_init(out_handle: *mut *mut PrismMemPressureHandleOpaque) -> c_int;
    fn prism_mem_pressure_poll(
        handle: *mut PrismMemPressureHandleOpaque,
        out_snapshot: *mut PrismMemoryPressureSnapshotRaw,
    ) -> c_int;
    fn prism_mem_pressure_destroy(handle: *mut PrismMemPressureHandleOpaque);
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
unsafe fn prism_mem_pressure_init(_out_handle: *mut *mut PrismMemPressureHandleOpaque) -> c_int {
    MEM_PRESSURE_ERR_UNSUPPORTED
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
unsafe fn prism_mem_pressure_poll(
    _handle: *mut PrismMemPressureHandleOpaque,
    _out_snapshot: *mut PrismMemoryPressureSnapshotRaw,
) -> c_int {
    MEM_PRESSURE_ERR_UNSUPPORTED
}

#[cfg(not(any(target_os = "macos", target_os = "windows", target_os = "linux")))]
unsafe fn prism_mem_pressure_destroy(_handle: *mut PrismMemPressureHandleOpaque) {}

struct SendSyncHandle(NonNull<PrismMemPressureHandleOpaque>);

// SAFETY: Access to the underlying OS pressure handle is serialized by `Mutex<SendSyncHandle>`,
// and the C/ObjC monitor destroys all dispatch/OS handles cleanly on `Drop`.
unsafe impl Send for SendSyncHandle {}
unsafe impl Sync for SendSyncHandle {}

/// RAII handle monitoring native OS memory pressure signals.
pub struct OsMemoryPressureMonitor {
    handle: Mutex<Option<SendSyncHandle>>,
}

impl std::fmt::Debug for OsMemoryPressureMonitor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OsMemoryPressureMonitor").finish_non_exhaustive()
    }
}

impl OsMemoryPressureMonitor {
    /// Initializes the OS memory pressure source (`dispatch_source` / Win32 notification / Linux PSI).
    pub fn new() -> Result<Self, HalError> {
        let mut raw_ptr: *mut PrismMemPressureHandleOpaque = std::ptr::null_mut();
        let rc = unsafe { prism_mem_pressure_init(&raw mut raw_ptr) };
        if rc != MEM_PRESSURE_OK {
            return Err(map_mem_pressure_err("prism_mem_pressure_init", rc));
        }
        let nn = NonNull::new(raw_ptr).ok_or_else(|| {
            HalError::KernelFailed("prism_mem_pressure_init returned null handle".to_owned())
        })?;
        Ok(Self {
            handle: Mutex::new(Some(SendSyncHandle(nn))),
        })
    }

    /// Polls the current OS memory pressure snapshot.
    pub fn poll(&self) -> Result<OsMemoryPressureSnapshot, HalError> {
        let guard = self.handle.lock().map_err(|_| {
            HalError::KernelFailed("OsMemoryPressureMonitor mutex poisoned".to_owned())
        })?;
        let Some(ref h) = *guard else {
            return Err(HalError::Unavailable(
                "OsMemoryPressureMonitor already destroyed".to_owned(),
            ));
        };
        let mut raw = PrismMemoryPressureSnapshotRaw::default();
        let rc = unsafe { prism_mem_pressure_poll(h.0.as_ptr(), &raw mut raw) };
        if rc != MEM_PRESSURE_OK {
            return Err(map_mem_pressure_err("prism_mem_pressure_poll", rc));
        }
        Ok(OsMemoryPressureSnapshot {
            level: OsMemoryPressureLevel::from_raw(raw.level),
            available_bytes: raw.available_bytes,
            total_bytes: raw.total_bytes,
            psi_some_avg10: raw.psi_some_avg10,
            psi_full_avg10: raw.psi_full_avg10,
            low_memory_signaled: raw.low_memory_signaled != 0,
            source_tag: decode_c_str(&raw.source_tag, "os_mem_pressure"),
        })
    }
}

impl Drop for OsMemoryPressureMonitor {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.handle.lock()
            && let Some(h) = guard.take()
        {
            unsafe { prism_mem_pressure_destroy(h.0.as_ptr()) };
        }
    }
}

/// Performs a one-shot native OS memory pressure probe.
pub fn probe_os_memory_pressure() -> Result<OsMemoryPressureSnapshot, HalError> {
    let monitor = OsMemoryPressureMonitor::new()?;
    monitor.poll()
}

/// Maps Linux PSI `avg10` and available RAM ratio to [`OsMemoryPressureLevel`], matching C HAL thresholds.
#[must_use]
pub fn classify_linux_psi_pressure(
    psi_some_avg10: f32,
    psi_full_avg10: f32,
    available_bytes: u64,
    total_bytes: u64,
) -> OsMemoryPressureLevel {
    if psi_full_avg10 >= 10.0
        || psi_some_avg10 >= 35.0
        || (total_bytes > 0 && available_bytes <= total_bytes / 20)
    {
        OsMemoryPressureLevel::Critical
    } else if psi_full_avg10 >= 1.5
        || psi_some_avg10 >= 10.0
        || (total_bytes > 0 && available_bytes <= (total_bytes / 100).saturating_mul(15))
    {
        OsMemoryPressureLevel::Warning
    } else {
        OsMemoryPressureLevel::Normal
    }
}

/// Parses Linux `/proc/pressure/memory` + `/proc/meminfo` text into an [`OsMemoryPressureSnapshot`].
pub fn parse_linux_psi_and_meminfo(
    psi_text: Option<&str>,
    meminfo_text: &str,
) -> Result<OsMemoryPressureSnapshot, HalError> {
    let mut total_kb: Option<u64> = None;
    let mut avail_kb: Option<u64> = None;
    for line in meminfo_text.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("MemTotal:") {
            total_kb = parse_kb_field(rest);
        } else if let Some(rest) = trimmed.strip_prefix("MemAvailable:") {
            avail_kb = parse_kb_field(rest);
        }
    }
    let total_bytes = total_kb
        .ok_or_else(|| HalError::InvalidArgument("missing MemTotal in meminfo".to_owned()))?
        .saturating_mul(1024);
    let available_bytes = avail_kb
        .ok_or_else(|| HalError::InvalidArgument("missing MemAvailable in meminfo".to_owned()))?
        .saturating_mul(1024);

    let mut some_avg10 = 0.0_f32;
    let mut full_avg10 = 0.0_f32;
    let mut parsed_psi = false;
    if let Some(psi) = psi_text {
        for line in psi.lines() {
            let trimmed = line.trim();
            if trimmed.starts_with("some ")
                && let Some(v) = parse_psi_avg10(trimmed)
            {
                some_avg10 = v;
                parsed_psi = true;
            } else if trimmed.starts_with("full ")
                && let Some(v) = parse_psi_avg10(trimmed)
            {
                full_avg10 = v;
                parsed_psi = true;
            }
        }
    }

    let level = classify_linux_psi_pressure(some_avg10, full_avg10, available_bytes, total_bytes);
    Ok(OsMemoryPressureSnapshot {
        level,
        available_bytes,
        total_bytes,
        psi_some_avg10: some_avg10,
        psi_full_avg10: full_avg10,
        low_memory_signaled: level == OsMemoryPressureLevel::Critical,
        source_tag: if parsed_psi {
            "linux_psi_meminfo".to_owned()
        } else {
            "linux_meminfo".to_owned()
        },
    })
}

fn parse_kb_field(rest: &str) -> Option<u64> {
    rest.split_whitespace().next()?.parse::<u64>().ok()
}

fn parse_psi_avg10(line: &str) -> Option<f32> {
    for tok in line.split_whitespace() {
        if let Some(val_str) = tok.strip_prefix("avg10=")
            && let Ok(val) = val_str.parse::<f32>()
            && val.is_finite()
            && val >= 0.0
        {
            return Some(val);
        }
    }
    None
}

fn map_mem_pressure_err(op: &str, rc: c_int) -> HalError {
    match rc {
        MEM_PRESSURE_ERR_INVALID => {
            HalError::InvalidArgument(format!("{op} returned invalid argument ({rc})"))
        }
        MEM_PRESSURE_ERR_UNSUPPORTED => {
            HalError::Unavailable(format!("{op} unsupported on current OS ({rc})"))
        }
        _ => HalError::KernelFailed(format!("{op} failed with status {rc}")),
    }
}

#[cfg(test)]
mod tests {
    use super::{
        OsMemoryPressureLevel, OsMemoryPressureMonitor, classify_linux_psi_pressure,
        parse_linux_psi_and_meminfo, probe_os_memory_pressure,
    };

    #[test]
    fn native_os_memory_pressure_probe_and_raii_monitor_succeed()
    -> Result<(), Box<dyn std::error::Error>> {
        let monitor = OsMemoryPressureMonitor::new()?;
        let s1 = monitor.poll()?;
        let s2 = probe_os_memory_pressure()?;
        assert!(s1.total_bytes > 0, "expected positive host total_bytes");
        assert!(s1.available_bytes <= s1.total_bytes);
        assert!(!s1.source_tag.is_empty());
        assert!(s2.total_bytes > 0);
        assert_eq!(s1.total_bytes, s2.total_bytes);
        Ok(())
    }

    #[test]
    fn linux_psi_and_meminfo_parser_classifies_normal_warning_and_critical()
    -> Result<(), Box<dyn std::error::Error>> {
        let meminfo_ok = "MemTotal:       32768000 kB\nMemAvailable:   16384000 kB\n";
        let psi_normal = "\
some avg10=0.40 avg60=0.20 avg300=0.10 total=1000\n\
full avg10=0.00 avg60=0.00 avg300=0.00 total=0\n";
        let snap_norm = parse_linux_psi_and_meminfo(Some(psi_normal), meminfo_ok)?;
        assert_eq!(snap_norm.level, OsMemoryPressureLevel::Normal);
        assert!(!snap_norm.low_memory_signaled);
        assert!(!snap_norm.level.requires_yield());
        assert_eq!(snap_norm.source_tag, "linux_psi_meminfo");

        let psi_warn = "\
some avg10=12.50 avg60=8.00 avg300=4.00 total=2000\n\
full avg10=2.10 avg60=1.00 avg300=0.50 total=300\n";
        let snap_warn = parse_linux_psi_and_meminfo(Some(psi_warn), meminfo_ok)?;
        assert_eq!(snap_warn.level, OsMemoryPressureLevel::Warning);
        assert!(snap_warn.level.requires_yield());
        assert!(!snap_warn.low_memory_signaled);

        let psi_crit = "\
some avg10=42.00 avg60=25.00 avg300=12.00 total=9000\n\
full avg10=14.25 avg60=8.00 avg300=3.00 total=4000\n";
        let snap_crit = parse_linux_psi_and_meminfo(Some(psi_crit), meminfo_ok)?;
        assert_eq!(snap_crit.level, OsMemoryPressureLevel::Critical);
        assert!(snap_crit.low_memory_signaled);

        // Low MemAvailable alone triggers Warning/Critical even without PSI
        let meminfo_low = "MemTotal:       10000000 kB\nMemAvailable:    400000 kB\n";
        let snap_low = parse_linux_psi_and_meminfo(None, meminfo_low)?;
        assert_eq!(snap_low.level, OsMemoryPressureLevel::Critical);
        assert_eq!(snap_low.source_tag, "linux_meminfo");
        assert_eq!(
            classify_linux_psi_pressure(0.0, 0.0, 12, 100),
            OsMemoryPressureLevel::Warning
        );
        Ok(())
    }
}
