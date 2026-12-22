//! Zero-`unsafe` process resource probes (current RSS bytes and open file descriptor count).

#[cfg(unix)]
use std::path::Path;

/// Parses `VmRSS:` from Linux `/proc/self/status` text into bytes.
#[cfg(any(target_os = "linux", test))]
#[must_use]
pub(crate) fn parse_proc_status_vm_rss_bytes(status: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:")
            && let Some(kib) = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse::<u64>().ok())
        {
            return Some(kib.saturating_mul(1024));
        }
    }
    None
}

/// Samples the current process resident set size (RSS) in bytes without `unsafe`.
///
/// - Linux: reads `VmRSS` from `/proc/self/status` (falling back to `ps -o rss= -p <pid>`).
/// - macOS / other Unix: reads `ps -o rss= -p <pid>`.
/// - Other platforms: returns `None`.
#[must_use]
pub fn sample_self_rss_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(bytes) = parse_proc_status_vm_rss_bytes(&status)
    {
        return Some(bytes);
    }

    #[cfg(unix)]
    {
        let pid = std::process::id().to_string();
        let out = std::process::Command::new("ps")
            .args(["-o", "rss=", "-p", &pid])
            .output()
            .ok()?;
        if !out.status.success() {
            return None;
        }
        let kib = String::from_utf8_lossy(&out.stdout)
            .trim()
            .parse::<u64>()
            .ok()?;
        Some(kib.saturating_mul(1024))
    }

    #[cfg(not(unix))]
    {
        None
    }
}

#[cfg(unix)]
fn count_dir_entries(path: &Path) -> Option<u64> {
    let entries = std::fs::read_dir(path).ok()?;
    let mut count = 0_u64;
    for entry in entries {
        if entry.is_ok() {
            count = count.saturating_add(1);
        }
    }
    Some(count)
}

/// Samples the current process open file descriptor count without `unsafe`.
///
/// - Linux: counts entries in `/proc/self/fd`.
/// - macOS / other Unix: counts entries in `/dev/fd`.
/// - Other platforms: returns `None`.
#[must_use]
pub fn sample_self_open_fds() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        count_dir_entries(Path::new("/proc/self/fd"))
    }

    #[cfg(all(unix, not(target_os = "linux")))]
    {
        count_dir_entries(Path::new("/dev/fd"))
    }

    #[cfg(not(unix))]
    {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_proc_status_reads_vm_rss_kib_as_bytes() {
        let sample = "\
Name:\tprism
VmPeak:\t  512000 kB
VmHWM:\t  256000 kB
VmRSS:\t  131072 kB
Threads:\t8
";
        assert_eq!(
            parse_proc_status_vm_rss_bytes(sample),
            Some(131_072_u64 * 1024)
        );
        assert_eq!(parse_proc_status_vm_rss_bytes("Name:\tprism\n"), None);
    }

    #[test]
    fn self_rss_and_open_fds_sample_cleanly_on_unix() {
        #[cfg(unix)]
        {
            assert!(sample_self_rss_bytes().is_some_and(|bytes| bytes > 0));
            assert!(sample_self_open_fds().is_some_and(|fds| fds > 0));
        }
    }
}
