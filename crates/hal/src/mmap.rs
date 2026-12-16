//! Safe read-only memory-mapped file wrapper, advisory page release, exclusive file lock,
//! and rotational storage detection inside the isolated HAL `unsafe` fence.
//!
//! Eliminates hot-path `seek`/`read_exact` syscalls and per-token heap allocations
//! when reading large 2D embedding tables (Gemma-4 PLE, Qwen4 N-gram shards) or
//! streaming 70B `.prism` shard quantization under `< 512 MB` RSS.

use std::fs::{File, OpenOptions};
use std::io;
use std::path::Path;

use memmap2::Mmap;

/// Read-only memory-mapped file backed by the OS page cache.
pub struct ReadOnlyMmap {
    mmap: Mmap,
}

impl std::fmt::Debug for ReadOnlyMmap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ReadOnlyMmap")
            .field("len", &self.mmap.len())
            .finish()
    }
}

impl ReadOnlyMmap {
    /// Opens `path` and maps its entire contents read-only into virtual memory.
    ///
    /// # Errors
    /// Returns an `io::Error` if the file cannot be opened or mapped.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // SAFETY: Model weight files (safetensors / .prism / gguf) are immutable read-only
        // artifacts during inference; mapping read-only avoids heap copies and hot-path syscalls.
        let mmap = unsafe { Mmap::map(&file)? };
        Ok(Self { mmap })
    }

    #[must_use]
    pub fn as_slice(&self) -> &[u8] {
        &self.mmap
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.mmap.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.mmap.is_empty()
    }

    /// Advises the OS kernel (`MADV_DONTNEED` on Unix) that `[offset .. offset + len)` pages
    /// are no longer needed so streaming packers keep peak RSS bounded (`< 512 MB`).
    pub fn advise_dontneed(&self, offset: usize, len: usize) {
        if len == 0 || offset >= self.mmap.len() {
            return;
        }
        #[cfg(unix)]
        {
            let page_size = unsafe {
                let ps = libc::sysconf(libc::_SC_PAGESIZE);
                if ps > 0 { ps as usize } else { 4096 }
            };
            let clamped_end = offset.saturating_add(len).min(self.mmap.len());
            let aligned_start = (offset / page_size) * page_size;
            let aligned_end = if clamped_end == self.mmap.len() {
                clamped_end
            } else {
                (clamped_end / page_size) * page_size
            };
            if aligned_end > aligned_start {
                unsafe {
                    let base = self.mmap.as_ptr().add(aligned_start).cast_mut();
                    let _ = libc::madvise(
                        base.cast::<libc::c_void>(),
                        aligned_end - aligned_start,
                        libc::MADV_DONTNEED,
                    );
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (offset, len);
        }
    }
}

/// Cross-process exclusive advisory file lock (`flock(LOCK_EX)` on Unix, `LockFileEx` on Windows)
/// used to serialize concurrent `.prism` cache generation.
pub struct FileLockGuard {
    file: File,
}

impl FileLockGuard {
    /// Opens or creates `lock_path` and blocks until an exclusive advisory lock is acquired.
    pub fn acquire(lock_path: &Path) -> io::Result<Self> {
        if let Some(parent) = lock_path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let file = OpenOptions::new()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(lock_path)?;
        lock_exclusive(&file)?;
        Ok(Self { file })
    }
}

impl Drop for FileLockGuard {
    fn drop(&mut self) {
        unlock_file(&self.file);
    }
}

#[cfg(unix)]
fn lock_exclusive(file: &File) -> io::Result<()> {
    use std::os::fd::AsRawFd;
    let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX) };
    if rc != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(unix)]
fn unlock_file(file: &File) {
    use std::os::fd::AsRawFd;
    unsafe {
        let _ = libc::flock(file.as_raw_fd(), libc::LOCK_UN);
    }
}

#[cfg(windows)]
fn lock_exclusive(file: &File) -> io::Result<()> {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut std::ffi::c_void,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn LockFileEx(
            h_file: *mut std::ffi::c_void,
            dw_flags: u32,
            dw_reserved: u32,
            n_bytes_low: u32,
            n_bytes_high: u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
    }
    const LOCKFILE_EXCLUSIVE_LOCK: u32 = 0x0000_0002;
    let mut ov = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 0,
        offset_high: 0,
        h_event: std::ptr::null_mut(),
    };
    let ok = unsafe {
        LockFileEx(
            file.as_raw_handle(),
            LOCKFILE_EXCLUSIVE_LOCK,
            0,
            1,
            0,
            &raw mut ov,
        )
    };
    if ok == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(())
}

#[cfg(windows)]
fn unlock_file(file: &File) {
    use std::os::windows::io::AsRawHandle;
    #[repr(C)]
    struct Overlapped {
        internal: usize,
        internal_high: usize,
        offset: u32,
        offset_high: u32,
        h_event: *mut std::ffi::c_void,
    }
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn UnlockFileEx(
            h_file: *mut std::ffi::c_void,
            dw_reserved: u32,
            n_bytes_low: u32,
            n_bytes_high: u32,
            lp_overlapped: *mut Overlapped,
        ) -> i32;
    }
    let mut ov = Overlapped {
        internal: 0,
        internal_high: 0,
        offset: 0,
        offset_high: 0,
        h_event: std::ptr::null_mut(),
    };
    unsafe {
        let _ = UnlockFileEx(file.as_raw_handle(), 0, 1, 0, &raw mut ov);
    }
}

/// Parses a Linux sysfs `/sys/block/<dev>/queue/rotational` payload (`"1\n"` => rotational HDD).
#[must_use]
pub fn is_rotational_sysfs_flag(raw: &str) -> bool {
    raw.trim() == "1"
}

/// Identifies hypervisor/cloud virtual block devices (Azure Hyper-V, KVM/QEMU, VirtIO, VMware,
/// VirtualBox, Xen) whose Linux kernel SCSI/blk drivers often leave `queue/rotational=1` even
/// when backed by SSD/NVMe cloud storage.
#[must_use]
pub fn is_virtual_block_device(
    sysfs_path: &str,
    vendor: Option<&str>,
    model: Option<&str>,
) -> bool {
    let lower_path = sysfs_path.to_ascii_lowercase();
    if lower_path.contains("/devices/virtual/")
        || lower_path.contains("/vmbus")
        || lower_path.contains("/virtio")
        || lower_path.contains("/xen")
    {
        return true;
    }
    if let Some(v) = vendor {
        let v_norm = v.trim().to_ascii_lowercase();
        if matches!(
            v_norm.as_str(),
            "msft" | "vmware" | "qemu" | "vbox" | "xen" | "google" | "amazon" | "virtio" | "0x1af4"
        ) {
            return true;
        }
    }
    if let Some(m) = model {
        let m_norm = m.trim().to_ascii_lowercase();
        if m_norm.contains("virtual")
            || m_norm.contains("qemu")
            || m_norm.contains("vbox")
            || m_norm.contains("ephemeral")
            || m_norm.contains("persistentdisk")
        {
            return true;
        }
    }
    false
}

/// Detects whether `path` resides on a physical rotational magnetic disk (HDD) rather than
/// SSD/NVMe or hypervisor virtual storage. Used by `NvmeKvTierPool` to automatically disable
/// L3 disk KV swap on bare-metal mechanical drives.
#[must_use]
pub fn is_rotational_disk(path: &Path) -> bool {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::MetadataExt;
        use std::path::PathBuf;
        let probe = if path.exists() {
            Some(path.to_path_buf())
        } else {
            path.parent().map(Path::to_path_buf)
        };
        if let Some(target) = probe
            && let Ok(meta) = std::fs::metadata(target)
        {
            let dev = meta.dev();
            let major = ((dev >> 8) & 0xfff) | ((dev >> 32) & !0xfff);
            let minor = (dev & 0xff) | ((dev >> 12) & !0xff);
            let direct = PathBuf::from(format!("/sys/dev/block/{major}:{minor}"));
            let block_dir = if direct.join("queue/rotational").exists() {
                Some(direct)
            } else {
                let parent = direct.join("..");
                if parent.join("queue/rotational").exists() {
                    Some(parent)
                } else {
                    None
                }
            };
            if let Some(dir) = block_dir
                && let Ok(raw) = std::fs::read_to_string(dir.join("queue/rotational"))
            {
                if !is_rotational_sysfs_flag(&raw) {
                    return false;
                }
                let canonical = std::fs::canonicalize(&dir).unwrap_or(dir);
                let vendor = std::fs::read_to_string(canonical.join("device/vendor")).ok();
                let model = std::fs::read_to_string(canonical.join("device/model")).ok();
                if is_virtual_block_device(
                    &canonical.to_string_lossy(),
                    vendor.as_deref(),
                    model.as_deref(),
                ) {
                    return false;
                }
                return true;
            }
        }
        false
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        false
    }
}
