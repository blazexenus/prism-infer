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

/// Computes the page-aligned sub-range `[aligned_start, aligned_end)` strictly contained inside
/// `[offset, min(offset + len, total_len))` suitable for advisory working-set eviction
/// (`madvise(MADV_DONTNEED)` / `VirtualUnlock`).
///
/// Rounds non-page-aligned `offset` **up** so neighboring tensor bytes sharing the leading page
/// are never evicted prematurely.
#[must_use]
fn align_dontneed_range(
    offset: usize,
    len: usize,
    total_len: usize,
    page_size: usize,
) -> Option<(usize, usize)> {
    if len == 0 || offset >= total_len || page_size == 0 {
        return None;
    }
    let clamped_end = offset.saturating_add(len).min(total_len);
    let aligned_start = offset.div_ceil(page_size).checked_mul(page_size)?;
    let aligned_end = if clamped_end == total_len {
        clamped_end
    } else {
        (clamped_end / page_size) * page_size
    };
    (aligned_end > aligned_start).then_some((aligned_start, aligned_end))
}

#[cfg(unix)]
fn unix_page_size() -> usize {
    use std::sync::OnceLock;
    static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(ps).ok().filter(|&v| v > 0).unwrap_or(4096)
    })
}

#[cfg(windows)]
fn windows_page_size() -> usize {
    use std::sync::OnceLock;
    static PAGE_SIZE: OnceLock<usize> = OnceLock::new();
    *PAGE_SIZE.get_or_init(|| {
        #[repr(C)]
        struct SystemInfo {
            _dw_oem_id: u32,
            dw_page_size: u32,
            _lp_minimum_application_address: *mut std::ffi::c_void,
            _lp_maximum_application_address: *mut std::ffi::c_void,
            _dw_active_processor_mask: usize,
            _dw_number_of_processors: u32,
            _dw_processor_type: u32,
            _dw_allocation_granularity: u32,
            _w_processor_level: u16,
            _w_processor_revision: u16,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetSystemInfo(lp_system_info: *mut SystemInfo);
        }
        let mut info = SystemInfo {
            _dw_oem_id: 0,
            dw_page_size: 0,
            _lp_minimum_application_address: std::ptr::null_mut(),
            _lp_maximum_application_address: std::ptr::null_mut(),
            _dw_active_processor_mask: 0,
            _dw_number_of_processors: 0,
            _dw_processor_type: 0,
            _dw_allocation_granularity: 0,
            _w_processor_level: 0,
            _w_processor_revision: 0,
        };
        unsafe {
            GetSystemInfo(&raw mut info);
        }
        let ps = info.dw_page_size as usize;
        if ps > 0 { ps } else { 4096 }
    })
}

impl ReadOnlyMmap {
    /// Opens `path` and maps its entire contents read-only into virtual memory.
    ///
    /// # Errors
    /// Returns an `io::Error` if the file cannot be opened or mapped.
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        // Disable speculative OS read-ahead on macOS so scattered tensor reads from
        // large GGUF/safetensors shards (e.g. 72 GB MoE on 64 GB UMA) do not flood
        // the Unified Buffer Cache with unused file pages.
        #[cfg(target_os = "macos")]
        {
            use std::os::fd::AsRawFd;
            unsafe {
                let _ = libc::fcntl(file.as_raw_fd(), libc::F_RDAHEAD, 0);
            }
        }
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

    /// Advises the OS kernel (`MADV_DONTNEED` on Unix, `VirtualUnlock` on Windows)
    /// that the entire mapped file may be reclaimed from the process working set.
    pub fn advise_dontneed_all(&self) {
        self.advise_dontneed(0, self.mmap.len());
    }

    /// Advises the OS kernel (`MADV_DONTNEED` on Unix, `VirtualUnlock` on Windows) that
    /// `[offset .. offset + len)` pages are no longer needed so streaming loaders and packers
    /// keep peak working set bounded.
    pub fn advise_dontneed(&self, offset: usize, len: usize) {
        if len == 0 || offset >= self.mmap.len() {
            return;
        }
        #[cfg(unix)]
        {
            let page_size = unix_page_size();
            if let Some((aligned_start, aligned_end)) =
                align_dontneed_range(offset, len, self.mmap.len(), page_size)
            {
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
        #[cfg(windows)]
        {
            const WINDOWS_UNLOCK_CHUNK_BYTES: usize = 256 * 1024 * 1024;
            let page_size = windows_page_size();
            #[link(name = "kernel32")]
            unsafe extern "system" {
                fn VirtualUnlock(lp_address: *mut std::ffi::c_void, dw_size: usize) -> i32;
            }
            // On Win32, calling VirtualUnlock on unlocked pages of a FILE_MAP_READ view is
            // explicitly documented by MSDN to evict those pages from the process Working Set
            // into the OS Standby List without invalidating the mapping or corrupting file data.
            if let Some((aligned_start, aligned_end)) =
                align_dontneed_range(offset, len, self.mmap.len(), page_size)
            {
                let mut cursor = aligned_start;
                while cursor < aligned_end {
                    let chunk_len = (aligned_end - cursor).min(WINDOWS_UNLOCK_CHUNK_BYTES);
                    unsafe {
                        let ptr = self.mmap.as_ptr().add(cursor).cast_mut();
                        let _ = VirtualUnlock(ptr.cast::<std::ffi::c_void>(), chunk_len);
                    }
                    cursor = cursor.saturating_add(chunk_len);
                }
            }
        }
        #[cfg(not(any(unix, windows)))]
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

#[cfg(test)]
mod tests {
    use super::{ReadOnlyMmap, align_dontneed_range};

    #[test]
    fn align_dontneed_range_enforces_page_boundaries_and_prevents_oob() {
        assert_eq!(align_dontneed_range(0, 0, 8192, 4096), None);
        assert_eq!(align_dontneed_range(8192, 4096, 8192, 4096), None);
        assert_eq!(align_dontneed_range(0, 4096, 8192, 0), None);
        // Sub-page interior slice stays empty to avoid thrashing shared page.
        assert_eq!(align_dontneed_range(128, 256, 16384, 4096), None);
        // Unaligned slice spanning two partial pages with no full interior page stays empty.
        assert_eq!(align_dontneed_range(100, 4096, 16384, 4096), None);
        assert_eq!(align_dontneed_range(4095, 4096, 16384, 4096), None);
        // Multi-page unaligned interior slice rounds start UP and end DOWN so neighboring
        // tensor bytes on leading/trailing partial pages are never evicted.
        assert_eq!(align_dontneed_range(100, 10000, 16384, 4096), Some((4096, 8192)));
        assert_eq!(align_dontneed_range(100, 16000, 16384, 4096), Some((4096, 12288)));
        // Exact page-aligned start and end keep both boundaries.
        assert_eq!(align_dontneed_range(4096, 8192, 16384, 4096), Some((4096, 12288)));
        // Unaligned start reaching EOF protects the leading partial page while allowing the
        // tail partial page at EOF to be reclaimed.
        assert_eq!(align_dontneed_range(100, 4900, 5000, 4096), Some((4096, 5000)));
        assert_eq!(align_dontneed_range(4096, 10000, 5000, 4096), Some((4096, 5000)));
        assert_eq!(align_dontneed_range(0, 5000, 5000, 4096), Some((0, 5000)));
        // 16 KiB Apple Silicon page size behaves identically.
        assert_eq!(align_dontneed_range(100, 20_000, 65_536, 16_384), None);
        assert_eq!(
            align_dontneed_range(100, 40_000, 65_536, 16_384),
            Some((16_384, 32_768))
        );
        // Saturating overflow on offset + len stays clamped at total_len; div_ceil overflow returns None.
        assert_eq!(
            align_dontneed_range(4096, usize::MAX, 10000, 4096),
            Some((4096, 10000))
        );
        assert_eq!(align_dontneed_range(usize::MAX - 10, 10, usize::MAX, 4096), None);
    }

    #[test]
    fn readonly_mmap_advise_dontneed_preserves_file_contents()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = std::env::temp_dir().join(format!(
            "prism_hal_mmap_test_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir)?;
        let path = dir.join("payload.bin");
        let payload: Vec<u8> = (0..20_000usize).map(|i| (i % 251) as u8).collect();
        std::fs::write(&path, &payload)?;

        let mmap = ReadOnlyMmap::open(&path)?;
        assert_eq!(mmap.len(), payload.len());
        assert_eq!(mmap.as_slice(), payload.as_slice());

        mmap.advise_dontneed(128, 12_000);
        mmap.advise_dontneed_all();
        // Out-of-bounds / zero-length calls must be safe no-ops.
        mmap.advise_dontneed(payload.len() + 64, 4096);
        mmap.advise_dontneed(0, 0);

        // Pages must fault back seamlessly with identical contents.
        assert_eq!(mmap.as_slice(), payload.as_slice());

        drop(mmap);
        let _ = std::fs::remove_file(&path);
        let _ = std::fs::remove_dir(&dir);
        Ok(())
    }
}
