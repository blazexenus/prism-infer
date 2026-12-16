//! Cross-platform Shared Memory channel (`shm_open` + `mmap` on Unix,
//! `CreateFileMappingW` + `MapViewOfFile` on Windows) for `WorkerIsolation::SubprocessShm`.
//!
//! Guarantees secure volatile zeroing on drop and automatic region cleanup by the owner.

use std::ptr;
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};

use crate::HalError;

/// Shared memory region mapped into the process address space.
pub struct ShmRegion {
    inner: platform::PlatformShm,
    ptr: *mut u8,
    len: usize,
    owner: bool,
}

/// Backwards-compatible alias for Unix/POSIX callers.
pub type PosixShmRegion = ShmRegion;

/// Windows alias for `CreateFileMappingW` / `MapViewOfFile` shared memory callers.
#[cfg(windows)]
pub type WindowsShmRegion = ShmRegion;

// SAFETY: Exclusive mutable ownership or synchronized slice access via Rust borrow rules.
unsafe impl Send for ShmRegion {}
unsafe impl Sync for ShmRegion {}

impl ShmRegion {
    /// Creates and maps a new shared memory region (`O_EXCL` semantics across Unix and Windows).
    pub fn create(name: &str, len: usize) -> Result<Self, HalError> {
        if len == 0 {
            return Err(HalError::InvalidArgument(
                "shm length must be > 0".to_owned(),
            ));
        }
        let (inner, ptr) = platform::create(name, len)?;
        Ok(Self {
            inner,
            ptr,
            len,
            owner: true,
        })
    }

    /// Opens an existing shared memory region created by a parent process.
    pub fn open(name: &str, len: usize) -> Result<Self, HalError> {
        if len == 0 {
            return Err(HalError::InvalidArgument(
                "shm length must be > 0".to_owned(),
            ));
        }
        let (inner, ptr) = platform::open(name, len)?;
        Ok(Self {
            inner,
            ptr,
            len,
            owner: false,
        })
    }

    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr, self.len) }
    }

    pub fn as_mut_slice(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }

    pub const fn len(&self) -> usize {
        self.len
    }

    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn check_aligned_range(&self, byte_offset: usize, width: usize) -> Result<*mut u8, HalError> {
        let end = byte_offset
            .checked_add(width)
            .ok_or_else(|| HalError::InvalidArgument("shm offset overflow".to_owned()))?;
        if end > self.len {
            return Err(HalError::InvalidArgument(format!(
                "shm range {byte_offset}..{end} exceeds region len {}",
                self.len
            )));
        }
        let addr = unsafe { self.ptr.add(byte_offset) };
        if !(addr as usize).is_multiple_of(width) {
            return Err(HalError::InvalidArgument(format!(
                "shm offset {byte_offset} is not {width}-byte aligned"
            )));
        }
        Ok(addr)
    }

    /// Lock-free `Acquire` atomic `u32` read from `MAP_SHARED` memory (avoids `&[u8]` data-race UB).
    pub fn read_u32_atomic(&self, byte_offset: usize) -> Result<u32, HalError> {
        let ptr = self.check_aligned_range(byte_offset, 4)?.cast::<u32>();
        let val = unsafe { AtomicU32::from_ptr(ptr).load(Ordering::Acquire) };
        Ok(val)
    }

    /// Lock-free `Release` atomic `u32` write into `MAP_SHARED` memory.
    pub fn write_u32_atomic(&self, byte_offset: usize, val: u32) -> Result<(), HalError> {
        let ptr = self.check_aligned_range(byte_offset, 4)?.cast::<u32>();
        unsafe { AtomicU32::from_ptr(ptr).store(val, Ordering::Release) };
        Ok(())
    }

    /// Lock-free `Acquire` atomic `u64` read from `MAP_SHARED` memory.
    pub fn read_u64_atomic(&self, byte_offset: usize) -> Result<u64, HalError> {
        let ptr = self.check_aligned_range(byte_offset, 8)?.cast::<u64>();
        let val = unsafe { AtomicU64::from_ptr(ptr).load(Ordering::Acquire) };
        Ok(val)
    }

    /// Lock-free `Release` atomic `u64` write into `MAP_SHARED` memory.
    pub fn write_u64_atomic(&self, byte_offset: usize, val: u64) -> Result<(), HalError> {
        let ptr = self.check_aligned_range(byte_offset, 8)?.cast::<u64>();
        unsafe { AtomicU64::from_ptr(ptr).store(val, Ordering::Release) };
        Ok(())
    }

    /// Volatile byte copy out of `MAP_SHARED` memory without creating a Rust `&[u8]` reference.
    pub fn read_bytes_volatile(&self, byte_offset: usize, dst: &mut [u8]) -> Result<(), HalError> {
        let end = byte_offset
            .checked_add(dst.len())
            .ok_or_else(|| HalError::InvalidArgument("shm read range overflow".to_owned()))?;
        if end > self.len {
            return Err(HalError::InvalidArgument(format!(
                "shm read range {byte_offset}..{end} exceeds len {}",
                self.len
            )));
        }
        unsafe {
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = ptr::read_volatile(self.ptr.add(byte_offset + i));
            }
        }
        Ok(())
    }

    /// Volatile byte copy into `MAP_SHARED` memory without creating a Rust `&mut [u8]` reference.
    pub fn write_bytes_volatile(&self, byte_offset: usize, src: &[u8]) -> Result<(), HalError> {
        let end = byte_offset
            .checked_add(src.len())
            .ok_or_else(|| HalError::InvalidArgument("shm write range overflow".to_owned()))?;
        if end > self.len {
            return Err(HalError::InvalidArgument(format!(
                "shm write range {byte_offset}..{end} exceeds len {}",
                self.len
            )));
        }
        unsafe {
            for (i, &b) in src.iter().enumerate() {
                ptr::write_volatile(self.ptr.add(byte_offset + i), b);
            }
        }
        Ok(())
    }

    /// Volatile secure zeroing of the entire shared memory segment.
    pub fn secure_zero(&mut self) {
        unsafe {
            for i in 0..self.len {
                ptr::write_volatile(self.ptr.add(i), 0);
            }
        }
    }
}

impl Drop for ShmRegion {
    fn drop(&mut self) {
        if self.owner {
            self.secure_zero();
        }
        unsafe {
            platform::unmap_and_close(&mut self.inner, self.ptr, self.len, self.owner);
        }
    }
}

#[cfg(unix)]
mod platform {
    use std::ffi::CString;
    use std::ptr;

    use crate::HalError;

    pub struct PlatformShm {
        name: CString,
    }

    pub fn create(name: &str, len: usize) -> Result<(PlatformShm, *mut u8), HalError> {
        let c_name = normalize_unix_name(name)?;
        unsafe {
            let fd = libc::shm_open(
                c_name.as_ptr(),
                libc::O_CREAT | libc::O_RDWR | libc::O_EXCL,
                0o600,
            );
            if fd < 0 {
                return Err(HalError::Shm(format!(
                    "shm_open create failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            if libc::ftruncate(fd, len as libc::off_t) != 0 {
                let err = std::io::Error::last_os_error();
                libc::close(fd);
                libc::shm_unlink(c_name.as_ptr());
                return Err(HalError::Shm(format!("ftruncate failed: {err}")));
            }
            let mapped = libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);
            if mapped == libc::MAP_FAILED {
                let err = std::io::Error::last_os_error();
                libc::shm_unlink(c_name.as_ptr());
                return Err(HalError::Shm(format!("mmap failed: {err}")));
            }
            Ok((PlatformShm { name: c_name }, mapped.cast::<u8>()))
        }
    }

    pub fn open(name: &str, len: usize) -> Result<(PlatformShm, *mut u8), HalError> {
        let c_name = normalize_unix_name(name)?;
        unsafe {
            let fd = libc::shm_open(c_name.as_ptr(), libc::O_RDWR, 0o600);
            if fd < 0 {
                return Err(HalError::Shm(format!(
                    "shm_open open failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let mut st: libc::stat = std::mem::zeroed();
            if libc::fstat(fd, &raw mut st) != 0 {
                let err = std::io::Error::last_os_error();
                libc::close(fd);
                return Err(HalError::Shm(format!("shm fstat failed: {err}")));
            }
            if st.st_size < 0 || (st.st_size as usize) < len {
                libc::close(fd);
                return Err(HalError::Shm(format!(
                    "shm backing size {} is smaller than requested mapping length {len}",
                    st.st_size
                )));
            }
            let mapped = libc::mmap(
                ptr::null_mut(),
                len,
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED,
                fd,
                0,
            );
            libc::close(fd);
            if mapped == libc::MAP_FAILED {
                return Err(HalError::Shm(format!(
                    "mmap failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            Ok((PlatformShm { name: c_name }, mapped.cast::<u8>()))
        }
    }

    pub unsafe fn unmap_and_close(inner: &mut PlatformShm, ptr: *mut u8, len: usize, owner: bool) {
        unsafe {
            libc::munmap(ptr.cast::<libc::c_void>(), len);
            if owner {
                libc::shm_unlink(inner.name.as_ptr());
            }
        }
    }

    fn normalize_unix_name(name: &str) -> Result<CString, HalError> {
        let trimmed = name.trim_start_matches('/');
        if trimmed.is_empty() {
            return Err(HalError::InvalidArgument(
                "shm name must not be empty".to_owned(),
            ));
        }
        let normalized = format!("/{trimmed}");
        CString::new(normalized)
            .map_err(|_| HalError::InvalidArgument("shm name contains interior NUL".to_owned()))
    }
}

#[cfg(windows)]
mod platform {
    use std::ffi::c_void;
    use std::ptr;

    use crate::HalError;

    type Handle = *mut c_void;
    type Dword = u32;
    type Bool = i32;

    const PAGE_READWRITE: Dword = 0x04;
    const FILE_MAP_WRITE: Dword = 0x0002;
    const FILE_MAP_READ: Dword = 0x0004;
    const FILE_MAP_READ_WRITE: Dword = FILE_MAP_READ | FILE_MAP_WRITE;
    const ERROR_ALREADY_EXISTS: Dword = 183;
    const INVALID_HANDLE_VALUE: Handle = ptr::without_provenance_mut(!0usize);

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            h_file: Handle,
            lp_file_mapping_attributes: *const c_void,
            fl_protect: Dword,
            dw_maximum_size_high: Dword,
            dw_maximum_size_low: Dword,
            lp_name: *const u16,
        ) -> Handle;

        fn OpenFileMappingW(
            dw_desired_access: Dword,
            b_inherit_handle: Bool,
            lp_name: *const u16,
        ) -> Handle;

        fn MapViewOfFile(
            h_file_mapping_object: Handle,
            dw_desired_access: Dword,
            dw_file_offset_high: Dword,
            dw_file_offset_low: Dword,
            dw_number_of_bytes_to_map: usize,
        ) -> *mut c_void;

        fn UnmapViewOfFile(lp_base_address: *const c_void) -> Bool;
        fn CloseHandle(h_object: Handle) -> Bool;
        fn GetLastError() -> Dword;
    }

    pub struct PlatformShm {
        handle: Handle,
    }

    pub fn create(name: &str, len: usize) -> Result<(PlatformShm, *mut u8), HalError> {
        let wide_name = encode_windows_name(name)?;
        let len_u64 = u64::try_from(len)
            .map_err(|_| HalError::InvalidArgument("shm length exceeds u64".to_owned()))?;
        let size_high = (len_u64 >> 32) as Dword;
        let size_low = (len_u64 & 0xFFFF_FFFF) as Dword;

        unsafe {
            let handle = CreateFileMappingW(
                INVALID_HANDLE_VALUE,
                ptr::null(),
                PAGE_READWRITE,
                size_high,
                size_low,
                wide_name.as_ptr(),
            );
            if handle.is_null() || handle == INVALID_HANDLE_VALUE {
                return Err(HalError::Shm(format!(
                    "CreateFileMappingW failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            if GetLastError() == ERROR_ALREADY_EXISTS {
                CloseHandle(handle);
                return Err(HalError::Shm(
                    "CreateFileMappingW failed: shared memory region already exists".to_owned(),
                ));
            }
            let mapped = MapViewOfFile(handle, FILE_MAP_READ_WRITE, 0, 0, len);
            if mapped.is_null() {
                let err = std::io::Error::last_os_error();
                CloseHandle(handle);
                return Err(HalError::Shm(format!("MapViewOfFile failed: {err}")));
            }
            Ok((PlatformShm { handle }, mapped.cast::<u8>()))
        }
    }

    pub fn open(name: &str, len: usize) -> Result<(PlatformShm, *mut u8), HalError> {
        let wide_name = encode_windows_name(name)?;
        unsafe {
            let handle = OpenFileMappingW(FILE_MAP_READ_WRITE, 0, wide_name.as_ptr());
            if handle.is_null() || handle == INVALID_HANDLE_VALUE {
                return Err(HalError::Shm(format!(
                    "OpenFileMappingW failed: {}",
                    std::io::Error::last_os_error()
                )));
            }
            let mapped = MapViewOfFile(handle, FILE_MAP_READ_WRITE, 0, 0, len);
            if mapped.is_null() {
                let err = std::io::Error::last_os_error();
                CloseHandle(handle);
                return Err(HalError::Shm(format!("MapViewOfFile failed: {err}")));
            }
            Ok((PlatformShm { handle }, mapped.cast::<u8>()))
        }
    }

    pub unsafe fn unmap_and_close(
        inner: &mut PlatformShm,
        ptr: *mut u8,
        _len: usize,
        _owner: bool,
    ) {
        unsafe {
            if !ptr.is_null() {
                UnmapViewOfFile(ptr.cast::<c_void>());
            }
            if !inner.handle.is_null() && inner.handle != INVALID_HANDLE_VALUE {
                CloseHandle(inner.handle);
                inner.handle = ptr::null_mut();
            }
        }
    }

    fn encode_windows_name(name: &str) -> Result<Vec<u16>, HalError> {
        if name.contains('\0') {
            return Err(HalError::InvalidArgument(
                "shm name contains interior NUL".to_owned(),
            ));
        }
        let stripped = name.trim_start_matches('/');
        if stripped.is_empty() {
            return Err(HalError::InvalidArgument(
                "shm name must not be empty".to_owned(),
            ));
        }
        let full = if stripped.starts_with("Local\\") || stripped.starts_with("Global\\") {
            stripped.to_owned()
        } else {
            let sanitized = stripped.replace(['\\', '/'], "_");
            format!("Local\\{sanitized}")
        };
        Ok(full.encode_utf16().chain(std::iter::once(0)).collect())
    }
}
