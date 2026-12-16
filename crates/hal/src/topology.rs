//! Hardware topology and `MemoryDomain` classification for `GlobalMemoryArbitrator`.
//!
//! Derives deterministic physical device UUIDs and memory-controller domain grouping from
//! [`HalDeviceInfo`] so the master arbitrator can deduplicate multi-API exposures of the
//! same physical card (e.g. CUDA + Vulkan) and enforce `HostRam(numa_id)` Single-Winner
//! arbitration during memory-bandwidth-bound decode.

use prism_protocol::AccelBackend;

use crate::ffi::{
    HAL_MEMORY_DOMAIN_DEDICATED_VRAM, HAL_MEMORY_DOMAIN_HOST_RAM, HAL_MEMORY_DOMAIN_UNIFIED_UMA,
};
use crate::{HalDeviceInfo, HalError};

/// HAL-reported physical memory domain kind (`ABI 210`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum HalMemoryDomainKind {
    #[default]
    HostRam = HAL_MEMORY_DOMAIN_HOST_RAM,
    DedicatedVram = HAL_MEMORY_DOMAIN_DEDICATED_VRAM,
    UnifiedUma = HAL_MEMORY_DOMAIN_UNIFIED_UMA,
}

impl HalMemoryDomainKind {
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            HAL_MEMORY_DOMAIN_HOST_RAM => Some(Self::HostRam),
            HAL_MEMORY_DOMAIN_DEDICATED_VRAM => Some(Self::DedicatedVram),
            HAL_MEMORY_DOMAIN_UNIFIED_UMA => Some(Self::UnifiedUma),
            _ => None,
        }
    }
}

impl TryFrom<u32> for HalMemoryDomainKind {
    type Error = HalError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::from_raw(value).ok_or_else(|| {
            HalError::InvalidArgument(format!("unknown HalMemoryDomainKind: {value}"))
        })
    }
}

/// Optional hardware identity hints reported directly by the ABI 210 HAL probe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HalTopologyProbeHint {
    pub memory_domain_kind: Option<HalMemoryDomainKind>,
    pub numa_node_id: u32,
    pub device_uuid: Option<[u8; 16]>,
}

/// Physical memory controller domain shared by one or more execution engines.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MemoryDomain {
    DedicatedVram(u32),
    HostRam(u32),
}

impl MemoryDomain {
    #[must_use]
    pub const fn is_host_ram(self) -> bool {
        matches!(self, Self::HostRam(_))
    }

    #[must_use]
    pub const fn is_dedicated_vram(self) -> bool {
        matches!(self, Self::DedicatedVram(_))
    }

    #[must_use]
    pub const fn domain_index(self) -> u32 {
        match self {
            Self::DedicatedVram(idx) | Self::HostRam(idx) => idx,
        }
    }
}

/// Canonical topology descriptor derived from [`HalDeviceInfo`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DeviceTopologyInfo {
    pub device_uuid: [u8; 16],
    pub backend: AccelBackend,
    pub memory_domain: MemoryDomain,
    pub is_igpu: bool,
    pub tflops_fp16: f32,
    pub vram_bytes: u64,
    pub numa_node: u32,
}

impl DeviceTopologyInfo {
    /// Returns `true` for low-compute integrated GPUs (`< 2.0 TFLOPS FP16`) that should be
    /// masked from LLM inference to preserve host memory bandwidth and DWM VRAM headroom.
    #[must_use]
    pub const fn is_weak_igpu(&self) -> bool {
        self.is_igpu && self.tflops_fp16 < 2.0
    }

    /// Returns `true` when both devices contend on the same `HostRam(numa_node)` controller.
    #[must_use]
    pub const fn shares_host_ram_with(&self, other: &Self) -> bool {
        matches!(
            (self.memory_domain, other.memory_domain),
            (MemoryDomain::HostRam(a), MemoryDomain::HostRam(b)) if a == b
        )
    }

    /// Returns `true` when both descriptors represent the same physical GPU exposed via different APIs.
    #[must_use]
    pub const fn is_same_physical_device(&self, other: &Self) -> bool {
        u128::from_ne_bytes(self.device_uuid) == u128::from_ne_bytes(other.device_uuid)
    }
}

/// Derives deterministic topology metadata for primary device index `0` and NUMA node `0`.
#[must_use]
pub fn topology_from_device_info(info: &HalDeviceInfo) -> DeviceTopologyInfo {
    let numa_node = detect_host_numa_node();
    topology_from_device_info_with_slot(info, 0, numa_node)
}

/// Derives deterministic topology metadata for an explicit device slot and NUMA node.
#[must_use]
pub fn topology_from_device_info_with_slot(
    info: &HalDeviceInfo,
    device_index: u32,
    numa_node: u32,
) -> DeviceTopologyInfo {
    topology_from_hal_probe(
        info,
        device_index,
        HalTopologyProbeHint {
            memory_domain_kind: None,
            numa_node_id: numa_node,
            device_uuid: None,
        },
    )
}

/// Derives topology metadata prioritizing real ABI 210 HAL `device_uuid` and `memory_domain_kind`,
/// falling back to deterministic heuristic derivation when HAL probe fields are absent/zero.
#[must_use]
pub fn topology_from_hal_probe(
    info: &HalDeviceInfo,
    device_index: u32,
    hint: HalTopologyProbeHint,
) -> DeviceTopologyInfo {
    let numa_node = hint.numa_node_id;
    let is_igpu = detect_is_igpu(info);
    let memory_domain = match hint.memory_domain_kind {
        Some(HalMemoryDomainKind::HostRam | HalMemoryDomainKind::UnifiedUma) => {
            MemoryDomain::HostRam(numa_node)
        }
        Some(HalMemoryDomainKind::DedicatedVram) => MemoryDomain::DedicatedVram(device_index),
        None => {
            if info.backend == AccelBackend::Cpu || is_igpu || info.is_unified_memory {
                MemoryDomain::HostRam(numa_node)
            } else {
                MemoryDomain::DedicatedVram(device_index)
            }
        }
    };
    let tflops_fp16 = estimate_tflops_fp16(info, is_igpu);
    let device_uuid = match hint.device_uuid {
        Some(raw_uuid) if raw_uuid != [0_u8; 16] => raw_uuid,
        _ => derive_device_uuid(info, is_igpu, memory_domain),
    };
    DeviceTopologyInfo {
        device_uuid,
        backend: info.backend,
        memory_domain,
        is_igpu,
        tflops_fp16,
        vram_bytes: info.total_memory_bytes,
        numa_node,
    }
}

#[must_use]
pub fn canonical_card_name(raw_name: &str) -> String {
    let mut s = raw_name.trim().to_ascii_lowercase();
    for suffix in [
        "(cpu/accelerate)",
        "(vulkan)",
        "(cuda)",
        "(rocm)",
        "(cann)",
        "(metal)",
        "(cpu)",
        "[vulkan]",
        "[cuda]",
    ] {
        s = s.replace(suffix, " ");
    }
    let mut normalized = String::with_capacity(s.len());
    let mut prev_space = true;
    for ch in s.chars() {
        if ch.is_ascii_whitespace() {
            if !prev_space {
                normalized.push(' ');
                prev_space = true;
            }
        } else {
            normalized.push(ch);
            prev_space = false;
        }
    }
    while normalized.ends_with(' ') {
        normalized.pop();
    }
    normalized
}

fn detect_is_igpu(info: &HalDeviceInfo) -> bool {
    if info.backend == AccelBackend::Cpu {
        return false;
    }
    if info.is_unified_memory {
        return true;
    }
    let lower = canonical_card_name(&info.device_name);
    const IGPU_MARKERS: &[&str] = &[
        "uhd graphics",
        "hd graphics",
        "iris",
        "arc(tm) graphics",
        "arc 140v",
        "arc 130v",
        "radeon(tm) graphics",
        "780m",
        "880m",
        "890m",
        "8060s",
        "8050s",
        "integrated",
        "igpu",
    ];
    IGPU_MARKERS.iter().any(|marker| lower.contains(marker))
}

fn estimate_tflops_fp16(info: &HalDeviceInfo, is_igpu: bool) -> f32 {
    if info.backend == AccelBackend::Cpu {
        return ((info.est_bandwidth_gbps as f32) * 0.01).clamp(0.25, 4.0);
    }
    let name = canonical_card_name(&info.device_name);
    if info.backend == AccelBackend::Metal {
        if name.contains("ultra") {
            return if info.supports_metal4_tensor_ops { 80.0 } else { 54.0 };
        }
        if name.contains("max") {
            return if info.supports_metal4_tensor_ops { 45.0 } else { 27.0 };
        }
        if name.contains("pro") {
            return if info.supports_metal4_tensor_ops { 22.0 } else { 13.5 };
        }
        if info.supports_metal4_tensor_ops {
            return 16.0;
        }
        return ((info.est_bandwidth_gbps as f32) * 0.045).clamp(4.0, 24.0);
    }
    if info.backend == AccelBackend::Cuda {
        if name.contains("5090") {
            return 209.0;
        }
        if name.contains("5080") {
            return 112.0;
        }
        if name.contains("4090") {
            return 165.0;
        }
        if info.arch_tag.starts_with("sm_12") || info.supports_hw_nvfp4 {
            return 90.0;
        }
        if info.arch_tag.starts_with("sm_9") {
            return 80.0;
        }
        if info.arch_tag.starts_with("sm_89") || info.supports_hw_fp8 {
            return 48.0;
        }
        if info.arch_tag.starts_with("sm_8") {
            return 25.0;
        }
        if info.arch_tag.starts_with("sm_7") {
            return 12.0;
        }
        return ((info.est_bandwidth_gbps as f32) * 0.09).clamp(6.0, 200.0);
    }
    if is_igpu {
        if name.contains("uhd")
            || name.contains("hd graphics")
            || name.contains("2-cu")
            || name.contains("4-xe")
        {
            return 1.2;
        }
        if name.contains("8060s") {
            return 32.0;
        }
        if name.contains("140v") {
            return 16.0;
        }
        if name.contains("890m") || name.contains("130v") {
            return 12.0;
        }
        if name.contains("880m") || name.contains("780m") {
            return 8.6;
        }
        return ((info.est_bandwidth_gbps as f32) * 0.06).clamp(1.5, 40.0);
    }
    ((info.est_bandwidth_gbps as f32) * 0.08).clamp(8.0, 200.0)
}

fn derive_device_uuid(
    info: &HalDeviceInfo,
    is_igpu: bool,
    memory_domain: MemoryDomain,
) -> [u8; 16] {
    let domain_tag: &[u8] = if info.backend == AccelBackend::Cpu {
        b"prism-infer-cpu-v1"
    } else {
        b"prism-infer-gpu-v1"
    };
    let canonical = canonical_card_name(&info.device_name);
    // Bucket to 64 MiB units so CUDA/Vulkan minor total-VRAM reporting differences map identically.
    let mem_bucket_64m = info.total_memory_bytes.div_ceil(64 * 1024 * 1024);

    let mut h0: u64 = 0xCBF2_9CE4_8422_2325;
    let mut h1: u64 = 0xAF63_BD4C_8601_B7DF;
    fn feed(h0: &mut u64, h1: &mut u64, bytes: &[u8]) {
        const P0: u64 = 0x0000_0100_0000_01B3;
        const P1: u64 = 0x9E37_79B1_85EB_CA87;
        for &b in bytes {
            *h0 ^= u64::from(b);
            *h0 = h0.wrapping_mul(P0);
            *h1 = (*h1 ^ u64::from(b)).rotate_left(7).wrapping_mul(P1);
        }
        *h0 ^= 0xFF;
        *h0 = h0.wrapping_mul(P0);
        *h1 ^= 0xA5;
        *h1 = h1.wrapping_mul(P1);
    }

    feed(&mut h0, &mut h1, domain_tag);
    feed(&mut h0, &mut h1, &[u8::from(is_igpu)]);
    feed(&mut h0, &mut h1, &[u8::from(memory_domain.is_host_ram())]);
    feed(&mut h0, &mut h1, &memory_domain.domain_index().to_le_bytes());
    feed(&mut h0, &mut h1, canonical.as_bytes());
    feed(&mut h0, &mut h1, &mem_bucket_64m.to_le_bytes());

    let mut out = [0_u8; 16];
    out[..8].copy_from_slice(&splitmix64(h0).to_be_bytes());
    out[8..].copy_from_slice(&splitmix64(h1).to_be_bytes());
    // Stamp RFC 4122 version 5 + variant bits
    out[6] = (out[6] & 0x0F) | 0x50;
    out[8] = (out[8] & 0x3F) | 0x80;
    out
}

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

const fn detect_host_numa_node() -> u32 {
    0
}

#[cfg(test)]
mod tests {
    use prism_protocol::AccelBackend;

    use super::{
        HalMemoryDomainKind, HalTopologyProbeHint, MemoryDomain, canonical_card_name,
        topology_from_device_info, topology_from_hal_probe,
    };
    use crate::HalDeviceInfo;

    fn sample_device(
        backend: AccelBackend,
        name: &str,
        arch_tag: &str,
        total_gb: u64,
        bw: f64,
        unified: bool,
    ) -> HalDeviceInfo {
        let total = total_gb * 1024 * 1024 * 1024;
        HalDeviceInfo {
            abi_version: 200,
            backend,
            total_memory_bytes: total,
            available_memory_bytes: total,
            safe_mem_budget_bytes: total,
            est_bandwidth_gbps: bw,
            is_unified_memory: unified,
            weight_layout_ver: 2,
            supports_hw_fp8: false,
            supports_hw_nvfp4: false,
            supports_w4_kernel: true,
            supports_metal4_tensor_ops: false,
            supports_graph_capture: true,
            arch_tag: arch_tag.to_owned(),
            device_name: name.to_owned(),
        }
    }

    #[test]
    fn cuda_and_vulkan_same_card_deduplicate_to_identical_uuid() {
        let cuda_info = sample_device(
            AccelBackend::Cuda,
            "NVIDIA GeForce RTX 5080 (CUDA)",
            "sm_120",
            16,
            960.0,
            false,
        );
        let vulkan_info = sample_device(
            AccelBackend::Vulkan,
            "NVIDIA GeForce RTX 5080 (Vulkan)",
            "vulkan_1_3",
            16,
            960.0,
            false,
        );
        let other_card = sample_device(
            AccelBackend::Vulkan,
            "NVIDIA GeForce RTX 4090 (Vulkan)",
            "vulkan_1_3",
            24,
            1008.0,
            false,
        );

        let t_cuda = topology_from_device_info(&cuda_info);
        let t_vk = topology_from_device_info(&vulkan_info);
        let t_other = topology_from_device_info(&other_card);

        assert_eq!(canonical_card_name(&cuda_info.device_name), "nvidia geforce rtx 5080");
        assert!(t_cuda.is_same_physical_device(&t_vk));
        assert!(!t_cuda.is_same_physical_device(&t_other));
        assert_eq!(t_cuda.memory_domain, MemoryDomain::DedicatedVram(0));
        assert_eq!(t_vk.memory_domain, MemoryDomain::DedicatedVram(0));
        assert!(!t_cuda.is_igpu);
        assert!(t_cuda.tflops_fp16 > 50.0);
    }

    #[test]
    fn host_ram_domain_separates_cpu_and_igpu_uuids_and_flags_weak_igpus() {
        let cpu_info = sample_device(
            AccelBackend::Cpu,
            "Apple M4 Pro (CPU/Accelerate)",
            "apple_cpu_arm64",
            48,
            273.0,
            true,
        );
        let metal_info = sample_device(
            AccelBackend::Metal,
            "Apple M4 Pro",
            "apple_metal",
            48,
            273.0,
            true,
        );
        let weak_igpu = sample_device(
            AccelBackend::Vulkan,
            "Intel(R) UHD Graphics 770 (Vulkan)",
            "vulkan_1_3",
            32,
            60.0,
            true,
        );

        let t_cpu = topology_from_device_info(&cpu_info);
        let t_metal = topology_from_device_info(&metal_info);
        let t_weak = topology_from_device_info(&weak_igpu);

        assert_eq!(t_cpu.memory_domain, MemoryDomain::HostRam(0));
        assert_eq!(t_metal.memory_domain, MemoryDomain::HostRam(0));
        assert_eq!(t_weak.memory_domain, MemoryDomain::HostRam(0));
        assert!(t_cpu.shares_host_ram_with(&t_metal));
        assert!(!t_cpu.is_same_physical_device(&t_metal));
        assert!(!t_cpu.is_igpu);
        assert!(t_metal.is_igpu);
        assert!(!t_metal.is_weak_igpu());
        assert!(t_weak.is_igpu);
        assert!(t_weak.is_weak_igpu());
    }

    #[test]
    fn hal_reported_uuid_and_memory_domain_override_heuristics() {
        let mut cuda = sample_device(
            AccelBackend::Cuda,
            "NVIDIA GPU Slot 0",
            "sm_120",
            16,
            960.0,
            false,
        );
        cuda.abi_version = 210;
        let mut vulkan = sample_device(
            AccelBackend::Vulkan,
            "Vulkan PhysicalDevice #0 (Different Label)",
            "vulkan_1_3",
            16,
            900.0,
            false,
        );
        vulkan.abi_version = 210;

        let hw_uuid = [0xA1_u8; 16];
        let t_cuda = topology_from_hal_probe(
            &cuda,
            0,
            HalTopologyProbeHint {
                memory_domain_kind: Some(HalMemoryDomainKind::DedicatedVram),
                numa_node_id: 0,
                device_uuid: Some(hw_uuid),
            },
        );
        let t_vk = topology_from_hal_probe(
            &vulkan,
            0,
            HalTopologyProbeHint {
                memory_domain_kind: Some(HalMemoryDomainKind::DedicatedVram),
                numa_node_id: 0,
                device_uuid: Some(hw_uuid),
            },
        );
        assert!(t_cuda.is_same_physical_device(&t_vk));
        assert_eq!(t_cuda.device_uuid, hw_uuid);
        assert_eq!(t_cuda.memory_domain, MemoryDomain::DedicatedVram(0));

        let uma = sample_device(
            AccelBackend::Metal,
            "Apple M5 Pro",
            "apple_m5",
            64,
            307.0,
            true,
        );
        let t_uma = topology_from_hal_probe(
            &uma,
            0,
            HalTopologyProbeHint {
                memory_domain_kind: Some(HalMemoryDomainKind::UnifiedUma),
                numa_node_id: 0,
                device_uuid: Some([0x55_u8; 16]),
            },
        );
        assert_eq!(t_uma.memory_domain, MemoryDomain::HostRam(0));
        assert_eq!(t_uma.device_uuid, [0x55_u8; 16]);
    }
}
