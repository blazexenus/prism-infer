//! Safe Rust wrappers for ABI 210 C-side `ExecPlan` execution and multi-GPU TP collectives.

use std::ffi::c_int;
use std::sync::Arc;

use prism_protocol::AccelBackend;

use crate::ffi::{
    LoadedHalVTable, PRISM_HAL_ABI_VERSION, PrismExecOpDescRaw, PrismExecPlanDescRaw,
    PrismExecStepArgsRaw,
};
use crate::{HalDevice, HalError};

pub const HAL_EXEC_FLAG_UNIT_OFFSET: u32 = 1 << 0;
pub const HAL_EXEC_FLAG_USE_GELU: u32 = 1 << 1;
pub const HAL_EXEC_FLAG_VENDOR_GEMM: u32 = 1 << 2;
pub const HAL_EXEC_FLAG_ZERO_COPY_MMAP: u32 = 1 << 3;
pub const HAL_EXEC_FLAG_SHADOW_ROLLBACK: u32 = 1 << 4;
pub const HAL_EXEC_FLAG_APPLY_SOFTMAX: u32 = 1 << 5;

const HAL_ERR_INVALID: c_int = -1;
const HAL_ERR_UNSUPPORTED: c_int = -2;
const HAL_ERR_ABI_MISMATCH: c_int = -4;

/// C-ABI `PrismExecOpKind` primitive opcode (`ABI 210`).
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HalExecOpKind {
    EmbedLookup = 0,
    RmsNorm = 1,
    LinearDispatch = 2,
    AttentionFull = 3,
    GdnRecurrentStep = 4,
    MlaAttentionStep = 5,
    Mamba2SsmStep = 6,
    HyperConnMix = 7,
    HyperConnInject = 8,
    PleLookupAndGate = 9,
    ActMulQuant = 10,
    MoeExpertCacheStep = 11,
    AllReduceSum = 12,
    LmHeadLogits = 13,
    MtpDraftStep = 14,
}

impl HalExecOpKind {
    #[must_use]
    pub const fn as_raw(self) -> u32 {
        self as u32
    }

    #[must_use]
    pub const fn from_raw(raw: u32) -> Option<Self> {
        match raw {
            0 => Some(Self::EmbedLookup),
            1 => Some(Self::RmsNorm),
            2 => Some(Self::LinearDispatch),
            3 => Some(Self::AttentionFull),
            4 => Some(Self::GdnRecurrentStep),
            5 => Some(Self::MlaAttentionStep),
            6 => Some(Self::Mamba2SsmStep),
            7 => Some(Self::HyperConnMix),
            8 => Some(Self::HyperConnInject),
            9 => Some(Self::PleLookupAndGate),
            10 => Some(Self::ActMulQuant),
            11 => Some(Self::MoeExpertCacheStep),
            12 => Some(Self::AllReduceSum),
            13 => Some(Self::LmHeadLogits),
            14 => Some(Self::MtpDraftStep),
            _ => None,
        }
    }
}

impl TryFrom<u32> for HalExecOpKind {
    type Error = HalError;

    fn try_from(value: u32) -> Result<Self, Self::Error> {
        Self::from_raw(value)
            .ok_or_else(|| HalError::InvalidArgument(format!("unknown HalExecOpKind: {value}")))
    }
}

/// Pure-data instruction descriptor lowered to C `PrismExecOpDesc`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HalExecOpDesc {
    pub op_kind: HalExecOpKind,
    pub layer_idx: u32,
    pub flags: u32,
    pub param0: u64,
    pub param1: u64,
    pub param2: u64,
    pub param3: u64,
}

impl HalExecOpDesc {
    #[must_use]
    pub const fn new(op_kind: HalExecOpKind, layer_idx: u32) -> Self {
        Self {
            op_kind,
            layer_idx,
            flags: 0,
            param0: 0,
            param1: 0,
            param2: 0,
            param3: 0,
        }
    }

    #[must_use]
    pub const fn with_flags(mut self, flags: u32) -> Self {
        self.flags = flags;
        self
    }

    #[must_use]
    pub const fn with_params(mut self, p0: u64, p1: u64, p2: u64, p3: u64) -> Self {
        self.param0 = p0;
        self.param1 = p1;
        self.param2 = p2;
        self.param3 = p3;
        self
    }

    #[must_use]
    pub const fn to_raw(&self) -> PrismExecOpDescRaw {
        PrismExecOpDescRaw {
            op_kind: self.op_kind.as_raw(),
            layer_idx: self.layer_idx,
            flags: self.flags,
            reserved: 0,
            param0: self.param0,
            param1: self.param1,
            param2: self.param2,
            param3: self.param3,
        }
    }
}

/// Hardware-agnostic compiled plan descriptor ready for HAL `exec_plan_compile`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HalExecPlanDesc {
    pub abi_version: u32,
    pub num_layers: u32,
    pub gemm_crossover: u32,
    pub ops: Vec<HalExecOpDesc>,
}

impl HalExecPlanDesc {
    #[must_use]
    pub fn new(num_layers: u32, gemm_crossover: u32, ops: Vec<HalExecOpDesc>) -> Self {
        Self {
            abi_version: PRISM_HAL_ABI_VERSION,
            num_layers,
            gemm_crossover,
            ops,
        }
    }
}

/// Safe Rust step payload for [`CompiledExecPlan::run`].
pub struct HalExecStepArgs<'a> {
    pub hidden_in: Option<&'a [f32]>,
    pub hidden_out: &'a mut [f32],
    pub norm_weight: Option<&'a [f32]>,
    pub residual_buf: Option<&'a [f32]>,
    pub aux_buf: Option<&'a mut [f32]>,
    pub dim: usize,
    pub token_count: usize,
    pub eps: f32,
    pub comm_group: Option<&'a HalCommGroup>,
}

/// RAII handle to a compiled C-side `ExecPlan` bound to a [`HalDevice`].
pub struct CompiledExecPlan {
    vtable: Arc<LoadedHalVTable>,
    handle: u64,
    num_layers: u32,
    num_ops: usize,
    backend: AccelBackend,
}

// SAFETY: Underlying C ExecPlan runtime synchronizes handle access with a mutex.
unsafe impl Send for CompiledExecPlan {}
unsafe impl Sync for CompiledExecPlan {}

impl CompiledExecPlan {
    /// Compiles `desc` on `device` via `PrismHalVTable::exec_plan_compile`.
    pub fn compile(device: &HalDevice, desc: &HalExecPlanDesc) -> Result<Self, HalError> {
        if desc.abi_version != PRISM_HAL_ABI_VERSION {
            return Err(HalError::Unavailable(format!(
                "ExecPlan ABI mismatch: expected {PRISM_HAL_ABI_VERSION}, got {}",
                desc.abi_version
            )));
        }
        if desc.ops.is_empty() {
            return Err(HalError::InvalidArgument(
                "HalExecPlanDesc ops must not be empty".to_owned(),
            ));
        }
        let num_ops = u32::try_from(desc.ops.len()).map_err(|_| {
            HalError::InvalidArgument("HalExecPlanDesc ops count exceeds u32::MAX".to_owned())
        })?;
        let loaded = device.loaded_vtable();
        let vt = loaded
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let compile_fn = vt.exec_plan_compile.ok_or_else(|| {
            HalError::Unavailable("exec_plan_compile not implemented by HAL backend".to_owned())
        })?;
        let raw_ops: Vec<PrismExecOpDescRaw> = desc.ops.iter().map(HalExecOpDesc::to_raw).collect();
        let raw_desc = PrismExecPlanDescRaw {
            abi_version: desc.abi_version,
            num_layers: desc.num_layers,
            gemm_crossover: desc.gemm_crossover,
            num_ops,
            ops: raw_ops.as_ptr(),
        };
        let mut handle: u64 = 0;
        let rc = unsafe { compile_fn(&raw_desc, &mut handle) };
        if rc != 0 {
            return Err(map_hal_rc("exec_plan_compile", rc));
        }
        if handle == 0 {
            return Err(HalError::KernelFailed(
                "exec_plan_compile succeeded with zero handle".to_owned(),
            ));
        }
        Ok(Self {
            vtable: Arc::clone(loaded),
            handle,
            num_layers: desc.num_layers,
            num_ops: desc.ops.len(),
            backend: device.backend(),
        })
    }

    /// Executes the compiled plan for one step, returning the count of executed ops.
    pub fn run(&self, args: &mut HalExecStepArgs<'_>) -> Result<u64, HalError> {
        if args.dim == 0 || args.token_count == 0 {
            return Err(HalError::InvalidArgument(
                "HalExecStepArgs dim and token_count must be > 0".to_owned(),
            ));
        }
        let dim_u32 = u32::try_from(args.dim).map_err(|_| {
            HalError::InvalidArgument("HalExecStepArgs dim exceeds u32::MAX".to_owned())
        })?;
        let tok_u32 = u32::try_from(args.token_count).map_err(|_| {
            HalError::InvalidArgument("HalExecStepArgs token_count exceeds u32::MAX".to_owned())
        })?;
        if !args.eps.is_finite() || args.eps < 0.0 {
            return Err(HalError::InvalidArgument(format!(
                "HalExecStepArgs invalid eps: {}",
                args.eps
            )));
        }
        let total_elems = args.dim.checked_mul(args.token_count).ok_or_else(|| {
            HalError::InvalidArgument("HalExecStepArgs dim * token_count overflow".to_owned())
        })?;
        if args.hidden_out.len() < total_elems {
            return Err(HalError::InvalidArgument(format!(
                "hidden_out len {} < required {total_elems}",
                args.hidden_out.len()
            )));
        }
        if let Some(h_in) = args.hidden_in
            && h_in.len() < total_elems
        {
            return Err(HalError::InvalidArgument(format!(
                "hidden_in len {} < required {total_elems}",
                h_in.len()
            )));
        }
        if let Some(nw) = args.norm_weight
            && nw.len() < args.dim
        {
            return Err(HalError::InvalidArgument(format!(
                "norm_weight len {} < required {}",
                nw.len(),
                args.dim
            )));
        }
        if let Some(res) = args.residual_buf
            && res.len() < total_elems
        {
            return Err(HalError::InvalidArgument(format!(
                "residual_buf len {} < required {total_elems}",
                res.len()
            )));
        }
        if let Some(aux) = args.aux_buf.as_deref()
            && aux.len() < total_elems
        {
            return Err(HalError::InvalidArgument(format!(
                "aux_buf len {} < required {total_elems}",
                aux.len()
            )));
        }
        let comm_handle = match args.comm_group {
            Some(cg) => {
                if cg.backend() != self.backend {
                    return Err(HalError::InvalidArgument(format!(
                        "cross-backend HalCommGroup ({:?} != {:?})",
                        cg.backend(),
                        self.backend
                    )));
                }
                cg.handle()
            }
            None => 0,
        };

        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let run_fn = vt.exec_plan_run.ok_or_else(|| {
            HalError::Unavailable("exec_plan_run not implemented by HAL backend".to_owned())
        })?;

        let mut ops_executed: u64 = 0;
        let raw_args = PrismExecStepArgsRaw {
            hidden_in: args.hidden_in.map_or(std::ptr::null(), <[f32]>::as_ptr),
            hidden_out: args.hidden_out.as_mut_ptr(),
            norm_weight: args.norm_weight.map_or(std::ptr::null(), <[f32]>::as_ptr),
            residual_buf: args.residual_buf.map_or(std::ptr::null(), <[f32]>::as_ptr),
            aux_buf: args
                .aux_buf
                .as_deref_mut()
                .map_or(std::ptr::null_mut(), <[f32]>::as_mut_ptr),
            dim: dim_u32,
            token_count: tok_u32,
            eps: args.eps,
            flags: 0,
            comm_handle,
            out_ops_executed: &mut ops_executed,
        };
        let rc = unsafe { run_fn(self.handle, &raw_args) };
        if rc != 0 {
            return Err(map_hal_rc("exec_plan_run", rc));
        }
        Ok(ops_executed)
    }

    #[must_use]
    pub const fn handle(&self) -> u64 {
        self.handle
    }

    #[must_use]
    pub const fn num_layers(&self) -> u32 {
        self.num_layers
    }

    #[must_use]
    pub const fn num_ops(&self) -> usize {
        self.num_ops
    }

    #[must_use]
    pub const fn backend(&self) -> AccelBackend {
        self.backend
    }
}

impl std::fmt::Debug for CompiledExecPlan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompiledExecPlan")
            .field("handle", &self.handle)
            .field("num_layers", &self.num_layers)
            .field("num_ops", &self.num_ops)
            .field("backend", &self.backend)
            .finish()
    }
}

impl Drop for CompiledExecPlan {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(vt) = self.vtable.vtable()
            && let Some(destroy_fn) = vt.exec_plan_destroy
        {
            unsafe { destroy_fn(self.handle) };
        }
    }
}

/// RAII handle to a HAL tensor-parallel collective communication rank (`ABI 210`).
pub struct HalCommGroup {
    vtable: Arc<LoadedHalVTable>,
    handle: u64,
    nranks: i32,
    rank: i32,
    dev_id: i32,
    uid: [u8; 16],
    backend: AccelBackend,
}

// SAFETY: C collective runtime synchronizes multi-rank operations per communicator handle.
unsafe impl Send for HalCommGroup {}
unsafe impl Sync for HalCommGroup {}

impl HalCommGroup {
    /// Generates a unique 16-byte collective group identifier on `device`.
    pub fn generate_uid(device: &HalDevice) -> Result<[u8; 16], HalError> {
        let vt = device
            .loaded_vtable()
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let gen_fn = vt.comm_generate_uid.ok_or_else(|| {
            HalError::Unavailable("comm_generate_uid not implemented by HAL backend".to_owned())
        })?;
        let mut uid = [0_u8; 16];
        let rc = unsafe { gen_fn(uid.as_mut_ptr()) };
        if rc != 0 {
            return Err(map_hal_rc("comm_generate_uid", rc));
        }
        Ok(uid)
    }

    /// Joins a collective communication group as `(rank, dev_id)` out of `nranks`.
    pub fn init_rank(
        device: &HalDevice,
        nranks: i32,
        uid: [u8; 16],
        rank: i32,
        dev_id: i32,
    ) -> Result<Self, HalError> {
        if nranks < 1 || rank < 0 || rank >= nranks || dev_id < 0 {
            return Err(HalError::InvalidArgument(format!(
                "invalid comm rank parameters: nranks={nranks}, rank={rank}, dev_id={dev_id}"
            )));
        }
        let loaded = device.loaded_vtable();
        let vt = loaded
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let init_fn = vt.comm_init_rank.ok_or_else(|| {
            HalError::Unavailable("comm_init_rank not implemented by HAL backend".to_owned())
        })?;
        let mut handle: u64 = 0;
        let rc = unsafe { init_fn(&mut handle, nranks, uid.as_ptr(), rank, dev_id) };
        if rc != 0 {
            return Err(map_hal_rc("comm_init_rank", rc));
        }
        if handle == 0 {
            return Err(HalError::KernelFailed(
                "comm_init_rank succeeded with zero handle".to_owned(),
            ));
        }
        Ok(Self {
            vtable: Arc::clone(loaded),
            handle,
            nranks,
            rank,
            dev_id,
            uid,
            backend: device.backend(),
        })
    }

    /// Initializes a zero-overhead single-rank passthrough communicator (`nranks = 1`).
    pub fn init_single(device: &HalDevice) -> Result<Self, HalError> {
        let uid = Self::generate_uid(device)?;
        Self::init_rank(device, 1, uid, 0, 0)
    }

    /// Performs an in-place sum AllReduce across all ranks in the group.
    pub fn all_reduce_sum(&self, inout: &mut [f32]) -> Result<(), HalError> {
        if inout.is_empty() {
            return Err(HalError::InvalidArgument(
                "all_reduce_sum requires non-empty buffer".to_owned(),
            ));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let ar_fn = vt.all_reduce_sum_f32.ok_or_else(|| {
            HalError::Unavailable("all_reduce_sum_f32 not implemented by HAL backend".to_owned())
        })?;
        let rc = unsafe { ar_fn(self.handle, inout.as_mut_ptr(), inout.len()) };
        if rc != 0 {
            return Err(map_hal_rc("all_reduce_sum_f32", rc));
        }
        Ok(())
    }

    /// Gathers `in_local` from all ranks into `out_gathered` (`nranks * in_local.len()`).
    pub fn all_gather(&self, in_local: &[f32], out_gathered: &mut [f32]) -> Result<(), HalError> {
        if in_local.is_empty() {
            return Err(HalError::InvalidArgument(
                "all_gather requires non-empty input buffer".to_owned(),
            ));
        }
        let expected_out = in_local
            .len()
            .checked_mul(usize::try_from(self.nranks).unwrap_or(0))
            .ok_or_else(|| HalError::InvalidArgument("all_gather size overflow".to_owned()))?;
        if out_gathered.len() < expected_out {
            return Err(HalError::InvalidArgument(format!(
                "all_gather out_gathered len {} < expected {expected_out}",
                out_gathered.len()
            )));
        }
        let vt = self
            .vtable
            .vtable()
            .ok_or_else(|| HalError::KernelFailed("null HAL vtable".to_owned()))?;
        let ag_fn = vt.all_gather_f32.ok_or_else(|| {
            HalError::Unavailable("all_gather_f32 not implemented by HAL backend".to_owned())
        })?;
        let rc = unsafe {
            ag_fn(
                self.handle,
                in_local.as_ptr(),
                out_gathered.as_mut_ptr(),
                in_local.len(),
            )
        };
        if rc != 0 {
            return Err(map_hal_rc("all_gather_f32", rc));
        }
        Ok(())
    }

    #[must_use]
    pub const fn handle(&self) -> u64 {
        self.handle
    }

    #[must_use]
    pub const fn nranks(&self) -> i32 {
        self.nranks
    }

    #[must_use]
    pub const fn rank(&self) -> i32 {
        self.rank
    }

    #[must_use]
    pub const fn dev_id(&self) -> i32 {
        self.dev_id
    }

    #[must_use]
    pub const fn uid(&self) -> [u8; 16] {
        self.uid
    }

    #[must_use]
    pub const fn backend(&self) -> AccelBackend {
        self.backend
    }
}

impl std::fmt::Debug for HalCommGroup {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HalCommGroup")
            .field("handle", &self.handle)
            .field("nranks", &self.nranks)
            .field("rank", &self.rank)
            .field("dev_id", &self.dev_id)
            .field("backend", &self.backend)
            .finish()
    }
}

impl Drop for HalCommGroup {
    fn drop(&mut self) {
        if self.handle != 0
            && let Some(vt) = self.vtable.vtable()
            && let Some(destroy_fn) = vt.comm_destroy
        {
            unsafe { destroy_fn(self.handle) };
        }
    }
}

fn map_hal_rc(op: &str, rc: c_int) -> HalError {
    match rc {
        HAL_ERR_INVALID => HalError::InvalidArgument(format!("{op} returned invalid argument ({rc})")),
        HAL_ERR_UNSUPPORTED | HAL_ERR_ABI_MISMATCH => {
            HalError::Unavailable(format!("{op} unsupported or ABI mismatch ({rc})"))
        }
        _ => HalError::KernelFailed(format!("{op} returned {rc}")),
    }
}

#[cfg(test)]
mod tests {
    use prism_protocol::AccelBackend;

    use super::{
        CompiledExecPlan, HAL_EXEC_FLAG_APPLY_SOFTMAX, HAL_EXEC_FLAG_USE_GELU, HalCommGroup,
        HalExecOpDesc, HalExecOpKind, HalExecPlanDesc, HalExecStepArgs,
    };
    use crate::{HalDevice, HalError};

    #[test]
    fn exec_plan_runtime_executes_rmsnorm_silu_gelu_and_rejects_bad_abi()
    -> Result<(), Box<dyn std::error::Error>> {
        let cpu = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut devices = vec![cpu.clone()];
        if let Ok(metal) = HalDevice::initialize(AccelBackend::Metal, None) {
            devices.push(metal);
        }

        for dev in &devices {
            // Invalid ABI must fail fast
            let bad_abi = HalExecPlanDesc {
                abi_version: 200,
                num_layers: 1,
                gemm_crossover: 8,
                ops: vec![HalExecOpDesc::new(HalExecOpKind::RmsNorm, 0)],
            };
            assert!(matches!(
                CompiledExecPlan::compile(dev, &bad_abi),
                Err(HalError::Unavailable(_))
            ));

            // Empty ops must fail fast
            let empty_plan = HalExecPlanDesc::new(1, 8, Vec::new());
            assert!(matches!(
                CompiledExecPlan::compile(dev, &empty_plan),
                Err(HalError::InvalidArgument(_))
            ));

            // Valid plan: EmbedLookup -> RmsNorm -> ActMulQuant(SiLU) -> LmHeadLogits(Softmax)
            let plan = CompiledExecPlan::compile(
                dev,
                &HalExecPlanDesc::new(
                    1,
                    8,
                    vec![
                        HalExecOpDesc::new(HalExecOpKind::EmbedLookup, 0),
                        HalExecOpDesc::new(HalExecOpKind::RmsNorm, 0),
                        HalExecOpDesc::new(HalExecOpKind::ActMulQuant, 0),
                        HalExecOpDesc::new(HalExecOpKind::LmHeadLogits, 0)
                            .with_flags(HAL_EXEC_FLAG_APPLY_SOFTMAX),
                    ],
                ),
            )?;
            let x = [1.0_f32, -2.0, 3.0, 0.5];
            let weight = [1.0_f32; 4];
            let up = [2.0_f32, 0.5, -1.0, 4.0];
            let mut hidden_out = [0.0_f32; 4];
            let mut aux_probs = [0.0_f32; 4];
            let executed = plan.run(&mut HalExecStepArgs {
                hidden_in: Some(&x),
                hidden_out: &mut hidden_out,
                norm_weight: Some(&weight),
                residual_buf: Some(&up),
                aux_buf: Some(&mut aux_probs),
                dim: 4,
                token_count: 1,
                eps: 1e-6,
                comm_group: None,
            })?;
            assert_eq!(executed, 4);

            // Compare against direct HAL calls
            let mut expected_norm = [0.0_f32; 4];
            dev.rmsnorm_f32(&x, &weight, 1e-6, &mut expected_norm)?;
            let mut expected_act = [0.0_f32; 4];
            dev.silu_mul_f32(&expected_norm, &up, &mut expected_act)?;
            let mut expected_prob = [0.0_f32; 4];
            dev.softmax_f32(&expected_act, &mut expected_prob)?;

            for (got, exp) in hidden_out.iter().zip(expected_act.iter()) {
                assert!((got - exp).abs() < 1e-5, "act mismatch: {got} vs {exp}");
            }
            for (got, exp) in aux_probs.iter().zip(expected_prob.iter()) {
                assert!((got - exp).abs() < 1e-5, "softmax mismatch: {got} vs {exp}");
            }

            // GeLU variant check
            let gelu_plan = CompiledExecPlan::compile(
                dev,
                &HalExecPlanDesc::new(
                    1,
                    8,
                    vec![HalExecOpDesc::new(HalExecOpKind::ActMulQuant, 0)
                        .with_flags(HAL_EXEC_FLAG_USE_GELU)],
                ),
            )?;
            let mut gelu_out = [0.0_f32; 4];
            let mut gelu_ref = [0.0_f32; 4];
            dev.gelu_f32(&x, &mut gelu_ref)?;
            let gelu_ops = gelu_plan.run(&mut HalExecStepArgs {
                hidden_in: Some(&x),
                hidden_out: &mut gelu_out,
                norm_weight: None,
                residual_buf: None,
                aux_buf: None,
                dim: 4,
                token_count: 1,
                eps: 1e-6,
                comm_group: None,
            })?;
            assert_eq!(gelu_ops, 1);
            for (g, r) in gelu_out.iter().zip(gelu_ref.iter()) {
                assert!((g - r).abs() < 1e-5);
            }

            // HyperConnInject adds residual_buf into hidden_out
            let inject_plan = CompiledExecPlan::compile(
                dev,
                &HalExecPlanDesc::new(
                    1,
                    8,
                    vec![
                        HalExecOpDesc::new(HalExecOpKind::EmbedLookup, 0),
                        HalExecOpDesc::new(HalExecOpKind::HyperConnInject, 0),
                    ],
                ),
            )?;
            let mut inject_out = [0.0_f32; 4];
            let inject_ops = inject_plan.run(&mut HalExecStepArgs {
                hidden_in: Some(&x),
                hidden_out: &mut inject_out,
                norm_weight: None,
                residual_buf: Some(&up),
                aux_buf: None,
                dim: 4,
                token_count: 1,
                eps: 1e-6,
                comm_group: None,
            })?;
            assert_eq!(inject_ops, 2);
            for i in 0..4 {
                assert!((inject_out[i] - (x[i] + up[i])).abs() < 1e-5);
            }
        }
        Ok(())
    }

    #[test]
    fn exec_plan_fails_fast_on_unimplemented_ops_without_silent_copy()
    -> Result<(), Box<dyn std::error::Error>> {
        let cpu = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let mut devices = vec![cpu];
        if let Ok(metal) = HalDevice::initialize(AccelBackend::Metal, None) {
            devices.push(metal);
        }

        let unimplemented = [
            HalExecOpKind::HyperConnMix,
            HalExecOpKind::LinearDispatch,
            HalExecOpKind::AttentionFull,
            HalExecOpKind::GdnRecurrentStep,
            HalExecOpKind::MlaAttentionStep,
            HalExecOpKind::Mamba2SsmStep,
            HalExecOpKind::PleLookupAndGate,
            HalExecOpKind::MoeExpertCacheStep,
            HalExecOpKind::MtpDraftStep,
        ];

        let hidden_in = [1.0_f32, 2.0, 3.0, 4.0];
        for dev in &devices {
            for &op in &unimplemented {
                let plan = CompiledExecPlan::compile(
                    dev,
                    &HalExecPlanDesc::new(1, 8, vec![HalExecOpDesc::new(op, 0)]),
                )?;
                let mut hidden_out = [-999.0_f32; 4];
                let res = plan.run(&mut HalExecStepArgs {
                    hidden_in: Some(&hidden_in),
                    hidden_out: &mut hidden_out,
                    norm_weight: None,
                    residual_buf: None,
                    aux_buf: None,
                    dim: 4,
                    token_count: 1,
                    eps: 1e-6,
                    comm_group: None,
                });
                assert!(
                    matches!(res, Err(HalError::Unavailable(_))),
                    "op {op:?} on {:?} should fail fast with Unavailable, got {res:?}",
                    dev.info().backend
                );
                assert_eq!(
                    hidden_out, [-999.0_f32; 4],
                    "op {op:?} must not silently memcpy hidden_in to hidden_out"
                );
            }
        }
        Ok(())
    }

    #[test]
    fn comm_group_single_and_multi_rank_allreduce_allgather()
    -> Result<(), Box<dyn std::error::Error>> {
        let cpu = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let single = HalCommGroup::init_single(&cpu)?;
        let mut buf = [1.5_f32, -2.5, 4.0];
        single.all_reduce_sum(&mut buf)?;
        assert_eq!(buf, [1.5, -2.5, 4.0]);
        let mut gathered_single = [0.0_f32; 3];
        single.all_gather(&buf, &mut gathered_single)?;
        assert_eq!(gathered_single, buf);

        // Multi-rank (nranks = 2) real cross-thread atomic collective + ExecPlan AllReduceSum
        let uid = HalCommGroup::generate_uid(&cpu)?;
        let c0 = HalCommGroup::init_rank(&cpu, 2, uid, 0, 0)?;
        let c1 = HalCommGroup::init_rank(&cpu, 2, uid, 1, 0)?;

        let plan = CompiledExecPlan::compile(
            &cpu,
            &HalExecPlanDesc::new(
                1,
                8,
                vec![
                    HalExecOpDesc::new(HalExecOpKind::EmbedLookup, 0),
                    HalExecOpDesc::new(HalExecOpKind::AllReduceSum, 0).with_params(2, 0, 0, 0),
                ],
            ),
        )?;

        let (r0_res, r1_res) = std::thread::scope(|scope| {
            let t0 = scope.spawn(|| -> Result<([f32; 4], [f32; 8]), HalError> {
                let in0 = [1.0_f32, 2.0, 3.0, 4.0];
                let mut out0 = [0.0_f32; 4];
                let ops = plan.run(&mut HalExecStepArgs {
                    hidden_in: Some(&in0),
                    hidden_out: &mut out0,
                    norm_weight: None,
                    residual_buf: None,
                    aux_buf: None,
                    dim: 4,
                    token_count: 1,
                    eps: 1e-6,
                    comm_group: Some(&c0),
                })?;
                assert_eq!(ops, 2);
                let mut gathered = [0.0_f32; 8];
                c0.all_gather(&in0, &mut gathered)?;
                Ok((out0, gathered))
            });
            let t1 = scope.spawn(|| -> Result<([f32; 4], [f32; 8]), HalError> {
                let in1 = [10.0_f32, 20.0, 30.0, 40.0];
                let mut out1 = [0.0_f32; 4];
                let ops = plan.run(&mut HalExecStepArgs {
                    hidden_in: Some(&in1),
                    hidden_out: &mut out1,
                    norm_weight: None,
                    residual_buf: None,
                    aux_buf: None,
                    dim: 4,
                    token_count: 1,
                    eps: 1e-6,
                    comm_group: Some(&c1),
                })?;
                assert_eq!(ops, 2);
                let mut gathered = [0.0_f32; 8];
                c1.all_gather(&in1, &mut gathered)?;
                Ok((out1, gathered))
            });
            (t0.join(), t1.join())
        });
        let (out0, g0) = r0_res.map_err(|_| "rank 0 panicked")??;
        let (out1, g1) = r1_res.map_err(|_| "rank 1 panicked")??;
        assert_eq!(out0, [11.0, 22.0, 33.0, 44.0]);
        assert_eq!(out1, [11.0, 22.0, 33.0, 44.0]);
        assert_eq!(g0, [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0]);
        assert_eq!(g1, g0);

        // Metal rejects nranks > 1 cleanly
        if let Ok(metal) = HalDevice::initialize(AccelBackend::Metal, None) {
            let m_uid = HalCommGroup::generate_uid(&metal)?;
            assert!(matches!(
                HalCommGroup::init_rank(&metal, 2, m_uid, 0, 0),
                Err(HalError::Unavailable(_))
            ));
            let m_single = HalCommGroup::init_single(&metal)?;
            let mut m_buf = [2.0_f32, 3.0];
            m_single.all_reduce_sum(&mut m_buf)?;
            assert_eq!(m_buf, [2.0, 3.0]);
        }
        Ok(())
    }
}
