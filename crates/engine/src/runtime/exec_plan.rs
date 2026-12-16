//! L4 Single-Source Execution Plan (`ExecPlan`) IR (`docs/infer/03` §5.1).
//!
//! Model topology (Dense / Gemma-4 PLE+SWA+MoE / Qwen4 GDN+HC+MTP / DeepSeek MLA / Mamba-2)
//! is compiled once in Rust L4 into a flat, hardware-agnostic `ExecPlan` sequence of
//! `ExecOp` primitives and lowered directly to ABI 210 `HalExecPlanDesc` for execution.

use prism_hal::{
    CompiledExecPlan, HAL_EXEC_FLAG_SHADOW_ROLLBACK, HAL_EXEC_FLAG_UNIT_OFFSET,
    HAL_EXEC_FLAG_USE_GELU, HAL_EXEC_FLAG_VENDOR_GEMM, HAL_EXEC_FLAG_ZERO_COPY_MMAP, HalDevice,
    HalError, HalExecOpDesc, HalExecOpKind, HalExecPlanDesc,
};

use crate::placement::config::ModelArchConfig;

/// Linear projection backend dispatch preference recorded by the compiler.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LinearDispatchKind {
    /// Decode `M = 1` memory-bound quantized GEMV (`__dp4a` / Metal SIMD).
    QuantizedGemv,
    /// Prefill `M >= crossover` Tensor Core vendor GEMM (`cuBLASLt` / `MPS`).
    VendorTensorCoreGemm,
}

/// Atomic execution primitive emitted by the Rust L4 compiler.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExecOp {
    EmbedLookup { vocab_size: usize, hidden_size: usize },
    RmsNorm { layer_idx: usize, unit_offset: bool },
    LinearDispatch { layer_idx: usize, slot: &'static str, dispatch: LinearDispatchKind },
    AttentionFull { layer_idx: usize, sliding_window: Option<usize>, kv_source_layer: Option<usize> },
    GdnRecurrentStep { layer_idx: usize },
    MlaAttentionStep {
        layer_idx: usize,
        kv_lora_rank: usize,
        qk_rope_head_dim: usize,
        index_topk: usize,
    },
    Mamba2SsmStep {
        layer_idx: usize,
        ssm_state_size: usize,
        ssm_num_heads: usize,
        ssm_head_dim: usize,
    },
    HyperConnMix { layer_idx: usize, stage: &'static str, hc_count: usize },
    HyperConnInject { layer_idx: usize, stage: &'static str, hc_count: usize },
    PleLookupAndGate { layer_idx: usize, zero_copy_mmap: bool },
    ActMulQuant { layer_idx: usize, use_gelu: bool },
    MoeExpertCacheStep { layer_idx: usize, num_experts: usize, top_k: usize },
    AllReduceSum { layer_idx: usize, tp_size: usize },
    MtpDraftStep { num_draft_tokens: usize, shadow_rollback_enabled: bool },
    LmHeadLogits { vocab_size: usize },
}

/// Compiled flat execution plan for a single model architecture.
#[derive(Debug, Clone)]
pub struct ExecPlan {
    pub model_type: String,
    pub num_layers: usize,
    pub has_native_mtp: bool,
    pub gemm_crossover: usize,
    pub tp_size: usize,
    pub ops: Vec<ExecOp>,
}

impl ExecPlan {
    /// Compiles a `ModelArchConfig` into a single-source `ExecPlan` IR using a calibrated `HalDevice`.
    #[must_use]
    pub fn compile_for_device(
        arch: &ModelArchConfig,
        device: &HalDevice,
        batch_size: usize,
        has_native_mtp: bool,
    ) -> Self {
        Self::compile_for_device_tp(arch, device, batch_size, has_native_mtp, 1)
    }

    /// Compiles a `ModelArchConfig` into a single-source `ExecPlan` IR with explicit tensor parallelism.
    #[must_use]
    pub fn compile_for_device_tp(
        arch: &ModelArchConfig,
        device: &HalDevice,
        batch_size: usize,
        has_native_mtp: bool,
        tp_size: usize,
    ) -> Self {
        let prof = device.profile_gemm_crossover();
        let crossover = usize::try_from(prof.m_cross).unwrap_or(8).max(2);
        Self::compile_with_crossover_and_tp(arch, batch_size, has_native_mtp, crossover, tp_size)
    }

    /// Compiles a `ModelArchConfig` into a single-source `ExecPlan` IR with default `crossover = 8`.
    #[must_use]
    pub fn compile(arch: &ModelArchConfig, batch_size: usize, has_native_mtp: bool) -> Self {
        Self::compile_with_crossover(arch, batch_size, has_native_mtp, 8)
    }

    #[must_use]
    pub fn compile_with_crossover(
        arch: &ModelArchConfig,
        batch_size: usize,
        has_native_mtp: bool,
        gemm_crossover: usize,
    ) -> Self {
        Self::compile_with_crossover_and_tp(arch, batch_size, has_native_mtp, gemm_crossover, 1)
    }

    #[must_use]
    pub fn compile_with_crossover_and_tp(
        arch: &ModelArchConfig,
        batch_size: usize,
        has_native_mtp: bool,
        gemm_crossover: usize,
        tp_size: usize,
    ) -> Self {
        let gemm_crossover = gemm_crossover.max(2);
        let tp_size = tp_size.max(1);
        let dispatch = if batch_size >= gemm_crossover {
            LinearDispatchKind::VendorTensorCoreGemm
        } else {
            LinearDispatchKind::QuantizedGemv
        };
        let is_qwen4 = arch.is_qwen4 || arch.hc_count > 1;
        let has_gemma4_ple = arch.hidden_size_per_layer_input > 0;
        let has_moe = arch.num_experts > 0;
        let has_gemma4_parallel_moe = arch.enable_moe_block && has_moe;
        let use_gelu = arch.hidden_act.to_ascii_lowercase().contains("gelu");

        let mut ops = Vec::with_capacity(arch.num_hidden_layers * 11 + 4);
        ops.push(ExecOp::EmbedLookup {
            vocab_size: arch.vocab_size,
            hidden_size: arch.hidden_size,
        });

        for l in 0..arch.num_hidden_layers {
            if is_qwen4 && arch.ple_layer_ids.contains(&(l + 1)) {
                ops.push(ExecOp::PleLookupAndGate {
                    layer_idx: l,
                    zero_copy_mmap: true,
                });
            }
            if is_qwen4 {
                ops.push(ExecOp::HyperConnMix {
                    layer_idx: l,
                    stage: "attn",
                    hc_count: arch.hc_count,
                });
            } else {
                ops.push(ExecOp::RmsNorm {
                    layer_idx: l,
                    unit_offset: arch.unit_offset_rmsnorm,
                });
            }

            if arch.is_mamba2_layer(l) {
                ops.push(ExecOp::Mamba2SsmStep {
                    layer_idx: l,
                    ssm_state_size: arch.ssm_state_size,
                    ssm_num_heads: arch.ssm_num_heads,
                    ssm_head_dim: arch.ssm_head_dim,
                });
            } else if arch.is_linear_attention_layer(l) {
                ops.push(ExecOp::GdnRecurrentStep { layer_idx: l });
            } else if arch.is_mla() {
                ops.push(ExecOp::LinearDispatch {
                    layer_idx: l,
                    slot: "kv_a_q",
                    dispatch,
                });
                ops.push(ExecOp::MlaAttentionStep {
                    layer_idx: l,
                    kv_lora_rank: arch.kv_lora_rank,
                    qk_rope_head_dim: arch.qk_rope_head_dim,
                    index_topk: arch.index_topk,
                });
                ops.push(ExecOp::LinearDispatch {
                    layer_idx: l,
                    slot: "o",
                    dispatch,
                });
            } else {
                ops.push(ExecOp::LinearDispatch {
                    layer_idx: l,
                    slot: if arch.kv_source_layer(l).is_some() {
                        "q"
                    } else {
                        "qkv"
                    },
                    dispatch,
                });
                ops.push(ExecOp::AttentionFull {
                    layer_idx: l,
                    sliding_window: arch
                        .is_sliding_attention_layer(l)
                        .then_some(arch.sliding_window)
                        .flatten(),
                    kv_source_layer: arch.kv_source_layer(l),
                });
                ops.push(ExecOp::LinearDispatch {
                    layer_idx: l,
                    slot: "o",
                    dispatch,
                });
            }

            if tp_size > 1 {
                ops.push(ExecOp::AllReduceSum {
                    layer_idx: l,
                    tp_size,
                });
            }

            if is_qwen4 {
                ops.push(ExecOp::HyperConnInject {
                    layer_idx: l,
                    stage: "attn",
                    hc_count: arch.hc_count,
                });
                ops.push(ExecOp::HyperConnMix {
                    layer_idx: l,
                    stage: "mlp",
                    hc_count: arch.hc_count,
                });
            } else {
                ops.push(ExecOp::RmsNorm {
                    layer_idx: l,
                    unit_offset: arch.unit_offset_rmsnorm,
                });
            }

            let layer_is_moe = arch.is_layer_moe(l) || (has_moe && arch.num_experts == 1);
            let has_ffn = if has_gemma4_parallel_moe && layer_is_moe {
                // Gemma-4 Parallel MoE runs both dense FFN branch and routed expert branch.
                ops.push(ExecOp::LinearDispatch {
                    layer_idx: l,
                    slot: "gate_up",
                    dispatch,
                });
                ops.push(ExecOp::ActMulQuant {
                    layer_idx: l,
                    use_gelu,
                });
                ops.push(ExecOp::LinearDispatch {
                    layer_idx: l,
                    slot: "down",
                    dispatch,
                });
                ops.push(ExecOp::MoeExpertCacheStep {
                    layer_idx: l,
                    num_experts: arch.num_experts,
                    top_k: arch.num_experts_per_tok,
                });
                true
            } else if layer_is_moe {
                ops.push(ExecOp::MoeExpertCacheStep {
                    layer_idx: l,
                    num_experts: arch.num_experts,
                    top_k: arch.num_experts_per_tok,
                });
                true
            } else if arch.intermediate_size > 0 {
                ops.push(ExecOp::LinearDispatch {
                    layer_idx: l,
                    slot: "gate_up",
                    dispatch,
                });
                ops.push(ExecOp::ActMulQuant {
                    layer_idx: l,
                    use_gelu,
                });
                ops.push(ExecOp::LinearDispatch {
                    layer_idx: l,
                    slot: "down",
                    dispatch,
                });
                true
            } else {
                false
            };

            if tp_size > 1 && has_ffn {
                ops.push(ExecOp::AllReduceSum {
                    layer_idx: l,
                    tp_size,
                });
            }
            if has_gemma4_ple {
                ops.push(ExecOp::PleLookupAndGate {
                    layer_idx: l,
                    zero_copy_mmap: true,
                });
            }
            if is_qwen4 {
                ops.push(ExecOp::HyperConnInject {
                    layer_idx: l,
                    stage: "mlp",
                    hc_count: arch.hc_count,
                });
            }
        }

        ops.push(ExecOp::LmHeadLogits {
            vocab_size: arch.vocab_size,
        });
        if has_native_mtp && batch_size <= 1 {
            ops.push(ExecOp::MtpDraftStep {
                num_draft_tokens: 1,
                shadow_rollback_enabled: true,
            });
        }

        Self {
            model_type: arch.model_type.clone(),
            num_layers: arch.num_hidden_layers,
            has_native_mtp,
            gemm_crossover,
            tp_size,
            ops,
        }
    }

    /// Lowers this L4 IR plan into an ABI 210 [`HalExecPlanDesc`] for native HAL compilation.
    #[must_use]
    pub fn to_hal_plan_desc(&self) -> HalExecPlanDesc {
        let hal_ops = self.ops.iter().map(lower_exec_op).collect();
        HalExecPlanDesc::new(
            u32::try_from(self.num_layers).unwrap_or(u32::MAX),
            u32::try_from(self.gemm_crossover).unwrap_or(u32::MAX),
            hal_ops,
        )
    }

    /// Compiles this L4 execution plan onto the target [`HalDevice`] via ABI 210 `exec_plan_compile`.
    pub fn compile_on_device(&self, device: &HalDevice) -> Result<CompiledExecPlan, HalError> {
        let desc = self.to_hal_plan_desc();
        device.compile_exec_plan(&desc)
    }
}

fn slot_tag_code(slot: &str) -> u64 {
    match slot {
        "q" => 1,
        "qkv" => 2,
        "o" => 3,
        "gate_up" => 4,
        "down" => 5,
        "kv_a_q" => 6,
        _ => 0,
    }
}

fn lower_exec_op(op: &ExecOp) -> HalExecOpDesc {
    match op {
        ExecOp::EmbedLookup {
            vocab_size,
            hidden_size,
        } => HalExecOpDesc::new(HalExecOpKind::EmbedLookup, 0).with_params(
            *vocab_size as u64,
            *hidden_size as u64,
            0,
            0,
        ),
        ExecOp::RmsNorm {
            layer_idx,
            unit_offset,
        } => HalExecOpDesc::new(
            HalExecOpKind::RmsNorm,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        )
        .with_flags(if *unit_offset {
            HAL_EXEC_FLAG_UNIT_OFFSET
        } else {
            0
        }),
        ExecOp::LinearDispatch {
            layer_idx,
            slot,
            dispatch,
        } => {
            let flags = match dispatch {
                LinearDispatchKind::QuantizedGemv => 0,
                LinearDispatchKind::VendorTensorCoreGemm => HAL_EXEC_FLAG_VENDOR_GEMM,
            };
            HalExecOpDesc::new(
                HalExecOpKind::LinearDispatch,
                u32::try_from(*layer_idx).unwrap_or(u32::MAX),
            )
            .with_flags(flags)
            .with_params(slot_tag_code(slot), flags as u64, 0, 0)
        }
        ExecOp::AttentionFull {
            layer_idx,
            sliding_window,
            kv_source_layer,
        } => HalExecOpDesc::new(
            HalExecOpKind::AttentionFull,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        )
        .with_params(
            sliding_window.unwrap_or(0) as u64,
            kv_source_layer.map_or(u64::MAX, |v| v as u64),
            0,
            0,
        ),
        ExecOp::GdnRecurrentStep { layer_idx } => HalExecOpDesc::new(
            HalExecOpKind::GdnRecurrentStep,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        ),
        ExecOp::MlaAttentionStep {
            layer_idx,
            kv_lora_rank,
            qk_rope_head_dim,
            index_topk,
        } => HalExecOpDesc::new(
            HalExecOpKind::MlaAttentionStep,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        )
        .with_params(
            *kv_lora_rank as u64,
            *qk_rope_head_dim as u64,
            *index_topk as u64,
            0,
        ),
        ExecOp::Mamba2SsmStep {
            layer_idx,
            ssm_state_size,
            ssm_num_heads,
            ssm_head_dim,
        } => HalExecOpDesc::new(
            HalExecOpKind::Mamba2SsmStep,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        )
        .with_params(
            *ssm_state_size as u64,
            *ssm_num_heads as u64,
            *ssm_head_dim as u64,
            0,
        ),
        ExecOp::HyperConnMix {
            layer_idx,
            stage,
            hc_count,
        } => HalExecOpDesc::new(
            HalExecOpKind::HyperConnMix,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        )
        .with_params(*hc_count as u64, u64::from(*stage == "mlp"), 0, 0),
        ExecOp::HyperConnInject {
            layer_idx,
            stage,
            hc_count,
        } => HalExecOpDesc::new(
            HalExecOpKind::HyperConnInject,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        )
        .with_params(*hc_count as u64, u64::from(*stage == "mlp"), 0, 0),
        ExecOp::PleLookupAndGate {
            layer_idx,
            zero_copy_mmap,
        } => HalExecOpDesc::new(
            HalExecOpKind::PleLookupAndGate,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        )
        .with_flags(if *zero_copy_mmap {
            HAL_EXEC_FLAG_ZERO_COPY_MMAP
        } else {
            0
        }),
        ExecOp::ActMulQuant {
            layer_idx,
            use_gelu,
        } => HalExecOpDesc::new(
            HalExecOpKind::ActMulQuant,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        )
        .with_flags(if *use_gelu {
            HAL_EXEC_FLAG_USE_GELU
        } else {
            0
        }),
        ExecOp::MoeExpertCacheStep {
            layer_idx,
            num_experts,
            top_k,
        } => HalExecOpDesc::new(
            HalExecOpKind::MoeExpertCacheStep,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        )
        .with_params(*num_experts as u64, *top_k as u64, 0, 0),
        ExecOp::AllReduceSum { layer_idx, tp_size } => HalExecOpDesc::new(
            HalExecOpKind::AllReduceSum,
            u32::try_from(*layer_idx).unwrap_or(u32::MAX),
        )
        .with_params(*tp_size as u64, 0, 0, 0),
        ExecOp::LmHeadLogits { vocab_size } => {
            HalExecOpDesc::new(HalExecOpKind::LmHeadLogits, 0).with_params(
                *vocab_size as u64,
                0,
                0,
                0,
            )
        }
        ExecOp::MtpDraftStep {
            num_draft_tokens,
            shadow_rollback_enabled,
        } => HalExecOpDesc::new(HalExecOpKind::MtpDraftStep, 0)
            .with_flags(if *shadow_rollback_enabled {
                HAL_EXEC_FLAG_SHADOW_ROLLBACK
            } else {
                0
            })
            .with_params(*num_draft_tokens as u64, 0, 0, 0),
    }
}

#[cfg(test)]
mod tests {
    use prism_hal::{
        HalCommGroup, HalDevice, HalExecOpKind, HalExecStepArgs, PRISM_HAL_ABI_VERSION,
    };
    use prism_protocol::AccelBackend;

    use super::{ExecOp, ExecPlan};
    use crate::placement::config::ModelArchConfig;

    #[test]
    fn exec_plan_emits_mla_mamba2_tp_allreduce_and_lowers_to_hal()
    -> Result<(), Box<dyn std::error::Error>> {
        // 1. MLA + DSA (DeepSeek-V4) with TP = 2
        let mla_json = r#"{
            "model_type": "deepseek_v4",
            "vocab_size": 32000,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 8,
            "kv_lora_rank": 128,
            "qk_nope_head_dim": 32,
            "qk_rope_head_dim": 32,
            "v_head_dim": 64,
            "index_topk": 512
        }"#;
        let mla_arch = ModelArchConfig::from_json_str(mla_json)?;
        let mla_plan = ExecPlan::compile_with_crossover_and_tp(&mla_arch, 1, false, 8, 2);
        assert_eq!(mla_plan.tp_size, 2);
        assert!(mla_plan.ops.iter().any(|op| matches!(
            op,
            ExecOp::MlaAttentionStep {
                layer_idx: 0,
                kv_lora_rank: 128,
                qk_rope_head_dim: 32,
                index_topk: 512,
            }
        )));
        assert_eq!(
            mla_plan
                .ops
                .iter()
                .filter(|op| matches!(op, ExecOp::AllReduceSum { tp_size: 2, .. }))
                .count(),
            4
        );

        let desc = mla_plan.to_hal_plan_desc();
        assert_eq!(desc.abi_version, PRISM_HAL_ABI_VERSION);
        assert_eq!(desc.ops.len(), mla_plan.ops.len());
        assert!(desc
            .ops
            .iter()
            .any(|op| op.op_kind == HalExecOpKind::MlaAttentionStep && op.param0 == 128));
        assert!(desc
            .ops
            .iter()
            .any(|op| op.op_kind == HalExecOpKind::AllReduceSum && op.param0 == 2));

        // 2. Hybrid Mamba-2 (Nemotron-H style)
        let mamba_json = r#"{
            "model_type": "nemotron_h",
            "vocab_size": 32000,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "hybrid_override_pattern": "M*",
            "ssm_state_size": 64,
            "mamba_num_heads": 16,
            "mamba_head_dim": 32
        }"#;
        let mamba_arch = ModelArchConfig::from_json_str(mamba_json)?;
        let mamba_plan = ExecPlan::compile(&mamba_arch, 1, false);
        assert!(mamba_plan.ops.iter().any(|op| matches!(
            op,
            ExecOp::Mamba2SsmStep {
                layer_idx: 0,
                ssm_state_size: 64,
                ssm_num_heads: 16,
                ssm_head_dim: 32,
            }
        )));
        assert!(mamba_plan
            .ops
            .iter()
            .any(|op| matches!(op, ExecOp::AttentionFull { layer_idx: 1, .. })));

        // 3. Lowered plan with unimplemented C runtime ops (Mamba2SsmStep / AttentionFull)
        //    must fail-fast with HalError::Unavailable rather than silently acting as identity.
        let cpu = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let single_plan = ExecPlan::compile_for_device(&mamba_arch, &cpu, 1, false);
        let compiled = single_plan.compile_on_device(&cpu)?;
        let comm = HalCommGroup::init_single(&cpu)?;
        let x = [1.0_f32, -1.0, 2.0, -0.5];
        let mut out = [0.0_f32; 4];
        let unimpl_res = compiled.run(&mut HalExecStepArgs {
            hidden_in: Some(&x),
            hidden_out: &mut out,
            norm_weight: None,
            residual_buf: None,
            aux_buf: None,
            dim: 4,
            token_count: 1,
            eps: 1e-6,
            comm_group: Some(&comm),
        });
        assert!(
            matches!(unimpl_res, Err(prism_hal::HalError::Unavailable(_))),
            "unimplemented ExecPlan ops must fail-fast instead of silent no-op, got {unimpl_res:?}"
        );
        Ok(())
    }
}
