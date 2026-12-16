//! Single-token autoregressive decode (FullAttn/SWA, GDN, Dense/MoE MLP, vocab projection).

mod cold_lane;

use std::sync::TryLockError;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use prism_hal::{FusedSwiGluW8, HalDevice};

use crate::error::InferError;
use crate::placement::config::MoeRoutingKind;
use crate::scheduler::expert_cache::tiered::{CachedGgufExpert, ColdExpertDispatchLane};
use crate::scheduler::kv_pool::{GdnLayerState, SequenceKvState};

use self::cold_lane::{GgmlProjArgs, forward_ggml_proj_on_lane, resolve_paged_experts_with_lane};
use crate::runtime::frontier::MhcResidualBlock;
use crate::runtime::linear::LinearStorage;

use super::CausalLmModel;
use super::frontier_wiring::{
    FullAttnRowParams, QsaSelectArgs, attend_full_attn_row, collapse_mhc_streams,
};
use super::gdn::run_gdn_step;
use super::ops::{
    apply_layer_rope_if_enabled, apply_mlp_act_mul_clamped, apply_mlp_act_mul_gpt_oss,
    compute_irope_temperature_scale, is_geglu_act, safe_sigmoid, safe_softplus, split_q_and_gate,
};
use super::qwen4::{HcReadBuffers, Qwen4PleState};
use super::types::{
    CausalLayer, DecodeScratch, DenseMlp, FullAttnLayer, FusedExpertMlp, FusedSparseMoeMlp,
    Gemma4ParallelMoeMlp, LayerAttention, MlpBlock, NvmeExpertPager, RopeLayerSpec, SparseMoeMlp,
};

#[derive(Clone, Copy)]
enum StepInput<'a> {
    Token(u32),
    Embed(&'a [f32]),
}

impl CausalLmModel {
    pub(super) fn forward_token(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut SequenceKvState,
        gdn_states: &mut [GdnLayerState],
        scratch: &mut DecodeScratch,
        logits_out: Option<&mut [f32]>,
    ) -> Result<(), InferError> {
        let need_final_norm = logits_out.is_some();
        self.forward_step_internal(
            StepInput::Token(token_id),
            pos,
            kv,
            gdn_states,
            scratch,
            need_final_norm,
        )?;
        if let Some(out) = logits_out {
            self.project_vocab_logits(&scratch.norm_x, out)?;
        }
        Ok(())
    }

    pub(super) fn forward_embed(
        &self,
        embed: &[f32],
        pos: usize,
        kv: &mut SequenceKvState,
        gdn_states: &mut [GdnLayerState],
        scratch: &mut DecodeScratch,
        out_logits: Option<&mut [f32]>,
    ) -> Result<(), InferError> {
        let need_final_norm = out_logits.is_some();
        self.forward_step_internal(
            StepInput::Embed(embed),
            pos,
            kv,
            gdn_states,
            scratch,
            need_final_norm,
        )?;
        if let Some(out) = out_logits {
            self.project_vocab_logits(&scratch.norm_x, out)?;
        }
        Ok(())
    }

    pub(super) fn forward_token_internal(
        &self,
        token_id: u32,
        pos: usize,
        kv: &mut SequenceKvState,
        gdn_states: &mut [GdnLayerState],
        scratch: &mut DecodeScratch,
        compute_final_norm: bool,
    ) -> Result<(), InferError> {
        self.forward_step_internal(
            StepInput::Token(token_id),
            pos,
            kv,
            gdn_states,
            scratch,
            compute_final_norm,
        )
    }

    fn forward_step_internal(
        &self,
        input: StepInput<'_>,
        pos: usize,
        kv: &mut SequenceKvState,
        gdn_states: &mut [GdnLayerState],
        scratch: &mut DecodeScratch,
        compute_final_norm: bool,
    ) -> Result<(), InferError> {
        if self.qwen4.is_some() {
            return self.forward_step_qwen4(
                input,
                pos,
                compute_final_norm,
                kv,
                gdn_states,
                scratch,
            );
        }

        let device = &self.device;
        let h = self.arch.hidden_size;
        let is_geglu = is_geglu_act(&self.arch.hidden_act);
        let swiglu_limit = self.arch.swiglu_limit;
        let attn_softcap = self.arch.attn_logit_softcapping.filter(|&c| c > 0.0);
        let routing_kind = if self.arch.router_score_func_sigmoid
            && self.arch.moe_routing_kind == MoeRoutingKind::SoftmaxTopK
        {
            MoeRoutingKind::SigmoidBiasNoauxTc
        } else {
            self.arch.moe_routing_kind
        };
        let routed_scale = self.arch.routed_scaling_factor;
        let step_tok = match input {
            StepInput::Token(token_id) => Some(token_id),
            StepInput::Embed(_) => None,
        };

        match input {
            StepInput::Token(token_id) => {
                let tid = (token_id as usize).min(self.arch.vocab_size.saturating_sub(1));
                scratch
                    .x
                    .copy_from_slice(&self.embed_tokens[tid * h..(tid + 1) * h]);
                let emb_scale = self.arch.embed_scale();
                if (emb_scale - 1.0).abs() > 1e-6 {
                    for v in &mut scratch.x {
                        *v *= emb_scale;
                    }
                }
            }
            StepInput::Embed(embed) => {
                if embed.len() != h {
                    return Err(InferError::InvalidRequest(format!(
                        "forward_embed len {} != hidden_size {h}",
                        embed.len()
                    )));
                }
                scratch.x.copy_from_slice(embed);
            }
        }

        if let Some(ple) = &self.gemma4_ple {
            let ple_dim = ple.ple_dim;
            match input {
                StepInput::Token(token_id) => {
                    let ple_tid =
                        (token_id as usize).min(ple.embed_tokens_per_layer.rows().saturating_sub(1));
                    ple.embed_tokens_per_layer
                        .read_row_into(ple_tid, &mut scratch.gemma4_ple_tok)?;
                    let tok_scale = (ple_dim as f32).sqrt();
                    for v in &mut scratch.gemma4_ple_tok {
                        *v *= tok_scale;
                    }
                }
                StepInput::Embed(_) => {
                    scratch.gemma4_ple_tok.fill(0.0);
                }
            }
            ple.per_layer_model_projection
                .forward_vec(device, &scratch.x, &mut scratch.gemma4_ple_ctx)?;
            let proj_scale = 1.0 / (h as f32).sqrt();
            let comb_scale = std::f32::consts::FRAC_1_SQRT_2;
            let mut norm_tmp = vec![0.0f32; ple_dim];
            for l in 0..self.layers.len() {
                let s = l * ple_dim;
                let e = s + ple_dim;
                for v in &mut scratch.gemma4_ple_ctx[s..e] {
                    *v *= proj_scale;
                }
                device.rmsnorm_f32(
                    &scratch.gemma4_ple_ctx[s..e],
                    &ple.per_layer_projection_norm,
                    self.arch.rms_norm_eps,
                    &mut norm_tmp,
                )?;
                for (d, &nv) in norm_tmp.iter().enumerate() {
                    scratch.gemma4_ple_ctx[s + d] =
                        (nv + scratch.gemma4_ple_tok[s + d]) * comb_scale;
                }
            }
        }

        let has_mhc = self.frontier.has_mhc();
        let n_mhc = self.frontier.mhc_streams;
        if has_mhc {
            for s in 0..n_mhc {
                scratch.mhc_streams[s * h..(s + 1) * h].copy_from_slice(&scratch.x);
            }
        }

        let cold_step_start = self.nvme_pager.as_ref().map(|_| Instant::now());
        let cold_ops_before = self.snapshot_paged_pool_ops();
        let step_cfg = StandardLayerCfg {
            pos,
            is_geglu,
            swiglu_limit,
            attn_softcap,
            routing_kind,
            routed_scale,
        };
        for (layer_idx, layer) in self.layers.iter().enumerate() {
            let mhc_slot = self.frontier.mhc_layer_slot(layer_idx);
            if let Some(slot) = mhc_slot
                && let Some(mhc_block) = &slot.layer
            {
                mhc_block.read_streams(device, &scratch.mhc_streams, &mut scratch.x)?;
                scratch.mhc_residual.copy_from_slice(&scratch.x);
                self.frontier.apply_engram_step(
                    device,
                    scratch.frontier_req_id,
                    layer_idx,
                    step_tok,
                    &mut scratch.x,
                )?;
                self.forward_standard_layer_body(
                    layer,
                    layer_idx,
                    step_cfg,
                    kv,
                    gdn_states,
                    scratch,
                )?;
                apply_mhc_residual_update(device, mhc_block, n_mhc, h, scratch)?;
                continue;
            }
            if let Some(slot) = mhc_slot
                && (slot.attn.is_some() || slot.mlp.is_some())
            {
                self.forward_split_mhc_layer(
                    (layer, layer_idx, step_tok, step_cfg),
                    (slot.attn.as_ref(), slot.mlp.as_ref(), n_mhc),
                    kv,
                    gdn_states,
                    scratch,
                )?;
                continue;
            }
            if has_mhc {
                scratch.mhc_residual.copy_from_slice(&scratch.x);
            }
            self.frontier.apply_engram_step(
                device,
                scratch.frontier_req_id,
                layer_idx,
                step_tok,
                &mut scratch.x,
            )?;
            self.forward_standard_layer_body(
                layer,
                layer_idx,
                step_cfg,
                kv,
                gdn_states,
                scratch,
            )?;
            if has_mhc {
                add_delta_to_mhc_streams(n_mhc, h, scratch);
            }
        }

        if let Some(t0) = cold_step_start {
            self.calibrate_paged_step_telemetry(
                cold_ops_before,
                t0.elapsed().as_secs_f64() * 1_000.0,
            );
        }
        if compute_final_norm {
            device.rmsnorm_f32(
                &scratch.x,
                &self.final_norm,
                self.arch.rms_norm_eps,
                &mut scratch.norm_x,
            )?;
        }
        Ok(())
    }

    fn forward_standard_layer_body(
        &self,
        layer: &CausalLayer,
        layer_idx: usize,
        cfg: StandardLayerCfg,
        kv: &mut SequenceKvState,
        gdn_states: &mut [GdnLayerState],
        scratch: &mut DecodeScratch,
    ) -> Result<(), InferError> {
        let device = &self.device;
        let h = self.arch.hidden_size;
        self.forward_layer_attn_substep(layer, layer_idx, cfg, kv, gdn_states, scratch)?;
        if !layer.skip_mlp {
            self.forward_layer_mlp_substep(layer, cfg, scratch)?;
        }
        if let (Some(lple), Some(ple_model)) = (&layer.gemma4_ple, &self.gemma4_ple) {
            let ple_dim = ple_model.ple_dim;
            let s = layer_idx * ple_dim;
            lple.per_layer_input_gate.forward_vec(
                device,
                &scratch.x,
                &mut scratch.gemma4_ple_gate[..ple_dim],
            )?;
            for d in 0..ple_dim {
                let g = scratch.gemma4_ple_gate[d];
                let act = if cfg.is_geglu {
                    let inner = 0.797_884_6_f32 * (g + 0.044715_f32 * g * g * g);
                    0.5 * g * (1.0 + inner.tanh())
                } else {
                    g * safe_sigmoid(g)
                };
                scratch.gemma4_ple_gate[d] = act * scratch.gemma4_ple_ctx[s + d];
            }
            lple.per_layer_projection.forward_vec(
                device,
                &scratch.gemma4_ple_gate[..ple_dim],
                &mut scratch.down,
            )?;
            device.rmsnorm_f32(
                &scratch.down,
                &lple.post_per_layer_input_norm,
                self.arch.rms_norm_eps,
                &mut scratch.norm_x,
            )?;
            for i in 0..h {
                scratch.x[i] += scratch.norm_x[i];
            }
        }
        if (layer.layer_scalar - 1.0).abs() > 1e-6 {
            for v in &mut scratch.x {
                *v *= layer.layer_scalar;
            }
        }
        Ok(())
    }

    fn forward_split_mhc_layer(
        &self,
        layer_ctx: (&CausalLayer, usize, Option<u32>, StandardLayerCfg),
        mhc: (Option<&MhcResidualBlock>, Option<&MhcResidualBlock>, usize),
        kv: &mut SequenceKvState,
        gdn_states: &mut [GdnLayerState],
        scratch: &mut DecodeScratch,
    ) -> Result<(), InferError> {
        let (layer, layer_idx, step_tok, cfg) = layer_ctx;
        let (attn_mhc, mlp_mhc, n_mhc) = mhc;
        let device = &self.device;
        let h = self.arch.hidden_size;
        if let Some(am) = attn_mhc {
            am.read_streams(device, &scratch.mhc_streams, &mut scratch.x)?;
            scratch.mhc_residual.copy_from_slice(&scratch.x);
            self.frontier.apply_engram_step(
                device,
                scratch.frontier_req_id,
                layer_idx,
                step_tok,
                &mut scratch.x,
            )?;
            self.forward_layer_attn_substep(layer, layer_idx, cfg, kv, gdn_states, scratch)?;
            apply_mhc_residual_update(device, am, n_mhc, h, scratch)?;
        } else {
            scratch.mhc_residual.copy_from_slice(&scratch.x);
            self.frontier.apply_engram_step(
                device,
                scratch.frontier_req_id,
                layer_idx,
                step_tok,
                &mut scratch.x,
            )?;
            self.forward_layer_attn_substep(layer, layer_idx, cfg, kv, gdn_states, scratch)?;
            add_delta_to_mhc_streams(n_mhc, h, scratch);
        }
        if !layer.skip_mlp {
            if let Some(mm) = mlp_mhc {
                mm.read_streams(device, &scratch.mhc_streams, &mut scratch.x)?;
                scratch.mhc_residual.copy_from_slice(&scratch.x);
                self.forward_layer_mlp_substep(layer, cfg, scratch)?;
                apply_mhc_residual_update(device, mm, n_mhc, h, scratch)?;
            } else {
                scratch.mhc_residual.copy_from_slice(&scratch.x);
                self.forward_layer_mlp_substep(layer, cfg, scratch)?;
                add_delta_to_mhc_streams(n_mhc, h, scratch);
            }
        }
        if (layer.layer_scalar - 1.0).abs() > 1e-6 {
            for v in &mut scratch.x {
                *v *= layer.layer_scalar;
            }
        }
        Ok(())
    }

    fn forward_layer_attn_substep(
        &self,
        layer: &CausalLayer,
        layer_idx: usize,
        cfg: StandardLayerCfg,
        kv: &mut SequenceKvState,
        gdn_states: &mut [GdnLayerState],
        scratch: &mut DecodeScratch,
    ) -> Result<(), InferError> {
        let device = &self.device;
        let h = self.arch.hidden_size;
        device.rmsnorm_f32(
            &scratch.x,
            &layer.input_norm,
            self.arch.rms_norm_eps,
            &mut scratch.norm_x,
        )?;
        match &layer.attn {
            LayerAttention::FullAttn(attn) => {
                self.forward_full_attn_step(
                    attn,
                    layer_idx,
                    cfg.pos,
                    cfg.attn_softcap,
                    kv,
                    scratch,
                )?;
                add_attn_residual(
                    device,
                    h,
                    layer.attn_post_norm.as_deref(),
                    self.arch.rms_norm_eps,
                    scratch,
                )?;
            }
            LayerAttention::LinearGdn(gdn) => {
                let gdn_state = gdn_states.get_mut(gdn.slot).ok_or_else(|| {
                    InferError::InvalidRequest("GDN layer state slot out of bounds".to_owned())
                })?;
                run_gdn_step(
                    device,
                    gdn,
                    gdn_state,
                    self.arch.rms_norm_eps,
                    self.arch.gdn_output_gate_sigmoid,
                    self.arch.gdn_v_heads_tiled,
                    scratch,
                )?;
            }
            LayerAttention::Mla(mla) => {
                self.frontier.forward_mla_decode(
                    device,
                    scratch.frontier_req_id,
                    layer_idx,
                    mla,
                    &scratch.norm_x,
                    &mut scratch.o_buf,
                )?;
                add_attn_residual(
                    device,
                    h,
                    layer.attn_post_norm.as_deref(),
                    self.arch.rms_norm_eps,
                    scratch,
                )?;
            }
            LayerAttention::Mamba2(mamba) => {
                self.frontier.forward_mamba2_decode(
                    device,
                    scratch.frontier_req_id,
                    layer_idx,
                    mamba,
                    &scratch.norm_x,
                    &mut scratch.o_buf,
                )?;
                add_attn_residual(
                    device,
                    h,
                    layer.attn_post_norm.as_deref(),
                    self.arch.rms_norm_eps,
                    scratch,
                )?;
            }
        }
        Ok(())
    }

    fn forward_layer_mlp_substep(
        &self,
        layer: &CausalLayer,
        cfg: StandardLayerCfg,
        scratch: &mut DecodeScratch,
    ) -> Result<(), InferError> {
        let device = &self.device;
        let h = self.arch.hidden_size;
        device.rmsnorm_f32(
            &scratch.x,
            &layer.post_attn_norm,
            self.arch.rms_norm_eps,
            &mut scratch.norm_x,
        )?;
        let mlp_out_in_moe_acc = match &layer.mlp {
            MlpBlock::Dense(dense) => {
                forward_dense_mlp_vec_ext(
                    device,
                    h,
                    dense,
                    cfg.is_geglu,
                    cfg.swiglu_limit,
                    self.arch.is_gpt_oss,
                    scratch,
                )?;
                false
            }
            MlpBlock::SparseMoe(moe) => {
                forward_sparse_moe_vec(
                    device,
                    h,
                    moe,
                    self.nvme_pager.as_deref(),
                    MoeStepCfg {
                        is_geglu: cfg.is_geglu,
                        swiglu_limit: cfg.swiglu_limit,
                        routing_kind: cfg.routing_kind,
                        routed_scale: cfg.routed_scale,
                        is_gpt_oss: self.arch.is_gpt_oss,
                    },
                    scratch,
                )?;
                true
            }
            MlpBlock::FusedSparseMoe(moe) => {
                forward_fused_sparse_moe_vec(
                    device,
                    h,
                    moe,
                    self.nvme_pager.as_deref(),
                    MoeStepCfg {
                        is_geglu: cfg.is_geglu,
                        swiglu_limit: cfg.swiglu_limit,
                        routing_kind: cfg.routing_kind,
                        routed_scale: cfg.routed_scale,
                        is_gpt_oss: self.arch.is_gpt_oss,
                    },
                    scratch,
                )?;
                true
            }
            MlpBlock::Gemma4ParallelMoe(moe) => {
                forward_gemma4_parallel_moe_vec(
                    device,
                    h,
                    moe,
                    self.arch.rms_norm_eps,
                    cfg.is_geglu,
                    cfg.swiglu_limit,
                    scratch,
                )?;
                true
            }
        };
        let mlp_vec = if mlp_out_in_moe_acc {
            &scratch.moe_acc
        } else {
            &scratch.down
        };
        if let Some(mpn) = &layer.mlp_post_norm {
            device.rmsnorm_f32(mlp_vec, mpn, self.arch.rms_norm_eps, &mut scratch.norm_x)?;
            for i in 0..h {
                scratch.x[i] += scratch.norm_x[i];
            }
        } else {
            for (dst, &mv) in scratch.x.iter_mut().zip(mlp_vec.iter()) {
                *dst += mv;
            }
        }
        Ok(())
    }

    fn forward_step_qwen4(
        &self,
        input: StepInput<'_>,
        pos: usize,
        compute_final_norm: bool,
        kv: &mut SequenceKvState,
        gdn_states: &mut [GdnLayerState],
        scratch: &mut DecodeScratch,
    ) -> Result<(), InferError> {
        let Some(q4) = &self.qwen4 else {
            return Err(InferError::InvalidRequest(
                "forward_step_qwen4 called without qwen4 model state".to_owned(),
            ));
        };
        let device = &self.device;
        let h = self.arch.hidden_size;
        let hc = q4.hc_count;
        let is_geglu = is_geglu_act(&self.arch.hidden_act);
        let swiglu_limit = self.arch.swiglu_limit;
        let attn_softcap = self.arch.attn_logit_softcapping.filter(|&c| c > 0.0);
        let routing_kind = if self.arch.router_score_func_sigmoid
            && self.arch.moe_routing_kind == MoeRoutingKind::SoftmaxTopK
        {
            MoeRoutingKind::SigmoidBiasNoauxTc
        } else {
            self.arch.moe_routing_kind
        };
        let routed_scale = self.arch.routed_scaling_factor;

        if scratch.qwen4_ple_states.len() != q4.ple_layers.len() {
            scratch.qwen4_ple_states = q4.ple_layers.iter().map(Qwen4PleState::new).collect();
        }

        let emb = match input {
            StepInput::Token(token_id) => {
                let tid = (token_id as usize).min(self.arch.vocab_size.saturating_sub(1));
                &self.embed_tokens[tid * h..(tid + 1) * h]
            }
            StepInput::Embed(embed) => {
                if embed.len() != h {
                    return Err(InferError::InvalidRequest(format!(
                        "forward_embed len {} != hidden_size {h}",
                        embed.len()
                    )));
                }
                embed
            }
        };
        let cold_step_start = self.nvme_pager.as_ref().map(|_| Instant::now());
        let cold_ops_before = self.snapshot_paged_pool_ops();
        for s in 0..hc {
            scratch.hc_streams[s * h..(s + 1) * h].copy_from_slice(emb);
        }

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            if let StepInput::Token(token_id) = input
                && let Some((ple_pos, ple_layer)) = q4
                    .ple_layers
                    .iter()
                    .enumerate()
                    .find(|(_, p)| p.layer_idx == layer_idx)
            {
                ple_layer.apply_step(
                    device,
                    token_id,
                    self.arch.rms_norm_eps,
                    &mut scratch.qwen4_ple_states[ple_pos],
                    &mut scratch.hc_streams,
                )?;
            }

            let attn_hc = &q4.attn_hcs[layer_idx];
            attn_hc.read_streams(
                device,
                &scratch.hc_streams,
                self.arch.rms_norm_eps,
                HcReadBuffers {
                    normed: &mut scratch.hc_normed,
                    low: &mut scratch.hc_low,
                    mix: &mut scratch.hc_mix,
                    mixed_out: &mut scratch.norm_x,
                    inject_out: Some(&mut scratch.hc_inject),
                },
            )?;

            match &layer.attn {
                LayerAttention::FullAttn(attn) => {
                    self.forward_full_attn_step(
                        attn,
                        layer_idx,
                        pos,
                        attn_softcap,
                        kv,
                        scratch,
                    )?;
                    attn_hc.inject_into_streams(
                        &scratch.o_buf,
                        &scratch.hc_inject,
                        &mut scratch.hc_streams,
                    );
                }
                LayerAttention::LinearGdn(gdn) => {
                    let gdn_state = gdn_states.get_mut(gdn.slot).ok_or_else(|| {
                        InferError::InvalidRequest("GDN layer state slot out of bounds".to_owned())
                    })?;
                    scratch.x.fill(0.0);
                    run_gdn_step(
                        device,
                        gdn,
                        gdn_state,
                        self.arch.rms_norm_eps,
                        self.arch.gdn_output_gate_sigmoid,
                        self.arch.gdn_v_heads_tiled,
                        scratch,
                    )?;
                    attn_hc.inject_into_streams(
                        &scratch.x,
                        &scratch.hc_inject,
                        &mut scratch.hc_streams,
                    );
                }
                LayerAttention::Mla(mla) => {
                    self.frontier.forward_mla_decode(
                        device,
                        scratch.frontier_req_id,
                        layer_idx,
                        mla,
                        &scratch.norm_x,
                        &mut scratch.o_buf,
                    )?;
                    attn_hc.inject_into_streams(
                        &scratch.o_buf,
                        &scratch.hc_inject,
                        &mut scratch.hc_streams,
                    );
                }
                LayerAttention::Mamba2(mamba) => {
                    self.frontier.forward_mamba2_decode(
                        device,
                        scratch.frontier_req_id,
                        layer_idx,
                        mamba,
                        &scratch.norm_x,
                        &mut scratch.o_buf,
                    )?;
                    attn_hc.inject_into_streams(
                        &scratch.o_buf,
                        &scratch.hc_inject,
                        &mut scratch.hc_streams,
                    );
                }
            }

            if layer.skip_mlp {
                continue;
            }

            let mlp_hc = &q4.mlp_hcs[layer_idx];
            mlp_hc.read_streams(
                device,
                &scratch.hc_streams,
                self.arch.rms_norm_eps,
                HcReadBuffers {
                    normed: &mut scratch.hc_normed,
                    low: &mut scratch.hc_low,
                    mix: &mut scratch.hc_mix,
                    mixed_out: &mut scratch.norm_x,
                    inject_out: Some(&mut scratch.hc_inject),
                },
            )?;
            let mlp_out_in_moe_acc = match &layer.mlp {
                MlpBlock::Dense(dense) => {
                    forward_dense_mlp_vec_ext(
                        device,
                        h,
                        dense,
                        is_geglu,
                        swiglu_limit,
                        self.arch.is_gpt_oss,
                        scratch,
                    )?;
                    false
                }
                MlpBlock::SparseMoe(moe) => {
                    forward_sparse_moe_vec(
                        device,
                        h,
                        moe,
                        self.nvme_pager.as_deref(),
                        MoeStepCfg {
                            is_geglu,
                            swiglu_limit,
                            routing_kind,
                            routed_scale,
                            is_gpt_oss: self.arch.is_gpt_oss,
                        },
                        scratch,
                    )?;
                    true
                }
                MlpBlock::FusedSparseMoe(moe) => {
                    forward_fused_sparse_moe_vec(
                        device,
                        h,
                        moe,
                        self.nvme_pager.as_deref(),
                        MoeStepCfg {
                            is_geglu,
                            swiglu_limit,
                            routing_kind,
                            routed_scale,
                            is_gpt_oss: self.arch.is_gpt_oss,
                        },
                        scratch,
                    )?;
                    true
                }
                MlpBlock::Gemma4ParallelMoe(moe) => {
                    forward_gemma4_parallel_moe_vec(
                        device,
                        h,
                        moe,
                        self.arch.rms_norm_eps,
                        is_geglu,
                        swiglu_limit,
                        scratch,
                    )?;
                    true
                }
            };
            let block_out = if mlp_out_in_moe_acc {
                &scratch.moe_acc
            } else {
                &scratch.down
            };
            mlp_hc.inject_into_streams(block_out, &scratch.hc_inject, &mut scratch.hc_streams);
        }

        if let Some(t0) = cold_step_start {
            self.calibrate_paged_step_telemetry(
                cold_ops_before,
                t0.elapsed().as_secs_f64() * 1_000.0,
            );
        }
        if compute_final_norm {
            q4.final_mixer.read_streams(
                device,
                &scratch.hc_streams,
                self.arch.rms_norm_eps,
                HcReadBuffers {
                    normed: &mut scratch.hc_normed,
                    low: &mut scratch.hc_low,
                    mix: &mut scratch.hc_mix,
                    mixed_out: &mut scratch.norm_x,
                    inject_out: None,
                },
            )?;
        }
        Ok(())
    }

    pub(super) fn forward_full_attn_step(
        &self,
        attn: &FullAttnLayer,
        layer_idx: usize,
        pos: usize,
        attn_softcap: Option<f32>,
        kv: &mut SequenceKvState,
        scratch: &mut DecodeScratch,
    ) -> Result<(), InferError> {
        let device = &self.device;
        let q_heads = self.arch.num_attention_heads;
        let l_kv_heads = attn.num_kv_heads;
        let l_heads_per_kv = (q_heads / l_kv_heads.max(1)).max(1);
        let head_dim = attn.head_dim;
        let q_dim = q_heads * head_dim;
        let kv_dim = l_kv_heads * head_dim;
        let scale = if self.arch.is_gemma4 {
            1.0
        } else {
            1.0 / (head_dim as f32).sqrt()
        };

        if attn.attn_output_gate {
            let q_out = q_dim * 2;
            attn.q_proj
                .forward_vec(device, &scratch.norm_x, &mut scratch.q_raw[..q_out])?;
            split_q_and_gate(
                &scratch.q_raw[..q_out],
                q_heads,
                head_dim,
                &mut scratch.q[..q_dim],
                &mut scratch.attn_gate[..q_dim],
            );
        } else {
            attn.q_proj
                .forward_vec(device, &scratch.norm_x, &mut scratch.q[..q_dim])?;
        }

        if let Some(qn) = &attn.q_norm {
            apply_qk_norm_inplace(
                device,
                &mut scratch.q[..q_dim],
                qn,
                q_heads,
                head_dim,
                self.arch.rms_norm_eps,
                &mut scratch.head_tmp[..head_dim],
            )?;
        }

        let rope_spec = RopeLayerSpec {
            head_dim,
            rotary_dim: attn.rotary_dim,
            theta: attn.rope_theta,
            scale: attn.rope_scale,
            is_sliding: attn.is_sliding,
        };
        let mrope_spec = scratch
            .mrope_coords
            .zip(self.arch.vision.as_ref().and_then(|v| v.mrope_section));
        if !attn.is_nope {
            if let Some((coords, sections)) = mrope_spec {
                let pos3d = crate::runtime::vision::PositionIds3D::from_3d(
                    &[coords[0]],
                    &[coords[1]],
                    &[coords[2]],
                )?;
                pos3d.apply_mrope_f32(
                    q_heads,
                    head_dim,
                    sections,
                    attn.rope_theta,
                    &mut scratch.q[..q_dim],
                )?;
            } else {
                apply_layer_rope_if_enabled(
                    device,
                    &self.arch,
                    q_heads,
                    pos,
                    rope_spec,
                    attn.is_nope,
                    &mut scratch.q[..q_dim],
                )?;
            }
        }
        if self.arch.attn_temperature_tuning
            && (attn.is_nope || self.arch.no_rope_layers.is_empty())
        {
            let temp_scale = compute_irope_temperature_scale(
                pos,
                self.arch.attn_scale_floor,
                self.arch.attn_scale,
            );
            if (temp_scale - 1.0).abs() > 1e-6 {
                for v in &mut scratch.q[..q_dim] {
                    *v *= temp_scale;
                }
            }
        }

        let kv_layer_idx = if let Some(src) = attn.kv_source_layer {
            src
        } else {
            let k_proj = attn.k_proj.as_ref().ok_or_else(|| {
                InferError::InvalidArtifact(format!("layer {layer_idx} missing k_proj"))
            })?;
            k_proj.forward_vec(device, &scratch.norm_x, &mut scratch.k[..kv_dim])?;
            if let Some(vp) = &attn.v_proj {
                vp.forward_vec(device, &scratch.norm_x, &mut scratch.v[..kv_dim])?;
            } else {
                scratch.v[..kv_dim].copy_from_slice(&scratch.k[..kv_dim]);
            }
            if let Some(kn) = &attn.k_norm {
                apply_qk_norm_inplace(
                    device,
                    &mut scratch.k[..kv_dim],
                    kn,
                    l_kv_heads,
                    head_dim,
                    self.arch.rms_norm_eps,
                    &mut scratch.head_tmp[..head_dim],
                )?;
            }
            if self.arch.is_gemma4 {
                for head in 0..l_kv_heads {
                    let s = head * head_dim;
                    rmsnorm_weightless_inplace(
                        &mut scratch.v[s..s + head_dim],
                        self.arch.rms_norm_eps,
                    );
                }
            }
            if !attn.is_nope {
                if let Some((coords, sections)) = mrope_spec {
                    let pos3d = crate::runtime::vision::PositionIds3D::from_3d(
                        &[coords[0]],
                        &[coords[1]],
                        &[coords[2]],
                    )?;
                    pos3d.apply_mrope_f32(
                        l_kv_heads,
                        head_dim,
                        sections,
                        attn.rope_theta,
                        &mut scratch.k[..kv_dim],
                    )?;
                } else {
                    apply_layer_rope_if_enabled(
                        device,
                        &self.arch,
                        l_kv_heads,
                        pos,
                        rope_spec,
                        attn.is_nope,
                        &mut scratch.k[..kv_dim],
                    )?;
                }
            }
            kv.layers[layer_idx].append(&scratch.k[..kv_dim], &scratch.v[..kv_dim])?;
            layer_idx
        };

        let layer_kv = &kv.layers[kv_layer_idx];
        let seq_len = layer_kv.seq_len;
        let start_t = layer_kv.window_start();
        let qsa_active = if let Some(indexer) = attn.qsa_indexer.as_deref() {
            Some(self.frontier.qsa_append_and_select(
                device,
                QsaSelectArgs {
                    req_id: scratch.frontier_req_id,
                    layer_idx,
                    indexer,
                    norm_x: &scratch.norm_x,
                    kv_seq_len: seq_len,
                    start_t,
                    eps: self.arch.rms_norm_eps,
                },
            )?)
        } else {
            None
        };
        attend_full_attn_row(
            &scratch.q[..q_dim],
            layer_kv,
            FullAttnRowParams {
                q_heads,
                kv_heads: l_kv_heads,
                head_dim,
                scale,
                attn_softcap,
                attn_sinks: attn.attn_sinks.as_deref(),
                start_t,
                valid_len: seq_len,
                active_indices: qsa_active.as_deref(),
            },
            &mut scratch.attn_out[..q_dim],
        );
        let _ = l_heads_per_kv;

        if attn.attn_output_gate {
            for (o, &g) in scratch.attn_out[..q_dim]
                .iter_mut()
                .zip(scratch.attn_gate[..q_dim].iter())
            {
                *o *= safe_sigmoid(g);
            }
        }
        attn.o_proj
            .forward_vec(device, &scratch.attn_out[..q_dim], &mut scratch.o_buf)?;
        Ok(())
    }

    pub(super) fn project_vocab_logits(
        &self,
        norm_x: &[f32],
        out: &mut [f32],
    ) -> Result<(), InferError> {
        let h = self.arch.hidden_size;
        if let Some(head) = &self.lm_head {
            head.forward_vec(&self.device, norm_x, out)?;
        } else if let Some(res_embed) = &self.embed_resident {
            self.device
                .gemv_f32_resident(self.arch.vocab_size, h, norm_x, res_embed, out)?;
        } else {
            self.device.gemm_f32(
                prism_hal::GemmShape {
                    m: 1,
                    n: self.arch.vocab_size,
                    k: h,
                    trans_b: true,
                },
                norm_x,
                &self.embed_tokens,
                out,
            )?;
        }
        if let Some(cap) = self.arch.final_logit_softcapping
            && cap > 0.0
        {
            for lv in out.iter_mut() {
                *lv = cap * (*lv / cap).tanh();
            }
        }
        Ok(())
    }
}

fn forward_dense_mlp_vec(
    device: &HalDevice,
    h: usize,
    dense: &DenseMlp,
    is_geglu: bool,
    swiglu_limit: Option<f32>,
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    if !is_geglu
        && swiglu_limit.is_none_or(|l| !l.is_finite() || l <= 0.0)
        && let (
            LinearStorage::W8Hadamard {
                mat: g_mat,
                resident_w: Some(gw),
                resident_s: Some(gs),
            },
            LinearStorage::W8Hadamard {
                resident_w: Some(uw),
                resident_s: Some(us),
                ..
            },
            LinearStorage::W8Hadamard {
                mat: d_mat,
                resident_w: Some(dw),
                resident_s: Some(ds),
            },
        ) = (
            &dense.gate_proj.storage,
            &dense.up_proj.storage,
            &dense.down_proj.storage,
        )
        && dense.gate_proj.bias.is_none()
        && dense.up_proj.bias.is_none()
        && dense.down_proj.bias.is_none()
    {
        let mut x_rot = scratch.norm_x.clone();
        if g_mat.wht_block_size > 1 {
            device.wht_block_f32(g_mat.wht_block_size, &mut x_rot)?;
        }
        let fused = FusedSwiGluW8 {
            hidden_dim: h,
            inter_dim: g_mat.out_dim,
            group_size: g_mat.group_size,
            wht_block_size: d_mat.wht_block_size,
            gate_w: gw,
            gate_s: gs,
            up_w: uw,
            up_s: us,
            down_w: dw,
            down_s: ds,
        };
        return Ok(device.swiglu_w8a32_fused(&fused, &x_rot, &mut scratch.down)?);
    }

    let inter = dense.gate_proj.out_dim();
    dense
        .gate_proj
        .forward_vec(device, &scratch.norm_x, &mut scratch.gate[..inter])?;
    dense
        .up_proj
        .forward_vec(device, &scratch.norm_x, &mut scratch.up[..inter])?;
    apply_mlp_act_mul_clamped(
        device,
        is_geglu,
        swiglu_limit,
        &scratch.gate[..inter],
        &scratch.up[..inter],
        &mut scratch.act[..inter],
    )?;
    dense
        .down_proj
        .forward_vec(device, &scratch.act[..inter], &mut scratch.down)?;
    Ok(())
}

#[derive(Clone, Copy)]
struct FusedActCfg {
    is_geglu: bool,
    swiglu_limit: Option<f32>,
    is_gpt_oss: bool,
}

struct FusedExpertBufs<'a> {
    gate_up: &'a mut [f32],
    act: &'a mut [f32],
    down: &'a mut [f32],
}

fn forward_fused_expert_vec(
    device: &HalDevice,
    input: &[f32],
    expert: &FusedExpertMlp,
    cfg: FusedActCfg,
    bufs: FusedExpertBufs<'_>,
) -> Result<(), InferError> {
    let gu_dim = expert.gate_up_proj.out_dim();
    let inter = gu_dim / 2;
    expert
        .gate_up_proj
        .forward_vec(device, input, &mut bufs.gate_up[..gu_dim])?;
    if cfg.is_gpt_oss {
        apply_mlp_act_mul_gpt_oss(
            cfg.swiglu_limit.unwrap_or(7.0),
            &bufs.gate_up[..inter],
            &bufs.gate_up[inter..gu_dim],
            &mut bufs.act[..inter],
        );
    } else {
        apply_mlp_act_mul_clamped(
            device,
            cfg.is_geglu,
            cfg.swiglu_limit,
            &bufs.gate_up[..inter],
            &bufs.gate_up[inter..gu_dim],
            &mut bufs.act[..inter],
        )?;
    }
    expert
        .down_proj
        .forward_vec(device, &bufs.act[..inter], bufs.down)?;
    Ok(())
}

struct SparseMoeSelectArgs<'a> {
    routing_kind: MoeRoutingKind,
    e_score_correction_bias: Option<&'a [f32]>,
    top_k: usize,
    norm_topk_prob: bool,
    routed_scale: f32,
}

fn select_sparse_moe_experts(
    device: &HalDevice,
    args: SparseMoeSelectArgs<'_>,
    logits: &[f32],
    probs: &mut [f32],
) -> Result<Vec<(usize, f32)>, InferError> {
    let n_exp = logits.len();
    match args.routing_kind {
        MoeRoutingKind::SoftmaxTopK => {
            if let Some(bias) = args.e_score_correction_bias {
                let mut biased = Vec::with_capacity(n_exp);
                for (i, &l) in logits.iter().enumerate() {
                    biased.push(l + bias.get(i).copied().unwrap_or(0.0));
                }
                device.softmax_f32(&biased, probs)?;
            } else {
                device.softmax_f32(logits, probs)?;
            }
        }
        MoeRoutingKind::SigmoidBiasNoauxTc => {
            for (dst, &logit) in probs.iter_mut().zip(logits.iter()) {
                *dst = safe_sigmoid(logit);
            }
        }
        MoeRoutingKind::SqrtSoftplus => {
            for (dst, &logit) in probs.iter_mut().zip(logits.iter()) {
                *dst = safe_softplus(logit).max(0.0).sqrt();
            }
        }
    }

    let mut ranked: Vec<(usize, f32)> = probs
        .iter()
        .enumerate()
        .map(|(idx, &score)| {
            let sel = match args.routing_kind {
                MoeRoutingKind::SoftmaxTopK => score,
                MoeRoutingKind::SigmoidBiasNoauxTc | MoeRoutingKind::SqrtSoftplus => {
                    score
                        + args
                            .e_score_correction_bias
                            .and_then(|b| b.get(idx))
                            .copied()
                            .unwrap_or(0.0)
                }
            };
            (idx, sel)
        })
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(args.top_k);

    let w_sum: f32 = if args.norm_topk_prob {
        ranked.iter().map(|&(idx, _)| probs[idx]).sum::<f32>().max(1e-8)
    } else {
        1.0
    };
    let eff_scale = if args.routed_scale.is_finite() && args.routed_scale > 0.0 {
        args.routed_scale
    } else {
        1.0
    };
    Ok(ranked
        .into_iter()
        .map(|(idx, _)| (idx, (probs[idx] / w_sum) * eff_scale))
        .collect())
}

fn forward_dense_mlp_vec_ext(
    device: &HalDevice,
    h: usize,
    dense: &DenseMlp,
    is_geglu: bool,
    swiglu_limit: Option<f32>,
    is_gpt_oss: bool,
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    if is_gpt_oss {
        let inter = dense.gate_proj.out_dim();
        dense
            .gate_proj
            .forward_vec(device, &scratch.norm_x, &mut scratch.gate[..inter])?;
        dense
            .up_proj
            .forward_vec(device, &scratch.norm_x, &mut scratch.up[..inter])?;
        apply_mlp_act_mul_gpt_oss(
            swiglu_limit.unwrap_or(7.0),
            &scratch.gate[..inter],
            &scratch.up[..inter],
            &mut scratch.act[..inter],
        );
        dense
            .down_proj
            .forward_vec(device, &scratch.act[..inter], &mut scratch.down)?;
        return Ok(());
    }
    forward_dense_mlp_vec(device, h, dense, is_geglu, swiglu_limit, scratch)
}

#[derive(Clone, Copy)]
struct MoeStepCfg {
    is_geglu: bool,
    swiglu_limit: Option<f32>,
    routing_kind: MoeRoutingKind,
    routed_scale: f32,
    is_gpt_oss: bool,
}

fn add_opt_bias(y: &mut [f32], bias: Option<&[f32]>) {
    if let Some(b) = bias {
        for (yv, &bv) in y.iter_mut().zip(b.iter()) {
            *yv += bv;
        }
    }
}

static PREFETCH_LOCK_SKIPS: AtomicU64 = AtomicU64::new(0);

fn prefetch_next_layer_experts(pager: Option<&NvmeExpertPager>, current_layer_idx: usize) {
    let Some(pager) = pager else {
        return;
    };
    if pager.mmap_fallback.is_some() {
        return;
    }
    match pager.pool.try_lock() {
        Ok(mut pool) => {
            if let Some(next_moe_layer) = pool.next_moe_layer_after(current_layer_idx) {
                let _ = pool.prefetch_gguf_layer_hot_experts(next_moe_layer);
            }
        }
        Err(TryLockError::WouldBlock) => {
            let skips = PREFETCH_LOCK_SKIPS.fetch_add(1, Ordering::Relaxed) + 1;
            tracing::debug!(
                current_layer_idx,
                prefetch_lock_skips = skips,
                "skipped GGUF expert prefetch due to pool lock contention"
            );
        }
        Err(TryLockError::Poisoned(_)) => {
            tracing::warn!(
                current_layer_idx,
                "skipped GGUF expert prefetch because expert pool mutex is poisoned"
            );
        }
    }
}

fn forward_cached_gguf_split_expert_vec(
    device: &HalDevice,
    lane: ColdExpertDispatchLane,
    expert: &CachedGgufExpert,
    cfg: MoeStepCfg,
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    let inter = expert.gate_out_dim;
    let up_kind = expert.up_kind.ok_or_else(|| {
        InferError::InvalidArtifact("split GGUF expert missing up projection kind".to_owned())
    })?;
    forward_ggml_proj_on_lane(
        device,
        lane,
        GgmlProjArgs {
            kind: expert.gate_kind,
            out_dim: expert.gate_out_dim,
            in_dim: expert.gate_in_dim,
            raw_weights: expert.gate_slice(),
        },
        &scratch.norm_x,
        &mut scratch.gate[..inter],
    )?;
    add_opt_bias(&mut scratch.gate[..inter], expert.gate_bias.as_deref());

    forward_ggml_proj_on_lane(
        device,
        lane,
        GgmlProjArgs {
            kind: up_kind,
            out_dim: expert.up_out_dim,
            in_dim: expert.up_in_dim,
            raw_weights: expert.up_slice(),
        },
        &scratch.norm_x,
        &mut scratch.up[..inter],
    )?;
    add_opt_bias(&mut scratch.up[..inter], expert.up_bias.as_deref());

    if cfg.is_gpt_oss {
        apply_mlp_act_mul_gpt_oss(
            cfg.swiglu_limit.unwrap_or(7.0),
            &scratch.gate[..inter],
            &scratch.up[..inter],
            &mut scratch.act[..inter],
        );
    } else {
        apply_mlp_act_mul_clamped(
            device,
            cfg.is_geglu,
            cfg.swiglu_limit,
            &scratch.gate[..inter],
            &scratch.up[..inter],
            &mut scratch.act[..inter],
        )?;
    }

    forward_ggml_proj_on_lane(
        device,
        lane,
        GgmlProjArgs {
            kind: expert.down_kind,
            out_dim: expert.down_out_dim,
            in_dim: expert.down_in_dim,
            raw_weights: expert.down_slice(),
        },
        &scratch.act[..inter],
        &mut scratch.down[..expert.down_out_dim],
    )?;
    add_opt_bias(
        &mut scratch.down[..expert.down_out_dim],
        expert.down_bias.as_deref(),
    );
    Ok(())
}

fn forward_cached_gguf_fused_expert_vec(
    device: &HalDevice,
    lane: ColdExpertDispatchLane,
    expert: &CachedGgufExpert,
    cfg: MoeStepCfg,
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    let gu_dim = expert.gate_out_dim;
    let inter = gu_dim / 2;
    forward_ggml_proj_on_lane(
        device,
        lane,
        GgmlProjArgs {
            kind: expert.gate_kind,
            out_dim: gu_dim,
            in_dim: expert.gate_in_dim,
            raw_weights: expert.gate_slice(),
        },
        &scratch.norm_x,
        &mut scratch.gate_up[..gu_dim],
    )?;
    add_opt_bias(&mut scratch.gate_up[..gu_dim], expert.gate_bias.as_deref());

    if cfg.is_gpt_oss {
        apply_mlp_act_mul_gpt_oss(
            cfg.swiglu_limit.unwrap_or(7.0),
            &scratch.gate_up[..inter],
            &scratch.gate_up[inter..gu_dim],
            &mut scratch.act[..inter],
        );
    } else {
        apply_mlp_act_mul_clamped(
            device,
            cfg.is_geglu,
            cfg.swiglu_limit,
            &scratch.gate_up[..inter],
            &scratch.gate_up[inter..gu_dim],
            &mut scratch.act[..inter],
        )?;
    }

    forward_ggml_proj_on_lane(
        device,
        lane,
        GgmlProjArgs {
            kind: expert.down_kind,
            out_dim: expert.down_out_dim,
            in_dim: expert.down_in_dim,
            raw_weights: expert.down_slice(),
        },
        &scratch.act[..inter],
        &mut scratch.down[..expert.down_out_dim],
    )?;
    add_opt_bias(
        &mut scratch.down[..expert.down_out_dim],
        expert.down_bias.as_deref(),
    );
    Ok(())
}

fn forward_sparse_moe_vec(
    device: &HalDevice,
    h: usize,
    moe: &SparseMoeMlp,
    nvme_pager: Option<&NvmeExpertPager>,
    cfg: MoeStepCfg,
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    let n_exp = moe
        .nvme_paged
        .as_ref()
        .map_or(moe.experts.len(), |p| p.num_experts);
    moe.router
        .forward_vec(device, &scratch.norm_x, &mut scratch.router_logits[..n_exp])?;
    let selected = select_sparse_moe_experts(
        device,
        SparseMoeSelectArgs {
            routing_kind: cfg.routing_kind,
            e_score_correction_bias: moe.e_score_correction_bias.as_deref(),
            top_k: moe.top_k,
            norm_topk_prob: moe.norm_topk_prob,
            routed_scale: cfg.routed_scale,
        },
        &scratch.router_logits[..n_exp],
        &mut scratch.router_probs[..n_exp],
    )?;
    scratch.moe_acc.fill(0.0);
    if let Some(paged) = &moe.nvme_paged {
        let resolved = resolve_paged_experts_with_lane(nvme_pager, paged.layer_idx, &selected)?;
        prefetch_next_layer_experts(nvme_pager, usize::from(paged.layer_idx));
        for ((_, weight), expert) in selected.into_iter().zip(resolved.experts.iter()) {
            forward_cached_gguf_split_expert_vec(device, resolved.cold_lane, expert, cfg, scratch)?;
            for i in 0..h {
                scratch.moe_acc[i] += weight * scratch.down[i];
            }
        }
    } else {
        for (exp_idx, weight) in selected {
            forward_dense_mlp_vec_ext(
                device,
                h,
                &moe.experts[exp_idx],
                cfg.is_geglu,
                cfg.swiglu_limit,
                cfg.is_gpt_oss,
                scratch,
            )?;
            for i in 0..h {
                scratch.moe_acc[i] += weight * scratch.down[i];
            }
        }
    }
    if let Some(shared) = &moe.shared_expert {
        let gate_scale = if let Some(sg) = &moe.shared_expert_gate {
            let mut g_out = [0.0f32; 1];
            sg.forward_vec(device, &scratch.norm_x, &mut g_out)?;
            safe_sigmoid(g_out[0])
        } else {
            1.0
        };
        forward_dense_mlp_vec_ext(
            device,
            h,
            shared,
            cfg.is_geglu,
            cfg.swiglu_limit,
            cfg.is_gpt_oss,
            scratch,
        )?;
        for i in 0..h {
            scratch.moe_acc[i] += gate_scale * scratch.down[i];
        }
    }
    Ok(())
}

fn forward_fused_sparse_moe_vec(
    device: &HalDevice,
    h: usize,
    moe: &FusedSparseMoeMlp,
    nvme_pager: Option<&NvmeExpertPager>,
    cfg: MoeStepCfg,
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    let n_exp = moe
        .nvme_paged
        .as_ref()
        .map_or(moe.experts.len(), |p| p.num_experts);
    moe.router
        .forward_vec(device, &scratch.norm_x, &mut scratch.router_logits[..n_exp])?;
    let selected = select_sparse_moe_experts(
        device,
        SparseMoeSelectArgs {
            routing_kind: cfg.routing_kind,
            e_score_correction_bias: moe.e_score_correction_bias.as_deref(),
            top_k: moe.top_k,
            norm_topk_prob: moe.norm_topk_prob,
            routed_scale: cfg.routed_scale,
        },
        &scratch.router_logits[..n_exp],
        &mut scratch.router_probs[..n_exp],
    )?;
    scratch.moe_acc.fill(0.0);
    if let Some(paged) = &moe.nvme_paged {
        let resolved = resolve_paged_experts_with_lane(nvme_pager, paged.layer_idx, &selected)?;
        prefetch_next_layer_experts(nvme_pager, usize::from(paged.layer_idx));
        for ((_, weight), expert) in selected.into_iter().zip(resolved.experts.iter()) {
            forward_cached_gguf_fused_expert_vec(device, resolved.cold_lane, expert, cfg, scratch)?;
            for i in 0..h {
                scratch.moe_acc[i] += weight * scratch.down[i];
            }
        }
    } else {
        for (exp_idx, weight) in selected {
            forward_fused_expert_vec(
                device,
                &scratch.norm_x,
                &moe.experts[exp_idx],
                FusedActCfg {
                    is_geglu: cfg.is_geglu,
                    swiglu_limit: cfg.swiglu_limit,
                    is_gpt_oss: cfg.is_gpt_oss,
                },
                FusedExpertBufs {
                    gate_up: &mut scratch.gate_up,
                    act: &mut scratch.act,
                    down: &mut scratch.down,
                },
            )?;
            for i in 0..h {
                scratch.moe_acc[i] += weight * scratch.down[i];
            }
        }
    }
    if let Some(shared) = &moe.shared_expert {
        let gate_scale = if let Some(sg) = &moe.shared_expert_gate {
            let mut g_out = [0.0f32; 1];
            sg.forward_vec(device, &scratch.norm_x, &mut g_out)?;
            safe_sigmoid(g_out[0])
        } else {
            1.0
        };
        forward_dense_mlp_vec_ext(
            device,
            h,
            shared,
            cfg.is_geglu,
            cfg.swiglu_limit,
            cfg.is_gpt_oss,
            scratch,
        )?;
        for i in 0..h {
            scratch.moe_acc[i] += gate_scale * scratch.down[i];
        }
    }
    Ok(())
}

fn forward_gemma4_parallel_moe_vec(
    device: &HalDevice,
    h: usize,
    moe: &Gemma4ParallelMoeMlp,
    eps: f32,
    is_geglu: bool,
    swiglu_limit: Option<f32>,
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    // Branch 1: dense MLP on `scratch.norm_x` (pre_feedforward_layernorm(residual)) -> post_ff_norm_1
    forward_dense_mlp_vec(device, h, &moe.dense, is_geglu, swiglu_limit, scratch)?;
    let mut h1 = vec![0.0f32; h];
    device.rmsnorm_f32(&scratch.down, &moe.post_ff_norm_1, eps, &mut h1)?;

    // Branch 2: router on weightless-normed residual * scale * H^-0.5
    let mut r_in = scratch.x.clone();
    rmsnorm_weightless_inplace(&mut r_in, eps);
    let inv_sqrt_h = 1.0 / (h as f32).sqrt();
    for (rv, &rs) in r_in.iter_mut().zip(moe.router_scale.iter()) {
        *rv *= rs * inv_sqrt_h;
    }
    let n_exp = moe.experts.len();
    moe.router_proj
        .forward_vec(device, &r_in, &mut scratch.router_logits[..n_exp])?;
    device.softmax_f32(
        &scratch.router_logits[..n_exp],
        &mut scratch.router_probs[..n_exp],
    )?;
    let mut ranked: Vec<(usize, f32)> = scratch.router_probs[..n_exp]
        .iter()
        .copied()
        .enumerate()
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked.truncate(moe.top_k);
    let w_sum: f32 = ranked.iter().map(|(_, w)| *w).sum::<f32>().max(1e-8);

    let mut exp_in = vec![0.0f32; h];
    device.rmsnorm_f32(&scratch.x, &moe.pre_ff_norm_2, eps, &mut exp_in)?;
    let mut h2_raw = vec![0.0f32; h];
    for (exp_idx, raw_w) in ranked {
        let weight = (raw_w / w_sum) * moe.per_expert_scale[exp_idx];
        forward_fused_expert_vec(
            device,
            &exp_in,
            &moe.experts[exp_idx],
            FusedActCfg {
                is_geglu,
                swiglu_limit,
                is_gpt_oss: false,
            },
            FusedExpertBufs {
                gate_up: &mut scratch.gate_up,
                act: &mut scratch.act,
                down: &mut scratch.down,
            },
        )?;
        for (dst, &dv) in h2_raw.iter_mut().zip(scratch.down.iter()) {
            *dst += weight * dv;
        }
    }
    let mut h2 = vec![0.0f32; h];
    device.rmsnorm_f32(&h2_raw, &moe.post_ff_norm_2, eps, &mut h2)?;
    for i in 0..h {
        scratch.moe_acc[i] = h1[i] + h2[i];
    }
    Ok(())
}

fn rmsnorm_weightless_inplace(v: &mut [f32], eps: f32) {
    let mut ss = 0.0f32;
    for &x in v.iter() {
        ss += x * x;
    }
    let inv = 1.0 / (ss / (v.len().max(1) as f32) + eps).sqrt();
    for x in v.iter_mut() {
        *x *= inv;
    }
}

#[derive(Clone, Copy)]
struct StandardLayerCfg {
    pos: usize,
    is_geglu: bool,
    swiglu_limit: Option<f32>,
    attn_softcap: Option<f32>,
    routing_kind: MoeRoutingKind,
    routed_scale: f32,
}

fn add_attn_residual(
    device: &HalDevice,
    h: usize,
    attn_post_norm: Option<&[f32]>,
    rms_norm_eps: f32,
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    if let Some(apn) = attn_post_norm {
        device.rmsnorm_f32(&scratch.o_buf, apn, rms_norm_eps, &mut scratch.norm_x)?;
        for i in 0..h {
            scratch.x[i] += scratch.norm_x[i];
        }
    } else {
        for i in 0..h {
            scratch.x[i] += scratch.o_buf[i];
        }
    }
    Ok(())
}

fn add_delta_to_mhc_streams(n_mhc: usize, h: usize, scratch: &mut DecodeScratch) {
    for dst in scratch.mhc_streams.chunks_exact_mut(h).take(n_mhc) {
        for ((d, &x_new), &x_old) in dst.iter_mut().zip(&scratch.x).zip(&scratch.mhc_residual) {
            *d += x_new - x_old;
        }
    }
}

fn apply_mhc_residual_update(
    device: &HalDevice,
    mhc_block: &MhcResidualBlock,
    n_mhc: usize,
    h: usize,
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    for i in 0..h {
        scratch.o_buf[i] = scratch.x[i] - scratch.mhc_residual[i];
    }
    mhc_block.mix_streams_doubly_stochastic(
        device,
        &scratch.mhc_streams,
        &mut scratch.mhc_mixed,
    )?;
    mhc_block.write_streams(device, &scratch.o_buf, &mut scratch.mhc_mixed)?;
    scratch.mhc_streams.copy_from_slice(&scratch.mhc_mixed);
    collapse_mhc_streams(n_mhc, h, &scratch.mhc_streams, &mut scratch.x);
    Ok(())
}

/// Applies QK-Norm to a projected Q or K vector, supporting both standard per-head RMSNorm
/// (`norm_w.len() == head_dim`, e.g. Qwen3/Gemma-4) and full-vector RMSNorm across all heads
/// (`norm_w.len() == n_heads * head_dim`, e.g. MiniMax-M2 / MiniMax-M2.5).
pub(super) fn apply_qk_norm_inplace(
    device: &HalDevice,
    vec: &mut [f32],
    norm_w: &[f32],
    n_heads: usize,
    head_dim: usize,
    eps: f32,
    head_tmp: &mut [f32],
) -> Result<(), InferError> {
    if norm_w.len() == vec.len() && vec.len() == n_heads.saturating_mul(head_dim) {
        let mut full_tmp = vec![0.0f32; vec.len()];
        device.rmsnorm_f32(vec, norm_w, eps, &mut full_tmp)?;
        vec.copy_from_slice(&full_tmp);
        return Ok(());
    }
    for head in 0..n_heads {
        let off = head * head_dim;
        device.rmsnorm_f32(
            &vec[off..off + head_dim],
            norm_w,
            eps,
            &mut head_tmp[..head_dim],
        )?;
        vec[off..off + head_dim].copy_from_slice(&head_tmp[..head_dim]);
    }
    Ok(())
}
