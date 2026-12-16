mod audio;
mod gguf;
mod hf;
mod rope;
mod vision;

pub use audio::AudioConfig;
pub(super) use rope::RawRopeParams;
pub use vision::VisionConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ModelFamily {
    Qwen3,
    Qwen2,
    #[default]
    Llama,
    Gemma,
    BertEncoder,
}

/// Expert router gating/scoring strategy for Sparse MoE layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MoeRoutingKind {
    #[default]
    SoftmaxTopK,
    SigmoidBiasNoauxTc,
    SqrtSoftplus,
}

#[derive(Debug, Clone)]
pub struct ModelArchConfig {
    pub family: ModelFamily,
    pub model_type: String,
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub num_global_key_value_heads: Option<usize>,
    pub head_dim: usize,
    pub max_position_embeddings: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub tie_word_embeddings: bool,
    pub bos_token_id: Option<u32>,
    pub eos_token_ids: Vec<u32>,
    pub num_labels: usize,
    pub type_vocab_size: usize,
    /// Sparse MoE configuration (Qwen3-MoE / DeepSeek-V3/V4). `0` means dense MLP.
    pub num_experts: usize,
    pub num_experts_per_tok: usize,
    pub moe_intermediate_size: usize,
    pub shared_expert_intermediate_size: usize,
    pub norm_topk_prob: bool,
    /// Layer attention type map (`"linear_attention"`, `"sliding_attention"`, `"full_attention"`).
    pub layer_types: Vec<String>,
    pub is_qwen35: bool,
    pub is_qwen4: bool,
    pub is_gemma4: bool,
    pub unit_offset_rmsnorm: bool,
    pub attn_output_gate: bool,
    pub gdn_output_gate_sigmoid: bool,
    /// `llama.cpp` `_reorder_v_heads` permutes Qwen3.5 GDN V-heads to `[heads_per_k, num_k_heads]`
    /// so `kh = vh % num_k_heads`, whereas HF Safetensors keeps grouped `kh = vh / heads_per_k`.
    pub gdn_v_heads_tiled: bool,
    pub is_gpt_oss: bool,
    pub partial_rotary_factor: f32,
    pub rope_interleaved: bool,
    pub rope_local_base_freq: Option<f32>,
    pub rope_type: Option<String>,
    pub rope_scaling_factor: Option<f32>,
    pub rope_orig_max_pos: Option<usize>,
    pub rope_original_max_position_embeddings: Option<usize>,
    pub rope_beta_fast: Option<f32>,
    pub rope_beta_slow: Option<f32>,
    pub rope_mscale: Option<f32>,
    pub rope_mscale_all_dim: Option<f32>,
    pub rope_attention_factor: Option<f32>,
    pub rope_low_freq_factor: Option<f32>,
    pub rope_high_freq_factor: Option<f32>,
    pub moe_routing_kind: MoeRoutingKind,
    pub router_score_func_sigmoid: bool,
    pub routed_scaling_factor: f32,
    pub swiglu_limit: Option<f32>,
    pub mlp_only_layers: Vec<usize>,
    pub decoder_sparse_step: Option<usize>,
    pub sliding_window: Option<usize>,
    pub global_head_dim: Option<usize>,
    pub attention_k_eq_v: bool,
    pub attn_logit_softcapping: Option<f32>,
    pub final_logit_softcapping: Option<f32>,
    pub hidden_act: String,
    pub linear_conv_kernel_dim: usize,
    pub linear_key_head_dim: usize,
    pub linear_num_key_heads: usize,
    pub linear_num_value_heads: usize,
    pub linear_value_head_dim: usize,
    /// Gemma-4 E2B/E4B Per-Layer Input + KV-sharing + parallel MoE fields.
    pub hidden_size_per_layer_input: usize,
    pub vocab_size_per_layer_input: usize,
    pub num_kv_shared_layers: usize,
    pub use_double_wide_mlp: bool,
    pub enable_moe_block: bool,
    /// Qwen4-MoE Hyper-Connections, PLE N-gram, and QSA Indexer fields.
    pub hc_count: usize,
    pub hc_lowrank: usize,
    pub ple_layer_ids: Vec<usize>,
    pub ple_embed_dim: usize,
    pub ple_conv_kernel_size: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab_size_base: usize,
    pub make_ngram_vocab_size_divisible_by: usize,
    pub split_ngram_parts: usize,
    pub indexer_budget: usize,
    pub indexer_compress_ratio: usize,
    pub indexer_n_heads: usize,
    pub indexer_kv_heads: usize,
    pub indexer_head_dim: usize,
    /// Multi-head Latent Attention (MLA) and DeepSeek/Compressed Sparse Attention (DSA/CSA) fields.
    pub kv_lora_rank: usize,
    pub q_lora_rank: usize,
    pub qk_nope_head_dim: usize,
    pub qk_rope_head_dim: usize,
    pub v_head_dim: usize,
    pub o_lora_rank: usize,
    pub index_n_heads: usize,
    pub index_head_dim: usize,
    pub index_topk: usize,
    pub compress_ratios: Vec<usize>,
    /// Manifold-Constrained Hyper-Connections (mHC), Engram N-gram, and DSpark fields.
    pub mhc_streams: usize,
    pub mhc_sinkhorn_iters: usize,
    pub engram_layer_ids: Vec<usize>,
    pub engram_ngram_size: usize,
    pub engram_table_dim: usize,
    pub dspark_block_size: usize,
    /// Mamba-2 State Space Duality (SSD) hybrid pattern and layer hyperparameters.
    pub hybrid_override_pattern: Option<String>,
    pub ssm_state_size: usize,
    pub ssm_num_heads: usize,
    pub ssm_head_dim: usize,
    pub ssm_ngroups: usize,
    pub ssm_conv_kernel: usize,
    pub ssm_expand: usize,
    /// NoPE / iRoPE interleaved RoPE mask (`true` = layer skips RoPE) and Attention Sink controls.
    pub no_rope_layers: Vec<bool>,
    pub attn_temperature_tuning: bool,
    pub attn_scale_floor: f32,
    pub attn_scale: f32,
    pub has_attention_sinks: bool,
    /// ModernBERT bidirectional encoder sliding-window and dual-theta RoPE fields.
    pub is_modernbert: bool,
    pub local_attention: Option<usize>,
    pub global_attn_every_n_layers: usize,
    pub local_rope_theta: Option<f32>,
    pub global_rope_theta: Option<f32>,
    pub weight_prefix: String,
    pub vision: Option<VisionConfig>,
    pub audio: Option<AudioConfig>,
    pub image_token_id: Option<u32>,
    pub boi_token_id: Option<u32>,
    pub eoi_token_id: Option<u32>,
    pub audio_token_id: Option<u32>,
    pub boa_token_id: Option<u32>,
    pub eoa_token_id: Option<u32>,
}

/// Gemma 1/2/3, Qwen3.5, and Qwen4 use zero-centered `(1 + w)` RMSNorm; Gemma 4 uses standard 1-centered weights.
pub(super) fn uses_unit_offset_rmsnorm(
    family: ModelFamily,
    is_qwen35: bool,
    is_qwen4: bool,
    is_gemma4: bool,
) -> bool {
    is_qwen35 || is_qwen4 || (family == ModelFamily::Gemma && !is_gemma4)
}

impl Default for ModelArchConfig {
    fn default() -> Self {
        Self {
            family: ModelFamily::default(),
            model_type: String::new(),
            architectures: Vec::new(),
            vocab_size: 0,
            hidden_size: 0,
            intermediate_size: 0,
            num_hidden_layers: 0,
            num_attention_heads: 0,
            num_key_value_heads: 0,
            num_global_key_value_heads: None,
            head_dim: 0,
            max_position_embeddings: 4096,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            tie_word_embeddings: false,
            bos_token_id: None,
            eos_token_ids: Vec::new(),
            num_labels: 0,
            type_vocab_size: 0,
            num_experts: 0,
            num_experts_per_tok: 0,
            moe_intermediate_size: 0,
            shared_expert_intermediate_size: 0,
            norm_topk_prob: true,
            layer_types: Vec::new(),
            is_qwen35: false,
            is_qwen4: false,
            is_gemma4: false,
            unit_offset_rmsnorm: false,
            attn_output_gate: false,
            gdn_output_gate_sigmoid: false,
            gdn_v_heads_tiled: false,
            is_gpt_oss: false,
            partial_rotary_factor: 1.0,
            rope_interleaved: false,
            rope_local_base_freq: None,
            rope_type: None,
            rope_scaling_factor: None,
            rope_orig_max_pos: None,
            rope_original_max_position_embeddings: None,
            rope_beta_fast: None,
            rope_beta_slow: None,
            rope_mscale: None,
            rope_mscale_all_dim: None,
            rope_attention_factor: None,
            rope_low_freq_factor: None,
            rope_high_freq_factor: None,
            moe_routing_kind: MoeRoutingKind::default(),
            router_score_func_sigmoid: false,
            routed_scaling_factor: 1.0,
            swiglu_limit: None,
            mlp_only_layers: Vec::new(),
            decoder_sparse_step: None,
            sliding_window: None,
            global_head_dim: None,
            attention_k_eq_v: false,
            attn_logit_softcapping: None,
            final_logit_softcapping: None,
            hidden_act: "silu".to_owned(),
            linear_conv_kernel_dim: 0,
            linear_key_head_dim: 0,
            linear_num_key_heads: 0,
            linear_num_value_heads: 0,
            linear_value_head_dim: 0,
            hidden_size_per_layer_input: 0,
            vocab_size_per_layer_input: 0,
            num_kv_shared_layers: 0,
            use_double_wide_mlp: false,
            enable_moe_block: false,
            hc_count: 0,
            hc_lowrank: 0,
            ple_layer_ids: Vec::new(),
            ple_embed_dim: 0,
            ple_conv_kernel_size: 0,
            ngram_size: 0,
            heads_per_ngram: 0,
            ngram_vocab_size_base: 0,
            make_ngram_vocab_size_divisible_by: 0,
            split_ngram_parts: 0,
            indexer_budget: 0,
            indexer_compress_ratio: 0,
            indexer_n_heads: 0,
            indexer_kv_heads: 0,
            indexer_head_dim: 0,
            kv_lora_rank: 0,
            q_lora_rank: 0,
            qk_nope_head_dim: 0,
            qk_rope_head_dim: 0,
            v_head_dim: 0,
            o_lora_rank: 0,
            index_n_heads: 0,
            index_head_dim: 0,
            index_topk: 0,
            compress_ratios: Vec::new(),
            mhc_streams: 0,
            mhc_sinkhorn_iters: 0,
            engram_layer_ids: Vec::new(),
            engram_ngram_size: 0,
            engram_table_dim: 0,
            dspark_block_size: 0,
            hybrid_override_pattern: None,
            ssm_state_size: 0,
            ssm_num_heads: 0,
            ssm_head_dim: 0,
            ssm_ngroups: 0,
            ssm_conv_kernel: 0,
            ssm_expand: 0,
            no_rope_layers: Vec::new(),
            attn_temperature_tuning: false,
            attn_scale_floor: 0.0,
            attn_scale: 0.0,
            has_attention_sinks: false,
            is_modernbert: false,
            local_attention: None,
            global_attn_every_n_layers: 0,
            local_rope_theta: None,
            global_rope_theta: None,
            weight_prefix: String::new(),
            vision: None,
            audio: None,
            image_token_id: None,
            boi_token_id: None,
            eoi_token_id: None,
            audio_token_id: None,
            boa_token_id: None,
            eoa_token_id: None,
        }
    }
}

impl ModelArchConfig {
    pub fn is_qwen35(&self) -> bool {
        self.is_qwen35
    }

    pub fn is_qwen4(&self) -> bool {
        self.is_qwen4
    }

    pub fn first_kv_shared_layer_idx(&self) -> usize {
        self.num_hidden_layers
            .saturating_sub(self.num_kv_shared_layers)
    }

    /// For Gemma-4 KV-shared layers (`layer_idx >= first_kv_shared_layer_idx`), returns the
    /// last non-shared layer index with the same `layer_type` (`sliding_attention` / `full_attention`).
    pub fn kv_source_layer(&self, layer_idx: usize) -> Option<usize> {
        let first_shared = self.first_kv_shared_layer_idx();
        if self.num_kv_shared_layers == 0 || layer_idx < first_shared {
            return None;
        }
        let target_type = self.layer_types.get(layer_idx).map(String::as_str)?;
        (0..first_shared)
            .rev()
            .find(|&i| self.layer_types.get(i).map(String::as_str) == Some(target_type))
    }

    pub fn is_linear_attention_layer(&self, layer_idx: usize) -> bool {
        self.layer_types.get(layer_idx).is_some_and(|t| {
            t.eq_ignore_ascii_case("linear_attention") || t.eq_ignore_ascii_case("deltanet")
        })
    }

    pub fn is_sliding_attention_layer(&self, layer_idx: usize) -> bool {
        self.layer_types
            .get(layer_idx)
            .is_some_and(|t| t.eq_ignore_ascii_case("sliding_attention"))
    }

    /// Returns whether `layer_idx` executes a Mamba-2 SSM mixer block (`'M'` in
    /// `hybrid_override_pattern`, `"mamba2"`/`"mamba"`/`"ssm"` in `layer_types`,
    /// or pure Mamba-2 `model_type`).
    #[must_use]
    pub fn is_mamba2_layer(&self, layer_idx: usize) -> bool {
        if self.num_hidden_layers > 0 && layer_idx >= self.num_hidden_layers {
            return false;
        }
        if let Some(pat) = &self.hybrid_override_pattern {
            return pat
                .as_bytes()
                .get(layer_idx)
                .is_some_and(|&b| b == b'M' || b == b'm');
        }
        if let Some(lt) = self.layer_types.get(layer_idx) {
            return lt.eq_ignore_ascii_case("mamba2")
                || lt.eq_ignore_ascii_case("mamba_2")
                || lt.eq_ignore_ascii_case("mamba")
                || lt.eq_ignore_ascii_case("ssm");
        }
        let mt = self.model_type.to_ascii_lowercase();
        mt.starts_with("mamba2")
            || mt.starts_with("mamba_2")
            || mt.starts_with("mamba-2")
            || mt == "falcon_mamba"
    }

    /// Returns whether `layer_idx` omits Rotary Position Embeddings (NoPE / iRoPE).
    #[must_use]
    pub fn is_nope_layer(&self, layer_idx: usize) -> bool {
        self.no_rope_layers
            .get(layer_idx)
            .copied()
            .unwrap_or(false)
    }

    /// Returns whether the architecture uses Multi-head Latent Attention (MLA).
    #[must_use]
    pub fn is_mla(&self) -> bool {
        self.kv_lora_rank > 0
    }

    pub fn layer_head_dim(&self, layer_idx: usize) -> usize {
        if let Some(global_hd) = self.global_head_dim
            && self
                .layer_types
                .get(layer_idx)
                .is_some_and(|t| t.eq_ignore_ascii_case("full_attention"))
        {
            return global_hd;
        }
        self.head_dim
    }

    pub fn layer_num_kv_heads(&self, layer_idx: usize) -> usize {
        if let Some(global_kv) = self.num_global_key_value_heads
            && self
                .layer_types
                .get(layer_idx)
                .is_some_and(|t| t.eq_ignore_ascii_case("full_attention"))
        {
            return global_kv;
        }
        self.num_key_value_heads
    }

    pub fn embed_scale(&self) -> f32 {
        if self.family == ModelFamily::Gemma {
            (self.hidden_size as f32).sqrt()
        } else {
            1.0
        }
    }

    /// Even rotary dimension derived from `head_dim * partial_rotary_factor`.
    pub fn rotary_dim(&self) -> usize {
        let factor = if self.partial_rotary_factor.is_finite() && self.partial_rotary_factor > 0.0 {
            self.partial_rotary_factor.min(1.0)
        } else {
            1.0
        };
        let raw = ((self.head_dim as f32) * factor).round() as usize;
        (raw & !1).min(self.head_dim & !1)
    }

    pub fn is_moe(&self) -> bool {
        self.num_experts > 1
    }

    /// Returns whether `layer_idx` uses a sparse MoE block rather than a dense MLP,
    /// honoring `mlp_only_layers` and `decoder_sparse_step` (`(layer_idx + 1) % step == 0`).
    #[must_use]
    pub fn is_layer_moe(&self, layer_idx: usize) -> bool {
        if !self.is_moe() {
            return false;
        }
        if self.num_hidden_layers > 0 && layer_idx >= self.num_hidden_layers {
            return false;
        }
        if self.mlp_only_layers.contains(&layer_idx) {
            return false;
        }
        let step = self.decoder_sparse_step.unwrap_or(1);
        step > 0 && (layer_idx + 1).is_multiple_of(step)
    }

    pub fn is_sequence_classifier(&self) -> bool {
        self.architectures
            .iter()
            .any(|a| a.contains("SequenceClassification") || a.contains("CrossEncoder"))
    }

    /// Parameter count estimate for L2 placement solver before loading full weights
    /// (accounts for GDN hybrid layers, KV sharing, Parallel MoE, double-wide MLP, and PLE tables).
    pub fn estimated_param_count(&self) -> u64 {
        let h = self.hidden_size as u64;
        let i = self.intermediate_size as u64;
        let v = self.vocab_size as u64;
        let first_shared = self.first_kv_shared_layer_idx();

        let mut layers_total = 0u64;
        for idx in 0..self.num_hidden_layers {
            let attn_params = if self.is_mamba2_layer(idx) {
                let d_inner = (self.ssm_num_heads * self.ssm_head_dim)
                    .max(self.ssm_expand * self.hidden_size) as u64;
                let ssm_proj =
                    d_inner * 2 + 2 * (self.ssm_ngroups * self.ssm_state_size) as u64 + self.ssm_num_heads as u64;
                h * ssm_proj + d_inner * h
            } else if self.is_linear_attention_layer(idx) {
                let kh = (self.linear_num_key_heads * self.linear_key_head_dim) as u64;
                let vh = (self.linear_num_value_heads * self.linear_value_head_dim) as u64;
                let conv_dim = 2 * kh + vh;
                let nv = self.linear_num_value_heads as u64;
                h * conv_dim + h * vh + 2 * h * nv + vh * h
            } else if self.is_mla() {
                let nh = self.num_attention_heads as u64;
                let kv_lr = self.kv_lora_rank as u64;
                let qk_nope = if self.qk_nope_head_dim > 0 {
                    self.qk_nope_head_dim as u64
                } else {
                    self.layer_head_dim(idx) as u64
                };
                let qk_rope = self.qk_rope_head_dim as u64;
                let v_hd = if self.v_head_dim > 0 {
                    self.v_head_dim as u64
                } else {
                    qk_nope
                };
                let qk_hd = qk_nope + qk_rope;
                let q_proj = if self.q_lora_rank > 0 {
                    let q_lr = self.q_lora_rank as u64;
                    h * q_lr + q_lr * nh * qk_hd
                } else {
                    h * nh * qk_hd
                };
                let kv_proj = h * (kv_lr + qk_rope) + kv_lr * nh * (qk_nope + v_hd);
                let o_proj = nh * v_hd * h;
                q_proj + kv_proj + o_proj
            } else {
                let hd = self.layer_head_dim(idx) as u64;
                let kvh = self.layer_num_kv_heads(idx) as u64;
                let q_mult = if self.attn_output_gate { 2u64 } else { 1u64 };
                let q_dim = (self.num_attention_heads as u64) * hd;
                let kv_projs = if self.kv_source_layer(idx).is_some() {
                    0
                } else if self.attention_k_eq_v {
                    h * kvh * hd
                } else {
                    2 * h * kvh * hd
                };
                h * q_dim * q_mult + kv_projs + q_dim * h
            };

            let layer_i = if self.use_double_wide_mlp
                && self.num_kv_shared_layers > 0
                && idx >= first_shared
            {
                i * 2
            } else {
                i
            };
            let mlp_params = match self.family {
                ModelFamily::BertEncoder => 2 * h * layer_i,
                _ if self.enable_moe_block && self.is_layer_moe(idx) => {
                    let mi = self.moe_intermediate_size as u64;
                    3 * h * layer_i
                        + (self.num_experts as u64) * 3 * h * mi
                        + h * (self.num_experts as u64)
                }
                _ if self.is_layer_moe(idx) => {
                    let mi = self.moe_intermediate_size as u64;
                    let shared = self.shared_expert_intermediate_size as u64;
                    (self.num_experts as u64) * 3 * h * mi
                        + 3 * h * shared
                        + h * (self.num_experts as u64)
                }
                _ => 3 * h * layer_i,
            };
            layers_total = layers_total
                .saturating_add(attn_params)
                .saturating_add(mlp_params);
        }

        let embed = if self.tie_word_embeddings {
            v * h
        } else {
            2 * v * h
        };
        let gemma4_ple = if self.is_gemma4 && self.hidden_size_per_layer_input > 0 {
            let hp = self.hidden_size_per_layer_input as u64;
            let vp = self.vocab_size_per_layer_input.max(self.vocab_size) as u64;
            vp * hp + (self.num_hidden_layers as u64) * 2 * h * hp + h * (self.num_hidden_layers as u64) * hp
        } else {
            0
        };
        let qwen4_hc = if self.hc_count > 1 && self.hc_lowrank > 0 {
            (self.num_hidden_layers as u64)
                * 2
                * (h * (self.hc_lowrank as u64) + (self.hc_count as u64) * h)
        } else {
            0
        };

        let engram_table = if !self.engram_layer_ids.is_empty() && self.engram_table_dim > 0 {
            (self.engram_layer_ids.len() as u64)
                .saturating_mul(v)
                .saturating_mul(self.engram_table_dim as u64)
        } else {
            0
        };

        embed
            .saturating_add(layers_total)
            .saturating_add(gemma4_ple)
            .saturating_add(qwen4_hc)
            .saturating_add(engram_table)
    }
}

#[cfg(test)]
mod tests;
