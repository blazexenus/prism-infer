//! L4 BERT / MiniLM / ModernBERT Encoder Engine for `/v1/embeddings` and `/v1/rerank`.

mod modernbert;

use std::path::Path;

use prism_hal::HalDevice;
use prism_protocol::QuantizationMode;

use crate::error::InferError;
use crate::placement::config::ModelArchConfig;
use crate::loader::safetensors::SafeTensorsStore;
use crate::runtime::linear::LinearLayer;
use crate::runtime::tokenizer::HfTokenizer;

use self::modernbert::{ModernBertEngine, is_modernbert_checkpoint};

struct BertLayer {
    q: LinearLayer,
    k: LinearLayer,
    v: LinearLayer,
    attn_out: LinearLayer,
    attn_ln_w: Vec<f32>,
    attn_ln_b: Vec<f32>,
    ffn_inter: LinearLayer,
    ffn_out: LinearLayer,
    ffn_ln_w: Vec<f32>,
    ffn_ln_b: Vec<f32>,
}

struct BertEngine {
    word_embeddings: Vec<f32>,
    position_embeddings: Vec<f32>,
    token_type_embeddings: Option<Vec<f32>>,
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    layers: Vec<BertLayer>,
    pooler: Option<LinearLayer>,
}

enum EncoderBackend {
    Bert(BertEngine),
    ModernBert(ModernBertEngine),
}

pub struct BertEncoderModel {
    arch: ModelArchConfig,
    tokenizer: HfTokenizer,
    backend: EncoderBackend,
    classifier: Option<LinearLayer>,
}

impl BertEncoderModel {
    pub fn load(
        device: &HalDevice,
        model_dir: &Path,
        arch: ModelArchConfig,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        let tokenizer = HfTokenizer::from_model_dir(model_dir)?;
        let store = SafeTensorsStore::open_dir(model_dir)?;

        if is_modernbert_checkpoint(&arch, &store) {
            let (engine, classifier) = ModernBertEngine::load(device, &store, &arch, quant)?;
            return Ok(Self {
                arch,
                tokenizer,
                backend: EncoderBackend::ModernBert(engine),
                classifier,
            });
        }

        let prefix = if store.contains("bert.embeddings.word_embeddings.weight") {
            "bert."
        } else if store.contains("roberta.embeddings.word_embeddings.weight") {
            "roberta."
        } else {
            ""
        };

        let (_, word_embeddings) = store.read_f32(&format!("{prefix}embeddings.word_embeddings.weight"))?;
        let (_, position_embeddings) =
            store.read_f32(&format!("{prefix}embeddings.position_embeddings.weight"))?;
        let tt_name = format!("{prefix}embeddings.token_type_embeddings.weight");
        let token_type_embeddings = if store.contains(&tt_name) {
            Some(store.read_f32(&tt_name)?.1)
        } else {
            None
        };
        let (_, emb_ln_w) = read_ln_param(&store, &format!("{prefix}embeddings.LayerNorm"), true)?;
        let (_, emb_ln_b) = read_ln_param(&store, &format!("{prefix}embeddings.LayerNorm"), false)?;

        let mut layers = Vec::with_capacity(arch.num_hidden_layers);
        for idx in 0..arch.num_hidden_layers {
            let lp = format!("{prefix}encoder.layer.{idx}");
            let q = load_linear(&store, device, &format!("{lp}.attention.self.query"), quant)?;
            let k = load_linear(&store, device, &format!("{lp}.attention.self.key"), quant)?;
            let v = load_linear(&store, device, &format!("{lp}.attention.self.value"), quant)?;
            let attn_out =
                load_linear(&store, device, &format!("{lp}.attention.output.dense"), quant)?;
            let (_, attn_ln_w) =
                read_ln_param(&store, &format!("{lp}.attention.output.LayerNorm"), true)?;
            let (_, attn_ln_b) =
                read_ln_param(&store, &format!("{lp}.attention.output.LayerNorm"), false)?;
            let ffn_inter =
                load_linear(&store, device, &format!("{lp}.intermediate.dense"), quant)?;
            let ffn_out = load_linear(&store, device, &format!("{lp}.output.dense"), quant)?;
            let (_, ffn_ln_w) = read_ln_param(&store, &format!("{lp}.output.LayerNorm"), true)?;
            let (_, ffn_ln_b) = read_ln_param(&store, &format!("{lp}.output.LayerNorm"), false)?;
            layers.push(BertLayer {
                q,
                k,
                v,
                attn_out,
                attn_ln_w,
                attn_ln_b,
                ffn_inter,
                ffn_out,
                ffn_ln_w,
                ffn_ln_b,
            });
        }

        let pooler = if store.contains(&format!("{prefix}pooler.dense.weight")) {
            Some(load_linear(
                &store,
                device,
                &format!("{prefix}pooler.dense"),
                QuantizationMode::Float,
            )?)
        } else {
            None
        };
        let classifier = if store.contains("classifier.weight") {
            Some(load_linear(
                &store,
                device,
                "classifier",
                QuantizationMode::Float,
            )?)
        } else {
            None
        };

        Ok(Self {
            arch,
            tokenizer,
            backend: EncoderBackend::Bert(BertEngine {
                word_embeddings,
                position_embeddings,
                token_type_embeddings,
                emb_ln_w,
                emb_ln_b,
                layers,
                pooler,
            }),
            classifier,
        })
    }

    /// Computes normalized sentence embedding (`mean pooling` + `L2 normalize`).
    pub fn embed(
        &self,
        device: &HalDevice,
        text: &str,
        target_dims: Option<usize>,
    ) -> Result<(Vec<f32>, usize), InferError> {
        HfTokenizer::validate_input_len(text)?;
        let mut ids = self.tokenizer.encode(text, true);
        if ids.is_empty() {
            ids.push(self.tokenizer.pad_id());
        }
        if ids.len() > self.arch.max_position_embeddings {
            return Err(InferError::ContextLengthExceeded {
                prompt_tokens: ids.len(),
                max_model_len: self.arch.max_position_embeddings,
            });
        }
        let type_ids = vec![0u32; ids.len()];
        let hidden = self.forward_hidden(device, &ids, &type_ids)?;
        let h = self.arch.hidden_size;
        let seq = ids.len();

        // Mean pooling over all tokens
        let mut pooled = vec![0.0f32; h];
        for s in 0..seq {
            let row = &hidden[s * h..(s + 1) * h];
            for (acc, &val) in pooled.iter_mut().zip(row.iter()) {
                *acc += val;
            }
        }
        let inv = 1.0 / (seq as f32);
        for v in &mut pooled {
            *v *= inv;
        }
        if let Some(dim) = target_dims
            && dim > 0
            && dim < pooled.len()
        {
            pooled.truncate(dim);
        }
        l2_normalize_slice(&mut pooled);
        Ok((pooled, seq))
    }

    /// Computes Cross-Encoder relevance score (`sigmoid(logit)`) for `(query, document)`.
    pub fn rerank_score(
        &self,
        device: &HalDevice,
        query: &str,
        document: &str,
    ) -> Result<(f32, usize), InferError> {
        HfTokenizer::validate_input_len(query)?;
        HfTokenizer::validate_input_len(document)?;
        let max_len = match &self.backend {
            EncoderBackend::ModernBert(_) => self.arch.max_position_embeddings.min(8192),
            EncoderBackend::Bert(_) => self.arch.max_position_embeddings.min(512),
        };
        let (mut ids, mut type_ids) = self.tokenizer.encode_pair(query, document, max_len);
        if ids.is_empty() {
            ids.push(self.tokenizer.pad_id());
            type_ids.push(0);
        }
        let hidden = self.forward_hidden(device, &ids, &type_ids)?;
        let h = self.arch.hidden_size;
        let cls_vec = &hidden[..h];

        let mut pooled = vec![0.0f32; h];
        match &self.backend {
            EncoderBackend::ModernBert(mb) => {
                mb.pool_cls(device, cls_vec, &mut pooled)?;
            }
            EncoderBackend::Bert(bert) => {
                if let Some(pooler) = &bert.pooler {
                    pooler.forward_vec(device, cls_vec, &mut pooled)?;
                    for v in &mut pooled {
                        *v = v.tanh();
                    }
                } else {
                    pooled.copy_from_slice(cls_vec);
                }
            }
        }

        let prob = if let Some(cls) = &self.classifier {
            let mut out = vec![0.0f32; cls.out_dim()];
            cls.forward_vec(device, &pooled, &mut out)?;
            if out.len() >= 2 {
                rerank_yes_no_probability(out[1], out[0])
            } else {
                let logit = out.first().copied().unwrap_or(0.0);
                1.0 / (1.0 + (-logit).exp())
            }
        } else {
            let logit = pooled.iter().sum::<f32>() / (h as f32);
            1.0 / (1.0 + (-logit).exp())
        };
        Ok((prob, ids.len()))
    }

    fn forward_hidden(
        &self,
        device: &HalDevice,
        token_ids: &[u32],
        type_ids: &[u32],
    ) -> Result<Vec<f32>, InferError> {
        let bert = match &self.backend {
            EncoderBackend::ModernBert(mb) => return mb.forward_hidden(device, token_ids),
            EncoderBackend::Bert(bert) => bert,
        };
        let seq = token_ids.len();
        let h = self.arch.hidden_size;
        let num_heads = self.arch.num_attention_heads;
        let head_dim = self.arch.head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let mut hidden = vec![0.0f32; seq * h];
        let mut norm_buf = vec![0.0f32; h];

        for s in 0..seq {
            let wid = (token_ids[s] as usize).min(self.arch.vocab_size.saturating_sub(1));
            let pid = s.min(self.arch.max_position_embeddings.saturating_sub(1));
            let w_slice = &bert.word_embeddings[wid * h..(wid + 1) * h];
            let p_slice = &bert.position_embeddings[pid * h..(pid + 1) * h];
            if let Some(tt_emb) = &bert.token_type_embeddings {
                let tid = (type_ids[s] as usize).min(self.arch.type_vocab_size.max(1) - 1);
                let t_slice = &tt_emb[tid * h..(tid + 1) * h];
                for i in 0..h {
                    norm_buf[i] = w_slice[i] + p_slice[i] + t_slice[i];
                }
            } else {
                for i in 0..h {
                    norm_buf[i] = w_slice[i] + p_slice[i];
                }
            }
            device.layernorm_f32(
                &norm_buf,
                &bert.emb_ln_w,
                Some(&bert.emb_ln_b),
                self.arch.rms_norm_eps,
                &mut hidden[s * h..(s + 1) * h],
            )?;
        }

        let mut q = vec![0.0f32; seq * h];
        let mut k = vec![0.0f32; seq * h];
        let mut v = vec![0.0f32; seq * h];
        let mut ctx = vec![0.0f32; seq * h];
        let mut attn_proj = vec![0.0f32; seq * h];
        let mut scores = vec![0.0f32; seq];
        let mut probs = vec![0.0f32; seq];
        let mut ffn_mid = vec![0.0f32; seq * self.arch.intermediate_size];
        let mut ffn_act = vec![0.0f32; seq * self.arch.intermediate_size];
        let mut ffn_proj = vec![0.0f32; seq * h];

        for layer in &bert.layers {
            layer.q.forward_batch(device, seq, &hidden, &mut q)?;
            layer.k.forward_batch(device, seq, &hidden, &mut k)?;
            layer.v.forward_batch(device, seq, &hidden, &mut v)?;

            ctx.fill(0.0);
            for head in 0..num_heads {
                let h_off = head * head_dim;
                for i in 0..seq {
                    let q_vec = &q[i * h + h_off..i * h + h_off + head_dim];
                    for (j, score_slot) in scores.iter_mut().enumerate().take(seq) {
                        let k_vec = &k[j * h + h_off..j * h + h_off + head_dim];
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            dot += q_vec[d] * k_vec[d];
                        }
                        *score_slot = dot * scale;
                    }
                    device.softmax_f32(&scores, &mut probs)?;
                    let out_vec = &mut ctx[i * h + h_off..i * h + h_off + head_dim];
                    for (j, &p) in probs.iter().enumerate().take(seq) {
                        let v_vec = &v[j * h + h_off..j * h + h_off + head_dim];
                        for d in 0..head_dim {
                            out_vec[d] += p * v_vec[d];
                        }
                    }
                }
            }

            layer.attn_out.forward_batch(device, seq, &ctx, &mut attn_proj)?;
            for s in 0..seq {
                let row_h = &mut hidden[s * h..(s + 1) * h];
                let row_a = &attn_proj[s * h..(s + 1) * h];
                for i in 0..h {
                    norm_buf[i] = row_h[i] + row_a[i];
                }
                device.layernorm_f32(
                    &norm_buf,
                    &layer.attn_ln_w,
                    Some(&layer.attn_ln_b),
                    self.arch.rms_norm_eps,
                    row_h,
                )?;
            }

            layer.ffn_inter.forward_batch(device, seq, &hidden, &mut ffn_mid)?;
            device.gelu_f32(&ffn_mid, &mut ffn_act)?;
            layer.ffn_out.forward_batch(device, seq, &ffn_act, &mut ffn_proj)?;

            for s in 0..seq {
                let row_h = &mut hidden[s * h..(s + 1) * h];
                let row_f = &ffn_proj[s * h..(s + 1) * h];
                for i in 0..h {
                    norm_buf[i] = row_h[i] + row_f[i];
                }
                device.layernorm_f32(
                    &norm_buf,
                    &layer.ffn_ln_w,
                    Some(&layer.ffn_ln_b),
                    self.arch.rms_norm_eps,
                    row_h,
                )?;
            }
        }
        Ok(hidden)
    }
}

pub(super) fn load_linear(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefix: &str,
    quant: QuantizationMode,
) -> Result<LinearLayer, InferError> {
    let (shape, weights) = store.read_f32(&format!("{prefix}.weight"))?;
    if shape.len() != 2 {
        return Err(InferError::InvalidArtifact(format!(
            "expected 2D weight for {prefix}.weight, got {shape:?}"
        )));
    }
    let bias_name = format!("{prefix}.bias");
    let bias = if store.contains(&bias_name) {
        Some(store.read_f32(&bias_name)?.1)
    } else {
        None
    };
    LinearLayer::from_f32(device, shape[0], shape[1], weights, bias, quant)
}

pub(super) fn read_ln_param(
    store: &SafeTensorsStore,
    prefix: &str,
    is_weight: bool,
) -> Result<(Vec<usize>, Vec<f32>), InferError> {
    let primary = if is_weight {
        format!("{prefix}.weight")
    } else {
        format!("{prefix}.bias")
    };
    if store.contains(&primary) {
        return store.read_f32(&primary);
    }
    let fallback = if is_weight {
        format!("{prefix}.gamma")
    } else {
        format!("{prefix}.beta")
    };
    store.read_f32(&fallback)
}

const QWEN3_RERANK_INSTRUCT: &str =
    "Given a web search query, retrieve relevant passages that answer the query";

/// Normalizes `v` in-place to unit L2 norm when its norm exceeds `1e-12`.
pub fn l2_normalize_slice(v: &mut [f32]) {
    let norm = v.iter().map(|&x| x * x).sum::<f32>().sqrt();
    if norm > 1e-12 {
        for x in v.iter_mut() {
            *x /= norm;
        }
    }
}

/// Computes the numerically stable 2-class softmax probability for `yes` vs `no` logits.
pub fn rerank_yes_no_probability(yes_logit: f32, no_logit: f32) -> f32 {
    if yes_logit.is_nan() || no_logit.is_nan() {
        return 0.5;
    }
    let m = yes_logit.max(no_logit);
    if !m.is_finite() {
        return if yes_logit > no_logit {
            1.0
        } else if no_logit > yes_logit {
            0.0
        } else {
            0.5
        };
    }
    let yes_exp = (yes_logit - m).exp();
    let no_exp = (no_logit - m).exp();
    yes_exp / (yes_exp + no_exp)
}

/// Formats a `(query, document)` pair using the official Qwen3-Reranker chat template.
pub fn build_qwen3_rerank_prompt(query: &str, document: &str) -> String {
    format!(
        "<|im_start|>system\n\
         Judge whether the Document meets the requirements based on the Query and the Instruct provided. \
         Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n\
         <|im_start|>user\n\
         <Instruct>: {QWEN3_RERANK_INSTRUCT}\n\
         <Query>: {query}\n\
         <Document>: {document}<|im_end|>\n\
         <|im_start|>assistant\n\
         <think>\n\n\
         </think>\n\n"
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn l2_normalize_slice_normalizes_and_handles_degenerate_inputs() {
        let mut vec = [3.0f32, 4.0];
        l2_normalize_slice(&mut vec);
        assert!((vec[0] - 0.6).abs() < 1e-6);
        assert!((vec[1] - 0.8).abs() < 1e-6);
        let norm: f32 = vec.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-6);

        let mut zeros = [0.0f32, 0.0, 0.0];
        l2_normalize_slice(&mut zeros);
        assert_eq!(zeros, [0.0, 0.0, 0.0]);

        let mut empty: [f32; 0] = [];
        l2_normalize_slice(&mut empty);
    }

    #[test]
    fn rerank_yes_no_probability_is_accurate_and_overflow_safe() {
        let equal = rerank_yes_no_probability(0.0, 0.0);
        assert!((equal - 0.5).abs() < 1e-6);

        let p_yes = rerank_yes_no_probability(2.0, 0.0);
        let p_no = rerank_yes_no_probability(0.0, 2.0);
        assert!(p_yes > 0.5 && p_yes < 1.0);
        assert!((p_yes + p_no - 1.0).abs() < 1e-6);

        let large_equal = rerank_yes_no_probability(10_000.0, 10_000.0);
        assert!(large_equal.is_finite());
        assert!((large_equal - 0.5).abs() < 1e-6);

        let large_diff = rerank_yes_no_probability(10_000.0, 9_999.0);
        let expected = 1.0 / (1.0 + (-1.0f32).exp());
        assert!(large_diff.is_finite());
        assert!((large_diff - expected).abs() < 1e-6);

        let neg_large_equal = rerank_yes_no_probability(-10_000.0, -10_000.0);
        assert!(neg_large_equal.is_finite());
        assert!((neg_large_equal - 0.5).abs() < 1e-6);
    }

    #[test]
    fn build_qwen3_rerank_prompt_matches_official_template() {
        let prompt = build_qwen3_rerank_prompt(
            "What is Prism Infer?",
            "Prism Infer is a local inference engine.",
        );
        let expected = concat!(
            "<|im_start|>system\n",
            "Judge whether the Document meets the requirements based on the Query and the Instruct provided. ",
            "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n",
            "<|im_start|>user\n",
            "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n",
            "<Query>: What is Prism Infer?\n",
            "<Document>: Prism Infer is a local inference engine.<|im_end|>\n",
            "<|im_start|>assistant\n",
            "<think>\n\n",
            "</think>\n\n"
        );
        assert_eq!(prompt, expected);
    }
}
