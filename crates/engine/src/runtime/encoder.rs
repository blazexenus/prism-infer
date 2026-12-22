//! L4 BERT / MiniLM / ModernBERT Encoder Engine for `/v1/embeddings` and `/v1/rerank`.

mod modernbert;

use std::path::Path;

use prism_hal::{
    EncoderArchKind, EncoderGraphConfig, EncoderLayerRef, EncoderPoolMode, GpuEncoderGraph,
    HalDevice,
};
use prism_protocol::QuantizationMode;
use rayon::prelude::*;

use crate::error::InferError;
use crate::loader::gguf::GgufValue;
use crate::loader::safetensors::SafeTensorsStore;
use crate::placement::config::ModelArchConfig;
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
    max_pos_rows: usize,
    pos_offset: usize,
    token_type_embeddings: Option<Vec<f32>>,
    emb_ln_w: Vec<f32>,
    emb_ln_b: Vec<f32>,
    layers: Vec<BertLayer>,
    pooler: Option<LinearLayer>,
}

const MAX_GPU_ENCODER_CHUNK_TOKENS: usize = 16_384;

enum EncoderBackend {
    Bert(BertEngine),
    ModernBert(ModernBertEngine),
    GpuResident {
        is_modernbert: bool,
        bert_pooler: Option<LinearLayer>,
        mb_head_dense: Option<LinearLayer>,
        mb_head_norm: Option<modernbert::LayerNormParam>,
        graph: GpuEncoderGraph,
    },
}

pub struct BertEncoderModel {
    arch: ModelArchConfig,
    tokenizer: HfTokenizer,
    backend: EncoderBackend,
    classifier: Option<LinearLayer>,
    pos_offset: usize,
    effective_max_seq_len: usize,
}

impl BertEncoderModel {
    pub fn load(
        device: &HalDevice,
        model_dir: &Path,
        arch: ModelArchConfig,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        Self::load_inner(device, model_dir, arch, quant, true)
    }

    #[cfg(test)]
    pub(crate) fn load_cpu_reference(
        device: &HalDevice,
        model_dir: &Path,
        arch: ModelArchConfig,
        quant: QuantizationMode,
    ) -> Result<Self, InferError> {
        Self::load_inner(device, model_dir, arch, quant, false)
    }

    fn load_inner(
        device: &HalDevice,
        model_dir: &Path,
        arch: ModelArchConfig,
        quant: QuantizationMode,
        allow_gpu_graph: bool,
    ) -> Result<Self, InferError> {
        let tokenizer = HfTokenizer::from_model_dir(model_dir)?;
        let store = SafeTensorsStore::open_dir(model_dir)?;

        if is_modernbert_checkpoint(&arch, &store) {
            let effective_max_seq_len = arch.max_position_embeddings.max(1);
            if allow_gpu_graph && device.supports_encoder_graph() {
                match ModernBertEngine::load_gpu_graph(device, &store, &arch) {
                    Ok(loaded) => {
                        tracing::info!(
                            arch = "modernbert",
                            layers = arch.num_hidden_layers,
                            hidden = arch.hidden_size,
                            backend = ?device.backend(),
                            "GPU-resident bidirectional encoder graph activated"
                        );
                        return Ok(Self {
                            arch,
                            tokenizer,
                            backend: EncoderBackend::GpuResident {
                                is_modernbert: true,
                                bert_pooler: None,
                                mb_head_dense: loaded.head_dense,
                                mb_head_norm: loaded.head_norm,
                                graph: loaded.graph,
                            },
                            classifier: loaded.classifier,
                            pos_offset: 0,
                            effective_max_seq_len,
                        });
                    }
                    Err(err) => {
                        tracing::warn!(
                            error = %err,
                            "ModernBERT GPU encoder graph init failed; falling back to CPU"
                        );
                    }
                }
            }
            let (engine, classifier) = ModernBertEngine::load(device, &store, &arch, quant)?;
            return Ok(Self {
                arch,
                tokenizer,
                backend: EncoderBackend::ModernBert(engine),
                classifier,
                pos_offset: 0,
                effective_max_seq_len,
            });
        }

        let prefix = detect_bert_weight_prefix(&store, &arch)?;
        if arch.num_hidden_layers == 0 || arch.hidden_size == 0 {
            return Err(InferError::InvalidArtifact(format!(
                "invalid BERT/RoBERTa dimensions: num_hidden_layers={}, hidden_size={}",
                arch.num_hidden_layers, arch.hidden_size
            )));
        }

        let (_, word_embeddings) =
            store.read_f32(&format!("{prefix}embeddings.word_embeddings.weight"))?;
        let (_, position_embeddings) =
            store.read_f32(&format!("{prefix}embeddings.position_embeddings.weight"))?;
        let h = arch.hidden_size;
        let pos_rows = position_embeddings.len() / h;
        if pos_rows == 0 || !position_embeddings.len().is_multiple_of(h) {
            return Err(InferError::InvalidArtifact(format!(
                "invalid position_embeddings length {} for hidden_size {h}",
                position_embeddings.len()
            )));
        }
        let pos_meta = read_encoder_pos_metadata(model_dir, &store);
        let pos_offset = resolve_bert_pos_offset(&arch, prefix, pos_rows, &pos_meta);
        let effective_max_seq_len = pos_rows.saturating_sub(pos_offset).max(1);

        let tt_name = format!("{prefix}embeddings.token_type_embeddings.weight");
        let token_type_embeddings = if store.contains(&tt_name) {
            Some(store.read_f32(&tt_name)?.1)
        } else {
            None
        };
        let (_, emb_ln_w) = read_ln_param(&store, &format!("{prefix}embeddings.LayerNorm"), true)?;
        let (_, emb_ln_b) = read_ln_param(&store, &format!("{prefix}embeddings.LayerNorm"), false)?;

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

        if allow_gpu_graph && device.supports_encoder_graph() {
            match build_bert_gpu_graph_from_store(
                &store,
                device,
                &arch,
                prefix,
                &word_embeddings,
                &position_embeddings,
                pos_rows,
                pos_offset,
                token_type_embeddings.as_deref(),
                &emb_ln_w,
                &emb_ln_b,
            ) {
                Ok(graph) => {
                    tracing::info!(
                        arch = "bert",
                        model_type = %arch.model_type,
                        layers = arch.num_hidden_layers,
                        hidden = arch.hidden_size,
                        max_pos = pos_rows,
                        pos_offset,
                        effective_max_seq_len,
                        backend = ?device.backend(),
                        "GPU-resident bidirectional encoder graph activated"
                    );
                    drop(word_embeddings);
                    drop(position_embeddings);
                    drop(token_type_embeddings);
                    drop(emb_ln_w);
                    drop(emb_ln_b);
                    return Ok(Self {
                        arch,
                        tokenizer,
                        backend: EncoderBackend::GpuResident {
                            is_modernbert: false,
                            bert_pooler: pooler,
                            mb_head_dense: None,
                            mb_head_norm: None,
                            graph,
                        },
                        classifier,
                        pos_offset,
                        effective_max_seq_len,
                    });
                }
                Err(err) => {
                    tracing::warn!(
                        error = %err,
                        "BERT GPU encoder graph init failed; falling back to CPU"
                    );
                }
            }
        }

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

        let engine = BertEngine {
            word_embeddings,
            position_embeddings,
            max_pos_rows: pos_rows,
            pos_offset,
            token_type_embeddings,
            emb_ln_w,
            emb_ln_b,
            layers,
            pooler,
        };

        Ok(Self {
            arch,
            tokenizer,
            backend: EncoderBackend::Bert(engine),
            classifier,
            pos_offset,
            effective_max_seq_len,
        })
    }

    #[must_use]
    pub fn pos_offset(&self) -> usize {
        self.pos_offset
    }

    #[must_use]
    pub fn effective_max_seq_len(&self) -> usize {
        self.effective_max_seq_len
    }

    /// Computes normalized sentence embedding (`mean pooling` + `L2 normalize`).
    pub fn embed(
        &self,
        device: &HalDevice,
        text: &str,
        target_dims: Option<usize>,
    ) -> Result<(Vec<f32>, usize), InferError> {
        let mut results = self.embed_batch_with_policy(
            device,
            std::slice::from_ref(&text.to_owned()),
            target_dims,
            false,
        )?;
        results
            .pop()
            .ok_or_else(|| InferError::InvalidRequest("empty embedding output".to_owned()))
    }

    /// Computes normalized sentence embeddings for a batch of texts by packing sequences into
    /// unified GEMM calls (`M = sum(seq_i)`) with Rayon `(batch_item, head)` attention parallelism.
    pub fn embed_batch(
        &self,
        device: &HalDevice,
        texts: &[String],
        target_dims: Option<usize>,
    ) -> Result<Vec<(Vec<f32>, usize)>, InferError> {
        self.embed_batch_with_policy(device, texts, target_dims, false)
    }

    pub fn embed_batch_with_policy(
        &self,
        device: &HalDevice,
        texts: &[String],
        target_dims: Option<usize>,
        _no_disk_cache: bool,
    ) -> Result<Vec<(Vec<f32>, usize)>, InferError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }
        let mut tokenized = Vec::with_capacity(texts.len());
        let mut type_ids_list = Vec::with_capacity(texts.len());
        for text in texts {
            HfTokenizer::validate_input_len(text)?;
            let mut ids = self.tokenizer.encode(text, true);
            if ids.is_empty() {
                ids.push(self.tokenizer.pad_id());
            }
            if ids.len() > self.effective_max_seq_len {
                return Err(InferError::ContextLengthExceeded {
                    prompt_tokens: ids.len(),
                    max_model_len: self.effective_max_seq_len,
                });
            }
            type_ids_list.push(vec![0u32; ids.len()]);
            tokenized.push(ids);
        }
        if let EncoderBackend::GpuResident { graph, .. } = &self.backend {
            let td = target_dims.unwrap_or(0);
            let out_dim = if td > 0 && td < self.arch.hidden_size {
                td
            } else {
                self.arch.hidden_size
            };
            let seq_slices: Vec<&[u32]> = tokenized.iter().map(Vec::as_slice).collect();
            let flat = run_gpu_encoder_chunks(
                graph,
                &seq_slices,
                None,
                EncoderPoolMode::MeanL2,
                td,
            )?;
            let mut out = Vec::with_capacity(tokenized.len());
            for (idx, ids) in tokenized.iter().enumerate() {
                let start = idx * out_dim;
                out.push((flat[start..start + out_dim].to_vec(), ids.len()));
            }
            return Ok(out);
        }

        let seq_refs: Vec<(&[u32], &[u32])> = tokenized
            .iter()
            .zip(type_ids_list.iter())
            .map(|(ids, tys)| (ids.as_slice(), tys.as_slice()))
            .collect();
        let hidden = self.forward_hidden_batch(device, &seq_refs)?;
        let h = self.arch.hidden_size;
        let mut out = Vec::with_capacity(texts.len());
        let mut tok_offset = 0usize;
        for ids in &tokenized {
            let seq = ids.len();
            let mut pooled = vec![0.0f32; h];
            for s in 0..seq {
                let row = &hidden[(tok_offset + s) * h..(tok_offset + s + 1) * h];
                for (acc, &val) in pooled.iter_mut().zip(row.iter()) {
                    *acc += val;
                }
            }
            tok_offset += seq;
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
            out.push((pooled, seq));
        }
        Ok(out)
    }

    /// Computes Cross-Encoder relevance score (`sigmoid(logit)`) for `(query, document)`.
    pub fn rerank_score(
        &self,
        device: &HalDevice,
        query: &str,
        document: &str,
    ) -> Result<(f32, usize), InferError> {
        let (mut scores, total_toks) = self.rerank_batch_slices(device, query, &[document])?;
        let prob = scores
            .pop()
            .ok_or_else(|| InferError::InvalidRequest("empty rerank output".to_owned()))?;
        Ok((prob, total_toks))
    }

    /// Computes Cross-Encoder relevance scores for a batch of `(query, doc_i)` pairs in one packed forward pass.
    pub fn rerank_batch(
        &self,
        device: &HalDevice,
        query: &str,
        documents: &[String],
    ) -> Result<(Vec<f32>, usize), InferError> {
        let refs: Vec<&str> = documents.iter().map(String::as_str).collect();
        self.rerank_batch_slices(device, query, &refs)
    }

    pub fn rerank_batch_with_policy(
        &self,
        device: &HalDevice,
        query: &str,
        documents: &[String],
        _no_disk_cache: bool,
    ) -> Result<(Vec<f32>, usize), InferError> {
        self.rerank_batch(device, query, documents)
    }

    fn rerank_batch_slices(
        &self,
        device: &HalDevice,
        query: &str,
        documents: &[&str],
    ) -> Result<(Vec<f32>, usize), InferError> {
        HfTokenizer::validate_input_len(query)?;
        if documents.is_empty() {
            return Ok((Vec::new(), 0));
        }
        let max_len = self.effective_max_seq_len;

        let mut tokenized = Vec::with_capacity(documents.len());
        let mut type_ids_list = Vec::with_capacity(documents.len());
        let mut total_toks = 0usize;
        for &doc in documents {
            HfTokenizer::validate_input_len(doc)?;
            let (mut ids, mut type_ids) = self.tokenizer.encode_pair(query, doc, max_len);
            if ids.is_empty() {
                ids.push(self.tokenizer.pad_id());
                type_ids.push(0);
            }
            total_toks = total_toks.saturating_add(ids.len());
            tokenized.push(ids);
            type_ids_list.push(type_ids);
        }

        let num_docs = tokenized.len();
        let h = self.arch.hidden_size;
        let cls_vecs = if let EncoderBackend::GpuResident { graph, .. } = &self.backend {
            let seq_slices: Vec<&[u32]> = tokenized.iter().map(Vec::as_slice).collect();
            let type_slices: Vec<&[u32]> = type_ids_list.iter().map(Vec::as_slice).collect();
            run_gpu_encoder_chunks(
                graph,
                &seq_slices,
                Some(&type_slices),
                EncoderPoolMode::Cls,
                0,
            )?
        } else {
            let seq_refs: Vec<(&[u32], &[u32])> = tokenized
                .iter()
                .zip(type_ids_list.iter())
                .map(|(ids, tys)| (ids.as_slice(), tys.as_slice()))
                .collect();
            let hidden = self.forward_hidden_batch(device, &seq_refs)?;
            let mut cls_out = vec![0.0f32; num_docs * h];
            let mut tok_off = 0usize;
            for (idx, ids) in tokenized.iter().enumerate() {
                cls_out[idx * h..(idx + 1) * h]
                    .copy_from_slice(&hidden[tok_off * h..(tok_off + 1) * h]);
                tok_off += ids.len();
            }
            cls_out
        };

        let mut pooled = vec![0.0f32; num_docs * h];
        match &self.backend {
            EncoderBackend::ModernBert(mb) => {
                for i in 0..num_docs {
                    mb.pool_cls(
                        device,
                        &cls_vecs[i * h..(i + 1) * h],
                        &mut pooled[i * h..(i + 1) * h],
                    )?;
                }
            }
            EncoderBackend::Bert(bert) => {
                if let Some(pooler) = &bert.pooler {
                    pooler.forward_batch(device, num_docs, &cls_vecs, &mut pooled)?;
                    for v in &mut pooled {
                        *v = v.tanh();
                    }
                } else {
                    pooled.copy_from_slice(&cls_vecs);
                }
            }
            EncoderBackend::GpuResident {
                is_modernbert,
                bert_pooler,
                mb_head_dense,
                mb_head_norm,
                ..
            } => {
                if *is_modernbert {
                    modernbert::pool_cls_batch_with_head(
                        device,
                        modernbert::ModernBertHeadRef {
                            hidden_size: h,
                            rms_norm_eps: self.arch.rms_norm_eps,
                            head_dense: mb_head_dense.as_ref(),
                            head_norm: mb_head_norm.as_ref(),
                        },
                        num_docs,
                        &cls_vecs,
                        &mut pooled,
                    )?;
                } else if let Some(pooler) = bert_pooler {
                    pooler.forward_batch(device, num_docs, &cls_vecs, &mut pooled)?;
                    for v in &mut pooled {
                        *v = v.tanh();
                    }
                } else {
                    pooled.copy_from_slice(&cls_vecs);
                }
            }
        }

        let mut scores = Vec::with_capacity(num_docs);
        if let Some(cls) = &self.classifier {
            let out_dim = cls.out_dim();
            let mut logits = vec![0.0f32; num_docs * out_dim];
            cls.forward_batch(device, num_docs, &pooled, &mut logits)?;
            for i in 0..num_docs {
                let row = &logits[i * out_dim..(i + 1) * out_dim];
                let prob = if out_dim >= 2 {
                    rerank_yes_no_probability(row[1], row[0])
                } else {
                    let logit = row.first().copied().unwrap_or(0.0);
                    1.0 / (1.0 + (-logit).exp())
                };
                scores.push(prob);
            }
        } else {
            for i in 0..num_docs {
                let row = &pooled[i * h..(i + 1) * h];
                let logit = row.iter().sum::<f32>() / (h as f32);
                scores.push(1.0 / (1.0 + (-logit).exp()));
            }
        }
        Ok((scores, total_toks))
    }

    #[cfg(test)]
    fn forward_hidden_batch(
        &self,
        device: &HalDevice,
        seqs: &[(&[u32], &[u32])],
    ) -> Result<Vec<f32>, InferError> {
        self.forward_hidden_batch_inner(device, seqs)
    }

    #[cfg(not(test))]
    fn forward_hidden_batch(
        &self,
        device: &HalDevice,
        seqs: &[(&[u32], &[u32])],
    ) -> Result<Vec<f32>, InferError> {
        self.forward_hidden_batch_inner(device, seqs)
    }

    fn forward_hidden_batch_inner(
        &self,
        device: &HalDevice,
        seqs: &[(&[u32], &[u32])],
    ) -> Result<Vec<f32>, InferError> {
        let bert = match &self.backend {
            EncoderBackend::ModernBert(mb) => {
                let tok_seqs: Vec<&[u32]> = seqs.iter().map(|&(t, _)| t).collect();
                return mb.forward_hidden_batch(device, &tok_seqs);
            }
            EncoderBackend::Bert(bert) => bert,
            EncoderBackend::GpuResident { graph, .. } => {
                let seq_slices: Vec<&[u32]> = seqs.iter().map(|&(t, _)| t).collect();
                let type_slices: Vec<&[u32]> = seqs.iter().map(|&(_, ty)| ty).collect();
                return run_gpu_encoder_chunks(
                    graph,
                    &seq_slices,
                    Some(&type_slices),
                    EncoderPoolMode::RawAll,
                    0,
                );
            }
        };
        let total_toks: usize = seqs.iter().map(|(t, _)| t.len()).sum();
        if total_toks == 0 {
            return Ok(Vec::new());
        }
        let h = self.arch.hidden_size;
        let num_heads = self.arch.num_attention_heads;
        let head_dim = self.arch.head_dim;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let eps = self.arch.rms_norm_eps;
        let max_vid = self.arch.vocab_size.saturating_sub(1);
        let max_pid = bert.max_pos_rows.saturating_sub(1);
        let pos_offset = bert.pos_offset;
        let max_tid = self.arch.type_vocab_size.max(1) - 1;

        let mut seq_offsets = Vec::with_capacity(seqs.len());
        let mut flat_pos_type = Vec::with_capacity(total_toks);
        let mut cursor = 0usize;
        for &(toks, tys) in seqs {
            seq_offsets.push(cursor);
            for (local_pos, (&tok, &ty)) in toks.iter().zip(tys.iter()).enumerate() {
                flat_pos_type.push((tok, local_pos, ty));
            }
            cursor += toks.len();
        }

        let mut hidden = vec![0.0f32; total_toks * h];
        hidden
            .par_chunks_mut(h)
            .enumerate()
            .try_for_each(|(g_idx, dst_row)| -> Result<(), InferError> {
                let (tok, local_pos, ty) = flat_pos_type[g_idx];
                let wid = (tok as usize).min(max_vid);
                let pid = local_pos.saturating_add(pos_offset).min(max_pid);
                let w_slice = &bert.word_embeddings[wid * h..(wid + 1) * h];
                let p_slice = &bert.position_embeddings[pid * h..(pid + 1) * h];
                let mut sum_buf = vec![0.0f32; h];
                if let Some(tt_emb) = &bert.token_type_embeddings {
                    let tid = (ty as usize).min(max_tid);
                    let t_slice = &tt_emb[tid * h..(tid + 1) * h];
                    for i in 0..h {
                        sum_buf[i] = w_slice[i] + p_slice[i] + t_slice[i];
                    }
                } else {
                    for i in 0..h {
                        sum_buf[i] = w_slice[i] + p_slice[i];
                    }
                }
                device.layernorm_f32(
                    &sum_buf,
                    &bert.emb_ln_w,
                    Some(&bert.emb_ln_b),
                    eps,
                    dst_row,
                )?;
                Ok(())
            })?;

        let mut q = vec![0.0f32; total_toks * h];
        let mut k = vec![0.0f32; total_toks * h];
        let mut v = vec![0.0f32; total_toks * h];
        let mut head_ctx = vec![0.0f32; total_toks * h];
        let mut ctx = vec![0.0f32; total_toks * h];
        let mut attn_proj = vec![0.0f32; total_toks * h];
        let mut ffn_mid = vec![0.0f32; total_toks * self.arch.intermediate_size];
        let mut ffn_act = vec![0.0f32; total_toks * self.arch.intermediate_size];
        let mut ffn_proj = vec![0.0f32; total_toks * h];

        for layer in &bert.layers {
            layer.q.forward_batch(device, total_toks, &hidden, &mut q)?;
            layer.k.forward_batch(device, total_toks, &hidden, &mut k)?;
            layer.v.forward_batch(device, total_toks, &hidden, &mut v)?;

            {
                let mut tasks: Vec<(usize, usize, usize, &mut [f32])> =
                    Vec::with_capacity(seqs.len() * num_heads);
                let mut rest = head_ctx.as_mut_slice();
                for (b_idx, &(toks, _)) in seqs.iter().enumerate() {
                    let seq_b = toks.len();
                    let tok_off = seq_offsets[b_idx];
                    for head in 0..num_heads {
                        let (slice, next) = rest.split_at_mut(seq_b * head_dim);
                        rest = next;
                        tasks.push((tok_off, seq_b, head * head_dim, slice));
                    }
                }
                tasks.into_par_iter().try_for_each(
                    |(tok_off, seq_b, h_off, out_head_slice)| -> Result<(), InferError> {
                        let mut scores = vec![0.0f32; seq_b];
                        let mut probs = vec![0.0f32; seq_b];
                        for i in 0..seq_b {
                            let q_vec = &q[(tok_off + i) * h + h_off..(tok_off + i) * h + h_off + head_dim];
                            for (j, score_slot) in scores.iter_mut().enumerate().take(seq_b) {
                                let k_vec = &k[(tok_off + j) * h + h_off..(tok_off + j) * h + h_off + head_dim];
                                let mut dot = 0.0f32;
                                for d in 0..head_dim {
                                    dot += q_vec[d] * k_vec[d];
                                }
                                *score_slot = dot * scale;
                            }
                            device.softmax_f32(&scores, &mut probs)?;
                            let out_vec = &mut out_head_slice[i * head_dim..(i + 1) * head_dim];
                            out_vec.fill(0.0);
                            for (j, &p) in probs.iter().enumerate().take(seq_b) {
                                let v_vec = &v[(tok_off + j) * h + h_off..(tok_off + j) * h + h_off + head_dim];
                                for d in 0..head_dim {
                                    out_vec[d] += p * v_vec[d];
                                }
                            }
                        }
                        Ok(())
                    },
                )?;
            }

            {
                let mut ctx_rest = ctx.as_mut_slice();
                let mut hctx_rest = head_ctx.as_slice();
                for &(toks, _) in seqs {
                    let seq_b = toks.len();
                    let (ctx_b, c_next) = ctx_rest.split_at_mut(seq_b * h);
                    ctx_rest = c_next;
                    let (hctx_b, h_next) = hctx_rest.split_at(seq_b * h);
                    hctx_rest = h_next;
                    ctx_b.par_chunks_mut(h).enumerate().for_each(|(i, dst_row)| {
                        for head in 0..num_heads {
                            let src = &hctx_b[(head * seq_b + i) * head_dim..(head * seq_b + i + 1) * head_dim];
                            dst_row[head * head_dim..(head + 1) * head_dim].copy_from_slice(src);
                        }
                    });
                }
            }

            layer.attn_out.forward_batch(device, total_toks, &ctx, &mut attn_proj)?;
            add_residual_and_layernorm_parallel(
                device,
                &mut hidden,
                &attn_proj,
                &layer.attn_ln_w,
                &layer.attn_ln_b,
                eps,
                h,
            )?;

            layer.ffn_inter.forward_batch(device, total_toks, &hidden, &mut ffn_mid)?;
            device.gelu_f32(&ffn_mid, &mut ffn_act)?;
            layer.ffn_out.forward_batch(device, total_toks, &ffn_act, &mut ffn_proj)?;

            add_residual_and_layernorm_parallel(
                device,
                &mut hidden,
                &ffn_proj,
                &layer.ffn_ln_w,
                &layer.ffn_ln_b,
                eps,
                h,
            )?;
        }
        Ok(hidden)
    }
}

#[derive(Debug, Default)]
struct EncoderPosMetadata {
    config_model_type: Option<String>,
    config_architectures: Vec<String>,
    config_pad_token_id: Option<usize>,
    gguf_arch: Option<String>,
    gguf_name: Option<String>,
    gguf_basename: Option<String>,
    gguf_pad_token_id: Option<usize>,
}

fn is_roberta_family_identifier(raw: &str) -> bool {
    let lower = raw.trim().to_ascii_lowercase();
    if lower.is_empty() {
        return false;
    }
    lower.contains("roberta")
        || lower.contains("xlm-r")
        || lower.contains("xlmr")
        || lower.contains("camembert")
        || lower.contains("bge-m3")
        || lower.contains("bge_m3")
        || lower.contains("bge-reranker-v2-m3")
        || lower.contains("bge_reranker_v2_m3")
}

fn read_encoder_pos_metadata(model_dir: &Path, store: &SafeTensorsStore) -> EncoderPosMetadata {
    let mut meta = EncoderPosMetadata::default();
    let cfg_path = if model_dir.is_dir() {
        Some(model_dir.join("config.json"))
    } else {
        model_dir.parent().map(|p| p.join("config.json"))
    };
    if let Some(path) = cfg_path
        && path.is_file()
        && let Ok(raw) = std::fs::read_to_string(&path)
        && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
    {
        meta.config_model_type = val
            .get("model_type")
            .and_then(serde_json::Value::as_str)
            .map(str::to_owned);
        if let Some(arr) = val.get("architectures").and_then(serde_json::Value::as_array) {
            meta.config_architectures = arr
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(str::to_owned)
                .collect();
        }
        meta.config_pad_token_id = val
            .get("pad_token_id")
            .and_then(serde_json::Value::as_u64)
            .and_then(|v| usize::try_from(v).ok());
    }
    if let Some(gguf) = store.gguf_store() {
        meta.gguf_arch = gguf
            .metadata
            .get("general.architecture")
            .and_then(GgufValue::as_str)
            .map(str::to_owned);
        meta.gguf_name = gguf
            .metadata
            .get("general.name")
            .and_then(GgufValue::as_str)
            .map(str::to_owned);
        meta.gguf_basename = gguf
            .metadata
            .get("general.basename")
            .and_then(GgufValue::as_str)
            .map(str::to_owned);
        meta.gguf_pad_token_id = gguf
            .metadata
            .get("tokenizer.ggml.padding_token_id")
            .and_then(GgufValue::as_usize);
    }
    meta
}

fn resolve_bert_pos_offset(
    arch: &ModelArchConfig,
    prefix: &str,
    pos_rows: usize,
    meta: &EncoderPosMetadata,
) -> usize {
    let is_roberta_family = is_roberta_family_identifier(&arch.model_type)
        || meta
            .config_model_type
            .as_deref()
            .is_some_and(is_roberta_family_identifier)
        || meta
            .config_architectures
            .iter()
            .any(|a| is_roberta_family_identifier(a))
        || meta
            .gguf_arch
            .as_deref()
            .is_some_and(is_roberta_family_identifier)
        || meta
            .gguf_name
            .as_deref()
            .is_some_and(is_roberta_family_identifier)
        || meta
            .gguf_basename
            .as_deref()
            .is_some_and(is_roberta_family_identifier)
        || prefix == "roberta."
        || matches!(arch.max_position_embeddings, 514 | 8194)
        || matches!(pos_rows, 514 | 8194);
    if is_roberta_family {
        let pad_id = meta
            .config_pad_token_id
            .or(meta.gguf_pad_token_id)
            .unwrap_or(1);
        pad_id.saturating_add(1)
    } else {
        0
    }
}

fn detect_bert_weight_prefix(
    store: &SafeTensorsStore,
    arch: &ModelArchConfig,
) -> Result<&'static str, InferError> {
    for candidate in ["bert.", "roberta.", ""] {
        let has_word = store.contains(&format!("{candidate}embeddings.word_embeddings.weight"));
        let has_pos = store.contains(&format!("{candidate}embeddings.position_embeddings.weight"));
        let has_layer0 = store.contains(&format!(
            "{candidate}encoder.layer.0.attention.self.query.weight"
        ));
        if has_word && has_pos && has_layer0 {
            return Ok(candidate);
        }
    }
    Err(InferError::UnsupportedArchitecture(format!(
        "unsupported bidirectional encoder architecture '{}': expected ModernBERT or BERT/RoBERTa/XLM-R weights",
        arch.model_type
    )))
}

pub(super) struct LoadedLinearF32 {
    pub(super) out_dim: usize,
    pub(super) in_dim: usize,
    pub(super) weights: Vec<f32>,
    pub(super) bias: Option<Vec<f32>>,
}

pub(super) fn read_linear_f32(
    store: &SafeTensorsStore,
    prefix: &str,
) -> Result<LoadedLinearF32, InferError> {
    let weight_name = format!("{prefix}.weight");
    let bias_name = format!("{prefix}.bias");
    let bias = if store.contains(&bias_name) {
        Some(store.read_f32(&bias_name)?.1)
    } else {
        None
    };
    let (shape, weights) = store.read_f32(&weight_name)?;
    if shape.len() != 2 {
        return Err(InferError::InvalidArtifact(format!(
            "expected 2D weight for {weight_name}, got {shape:?}"
        )));
    }
    Ok(LoadedLinearF32 {
        out_dim: shape[0],
        in_dim: shape[1],
        weights,
        bias,
    })
}

fn run_gpu_encoder_chunks(
    graph: &GpuEncoderGraph,
    seqs: &[&[u32]],
    type_seqs: Option<&[&[u32]]>,
    pool_mode: EncoderPoolMode,
    target_dims: usize,
) -> Result<Vec<f32>, InferError> {
    if seqs.is_empty() {
        return Ok(Vec::new());
    }
    let mut all_out = Vec::new();
    let mut idx = 0usize;
    while idx < seqs.len() {
        let start_idx = idx;
        let mut chunk_toks = 0usize;
        while idx < seqs.len() {
            let len = seqs[idx].len();
            if idx > start_idx && chunk_toks + len > MAX_GPU_ENCODER_CHUNK_TOKENS {
                break;
            }
            chunk_toks += len;
            idx += 1;
        }
        let mut flat_ids = Vec::with_capacity(chunk_toks);
        let mut flat_types = if type_seqs.is_some() {
            Some(Vec::with_capacity(chunk_toks))
        } else {
            None
        };
        let mut seq_offsets = Vec::with_capacity((idx - start_idx) + 1);
        seq_offsets.push(0u32);
        for s in start_idx..idx {
            flat_ids.extend_from_slice(seqs[s]);
            if let (Some(dst), Some(ts)) = (&mut flat_types, type_seqs) {
                dst.extend_from_slice(ts[s]);
            }
            let off = u32::try_from(flat_ids.len())
                .map_err(|_| InferError::InvalidRequest("encoder batch token count overflows u32".to_owned()))?;
            seq_offsets.push(off);
        }
        let chunk_out = graph
            .forward_batch(
                &flat_ids,
                flat_types.as_deref(),
                &seq_offsets,
                pool_mode,
                target_dims,
            )
            .map_err(InferError::from)?;
        all_out.extend_from_slice(&chunk_out);
    }
    Ok(all_out)
}

#[expect(clippy::too_many_arguments)]
fn build_bert_gpu_graph_from_store(
    store: &SafeTensorsStore,
    device: &HalDevice,
    arch: &ModelArchConfig,
    prefix: &str,
    word_embeddings: &[f32],
    position_embeddings: &[f32],
    max_pos_rows: usize,
    pos_offset: usize,
    token_type_embeddings: Option<&[f32]>,
    emb_ln_w: &[f32],
    emb_ln_b: &[f32],
) -> Result<GpuEncoderGraph, InferError> {
    struct HostBertGpuLayer {
        inter_dim: usize,
        qkv_w: Vec<f32>,
        qkv_b: Option<Vec<f32>>,
        o_w: Vec<f32>,
        o_b: Option<Vec<f32>>,
        attn_ln_w: Vec<f32>,
        attn_ln_b: Vec<f32>,
        ffn1_w: Vec<f32>,
        ffn1_b: Option<Vec<f32>>,
        ffn2_w: Vec<f32>,
        ffn2_b: Option<Vec<f32>>,
        ffn_ln_w: Vec<f32>,
        ffn_ln_b: Vec<f32>,
    }

    let h = arch.hidden_size;
    let num_layers = arch.num_hidden_layers;
    let mut host_layers = Vec::with_capacity(num_layers);

    for idx in 0..num_layers {
        let lp = format!("{prefix}encoder.layer.{idx}");
        let q = read_linear_f32(store, &format!("{lp}.attention.self.query"))?;
        let mut qkv_w = Vec::with_capacity(q.weights.len().saturating_mul(3));
        qkv_w.extend_from_slice(&q.weights);
        let (q_out, q_in, q_b) = (q.out_dim, q.in_dim, q.bias);
        drop(q.weights);

        let k = read_linear_f32(store, &format!("{lp}.attention.self.key"))?;
        qkv_w.extend_from_slice(&k.weights);
        let (k_out, k_in, k_b) = (k.out_dim, k.in_dim, k.bias);
        drop(k.weights);

        let v = read_linear_f32(store, &format!("{lp}.attention.self.value"))?;
        qkv_w.extend_from_slice(&v.weights);
        let (v_out, v_in, v_b) = (v.out_dim, v.in_dim, v.bias);
        drop(v.weights);

        if q_out != h || q_in != h || k_out != h || k_in != h || v_out != h || v_in != h {
            return Err(InferError::InvalidArtifact(format!(
                "unexpected BERT QKV shapes at layer {idx}: Q[{q_out},{q_in}] K[{k_out},{k_in}] V[{v_out},{v_in}], expected [{h},{h}]"
            )));
        }

        let qkv_b = if q_b.is_some() || k_b.is_some() || v_b.is_some() {
            let mut qb = vec![0.0f32; 3 * h];
            if let Some(b) = q_b {
                if b.len() < h {
                    return Err(InferError::InvalidArtifact(format!(
                        "BERT layer {idx} query bias len {} < {h}",
                        b.len()
                    )));
                }
                qb[..h].copy_from_slice(&b[..h]);
            }
            if let Some(b) = k_b {
                if b.len() < h {
                    return Err(InferError::InvalidArtifact(format!(
                        "BERT layer {idx} key bias len {} < {h}",
                        b.len()
                    )));
                }
                qb[h..2 * h].copy_from_slice(&b[..h]);
            }
            if let Some(b) = v_b {
                if b.len() < h {
                    return Err(InferError::InvalidArtifact(format!(
                        "BERT layer {idx} value bias len {} < {h}",
                        b.len()
                    )));
                }
                qb[2 * h..3 * h].copy_from_slice(&b[..h]);
            }
            Some(qb)
        } else {
            None
        };

        let attn_out = read_linear_f32(store, &format!("{lp}.attention.output.dense"))?;
        let (_, attn_ln_w) =
            read_ln_param(store, &format!("{lp}.attention.output.LayerNorm"), true)?;
        let (_, attn_ln_b) =
            read_ln_param(store, &format!("{lp}.attention.output.LayerNorm"), false)?;
        let ffn_inter = read_linear_f32(store, &format!("{lp}.intermediate.dense"))?;
        let ffn_out = read_linear_f32(store, &format!("{lp}.output.dense"))?;
        let (_, ffn_ln_w) = read_ln_param(store, &format!("{lp}.output.LayerNorm"), true)?;
        let (_, ffn_ln_b) = read_ln_param(store, &format!("{lp}.output.LayerNorm"), false)?;

        host_layers.push(HostBertGpuLayer {
            inter_dim: ffn_inter.out_dim,
            qkv_w,
            qkv_b,
            o_w: attn_out.weights,
            o_b: attn_out.bias,
            attn_ln_w,
            attn_ln_b,
            ffn1_w: ffn_inter.weights,
            ffn1_b: ffn_inter.bias,
            ffn2_w: ffn_out.weights,
            ffn2_b: ffn_out.bias,
            ffn_ln_w,
            ffn_ln_b,
        });
    }

    let layer_refs: Vec<EncoderLayerRef<'_>> = host_layers
        .iter()
        .map(|layer| EncoderLayerRef {
            is_global: true,
            sliding_window: 0,
            inter_dim: layer.inter_dim,
            rope_theta: 0.0,
            attn_norm_w: None,
            attn_norm_b: None,
            qkv_w: &layer.qkv_w,
            qkv_b: layer.qkv_b.as_deref(),
            o_w: &layer.o_w,
            o_b: layer.o_b.as_deref(),
            attn_out_ln_w: Some(&layer.attn_ln_w),
            attn_out_ln_b: Some(&layer.attn_ln_b),
            mlp_norm_w: None,
            mlp_norm_b: None,
            ffn1_w: &layer.ffn1_w,
            ffn1_b: layer.ffn1_b.as_deref(),
            ffn2_w: &layer.ffn2_w,
            ffn2_b: layer.ffn2_b.as_deref(),
            ffn_out_ln_w: Some(&layer.ffn_ln_w),
            ffn_out_ln_b: Some(&layer.ffn_ln_b),
        })
        .collect();

    let type_vocab_size = token_type_embeddings.map_or(0, |te| te.len() / h.max(1));
    let cfg = EncoderGraphConfig {
        arch_kind: EncoderArchKind::Bert,
        vocab_size: arch.vocab_size,
        hidden_size: h,
        num_layers,
        num_q_heads: arch.num_attention_heads,
        num_kv_heads: arch.num_attention_heads,
        head_dim: arch.head_dim,
        max_pos: max_pos_rows,
        pos_offset,
        type_vocab_size,
        eps: arch.rms_norm_eps,
        word_emb: word_embeddings,
        pos_emb: Some(position_embeddings),
        type_emb: token_type_embeddings,
        emb_ln_w,
        emb_ln_b: Some(emb_ln_b),
        final_ln_w: None,
        final_ln_b: None,
    };

    GpuEncoderGraph::create(device, &cfg, &layer_refs).map_err(InferError::from)
}

fn add_residual_and_layernorm_parallel(
    device: &HalDevice,
    hidden: &mut [f32],
    residual: &[f32],
    ln_w: &[f32],
    ln_b: &[f32],
    eps: f32,
    h: usize,
) -> Result<(), InferError> {
    hidden
        .par_chunks_mut(h)
        .zip(residual.par_chunks(h))
        .try_for_each(|(row_h, row_r)| -> Result<(), InferError> {
            let mut sum_buf = vec![0.0f32; h];
            for i in 0..h {
                sum_buf[i] = row_h[i] + row_r[i];
            }
            device.layernorm_f32(&sum_buf, ln_w, Some(ln_b), eps, row_h)?;
            Ok(())
        })
}

pub(super) fn load_linear(
    store: &SafeTensorsStore,
    device: &HalDevice,
    prefix: &str,
    quant: QuantizationMode,
) -> Result<LinearLayer, InferError> {
    let weight_name = format!("{prefix}.weight");
    let bias_name = format!("{prefix}.bias");
    let bias = if store.contains(&bias_name) {
        Some(store.read_f32(&bias_name)?.1)
    } else {
        None
    };
    if quant == QuantizationMode::GgufNative
        && let Some(view) = store.ggml_2d_view(&weight_name)
    {
        return Ok(LinearLayer::from_ggml_view(device, view, bias));
    }
    let (shape, weights) = store.read_f32(&weight_name)?;
    if shape.len() != 2 {
        return Err(InferError::InvalidArtifact(format!(
            "expected 2D weight for {weight_name}, got {shape:?}"
        )));
    }
    // For encoder models (e.g. bge-m3 Q8_0 GGUF / Safetensors) in Auto mode, keep native F32
    // so forward_batch dispatches directly to Accelerate cblas_sgemm / GPU SGEMM with zero
    // WHT rotation or tile dequantization overhead and zero precision loss.
    let effective_quant = if quant == QuantizationMode::Auto {
        QuantizationMode::Float
    } else {
        quant
    };
    LinearLayer::from_f32(device, shape[0], shape[1], weights, bias, effective_quant)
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

    #[test]
    fn bert_embed_batch_matches_single_embed_and_auto_keeps_f32_storage()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::runtime::linear::LinearStorage;
        use prism_protocol::AccelBackend;

        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let cfg = r#"{
            "model_type": "bert",
            "architectures": ["BertModel"],
            "vocab_size": 16,
            "hidden_size": 8,
            "intermediate_size": 16,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "layer_norm_eps": 1e-5,
            "max_position_embeddings": 64,
            "type_vocab_size": 2
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "special": true},
                {"id": 1, "content": "[CLS]", "special": true},
                {"id": 2, "content": "[SEP]", "special": true}
            ],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "vocab": {
                    "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                    "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9
                }
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;

        let make_f32 = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 17 + seed * 31) % 23) as f32 - 11.0) * 0.04)
                .collect()
        };
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("bert.embeddings.word_embeddings.weight".to_owned(), vec![16, 8], make_f32(128, 1)),
            ("bert.embeddings.position_embeddings.weight".to_owned(), vec![64, 8], make_f32(512, 2)),
            ("bert.embeddings.token_type_embeddings.weight".to_owned(), vec![2, 8], make_f32(16, 3)),
            ("bert.embeddings.LayerNorm.weight".to_owned(), vec![8], vec![1.0; 8]),
            ("bert.embeddings.LayerNorm.bias".to_owned(), vec![8], vec![0.0; 8]),
        ];
        for idx in 0..2 {
            let lp = format!("bert.encoder.layer.{idx}");
            for proj in [
                "attention.self.query",
                "attention.self.key",
                "attention.self.value",
                "attention.output.dense",
            ] {
                tensors.push((format!("{lp}.{proj}.weight"), vec![8, 8], make_f32(64, idx * 10 + 4)));
                tensors.push((format!("{lp}.{proj}.bias"), vec![8], make_f32(8, idx * 10 + 5)));
            }
            tensors.push((format!("{lp}.attention.output.LayerNorm.weight"), vec![8], vec![1.0; 8]));
            tensors.push((format!("{lp}.attention.output.LayerNorm.bias"), vec![8], vec![0.0; 8]));
            tensors.push((format!("{lp}.intermediate.dense.weight"), vec![16, 8], make_f32(128, idx * 10 + 6)));
            tensors.push((format!("{lp}.intermediate.dense.bias"), vec![16], make_f32(16, idx * 10 + 7)));
            tensors.push((format!("{lp}.output.dense.weight"), vec![8, 16], make_f32(128, idx * 10 + 8)));
            tensors.push((format!("{lp}.output.dense.bias"), vec![8], make_f32(8, idx * 10 + 9)));
            tensors.push((format!("{lp}.output.LayerNorm.weight"), vec![8], vec![1.0; 8]));
            tensors.push((format!("{lp}.output.LayerNorm.bias"), vec![8], vec![0.0; 8]));
        }

        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in &tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert(name.clone(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), file_bytes)?;

        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = crate::placement::config::ModelArchConfig::from_model_dir(dir)?;
        let model = BertEncoderModel::load(&dev, dir, arch, QuantizationMode::Auto)?;
        if let EncoderBackend::Bert(bert) = &model.backend {
            assert!(matches!(bert.layers[0].q.storage, LinearStorage::F32 { .. }));
        } else {
            return Err("expected Bert backend".into());
        }

        let texts = vec![
            "a b".to_owned(),
            "a b c d e".to_owned(),
            "c d".to_owned(),
            "b c d e f".to_owned(),
        ];
        let batched = model.embed_batch(&dev, &texts, None)?;
        assert_eq!(batched.len(), texts.len());
        for (text, (b_vec, b_toks)) in texts.iter().zip(batched.iter()) {
            let (s_vec, s_toks) = model.embed(&dev, text, None)?;
            assert_eq!(*b_toks, s_toks);
            let dot: f32 = b_vec.iter().zip(s_vec.iter()).map(|(x, y)| x * y).sum();
            assert!(
                dot > 0.9999,
                "expected cosine similarity > 0.9999 for '{text}', got {dot}"
            );
        }
        Ok(())
    }

    #[test]
    fn bert_gpu_encoder_graph_matches_cpu_reference_embed_and_rerank()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_protocol::AccelBackend;

        let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;
        if !auto_dev.supports_encoder_graph() {
            return Ok(());
        }
        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;

        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let cfg = r#"{
            "model_type": "xlm-roberta",
            "architectures": ["XLMRobertaModel"],
            "vocab_size": 32,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 3,
            "num_attention_heads": 4,
            "layer_norm_eps": 1e-5,
            "max_position_embeddings": 128,
            "type_vocab_size": 2
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 0, "content": "[PAD]", "special": true},
                {"id": 1, "content": "[CLS]", "special": true},
                {"id": 2, "content": "[SEP]", "special": true}
            ],
            "model": {
                "type": "WordPiece",
                "unk_token": "[UNK]",
                "vocab": {
                    "[PAD]": 0, "[CLS]": 1, "[SEP]": 2, "[UNK]": 3,
                    "a": 4, "b": 5, "c": 6, "d": 7, "e": 8, "f": 9
                }
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;

        let make_f32 = |len: usize, seed: usize| -> Vec<f32> {
            (0..len)
                .map(|i| (((i * 17 + seed * 31) % 23) as f32 - 11.0) * 0.035)
                .collect()
        };
        let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
            ("roberta.embeddings.word_embeddings.weight".to_owned(), vec![32, 16], make_f32(32 * 16, 1)),
            ("roberta.embeddings.position_embeddings.weight".to_owned(), vec![128, 16], make_f32(128 * 16, 2)),
            ("roberta.embeddings.token_type_embeddings.weight".to_owned(), vec![2, 16], make_f32(2 * 16, 3)),
            ("roberta.embeddings.LayerNorm.weight".to_owned(), vec![16], vec![1.0; 16]),
            ("roberta.embeddings.LayerNorm.bias".to_owned(), vec![16], make_f32(16, 4)),
        ];
        for idx in 0..3 {
            let lp = format!("roberta.encoder.layer.{idx}");
            for (p_idx, proj) in [
                "attention.self.query",
                "attention.self.key",
                "attention.self.value",
                "attention.output.dense",
            ]
            .iter()
            .enumerate()
            {
                tensors.push((format!("{lp}.{proj}.weight"), vec![16, 16], make_f32(16 * 16, idx * 20 + p_idx * 2 + 5)));
                tensors.push((format!("{lp}.{proj}.bias"), vec![16], make_f32(16, idx * 20 + p_idx * 2 + 6)));
            }
            tensors.push((format!("{lp}.attention.output.LayerNorm.weight"), vec![16], vec![1.0; 16]));
            tensors.push((format!("{lp}.attention.output.LayerNorm.bias"), vec![16], make_f32(16, idx * 20 + 13)));
            tensors.push((format!("{lp}.intermediate.dense.weight"), vec![32, 16], make_f32(32 * 16, idx * 20 + 14)));
            tensors.push((format!("{lp}.intermediate.dense.bias"), vec![32], make_f32(32, idx * 20 + 15)));
            tensors.push((format!("{lp}.output.dense.weight"), vec![16, 32], make_f32(16 * 32, idx * 20 + 16)));
            tensors.push((format!("{lp}.output.dense.bias"), vec![16], make_f32(16, idx * 20 + 17)));
            tensors.push((format!("{lp}.output.LayerNorm.weight"), vec![16], vec![1.0; 16]));
            tensors.push((format!("{lp}.output.LayerNorm.bias"), vec![16], make_f32(16, idx * 20 + 18)));
        }
        tensors.push(("roberta.pooler.dense.weight".to_owned(), vec![16, 16], make_f32(16 * 16, 90)));
        tensors.push(("roberta.pooler.dense.bias".to_owned(), vec![16], make_f32(16, 91)));
        tensors.push(("classifier.weight".to_owned(), vec![2, 16], make_f32(2 * 16, 92)));
        tensors.push(("classifier.bias".to_owned(), vec![2], make_f32(2, 93)));

        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in &tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(shape.iter().map(|&d| serde_json::Value::from(d)).collect()),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert(name.clone(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(dir.join("model.safetensors"), file_bytes)?;

        let arch = crate::placement::config::ModelArchConfig::from_model_dir(dir)?;
        let cpu_model = BertEncoderModel::load_cpu_reference(&cpu_dev, dir, arch.clone(), QuantizationMode::Float)?;
        let gpu_model = BertEncoderModel::load(&auto_dev, dir, arch, QuantizationMode::Auto)?;
        assert!(matches!(gpu_model.backend, EncoderBackend::GpuResident { .. }));

        // Variable-length texts including 3, 17, 64, and 1 tokens
        let mut texts: Vec<String> = [("a", 1usize), ("a", 15usize), ("b", 62usize)]
            .into_iter()
            .map(|(tok, count)| vec![tok; count].join(" "))
            .collect();
        texts.push(String::new()); // 1 pad token!

        let cpu_embs = cpu_model.embed_batch(&cpu_dev, &texts, None)?;
        let gpu_embs = gpu_model.embed_batch(&auto_dev, &texts, None)?;
        assert_eq!(cpu_embs.len(), gpu_embs.len());
        for (idx, ((cv, clen), (gv, glen))) in cpu_embs.iter().zip(gpu_embs.iter()).enumerate() {
            assert_eq!(clen, glen);
            let cos: f32 = cv.iter().zip(gv.iter()).map(|(x, y)| x * y).sum();
            let max_diff = cv
                .iter()
                .zip(gv.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            eprintln!("BERT seq[{idx}] len={clen}: cos={cos:.7}, max_abs_diff={max_diff:.7}");
            assert!(cos >= 0.9995, "BERT seq {idx} cos={cos} < 0.9995");
            assert!(max_diff < 1e-2, "BERT seq {idx} max_diff={max_diff} >= 1e-2");
        }

        // Matryoshka truncation
        let cpu_mat = cpu_model.embed_batch(&cpu_dev, &texts, Some(8))?;
        let gpu_mat = gpu_model.embed_batch(&auto_dev, &texts, Some(8))?;
        for (idx, ((cv, _), (gv, _))) in cpu_mat.iter().zip(gpu_mat.iter()).enumerate() {
            assert_eq!(gv.len(), 8);
            let cos: f32 = cv.iter().zip(gv.iter()).map(|(x, y)| x * y).sum();
            assert!(cos >= 0.9995, "BERT matryoshka seq {idx} cos={cos} < 0.9995");
        }

        // Batched rerank vs CPU single rerank_score (CLS + pooler + classifier)
        let docs = vec![
            "b c d".to_owned(),
            "a b c d e f".to_owned(),
            "e f".to_owned(),
            "d".to_owned(),
        ];
        let (gpu_scores, gpu_toks) = gpu_model.rerank_batch(&auto_dev, "a b", &docs)?;
        let mut cpu_toks = 0usize;
        for (idx, doc) in docs.iter().enumerate() {
            let (cs, ct) = cpu_model.rerank_score(&cpu_dev, "a b", doc)?;
            cpu_toks += ct;
            let diff = (gpu_scores[idx] - cs).abs();
            eprintln!("BERT rerank[{idx}]: cpu={cs:.6}, gpu={:.6}, diff={diff:.7}", gpu_scores[idx]);
            assert!(diff < 1e-2, "BERT rerank[{idx}] diff={diff} >= 1e-2");
        }
        assert_eq!(gpu_toks, cpu_toks);

        // Raw hidden parity for exact 1-token sequence
        let h_cpu = cpu_model.forward_hidden_batch(&cpu_dev, &[(&[4u32], &[0u32]), (&[4, 5, 6], &[0, 0, 1])])?;
        let h_gpu = gpu_model.forward_hidden_batch(&auto_dev, &[(&[4u32], &[0u32]), (&[4, 5, 6], &[0, 0, 1])])?;
        assert_eq!(h_cpu.len(), h_gpu.len());
        let raw_diff = h_cpu
            .iter()
            .zip(h_gpu.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(raw_diff < 1e-2, "BERT raw_diff={raw_diff} >= 1e-2");
        Ok(())
    }

    fn write_test_safetensors(
        path: &Path,
        tensors: &[(String, Vec<usize>, Vec<f32>)],
    ) -> Result<(), Box<dyn std::error::Error>> {
        let mut header = serde_json::Map::new();
        let mut payload = Vec::new();
        for (name, shape, data) in tensors {
            let start = payload.len() as u64;
            for &v in data {
                payload.extend_from_slice(&v.to_le_bytes());
            }
            let end = payload.len() as u64;
            let mut entry = serde_json::Map::new();
            entry.insert("dtype".to_owned(), serde_json::Value::String("F32".to_owned()));
            entry.insert(
                "shape".to_owned(),
                serde_json::Value::Array(
                    shape.iter().map(|&d| serde_json::Value::from(d)).collect(),
                ),
            );
            entry.insert(
                "data_offsets".to_owned(),
                serde_json::Value::Array(vec![start.into(), end.into()]),
            );
            header.insert(name.clone(), serde_json::Value::Object(entry));
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header))?;
        let mut file_bytes = Vec::with_capacity(8 + header_bytes.len() + payload.len());
        file_bytes.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        file_bytes.extend_from_slice(&header_bytes);
        file_bytes.extend_from_slice(&payload);
        std::fs::write(path, file_bytes)?;
        Ok(())
    }

    #[test]
    fn roberta_xlmr_pos_offset_matches_hand_calculated_truth_on_cpu_and_gpu()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_protocol::AccelBackend;

        let cpu_dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let auto_dev = HalDevice::initialize(AccelBackend::Auto, None)?;

        let tok = r#"{
            "added_tokens": [
                {"id": 0, "content": "<s>", "special": true},
                {"id": 1, "content": "<pad>", "special": true},
                {"id": 2, "content": "</s>", "special": true}
            ],
            "model": {
                "type": "WordPiece",
                "unk_token": "<unk>",
                "vocab": {
                    "<s>": 0, "<pad>": 1, "</s>": 2, "<unk>": 3,
                    "a": 4, "b": 5, "c": 6
                }
            }
        }"#;

        // Distinct position_embeddings rows:
        // rows 0..2 carry unmistakable negative-first patterns if pos_offset=0 were erroneously used;
        // rows 2..5 carry zero-mean, variance-3 one-hot-shifted patterns whose LayerNorm output is
        // analytically [+sqrt(3), -1/sqrt(3), -1/sqrt(3), -1/sqrt(3)] rotated by position.
        let mut pos_emb = vec![0.0f32; 16 * 4];
        pos_emb[0..4].copy_from_slice(&[-10.0, 10.0, -10.0, 10.0]);
        pos_emb[4..8].copy_from_slice(&[-10.0, -10.0, 10.0, 10.0]);
        pos_emb[8..12].copy_from_slice(&[3.0, -1.0, -1.0, -1.0]);
        pos_emb[12..16].copy_from_slice(&[-1.0, 3.0, -1.0, -1.0]);
        pos_emb[16..20].copy_from_slice(&[-1.0, -1.0, 3.0, -1.0]);

        let build_zero_proj_model = |dir: &Path, model_type: &str, prefix: &str, pad_id: usize|
         -> Result<(), Box<dyn std::error::Error>> {
            let cfg = format!(
                r#"{{
                    "model_type": "{model_type}",
                    "vocab_size": 8,
                    "hidden_size": 4,
                    "intermediate_size": 4,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 1,
                    "layer_norm_eps": 1e-5,
                    "max_position_embeddings": 16,
                    "pad_token_id": {pad_id},
                    "type_vocab_size": 1
                }}"#
            );
            std::fs::write(dir.join("config.json"), cfg)?;
            std::fs::write(dir.join("tokenizer.json"), tok)?;

            let lp = format!("{prefix}encoder.layer.0");
            let tensors = vec![
                (format!("{prefix}embeddings.word_embeddings.weight"), vec![8, 4], vec![0.0; 32]),
                (format!("{prefix}embeddings.position_embeddings.weight"), vec![16, 4], pos_emb.clone()),
                (format!("{prefix}embeddings.token_type_embeddings.weight"), vec![1, 4], vec![0.0; 4]),
                (format!("{prefix}embeddings.LayerNorm.weight"), vec![4], vec![1.0; 4]),
                (format!("{prefix}embeddings.LayerNorm.bias"), vec![4], vec![0.0; 4]),
                (format!("{lp}.attention.self.query.weight"), vec![4, 4], vec![0.0; 16]),
                (format!("{lp}.attention.self.query.bias"), vec![4], vec![0.0; 4]),
                (format!("{lp}.attention.self.key.weight"), vec![4, 4], vec![0.0; 16]),
                (format!("{lp}.attention.self.key.bias"), vec![4], vec![0.0; 4]),
                (format!("{lp}.attention.self.value.weight"), vec![4, 4], vec![0.0; 16]),
                (format!("{lp}.attention.self.value.bias"), vec![4], vec![0.0; 4]),
                (format!("{lp}.attention.output.dense.weight"), vec![4, 4], vec![0.0; 16]),
                (format!("{lp}.attention.output.dense.bias"), vec![4], vec![0.0; 4]),
                (format!("{lp}.attention.output.LayerNorm.weight"), vec![4], vec![1.0; 4]),
                (format!("{lp}.attention.output.LayerNorm.bias"), vec![4], vec![0.0; 4]),
                (format!("{lp}.intermediate.dense.weight"), vec![4, 4], vec![0.0; 16]),
                (format!("{lp}.intermediate.dense.bias"), vec![4], vec![0.0; 4]),
                (format!("{lp}.output.dense.weight"), vec![4, 4], vec![0.0; 16]),
                (format!("{lp}.output.dense.bias"), vec![4], vec![0.0; 4]),
                (format!("{lp}.output.LayerNorm.weight"), vec![4], vec![1.0; 4]),
                (format!("{lp}.output.LayerNorm.bias"), vec![4], vec![0.0; 4]),
            ];
            write_test_safetensors(&dir.join("model.safetensors"), &tensors)
        };

        // 1. XLM-RoBERTa with pad_token_id=1 => pos_offset = 2.
        let xlmr_dir = tempfile::tempdir()?;
        build_zero_proj_model(xlmr_dir.path(), "xlm-roberta", "roberta.", 1)?;
        let xlmr_arch = ModelArchConfig::from_model_dir(xlmr_dir.path())?;
        let xlmr_cpu = BertEncoderModel::load_cpu_reference(
            &cpu_dev,
            xlmr_dir.path(),
            xlmr_arch.clone(),
            QuantizationMode::Float,
        )?;
        assert_eq!(xlmr_cpu.pos_offset(), 2);
        assert_eq!(xlmr_cpu.effective_max_seq_len(), 14);

        let hi = 3.0f32.sqrt();
        let lo = -1.0 / 3.0f32.sqrt();
        let expected_xlmr = [
            [hi, lo, lo, lo], // local_pos 0 -> pos_emb[2]
            [lo, hi, lo, lo], // local_pos 1 -> pos_emb[3]
            [lo, lo, hi, lo], // local_pos 2 -> pos_emb[4]
        ];
        let cpu_out = xlmr_cpu.forward_hidden_batch(&cpu_dev, &[(&[4u32, 5, 6], &[0u32, 0, 0])])?;
        for (tok_idx, exp_row) in expected_xlmr.iter().enumerate() {
            let got = &cpu_out[tok_idx * 4..(tok_idx + 1) * 4];
            for (d, (&g, &e)) in got.iter().zip(exp_row.iter()).enumerate() {
                assert!(
                    (g - e).abs() < 1e-3,
                    "XLM-R CPU tok={tok_idx} dim={d}: got {g}, expected {e} (must hit pos_emb[2+local_pos])"
                );
            }
        }

        if auto_dev.supports_encoder_graph() {
            let xlmr_gpu =
                BertEncoderModel::load(&auto_dev, xlmr_dir.path(), xlmr_arch, QuantizationMode::Auto)?;
            assert!(matches!(xlmr_gpu.backend, EncoderBackend::GpuResident { .. }));
            assert_eq!(xlmr_gpu.pos_offset(), 2);
            let gpu_out =
                xlmr_gpu.forward_hidden_batch(&auto_dev, &[(&[4u32, 5, 6], &[0u32, 0, 0])])?;
            for (tok_idx, exp_row) in expected_xlmr.iter().enumerate() {
                let got = &gpu_out[tok_idx * 4..(tok_idx + 1) * 4];
                for (d, (&g, &e)) in got.iter().zip(exp_row.iter()).enumerate() {
                    assert!(
                        (g - e).abs() < 1e-2,
                        "XLM-R GPU tok={tok_idx} dim={d}: got {g}, expected {e} (must hit pos_emb[2+local_pos])"
                    );
                }
            }
        }

        // 2. Standard BERT with pad_token_id=0 => pos_offset = 0 (hits pos_emb[0..2]).
        let bert_dir = tempfile::tempdir()?;
        build_zero_proj_model(bert_dir.path(), "bert", "bert.", 0)?;
        let bert_arch = ModelArchConfig::from_model_dir(bert_dir.path())?;
        let bert_cpu = BertEncoderModel::load_cpu_reference(
            &cpu_dev,
            bert_dir.path(),
            bert_arch.clone(),
            QuantizationMode::Float,
        )?;
        assert_eq!(bert_cpu.pos_offset(), 0);
        assert_eq!(bert_cpu.effective_max_seq_len(), 16);
        let bert_out = bert_cpu.forward_hidden_batch(&cpu_dev, &[(&[4u32, 5], &[0u32, 0])])?;
        let expected_bert = [
            [-1.0f32, 1.0, -1.0, 1.0],  // local_pos 0 -> pos_emb[0]
            [-1.0f32, -1.0, 1.0, 1.0],  // local_pos 1 -> pos_emb[1]
        ];
        for (tok_idx, exp_row) in expected_bert.iter().enumerate() {
            let got = &bert_out[tok_idx * 4..(tok_idx + 1) * 4];
            for (d, (&g, &e)) in got.iter().zip(exp_row.iter()).enumerate() {
                assert!(
                    (g - e).abs() < 1e-3,
                    "BERT CPU tok={tok_idx} dim={d}: got {g}, expected {e} (must hit pos_emb[0+local_pos])"
                );
            }
        }
        if auto_dev.supports_encoder_graph() {
            let bert_gpu =
                BertEncoderModel::load(&auto_dev, bert_dir.path(), bert_arch, QuantizationMode::Auto)?;
            assert_eq!(bert_gpu.pos_offset(), 0);
            let gpu_out =
                bert_gpu.forward_hidden_batch(&auto_dev, &[(&[4u32, 5], &[0u32, 0])])?;
            for (tok_idx, exp_row) in expected_bert.iter().enumerate() {
                let got = &gpu_out[tok_idx * 4..(tok_idx + 1) * 4];
                for (d, (&g, &e)) in got.iter().zip(exp_row.iter()).enumerate() {
                    assert!(
                        (g - e).abs() < 1e-2,
                        "BERT GPU tok={tok_idx} dim={d}: got {g}, expected {e}"
                    );
                }
            }
        }
        Ok(())
    }

    #[test]
    fn resolve_bert_pos_offset_distinguishes_bge_m3_gguf_from_bert_and_distilbert() {
        let bge_m3_gguf_arch = ModelArchConfig {
            model_type: "bert".to_owned(),
            max_position_embeddings: 8192,
            ..Default::default()
        };
        let bge_m3_meta = EncoderPosMetadata {
            gguf_arch: Some("bert".to_owned()),
            gguf_name: Some("bge-m3".to_owned()),
            gguf_pad_token_id: Some(1),
            ..Default::default()
        };
        assert_eq!(
            resolve_bert_pos_offset(&bge_m3_gguf_arch, "bert.", 8194, &bge_m3_meta),
            2
        );
        // Unlock full 8192 length for bge-reranker-v2-m3 / bge-m3 (8194 - 2 = 8192, not 512).
        assert_eq!(8194usize.saturating_sub(2), 8192);

        // Even if GGUF name was stripped, pos_rows == 8194 still identifies XLM-R/BGE-M3.
        let unnamed_m3_meta = EncoderPosMetadata {
            gguf_arch: Some("bert".to_owned()),
            gguf_pad_token_id: Some(1),
            ..Default::default()
        };
        assert_eq!(
            resolve_bert_pos_offset(&bge_m3_gguf_arch, "bert.", 8194, &unnamed_m3_meta),
            2
        );

        // BGE v1.5 (BERT architecture, 512 positions, pad_id = 0) must stay pos_offset = 0.
        let bge_v15_arch = ModelArchConfig {
            model_type: "bert".to_owned(),
            max_position_embeddings: 512,
            ..Default::default()
        };
        let bge_v15_meta = EncoderPosMetadata {
            gguf_arch: Some("bert".to_owned()),
            gguf_name: Some("bge-large-en-v1.5".to_owned()),
            gguf_pad_token_id: Some(0),
            ..Default::default()
        };
        assert_eq!(
            resolve_bert_pos_offset(&bge_v15_arch, "bert.", 512, &bge_v15_meta),
            0
        );

        // DistilBERT must stay pos_offset = 0.
        let distil_arch = ModelArchConfig {
            model_type: "distilbert".to_owned(),
            max_position_embeddings: 512,
            ..Default::default()
        };
        assert_eq!(
            resolve_bert_pos_offset(&distil_arch, "", 512, &EncoderPosMetadata::default()),
            0
        );

        // CamemBERT / RoBERTa / XLM-R default to pad_id=1 -> pos_offset=2.
        for mt in ["roberta", "xlm-roberta", "xlm_roberta", "xlm-r", "camembert"] {
            let a = ModelArchConfig {
                model_type: mt.to_owned(),
                max_position_embeddings: 514,
                ..Default::default()
            };
            assert_eq!(
                resolve_bert_pos_offset(&a, "", 514, &EncoderPosMetadata::default()),
                2,
                "expected pos_offset=2 for {mt}"
            );
        }
    }

    #[test]
    fn unsupported_bidirectional_encoder_architecture_fails_early()
    -> Result<(), Box<dyn std::error::Error>> {
        use prism_protocol::AccelBackend;

        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        std::fs::write(
            dir.join("config.json"),
            r#"{
                "model_type": "distilbert",
                "vocab_size": 16,
                "hidden_size": 8,
                "intermediate_size": 16,
                "num_hidden_layers": 1,
                "num_attention_heads": 2,
                "max_position_embeddings": 512
            }"#,
        )?;
        std::fs::write(
            dir.join("tokenizer.json"),
            r#"{
                "model": { "type": "WordPiece", "unk_token": "[UNK]", "vocab": { "[PAD]": 0, "[UNK]": 1 } }
            }"#,
        )?;
        write_test_safetensors(
            &dir.join("model.safetensors"),
            &[(
                "distilbert.embeddings.word_embeddings.weight".to_owned(),
                vec![16, 8],
                vec![0.0; 128],
            )],
        )?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig::from_model_dir(dir)?;
        let res = BertEncoderModel::load(&dev, dir, arch, QuantizationMode::Float);
        assert!(
            matches!(res, Err(InferError::UnsupportedArchitecture(_))),
            "expected early UnsupportedArchitecture error"
        );
        Ok(())
    }
}
