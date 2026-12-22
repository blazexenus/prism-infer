use std::path::Path;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use prism_engine::error::InferError;
use prism_engine::runtime::causal_lm::VarlenBatchBackend;
use prism_hal::HalError;
use prism_hal::metal_graph::{
    BatchDecodeInput, MetalSampleParams, PRISM_MAX_PAGED_SEQS, PRISM_MAX_VARLEN_TOKENS,
    VarlenBatchInput, VarlenSeqDesc,
};

pub type TestResult = Result<(), Box<dyn std::error::Error>>;

pub fn make_f32(len: usize, seed: usize, scale: f32) -> Vec<f32> {
    (0..len)
        .map(|i| (((i * 17 + seed * 31 + 5) % 29) as f32 - 14.0) * scale / 14.0)
        .collect()
}

pub fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Vec<f32>)]) -> TestResult {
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
    std::fs::write(path, file_bytes)?;
    Ok(())
}

pub fn write_tiny_qwen3_dir(dir: &Path) -> TestResult {
    let (vocab, h, inter, heads, kv_heads, hd) = (32usize, 64usize, 128usize, 4usize, 2usize, 16usize);
    let kv_dim = kv_heads * hd;
    std::fs::write(
        dir.join("config.json"),
        format!(
            r#"{{
                "model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"],
                "vocab_size": {vocab}, "hidden_size": {h}, "intermediate_size": {inter},
                "num_hidden_layers": 1, "num_attention_heads": {heads},
                "num_key_value_heads": {kv_heads}, "head_dim": {hd},
                "max_position_embeddings": 256, "tie_word_embeddings": true, "eos_token_id": 31
            }}"#
        ),
    )?;
    std::fs::write(
        dir.join("tokenizer.json"),
        r#"{"added_tokens":[{"id":31,"content":"<|im_end|>","special":true}],"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"d":3,"<|im_end|>":31},"merges":[]}}"#,
    )?;
    let ones_h = vec![1.0_f32; h];
    let ones_hd = vec![1.0_f32; hd];
    let tensors = vec![
        ("model.embed_tokens.weight".to_owned(), vec![vocab, h], make_f32(vocab * h, 1, 0.03)),
        ("model.norm.weight".to_owned(), vec![h], ones_h.clone()),
        ("model.layers.0.input_layernorm.weight".to_owned(), vec![h], ones_h.clone()),
        ("model.layers.0.self_attn.q_proj.weight".to_owned(), vec![h, h], make_f32(h * h, 2, 0.03)),
        ("model.layers.0.self_attn.k_proj.weight".to_owned(), vec![kv_dim, h], make_f32(kv_dim * h, 3, 0.03)),
        ("model.layers.0.self_attn.v_proj.weight".to_owned(), vec![kv_dim, h], make_f32(kv_dim * h, 4, 0.03)),
        ("model.layers.0.self_attn.o_proj.weight".to_owned(), vec![h, h], make_f32(h * h, 5, 0.03)),
        ("model.layers.0.self_attn.q_norm.weight".to_owned(), vec![hd], ones_hd.clone()),
        ("model.layers.0.self_attn.k_norm.weight".to_owned(), vec![hd], ones_hd),
        ("model.layers.0.post_attention_layernorm.weight".to_owned(), vec![h], ones_h),
        ("model.layers.0.mlp.gate_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 6, 0.03)),
        ("model.layers.0.mlp.up_proj.weight".to_owned(), vec![inter, h], make_f32(inter * h, 7, 0.03)),
        ("model.layers.0.mlp.down_proj.weight".to_owned(), vec![h, inter], make_f32(h * inter, 8, 0.03)),
    ];
    write_safetensors(&dir.join("model.safetensors"), &tensors)
}

#[derive(Clone)]
pub struct RecordedBatch {
    pub seqs: Vec<VarlenSeqDesc>,
    pub block_tables: Vec<u32>,
    pub token_ids: Vec<u32>,
    pub output_mask: Vec<bool>,
}

pub struct MockVarlenBackend {
    pub fail_unavailable: bool,
    pub vocab: usize,
    pub kv_slots: usize,
    pub recorded_varlen: Mutex<Vec<RecordedBatch>>,
    pub fallback_batch_calls: AtomicUsize,
    pub fallback_single_calls: AtomicUsize,
    pub fallback_prefill_calls: AtomicUsize,
}

impl MockVarlenBackend {
    pub fn new(fail_unavailable: bool) -> Self {
        Self {
            fail_unavailable,
            vocab: 32,
            kv_slots: 16,
            recorded_varlen: Mutex::new(Vec::new()),
            fallback_batch_calls: AtomicUsize::new(0),
            fallback_single_calls: AtomicUsize::new(0),
            fallback_prefill_calls: AtomicUsize::new(0),
        }
    }
}

impl VarlenBatchBackend for MockVarlenBackend {
    fn supports_varlen(&self) -> bool {
        true
    }
    fn kv_slot_count(&self) -> usize {
        self.kv_slots
    }
    fn forward_varlen_batch(
        &self,
        input: &VarlenBatchInput<'_>,
        out_logits: Option<&mut [f32]>,
        out_tokens: &mut [u32],
    ) -> Result<(), HalError> {
        if self.fail_unavailable {
            return Err(HalError::Unavailable("stubbed -2".to_owned()));
        }
        assert!(input.token_ids.len() <= PRISM_MAX_VARLEN_TOKENS as usize);
        assert!(input.seqs.len() <= PRISM_MAX_PAGED_SEQS as usize);
        if let Ok(mut rec) = self.recorded_varlen.lock() {
            rec.push(RecordedBatch {
                seqs: input.seqs.to_vec(),
                block_tables: input.block_tables.to_vec(),
                token_ids: input.token_ids.to_vec(),
                output_mask: input.output_mask.to_vec(),
            });
        }
        let mut out_idx = 0usize;
        for s in input.seqs {
            let start = s.token_offset as usize;
            let end = start + s.token_count as usize;
            if input.output_mask[start..end].iter().any(|&b| b) {
                out_tokens[out_idx] = (input.token_ids[end - 1] + 1) % (self.vocab as u32);
                out_idx += 1;
            }
        }
        if let Some(logits) = out_logits {
            for (i, v) in logits.iter_mut().enumerate() {
                *v = (i % 7) as f32 * 0.1;
            }
        }
        Ok(())
    }
    fn fallback_batch_decode(
        &self,
        input: &BatchDecodeInput<'_>,
        _out_logits: Option<&mut [f32]>,
        out_tokens: &mut [u32],
    ) -> Result<(), HalError> {
        self.fallback_batch_calls.fetch_add(1, Ordering::AcqRel);
        for (i, &tok) in input.token_ids.iter().enumerate() {
            out_tokens[i] = (tok + 2) % (self.vocab as u32);
        }
        Ok(())
    }
    fn fallback_single_decode(
        &self,
        _slot_idx: usize,
        token_id: u32,
        _pos: usize,
        _ple_tok: Option<&[f32]>,
        _sample_params: Option<&MetalSampleParams<'_>>,
        _out_logits: Option<&mut [f32]>,
    ) -> Result<u32, InferError> {
        self.fallback_single_calls.fetch_add(1, Ordering::AcqRel);
        Ok((token_id + 3) % (self.vocab as u32))
    }
    fn fallback_prefill_chunk(
        &self,
        _slot_idx: usize,
        tokens: &[u32],
        _start_pos: usize,
        _ple_batch: Option<&[f32]>,
        _out_logits: Option<&mut [f32]>,
    ) -> Result<u32, InferError> {
        self.fallback_prefill_calls.fetch_add(1, Ordering::AcqRel);
        Ok((tokens.last().copied().unwrap_or(0) + 4) % (self.vocab as u32))
    }
}
