//! Pure safe Rust HuggingFace `tokenizer.json` & GGUF tokenizer
//! (WordPiece + ByteLevel BPE + SentencePiece Unigram Viterbi + stateful O(1) incremental UTF-8 stream decoder).

use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use serde::Deserialize;

use crate::error::InferError;
use crate::frontend::ChatTemplateRenderer;

/// Hard input byte fuse (`16 MiB`) preventing pathological tokenizer allocations.
pub const MAX_TOKENIZER_INPUT_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Clone)]
pub struct ChatMessageInput {
    pub role: String,
    pub content: String,
}

/// Extended chat message carrying optional tool-call and reasoning fields for `chat_template` rendering.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StructuredChatMessage {
    pub role: String,
    pub content: String,
    pub name: Option<String>,
    pub tool_call_id: Option<String>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Option<Vec<serde_json::Value>>,
}

impl From<&ChatMessageInput> for StructuredChatMessage {
    fn from(msg: &ChatMessageInput) -> Self {
        Self {
            role: msg.role.clone(),
            content: msg.content.clone(),
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        }
    }
}

impl From<ChatMessageInput> for StructuredChatMessage {
    fn from(msg: ChatMessageInput) -> Self {
        Self {
            role: msg.role,
            content: msg.content,
            name: None,
            tool_call_id: None,
            reasoning_content: None,
            tool_calls: None,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TokenizerKind {
    WordPiece,
    Bpe,
    Unigram,
}

/// Stateful $O(1)$ byte-level incremental UTF-8 decoder for autoregressive streaming.
///
/// Buffers trailing incomplete UTF-8 multi-byte sequences across BPE / `<0xXX>` token
/// boundaries without prematurely emitting `\u{FFFD}` replacement characters.
#[derive(Debug, Default, Clone)]
pub struct IncrementalUtf8Decoder {
    pending: Vec<u8>,
    wordpiece_started: bool,
}

impl IncrementalUtf8Decoder {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push_token(&mut self, tokenizer: &HfTokenizer, id: u32) -> String {
        if tokenizer.kind == TokenizerKind::WordPiece {
            let Some(tok) = tokenizer.id_to_token.get(id as usize) else {
                return String::new();
            };
            if tok.starts_with('[') && tok.ends_with(']') {
                return String::new();
            }
            if let Some(sub) = tok.strip_prefix("##") {
                self.wordpiece_started = true;
                return sub.to_owned();
            }
            let mut out = String::with_capacity(tok.len() + 1);
            if self.wordpiece_started {
                out.push(' ');
            }
            self.wordpiece_started = true;
            out.push_str(tok);
            return out;
        }

        tokenizer.append_decoded_token_bytes(id, &mut self.pending);
        self.drain_ready_utf8(false)
    }

    /// Flushes any trailing incomplete UTF-8 sequence at generation end as `\u{FFFD}`.
    pub fn finish(&mut self) -> String {
        self.drain_ready_utf8(true)
    }

    fn drain_ready_utf8(&mut self, final_flush: bool) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_len = err.valid_up_to();
                    if valid_len > 0 {
                        if let Ok(prefix) = std::str::from_utf8(&self.pending[..valid_len]) {
                            out.push_str(prefix);
                        }
                        self.pending.drain(..valid_len);
                    }
                    match err.error_len() {
                        Some(bad_len) => {
                            out.push('\u{FFFD}');
                            let skip = bad_len.min(self.pending.len());
                            self.pending.drain(..skip);
                        }
                        None => {
                            if final_flush && !self.pending.is_empty() {
                                out.push('\u{FFFD}');
                                self.pending.clear();
                            }
                            break;
                        }
                    }
                }
            }
        }
        out
    }
}

#[derive(Debug, Clone)]
pub struct HfTokenizer {
    /// Official HuggingFace `tokenizers` runtime when the model provides a full `tokenizer.json`.
    hf_native: Option<Arc<tokenizers::Tokenizer>>,
    /// Official `minijinja` HF `chat_template` renderer loaded from `tokenizer_config.json`.
    chat_template: ChatTemplateRenderer,
    kind: TokenizerKind,
    vocab: HashMap<String, u32>,
    id_to_token: Vec<String>,
    scores: Vec<f32>,
    merges: HashMap<(String, String), usize>,
    added_tokens: HashMap<String, u32>,
    unk_id: u32,
    cls_id: Option<u32>,
    sep_id: Option<u32>,
    pad_id: Option<u32>,
    byte_encoder: [char; 256],
    byte_decoder: HashMap<char, u8>,
    lowercase: bool,
    metaspace: bool,
}

#[derive(Debug, Deserialize)]
struct RawTokenizerJson {
    #[serde(default)]
    added_tokens: Vec<RawAddedToken>,
    #[serde(default)]
    normalizer: Option<serde_json::Value>,
    #[serde(default)]
    decoder: Option<serde_json::Value>,
    model: RawTokenizerModel,
}

#[derive(Debug, Deserialize)]
struct RawAddedToken {
    id: u32,
    content: String,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawVocabField {
    Map(HashMap<String, u32>),
    UnigramList(Vec<(String, f64)>),
}

impl Default for RawVocabField {
    fn default() -> Self {
        Self::Map(HashMap::new())
    }
}

#[derive(Debug, Deserialize)]
struct RawTokenizerModel {
    #[serde(rename = "type", default)]
    model_type: String,
    #[serde(default)]
    vocab: RawVocabField,
    #[serde(default)]
    merges: Vec<RawMergeEntry>,
    #[serde(default)]
    unk_token: Option<String>,
    #[serde(default)]
    unk_id: Option<u32>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum RawMergeEntry {
    SpaceJoined(String),
    Pair(String, String),
}

impl HfTokenizer {
    #[must_use]
    pub fn supports_native_tools(&self) -> bool {
        self.chat_template.supports_native_tools()
    }

    pub fn from_model_dir(model_dir: &Path) -> Result<Self, InferError> {
        if model_dir.is_file()
            && model_dir
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
        {
            let store = crate::loader::gguf::GgufStore::open(model_dir)?;
            return Self::from_gguf(&store);
        }
        let primary = model_dir.join("tokenizer.json");
        let compat = model_dir.join("tokenizer-compat").join("tokenizer.json");
        let path = if primary.is_file() {
            Some(primary)
        } else if compat.is_file() {
            Some(compat)
        } else {
            None
        };
        if let Some(path) = path {
            let text = std::fs::read_to_string(&path).map_err(|e| {
                InferError::InvalidArtifact(format!("failed to read {}: {e}", path.display()))
            })?;
            let mut tok = Self::from_json_str(&text)?;
            tok.chat_template = ChatTemplateRenderer::from_model_dir(model_dir);
            return Ok(tok);
        }
        if let Ok(store) = crate::loader::gguf::GgufStore::open_dir_or_file(model_dir) {
            return Self::from_gguf(&store);
        }
        Err(InferError::InvalidArtifact(format!(
            "missing tokenizer.json or embedded GGUF tokenizer in {}",
            model_dir.display()
        )))
    }

    // GGUF carries the pre-tokenizer name rather than tokenizer.json. Dispatch known
    // byte-level BPE pre-tokenizer families to HuggingFace `tokenizers` so digit
    // chunking (`\p{N}` vs `\p{N}{1,3}`), CamelCase splitting, and newline merges
    // match upstream checkpoints exactly.
    fn gguf_bpe_pre_pattern(pre: &str) -> Option<&'static str> {
        match pre {
            "qwen2" => Some(
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ),
            "qwen35" | "qwen4" | "qwen4exp" => Some(
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ),
            "llama-bpe" | "llama3" | "smaug-bpe" | "dbrx" | "falcon3" => Some(
                r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ),
            "gpt-4o" => Some(
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ),
            "minimax-m2" => Some(
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?:'s|'t|'re|'ve|'m|'ll|'d)?|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?:'s|'t|'re|'ve|'m|'ll|'d)?|\p{N}{1,3}|[^\r\n\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ),
            "tekken" => Some(
                r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+",
            ),
            _ => None,
        }
    }

    fn gguf_native_bpe(
        pre: &str,
        pattern: &str,
        vocab: &HashMap<String, u32>,
        merges: &[String],
        special: impl Iterator<Item = String>,
    ) -> Result<tokenizers::Tokenizer, InferError> {
        use tokenizers::models::bpe::{BPE, Vocab};
        use tokenizers::pre_tokenizers::{byte_level::ByteLevel, sequence::Sequence, split::{Split, SplitPattern}};
        use tokenizers::{AddedToken, SplitDelimiterBehavior, Tokenizer};
        let fail = |e| InferError::InvalidArtifact(format!("invalid {pre} GGUF tokenizer: {e}"));
        let split = Split::new(SplitPattern::Regex(pattern.to_owned()), SplitDelimiterBehavior::Isolated, false)
            .map_err(fail)?;
        let pairs = merges.iter().map(|line| {
            let (a, b) = line.split_once(' ').ok_or_else(||
                InferError::InvalidArtifact(format!("invalid {pre} BPE merge")))?;
            Ok((a.to_owned(), b.to_owned()))
        }).collect::<Result<Vec<_>, InferError>>()?;
        let tokens: Vocab = vocab.iter().map(|(token, id)| (token.clone(), *id)).collect();
        let model = BPE::builder().vocab_and_merges(tokens, pairs).build().map_err(fail)?;
        let mut tokenizer = Tokenizer::new(model);
        let bytes = ByteLevel::new(false, false, false);
        tokenizer.with_pre_tokenizer(Some(Sequence::new(vec![split.into(), bytes.into()])));
        tokenizer.with_decoder(Some(bytes));
        tokenizer.add_special_tokens(special.map(|token| AddedToken::from(token, true))).map_err(fail)?;
        Ok(tokenizer)
    }

    /// Constructs a tokenizer directly from GGUF embedded `tokenizer.ggml.tokens` & `merges`.
    pub fn from_gguf(store: &crate::loader::gguf::GgufStore) -> Result<Self, InferError> {
        if store.tokenizer_tokens.is_empty() {
            return Err(InferError::InvalidArtifact(
                "GGUF file missing embedded tokenizer.ggml.tokens".to_owned(),
            ));
        }
        let mut vocab = HashMap::with_capacity(store.tokenizer_tokens.len());
        let mut added_tokens = HashMap::new();
        for (idx, tok) in store.tokenizer_tokens.iter().enumerate() {
            let id = u32::try_from(idx).map_err(|_| {
                InferError::InvalidArtifact("GGUF tokenizer vocab index overflow".to_owned())
            })?;
            vocab.insert(tok.clone(), id);
            let tok_type = store.tokenizer_token_types.get(idx).copied().unwrap_or(1);
            let is_special_type = matches!(tok_type, 3 | 4);
            if !tok.starts_with("<0x")
                && (is_special_type
                    || (tok.starts_with("<|") && tok.ends_with("|>"))
                    || (tok.starts_with('<') && tok.ends_with('>') && tok.len() >= 3))
            {
                added_tokens.insert(tok.clone(), id);
            }
        }
        let native = match store.metadata.get("tokenizer.ggml.pre")
            .and_then(crate::loader::gguf::GgufValue::as_str)
            .and_then(|pre| Self::gguf_bpe_pre_pattern(pre).map(|pat| (pre, pat)))
        {
            Some((pre, pat)) if !store.tokenizer_merges.is_empty() => {
                let special = store.tokenizer_tokens.iter().zip(&store.tokenizer_token_types)
                    .filter(|(_, kind)| matches!(kind, 3 | 4))
                    .map(|(token, _)| token.clone());
                Some(Arc::new(Self::gguf_native_bpe(
                    pre,
                    pat,
                    &vocab,
                    &store.tokenizer_merges,
                    special,
                )?))
            }
            _ => None,
        };
        let mut merges = HashMap::with_capacity(store.tokenizer_merges.len());
        for (rank, line) in store.tokenizer_merges.iter().enumerate() {
            if let Some((a, b)) = line.split_once(' ') {
                merges.insert((a.to_owned(), b.to_owned()), rank);
            }
        }
        let unk_id = store
            .metadata
            .get("tokenizer.ggml.unknown_token_id")
            .and_then(crate::loader::gguf::GgufValue::as_usize)
            .and_then(|v| u32::try_from(v).ok())
            .unwrap_or(0);
        let pad_id = store
            .metadata
            .get("tokenizer.ggml.padding_token_id")
            .and_then(crate::loader::gguf::GgufValue::as_usize)
            .and_then(|v| u32::try_from(v).ok())
            .or_else(|| vocab.get("[PAD]").copied())
            .or_else(|| vocab.get("<pad>").copied());
        let cls_id = store
            .metadata
            .get("tokenizer.ggml.bos_token_id")
            .and_then(crate::loader::gguf::GgufValue::as_usize)
            .and_then(|v| u32::try_from(v).ok())
            .or_else(|| vocab.get("[CLS]").copied())
            .or_else(|| vocab.get("<s>").copied());
        let sep_id = store
            .metadata
            .get("tokenizer.ggml.eos_token_id")
            .and_then(crate::loader::gguf::GgufValue::as_usize)
            .and_then(|v| u32::try_from(v).ok())
            .or_else(|| vocab.get("[SEP]").copied())
            .or_else(|| vocab.get("</s>").copied());
        let chat_template = store
            .metadata
            .get("tokenizer.chat_template")
            .and_then(crate::loader::gguf::GgufValue::as_str)
            .map(ChatTemplateRenderer::from_template_str)
            .unwrap_or_else(|| ChatTemplateRenderer::from_model_dir(Path::new("")));
        let ggml_model = store
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(crate::loader::gguf::GgufValue::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_unigram = merges.is_empty()
            && !store.tokenizer_scores.is_empty()
            && matches!(ggml_model.as_str(), "llama" | "spm" | "t5" | "unigram" | "gemma");
        let kind = if ggml_model == "bert" {
            TokenizerKind::WordPiece
        } else if is_unigram {
            TokenizerKind::Unigram
        } else {
            TokenizerKind::Bpe
        };
        let metaspace = kind != TokenizerKind::WordPiece
            && (matches!(
                ggml_model.as_str(),
                "llama" | "spm" | "gemma" | "gemma4" | "t5" | "unigram"
            ) || (vocab.contains_key("▁") && !vocab.contains_key("Ġ")));
        let lowercase = store
            .metadata
            .get("tokenizer.ggml.lowercase")
            .and_then(|v| match v {
                crate::loader::gguf::GgufValue::Bool(b) => Some(*b),
                _ => None,
            })
            .unwrap_or_else(|| {
                kind == TokenizerKind::WordPiece
                    && !vocab.keys().any(|k| {
                        !k.starts_with('[')
                            && !k.starts_with('<')
                            && k.bytes().any(|b| b.is_ascii_uppercase())
                    })
            });
        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();
        Ok(Self {
            hf_native: native,
            chat_template,
            kind,
            vocab,
            id_to_token: store.tokenizer_tokens.clone(),
            scores: store.tokenizer_scores.clone(),
            merges,
            added_tokens,
            unk_id,
            cls_id,
            sep_id,
            pad_id,
            byte_encoder,
            byte_decoder,
            lowercase,
            metaspace,
        })
    }

    pub fn from_json_str(json: &str) -> Result<Self, InferError> {
        let hf_native = match tokenizers::Tokenizer::from_bytes(json.as_bytes()) {
            Ok(mut tok) => {
                // Disable static fixed-length padding from tokenizer.json so encoders never waste
                // compute or distort mean-pooling with trailing [PAD] tokens.
                tok.with_padding(None);
                Some(Arc::new(tok))
            }
            Err(err) => {
                tracing::debug!(error = %err, "tokenizers native parser unavailable, using pure-Rust fallback");
                None
            }
        };
        let raw: RawTokenizerJson = serde_json::from_str(json)?;
        let kind = match raw.model.model_type.to_ascii_lowercase().as_str() {
            "wordpiece" => TokenizerKind::WordPiece,
            "unigram" => TokenizerKind::Unigram,
            "bpe" | "" => TokenizerKind::Bpe,
            other => {
                return Err(InferError::UnsupportedArchitecture(format!(
                    "unsupported tokenizer model type '{other}'"
                )));
            }
        };

        let (mut vocab, mut scores) = match raw.model.vocab {
            RawVocabField::Map(m) => (m, Vec::new()),
            RawVocabField::UnigramList(list) => {
                let mut m = HashMap::with_capacity(list.len());
                let mut sc = Vec::with_capacity(list.len());
                for (idx, (piece, log_p)) in list.into_iter().enumerate() {
                    if let Ok(id) = u32::try_from(idx) {
                        m.insert(piece, id);
                        sc.push(log_p as f32);
                    }
                }
                (m, sc)
            }
        };
        let mut added_tokens = HashMap::new();
        for tok in raw.added_tokens {
            vocab.entry(tok.content.clone()).or_insert(tok.id);
            added_tokens.insert(tok.content, tok.id);
        }

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let mut id_to_token = vec![String::new(); max_id + 1];
        for (tok, &id) in &vocab {
            if let Some(slot) = id_to_token.get_mut(id as usize) {
                *slot = tok.clone();
            }
        }
        if !scores.is_empty() && scores.len() < id_to_token.len() {
            scores.resize(id_to_token.len(), -20.0);
        }

        let mut merges = HashMap::with_capacity(raw.model.merges.len());
        for (rank, entry) in raw.model.merges.into_iter().enumerate() {
            match entry {
                RawMergeEntry::SpaceJoined(line) => {
                    if let Some((a, b)) = line.split_once(' ') {
                        merges.insert((a.to_owned(), b.to_owned()), rank);
                    }
                }
                RawMergeEntry::Pair(a, b) => {
                    merges.insert((a, b), rank);
                }
            }
        }

        let unk_id = raw
            .model
            .unk_id
            .or_else(|| {
                raw.model
                    .unk_token
                    .as_deref()
                    .and_then(|t| vocab.get(t).copied())
            })
            .or_else(|| vocab.get("[UNK]").copied())
            .or_else(|| vocab.get("<unk>").copied())
            .unwrap_or(0);
        let cls_id = vocab.get("[CLS]").copied().or_else(|| vocab.get("<s>").copied());
        let sep_id = vocab.get("[SEP]").copied().or_else(|| vocab.get("</s>").copied());
        let pad_id = vocab.get("[PAD]").copied().or_else(|| vocab.get("<pad>").copied());

        let lowercase = raw
            .normalizer
            .as_ref()
            .and_then(|v| v.get("lowercase"))
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(kind == TokenizerKind::WordPiece);
        let metaspace = kind == TokenizerKind::Unigram
            || decoder_uses_metaspace(raw.decoder.as_ref())
            || (vocab.contains_key("▁") && !vocab.contains_key("Ġ"));

        let (byte_encoder, byte_decoder) = build_gpt2_byte_tables();

        Ok(Self {
            hf_native,
            chat_template: ChatTemplateRenderer::from_model_dir(Path::new("")),
            kind,
            vocab,
            id_to_token,
            scores,
            merges,
            added_tokens,
            unk_id,
            cls_id,
            sep_id,
            pad_id,
            byte_encoder,
            byte_decoder,
            lowercase,
            metaspace,
        })
    }

    pub fn validate_input_len(text: &str) -> Result<(), InferError> {
        if text.len() > MAX_TOKENIZER_INPUT_BYTES {
            return Err(InferError::InvalidRequest(format!(
                "input text byte length {} exceeds {} MiB limit",
                text.len(),
                MAX_TOKENIZER_INPUT_BYTES / (1024 * 1024)
            )));
        }
        Ok(())
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        if let Some(native) = &self.hf_native
            && let Some(id) = native.token_to_id(token)
        {
            return Some(id);
        }
        self.added_tokens
            .get(token)
            .copied()
            .or_else(|| self.vocab.get(token).copied())
    }

    pub fn pad_id(&self) -> u32 {
        self.pad_id.unwrap_or(0)
    }

    /// Exports raw byte sequences for every token ID (`0..vocab_size`), prefixing
    /// control/added tokens with `special_marker` so `llguidance` `TokTrie` works on GGUF models.
    pub fn export_token_bytes(&self, vocab_size: usize, special_marker: u8) -> Vec<Vec<u8>> {
        let mut words = vec![Vec::new(); vocab_size];
        for (idx, tok) in self.id_to_token.iter().enumerate().take(vocab_size) {
            if tok.is_empty() {
                continue;
            }
            if self.added_tokens.contains_key(tok) {
                let mut b = Vec::with_capacity(tok.len() + 1);
                b.push(special_marker);
                b.extend_from_slice(tok.as_bytes());
                words[idx] = b;
                continue;
            }
            if self.metaspace {
                if let Some(hex) = tok.strip_prefix("<0x").and_then(|s| s.strip_suffix('>'))
                    && hex.len() == 2
                    && let Ok(byte) = u8::from_str_radix(hex, 16)
                {
                    words[idx] = vec![byte];
                    continue;
                }
                let mut b = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if ch == '▁' {
                        b.push(b' ');
                    } else {
                        let mut tmp = [0u8; 4];
                        b.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                words[idx] = b;
            } else {
                let mut b = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&byte) = self.byte_decoder.get(&ch) {
                        b.push(byte);
                    } else {
                        let mut tmp = [0u8; 4];
                        b.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                    }
                }
                words[idx] = b;
            }
        }
        words
    }

    /// Encodes a single text string into token IDs (preferring official `tokenizers` runtime).
    pub fn encode(&self, text: &str, add_special: bool) -> Vec<u32> {
        let bounded = clamp_utf8_prefix(text, MAX_TOKENIZER_INPUT_BYTES);
        if let Some(native) = &self.hf_native
            && let Ok(enc) = native.encode(bounded, add_special)
        {
            return enc.get_ids().to_vec();
        }
        let mut ids = Vec::new();
        if add_special
            && self.kind == TokenizerKind::WordPiece
            && let Some(cls) = self.cls_id
        {
            ids.push(cls);
        }

        match self.kind {
            TokenizerKind::WordPiece => self.encode_wordpiece_into(bounded, &mut ids),
            TokenizerKind::Bpe => self.encode_bpe_into(bounded, &mut ids),
            TokenizerKind::Unigram => self.encode_unigram_into(bounded, &mut ids),
        }

        if add_special
            && self.kind == TokenizerKind::WordPiece
            && let Some(sep) = self.sep_id
        {
            ids.push(sep);
        }
        ids
    }

    /// Encodes `(query, document)` pair with `token_type_ids` for Cross-Encoder reranking.
    pub fn encode_pair(&self, first: &str, second: &str, max_len: usize) -> (Vec<u32>, Vec<u32>) {
        let mut a = self.encode(first, false);
        let mut b = self.encode(second, false);
        let budget = max_len.saturating_sub(3);
        while a.len() + b.len() > budget {
            if b.len() >= a.len() && !b.is_empty() {
                b.pop();
            } else if !a.is_empty() {
                a.pop();
            } else {
                break;
            }
        }

        let mut ids = Vec::with_capacity(a.len() + b.len() + 3);
        let mut type_ids = Vec::with_capacity(a.len() + b.len() + 3);
        if let Some(cls) = self.cls_id {
            ids.push(cls);
            type_ids.push(0);
        }
        for id in a {
            ids.push(id);
            type_ids.push(0);
        }
        if let Some(sep) = self.sep_id {
            ids.push(sep);
            type_ids.push(0);
        }
        for id in b {
            ids.push(id);
            type_ids.push(1);
        }
        if let Some(sep) = self.sep_id {
            ids.push(sep);
            type_ids.push(1);
        }
        (ids, type_ids)
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        if let Some(native) = &self.hf_native {
            let mut out = String::new();
            let mut span_start = 0usize;
            for (idx, &id) in ids.iter().enumerate() {
                let preserved = self
                    .id_to_token
                    .get(id as usize)
                    .map(String::as_str)
                    .filter(|t| is_preserved_reasoning_or_tool_token(t));
                if let Some(tag) = preserved {
                    if span_start < idx
                        && let Ok(seg) = native.decode(&ids[span_start..idx], true)
                    {
                        out.push_str(&seg);
                    }
                    out.push_str(tag);
                    span_start = idx + 1;
                }
            }
            if span_start == 0 {
                if let Ok(text) = native.decode(ids, true) {
                    return text;
                }
            } else {
                if span_start < ids.len()
                    && let Ok(seg) = native.decode(&ids[span_start..], true)
                {
                    out.push_str(&seg);
                }
                return out;
            }
        }

        let mut dec = IncrementalUtf8Decoder::new();
        let mut out = String::new();
        for &id in ids {
            out.push_str(&dec.push_token(self, id));
        }
        out.push_str(&dec.finish());
        out
    }

    pub(crate) fn append_decoded_token_bytes(&self, id: u32, bytes: &mut Vec<u8>) {
        let Some(tok) = self.id_to_token.get(id as usize) else {
            return;
        };
        if self.added_tokens.contains_key(tok) && !is_preserved_reasoning_or_tool_token(tok) {
            return;
        }
        if is_preserved_reasoning_or_tool_token(tok) {
            bytes.extend_from_slice(tok.as_bytes());
            return;
        }
        if self.metaspace {
            if let Some(hex) = tok.strip_prefix("<0x").and_then(|s| s.strip_suffix('>'))
                && hex.len() == 2
                && let Ok(b) = u8::from_str_radix(hex, 16)
            {
                bytes.push(b);
                return;
            }
            for ch in tok.chars() {
                if ch == '▁' {
                    bytes.push(b' ');
                } else {
                    let mut tmp = [0u8; 4];
                    bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
                }
            }
            return;
        }
        for ch in tok.chars() {
            if let Some(&b) = self.byte_decoder.get(&ch) {
                bytes.push(b);
            } else {
                let mut tmp = [0u8; 4];
                bytes.extend_from_slice(ch.encode_utf8(&mut tmp).as_bytes());
            }
        }
    }

    pub fn format_chat_prompt(&self, messages: &[ChatMessageInput]) -> String {
        self.format_chat_prompt_ext(messages, None, None)
    }

    pub fn format_chat_prompt_ext(
        &self,
        messages: &[ChatMessageInput],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: Option<bool>,
    ) -> String {
        self.chat_template.render(messages, tools, enable_thinking)
    }

    /// Renders structured chat messages (injecting non-empty `name`, `tool_call_id`,
    /// `reasoning_content`, and `tool_calls`) via the model's Jinja `chat_template`.
    pub fn apply_chat_template_structured(
        &self,
        messages: &[StructuredChatMessage],
        tools: Option<&[serde_json::Value]>,
        enable_thinking: Option<bool>,
    ) -> String {
        self.chat_template
            .render_structured_messages(messages, tools, enable_thinking)
    }

    fn encode_wordpiece_into(&self, text: &str, out: &mut Vec<u32>) {
        let normalized = if self.lowercase {
            text.to_lowercase()
        } else {
            text.to_owned()
        };
        let mut word = String::new();
        let flush_word = |w: &mut String, out: &mut Vec<u32>| {
            if w.is_empty() {
                return;
            }
            let chars: Vec<char> = w.chars().collect();
            let mut start = 0usize;
            let mut sub_ids = Vec::new();
            let mut matched_all = true;
            while start < chars.len() {
                let mut end = chars.len();
                let mut found = None;
                while start < end {
                    let piece: String = if start == 0 {
                        chars[start..end].iter().collect()
                    } else {
                        let mut s = String::from("##");
                        for &c in &chars[start..end] {
                            s.push(c);
                        }
                        s
                    };
                    if let Some(&id) = self.vocab.get(&piece) {
                        found = Some((id, end));
                        break;
                    }
                    end -= 1;
                }
                if let Some((id, next_start)) = found {
                    sub_ids.push(id);
                    start = next_start;
                } else {
                    matched_all = false;
                    break;
                }
            }
            if matched_all {
                out.extend(sub_ids);
            } else {
                out.push(self.unk_id);
            }
            w.clear();
        };

        for ch in normalized.chars() {
            if ch.is_whitespace() {
                flush_word(&mut word, out);
            } else if ch.is_ascii_punctuation() || is_cjk(ch) {
                flush_word(&mut word, out);
                let s = ch.to_string();
                out.push(self.vocab.get(&s).copied().unwrap_or(self.unk_id));
            } else {
                word.push(ch);
            }
        }
        flush_word(&mut word, out);
    }

    fn encode_bpe_into(&self, text: &str, out: &mut Vec<u32>) {
        // Split around added special tokens first (longest match).
        let mut special_list: Vec<&String> = self
            .added_tokens
            .keys()
            .filter(|k| !k.is_empty() && text.contains(k.as_str()))
            .collect();
        special_list.sort_by_key(|a| std::cmp::Reverse(a.len()));

        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str, u32)> = None;
            for &sp in &special_list {
                if let Some(pos) = rest.find(sp.as_str())
                    && earliest.is_none_or(|(best_pos, _, _)| pos < best_pos)
                    && let Some(&id) = self.added_tokens.get(sp)
                {
                    earliest = Some((pos, sp.as_str(), id));
                }
            }
            if let Some((pos, sp, id)) = earliest {
                if pos > 0 {
                    self.encode_bpe_segment(&rest[..pos], out);
                }
                out.push(id);
                rest = &rest[pos + sp.len()..];
            } else {
                self.encode_bpe_segment(rest, out);
                break;
            }
        }
    }

    fn encode_bpe_segment(&self, segment: &str, out: &mut Vec<u32>) {
        // Pre-tokenization splitting around spaces, newlines, and standalone punctuation
        // (approximating GPT-2 / Llama-3 BPE pre-tokenizers without regex backtracking).
        let mut cache: HashMap<String, Vec<u32>> = HashMap::new();
        let mut piece = String::new();
        let flush_piece = |p: &mut String,
                           cache: &mut HashMap<String, Vec<u32>>,
                           out: &mut Vec<u32>| {
            if p.is_empty() {
                return;
            }
            if let Some(cached) = cache.get(p) {
                out.extend_from_slice(cached);
            } else {
                let mut tmp = Vec::new();
                self.bpe_word_into(p, &mut tmp);
                out.extend_from_slice(&tmp);
                cache.insert(p.clone(), tmp);
            }
            p.clear();
        };

        for ch in segment.chars() {
            if ch == '\n' || ch == '\r' || ch == '\t' {
                flush_piece(&mut piece, &mut cache, out);
                piece.push(ch);
                flush_piece(&mut piece, &mut cache, out);
            } else if ch == ' ' {
                if !piece.is_empty() && !piece.chars().all(|c| c == ' ') {
                    flush_piece(&mut piece, &mut cache, out);
                }
                piece.push(ch);
            } else if ch.is_ascii_punctuation() {
                if !piece.is_empty() && piece != " " {
                    flush_piece(&mut piece, &mut cache, out);
                }
                piece.push(ch);
                flush_piece(&mut piece, &mut cache, out);
            } else {
                piece.push(ch);
            }
        }
        flush_piece(&mut piece, &mut cache, out);
    }

    fn encode_unigram_into(&self, text: &str, out: &mut Vec<u32>) {
        let mut special_list: Vec<&String> = self
            .added_tokens
            .keys()
            .filter(|k| !k.is_empty() && text.contains(k.as_str()))
            .collect();
        special_list.sort_by_key(|a| std::cmp::Reverse(a.len()));

        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, &str, u32)> = None;
            for &sp in &special_list {
                if let Some(pos) = rest.find(sp.as_str())
                    && earliest.is_none_or(|(best_pos, _, _)| pos < best_pos)
                    && let Some(&id) = self.added_tokens.get(sp)
                {
                    earliest = Some((pos, sp.as_str(), id));
                }
            }
            if let Some((pos, sp, id)) = earliest {
                if pos > 0 {
                    self.encode_unigram_segment(&rest[..pos], out);
                }
                out.push(id);
                rest = &rest[pos + sp.len()..];
            } else {
                self.encode_unigram_segment(rest, out);
                break;
            }
        }
    }

    /// SentencePiece Unigram Viterbi dynamic-programming segmenter.
    fn encode_unigram_segment(&self, segment: &str, out: &mut Vec<u32>) {
        if segment.is_empty() {
            return;
        }
        let normalized: String = if self.metaspace {
            segment
                .chars()
                .map(|c| if c == ' ' { '▁' } else { c })
                .collect()
        } else {
            segment.to_owned()
        };
        let n = normalized.len();
        const MAX_PIECE_BYTES: usize = 64;
        // dp[i] = (best_log_prob, prev_byte_idx, token_id, is_byte_fallback)
        let mut dp: Vec<Option<(f32, usize, u32, bool)>> = vec![None; n + 1];
        dp[0] = Some((0.0, 0, 0, false));

        for start in 0..n {
            if !normalized.is_char_boundary(start) {
                continue;
            }
            let Some((base_score, _, _, _)) = dp[start] else {
                continue;
            };
            let mut max_end = (start + MAX_PIECE_BYTES).min(n);
            while max_end > start && !normalized.is_char_boundary(max_end) {
                max_end -= 1;
            }
            let mut matched_any = false;
            for (rel_off, ch) in normalized[start..max_end].char_indices() {
                let end = start + rel_off + ch.len_utf8();
                let sub = &normalized[start..end];
                if let Some(&id) = self.vocab.get(sub) {
                    matched_any = true;
                    let piece_score = self.scores.get(id as usize).copied().unwrap_or(-10.0);
                    let cand = base_score + piece_score;
                    if dp[end].is_none_or(|(cur, _, _, _)| cand > cur) {
                        dp[end] = Some((cand, start, id, false));
                    }
                }
            }
            if !matched_any
                && let Some(ch) = normalized[start..].chars().next()
            {
                let end = start + ch.len_utf8();
                let cand = base_score - 25.0;
                if dp[end].is_none_or(|(cur, _, _, _)| cand > cur) {
                    dp[end] = Some((cand, start, self.unk_id, true));
                }
            }
        }

        let mut rev_spans: Vec<(usize, usize, u32, bool)> = Vec::new();
        let mut cur = n;
        while cur > 0 {
            let Some((_, prev, id, is_fb)) = dp[cur] else {
                break;
            };
            rev_spans.push((prev, cur, id, is_fb));
            cur = prev;
        }
        for &(start, end, id, is_fb) in rev_spans.iter().rev() {
            if is_fb {
                for &b in &normalized.as_bytes()[start..end] {
                    let hex_tok = format!("<0x{b:02X}>");
                    out.push(self.vocab.get(&hex_tok).copied().unwrap_or(self.unk_id));
                }
            } else {
                out.push(id);
            }
        }
    }

    fn bpe_word_into(&self, word: &str, out: &mut Vec<u32>) {
        let mut symbols: Vec<String> = if self.metaspace {
            word.chars()
                .map(|c| if c == ' ' { "▁".to_owned() } else { c.to_string() })
                .collect()
        } else {
            word.as_bytes()
                .iter()
                .map(|&b| self.byte_encoder[b as usize].to_string())
                .collect()
        };
        if symbols.is_empty() {
            return;
        }
        loop {
            if symbols.len() < 2 {
                break;
            }
            let mut best_pair: Option<(usize, usize)> = None;
            for i in 0..symbols.len() - 1 {
                if let Some(&rank) = self
                    .merges
                    .get(&(symbols[i].clone(), symbols[i + 1].clone()))
                    && best_pair.is_none_or(|(_, best_rank)| rank < best_rank)
                {
                    best_pair = Some((i, rank));
                }
            }
            let Some((idx, _)) = best_pair else {
                break;
            };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols.splice(idx..=idx + 1, std::iter::once(merged));
        }

        for sym in symbols {
            if let Some(&id) = self.vocab.get(&sym) {
                out.push(id);
            } else if self.metaspace {
                for b in sym.as_bytes() {
                    let hex_tok = format!("<0x{b:02X}>");
                    out.push(self.vocab.get(&hex_tok).copied().unwrap_or(self.unk_id));
                }
            } else {
                out.push(self.unk_id);
            }
        }
    }
}

fn decoder_uses_metaspace(decoder: Option<&serde_json::Value>) -> bool {
    let Some(val) = decoder else {
        return false;
    };
    let kind = val
        .get("type")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("");
    if kind.eq_ignore_ascii_case("Metaspace") {
        return true;
    }
    if kind.eq_ignore_ascii_case("Replace") {
        let pat_str = val
            .get("pattern")
            .and_then(|p| p.get("String"))
            .and_then(serde_json::Value::as_str);
        let content = val.get("content").and_then(serde_json::Value::as_str);
        if pat_str == Some("▁") && content == Some(" ") {
            return true;
        }
    }
    if kind.eq_ignore_ascii_case("Sequence")
        && let Some(items) = val.get("decoders").and_then(serde_json::Value::as_array)
    {
        return items.iter().any(|item| decoder_uses_metaspace(Some(item)));
    }
    false
}

fn is_preserved_reasoning_or_tool_token(tok: &str) -> bool {
    matches!(
        tok,
        "<think>"
            | "</think>"
            | "<tool_call>"
            | "</tool_call>"
            | "<|channel>"
            | "<channel|>"
            | "<|python_tag|>"
            | "[TOOL_CALLS]"
    )
}

fn clamp_utf8_prefix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn is_cjk(ch: char) -> bool {
    matches!(
        ch as u32,
        0x4E00..=0x9FFF | 0x3400..=0x4DBF | 0xF900..=0xFAFF
    )
}

fn build_gpt2_byte_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut enc = ['\0'; 256];
    let mut dec = HashMap::with_capacity(256);
    let mut present = [false; 256];
    for b in 33u8..=126 {
        present[b as usize] = true;
    }
    for b in 161u8..=172 {
        present[b as usize] = true;
    }
    for b in 174u8..=255 {
        present[b as usize] = true;
    }
    let mut extra = 0u32;
    for b in 0u16..256 {
        let ch = if present[b as usize] {
            char::from(b as u8)
        } else {
            let c = char::from_u32(256 + extra).unwrap_or(' ');
            extra += 1;
            c
        };
        enc[b as usize] = ch;
        dec.insert(ch, b as u8);
    }
    (enc, dec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen_gguf_preserves_reasoning_boundaries_and_single_digits() -> Result<(), Box<dyn std::error::Error>> {
        let vocab = ["Ċ", "ĊĊ", "1", "2", "12", "<think>", "</think>"].iter()
            .enumerate().map(|(i, t)| (t.to_string(), i as u32)).collect();
        for pre in ["qwen2", "qwen35", "qwen4", "qwen4exp"] {
            let pat = super::HfTokenizer::gguf_bpe_pre_pattern(pre)
                .ok_or_else(|| format!("missing pattern for {pre}"))?;
            let tok = super::HfTokenizer::gguf_native_bpe(
                pre,
                pat,
                &vocab,
                &["Ċ Ċ".to_owned(), "1 2".to_owned()],
                ["<think>".to_owned(), "</think>".to_owned()].into_iter(),
            )?;
            let enc = tok.encode("<think>\n\n</think>\n\n12", false).map_err(|e| e.to_string())?;
            assert_eq!(enc.get_ids(), [5, 1, 6, 1, 2, 3]);
        }
        Ok(())
    }

    #[test]
    fn incremental_utf8_decoder_reassembles_split_multibyte_chinese_and_preserves_tags()
    -> Result<(), Box<dyn std::error::Error>> {
        // Split 3-byte UTF-8 '中' (0xE4 0xB8 0xAD) across two <0xXX> tokens + preserved <think>
        let json = r#"{
            "added_tokens": [
                {"id": 10, "content": "<think>", "special": true},
                {"id": 11, "content": "</think>", "special": true}
            ],
            "model": {
                "type": "Unigram",
                "vocab": [
                    ["<unk>", 0.0],
                    ["▁hi", -1.0],
                    ["▁", -2.0],
                    ["h", -3.0],
                    ["i", -3.0],
                    ["<0xE4>", -5.0],
                    ["<0xB8>", -5.0],
                    ["<0xAD>", -5.0]
                ],
                "unk_id": 0
            }
        }"#;
        let tok = HfTokenizer::from_json_str(json)?;
        assert_eq!(tok.encode(" hi", false), vec![1]);

        let mut dec = IncrementalUtf8Decoder::new();
        assert_eq!(dec.push_token(&tok, 10), "<think>");
        assert_eq!(dec.push_token(&tok, 5), "");
        assert_eq!(dec.push_token(&tok, 6), "");
        assert_eq!(dec.push_token(&tok, 7), "中");
        assert_eq!(dec.push_token(&tok, 11), "</think>");
        assert_eq!(dec.finish(), "");
        assert_eq!(tok.decode(&[10, 5, 6, 7, 11]), "<think>中</think>");
        Ok(())
    }

    #[test]
    fn gemma4_sequence_replace_decoder_enables_metaspace_even_with_gpt2_char_in_vocab()
    -> Result<(), Box<dyn std::error::Error>> {
        let json = r#"{
            "decoder": {
                "type": "Sequence",
                "decoders": [
                    {"type": "Replace", "pattern": {"String": "▁"}, "content": " "},
                    {"type": "ByteFallback"},
                    {"type": "Fuse"}
                ]
            },
            "model": {
                "type": "BPE",
                "vocab": {
                    "<unk>": 0,
                    "▁": 1,
                    "Ġ": 2,
                    "The": 3,
                    "▁capital": 4,
                    "▁of": 5,
                    "▁France": 6
                },
                "merges": []
            }
        }"#;
        let tok = HfTokenizer::from_json_str(json)?;
        let mut dec = IncrementalUtf8Decoder::new();
        let mut streamed = String::new();
        for id in [3u32, 4, 5, 6] {
            streamed.push_str(&dec.push_token(&tok, id));
        }
        streamed.push_str(&dec.finish());
        assert_eq!(streamed, "The capital of France");
        assert_eq!(tok.decode(&[3, 4, 5, 6]), "The capital of France");
        Ok(())
    }

    #[test]
    fn from_gguf_bert_maps_to_wordpiece() -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let path = tmp.path().join("bert_tok.gguf");
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&2u64.to_le_bytes());

        let push_s = |b: &mut Vec<u8>, s: &str| {
            b.extend_from_slice(&(s.len() as u64).to_le_bytes());
            b.extend_from_slice(s.as_bytes());
        };
        push_s(&mut buf, "tokenizer.ggml.model");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_s(&mut buf, "bert");

        push_s(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        let toks = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "hello", "world"];
        buf.extend_from_slice(&(toks.len() as u64).to_le_bytes());
        for t in toks {
            push_s(&mut buf, t);
        }
        std::fs::write(&path, &buf)?;

        let store = crate::loader::gguf::GgufStore::open(&path)?;
        let tok = HfTokenizer::from_gguf(&store)?;
        assert_eq!(tok.kind, TokenizerKind::WordPiece);
        assert_eq!(tok.encode("hello world", true), vec![2, 4, 5, 3]);
        Ok(())
    }

    #[test]
    fn from_gguf_native_bpe_respects_smaug_tekken_gpt4o_minimax_digit_rules()
    -> Result<(), Box<dyn std::error::Error>> {
        let build_bpe = |pre: &str| -> Result<HfTokenizer, Box<dyn std::error::Error>> {
            let tmp = tempfile::tempdir()?;
            let path = tmp.path().join(format!("{pre}.gguf"));
            let mut buf = Vec::new();
            buf.extend_from_slice(b"GGUF");
            buf.extend_from_slice(&3u32.to_le_bytes());
            buf.extend_from_slice(&0u64.to_le_bytes());
            buf.extend_from_slice(&5u64.to_le_bytes());
            let push_s = |b: &mut Vec<u8>, s: &str| {
                b.extend_from_slice(&(s.len() as u64).to_le_bytes());
                b.extend_from_slice(s.as_bytes());
            };
            for (k, v) in [
                ("tokenizer.ggml.model", "gpt2"),
                ("tokenizer.ggml.pre", pre),
            ] {
                push_s(&mut buf, k);
                buf.extend_from_slice(&8u32.to_le_bytes());
                push_s(&mut buf, v);
            }
            let toks = ["7", "4", "2", "9", "74", "29", "742", "<|im_end|>"];
            push_s(&mut buf, "tokenizer.ggml.tokens");
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(toks.len() as u64).to_le_bytes());
            for t in toks {
                push_s(&mut buf, t);
            }
            let types: [i32; 8] = [1, 1, 1, 1, 1, 1, 1, 3];
            push_s(&mut buf, "tokenizer.ggml.token_type");
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&5u32.to_le_bytes());
            buf.extend_from_slice(&(types.len() as u64).to_le_bytes());
            for ty in types {
                buf.extend_from_slice(&ty.to_le_bytes());
            }
            let merges = ["7 4", "2 9", "74 2"];
            push_s(&mut buf, "tokenizer.ggml.merges");
            buf.extend_from_slice(&9u32.to_le_bytes());
            buf.extend_from_slice(&8u32.to_le_bytes());
            buf.extend_from_slice(&(merges.len() as u64).to_le_bytes());
            for m in merges {
                push_s(&mut buf, m);
            }
            std::fs::write(&path, &buf)?;
            let store = crate::loader::gguf::GgufStore::open(&path)?;
            Ok(HfTokenizer::from_gguf(&store)?)
        };

        // Llama-3 / smaug-bpe / gpt-4o / minimax-m2 split digits in 3-digit groups: "7429" -> ["742", "9"]
        for pre in ["smaug-bpe", "gpt-4o", "minimax-m2"] {
            let tok = build_bpe(pre)?;
            assert_eq!(tok.encode("7429", false), vec![6, 3], "pre={pre}");
            assert_eq!(tok.encode("<|im_end|>", false), vec![7], "pre={pre}");
        }
        // Tekken splits single digits: "7429" -> ["7", "4", "2", "9"]
        let tekken = build_bpe("tekken")?;
        assert_eq!(tekken.encode("7429", false), vec![0, 1, 2, 3]);
        Ok(())
    }
}
