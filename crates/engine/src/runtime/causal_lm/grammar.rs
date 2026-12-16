//! `llguidance` constrained decoding controller and `TokTrie` byte environment.

use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::Arc;

use llguidance::toktrie::{SimpleVob, TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};
use llguidance::{Matcher, token_bytes_from_tokenizer_json};
use serde::Deserialize;

use crate::error::InferError;
use crate::frontend::StructuredGrammarPlan;
use crate::placement::config::ModelArchConfig;
use crate::runtime::tokenizer::HfTokenizer;

use super::CausalLmModel;

pub(super) struct CausalTokEnv {
    trie: TokTrie,
    tokenizer: HfTokenizer,
}

impl TokenizerEnv for CausalTokEnv {
    fn tok_trie(&self) -> &TokTrie {
        &self.trie
    }

    fn tokenize_bytes(&self, s: &[u8]) -> Vec<TokenId> {
        let text = String::from_utf8_lossy(s);
        self.tokenizer.encode(&text, false)
    }

    fn tokenize_is_canonical(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ThinkGatePhase {
    AwaitingThink,
    InThink,
    GrammarActive,
}

pub(super) struct GrammarController {
    matcher: Matcher,
    tok_env: TokEnv,
    pub(super) phase: ThinkGatePhase,
    vocab_size: usize,
    pending_tokens: Vec<u32>,
    cached_mask: Option<SimpleVob>,
}

impl GrammarController {
    pub(super) fn new(
        model: &CausalLmModel,
        plan: &StructuredGrammarPlan,
        prompt: &str,
        vocab_size: usize,
    ) -> Result<Self, InferError> {
        let factory = model.grammar_factory()?;
        let matcher = Matcher::new(factory.create_parser(plan.grammar.clone()));
        if let Some(err) = matcher.get_error() {
            return Err(InferError::InvalidRequest(format!(
                "llguidance matcher initialization failed: {err}"
            )));
        }
        let phase = if prompt_has_unclosed_think(prompt) {
            ThinkGatePhase::InThink
        } else if plan.delay_until_think_close {
            ThinkGatePhase::AwaitingThink
        } else {
            ThinkGatePhase::GrammarActive
        };
        Ok(Self {
            matcher,
            tok_env: Arc::clone(&model.tok_env),
            phase,
            vocab_size,
            pending_tokens: Vec::new(),
            cached_mask: None,
        })
    }

    /// Returns `true` when `AwaitingThink` requires host-side `<think>` prefix union masking.
    pub(super) fn requires_host_fallback(&self) -> bool {
        self.phase == ThinkGatePhase::AwaitingThink
    }

    /// Returns the active `llguidance` vocab bitmask when in constrained phase (`GrammarActive`),
    /// or `None` during unconstrained (`InThink` / `AwaitingThink`) phases.
    pub(super) fn active_bitmask(&mut self) -> Result<Option<&[u32]>, InferError> {
        match self.phase {
            ThinkGatePhase::AwaitingThink | ThinkGatePhase::InThink => {
                self.cached_mask = None;
                Ok(None)
            }
            ThinkGatePhase::GrammarActive => {
                let mask = self.matcher.compute_mask_or_eos().map_err(|e| {
                    InferError::InvalidRequest(format!("llguidance compute_mask failed: {e}"))
                })?;
                if mask.num_set() == 0 {
                    return Err(InferError::InvalidRequest(
                        "llguidance produced an empty token mask".to_owned(),
                    ));
                }
                self.cached_mask = Some(mask);
                Ok(self.cached_mask.as_ref().map(SimpleVob::as_slice))
            }
        }
    }

    pub(super) fn apply_mask(
        &mut self,
        logits: &mut [f32],
        emitted_text: &str,
    ) -> Result<(), InferError> {
        match self.phase {
            ThinkGatePhase::InThink => Ok(()),
            ThinkGatePhase::GrammarActive => {
                let mask = self.matcher.compute_mask_or_eos().map_err(|e| {
                    InferError::InvalidRequest(format!("llguidance compute_mask failed: {e}"))
                })?;
                if mask.num_set() == 0 {
                    return Err(InferError::InvalidRequest(
                        "llguidance produced an empty token mask".to_owned(),
                    ));
                }
                for (idx, logit) in logits.iter_mut().enumerate() {
                    if idx >= mask.len() || !mask.is_allowed(idx as u32) {
                        *logit = f32::NEG_INFINITY;
                    }
                }
                Ok(())
            }
            ThinkGatePhase::AwaitingThink => {
                let trimmed = emitted_text.trim_start();
                let rem = "<think>".strip_prefix(trimmed).unwrap_or("<think>");
                let allow_grammar_now = trimmed.is_empty();
                let mask = if allow_grammar_now {
                    Some(self.matcher.compute_mask_or_eos().map_err(|e| {
                        InferError::InvalidRequest(format!("llguidance compute_mask failed: {e}"))
                    })?)
                } else {
                    None
                };
                let trie = self.tok_env.tok_trie();
                let trie_vocab = trie.vocab_size();
                let mut allowed_flags = vec![false; logits.len()];
                let mut any_allowed = false;
                for (idx, flag) in allowed_flags.iter_mut().enumerate() {
                    let g_ok = mask
                        .as_ref()
                        .is_some_and(|m| idx < m.len() && m.is_allowed(idx as u32));
                    let t_ok = if idx < trie_vocab && idx < self.vocab_size {
                        let raw = trie.token(idx as u32);
                        let stripped = raw
                            .strip_prefix(&[TokTrie::SPECIAL_TOKEN_MARKER])
                            .unwrap_or(raw);
                        if stripped.is_empty() {
                            false
                        } else {
                            // Only permit `<think>` prefix/continuation tokens here; leading
                            // whitespace must be explicitly allowed by `g_ok` from the grammar.
                            let rem_bytes = rem.as_bytes();
                            rem_bytes.starts_with(stripped) || stripped.starts_with(rem_bytes)
                        }
                    } else {
                        false
                    };
                    if g_ok || t_ok {
                        *flag = true;
                        any_allowed = true;
                    }
                }
                if !any_allowed {
                    return Err(InferError::InvalidRequest(
                        "llguidance awaiting-think produced an empty token mask".to_owned(),
                    ));
                }
                for (logit, allowed) in logits.iter_mut().zip(allowed_flags.iter()) {
                    if !*allowed {
                        *logit = f32::NEG_INFINITY;
                    }
                }
                Ok(())
            }
        }
    }

    pub(super) fn on_sampled(
        &mut self,
        token_id: u32,
        emitted_text: &str,
        tokenizer: &HfTokenizer,
    ) -> Result<(), InferError> {
        self.cached_mask = None;
        match self.phase {
            ThinkGatePhase::GrammarActive => {
                if !self.matcher.is_stopped() {
                    self.matcher.consume_token(token_id).map_err(|e| {
                        InferError::InvalidRequest(format!("llguidance consume_token failed: {e}"))
                    })?;
                }
                Ok(())
            }
            ThinkGatePhase::InThink => {
                if let Some(close_pos) = emitted_text.find("</think>") {
                    self.transition_after_think_close(emitted_text, close_pos, tokenizer)?;
                }
                Ok(())
            }
            ThinkGatePhase::AwaitingThink => {
                self.pending_tokens.push(token_id);
                let trimmed = emitted_text.trim_start();
                if trimmed.starts_with("<think>") {
                    self.pending_tokens.clear();
                    if let Some(close_pos) = emitted_text.find("</think>") {
                        self.transition_after_think_close(emitted_text, close_pos, tokenizer)?;
                    } else {
                        self.phase = ThinkGatePhase::InThink;
                    }
                } else if !trimmed.is_empty() && !"<think>".starts_with(trimmed) {
                    self.phase = ThinkGatePhase::GrammarActive;
                    let pending = std::mem::take(&mut self.pending_tokens);
                    self.consume_tokens_strict(&pending, "consume pending tokens")?;
                }
                Ok(())
            }
        }
    }

    fn transition_after_think_close(
        &mut self,
        emitted_text: &str,
        close_pos: usize,
        tokenizer: &HfTokenizer,
    ) -> Result<(), InferError> {
        self.phase = ThinkGatePhase::GrammarActive;
        let after = &emitted_text[close_pos + "</think>".len()..];
        if !after.is_empty() {
            let trailing = tokenizer.encode(after, false);
            self.consume_tokens_strict(&trailing, "consume trailing tokens after </think>")?;
        }
        Ok(())
    }

    fn consume_tokens_strict(&mut self, tokens: &[u32], context: &str) -> Result<(), InferError> {
        if tokens.is_empty() {
            return Ok(());
        }
        let consumed = self
            .matcher
            .try_consume_tokens(tokens)
            .map_err(|e| InferError::InvalidRequest(format!("llguidance {context} failed: {e}")))?;
        if consumed != tokens.len() {
            return Err(InferError::InvalidRequest(format!(
                "llguidance {context} rejected token at index {consumed} (consumed {consumed}/{})",
                tokens.len()
            )));
        }
        Ok(())
    }
}

pub(super) fn prompt_has_unclosed_think(prompt: &str) -> bool {
    let tail = prompt
        .rsplit("<|im_start|>assistant")
        .next()
        .unwrap_or(prompt);
    match (tail.rfind("<think>"), tail.rfind("</think>")) {
        (Some(open), Some(close)) => close < open,
        (Some(_), None) => true,
        _ => false,
    }
}

#[derive(Debug, Deserialize)]
struct RawFallbackAddedToken {
    id: usize,
    content: String,
    #[serde(default)]
    special: bool,
}

#[derive(Debug, Deserialize)]
struct RawFallbackModel {
    #[serde(default)]
    vocab: HashMap<String, usize>,
}

#[derive(Debug, Deserialize)]
struct RawFallbackTokenizer {
    #[serde(default)]
    added_tokens: Vec<RawFallbackAddedToken>,
    #[serde(default)]
    model: Option<RawFallbackModel>,
}

pub(super) fn build_tok_env(
    model_dir: &Path,
    arch: &ModelArchConfig,
    tokenizer: &HfTokenizer,
) -> TokEnv {
    let vocab_size = arch.vocab_size.max(1);
    let mut words = vec![Vec::new(); vocab_size];

    let tok_json_path = {
        let p = model_dir.join("tokenizer.json");
        if p.is_file() {
            p
        } else {
            model_dir.join("tokenizer-compat").join("tokenizer.json")
        }
    };
    let mut loaded_from_json = false;
    if let Ok(raw_str) = std::fs::read_to_string(&tok_json_path)
        && let Ok(raw_val) = serde_json::from_str::<serde_json::Value>(&raw_str)
    {
        if let Ok(parsed_bytes) = token_bytes_from_tokenizer_json(&raw_val) {
            for (idx, b) in parsed_bytes.into_iter().take(vocab_size).enumerate() {
                words[idx] = b;
            }
            loaded_from_json = true;
        } else if let Ok(fb) = serde_json::from_str::<RawFallbackTokenizer>(&raw_str) {
            populate_fallback_token_bytes(&fb, &mut words);
            loaded_from_json = true;
        }
    }
    if !loaded_from_json {
        words = tokenizer.export_token_bytes(vocab_size, TokTrie::SPECIAL_TOKEN_MARKER);
    }

    let im_end_id = tokenizer.token_id("<|im_end|>");
    let mut eos_tokens: Vec<TokenId> = Vec::new();
    for id in im_end_id
        .into_iter()
        .chain(arch.eos_token_ids.iter().copied())
        .chain(tokenizer.token_id("<|endoftext|>"))
        .chain(tokenizer.token_id("<end_of_turn>"))
        .chain(tokenizer.token_id("</s>"))
        .chain(tokenizer.token_id("<eos>"))
    {
        if (id as usize) < vocab_size && !eos_tokens.contains(&id) {
            eos_tokens.push(id);
        }
    }
    if eos_tokens.is_empty() {
        eos_tokens.push(0);
    }

    dedup_tok_env_words(&mut words, &eos_tokens);

    let mut info = TokRxInfo::new(vocab_size as u32, eos_tokens[0]);
    info.tok_bos = arch.bos_token_id.filter(|&b| (b as usize) < vocab_size);
    info.tok_end_of_turn = im_end_id.filter(|&id| (id as usize) < vocab_size);

    let mut trie = TokTrie::from(&info, &words);
    if eos_tokens.len() > 1 {
        trie = trie.with_eos_tokens(&eos_tokens);
    }
    Arc::new(CausalTokEnv {
        trie,
        tokenizer: tokenizer.clone(),
    })
}

/// Ensures every EOS / chat-control token has a special-token marker and seeds `seen_bytes`
/// with EOS entries first so lower-index non-EOS duplicates cannot shadow or collide with them.
pub(super) fn dedup_tok_env_words(words: &mut [Vec<u8>], eos_tokens: &[TokenId]) {
    let mut seen_bytes: HashSet<Vec<u8>> = HashSet::new();
    for &eid in eos_tokens {
        let Some(slot) = words.get_mut(eid as usize) else {
            continue;
        };
        if slot.is_empty() {
            *slot = format!("<eos_{eid}>").into_bytes();
        }
        if slot.first().copied() != Some(TokTrie::SPECIAL_TOKEN_MARKER) {
            slot.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
        }
        if !seen_bytes.insert(slot.clone()) {
            *slot = format!("<eos_{eid}>").into_bytes();
            slot.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
            seen_bytes.insert(slot.clone());
        }
    }
    for (idx, w) in words.iter_mut().enumerate() {
        if eos_tokens.contains(&(idx as TokenId)) {
            continue;
        }
        if !w.is_empty() && !seen_bytes.insert(w.clone()) {
            w.clear();
        }
    }
}

fn populate_fallback_token_bytes(fb: &RawFallbackTokenizer, words: &mut [Vec<u8>]) {
    let byte_dec = build_gpt2_byte_decoder();
    for tok in &fb.added_tokens {
        if tok.id < words.len() {
            let mut bytes = tok.content.as_bytes().to_vec();
            let is_ctrl = tok.special
                || (tok.content.starts_with("<|") && tok.content.ends_with("|>"))
                || tok.content == "<s>"
                || tok.content == "</s>"
                || tok.content == "<eos>"
                || tok.content == "<end_of_turn>";
            if is_ctrl {
                bytes.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
            }
            words[tok.id] = bytes;
        }
    }
    if let Some(model) = &fb.model {
        for (name, &id) in &model.vocab {
            if id >= words.len() || !words[id].is_empty() {
                continue;
            }
            let decoded: Option<Vec<u8>> = name.chars().map(|c| byte_dec.get(&c).copied()).collect();
            words[id] = decoded.unwrap_or_else(|| name.as_bytes().to_vec());
        }
    }
}

fn build_gpt2_byte_decoder() -> HashMap<char, u8> {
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
        dec.insert(ch, b as u8);
    }
    dec
}

#[cfg(test)]
mod tests;
