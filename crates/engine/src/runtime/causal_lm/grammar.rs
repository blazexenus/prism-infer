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
    matcher: Option<Matcher>,
    tok_env: TokEnv,
    pub(super) phase: ThinkGatePhase,
    vocab_size: usize,
    pending_tokens: Vec<u32>,
    cached_mask: Option<SimpleVob>,
    pub(super) thinking_budget: Option<u32>,
    pub(super) thinking_tokens_used: u32,
    close_think_tokens: Vec<u32>,
    close_think_cursor: usize,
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
        let close_think_tokens = resolve_close_think_tokens(&model.tok_env, &model.tokenizer, vocab_size);
        Ok(Self {
            matcher: Some(matcher),
            tok_env: Arc::clone(&model.tok_env),
            phase,
            vocab_size,
            pending_tokens: Vec::new(),
            cached_mask: None,
            thinking_budget: None,
            thinking_tokens_used: 0,
            close_think_tokens,
            close_think_cursor: 0,
        })
    }

    /// Creates a standalone thinking-budget controller without an external structured grammar.
    #[must_use]
    pub(super) fn new_thinking_budget_only(
        tok_env: TokEnv,
        tokenizer: &HfTokenizer,
        prompt: &str,
        vocab_size: usize,
        thinking_budget: Option<u32>,
    ) -> Self {
        let phase = if prompt_has_unclosed_think(prompt) {
            ThinkGatePhase::InThink
        } else {
            ThinkGatePhase::AwaitingThink
        };
        let close_think_tokens = resolve_close_think_tokens(&tok_env, tokenizer, vocab_size);
        Self {
            matcher: None,
            tok_env,
            phase,
            vocab_size,
            pending_tokens: Vec::new(),
            cached_mask: None,
            thinking_budget,
            thinking_tokens_used: 0,
            close_think_tokens,
            close_think_cursor: 0,
        }
    }

    /// Attaches an optional thinking-token budget that smoothly forces `</think>` once reached.
    #[must_use]
    pub(super) fn with_thinking_budget(mut self, budget: Option<u32>) -> Self {
        self.thinking_budget = budget;
        self
    }

    fn forced_close_think_token(&self) -> Option<u32> {
        if self.phase != ThinkGatePhase::InThink {
            return None;
        }
        let budget = self.thinking_budget?;
        if self.thinking_tokens_used < budget {
            return None;
        }
        self.close_think_tokens.get(self.close_think_cursor).copied()
    }

    /// Returns `true` when `AwaitingThink` requires host-side `<think>` prefix union masking.
    pub(super) fn requires_host_fallback(&self) -> bool {
        self.phase == ThinkGatePhase::AwaitingThink && self.matcher.is_some()
    }

    /// Returns the active `llguidance` (or forced `</think>`) vocab bitmask,
    /// or `None` during unconstrained decoding.
    pub(super) fn active_bitmask(&mut self) -> Result<Option<&[u32]>, InferError> {
        match self.phase {
            ThinkGatePhase::AwaitingThink => {
                self.cached_mask = None;
                Ok(None)
            }
            ThinkGatePhase::InThink => {
                if let Some(tok) = self.forced_close_think_token() {
                    let mut mask = SimpleVob::alloc(self.vocab_size.max(1));
                    if (tok as usize) < self.vocab_size {
                        mask.allow_token(tok);
                    }
                    if mask.num_set() == 0 {
                        self.cached_mask = None;
                        return Ok(None);
                    }
                    self.cached_mask = Some(mask);
                    return Ok(self.cached_mask.as_ref().map(SimpleVob::as_slice));
                }
                self.cached_mask = None;
                Ok(None)
            }
            ThinkGatePhase::GrammarActive => {
                let Some(matcher) = &mut self.matcher else {
                    self.cached_mask = None;
                    return Ok(None);
                };
                let mask = matcher.compute_mask_or_eos().map_err(|e| {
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
            ThinkGatePhase::InThink => {
                if let Some(tok) = self.forced_close_think_token() {
                    let tok_idx = tok as usize;
                    if tok_idx >= logits.len() {
                        return Err(InferError::InvalidRequest(format!(
                            "forced </think> token id {tok} exceeds logits len {}",
                            logits.len()
                        )));
                    }
                    for (idx, logit) in logits.iter_mut().enumerate() {
                        if idx != tok_idx {
                            *logit = f32::NEG_INFINITY;
                        }
                    }
                }
                Ok(())
            }
            ThinkGatePhase::GrammarActive => {
                let Some(matcher) = &mut self.matcher else {
                    return Ok(());
                };
                let mask = matcher.compute_mask_or_eos().map_err(|e| {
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
                let Some(matcher) = &mut self.matcher else {
                    return Ok(());
                };
                let trimmed = emitted_text.trim_start();
                let rem = "<think>".strip_prefix(trimmed).unwrap_or("<think>");
                let allow_grammar_now = trimmed.is_empty();
                let mask = if allow_grammar_now {
                    Some(matcher.compute_mask_or_eos().map_err(|e| {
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
                if let Some(matcher) = &mut self.matcher
                    && !matcher.is_stopped()
                {
                    matcher.consume_token(token_id).map_err(|e| {
                        InferError::InvalidRequest(format!("llguidance consume_token failed: {e}"))
                    })?;
                }
                Ok(())
            }
            ThinkGatePhase::InThink => {
                if let Some(expected) = self.forced_close_think_token() {
                    if token_id == expected {
                        self.close_think_cursor += 1;
                    }
                } else {
                    self.thinking_tokens_used = self.thinking_tokens_used.saturating_add(1);
                }

                if let Some(close_pos) = emitted_text.find("</think>") {
                    self.transition_after_think_close(emitted_text, close_pos, tokenizer)?;
                } else if self.close_think_cursor > 0
                    && self.close_think_cursor >= self.close_think_tokens.len()
                {
                    self.phase = ThinkGatePhase::GrammarActive;
                    self.close_think_cursor = 0;
                }
                Ok(())
            }
            ThinkGatePhase::AwaitingThink => {
                if self.matcher.is_some() {
                    self.pending_tokens.push(token_id);
                }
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
                    if self.matcher.is_some() {
                        let pending = std::mem::take(&mut self.pending_tokens);
                        self.consume_tokens_strict(&pending, "consume pending tokens")?;
                    }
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
        self.close_think_cursor = 0;
        if self.matcher.is_some() {
            let after = &emitted_text[close_pos + "</think>".len()..];
            if !after.is_empty() {
                let trailing = tokenizer.encode(after, false);
                self.consume_tokens_strict(&trailing, "consume trailing tokens after </think>")?;
            }
        }
        Ok(())
    }

    fn consume_tokens_strict(&mut self, tokens: &[u32], context: &str) -> Result<(), InferError> {
        let Some(matcher) = &mut self.matcher else {
            return Ok(());
        };
        if tokens.is_empty() {
            return Ok(());
        }
        let consumed = matcher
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

fn resolve_close_think_tokens(
    tok_env: &TokEnv,
    tokenizer: &HfTokenizer,
    vocab_size: usize,
) -> Vec<u32> {
    if let Some(id) = tokenizer.token_id("</think>")
        && (id as usize) < vocab_size
    {
        return vec![id];
    }
    let seq = tokenizer.encode("</think>", false);
    if seq.is_empty() || !seq.iter().all(|&id| (id as usize) < vocab_size) {
        return Vec::new();
    }
    if tokenizer.decode(&seq).contains("</think>") {
        return seq;
    }
    let trie = tok_env.tok_trie();
    let trie_vocab = trie.vocab_size();
    let mut raw_bytes = Vec::new();
    for &id in &seq {
        if (id as usize) >= trie_vocab {
            return Vec::new();
        }
        let tok = trie.token(id);
        let stripped = tok.strip_prefix(&[TokTrie::SPECIAL_TOKEN_MARKER]).unwrap_or(tok);
        raw_bytes.extend_from_slice(stripped);
    }
    if raw_bytes == b"</think>" {
        return seq;
    }
    Vec::new()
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


#[cfg(test)]
mod budget_tests {
    use std::sync::Arc;

    use llguidance::api::TopLevelGrammar;
    use llguidance::toktrie::{TokEnv, TokRxInfo, TokTrie, TokenId, TokenizerEnv};

    use super::{GrammarController, ThinkGatePhase};
    use crate::frontend::StructuredGrammarPlan;
    use crate::placement::config::ModelArchConfig;
    use crate::runtime::causal_lm::CausalLmModel;
    use crate::runtime::tokenizer::HfTokenizer;
    use prism_hal::HalDevice;
    use prism_protocol::{AccelBackend, QuantizationMode};

    struct MiniTokEnv(TokTrie);

    impl TokenizerEnv for MiniTokEnv {
        fn tok_trie(&self) -> &TokTrie {
            &self.0
        }

        fn tokenize_bytes(&self, _s: &[u8]) -> Vec<TokenId> {
            Vec::new()
        }

        fn tokenize_is_canonical(&self) -> bool {
            false
        }
    }

    fn build_mini_tok_env(vocab: &[&str], eos: u32) -> TokEnv {
        let mut words: Vec<Vec<u8>> = vocab.iter().map(|s| s.as_bytes().to_vec()).collect();
        if let Some(slot) = words.get_mut(eos as usize) {
            slot.insert(0, TokTrie::SPECIAL_TOKEN_MARKER);
        }
        let info = TokRxInfo::new(words.len() as u32, eos);
        Arc::new(MiniTokEnv(TokTrie::from(&info, &words)))
    }

    #[test]
    fn thinking_budget_only_forces_multi_token_close_think_and_resumes_prose()
    -> Result<(), Box<dyn std::error::Error>> {
        let tok_json = r#"{
            "model": {
                "type": "BPE",
                "vocab": {
                    "a": 0,
                    "b": 1,
                    "</": 2,
                    "think": 3,
                    ">": 4,
                    "<|eos|>": 5,
                    "<": 6,
                    "/": 7,
                    "t": 8,
                    "h": 9,
                    "i": 10,
                    "n": 11,
                    "k": 12,
                    "th": 13,
                    "thi": 14,
                    "thin": 15
                },
                "merges": ["< /", "t h", "th i", "thi n", "thin k"]
            }
        }"#;
        let tokenizer = HfTokenizer::from_json_str(tok_json)?;
        assert_eq!(tokenizer.encode("</think>", false), vec![2, 3, 4]);
        let tok_env = build_mini_tok_env(
            &[
                "a", "b", "</", "think", ">", "<|eos|>", "<", "/", "t", "h", "i", "n", "k", "th",
                "thi", "thin",
            ],
            5,
        );
        let mut ctrl = GrammarController::new_thinking_budget_only(
            tok_env,
            &tokenizer,
            "<|im_start|>assistant\n<think>\n",
            16,
            Some(2),
        );
        assert_eq!(ctrl.phase, ThinkGatePhase::InThink);
        assert_eq!(ctrl.thinking_budget, Some(2));
        assert_eq!(ctrl.thinking_tokens_used, 0);

        // Step 0 & 1: unconstrained inside <think> before hitting budget=2.
        let mut logits = vec![1.0f32; 16];
        ctrl.apply_mask(&mut logits, "")?;
        assert!(logits.iter().all(|v| v.is_finite()));
        assert!(ctrl.active_bitmask()?.is_none());
        ctrl.on_sampled(0, "a", &tokenizer)?;
        assert_eq!(ctrl.thinking_tokens_used, 1);

        ctrl.apply_mask(&mut logits, "a")?;
        assert!(logits.iter().all(|v| v.is_finite()));
        ctrl.on_sampled(1, "ab", &tokenizer)?;
        assert_eq!(ctrl.thinking_tokens_used, 2);
        assert_eq!(ctrl.phase, ThinkGatePhase::InThink);

        // Budget reached: force multi-token sequence "</", "think", ">".
        let mut emitted = String::from("ab");
        for expected_tok in [2u32, 3u32, 4u32] {
            let mut step_logits = vec![1.0f32; 16];
            ctrl.apply_mask(&mut step_logits, &emitted)?;
            for (idx, val) in step_logits.iter().enumerate() {
                if idx == expected_tok as usize {
                    assert!(val.is_finite(), "expected token {expected_tok} to stay allowed");
                } else {
                    assert_eq!(*val, f32::NEG_INFINITY, "unexpected allowed idx {idx}");
                }
            }
            let piece = match expected_tok {
                2 => "</",
                3 => "think",
                4 => ">",
                _ => "",
            };
            emitted.push_str(piece);
            ctrl.on_sampled(expected_tok, &emitted, &tokenizer)?;
        }

        // Smoothly exited InThink into unconstrained normal prose output.
        assert_eq!(ctrl.phase, ThinkGatePhase::GrammarActive);
        let mut prose_logits = vec![1.0f32; 16];
        ctrl.apply_mask(&mut prose_logits, &emitted)?;
        assert!(prose_logits.iter().all(|v| v.is_finite()));
        assert!(ctrl.active_bitmask()?.is_none());
        Ok(())
    }

    #[test]
    fn with_thinking_budget_closes_think_and_hands_off_to_downstream_grammar()
    -> Result<(), Box<dyn std::error::Error>> {
        let tmp = tempfile::tempdir()?;
        let dir = tmp.path();
        let cfg = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 16,
            "hidden_size": 16,
            "intermediate_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 32,
            "tie_word_embeddings": true,
            "eos_token_id": 15
        }"#;
        std::fs::write(dir.join("config.json"), cfg)?;
        let tok = r#"{
            "added_tokens": [
                {"id": 12, "content": "<think>", "special": true},
                {"id": 13, "content": "</think>", "special": true},
                {"id": 14, "content": "<|im_start|>", "special": true},
                {"id": 15, "content": "<|im_end|>", "special": true}
            ],
            "model": {
                "type": "BPE",
                "vocab": {
                    "{": 0, "}": 1, "\"": 2, ":": 3, "a": 4, "1": 5, " ": 6,
                    "h": 7, "i": 8, "e": 9, "l": 10, "o": 11,
                    "<think>": 12, "</think>": 13, "<|im_start|>": 14, "<|im_end|>": 15
                },
                "merges": []
            }
        }"#;
        std::fs::write(dir.join("tokenizer.json"), tok)?;
        let ones16 = vec![1.0f32; 16];
        let ones8 = vec![1.0f32; 8];
        crate::runtime::causal_lm::tests::write_safetensors(
            &dir.join("model.safetensors"),
            &[
                ("model.embed_tokens.weight", vec![16, 16], crate::runtime::causal_lm::tests::make_f32(256, 1, 0.03)),
                ("model.norm.weight", vec![16], ones16.clone()),
                ("model.layers.0.input_layernorm.weight", vec![16], ones16.clone()),
                ("model.layers.0.self_attn.q_proj.weight", vec![16, 16], crate::runtime::causal_lm::tests::make_f32(256, 2, 0.02)),
                ("model.layers.0.self_attn.k_proj.weight", vec![8, 16], crate::runtime::causal_lm::tests::make_f32(128, 3, 0.02)),
                ("model.layers.0.self_attn.v_proj.weight", vec![8, 16], crate::runtime::causal_lm::tests::make_f32(128, 4, 0.02)),
                ("model.layers.0.self_attn.o_proj.weight", vec![16, 16], crate::runtime::causal_lm::tests::make_f32(256, 5, 0.02)),
                ("model.layers.0.self_attn.q_norm.weight", vec![8], ones8.clone()),
                ("model.layers.0.self_attn.k_norm.weight", vec![8], ones8),
                ("model.layers.0.post_attention_layernorm.weight", vec![16], ones16),
                ("model.layers.0.mlp.gate_proj.weight", vec![32, 16], crate::runtime::causal_lm::tests::make_f32(512, 6, 0.02)),
                ("model.layers.0.mlp.up_proj.weight", vec![32, 16], crate::runtime::causal_lm::tests::make_f32(512, 7, 0.02)),
                ("model.layers.0.mlp.down_proj.weight", vec![16, 32], crate::runtime::causal_lm::tests::make_f32(512, 8, 0.02)),
            ],
        )?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;
        let arch = ModelArchConfig::from_model_dir(dir)?;
        let model = CausalLmModel::load_with_quant(
            &dev,
            "budget-grammar".to_owned(),
            dir,
            None,
            arch,
            QuantizationMode::Float,
        )?;
        let plan = StructuredGrammarPlan {
            grammar: TopLevelGrammar::from_regex("a+"),
            delay_until_think_close: true,
            auto_disable_thinking: false,
        };
        let mut ctrl = GrammarController::new(&model, &plan, "<|im_start|>assistant\n<think>\n", 16)?
            .with_thinking_budget(Some(1));
        assert_eq!(ctrl.phase, ThinkGatePhase::InThink);

        // 1 thinking token allowed before budget hits.
        ctrl.on_sampled(7, "h", &model.tokenizer)?;
        assert_eq!(ctrl.thinking_tokens_used, 1);

        // Budget reached -> active_bitmask allows ONLY </think> (id 13).
        let bitmask = ctrl.active_bitmask()?.ok_or("expected forced </think> bitmask")?;
        assert_eq!((bitmask[0] >> 13) & 1, 1);
        assert_eq!(bitmask[0].count_ones(), 1);

        ctrl.on_sampled(13, "h</think>", &model.tokenizer)?;
        assert_eq!(ctrl.phase, ThinkGatePhase::GrammarActive);

        // Downstream regex "a+" now enforces token "a" (id 4) and masks "h" (id 7).
        let mut logits = vec![1.0f32; 16];
        ctrl.apply_mask(&mut logits, "h</think>")?;
        assert!(logits[4].is_finite());
        assert_eq!(logits[7], f32::NEG_INFINITY);
        Ok(())
    }
}
