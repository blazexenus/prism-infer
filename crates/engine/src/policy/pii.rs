//! Zero-IO in-process L1 PII redaction and streaming SSE sliding-window reversible restoration.
//!
//! When `enterprise.pii_redaction == false`, callers bypass this module with a single boolean check.

use std::collections::HashMap;
use std::hint::black_box;

/// Pure-Rust zero-IO PII redactor supporting deterministic per-session placeholders.
#[derive(Debug, Clone, Default)]
pub struct PiiRedactor;

impl PiiRedactor {
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    #[must_use]
    pub fn start_session(&self) -> RedactSession {
        RedactSession::new()
    }
}

/// Per-request PII mapping table (`original <-> [[PII_<KIND>_<N>]]`) with volatile zeroing on drop.
#[derive(Debug, Default)]
pub struct RedactSession {
    forward: HashMap<String, String>,
    reverse: HashMap<String, String>,
    next_seq: HashMap<&'static str, usize>,
}

impl Drop for RedactSession {
    fn drop(&mut self) {
        for (mut orig, mut ph) in self.forward.drain() {
            zero_string(&mut orig);
            zero_string(&mut ph);
        }
        for (mut ph, mut orig) in self.reverse.drain() {
            zero_string(&mut ph);
            zero_string(&mut orig);
        }
    }
}

fn zero_string(s: &mut String) {
    let mut bytes = std::mem::take(s).into_bytes();
    bytes.fill(0);
    black_box(&bytes);
}

impl RedactSession {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    #[must_use]
    pub fn has_redactions(&self) -> bool {
        !self.reverse.is_empty()
    }

    #[must_use]
    pub fn redaction_count(&self) -> usize {
        self.reverse.len()
    }

    /// Redacts PII tokens in `input` into deterministic `[[PII_<KIND>_<N>]]` placeholders.
    pub fn redact_text(&mut self, input: &str) -> String {
        if input.is_empty() {
            return String::new();
        }
        let bytes = input.as_bytes();
        let mut out = String::with_capacity(input.len());
        let mut idx = 0usize;
        while idx < bytes.len() {
            if let Some((kind, span_start, span_end)) = match_pii_at(input, bytes, idx) {
                if span_start > idx {
                    out.push_str(&input[idx..span_start]);
                }
                let raw = &input[span_start..span_end];
                let placeholder = self.intern_placeholder(kind, raw);
                out.push_str(&placeholder);
                idx = span_end;
            } else {
                let ch_len = input[idx..].chars().next().map_or(1, char::len_utf8);
                out.push_str(&input[idx..idx + ch_len]);
                idx += ch_len;
            }
        }
        out
    }

    /// Restores all placeholders in a complete non-streaming output string.
    #[must_use]
    pub fn restore_text(&self, text: &str) -> String {
        if self.reverse.is_empty() || !text.contains("[[PII_") {
            return text.to_owned();
        }
        let mut restorer = RedactStreamRestorer::new();
        let mut out = restorer.push(text, self);
        out.push_str(&restorer.finish());
        out
    }

    fn intern_placeholder(&mut self, kind: &'static str, raw: &str) -> String {
        if let Some(existing) = self.forward.get(raw) {
            return existing.clone();
        }
        let seq = self.next_seq.entry(kind).or_insert(0);
        *seq = seq.saturating_add(1);
        let placeholder = format!("[[PII_{kind}_{}]]", *seq);
        self.forward.insert(raw.to_owned(), placeholder.clone());
        self.reverse.insert(placeholder.clone(), raw.to_owned());
        placeholder
    }
}

/// Sliding-window SSE output restorer that holds incomplete `[[PII_...` prefixes across chunks.
#[derive(Debug, Default)]
pub struct RedactStreamRestorer {
    buffer: String,
}

const PLACEHOLDER_PREFIX: &str = "[[PII_";
const MAX_PLACEHOLDER_LEN: usize = 48;

impl Drop for RedactStreamRestorer {
    fn drop(&mut self) {
        zero_string(&mut self.buffer);
    }
}

impl RedactStreamRestorer {
    #[must_use]
    pub const fn new() -> Self {
        Self {
            buffer: String::new(),
        }
    }

    /// Consumes a streaming delta chunk and emits all safe restored text.
    pub fn push(&mut self, chunk: &str, session: &RedactSession) -> String {
        if !session.has_redactions() && self.buffer.is_empty() {
            return chunk.to_owned();
        }
        self.buffer.push_str(chunk);
        let mut out = String::with_capacity(self.buffer.len());
        loop {
            let Some(open_pos) = self.buffer.find('[') else {
                out.push_str(&self.buffer);
                self.buffer.clear();
                break;
            };
            if open_pos > 0 {
                out.push_str(&self.buffer[..open_pos]);
                self.buffer.drain(..open_pos);
            }

            // `self.buffer` now starts with '['.
            if self.buffer.len() < PLACEHOLDER_PREFIX.len() {
                if PLACEHOLDER_PREFIX.starts_with(&self.buffer) {
                    // Hold possible split prefix across SSE chunk boundary.
                    break;
                }
                out.push('[');
                self.buffer.drain(..1);
                continue;
            }

            if !self.buffer.starts_with(PLACEHOLDER_PREFIX) {
                out.push('[');
                self.buffer.drain(..1);
                continue;
            }

            // Starts with "[[PII_". Scan up to MAX_PLACEHOLDER_LEN for "]]".
            let search_end = self.buffer.len().min(MAX_PLACEHOLDER_LEN);
            let after_prefix = &self.buffer[PLACEHOLDER_PREFIX.len()..search_end];
            if let Some(rel_close) = after_prefix.find("]]") {
                let candidate_body = &after_prefix[..rel_close];
                if is_valid_placeholder_body(candidate_body) {
                    let token_end = PLACEHOLDER_PREFIX.len() + rel_close + 2;
                    let token = &self.buffer[..token_end];
                    if let Some(original) = session.reverse.get(token) {
                        out.push_str(original);
                    } else {
                        out.push_str(token);
                    }
                    self.buffer.drain(..token_end);
                    continue;
                }
                // Invalid characters inside candidate -> not our placeholder; flush prefix and rescan.
                out.push_str(PLACEHOLDER_PREFIX);
                self.buffer.drain(..PLACEHOLDER_PREFIX.len());
                continue;
            }

            // No "]]" yet inside buffered window. A single trailing ']' may be the first half of "]]".
            let body_prefix = after_prefix.strip_suffix(']').unwrap_or(after_prefix);
            let still_valid = (after_prefix.is_empty()) || is_valid_placeholder_body(body_prefix);
            if self.buffer.len() < MAX_PLACEHOLDER_LEN && still_valid {
                // Still potentially a valid placeholder split across chunks -> hold.
                break;
            }

            // Exceeded max placeholder length or contains non-placeholder characters -> flush prefix.
            out.push_str(PLACEHOLDER_PREFIX);
            self.buffer.drain(..PLACEHOLDER_PREFIX.len());
        }
        out
    }

    /// Flushes any trailing buffered text at end-of-stream without dropping bytes.
    #[must_use]
    pub fn finish(&mut self) -> String {
        std::mem::take(&mut self.buffer)
    }
}

fn is_valid_placeholder_body(body: &str) -> bool {
    !body.is_empty()
        && body
            .bytes()
            .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_')
}

/// Attempts to match a PII pattern starting at `idx`.
/// Returns `Some((kind, redact_start, redact_end))` where `redact_start >= idx`.
fn match_pii_at(input: &str, bytes: &[u8], idx: usize) -> Option<(&'static str, usize, usize)> {
    // 1. Bearer <token> (preserve "Bearer ", redact token)
    if bytes[idx..].starts_with(b"Bearer ") && is_word_left_boundary(bytes, idx) {
        let tok_start = idx + 7;
        let tok_end = scan_secret_token(bytes, tok_start);
        if tok_end.saturating_sub(tok_start) >= 8 {
            return Some(("SECRET", tok_start, tok_end));
        }
    }

    // 2. Known secret prefixes (`sk-...`, `ghp_...`, `gho_...`, `AKIA...`, `xoxb-...`)
    if is_secret_boundary_before(bytes, idx)
        && let Some(end) = match_prefixed_secret(bytes, idx)
    {
        return Some(("SECRET", idx, end));
    }

    // 3. Private IPv4 (`10.x.x.x`, `172.16-31.x.x`, `192.168.x.x`)
    if bytes[idx].is_ascii_digit()
        && is_ip_left_boundary(bytes, idx)
        && let Some(end) = match_private_ipv4(input, bytes, idx)
    {
        return Some(("IP", idx, end));
    }

    // 4. Mainland China 18-digit Resident ID
    if bytes[idx].is_ascii_digit()
        && is_alnum_left_boundary(bytes, idx)
        && let Some(end) = match_cn_id_18(bytes, idx)
    {
        return Some(("ID", idx, end));
    }

    // 5. Mainland China Mobile Phone (`+86 1[3-9]...` or `1[3-9]...`, preserving `+86 ` prefix)
    if let Some((num_start, num_end)) = match_cn_phone(bytes, idx) {
        return Some(("PHONE", num_start, num_end));
    }

    None
}

fn is_word_left_boundary(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric()
}

fn is_secret_boundary_before(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || (!bytes[idx - 1].is_ascii_alphanumeric() && bytes[idx - 1] != b'_')
}

fn is_alnum_left_boundary(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || !bytes[idx - 1].is_ascii_alphanumeric()
}

fn is_ip_left_boundary(bytes: &[u8], idx: usize) -> bool {
    idx == 0 || (!bytes[idx - 1].is_ascii_digit() && bytes[idx - 1] != b'.')
}

fn scan_secret_token(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'+' | b'=') {
            i += 1;
        } else {
            break;
        }
    }
    i
}

fn match_prefixed_secret(bytes: &[u8], idx: usize) -> Option<usize> {
    let tail = &bytes[idx..];
    let min_total = if tail.starts_with(b"sk-") {
        15 // "sk-" + >= 12 chars
    } else if tail.starts_with(b"ghp_") || tail.starts_with(b"gho_") || tail.starts_with(b"AKIA") {
        20
    } else if tail.starts_with(b"xoxb-")
        || tail.starts_with(b"xoxp-")
        || tail.starts_with(b"xoxa-")
    {
        15
    } else {
        return None;
    };
    let end = scan_secret_token(bytes, idx);
    if end - idx >= min_total {
        Some(end)
    } else {
        None
    }
}

fn match_private_ipv4(input: &str, bytes: &[u8], idx: usize) -> Option<usize> {
    let mut pos = idx;
    let mut octets = [0u16; 4];
    for (slot_idx, slot) in octets.iter_mut().enumerate() {
        let start = pos;
        while pos < bytes.len() && bytes[pos].is_ascii_digit() && pos - start < 3 {
            pos += 1;
        }
        if pos == start {
            return None;
        }
        let seg = &input[start..pos];
        if seg.len() > 1 && seg.starts_with('0') {
            return None;
        }
        let val: u16 = seg.parse().ok()?;
        if val > 255 {
            return None;
        }
        *slot = val;
        if slot_idx < 3 {
            if pos >= bytes.len() || bytes[pos] != b'.' {
                return None;
            }
            pos += 1;
        }
    }
    if pos < bytes.len() && (bytes[pos].is_ascii_digit() || bytes[pos] == b'.') {
        return None;
    }
    let [a, b, _, _] = octets;
    let is_private = a == 10 || (a == 172 && (16..=31).contains(&b)) || (a == 192 && b == 168);
    is_private.then_some(pos)
}

fn match_cn_id_18(bytes: &[u8], idx: usize) -> Option<usize> {
    if idx + 18 > bytes.len() {
        return None;
    }
    let slice = &bytes[idx..idx + 18];
    if idx + 18 < bytes.len() && bytes[idx + 18].is_ascii_alphanumeric() {
        return None;
    }
    if !(b'1'..=b'8').contains(&slice[0]) {
        return None;
    }
    if !slice[..17].iter().all(u8::is_ascii_digit) {
        return None;
    }
    let last = slice[17];
    if !(last.is_ascii_digit() || last == b'X' || last == b'x') {
        return None;
    }
    let year_prefix = &slice[6..8];
    if year_prefix != b"19" && year_prefix != b"20" {
        return None;
    }
    let month = (slice[10] - b'0') * 10 + (slice[11] - b'0');
    let day = (slice[12] - b'0') * 10 + (slice[13] - b'0');
    if !(1..=12).contains(&month) || !(1..=31).contains(&day) {
        return None;
    }
    Some(idx + 18)
}

fn match_cn_phone(bytes: &[u8], idx: usize) -> Option<(usize, usize)> {
    let mut num_start = idx;
    if bytes[idx..].starts_with(b"+86") {
        if idx > 0 && bytes[idx - 1].is_ascii_alphanumeric() {
            return None;
        }
        num_start = idx + 3;
        if num_start < bytes.len() && matches!(bytes[num_start], b'-' | b' ') {
            num_start += 1;
        }
    } else if idx > 0 && bytes[idx - 1].is_ascii_digit() {
        return None;
    }

    if num_start + 11 > bytes.len() {
        return None;
    }
    let digits = &bytes[num_start..num_start + 11];
    if digits[0] != b'1' || !(b'3'..=b'9').contains(&digits[1]) {
        return None;
    }
    if !digits.iter().all(u8::is_ascii_digit) {
        return None;
    }
    if num_start + 11 < bytes.len() && bytes[num_start + 11].is_ascii_digit() {
        return None;
    }
    Some((num_start, num_start + 11))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn redacts_cn_id_phone_secrets_and_private_ips_preserving_public_ips() {
        let redactor = PiiRedactor::new();
        let mut session = redactor.start_session();
        let prompt = concat!(
            "User 11010119900101123X phone +86 13800138000 (alt 13800138000) ",
            "key sk-proj-abcdef1234567890 auth Bearer my_secret_token_99 ",
            "lan 192.168.10.55 10.0.0.8 172.16.5.4 wan 8.8.8.8 172.32.0.1"
        );
        let redacted = session.redact_text(prompt);

        assert!(!redacted.contains("11010119900101123X"));
        assert!(!redacted.contains("13800138000"));
        assert!(!redacted.contains("sk-proj-abcdef1234567890"));
        assert!(!redacted.contains("my_secret_token_99"));
        assert!(!redacted.contains("192.168.10.55"));
        assert!(!redacted.contains("10.0.0.8"));
        assert!(!redacted.contains("172.16.5.4"));

        // Preserves "Bearer " prefix & non-private IPs
        assert!(redacted.contains("Bearer [[PII_SECRET_2]]"));
        assert!(redacted.contains("8.8.8.8"));
        assert!(redacted.contains("172.32.0.1"));

        // Deterministic mapping: repeated phone reuses [[PII_PHONE_1]]
        assert!(redacted.contains("[[PII_ID_1]]"));
        assert!(redacted.contains("[[PII_PHONE_1]] (alt [[PII_PHONE_1]])"));
        assert!(redacted.contains("[[PII_SECRET_1]]"));
        assert!(redacted.contains("[[PII_IP_1]]"));
        assert!(redacted.contains("[[PII_IP_2]]"));
        assert!(redacted.contains("[[PII_IP_3]]"));

        // Non-streaming restore reproduces original sensitive tokens
        let restored = session.restore_text(&redacted);
        assert_eq!(restored, prompt);
    }

    #[test]
    fn sse_sliding_window_restores_placeholders_split_across_arbitrary_chunks() {
        let redactor = PiiRedactor::new();
        let mut session = redactor.start_session();
        let input = "Contact 13912345678 at 10.20.30.40 with sk-testsecret123456";
        let masked = session.redact_text(input);
        assert!(masked.contains("[[PII_PHONE_1]]"));
        assert!(masked.contains("[[PII_IP_1]]"));
        assert!(masked.contains("[[PII_SECRET_1]]"));

        // Single-byte / char-by-char streaming across placeholder boundaries + decoy brackets
        let model_stream_text = format!(
            "Ack [meta] {masked} [[unknown]] tail [open"
        );
        let expected_restored = format!(
            "Ack [meta] {input} [[unknown]] tail [open"
        );

        let mut restorer = RedactStreamRestorer::new();
        let mut streamed = String::new();
        for ch in model_stream_text.chars() {
            let mut buf = [0u8; 4];
            let piece = ch.encode_utf8(&mut buf);
            streamed.push_str(&restorer.push(piece, &session));
        }
        streamed.push_str(&restorer.finish());
        assert_eq!(streamed, expected_restored);

        // Also test multi-char split cutting right inside "[[PII_PHONE_1]]"
        let mut restorer2 = RedactStreamRestorer::new();
        let chunks = ["Hello [[", "PII_PH", "ONE_1]", "] and [[PII_IP_1", "]] done!"];
        let mut out2 = String::new();
        for c in chunks {
            out2.push_str(&restorer2.push(c, &session));
        }
        out2.push_str(&restorer2.finish());
        assert_eq!(out2, "Hello 13912345678 and 10.20.30.40 done!");
    }
}
