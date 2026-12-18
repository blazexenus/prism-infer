//! Streaming `multipart/form-data` parser for `/v1/files`.

use std::io::{Seek as _, SeekFrom, Write as _};

use axum::body::Body;
use http_body_util::BodyExt as _;
use axum::response::Response;

use super::files_http::{
    bad_multipart_response, default_upload_filename, default_upload_purpose,
    payload_too_large_response,
};
use crate::adapter::http::server_error_response;
use crate::infra::enterprise::batches::TempUploadFile;

#[derive(Debug, Clone, PartialEq, Eq)]
enum MultipartState {
    FindFirstBoundary,
    AfterBoundary,
    ReadHeaders,
    BufferFieldPart { field_name: Option<String> },
    StreamFilePart,
    Done,
}

struct StreamingMultipartParser {
    marker: Vec<u8>,
    holdback: usize,
    state: MultipartState,
    buf: Vec<u8>,
    filename: String,
    purpose: String,
    has_file: bool,
    file_bytes: u64,
}

impl StreamingMultipartParser {
    fn new(boundary: &str) -> Self {
        let marker = format!("--{boundary}").into_bytes();
        let holdback = marker.len() + 2;
        Self {
            marker,
            holdback,
            state: MultipartState::FindFirstBoundary,
            buf: Vec::new(),
            filename: default_upload_filename(),
            purpose: default_upload_purpose(),
            has_file: false,
            file_bytes: 0,
        }
    }

    fn feed_chunk(&mut self, chunk: &[u8], file: &mut std::fs::File) -> Result<(), String> {
        if !chunk.is_empty() {
            self.buf.extend_from_slice(chunk);
        }
        self.advance(false, file)
    }

    fn finish(mut self, file: &mut std::fs::File) -> Result<(String, String, u64), String> {
        self.advance(true, file)?;
        if !self.has_file {
            return Err("multipart upload missing 'file' field".to_owned());
        }
        Ok((self.filename, self.purpose, self.file_bytes))
    }

    fn advance(&mut self, eof: bool, file: &mut std::fs::File) -> Result<(), String> {
        const MAX_PREAMBLE_BYTES: usize = 64 * 1024;
        const MAX_HEADER_BYTES: usize = 64 * 1024;
        const MAX_FIELD_BYTES: usize = 1024 * 1024;

        loop {
            match self.state.clone() {
                MultipartState::FindFirstBoundary => {
                    if let Some(pos) = find_subslice(&self.buf, &self.marker) {
                        self.buf.drain(..pos + self.marker.len());
                        self.state = MultipartState::AfterBoundary;
                        continue;
                    }
                    let keep = self.marker.len().saturating_sub(1);
                    if self.buf.len() > MAX_PREAMBLE_BYTES {
                        return Err("multipart preamble exceeded limit before boundary".to_owned());
                    }
                    if !eof && self.buf.len() > keep {
                        let drop_len = self.buf.len() - keep;
                        self.buf.drain(..drop_len);
                    }
                    if eof {
                        return Err("missing multipart boundary".to_owned());
                    }
                    break;
                }
                MultipartState::AfterBoundary => {
                    if self.buf.starts_with(b"--") {
                        self.buf.clear();
                        self.state = MultipartState::Done;
                        continue;
                    }
                    if self.buf.starts_with(b"\r\n") {
                        self.buf.drain(..2);
                        self.state = MultipartState::ReadHeaders;
                        continue;
                    }
                    if self.buf.starts_with(b"\n") {
                        self.buf.drain(..1);
                        self.state = MultipartState::ReadHeaders;
                        continue;
                    }
                    if self.buf.len() < 2 && !eof {
                        break;
                    }
                    if eof && self.buf.is_empty() {
                        self.state = MultipartState::Done;
                        continue;
                    }
                    return Err("malformed multipart boundary delimiter".to_owned());
                }
                MultipartState::ReadHeaders => {
                    let crlf = find_subslice(&self.buf, b"\r\n\r\n").map(|p| (p, 4usize));
                    let lf = find_subslice(&self.buf, b"\n\n").map(|p| (p, 2usize));
                    let split = match (crlf, lf) {
                        (Some(a), Some(b)) => Some(if a.0 <= b.0 { a } else { b }),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                    let Some((hdr_end, sep_len)) = split else {
                        if self.buf.len() > MAX_HEADER_BYTES {
                            return Err("multipart part headers exceed 64 KiB".to_owned());
                        }
                        if eof {
                            return Err("unexpected EOF in multipart headers".to_owned());
                        }
                        break;
                    };
                    let hdr_str = String::from_utf8_lossy(&self.buf[..hdr_end]).into_owned();
                    self.buf.drain(..hdr_end + sep_len);
                    let field_name = extract_header_param(&hdr_str, "name");
                    if field_name.as_deref() == Some("file") {
                        if self.has_file {
                            file.set_len(0)
                                .map_err(|e| format!("failed to reset upload temp file: {e}"))?;
                            file.seek(SeekFrom::Start(0))
                                .map_err(|e| format!("failed to rewind upload temp file: {e}"))?;
                            self.file_bytes = 0;
                        }
                        self.filename = extract_header_param(&hdr_str, "filename")
                            .filter(|s| !s.is_empty())
                            .unwrap_or_else(default_upload_filename);
                        self.has_file = true;
                        self.state = MultipartState::StreamFilePart;
                    } else {
                        self.state = MultipartState::BufferFieldPart { field_name };
                    }
                }
                MultipartState::BufferFieldPart { field_name } => {
                    if let Some(m_pos) = find_subslice(&self.buf, &self.marker) {
                        let payload_end = trim_line_end_before(&self.buf, m_pos);
                        if field_name.as_deref() == Some("purpose") {
                            let p = String::from_utf8_lossy(&self.buf[..payload_end])
                                .trim()
                                .to_owned();
                            if !p.is_empty() {
                                self.purpose = p;
                            }
                        }
                        self.buf.drain(..m_pos + self.marker.len());
                        self.state = MultipartState::AfterBoundary;
                        continue;
                    }
                    if self.buf.len() > MAX_FIELD_BYTES {
                        return Err("multipart metadata field exceeds 1 MiB".to_owned());
                    }
                    if eof {
                        return Err("unexpected EOF before closing multipart boundary".to_owned());
                    }
                    break;
                }
                MultipartState::StreamFilePart => {
                    if let Some(m_pos) = find_subslice(&self.buf, &self.marker) {
                        let payload_end = trim_line_end_before(&self.buf, m_pos);
                        if payload_end > 0 {
                            file.write_all(&self.buf[..payload_end])
                                .map_err(|e| format!("failed to write upload temp file: {e}"))?;
                            self.file_bytes = self.file_bytes.saturating_add(payload_end as u64);
                        }
                        self.buf.drain(..m_pos + self.marker.len());
                        self.state = MultipartState::AfterBoundary;
                        continue;
                    }
                    if self.buf.len() > self.holdback {
                        let safe_len = self.buf.len() - self.holdback;
                        file.write_all(&self.buf[..safe_len])
                            .map_err(|e| format!("failed to write upload temp file: {e}"))?;
                        self.file_bytes = self.file_bytes.saturating_add(safe_len as u64);
                        self.buf.drain(..safe_len);
                    }
                    if eof {
                        return Err("unexpected EOF before closing multipart boundary".to_owned());
                    }
                    break;
                }
                MultipartState::Done => {
                    self.buf.clear();
                    break;
                }
            }
        }
        Ok(())
    }
}

fn trim_line_end_before(buf: &[u8], m_pos: usize) -> usize {
    if m_pos >= 2 && &buf[m_pos - 2..m_pos] == b"\r\n" {
        m_pos - 2
    } else if m_pos >= 1 && buf[m_pos - 1] == b'\n' {
        m_pos - 1
    } else {
        m_pos
    }
}

pub(super) async fn stream_multipart_to_temp(
    mut body: Body,
    boundary: &str,
    max_bytes: usize,
    temp: &mut TempUploadFile,
) -> Result<(String, String, u64), Response> {
    let mut parser = StreamingMultipartParser::new(boundary);
    let mut total_read: u64 = 0;
    let file = temp.file_mut().map_err(server_error_response)?;
    while let Some(frame_res) = body.frame().await {
        let frame = frame_res.map_err(|e| {
            bad_multipart_response(format!("failed to read multipart stream: {e}"))
        })?;
        if let Ok(chunk) = frame.into_data() {
            total_read = total_read.saturating_add(chunk.len() as u64);
            if total_read > max_bytes as u64 {
                return Err(payload_too_large_response(max_bytes, None));
            }
            parser
                .feed_chunk(&chunk, file)
                .map_err(bad_multipart_response)?;
        }
    }
    parser.finish(file).map_err(bad_multipart_response)
}


pub(super) fn is_multipart_form_data(content_type: &str) -> bool {
    content_type
        .split(';')
        .next()
        .map(str::trim)
        .is_some_and(|mime| mime.eq_ignore_ascii_case("multipart/form-data"))
}

pub(super) fn extract_multipart_boundary(content_type: &str) -> Option<String> {
    if !is_multipart_form_data(content_type) {
        return None;
    }
    for part in content_type.split(';').skip(1) {
        let Some((param_name, raw_val)) = part.trim().split_once('=') else {
            continue;
        };
        if !param_name.trim().eq_ignore_ascii_case("boundary") {
            continue;
        }
        let val = raw_val.trim();
        let clean = val
            .strip_prefix('"')
            .and_then(|s| s.strip_suffix('"'))
            .unwrap_or(val);
        if !clean.is_empty() {
            return Some(clean.to_owned());
        }
    }
    None
}

#[cfg(test)]
pub(super) fn parse_multipart_file(
    body: &[u8],
    boundary: &str,
) -> Result<(String, String, Vec<u8>), String> {
    let mut tmp = tempfile::NamedTempFile::new().map_err(|e| e.to_string())?;
    let mut parser = StreamingMultipartParser::new(boundary);
    for chunk in body.chunks(7) {
        parser.feed_chunk(chunk, tmp.as_file_mut())?;
    }
    let (fname, purpose, _) = parser.finish(tmp.as_file_mut())?;
    let bytes = std::fs::read(tmp.path()).map_err(|e| e.to_string())?;
    Ok((fname, purpose, bytes))
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

fn extract_header_param(headers: &str, key: &str) -> Option<String> {
    for line in headers.lines() {
        let Some((hdr_name, hdr_val)) = line.split_once(':') else {
            continue;
        };
        if !hdr_name.trim().eq_ignore_ascii_case("content-disposition") {
            continue;
        }
        for param in hdr_val.split(';') {
            let Some((param_name, raw_val)) = param.trim().split_once('=') else {
                continue;
            };
            if !param_name.trim().eq_ignore_ascii_case(key) {
                continue;
            }
            let val = raw_val.trim();
            let unquoted = val
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .unwrap_or(val);
            return Some(unquoted.to_owned());
        }
    }
    None
}
