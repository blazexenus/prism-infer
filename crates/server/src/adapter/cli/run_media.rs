//! Media attachment loading and JSON Schema grammar parsing for `prism run`.

use std::path::{Path, PathBuf};

use base64::Engine as _;
use prism_engine::frontend::{JsonSchemaSpecDto, ResponseFormatDto, StructuredGrammarPlan};
use prism_engine::runtime::vision::{MediaAttachment, MediaKind, is_supported_audio_mime};

use crate::domain::{JsonSchemaSpecSchemaDto, ResponseFormatSchemaDto};

use super::super::CliError;
use super::super::client_dto::{
    ClientContentPart, ClientImageUrl, ClientInputAudio, RichClientChatMessage,
};
use super::ParsedResponseFormat;

#[derive(Debug, Clone)]
pub(crate) struct LoadedCliMedia {
    pub(crate) attachment: MediaAttachment,
    pub(crate) data_uri: String,
    pub(crate) base64_raw: String,
    pub(crate) audio_format: String,
}

pub(crate) fn detect_image_mime(path: &Path, bytes: &[u8]) -> Result<&'static str, CliError> {
    if bytes.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) {
        return Ok("image/png");
    }
    if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
        return Ok("image/jpeg");
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return Ok("image/webp");
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return Ok("image/gif");
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    match ext.as_str() {
        "png" => Ok("image/png"),
        "jpg" | "jpeg" => Ok("image/jpeg"),
        "webp" => Ok("image/webp"),
        "gif" => Ok("image/gif"),
        other => Err(CliError::usage(format!(
            "unsupported image format '{}' for '{}' (expected png, jpg/jpeg, webp, or gif)",
            other,
            path.display()
        ))),
    }
}

pub(crate) fn detect_audio_mime_and_format(path: &Path, bytes: &[u8]) -> Result<(&'static str, &'static str), CliError> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();
    let pair = match ext.as_str() {
        "wav" | "wave" => ("audio/wav", "wav"),
        "mp3" => ("audio/mp3", "mp3"),
        "flac" => ("audio/flac", "flac"),
        "ogg" | "oga" => ("audio/ogg", "ogg"),
        "m4a" | "mp4" => ("audio/mp4", "mp4"),
        "aac" => ("audio/aac", "aac"),
        "" => {
            if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
                ("audio/wav", "wav")
            } else if bytes.starts_with(b"fLaC") {
                ("audio/flac", "flac")
            } else if bytes.starts_with(b"OggS") {
                ("audio/ogg", "ogg")
            } else if bytes.starts_with(b"ID3") || (bytes.len() >= 2 && bytes[0] == 0xFF && (bytes[1] & 0xE0) == 0xE0) {
                ("audio/mp3", "mp3")
            } else {
                ("audio/wav", "wav")
            }
        }
        other => {
            let candidate_mime = format!("audio/{other}");
            if !is_supported_audio_mime(&candidate_mime) {
                return Err(CliError::usage(format!(
                    "unsupported audio format '{other}' for '{}'",
                    path.display()
                )));
            }
            ("audio/wav", "wav")
        }
    };
    Ok(pair)
}

pub(crate) fn load_media_attachments(
    images: &[PathBuf],
    audio: &[PathBuf],
) -> Result<Vec<LoadedCliMedia>, CliError> {
    let mut out = Vec::with_capacity(images.len() + audio.len());
    for img_path in images {
        let bytes = std::fs::read(img_path).map_err(|e| {
            CliError::usage(format!(
                "failed to read --image '{}': {e}",
                img_path.display()
            ))
        })?;
        if bytes.is_empty() {
            return Err(CliError::usage(format!(
                "--image '{}' is empty",
                img_path.display()
            )));
        }
        let mime = detect_image_mime(img_path, &bytes)?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let data_uri = format!("data:{mime};base64,{b64}");
        let attachment = MediaAttachment::from_uri(MediaKind::Image, &data_uri);
        out.push(LoadedCliMedia {
            attachment,
            data_uri,
            base64_raw: b64,
            audio_format: String::new(),
        });
    }
    for audio_path in audio {
        let bytes = std::fs::read(audio_path).map_err(|e| {
            CliError::usage(format!(
                "failed to read --audio '{}': {e}",
                audio_path.display()
            ))
        })?;
        if bytes.is_empty() {
            return Err(CliError::usage(format!(
                "--audio '{}' is empty",
                audio_path.display()
            )));
        }
        let (mime, fmt) = detect_audio_mime_and_format(audio_path, &bytes)?;
        let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
        let data_uri = format!("data:{mime};base64,{b64}");
        let attachment = MediaAttachment::from_base64(MediaKind::Audio, mime, &b64);
        out.push(LoadedCliMedia {
            attachment,
            data_uri,
            base64_raw: b64,
            audio_format: fmt.to_owned(),
        });
    }
    Ok(out)
}

pub(crate) fn build_user_message(prompt: String, media: &[LoadedCliMedia]) -> RichClientChatMessage {
    if media.is_empty() {
        return RichClientChatMessage::text("user", prompt);
    }
    let mut parts = Vec::with_capacity(media.len() + 1);
    for item in media {
        match item.attachment.kind {
            MediaKind::Image => parts.push(ClientContentPart {
                kind: "image_url".to_owned(),
                text: None,
                image_url: Some(ClientImageUrl {
                    url: item.data_uri.clone(),
                }),
                input_audio: None,
            }),
            MediaKind::Audio => parts.push(ClientContentPart {
                kind: "input_audio".to_owned(),
                text: None,
                image_url: None,
                input_audio: Some(ClientInputAudio {
                    data: item.base64_raw.clone(),
                    format: item.audio_format.clone(),
                }),
            }),
        }
    }
    parts.push(ClientContentPart {
        kind: "text".to_owned(),
        text: Some(prompt),
        image_url: None,
        input_audio: None,
    });
    RichClientChatMessage::parts("user", parts)
}

pub(crate) fn parse_json_schema_arg(
    raw: Option<&str>,
) -> Result<Option<ParsedResponseFormat>, CliError> {
    let Some(trimmed) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    let schema_text = if Path::new(trimmed).is_file() {
        std::fs::read_to_string(trimmed).map_err(|e| {
            CliError::usage(format!("failed to read --json-schema file '{trimmed}': {e}"))
        })?
    } else {
        trimmed.to_owned()
    };
    let schema_val: serde_json::Value = serde_json::from_str(&schema_text).map_err(|e| {
        CliError::usage(format!("invalid JSON in --json-schema: {e}"))
    })?;
    if !schema_val.is_object() {
        return Err(CliError::usage(
            "--json-schema must resolve to a JSON Schema object",
        ));
    }
    let engine = ResponseFormatDto::json_schema(JsonSchemaSpecDto {
        name: "cli_schema".to_owned(),
        schema: schema_val.clone(),
        strict: Some(true),
    });
    // Fail-fast validate grammar compilation via llguidance at CLI ingress.
    let _ = StructuredGrammarPlan::from_request(Some(&engine), None)?;
    let http = ResponseFormatSchemaDto {
        kind: "json_schema".to_owned(),
        json_schema: Some(JsonSchemaSpecSchemaDto {
            name: "cli_schema".to_owned(),
            schema: schema_val,
            strict: Some(true),
        }),
        regex: None,
        lark: None,
        gbnf: None,
    };
    Ok(Some(ParsedResponseFormat { engine, http }))
}
