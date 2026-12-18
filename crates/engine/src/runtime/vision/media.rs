mod wav;

use std::fmt::Write as _;

use base64::Engine as _;
use prism_protocol::EngineSubmitEnvelope;
use sha2::{Digest, Sha256};

pub use wav::{decode_audio_pcm16k, decode_audio_wav_pcm16k};

use crate::error::InferError;

pub(super) const MEDIA_FRAME_DOMAIN: &[u8] = b"prism.vision.media_frame.v1\0";
const ENCODED_MEDIA_DOMAIN: &[u8] = b"prism.vision.encoded_media.v1\0";
pub const MAX_IMAGES_PER_REQUEST_DEFAULT: usize = 8;

const SUPPORTED_AUDIO_MIME_TYPES: &[&str] = &[
    "audio/wav",
    "audio/x-wav",
    "audio/wave",
    "audio/vnd.wave",
    "audio/mpeg",
    "audio/mp3",
    "audio/x-mp3",
    "audio/x-mpeg",
    "audio/mpeg3",
    "audio/flac",
    "audio/x-flac",
    "audio/ogg",
    "audio/x-ogg",
    "audio/vorbis",
    "application/ogg",
    "audio/mp4",
    "audio/m4a",
    "audio/x-m4a",
    "audio/aac",
    "audio/aacp",
    "audio/x-aac",
];

/// Returns `true` when `mime` is in the supported inline audio MIME allowlist.
///
/// Empty MIME strings and `application/octet-stream` are allowed so extensionless
/// base64 payloads can be auto-probed by container magic bytes.
#[must_use]
pub fn is_supported_audio_mime(mime: &str) -> bool {
    let base = mime.split(';').next().map(str::trim).unwrap_or("");
    if base.is_empty() || base.eq_ignore_ascii_case("application/octet-stream") {
        return true;
    }
    SUPPORTED_AUDIO_MIME_TYPES
        .iter()
        .any(|allowed| base.eq_ignore_ascii_case(allowed))
}

/// Multimodal input modality (`Audio` reserved for upcoming audio encoders).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaKind {
    Image,
    Audio,
}

impl MediaKind {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Image => "image",
            Self::Audio => "audio",
        }
    }

    const fn default_mime_type(self) -> &'static str {
        match self {
            Self::Image => "image/png",
            Self::Audio => "audio/wav",
        }
    }
}

/// Normalized multimodal attachment descriptor shared across HTTP/Anthropic gateways and L4 encoders.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MediaAttachment {
    pub kind: MediaKind,
    pub mime_type: String,
    pub source: String,
    pub sha256: [u8; 32],
}

impl MediaAttachment {
    /// Builds an attachment from a URI (`data:<mime>;base64,...`, raw base64, or `http(s)://...`).
    #[must_use]
    pub fn from_uri(kind: MediaKind, uri: &str) -> Self {
        let trimmed = uri.trim();
        let (mime, payload) = if is_http_or_https_url(trimmed) {
            ("application/octet-stream", trimmed)
        } else {
            parse_image_data_uri(trimmed)
        };
        let sha256 = compute_encoded_media_sha256(mime, payload);
        Self {
            kind,
            mime_type: mime.to_owned(),
            source: trimmed.to_owned(),
            sha256,
        }
    }

    /// Builds an image attachment from an `image_url` / `data:` URI.
    #[must_use]
    pub fn from_image_uri(uri: &str) -> Self {
        Self::from_uri(MediaKind::Image, uri)
    }

    /// Builds an audio attachment from a `data:audio/...;base64,...` URI or raw base64 payload.
    #[must_use]
    pub fn from_audio_uri(uri: &str) -> Self {
        Self::from_uri(MediaKind::Audio, uri)
    }

    /// Builds an attachment from an explicit modality, MIME type, and raw base64 string.
    #[must_use]
    pub fn from_base64(
        kind: MediaKind,
        mime_type: impl Into<String>,
        base64_data: impl Into<String>,
    ) -> Self {
        let raw_mime = mime_type.into();
        let mime_type = if raw_mime.trim().is_empty() {
            kind.default_mime_type().to_owned()
        } else {
            raw_mime
        };
        let source = base64_data.into();
        let sha256 = compute_encoded_media_sha256(&mime_type, &source);
        Self {
            kind,
            mime_type,
            source,
            sha256,
        }
    }

    /// Returns the base64 payload (for `data:` URIs) or raw source string.
    #[must_use]
    pub fn payload(&self) -> &str {
        if is_http_or_https_url(self.source.trim()) {
            &self.source
        } else {
            parse_image_data_uri(&self.source).1
        }
    }

    #[must_use]
    pub fn is_remote_url(&self) -> bool {
        is_http_or_https_url(self.source.trim())
    }

    /// Decodes this attachment into `(width, height, rgb8_bytes)` if it is an image.
    pub fn decode_rgb8(&self) -> Result<(usize, usize, Vec<u8>), InferError> {
        if self.kind != MediaKind::Image {
            return Err(InferError::InvalidRequest(format!(
                "cannot decode {} attachment as RGB8 image",
                self.kind.as_str()
            )));
        }
        decode_image_rgb8(&self.source)
    }

    /// Decodes this attachment into mono 16 kHz `f32` PCM samples if it is audio.
    pub fn decode_audio_pcm16k(&self) -> Result<Vec<f32>, InferError> {
        if self.kind != MediaKind::Audio {
            return Err(InferError::InvalidRequest(format!(
                "cannot decode {} attachment as 16kHz mono PCM audio",
                self.kind.as_str()
            )));
        }
        wav::decode_audio_pcm16k_with_hint(&self.source, Some(&self.mime_type))
    }
}

fn strip_prefix_ignore_ascii_case<'a>(s: &'a str, prefix: &str) -> Option<&'a str> {
    s.get(..prefix.len())
        .filter(|head| head.eq_ignore_ascii_case(prefix))
        .and_then(|_| s.get(prefix.len()..))
}

fn starts_with_ignore_ascii_case(s: &str, prefix: &str) -> bool {
    strip_prefix_ignore_ascii_case(s, prefix).is_some()
}

fn is_http_or_https_url(s: &str) -> bool {
    starts_with_ignore_ascii_case(s, "http://") || starts_with_ignore_ascii_case(s, "https://")
}

fn decode_inline_base64_with_mime(
    raw: &str,
    media_label: &str,
) -> Result<(Option<String>, Vec<u8>), InferError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(InferError::InvalidRequest(format!(
            "{media_label} payload is empty"
        )));
    }
    if is_http_or_https_url(trimmed) {
        return Err(InferError::InvalidRequest(format!(
            "remote http(s):// {media_label} URLs are not supported in prism-infer; upstream gateway must inline media bytes as a base64 data URI"
        )));
    }
    if starts_with_ignore_ascii_case(trimmed, "file:")
        || trimmed.contains("://")
    {
        return Err(InferError::InvalidRequest(format!(
            "forbidden URI scheme in {media_label} payload (only inline base64 or data:<mime>;base64,... is permitted)"
        )));
    }

    let (parsed_mime, b64_payload) =
        if let Some(rest) = strip_prefix_ignore_ascii_case(trimmed, "data:") {
            let (meta, payload) = rest.split_once(',').ok_or_else(|| {
                InferError::InvalidRequest(format!(
                    "malformed {media_label} data URI: missing comma separator"
                ))
            })?;
            let mut parts = meta.split(';');
            let mime = parts.next().map(str::trim).unwrap_or("");
            let is_base64 = parts.any(|param| param.trim().eq_ignore_ascii_case("base64"));
            if !is_base64 {
                return Err(InferError::InvalidRequest(format!(
                    "{media_label} data URI must specify base64 encoding"
                )));
            }
            let opt_mime = (!mime.is_empty()).then(|| mime.to_owned());
            (opt_mime, payload)
        } else {
            (None, trimmed)
        };

    let decoded = if b64_payload.bytes().any(|b| b.is_ascii_whitespace()) {
        let compact: String = b64_payload
            .chars()
            .filter(|c| !c.is_ascii_whitespace())
            .collect();
        base64::engine::general_purpose::STANDARD.decode(compact)
    } else {
        base64::engine::general_purpose::STANDARD.decode(b64_payload)
    }
    .map_err(|e| {
        InferError::InvalidRequest(format!("invalid base64 {media_label} payload: {e}"))
    })?;

    if decoded.is_empty() {
        return Err(InferError::InvalidRequest(format!(
            "decoded {media_label} payload is empty"
        )));
    }
    Ok((parsed_mime, decoded))
}

pub(super) fn decode_inline_base64_bytes(
    raw: &str,
    media_label: &str,
    expected_mime_prefix: Option<&str>,
) -> Result<Vec<u8>, InferError> {
    let (parsed_mime, decoded) = decode_inline_base64_with_mime(raw, media_label)?;
    if let (Some(prefix), Some(mime)) = (expected_mime_prefix, parsed_mime.as_deref())
        && !starts_with_ignore_ascii_case(mime, prefix)
        && !mime.eq_ignore_ascii_case("application/octet-stream")
    {
        return Err(InferError::InvalidRequest(format!(
            "unsupported {media_label} data URI MIME type '{mime}'"
        )));
    }
    Ok(decoded)
}

pub(super) fn decode_inline_audio_bytes(
    raw: &str,
    explicit_mime: Option<&str>,
) -> Result<(Option<String>, Vec<u8>), InferError> {
    let (uri_mime, decoded) = decode_inline_base64_with_mime(raw, "audio")?;
    if let Some(mime) = uri_mime.as_deref()
        && !is_supported_audio_mime(mime)
    {
        return Err(InferError::InvalidRequest(format!(
            "unsupported audio data URI MIME type '{mime}'"
        )));
    }
    if let Some(mime) = explicit_mime
        && !is_supported_audio_mime(mime)
    {
        return Err(InferError::InvalidRequest(format!(
            "unsupported audio MIME type '{mime}'"
        )));
    }
    let effective_mime = uri_mime
        .filter(|m| !m.eq_ignore_ascii_case("application/octet-stream"))
        .or_else(|| {
            explicit_mime
                .map(str::trim)
                .filter(|m| !m.is_empty() && !m.eq_ignore_ascii_case("application/octet-stream"))
                .map(str::to_owned)
        });
    Ok((effective_mime, decoded))
}

/// Decodes a `data:<mime>;base64,<payload>` URI or raw base64 PNG/JPEG/WebP image into `(width, height, rgb8)`.
///
/// Remote `http(s)://` URLs are rejected with `InferError::InvalidRequest` because the upstream
/// gateway must fetch and inline media bytes before entering `prism-infer`.
pub fn decode_image_rgb8(raw: &str) -> Result<(usize, usize, Vec<u8>), InferError> {
    let decoded = decode_inline_base64_bytes(raw, "image", None)?;
    let dyn_img = image::load_from_memory(&decoded).map_err(|e| {
        InferError::InvalidRequest(format!("failed to decode image (PNG/JPEG/WebP): {e}"))
    })?;
    let rgb = dyn_img.to_rgb8();
    let (w, h) = rgb.dimensions();
    let width = usize::try_from(w)
        .map_err(|_| InferError::InvalidRequest("image width overflow".to_owned()))?;
    let height = usize::try_from(h)
        .map_err(|_| InferError::InvalidRequest("image height overflow".to_owned()))?;
    if width == 0 || height == 0 {
        return Err(InferError::InvalidRequest(
            "decoded image has zero dimension".to_owned(),
        ));
    }
    Ok((width, height, rgb.into_raw()))
}

/// Splits a `data:<mime>;base64,<payload>` URI into `(mime, payload)`, falling back to `("application/octet-stream", raw)`.
#[must_use]
pub fn parse_image_data_uri(raw: &str) -> (&str, &str) {
    let trimmed = raw.trim();
    if let Some(rest) = strip_prefix_ignore_ascii_case(trimmed, "data:")
        && let Some((meta, payload)) = rest.split_once(',')
    {
        let mime = meta
            .split(';')
            .next()
            .map(str::trim)
            .filter(|m| !m.is_empty())
            .unwrap_or("application/octet-stream");
        return (mime, payload);
    }
    ("application/octet-stream", raw)
}

/// Computes a domain-separated SHA-256 fingerprint for an encoded image URI or base64 payload.
#[must_use]
pub fn compute_encoded_media_sha256(media_type: &str, payload: &str) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(ENCODED_MEDIA_DOMAIN);
    hasher.update((media_type.len() as u64).to_le_bytes());
    hasher.update(media_type.as_bytes());
    hasher.update((payload.len() as u64).to_le_bytes());
    hasher.update(payload.as_bytes());
    hasher.finalize().into()
}

/// Pixel encoding format for raw media frame digest computation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MediaPixelFormat {
    Rgb8,
    Rgba8,
    RgbF32,
}

impl MediaPixelFormat {
    pub const fn channels(self) -> usize {
        match self {
            Self::Rgb8 | Self::RgbF32 => 3,
            Self::Rgba8 => 4,
        }
    }

    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::Rgb8 => 3,
            Self::Rgba8 => 4,
            Self::RgbF32 => 3 * std::mem::size_of::<f32>(),
        }
    }

    const fn tag(self) -> u8 {
        match self {
            Self::Rgb8 => 1,
            Self::Rgba8 => 2,
            Self::RgbF32 => 3,
        }
    }
}

/// Computes a domain-separated SHA-256 digest for a media frame `(width, height, format, payload)`.
pub fn compute_media_frame_sha256(
    width: usize,
    height: usize,
    format: MediaPixelFormat,
    frame_bytes: &[u8],
) -> Result<[u8; 32], InferError> {
    if width == 0 || height == 0 {
        return Err(InferError::InvalidRequest(
            "media frame width and height must be non-zero".to_owned(),
        ));
    }
    let expected = width
        .checked_mul(height)
        .and_then(|px| px.checked_mul(format.bytes_per_pixel()))
        .ok_or_else(|| InferError::InvalidRequest("media frame byte size overflow".to_owned()))?;
    if frame_bytes.len() != expected {
        return Err(InferError::InvalidRequest(format!(
            "media frame byte length {} != expected {} ({width}x{height})",
            frame_bytes.len(),
            expected
        )));
    }
    let mut hasher = Sha256::new();
    hasher.update(MEDIA_FRAME_DOMAIN);
    hasher.update((width as u64).to_le_bytes());
    hasher.update((height as u64).to_le_bytes());
    hasher.update([format.tag()]);
    hasher.update(frame_bytes);
    Ok(hasher.finalize().into())
}

/// Formats a 32-byte SHA-256 digest as lowercase hexadecimal.
pub fn digest_to_hex(digest: &[u8; 32]) -> String {
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        let _ = write!(hex, "{b:02x}");
    }
    hex
}

/// Validates that the request does not exceed [`MAX_IMAGES_PER_REQUEST_DEFAULT`].
pub fn validate_media_limit(media: &[MediaAttachment]) -> Result<(), InferError> {
    if media.len() > MAX_IMAGES_PER_REQUEST_DEFAULT {
        return Err(InferError::InvalidRequest(format!(
            "too many images in request ({} > max {})",
            media.len(),
            MAX_IMAGES_PER_REQUEST_DEFAULT
        )));
    }
    Ok(())
}

/// Mixes canonical decoded media-frame SHA-256 digests (falling back to attachment SHA-256)
/// into `envelope.cache_salt` for multimodal Radix isolation.
pub fn mix_media_attachments_salt(
    envelope: &mut EngineSubmitEnvelope,
    media: &[MediaAttachment],
) {
    if media.is_empty() {
        return;
    }
    let digests: Vec<[u8; 32]> = media
        .iter()
        .map(|m| {
            if m.kind == MediaKind::Image
                && let Ok((w, h, rgb)) = m.decode_rgb8()
                && let Ok(frame_sha) = compute_media_frame_sha256(w, h, MediaPixelFormat::Rgb8, &rgb)
            {
                frame_sha
            } else {
                m.sha256
            }
        })
        .collect();
    envelope.cache_salt = crate::scheduler::radix::mix_media_frame_salt(&envelope.cache_salt, &digests);
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use base64::Engine as _;
    use image::{ImageFormat, Rgb, RgbImage};

    use prism_protocol::EngineSubmitEnvelope;

    use super::{
        MAX_IMAGES_PER_REQUEST_DEFAULT, MediaAttachment, MediaKind, decode_image_rgb8,
        mix_media_attachments_salt, parse_image_data_uri, validate_media_limit,
    };
    use crate::error::InferError;

    #[test]
    fn decode_image_rgb8_handles_png_jpeg_webp_and_rejects_http_urls()
    -> Result<(), Box<dyn std::error::Error>> {
        let img = RgbImage::from_pixel(4, 3, Rgb([200, 100, 50]));
        for (mime, fmt) in [
            ("image/png", ImageFormat::Png),
            ("image/jpeg", ImageFormat::Jpeg),
            ("image/webp", ImageFormat::WebP),
        ] {
            let mut bytes = Vec::new();
            img.write_to(&mut Cursor::new(&mut bytes), fmt)?;
            let b64 = base64::engine::general_purpose::STANDARD.encode(&bytes);
            let data_uri = format!("data:{mime};base64,{b64}");
            let upper_uri = format!("DATA:{mime};BASE64,{b64}");

            let att_uri = MediaAttachment::from_image_uri(&data_uri);
            let att_upper = MediaAttachment::from_image_uri(&upper_uri);
            let att_b64 = MediaAttachment::from_base64(MediaKind::Image, mime, &b64);
            assert_eq!(att_uri.sha256, att_b64.sha256);
            assert_eq!(att_upper.sha256, att_uri.sha256);
            assert_eq!(att_upper.mime_type, mime);
            assert_eq!(att_upper.payload(), b64);
            assert_eq!(att_uri.kind, MediaKind::Image);
            assert_eq!(att_uri.mime_type, mime);

            let (w, h, rgb) = att_uri.decode_rgb8()?;
            assert_eq!((w, h, rgb.len()), (4, 3, 4 * 3 * 3));
            let (wu, hu, rgbu) = att_upper.decode_rgb8()?;
            assert_eq!((wu, hu, rgbu.len()), (4, 3, 4 * 3 * 3));
            let (w2, h2, rgb2) = decode_image_rgb8(&b64)?;
            assert_eq!((w2, h2, rgb2.len()), (4, 3, 4 * 3 * 3));
        }

        assert_eq!(
            parse_image_data_uri("data:;base64,AAAA"),
            ("application/octet-stream", "AAAA")
        );

        for remote in ["http://example.com/a.png", "HTTPS://example.com/b.webp"] {
            let att = MediaAttachment::from_image_uri(remote);
            assert!(att.is_remote_url());
            assert!(matches!(
                att.decode_rgb8(),
                Err(InferError::InvalidRequest(_))
            ));
            assert!(matches!(
                decode_image_rgb8(remote),
                Err(InferError::InvalidRequest(_))
            ));
        }
        for forbidden in ["file:///etc/passwd", "ftp://example.com/a.png"] {
            let att = MediaAttachment::from_image_uri(forbidden);
            assert!(!att.is_remote_url());
            assert!(matches!(
                att.decode_rgb8(),
                Err(InferError::InvalidRequest(_))
            ));
            assert!(matches!(
                decode_image_rgb8(forbidden),
                Err(InferError::InvalidRequest(_))
            ));
        }

        let audio = MediaAttachment::from_base64(MediaKind::Audio, "audio/wav", "AAAA");
        assert_eq!(audio.kind, MediaKind::Audio);
        assert!(matches!(
            audio.decode_rgb8(),
            Err(InferError::InvalidRequest(_))
        ));

        let ok_batch = vec![MediaAttachment::from_base64(MediaKind::Image, "image/png", "AAAA")];
        assert!(validate_media_limit(&ok_batch).is_ok());
        let too_many = vec![ok_batch[0].clone(); MAX_IMAGES_PER_REQUEST_DEFAULT + 1];
        assert!(matches!(
            validate_media_limit(&too_many),
            Err(InferError::InvalidRequest(_))
        ));

        let mut env_a = EngineSubmitEnvelope {
            cache_salt: "tenant:1".to_owned(),
            ..Default::default()
        };
        let mut env_b = env_a.clone();
        mix_media_attachments_salt(&mut env_a, &[]);
        assert_eq!(env_a.cache_salt, "tenant:1");
        mix_media_attachments_salt(&mut env_b, &ok_batch);
        assert_ne!(env_b.cache_salt, "tenant:1");

        // Audio MIME allowlist & remote URL guardrail checks
        for allowed in [
            "audio/wav",
            "audio/x-wav",
            "audio/mpeg",
            "audio/mp3",
            "audio/flac",
            "audio/ogg",
            "application/ogg",
            "audio/mp4",
            "audio/m4a",
            "audio/aac",
            "AUDIO/FLAC; codecs=flac",
            "application/octet-stream",
            "",
        ] {
            assert!(
                super::is_supported_audio_mime(allowed),
                "expected allowed audio MIME: {allowed}"
            );
        }
        for rejected in [
            "image/png",
            "text/plain",
            "video/mp4",
            "audio/x-unknown-codec",
            "audio/pcm",
            "audio/l16",
        ] {
            assert!(
                !super::is_supported_audio_mime(rejected),
                "expected rejected audio MIME: {rejected}"
            );
            let bad_att = MediaAttachment::from_base64(MediaKind::Audio, rejected, "AAAA");
            assert!(matches!(
                bad_att.decode_audio_pcm16k(),
                Err(InferError::InvalidRequest(_))
            ));
        }
        for remote in ["http://example.com/a.mp3", "https://cdn.example.com/b.flac"] {
            let att = MediaAttachment::from_audio_uri(remote);
            assert!(att.is_remote_url());
            assert!(matches!(
                att.decode_audio_pcm16k(),
                Err(InferError::InvalidRequest(_))
            ));
        }
        Ok(())
    }
}
