//! Phase 2 L4 Multimodal Vision Patch Extractor, 3D M-RoPE Coordinates, and Media Frame SHA-256.

mod layout;
mod media;
mod mrope;
mod patch;

pub use layout::{EncodedMediaSpan, MultimodalEncoder, MultimodalSpanSlot, MultimodalTokenLayout};
pub use media::{
    MAX_IMAGES_PER_REQUEST_DEFAULT, MediaAttachment, MediaKind, MediaPixelFormat,
    compute_encoded_media_sha256, compute_media_frame_sha256, decode_audio_pcm16k,
    decode_audio_wav_pcm16k, decode_image_rgb8, digest_to_hex, is_supported_audio_mime,
    mix_media_attachments_salt, parse_image_data_uri, validate_media_limit,
};
pub use mrope::{MultimodalPosSegment, PositionIds3D};
pub use patch::{VisionPatchConfig, VisionPatchGrid};
