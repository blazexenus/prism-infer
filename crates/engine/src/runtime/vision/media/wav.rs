use std::io::Cursor;

use symphonia::core::audio::Channels;
use symphonia::core::codecs::audio::AudioDecoderOptions;
use symphonia::core::formats::probe::Hint;
use symphonia::core::formats::{FormatOptions, TrackType};
use symphonia::core::io::MediaSourceStream;
use symphonia::core::meta::MetadataOptions;

use crate::error::InferError;

use super::decode_inline_audio_bytes;

const TARGET_AUDIO_SAMPLE_RATE: u32 = 16_000;
const MAX_DECODED_AUDIO_SAMPLES: usize = 9_600_000;
const MAX_AUDIO_CHANNELS: usize = 16;
const MAX_PACKET_INTERLEAVED_SAMPLES: usize = 4_194_304;
const MIN_AUDIO_SAMPLE_RATE: u32 = 4_000;
const MAX_AUDIO_SAMPLE_RATE: u32 = 384_000;

/// Decodes a `data:audio/...;base64,<payload>` URI or raw base64 audio stream
/// (WAV, MP3, FLAC, OGG/Vorbis, M4A/MP4, AAC) into mono 16 kHz `f32` PCM.
///
/// Uses pure Rust `symphonia` (`0.6.1`) demuxing/decoding, averages multi-channel
/// frames to mono, enforces `MAX_DECODED_AUDIO_SAMPLES` in real time during packet
/// decoding, and resamples arbitrary sample rates to 16 kHz with anti-aliasing
/// low-pass filtering when downsampling. Empty inputs, remote `http(s)://` URLs,
/// unsupported MIME types/codecs, and malformed or truncated streams fail closed
/// with `InferError::InvalidRequest`.
pub fn decode_audio_pcm16k(raw: &str) -> Result<Vec<f32>, InferError> {
    decode_audio_pcm16k_with_hint(raw, None)
}

/// Backward-compatible alias for [`decode_audio_pcm16k`].
///
/// Retains the legacy function name while supporting all Symphonia-enabled audio formats
/// (`WAV`, `MP3`, `FLAC`, `OGG`, `MP4/M4A`, `AAC`) as well as native RIFF/WAV streams.
pub fn decode_audio_wav_pcm16k(raw: &str) -> Result<Vec<f32>, InferError> {
    decode_audio_pcm16k_with_hint(raw, None)
}

pub(super) fn decode_audio_pcm16k_with_hint(
    raw: &str,
    explicit_mime: Option<&str>,
) -> Result<Vec<f32>, InferError> {
    let (effective_mime, bytes) = decode_inline_audio_bytes(raw, explicit_mime)?;
    decode_audio_bytes_pcm16k_with_limit(
        bytes,
        effective_mime.as_deref(),
        MAX_DECODED_AUDIO_SAMPLES,
    )
}

fn mime_to_extension(mime: &str) -> Option<&'static str> {
    let base = mime.split(';').next().map(str::trim).unwrap_or("");
    if base.eq_ignore_ascii_case("audio/wav")
        || base.eq_ignore_ascii_case("audio/x-wav")
        || base.eq_ignore_ascii_case("audio/wave")
        || base.eq_ignore_ascii_case("audio/vnd.wave")
    {
        Some("wav")
    } else if base.eq_ignore_ascii_case("audio/mpeg")
        || base.eq_ignore_ascii_case("audio/mp3")
        || base.eq_ignore_ascii_case("audio/x-mp3")
        || base.eq_ignore_ascii_case("audio/x-mpeg")
        || base.eq_ignore_ascii_case("audio/mpeg3")
    {
        Some("mp3")
    } else if base.eq_ignore_ascii_case("audio/flac")
        || base.eq_ignore_ascii_case("audio/x-flac")
    {
        Some("flac")
    } else if base.eq_ignore_ascii_case("audio/ogg")
        || base.eq_ignore_ascii_case("audio/x-ogg")
        || base.eq_ignore_ascii_case("audio/vorbis")
        || base.eq_ignore_ascii_case("application/ogg")
    {
        Some("ogg")
    } else if base.eq_ignore_ascii_case("audio/mp4")
        || base.eq_ignore_ascii_case("audio/m4a")
        || base.eq_ignore_ascii_case("audio/x-m4a")
    {
        Some("m4a")
    } else if base.eq_ignore_ascii_case("audio/aac")
        || base.eq_ignore_ascii_case("audio/aacp")
        || base.eq_ignore_ascii_case("audio/x-aac")
    {
        Some("aac")
    } else {
        None
    }
}

fn build_probe_hint(mime_hint: Option<&str>) -> Hint {
    let mut hint = Hint::new();
    if let Some(raw_mime) = mime_hint {
        let base = raw_mime.split(';').next().map(str::trim).unwrap_or("");
        if !base.is_empty() && !base.eq_ignore_ascii_case("application/octet-stream") {
            hint.mime_type(&base.to_ascii_lowercase());
            if let Some(ext) = mime_to_extension(base) {
                hint.with_extension(ext);
            }
        }
    }
    hint
}

fn decode_audio_bytes_pcm16k_with_limit(
    bytes: Vec<u8>,
    mime_hint: Option<&str>,
    max_samples: usize,
) -> Result<Vec<f32>, InferError> {
    decode_audio_bytes_pcm16k_with_limits(
        bytes,
        mime_hint,
        max_samples,
        MAX_PACKET_INTERLEAVED_SAMPLES,
    )
}

fn decode_audio_bytes_pcm16k_with_limits(
    bytes: Vec<u8>,
    mime_hint: Option<&str>,
    max_samples: usize,
    max_packet_interleaved_samples: usize,
) -> Result<Vec<f32>, InferError> {
    if bytes.is_empty() {
        return Err(InferError::InvalidRequest(
            "decoded audio payload is empty".to_owned(),
        ));
    }

    let hint = build_probe_hint(mime_hint);
    let cursor = Cursor::new(bytes);
    let source = MediaSourceStream::new(Box::new(cursor), Default::default());

    let mut format = symphonia::default::get_probe()
        .probe(
            &hint,
            source,
            FormatOptions::default(),
            MetadataOptions::default(),
        )
        .map_err(|err| {
            InferError::InvalidRequest(format!("unsupported or malformed audio container: {err}"))
        })?;

    let (track_id, audio_params) = {
        let track = format.default_track(TrackType::Audio).ok_or_else(|| {
            InferError::InvalidRequest("audio container does not contain an audio track".to_owned())
        })?;
        let audio_params = track
            .codec_params
            .as_ref()
            .and_then(|c| c.audio())
            .cloned()
            .ok_or_else(|| {
                InferError::InvalidRequest(
                    "audio track is missing required audio codec parameters".to_owned(),
                )
            })?;
        (track.id, audio_params)
    };

    if let Some(rate) = audio_params.sample_rate
        && !(MIN_AUDIO_SAMPLE_RATE..=MAX_AUDIO_SAMPLE_RATE).contains(&rate)
    {
        return Err(InferError::InvalidRequest(format!(
            "audio track sample_rate {rate} is outside supported range {MIN_AUDIO_SAMPLE_RATE}..={MAX_AUDIO_SAMPLE_RATE}"
        )));
    }
    if let Some(channels) = audio_params.channels.as_ref().map(Channels::count)
        && !(1..=MAX_AUDIO_CHANNELS).contains(&channels)
    {
        return Err(InferError::InvalidRequest(format!(
            "audio track channel count {channels} is outside supported range 1..={MAX_AUDIO_CHANNELS}"
        )));
    }

    let mut decoder = symphonia::default::get_codecs()
        .make_audio_decoder(&audio_params, &AudioDecoderOptions::default())
        .map_err(|err| {
            InferError::InvalidRequest(format!("unsupported or invalid audio codec: {err}"))
        })?;

    let mut mono: Vec<f32> = Vec::new();
    let mut interleaved: Vec<f32> = Vec::new();
    let mut detected_sample_rate: Option<u32> = audio_params.sample_rate;

    loop {
        let packet = match format.next_packet() {
            Ok(Some(packet)) => packet,
            Ok(None) => break,
            Err(err) => {
                return Err(InferError::InvalidRequest(format!(
                    "corrupted or truncated audio stream: {err}"
                )));
            }
        };
        if packet.track_id != track_id {
            continue;
        }

        let decoded = decoder.decode(&packet).map_err(|err| {
            InferError::InvalidRequest(format!("failed to decode audio packet: {err}"))
        })?;
        let pkt_frames = decoded.frames();
        if pkt_frames == 0 {
            continue;
        }

        let spec = decoded.spec();
        let pkt_rate = spec.rate();
        if !(MIN_AUDIO_SAMPLE_RATE..=MAX_AUDIO_SAMPLE_RATE).contains(&pkt_rate) {
            return Err(InferError::InvalidRequest(format!(
                "decoded audio packet sample rate {pkt_rate} is outside supported range {MIN_AUDIO_SAMPLE_RATE}..={MAX_AUDIO_SAMPLE_RATE}"
            )));
        }
        if let Some(prev_rate) = detected_sample_rate {
            if prev_rate != pkt_rate {
                return Err(InferError::InvalidRequest(format!(
                    "audio sample rate changed mid-stream ({prev_rate} -> {pkt_rate})"
                )));
            }
        } else {
            detected_sample_rate = Some(pkt_rate);
        }

        let channels = spec.channels().count();
        if !(1..=MAX_AUDIO_CHANNELS).contains(&channels) {
            return Err(InferError::InvalidRequest(format!(
                "decoded audio packet channel count {channels} is outside supported range 1..={MAX_AUDIO_CHANNELS}"
            )));
        }

        let next_total_frames = mono.len().checked_add(pkt_frames).ok_or_else(|| {
            InferError::InvalidRequest("decoded audio sample count overflow".to_owned())
        })?;
        if next_total_frames > max_samples {
            return Err(InferError::InvalidRequest(format!(
                "decoded audio exceeds maximum allowed sample count ({next_total_frames} > {max_samples})"
            )));
        }

        let expected_interleaved = pkt_frames.checked_mul(channels).ok_or_else(|| {
            InferError::InvalidRequest("decoded interleaved audio buffer overflow".to_owned())
        })?;
        if expected_interleaved > max_packet_interleaved_samples {
            return Err(InferError::InvalidRequest(format!(
                "decoded audio packet exceeds maximum interleaved sample count ({expected_interleaved} > {max_packet_interleaved_samples})"
            )));
        }

        decoded.copy_to_vec_interleaved::<f32>(&mut interleaved);
        if interleaved.len() != expected_interleaved {
            return Err(InferError::InvalidRequest(format!(
                "decoded interleaved sample count {} != expected {expected_interleaved}",
                interleaved.len()
            )));
        }

        let inv_channels = 1.0_f64 / (channels as f64);
        mono.reserve(pkt_frames);
        for frame in interleaved.chunks_exact(channels) {
            let mut sum = 0.0_f64;
            for &sample in frame {
                if !sample.is_finite() {
                    return Err(InferError::InvalidRequest(
                        "decoded audio stream contains non-finite sample".to_owned(),
                    ));
                }
                sum += f64::from(sample);
            }
            mono.push((sum * inv_channels) as f32);
        }
    }

    drop(interleaved);
    drop(decoder);
    drop(format);

    if mono.is_empty() {
        return Err(InferError::InvalidRequest(
            "audio container contains zero decoded frames".to_owned(),
        ));
    }

    let src_rate = detected_sample_rate.ok_or_else(|| {
        InferError::InvalidRequest("audio stream is missing sample rate".to_owned())
    })?;
    resample_linear_16k_with_limit(mono, src_rate, max_samples)
}

fn resample_linear_16k_with_limit(
    mono: Vec<f32>,
    src_rate: u32,
    max_samples: usize,
) -> Result<Vec<f32>, InferError> {
    if !(MIN_AUDIO_SAMPLE_RATE..=MAX_AUDIO_SAMPLE_RATE).contains(&src_rate) {
        return Err(InferError::InvalidRequest(format!(
            "audio sample_rate {src_rate} is outside supported range {MIN_AUDIO_SAMPLE_RATE}..={MAX_AUDIO_SAMPLE_RATE}"
        )));
    }
    let src_len = mono.len();
    if src_len == 0 {
        return Err(InferError::InvalidRequest(
            "audio contains no samples to resample".to_owned(),
        ));
    }
    if src_rate == TARGET_AUDIO_SAMPLE_RATE {
        if src_len > max_samples {
            return Err(InferError::InvalidRequest(
                "audio exceeds maximum allowed sample count".to_owned(),
            ));
        }
        return Ok(mono);
    }
    let denom = u128::from(src_rate);
    let num = (src_len as u128).saturating_mul(u128::from(TARGET_AUDIO_SAMPLE_RATE));
    let dst_len_u128 = num.saturating_add(denom / 2) / denom;
    let dst_len = usize::try_from(dst_len_u128.max(1)).map_err(|_| {
        InferError::InvalidRequest("resampled audio length overflows usize".to_owned())
    })?;
    if dst_len > max_samples {
        return Err(InferError::InvalidRequest(
            "resampled audio exceeds maximum allowed sample count".to_owned(),
        ));
    }

    let ratio = f64::from(src_rate) / f64::from(TARGET_AUDIO_SAMPLE_RATE);
    // Apply Blackman-windowed sinc low-pass anti-aliasing filter before decimation when downsampling,
    // dropping the raw decoded buffer immediately so peak resident memory stays bounded.
    let src_signal = if src_rate > TARGET_AUDIO_SAMPLE_RATE && src_len > 1 {
        let filtered = lowpass_fir_blackman(&mono, 0.45 / ratio);
        drop(mono);
        filtered
    } else {
        mono
    };
    let last_idx = src_len - 1;
    let mut out = Vec::with_capacity(dst_len);
    for dst_idx in 0..dst_len {
        let pos = (dst_idx as f64) * ratio;
        let idx0 = (pos.floor() as usize).min(last_idx);
        let idx1 = (idx0 + 1).min(last_idx);
        let frac = (pos - (idx0 as f64)).clamp(0.0, 1.0);
        let s0 = f64::from(src_signal[idx0]);
        let s1 = f64::from(src_signal[idx1]);
        out.push((s0 + (s1 - s0) * frac) as f32);
    }
    drop(src_signal);
    Ok(out)
}

/// Zero-phase Blackman-windowed sinc low-pass anti-aliasing FIR filter with edge clamping.
fn lowpass_fir_blackman(samples: &[f32], cutoff_cycles_per_sample: f64) -> Vec<f32> {
    let fc = cutoff_cycles_per_sample.clamp(0.01, 0.499);
    let half_taps: isize = 12;
    let order = (2 * half_taps) as f64;
    let mut kernel = Vec::with_capacity((2 * half_taps + 1) as usize);
    let mut k_sum = 0.0_f64;
    for k in -half_taps..=half_taps {
        let kf = k as f64;
        let sinc = if k == 0 {
            2.0 * fc
        } else {
            (2.0 * std::f64::consts::PI * fc * kf).sin() / (std::f64::consts::PI * kf)
        };
        let n = (k + half_taps) as f64;
        let win = 0.42
            - 0.5 * (2.0 * std::f64::consts::PI * n / order).cos()
            + 0.08 * (4.0 * std::f64::consts::PI * n / order).cos();
        let tap = sinc * win;
        kernel.push(tap);
        k_sum += tap;
    }
    let inv_sum = if k_sum.abs() > 1e-12 { 1.0 / k_sum } else { 1.0 };
    for tap in &mut kernel {
        *tap *= inv_sum;
    }

    let len = samples.len();
    let last = (len - 1) as isize;
    let mut out = Vec::with_capacity(len);
    for i in 0..len {
        let mut acc = 0.0_f64;
        for (t_idx, &tap) in kernel.iter().enumerate() {
            let offset = (t_idx as isize) - half_taps;
            let src_i = ((i as isize) + offset).clamp(0, last) as usize;
            acc += f64::from(samples[src_i]) * tap;
        }
        out.push(acc as f32);
    }
    out
}

#[cfg(test)]
mod tests {
    use base64::Engine as _;

    use super::*;
    use crate::runtime::vision::{MediaAttachment, MediaKind};

    fn build_pcm16_wav(sample_rate: u32, channels: u16, interleaved: &[i16]) -> Vec<u8> {
        let block_align = channels * 2;
        let byte_rate = sample_rate * u32::from(block_align);
        let data_len = (interleaved.len() * 2) as u32;
        let mut buf = Vec::with_capacity(44 + data_len as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_len).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&1u16.to_le_bytes());
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&16u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        for &s in interleaved {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf
    }

    fn build_f32_wav(sample_rate: u32, channels: u16, interleaved: &[f32]) -> Vec<u8> {
        let block_align = channels * 4;
        let byte_rate = sample_rate * u32::from(block_align);
        let data_len = (interleaved.len() * 4) as u32;
        let mut buf = Vec::with_capacity(44 + data_len as usize);
        buf.extend_from_slice(b"RIFF");
        buf.extend_from_slice(&(36 + data_len).to_le_bytes());
        buf.extend_from_slice(b"WAVE");
        buf.extend_from_slice(b"fmt ");
        buf.extend_from_slice(&16u32.to_le_bytes());
        buf.extend_from_slice(&3u16.to_le_bytes());
        buf.extend_from_slice(&channels.to_le_bytes());
        buf.extend_from_slice(&sample_rate.to_le_bytes());
        buf.extend_from_slice(&byte_rate.to_le_bytes());
        buf.extend_from_slice(&block_align.to_le_bytes());
        buf.extend_from_slice(&32u16.to_le_bytes());
        buf.extend_from_slice(b"data");
        buf.extend_from_slice(&data_len.to_le_bytes());
        for &s in interleaved {
            buf.extend_from_slice(&s.to_le_bytes());
        }
        buf
    }

    #[test]
    fn decodes_pcm16_and_f32_wav_downmixes_and_resamples_to_16k()
    -> Result<(), Box<dyn std::error::Error>> {
        let pcm_samples = vec![16384i16, 0, -16384, 32767, -32768, 0];
        let pcm_wav = build_pcm16_wav(16_000, 2, &pcm_samples);
        let pcm_b64 = base64::engine::general_purpose::STANDARD.encode(&pcm_wav);
        let pcm_uri = format!("data:audio/wav;base64,{pcm_b64}");

        let att = MediaAttachment::from_uri(MediaKind::Audio, &pcm_uri);
        let decoded_uri = att.decode_audio_pcm16k()?;
        let decoded_raw = decode_audio_wav_pcm16k(&pcm_b64)?;
        let decoded_generic = decode_audio_pcm16k(&pcm_uri)?;
        assert_eq!(decoded_uri, decoded_raw);
        assert_eq!(decoded_uri, decoded_generic);
        assert_eq!(decoded_uri.len(), 3);
        assert!((decoded_uri[0] - 0.25).abs() < 1e-4);
        assert!((decoded_uri[1] - ((32767.0 / 32768.0 - 0.5) * 0.5)).abs() < 1e-4);
        assert!((decoded_uri[2] - (-0.5)).abs() < 1e-4);

        // Mono 16kHz PCM16 WAV via audio/x-wav MIME hint
        let mono_wav = build_pcm16_wav(16_000, 1, &[8192, -8192, 16384, -16384]);
        let mono_att = MediaAttachment::from_base64(
            MediaKind::Audio,
            "audio/x-wav",
            base64::engine::general_purpose::STANDARD.encode(&mono_wav),
        );
        let mono_pcm = mono_att.decode_audio_pcm16k()?;
        assert_eq!(mono_pcm.len(), 4);
        assert!((mono_pcm[0] - 0.25).abs() < 1e-4);
        assert!((mono_pcm[1] - (-0.25)).abs() < 1e-4);
        assert!((mono_pcm[2] - 0.5).abs() < 1e-4);
        assert!((mono_pcm[3] - (-0.5)).abs() < 1e-4);

        // 8 kHz IEEE F32 mono -> linear resample to 16 kHz doubles length.
        let f32_wav = build_f32_wav(8_000, 1, &[0.0, 1.0]);
        let f32_b64 = base64::engine::general_purpose::STANDARD.encode(&f32_wav);
        let resampled = decode_audio_wav_pcm16k(&f32_b64)?;
        assert_eq!(resampled.len(), 4);

        // Multi-packet (> 4096 frames) stereo WAV exercises packet loop across multiple Symphonia packets.
        let mut multi_stereo = Vec::with_capacity(5000 * 2);
        for i in 0..5000 {
            let l = ((i % 16) as i16) * 512;
            let r = -l;
            multi_stereo.push(l);
            multi_stereo.push(r);
        }
        let multi_wav = build_pcm16_wav(16_000, 2, &multi_stereo);
        let multi_pcm = decode_audio_pcm16k(&base64::engine::general_purpose::STANDARD.encode(&multi_wav))?;
        assert_eq!(multi_pcm.len(), 5000);
        assert!(multi_pcm.iter().all(|&s| s.abs() < 1e-4));
        assert!((resampled[0] - 0.0).abs() < 1e-6);
        assert!((resampled[1] - 0.5).abs() < 1e-6);
        assert!((resampled[2] - 1.0).abs() < 1e-6);
        assert!((resampled[3] - 1.0).abs() < 1e-6);

        // 48 kHz -> 16 kHz downsampling preserves DC while attenuating above-Nyquist 16 kHz alias tone.
        let dc_48k = build_f32_wav(48_000, 1, &[0.5_f32; 48]);
        let dc_down =
            decode_audio_wav_pcm16k(&base64::engine::general_purpose::STANDARD.encode(&dc_48k))?;
        assert_eq!(dc_down.len(), 16);
        for &v in &dc_down {
            assert!((v - 0.5).abs() < 1e-4, "expected DC=0.5 preserved, got {v}");
        }
        let high_freq_48k: Vec<f32> = (0..144)
            .map(|n| (2.0 * std::f32::consts::PI * 16_000.0 * (n as f32) / 48_000.0).cos())
            .collect();
        let hf_wav = build_f32_wav(48_000, 1, &high_freq_48k);
        let hf_down =
            decode_audio_wav_pcm16k(&base64::engine::general_purpose::STANDARD.encode(&hf_wav))?;
        assert_eq!(hf_down.len(), 48);
        let interior_peak = hf_down[8..40]
            .iter()
            .fold(0.0_f32, |acc, &v| acc.max(v.abs()));
        assert!(
            interior_peak < 0.08,
            "expected anti-aliasing filter to suppress 16kHz alias tone (<0.08), got {interior_peak}"
        );
        Ok(())
    }

    #[test]
    fn maps_audio_mime_hints_and_allows_extensionless_auto_probe()
    -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(mime_to_extension("audio/mpeg"), Some("mp3"));
        assert_eq!(mime_to_extension("audio/mp3"), Some("mp3"));
        assert_eq!(mime_to_extension("audio/flac"), Some("flac"));
        assert_eq!(mime_to_extension("audio/ogg"), Some("ogg"));
        assert_eq!(mime_to_extension("application/ogg"), Some("ogg"));
        assert_eq!(mime_to_extension("audio/pcm"), None);
        assert_eq!(mime_to_extension("audio/l16"), None);
        assert_eq!(mime_to_extension("audio/mp4"), Some("m4a"));
        assert_eq!(mime_to_extension("audio/m4a"), Some("m4a"));
        assert_eq!(mime_to_extension("audio/aac"), Some("aac"));
        assert_eq!(mime_to_extension("audio/wav"), Some("wav"));
        assert_eq!(mime_to_extension("audio/x-wav"), Some("wav"));
        assert_eq!(mime_to_extension("application/octet-stream"), None);

        // Extensionless data URI (`data:;base64,...`) auto-probes WAV container by magic bytes.
        let wav = build_pcm16_wav(16_000, 1, &[16384, -16384]);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&wav);
        let extless = format!("data:;base64,{b64}");
        let pcm = decode_audio_pcm16k(&extless)?;
        assert_eq!(pcm.len(), 2);
        assert!((pcm[0] - 0.5).abs() < 1e-4);
        assert!((pcm[1] - (-0.5)).abs() < 1e-4);
        Ok(())
    }

    #[test]
    fn rejects_empty_remote_non_audio_malformed_and_oversized_sample_inputs() {
        let empty_data_wav = build_pcm16_wav(16_000, 1, &[]);
        let empty_data_b64 = base64::engine::general_purpose::STANDARD.encode(&empty_data_wav);
        let mut truncated_wav = build_pcm16_wav(16_000, 1, &[100, 200, 300]);
        truncated_wav.truncate(truncated_wav.len() - 3);
        let truncated_b64 = base64::engine::general_purpose::STANDARD.encode(&truncated_wav);
        let bad_magic_b64 = base64::engine::general_purpose::STANDARD.encode(b"NOT_A_RIFF_WAV");
        let corrupt_mp3_b64 = base64::engine::general_purpose::STANDARD.encode(b"ID3\x03\x00corrupt");
        let nan_f32_b64 = base64::engine::general_purpose::STANDARD
            .encode(build_f32_wav(16_000, 1, &[f32::NAN]));

        let invalid_inputs = [
            "",
            "   ",
            "http://example.com/audio.wav",
            "https://cdn.example.com/audio.mp3",
            "data:audio/wav,raw-non-base64",
            "data:audio/wav;base64,@@@###",
            "data:image/png;base64,AAAA",
            "data:audio/x-invalid-codec;base64,AAAA",
            &empty_data_b64,
            &truncated_b64,
            &bad_magic_b64,
            &format!("data:audio/mpeg;base64,{corrupt_mp3_b64}"),
            &nan_f32_b64,
        ];
        for raw in invalid_inputs {
            assert!(
                matches!(
                    decode_audio_wav_pcm16k(raw),
                    Err(InferError::InvalidRequest(_))
                ),
                "expected InvalidRequest for input: {raw}"
            );
        }

        let img_att = MediaAttachment::from_image_uri("data:image/png;base64,AAAA");
        assert!(matches!(
            img_att.decode_audio_pcm16k(),
            Err(InferError::InvalidRequest(_))
        ));

        // Guardrail test: decoding fails immediately when decoded frame count exceeds limit.
        let large_wav = build_pcm16_wav(16_000, 2, &[100i16; 400]); // 200 stereo frames
        let limit_err = decode_audio_bytes_pcm16k_with_limit(large_wav.clone(), Some("audio/wav"), 128);
        assert!(
            matches!(limit_err, Err(InferError::InvalidRequest(ref msg)) if msg.contains("maximum allowed sample count")),
            "expected sample limit rejection, got {limit_err:?}"
        );

        // Resampling upsample guardrail: 8kHz -> 16kHz doubles sample count and trips limit.
        let upsample_wav = build_pcm16_wav(8_000, 1, &[100i16; 80]);
        let upsample_err = decode_audio_bytes_pcm16k_with_limit(upsample_wav, Some("audio/wav"), 100);
        assert!(
            matches!(upsample_err, Err(InferError::InvalidRequest(ref msg)) if msg.contains("maximum allowed sample count")),
            "expected resampled limit rejection, got {upsample_err:?}"
        );
    }

    #[test]
    fn rejects_excessive_channels_extreme_sample_rates_oversized_packets_and_long_audio() {
        assert_eq!(MAX_DECODED_AUDIO_SAMPLES, 9_600_000);
        assert_eq!(MAX_AUDIO_CHANNELS, 16);
        assert_eq!(MAX_PACKET_INTERLEAVED_SAMPLES, 4_194_304);
        assert_eq!(MIN_AUDIO_SAMPLE_RATE, 4_000);
        assert_eq!(MAX_AUDIO_SAMPLE_RATE, 384_000);

        // > MAX_AUDIO_CHANNELS (17 channels) must fail closed before packet allocation.
        let many_channels_wav = build_pcm16_wav(16_000, 17, &[10i16; 17 * 4]);
        let ch_err = decode_audio_bytes_pcm16k_with_limit(
            many_channels_wav,
            Some("audio/wav"),
            MAX_DECODED_AUDIO_SAMPLES,
        );
        assert!(
            matches!(ch_err, Err(InferError::InvalidRequest(ref msg)) if msg.contains("channel count")),
            "expected excessive channel rejection, got {ch_err:?}"
        );

        // 1 Hz malformed WAV (< MIN_AUDIO_SAMPLE_RATE) must fail fast to prevent resample amplification.
        let low_rate_wav = build_pcm16_wav(1, 1, &[100i16; 16]);
        let low_rate_err = decode_audio_bytes_pcm16k_with_limit(
            low_rate_wav,
            Some("audio/wav"),
            MAX_DECODED_AUDIO_SAMPLES,
        );
        assert!(
            matches!(low_rate_err, Err(InferError::InvalidRequest(ref msg)) if msg.contains("sample_rate") || msg.contains("sample rate")),
            "expected low sample_rate rejection, got {low_rate_err:?}"
        );

        // > MAX_AUDIO_SAMPLE_RATE (500_000 Hz) must also fail fast.
        let high_rate_wav = build_pcm16_wav(500_000, 1, &[100i16; 16]);
        let high_rate_err = decode_audio_bytes_pcm16k_with_limit(
            high_rate_wav,
            Some("audio/wav"),
            MAX_DECODED_AUDIO_SAMPLES,
        );
        assert!(
            matches!(high_rate_err, Err(InferError::InvalidRequest(ref msg)) if msg.contains("sample_rate") || msg.contains("sample rate")),
            "expected high sample_rate rejection, got {high_rate_err:?}"
        );

        // Single packet whose interleaved sample count exceeds packet limit must fail before copy_to_vec_interleaved.
        let pkt_wav = build_pcm16_wav(16_000, 4, &[42i16; 4 * 50]); // 50 frames, 200 interleaved samples
        let pkt_err = decode_audio_bytes_pcm16k_with_limits(pkt_wav, Some("audio/wav"), 1_000, 100);
        assert!(
            matches!(pkt_err, Err(InferError::InvalidRequest(ref msg)) if msg.contains("maximum interleaved sample count")),
            "expected oversized packet rejection, got {pkt_err:?}"
        );

        // Upsampling amplification exceeding MAX_DECODED_AUDIO_SAMPLES (9_600_000) is rejected before allocation.
        let long_4k = vec![0.1_f32; 2_400_001]; // 2_400_001 * 4 = 9_600_004 > 9_600_000
        let long_err = resample_linear_16k_with_limit(long_4k, 4_000, MAX_DECODED_AUDIO_SAMPLES);
        assert!(
            matches!(long_err, Err(InferError::InvalidRequest(ref msg)) if msg.contains("maximum allowed sample count")),
            "expected long audio rejection, got {long_err:?}"
        );
    }
}
