use crate::error::InferError;

use super::decode_inline_base64_bytes;

const TARGET_AUDIO_SAMPLE_RATE: u32 = 16_000;
const MAX_DECODED_AUDIO_SAMPLES: usize = 128_000_000;
const RIFF_HEADER_LEN: usize = 12;
const CHUNK_HEADER_LEN: usize = 8;
const MIN_FMT_CHUNK_LEN: usize = 16;
const EXTENSIBLE_FMT_CHUNK_LEN: usize = 40;
const WAVE_FORMAT_PCM: u16 = 1;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;
const SUBFORMAT_PCM_GUID: [u8; 16] = [
    0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];
const SUBFORMAT_IEEE_FLOAT_GUID: [u8; 16] = [
    0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x10, 0x00, 0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum WavSampleEncoding {
    Pcm16,
    IeeeF32,
}

impl WavSampleEncoding {
    const fn bytes_per_sample(self) -> usize {
        match self {
            Self::Pcm16 => 2,
            Self::IeeeF32 => 4,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct WavFormat {
    encoding: WavSampleEncoding,
    channels: usize,
    sample_rate: u32,
    frame_bytes: usize,
}

/// Decodes a `data:audio/...;base64,<payload>` URI or raw base64 standard RIFF WAV into mono 16 kHz `f32` PCM.
///
/// Supports PCM16 and IEEE F32 encodings, averages multi-channel frames to mono, and linearly
/// resamples arbitrary sample rates to 16 kHz. Empty inputs, remote `http(s)://` URLs, and
/// malformed or truncated WAV containers fail closed with `InferError::InvalidRequest`.
pub fn decode_audio_wav_pcm16k(raw: &str) -> Result<Vec<f32>, InferError> {
    let bytes = decode_inline_base64_bytes(raw, "audio", Some("audio/"))?;
    decode_wav_bytes_pcm16k(&bytes)
}

fn decode_wav_bytes_pcm16k(bytes: &[u8]) -> Result<Vec<f32>, InferError> {
    if bytes.len() < RIFF_HEADER_LEN
        || &bytes[0..4] != b"RIFF"
        || &bytes[8..12] != b"WAVE"
    {
        return Err(InferError::InvalidRequest(
            "audio payload is not a valid RIFF/WAVE container".to_owned(),
        ));
    }
    let riff_size = u32::from_le_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let riff_end = CHUNK_HEADER_LEN.checked_add(riff_size).ok_or_else(|| {
        InferError::InvalidRequest("WAV RIFF chunk size overflow".to_owned())
    })?;
    if riff_size < 4 || riff_end > bytes.len() {
        return Err(InferError::InvalidRequest(
            "WAV container is truncated or has invalid RIFF size".to_owned(),
        ));
    }

    let mut fmt: Option<WavFormat> = None;
    let mut data_slices: Vec<&[u8]> = Vec::new();
    let mut offset = RIFF_HEADER_LEN;

    while offset < bytes.len() {
        if offset + CHUNK_HEADER_LEN > bytes.len() {
            return Err(InferError::InvalidRequest(
                "WAV contains truncated chunk header".to_owned(),
            ));
        }
        let chunk_id = &bytes[offset..offset + 4];
        let chunk_len = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        let payload_start = offset + CHUNK_HEADER_LEN;
        let payload_end = payload_start.checked_add(chunk_len).ok_or_else(|| {
            InferError::InvalidRequest("WAV chunk length overflow".to_owned())
        })?;
        if payload_end > bytes.len() {
            return Err(InferError::InvalidRequest(
                "WAV chunk extends past end of payload".to_owned(),
            ));
        }
        let payload = &bytes[payload_start..payload_end];

        if chunk_id == b"fmt " {
            if fmt.is_some() {
                return Err(InferError::InvalidRequest(
                    "WAV container contains duplicate fmt chunks".to_owned(),
                ));
            }
            fmt = Some(parse_wav_fmt_chunk(payload)?);
        } else if chunk_id == b"data" {
            data_slices.push(payload);
        }

        let next = payload_end.saturating_add(chunk_len & 1);
        offset = next;
    }

    let wav_fmt = fmt.ok_or_else(|| {
        InferError::InvalidRequest("WAV container is missing required fmt chunk".to_owned())
    })?;
    if data_slices.is_empty() || data_slices.iter().all(|s| s.is_empty()) {
        return Err(InferError::InvalidRequest(
            "WAV container is missing or has empty data chunk".to_owned(),
        ));
    }

    let mono = decode_mono_samples(wav_fmt, &data_slices)?;
    resample_linear_16k(&mono, wav_fmt.sample_rate)
}

fn parse_wav_fmt_chunk(payload: &[u8]) -> Result<WavFormat, InferError> {
    if payload.len() < MIN_FMT_CHUNK_LEN {
        return Err(InferError::InvalidRequest(
            "WAV fmt chunk shorter than 16 bytes".to_owned(),
        ));
    }
    let raw_format = u16::from_le_bytes([payload[0], payload[1]]);
    let channels_u16 = u16::from_le_bytes([payload[2], payload[3]]);
    let sample_rate = u32::from_le_bytes([payload[4], payload[5], payload[6], payload[7]]);
    let block_align = u16::from_le_bytes([payload[12], payload[13]]);
    let bits_per_sample = u16::from_le_bytes([payload[14], payload[15]]);

    if channels_u16 == 0 || sample_rate == 0 {
        return Err(InferError::InvalidRequest(
            "WAV fmt chunk must specify non-zero channels and sample_rate".to_owned(),
        ));
    }

    let resolved_format = match raw_format {
        WAVE_FORMAT_PCM | WAVE_FORMAT_IEEE_FLOAT => raw_format,
        WAVE_FORMAT_EXTENSIBLE => {
            if payload.len() < EXTENSIBLE_FMT_CHUNK_LEN {
                return Err(InferError::InvalidRequest(
                    "WAV WAVE_FORMAT_EXTENSIBLE fmt chunk shorter than 40 bytes".to_owned(),
                ));
            }
            let valid_bits = u16::from_le_bytes([payload[18], payload[19]]);
            if valid_bits != 0 && valid_bits != bits_per_sample {
                return Err(InferError::InvalidRequest(format!(
                    "WAV extensible valid_bits_per_sample ({valid_bits}) != bits_per_sample ({bits_per_sample})"
                )));
            }
            let sub_format = &payload[24..40];
            if sub_format == SUBFORMAT_PCM_GUID {
                WAVE_FORMAT_PCM
            } else if sub_format == SUBFORMAT_IEEE_FLOAT_GUID {
                WAVE_FORMAT_IEEE_FLOAT
            } else {
                return Err(InferError::InvalidRequest(
                    "unsupported WAV extensible subformat GUID".to_owned(),
                ));
            }
        }
        other => {
            return Err(InferError::InvalidRequest(format!(
                "unsupported WAV audio format tag {other} (expected PCM16 or IEEE F32)"
            )));
        }
    };

    let encoding = match (resolved_format, bits_per_sample) {
        (WAVE_FORMAT_PCM, 16) => WavSampleEncoding::Pcm16,
        (WAVE_FORMAT_IEEE_FLOAT, 32) => WavSampleEncoding::IeeeF32,
        _ => {
            return Err(InferError::InvalidRequest(format!(
                "unsupported WAV format={resolved_format} bits_per_sample={bits_per_sample} (expected PCM16 or IEEE F32)"
            )));
        }
    };

    let channels = usize::from(channels_u16);
    let frame_bytes = channels
        .checked_mul(encoding.bytes_per_sample())
        .ok_or_else(|| InferError::InvalidRequest("WAV frame byte size overflow".to_owned()))?;
    if usize::from(block_align) != frame_bytes {
        return Err(InferError::InvalidRequest(format!(
            "WAV block_align ({block_align}) != expected frame size ({frame_bytes})"
        )));
    }

    Ok(WavFormat {
        encoding,
        channels,
        sample_rate,
        frame_bytes,
    })
}

fn decode_mono_samples(fmt: WavFormat, data_slices: &[&[u8]]) -> Result<Vec<f32>, InferError> {
    let total_bytes: usize = data_slices
        .iter()
        .try_fold(0usize, |acc, s| acc.checked_add(s.len()))
        .ok_or_else(|| InferError::InvalidRequest("WAV data byte length overflow".to_owned()))?;
    let total_frames = total_bytes / fmt.frame_bytes;
    if total_frames == 0 {
        return Err(InferError::InvalidRequest(
            "WAV data chunk contains zero audio frames".to_owned(),
        ));
    }
    if total_frames > MAX_DECODED_AUDIO_SAMPLES {
        return Err(InferError::InvalidRequest(
            "WAV data chunk exceeds maximum allowed sample count".to_owned(),
        ));
    }

    let mut mono = Vec::with_capacity(total_frames);
    let bps = fmt.encoding.bytes_per_sample();
    let inv_channels = 1.0_f64 / (fmt.channels as f64);

    for &data in data_slices {
        if !data.len().is_multiple_of(fmt.frame_bytes) {
            return Err(InferError::InvalidRequest(
                "WAV data chunk length is not aligned to channel frame size".to_owned(),
            ));
        }
        for frame in data.chunks_exact(fmt.frame_bytes) {
            let mut sum = 0.0_f64;
            for ch in 0..fmt.channels {
                let off = ch * bps;
                let sample = match fmt.encoding {
                    WavSampleEncoding::Pcm16 => {
                        let s = i16::from_le_bytes([frame[off], frame[off + 1]]);
                        f64::from(s) / 32768.0
                    }
                    WavSampleEncoding::IeeeF32 => {
                        let s = f32::from_le_bytes([
                            frame[off],
                            frame[off + 1],
                            frame[off + 2],
                            frame[off + 3],
                        ]);
                        if !s.is_finite() {
                            return Err(InferError::InvalidRequest(
                                "WAV IEEE f32 stream contains non-finite sample".to_owned(),
                            ));
                        }
                        f64::from(s)
                    }
                };
                sum += sample;
            }
            mono.push((sum * inv_channels) as f32);
        }
    }

    Ok(mono)
}

fn resample_linear_16k(mono: &[f32], src_rate: u32) -> Result<Vec<f32>, InferError> {
    if src_rate == TARGET_AUDIO_SAMPLE_RATE {
        return Ok(mono.to_vec());
    }
    let src_len = mono.len();
    if src_len == 0 {
        return Err(InferError::InvalidRequest(
            "WAV contains no samples to resample".to_owned(),
        ));
    }
    let denom = u128::from(src_rate);
    let num = (src_len as u128).saturating_mul(u128::from(TARGET_AUDIO_SAMPLE_RATE));
    let dst_len_u128 = num.saturating_add(denom / 2) / denom;
    let dst_len = usize::try_from(dst_len_u128.max(1)).map_err(|_| {
        InferError::InvalidRequest("resampled audio length overflows usize".to_owned())
    })?;
    if dst_len > MAX_DECODED_AUDIO_SAMPLES {
        return Err(InferError::InvalidRequest(
            "resampled WAV exceeds maximum allowed sample count".to_owned(),
        ));
    }

    let ratio = f64::from(src_rate) / f64::from(TARGET_AUDIO_SAMPLE_RATE);
    // Apply Blackman-windowed sinc low-pass anti-aliasing filter before decimation when downsampling.
    let filtered_storage: Vec<f32>;
    let src_signal: &[f32] = if src_rate > TARGET_AUDIO_SAMPLE_RATE && src_len > 1 {
        filtered_storage = lowpass_fir_blackman(mono, 0.45 / ratio);
        &filtered_storage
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
        assert_eq!(decoded_uri, decoded_raw);
        assert_eq!(decoded_uri.len(), 3);
        assert!((decoded_uri[0] - 0.25).abs() < 1e-4);
        assert!((decoded_uri[1] - ((32767.0 / 32768.0 - 0.5) * 0.5)).abs() < 1e-4);
        assert!((decoded_uri[2] - (-0.5)).abs() < 1e-4);

        // 8 kHz IEEE F32 mono -> linear resample to 16 kHz doubles length.
        let f32_wav = build_f32_wav(8_000, 1, &[0.0, 1.0]);
        let f32_b64 = base64::engine::general_purpose::STANDARD.encode(&f32_wav);
        let resampled = decode_audio_wav_pcm16k(&f32_b64)?;
        assert_eq!(resampled.len(), 4);
        assert!((resampled[0] - 0.0).abs() < 1e-6);
        assert!((resampled[1] - 0.5).abs() < 1e-6);
        assert!((resampled[2] - 1.0).abs() < 1e-6);
        assert!((resampled[3] - 1.0).abs() < 1e-6);

        // 48 kHz -> 16 kHz downsampling preserves DC while attenuating above-Nyquist 16 kHz alias tone.
        let dc_48k = build_f32_wav(48_000, 1, &[0.5_f32; 48]);
        let dc_down = decode_audio_wav_pcm16k(&base64::engine::general_purpose::STANDARD.encode(&dc_48k))?;
        assert_eq!(dc_down.len(), 16);
        for &v in &dc_down {
            assert!((v - 0.5).abs() < 1e-4, "expected DC=0.5 preserved, got {v}");
        }
        let high_freq_48k: Vec<f32> = (0..144)
            .map(|n| (2.0 * std::f32::consts::PI * 16_000.0 * (n as f32) / 48_000.0).cos())
            .collect();
        let hf_wav = build_f32_wav(48_000, 1, &high_freq_48k);
        let hf_down = decode_audio_wav_pcm16k(&base64::engine::general_purpose::STANDARD.encode(&hf_wav))?;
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
    fn rejects_empty_remote_non_audio_and_malformed_wav_inputs() {
        let empty_data_wav = build_pcm16_wav(16_000, 1, &[]);
        let empty_data_b64 = base64::engine::general_purpose::STANDARD.encode(&empty_data_wav);
        let mut truncated_wav = build_pcm16_wav(16_000, 1, &[100, 200, 300]);
        truncated_wav.truncate(truncated_wav.len() - 3);
        let truncated_b64 = base64::engine::general_purpose::STANDARD.encode(&truncated_wav);
        let bad_magic_b64 = base64::engine::general_purpose::STANDARD.encode(b"NOT_A_RIFF_WAV");
        let nan_f32_b64 = base64::engine::general_purpose::STANDARD
            .encode(build_f32_wav(16_000, 1, &[f32::NAN]));

        let invalid_inputs = [
            "",
            "   ",
            "http://example.com/audio.wav",
            "https://cdn.example.com/audio.wav",
            "data:audio/wav,raw-non-base64",
            "data:audio/wav;base64,@@@###",
            "data:image/png;base64,AAAA",
            &empty_data_b64,
            &truncated_b64,
            &bad_magic_b64,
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
    }
}
