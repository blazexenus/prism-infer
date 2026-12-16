//! 128-bin HTK Log-Mel spectrogram extractor for [`super::Gemma4AudioEncoder`].

use std::f64::consts::PI;

use crate::error::InferError;
use crate::placement::config::AudioConfig;

#[derive(Debug, Clone)]
struct MelFilterRow {
    start_bin: usize,
    weights: Vec<f32>,
}

/// Precomputed Hann window and HTK triangular Mel filterbank.
#[derive(Debug, Clone)]
pub(super) struct MelFrontend {
    frame_length: usize,
    hop_length: usize,
    fft_length: usize,
    feature_size: usize,
    mel_floor: f32,
    hann_window: Vec<f32>,
    filters: Vec<MelFilterRow>,
}

impl MelFrontend {
    pub(super) fn from_config(cfg: &AudioConfig) -> Result<Self, InferError> {
        cfg.validate()?;
        let hann_window = build_hann_window(cfg.frame_length);
        let filters = build_htk_mel_filterbank(
            cfg.feature_size,
            cfg.fft_length,
            cfg.sampling_rate,
            f64::from(cfg.min_frequency),
            f64::from(cfg.max_frequency),
        );
        Ok(Self {
            frame_length: cfg.frame_length,
            hop_length: cfg.hop_length,
            fft_length: cfg.fft_length,
            feature_size: cfg.feature_size,
            mel_floor: cfg.mel_floor,
            hann_window,
            filters,
        })
    }

    /// Extracts row-major `[num_frames, feature_size]` HTK log-mel features from 16kHz mono PCM.
    pub(super) fn extract(&self, pcm: &[f32]) -> Result<(usize, Vec<f32>), InferError> {
        if pcm.is_empty() {
            return Err(InferError::InvalidRequest(
                "audio PCM buffer is empty".to_owned(),
            ));
        }
        if pcm.iter().any(|v| !v.is_finite()) {
            return Err(InferError::InvalidRequest(
                "audio PCM buffer contains NaN or Inf sample".to_owned(),
            ));
        }

        let num_frames = if pcm.len() <= self.frame_length {
            1
        } else {
            (pcm.len() - self.frame_length) / self.hop_length + 1
        };
        let fft_bins = self.fft_length / 2 + 1;
        let is_pow2 = self.fft_length.is_power_of_two();
        let bit_rev = if is_pow2 {
            build_bit_reversal(self.fft_length)
        } else {
            Vec::new()
        };

        let mut re = vec![0.0_f64; self.fft_length];
        let mut im = vec![0.0_f64; self.fft_length];
        let mut mag = vec![0.0_f32; fft_bins];
        let mut out = vec![0.0_f32; num_frames * self.feature_size];

        for t in 0..num_frames {
            let start = t * self.hop_length;
            re.fill(0.0);
            im.fill(0.0);
            let avail = pcm.len().saturating_sub(start).min(self.frame_length);
            for n in 0..avail {
                re[n] = f64::from(pcm[start + n] * self.hann_window[n]);
            }

            if is_pow2 {
                fft_radix2_inplace(&mut re, &mut im, &bit_rev);
                for k in 0..fft_bins {
                    mag[k] = (re[k] * re[k] + im[k] * im[k]).sqrt() as f32;
                }
            } else {
                real_dft_magnitudes(&re[..self.frame_length], self.fft_length, &mut mag);
            }

            let dst = &mut out[t * self.feature_size..(t + 1) * self.feature_size];
            for (m, filter) in self.filters.iter().enumerate() {
                let mut acc = 0.0_f32;
                for (offset, &w) in filter.weights.iter().enumerate() {
                    acc += w * mag[filter.start_bin + offset];
                }
                dst[m] = acc.max(self.mel_floor).ln();
            }
        }

        Ok((num_frames, out))
    }
}

fn build_hann_window(frame_length: usize) -> Vec<f32> {
    let n = frame_length as f64;
    (0..frame_length)
        .map(|i| (0.5 * (1.0 - (2.0 * PI * (i as f64) / n).cos())) as f32)
        .collect()
}

#[inline]
fn hz_to_mel_htk(hz: f64) -> f64 {
    2595.0 * (1.0 + hz / 700.0).log10()
}

#[inline]
fn mel_to_hz_htk(mel: f64) -> f64 {
    700.0 * (10.0_f64.powf(mel / 2595.0) - 1.0)
}

fn build_htk_mel_filterbank(
    num_mels: usize,
    fft_length: usize,
    sampling_rate: usize,
    min_freq: f64,
    max_freq: f64,
) -> Vec<MelFilterRow> {
    let fft_bins = fft_length / 2 + 1;
    let mel_min = hz_to_mel_htk(min_freq);
    let mel_max = hz_to_mel_htk(max_freq);
    let num_points = num_mels + 2;
    let hz_points: Vec<f64> = (0..num_points)
        .map(|i| {
            let frac = (i as f64) / ((num_points - 1) as f64);
            mel_to_hz_htk(mel_min + frac * (mel_max - mel_min))
        })
        .collect();

    let bin_hz: Vec<f64> = (0..fft_bins)
        .map(|k| (k as f64) * (sampling_rate as f64) / (fft_length as f64))
        .collect();

    let mut rows = Vec::with_capacity(num_mels);
    for m in 0..num_mels {
        let lower = hz_points[m];
        let center = hz_points[m + 1];
        let upper = hz_points[m + 2];
        let mut start_bin = fft_bins;
        let mut weights = Vec::new();
        for (k, &f_hz) in bin_hz.iter().enumerate() {
            if f_hz <= lower || f_hz >= upper {
                continue;
            }
            let w = if f_hz <= center {
                if center > lower {
                    (f_hz - lower) / (center - lower)
                } else {
                    0.0
                }
            } else if upper > center {
                (upper - f_hz) / (upper - center)
            } else {
                0.0
            };
            if w > 0.0 {
                if start_bin == fft_bins {
                    start_bin = k;
                }
                while start_bin + weights.len() < k {
                    weights.push(0.0);
                }
                weights.push(w as f32);
            }
        }
        if start_bin == fft_bins {
            start_bin = 0;
        }
        rows.push(MelFilterRow { start_bin, weights });
    }
    rows
}

fn build_bit_reversal(n: usize) -> Vec<usize> {
    let bits = n.trailing_zeros();
    (0..n)
        .map(|i| i.reverse_bits() >> (usize::BITS - bits))
        .collect()
}

fn fft_radix2_inplace(re: &mut [f64], im: &mut [f64], bit_rev: &[usize]) {
    let n = re.len();
    for (i, &j) in bit_rev.iter().enumerate() {
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut half = 1usize;
    while half < n {
        let step = half * 2;
        let base_angle = -PI / (half as f64);
        let (w_step_im, w_step_re) = base_angle.sin_cos();
        for start in (0..n).step_by(step) {
            let mut w_re = 1.0_f64;
            let mut w_im = 0.0_f64;
            for k in 0..half {
                let i0 = start + k;
                let i1 = i0 + half;
                let t_re = w_re * re[i1] - w_im * im[i1];
                let t_im = w_re * im[i1] + w_im * re[i1];
                re[i1] = re[i0] - t_re;
                im[i1] = im[i0] - t_im;
                re[i0] += t_re;
                im[i0] += t_im;
                let next_re = w_re * w_step_re - w_im * w_step_im;
                w_im = w_re * w_step_im + w_im * w_step_re;
                w_re = next_re;
            }
        }
        half = step;
    }
}

fn real_dft_magnitudes(frame: &[f64], fft_length: usize, mag_out: &mut [f32]) {
    let n_f = fft_length as f64;
    for (k, slot) in mag_out.iter_mut().enumerate() {
        let mut re = 0.0_f64;
        let mut im = 0.0_f64;
        let angle_step = -2.0 * PI * (k as f64) / n_f;
        for (n, &x) in frame.iter().enumerate() {
            let (s, c) = (angle_step * (n as f64)).sin_cos();
            re += x * c;
            im += x * s;
        }
        *slot = (re * re + im * im).sqrt() as f32;
    }
}
