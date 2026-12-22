//! Native low-bit Safetensors linear execution (`FP8 E4M3`, `NVFP4 E2M1`, `MXFP4 E2M1`)
//! with GPU resident GEMV dispatch and Rayon/BLAS CPU fallback.

use prism_hal::{GemmShape, HalDevice, HalResidentBuffer, W8GemvShape};
use rayon::prelude::*;

use crate::error::InferError;
use crate::loader::safetensors::{e2m1_to_f32, fp8_e4m3_to_f32};

const RAYON_ROW_CHUNK: usize = 32;
const BATCH_DEQUANT_BLOCK_ROWS: usize = 512;

#[inline]
fn decode_fp8_finite(bits: u8) -> f32 {
    let v = fp8_e4m3_to_f32(bits);
    if v.is_nan() { 0.0 } else { v }
}

pub(super) struct NativeQuantMat<'a> {
    pub(super) out_dim: usize,
    pub(super) in_dim: usize,
    pub(super) group_size: usize,
    pub(super) weights: &'a [u8],
    pub(super) scales: &'a [f32],
    pub(super) resident_w: Option<&'a HalResidentBuffer>,
    pub(super) resident_s: Option<&'a HalResidentBuffer>,
}

pub(super) fn fp8_row_dot(w_row: &[u8], s_row: &[f32], x: &[f32], in_dim: usize, group_size: usize) -> f32 {
    let mut acc = 0.0f32;
    for (g, &scale) in s_row.iter().enumerate() {
        let start = g * group_size;
        let end = (start + group_size).min(in_dim);
        let mut dot = 0.0f32;
        for j in start..end {
            dot += decode_fp8_finite(w_row[j]) * x[j];
        }
        acc += dot * scale;
    }
    acc
}

pub(super) fn nvfp4_row_dot(w_row: &[u8], s_row: &[f32], x: &[f32], in_dim: usize, group_size: usize) -> f32 {
    let mut acc = 0.0f32;
    for (g, &scale) in s_row.iter().enumerate() {
        let start = g * group_size;
        let end = (start + group_size).min(in_dim);
        let mut dot = 0.0f32;
        for j in start..end {
            let byte = w_row[j >> 1];
            let nibble = if (j & 1) == 0 { byte & 0x0F } else { byte >> 4 };
            dot += e2m1_to_f32(nibble) * x[j];
        }
        acc += dot * scale;
    }
    acc
}

pub(super) fn forward_vec_fp8(
    device: &HalDevice,
    mat: NativeQuantMat<'_>,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), InferError> {
    let NativeQuantMat {
        out_dim,
        in_dim,
        group_size,
        weights,
        scales,
        resident_w,
        resident_s,
    } = mat;
    if let (Some(rw), Some(rs)) = (resident_w, resident_s) {
        return Ok(device.gemv_fp8_resident(
            W8GemvShape {
                out_dim,
                in_dim,
                group_size,
            },
            x,
            rw,
            rs,
            y,
        )?);
    }
    let groups_per_row = in_dim.div_ceil(group_size);
    if out_dim >= RAYON_ROW_CHUNK * 2 {
        y[..out_dim]
            .par_chunks_mut(RAYON_ROW_CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, y_chunk)| {
                let row_start = chunk_idx * RAYON_ROW_CHUNK;
                for (r_off, dst) in y_chunk.iter_mut().enumerate() {
                    let r = row_start + r_off;
                    let w_row = &weights[r * in_dim..(r + 1) * in_dim];
                    let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
                    *dst = fp8_row_dot(w_row, s_row, x, in_dim, group_size);
                }
            });
    } else {
        for (r, dst) in y[..out_dim].iter_mut().enumerate() {
            let w_row = &weights[r * in_dim..(r + 1) * in_dim];
            let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
            *dst = fp8_row_dot(w_row, s_row, x, in_dim, group_size);
        }
    }
    Ok(())
}

pub(super) fn forward_vec_nvfp4(
    device: &HalDevice,
    mat: NativeQuantMat<'_>,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), InferError> {
    let NativeQuantMat {
        out_dim,
        in_dim,
        group_size,
        weights,
        scales,
        resident_w,
        resident_s,
    } = mat;
    if let (Some(rw), Some(rs)) = (resident_w, resident_s) {
        return Ok(device.gemv_nvfp4_resident(
            W8GemvShape {
                out_dim,
                in_dim,
                group_size,
            },
            x,
            rw,
            rs,
            y,
        )?);
    }
    let packed_row = in_dim.div_ceil(2);
    let groups_per_row = in_dim.div_ceil(group_size);
    if out_dim >= RAYON_ROW_CHUNK * 2 {
        y[..out_dim]
            .par_chunks_mut(RAYON_ROW_CHUNK)
            .enumerate()
            .for_each(|(chunk_idx, y_chunk)| {
                let row_start = chunk_idx * RAYON_ROW_CHUNK;
                for (r_off, dst) in y_chunk.iter_mut().enumerate() {
                    let r = row_start + r_off;
                    let w_row = &weights[r * packed_row..(r + 1) * packed_row];
                    let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
                    *dst = nvfp4_row_dot(w_row, s_row, x, in_dim, group_size);
                }
            });
    } else {
        for (r, dst) in y[..out_dim].iter_mut().enumerate() {
            let w_row = &weights[r * packed_row..(r + 1) * packed_row];
            let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
            *dst = nvfp4_row_dot(w_row, s_row, x, in_dim, group_size);
        }
    }
    Ok(())
}

pub(super) struct NativeBatchArgs<'a> {
    pub(super) seq_len: usize,
    pub(super) is_nvfp4: bool,
    pub(super) bias: Option<&'a [f32]>,
}

fn dequant_native_row(
    w_row: &[u8],
    s_row: &[f32],
    in_dim: usize,
    group_size: usize,
    is_nvfp4: bool,
    dst_row: &mut [f32],
) {
    for (g, &scale) in s_row.iter().enumerate() {
        let start = g * group_size;
        let end = (start + group_size).min(in_dim);
        if is_nvfp4 {
            for (j, slot) in dst_row.iter_mut().enumerate().take(end).skip(start) {
                let byte = w_row[j >> 1];
                let nib = if (j & 1) == 0 { byte & 0x0F } else { byte >> 4 };
                *slot = e2m1_to_f32(nib) * scale;
            }
        } else {
            for (j, slot) in dst_row.iter_mut().enumerate().take(end).skip(start) {
                *slot = decode_fp8_finite(w_row[j]) * scale;
            }
        }
    }
}

pub(super) fn dequant_native_quant_matrix(
    mat: NativeQuantMat<'_>,
    is_nvfp4: bool,
) -> Result<Vec<f32>, InferError> {
    let NativeQuantMat {
        out_dim,
        in_dim,
        group_size,
        weights,
        scales,
        ..
    } = mat;
    if group_size == 0 {
        return Err(InferError::InvalidArtifact(
            "native quant matrix group_size must be > 0".to_owned(),
        ));
    }
    let groups_per_row = in_dim.div_ceil(group_size);
    let row_bytes = if is_nvfp4 { in_dim.div_ceil(2) } else { in_dim };
    let need_w = out_dim.saturating_mul(row_bytes);
    let need_s = out_dim.saturating_mul(groups_per_row);
    if weights.len() < need_w || scales.len() < need_s {
        return Err(InferError::InvalidArtifact(
            "native quant matrix buffer smaller than declared shape".to_owned(),
        ));
    }
    let mut out = vec![0.0f32; out_dim.saturating_mul(in_dim)];
    for r in 0..out_dim {
        let w_row = &weights[r * row_bytes..(r + 1) * row_bytes];
        let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
        let dst_row = &mut out[r * in_dim..(r + 1) * in_dim];
        dequant_native_row(w_row, s_row, in_dim, group_size, is_nvfp4, dst_row);
    }
    Ok(out)
}

pub(super) fn forward_batch_dequant_gemm(
    device: &HalDevice,
    mat: NativeQuantMat<'_>,
    args: NativeBatchArgs<'_>,
    x: &[f32],
    y: &mut [f32],
) -> Result<(), InferError> {
    let NativeQuantMat {
        out_dim,
        in_dim,
        group_size,
        weights,
        scales,
        ..
    } = mat;
    let NativeBatchArgs {
        seq_len,
        is_nvfp4,
        bias,
    } = args;
    let groups_per_row = in_dim.div_ceil(group_size);
    let row_bytes = if is_nvfp4 { in_dim.div_ceil(2) } else { in_dim };
    let block_rows = out_dim.min(BATCH_DEQUANT_BLOCK_ROWS);
    let mut w_tile = vec![0.0f32; block_rows * in_dim];
    let mut y_tile = vec![0.0f32; seq_len * block_rows];
    let mut row_start = 0usize;
    while row_start < out_dim {
        let rows = (out_dim - row_start).min(block_rows);
        let tile_slice = &mut w_tile[..rows * in_dim];
        tile_slice
            .par_chunks_mut(in_dim)
            .enumerate()
            .for_each(|(r_off, dst_row)| {
                let r = row_start + r_off;
                let w_row = &weights[r * row_bytes..(r + 1) * row_bytes];
                let s_row = &scales[r * groups_per_row..(r + 1) * groups_per_row];
                dequant_native_row(w_row, s_row, in_dim, group_size, is_nvfp4, dst_row);
            });

        device.gemm_f32(
            GemmShape {
                m: seq_len,
                n: rows,
                k: in_dim,
                trans_b: true,
            },
            x,
            tile_slice,
            &mut y_tile[..seq_len * rows],
        )?;

        for s in 0..seq_len {
            let dst = &mut y[s * out_dim + row_start..s * out_dim + row_start + rows];
            let src = &y_tile[s * rows..(s + 1) * rows];
            dst.copy_from_slice(src);
            if let Some(b) = bias {
                for (yv, &bv) in dst.iter_mut().zip(b[row_start..row_start + rows].iter()) {
                    *yv += bv;
                }
            }
        }
        row_start += rows;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs::File;
    use std::io::Write;

    use prism_hal::{GgmlQuantKind, HalDevice};
    use prism_protocol::AccelBackend;

    use crate::loader::gguf::GgmlRawView;
    use crate::loader::safetensors::SafeTensorsStore;
    use crate::runtime::linear::{LinearLayer, LinearStorage};

    fn make_nonzero_ggml_blocks(
        kind: GgmlQuantKind,
        out_dim: usize,
        in_dim: usize,
        seed: usize,
    ) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
        let rb = kind.row_bytes(in_dim)?;
        let mut raw = vec![0u8; out_dim * rb];
        for (idx, byte) in raw.iter_mut().enumerate() {
            *byte = (((idx.wrapping_mul(37) + seed * 13 + 7) & 0xFF) as u8).max(1);
        }
        if kind == GgmlQuantKind::F32 {
            for (slot, chunk) in raw.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let val = (((slot % 17) as f32) - 8.0) * 0.125 + 0.0625;
                *chunk = val.to_le_bytes();
            }
            return Ok(raw);
        }
        if kind == GgmlQuantKind::F16 {
            for (slot, chunk) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let sign = if slot % 3 == 0 { 0x8000u16 } else { 0u16 };
                let bits = sign | (0x3400 + ((slot * 17) as u16 & 0x07FF));
                *chunk = bits.to_le_bytes();
            }
            return Ok(raw);
        }
        if kind == GgmlQuantKind::Bf16 {
            for (slot, chunk) in raw.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let val = (((slot % 19) as f32) - 9.0) * 0.25 + 0.125;
                let top = (val.to_bits() >> 16) as u16;
                *chunk = top.to_le_bytes();
            }
            return Ok(raw);
        }
        let be = kind.block_elems();
        let bb = kind.block_bytes();
        let nb = in_dim / be;
        let scales_f16: [[u8; 2]; 3] = [
            [0x00, 0x38], // +0.5
            [0x00, 0xB8], // -0.5
            [0x00, 0x34], // +0.25
        ];
        for row in 0..out_dim {
            for b in 0..nb {
                let blk = &mut raw[row * rb + b * bb..row * rb + (b + 1) * bb];
                let sc_pair = scales_f16[(row + b + seed) % scales_f16.len()];
                match kind {
                    GgmlQuantKind::Mxfp4 => blk[0] = 126 + ((row + b) % 3) as u8,
                    GgmlQuantKind::Q3K => {
                        blk[108] = sc_pair[0];
                        blk[109] = sc_pair[1];
                    }
                    GgmlQuantKind::Q51 | GgmlQuantKind::Q4K | GgmlQuantKind::Q5K => {
                        blk[0] = sc_pair[0];
                        blk[1] = sc_pair[1];
                        blk[2] = 0x00;
                        blk[3] = if (row + b) % 2 == 0 { 0x34 } else { 0xB4 };
                    }
                    GgmlQuantKind::Q6K => {
                        blk[208] = sc_pair[0];
                        blk[209] = sc_pair[1];
                    }
                    _ => {
                        blk[0] = sc_pair[0];
                        blk[1] = sc_pair[1];
                    }
                }
            }
        }
        Ok(raw)
    }

    #[test]
    fn native_fp8_nvfp4_mxfp4_linear_forward_vec_and_batch_match_f32()
    -> Result<(), Box<dyn std::error::Error>> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("mixed.safetensors");
        // q: [2, 32] F8_E4M3 (0x38 = 1.0, 0x40 = 2.0), q.weight_scale_inv [2, 1] F8_E8M0 [128, 126] (2.0, 0.5)
        // k: [2, 16] U8 -> logical [2, 32] NVFP4 (byte 0x31: low=0.5, high=1.5), k.weight_scale [2, 2] F32 [2.0, 0.5, 1.0, 3.0]
        let header = r#"{
            "q.weight":{"dtype":"F8_E4M3","shape":[2,32],"data_offsets":[0,64]},
            "q.weight_scale_inv":{"dtype":"F8_E8M0","shape":[2,1],"data_offsets":[64,66]},
            "k.weight":{"dtype":"U8","shape":[2,16],"data_offsets":[66,98]},
            "k.weight_scale":{"dtype":"F32","shape":[2,2],"data_offsets":[98,114]}
        }"#;
        let mut f = File::create(&path)?;
        f.write_all(&(header.len() as u64).to_le_bytes())?;
        f.write_all(header.as_bytes())?;
        f.write_all(&[0x38u8; 32])?;
        f.write_all(&[0x40u8; 32])?;
        f.write_all(&[128u8, 126u8])?;
        f.write_all(&[0x31u8; 32])?;
        for s in [2.0f32, 0.5, 1.0, 3.0] {
            f.write_all(&s.to_le_bytes())?;
        }
        drop(f);

        let store = SafeTensorsStore::open_file(&path)?;
        let dev = HalDevice::initialize(AccelBackend::Cpu, None)?;

        let q_view = store
            .native_quant_2d_view("q.weight")?
            .ok_or("missing q.weight view")?;
        let q_lin = LinearLayer::from_native_quant_view(&dev, q_view, Some(vec![0.25, -0.5]));
        assert!(matches!(q_lin.storage, LinearStorage::Fp8 { ref mat, .. } if mat.ue8m0));

        let k_view = store
            .native_quant_2d_view("k.weight")?
            .ok_or("missing k.weight view")?;
        let k_lin = LinearLayer::from_native_quant_view(&dev, k_view, None);
        assert!(matches!(k_lin.storage, LinearStorage::Nvfp4 { .. }));

        let x: Vec<f32> = (0..32).map(|i| (i as f32) * 0.1).collect();
        let mut y_q = [0.0f32; 2];
        q_lin.forward_vec(&dev, &x, &mut y_q)?;
        let sum_x: f32 = x.iter().sum();
        assert!((y_q[0] - (sum_x * 1.0 * 2.0 + 0.25)).abs() < 1e-4);
        assert!((y_q[1] - (sum_x * 2.0 * 0.5 - 0.5)).abs() < 1e-4);

        let mut x_batch = Vec::with_capacity(32 * 4);
        for s in 0..4 {
            let mult = (s + 1) as f32;
            x_batch.extend(x.iter().map(|&v| v * mult));
        }
        let mut y_batch = [0.0f32; 8];
        q_lin.forward_batch_with_crossover(&dev, 4, 2, &x_batch, &mut y_batch)?;
        for s in 0..4 {
            let mult = (s + 1) as f32;
            assert!((y_batch[s * 2] - (sum_x * mult * 2.0 + 0.25)).abs() < 1e-3);
            assert!((y_batch[s * 2 + 1] - (sum_x * mult * 1.0 - 0.5)).abs() < 1e-3);
        }

        let mut y_k = [0.0f32; 2];
        k_lin.forward_vec(&dev, &x, &mut y_k)?;
        let exp_k0 = x[..16]
            .iter()
            .enumerate()
            .map(|(i, &v)| v * if i % 2 == 0 { 0.5 } else { 1.5 } * 2.0)
            .sum::<f32>()
            + x[16..]
                .iter()
                .enumerate()
                .map(|(i, &v)| v * if i % 2 == 0 { 0.5 } else { 1.5 } * 0.5)
                .sum::<f32>();
        assert!((y_k[0] - exp_k0).abs() < 1e-4);

        // Verify all 14 GgmlQuantKind variants execute cleanly via LinearStorage::GgmlQuant.
        let all_kinds = [
            GgmlQuantKind::F32,
            GgmlQuantKind::F16,
            GgmlQuantKind::Bf16,
            GgmlQuantKind::Q40,
            GgmlQuantKind::Q50,
            GgmlQuantKind::Q51,
            GgmlQuantKind::Q80,
            GgmlQuantKind::Q3K,
            GgmlQuantKind::Q4K,
            GgmlQuantKind::Q5K,
            GgmlQuantKind::Q6K,
            GgmlQuantKind::Iq4Nl,
            GgmlQuantKind::Iq4Xs,
            GgmlQuantKind::Mxfp4,
        ];
        for (idx, kind) in all_kinds.into_iter().enumerate() {
            let in_dim = 256usize;
            let out_dim = 2usize;
            let rb = kind.row_bytes(in_dim)?;
            let raw = make_nonzero_ggml_blocks(kind, out_dim, in_dim, idx + 3)?;
            assert!(raw.iter().any(|&b| b != 0), "{kind:?} test blocks must be non-zero");
            let buf_path = dir.path().join(format!("ggml_{kind:?}.bin"));
            std::fs::write(&buf_path, &raw)?;
            let mmap = std::sync::Arc::new(prism_hal::ReadOnlyMmap::open(&buf_path)?);
            let layer = LinearLayer::from_ggml_view(
                &dev,
                GgmlRawView {
                    kind,
                    out_dim,
                    in_dim,
                    mmap,
                    byte_offset: 0,
                    byte_len: out_dim * rb,
                },
                None,
            );
            let xv: Vec<f32> = (0..in_dim)
                .map(|i| (((i + idx) % 17) as f32 - 8.0) * 0.125 + 0.03125)
                .collect();
            let mut yv = vec![0.0f32; out_dim];
            layer.forward_vec(&dev, &xv, &mut yv)?;
            let mut deq = vec![0.0f32; in_dim];
            for row in 0..out_dim {
                prism_hal::dequant_ggml_row(kind, in_dim, &raw[row * rb..(row + 1) * rb], &mut deq)?;
                let expected: f32 = deq.iter().zip(&xv).map(|(w, x)| w * x).sum();
                assert!(expected.is_finite(), "{kind:?} row {row} expected non-finite");
                assert!(
                    expected.abs() > 1e-4,
                    "{kind:?} row {row} reference dot product collapsed near zero ({expected})"
                );
                let tol = 1e-3 * (1.0 + expected.abs());
                assert!(
                    (yv[row] - expected).abs() <= tol,
                    "{kind:?} row {row} forward_vec={} != dequant_dot={expected} (tol={tol})",
                    yv[row]
                );
            }
        }
        Ok(())
    }
}
