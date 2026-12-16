//! Row dequantization kernels for all 25 native GGML block formats.

use crate::HalError;

use super::iq_tables::{
    IQ1S_DELTA, IQ1S_GRID_GPU, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KSIGNS_IQ2XS, KVALUES_IQ4NL, KVALUES_MXFP4,
};
use super::{
    GgmlQuantKind, bf16_bits_to_f32, decode_iq1m_header, decode_iq1m_sub, decode_iq4xs_sub_scale,
    decode_q3k_scales, decode_q5_pair, decode_q6k_quad, decode_qk_chunk_scales, e8m0_to_fp32_half,
    iq1s_grid_elem, iq2_signed_val, iq3_signed_val, read_f16_le, tq1_trit,
};

fn dequant_lut4_block(d: f32, qs: &[u8], lut: &[i8; 16], dst: &mut [f32]) {
    for j in 0..16 {
        let byte = qs[j];
        dst[j] = d * f32::from(lut[usize::from(byte & 0x0F)]);
        dst[j + 16] = d * f32::from(lut[usize::from(byte >> 4)]);
    }
}

fn dequant_q2k_block(blk: &[u8], dst: &mut [f32]) {
    let scales = &blk[0..16];
    let qs = &blk[16..80];
    let d = read_f16_le(blk, 80);
    let dmin = read_f16_le(blk, 82);
    let mut out_idx = 0usize;
    let mut is = 0usize;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        let mut shift = 0u32;
        for _ in 0..4 {
            for half_off in [0usize, 16] {
                let sc = scales[is];
                is += 1;
                let dl = d * f32::from(sc & 0x0F);
                let ml = dmin * f32::from(sc >> 4);
                for l in 0..16 {
                    dst[out_idx] = dl * f32::from((q[half_off + l] >> shift) & 3) - ml;
                    out_idx += 1;
                }
            }
            shift += 2;
        }
    }
}

fn dequant_q3k_block(blk: &[u8], dst: &mut [f32]) {
    let hm = &blk[0..32];
    let qs = &blk[32..96];
    let sc = decode_q3k_scales(blk);
    let d_all = read_f16_le(blk, 108);
    let mut out_idx = 0usize;
    let mut is = 0usize;
    let mut m = 1u8;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        let mut shift = 0u32;
        for _ in 0..4 {
            for half_off in [0usize, 16] {
                let dl = d_all * (f32::from(sc[is]) - 32.0);
                is += 1;
                for l in 0..16 {
                    let qv = i32::from((q[half_off + l] >> shift) & 3)
                        - if (hm[half_off + l] & m) != 0 { 0 } else { 4 };
                    dst[out_idx] = dl * (qv as f32);
                    out_idx += 1;
                }
            }
            shift += 2;
            m = m.rotate_left(1);
        }
    }
}

fn dequant_q4k_block(blk: &[u8], dst: &mut [f32]) {
    let d = read_f16_le(blk, 0);
    let dmin = read_f16_le(blk, 2);
    let mut sc = [0u8; 12];
    sc.copy_from_slice(&blk[4..16]);
    let qs = &blk[16..144];
    for chunk in 0..4 {
        let (d1, min1, d2, min2) = decode_qk_chunk_scales(d, dmin, chunk, &sc);
        let q_slice = &qs[chunk * 32..(chunk + 1) * 32];
        let base = chunk * 64;
        for l in 0..32 {
            dst[base + l] = d1 * f32::from(q_slice[l] & 0x0F) - min1;
            dst[base + 32 + l] = d2 * f32::from(q_slice[l] >> 4) - min2;
        }
    }
}

fn dequant_q5k_block(blk: &[u8], dst: &mut [f32]) {
    let d = read_f16_le(blk, 0);
    let dmin = read_f16_le(blk, 2);
    let mut sc = [0u8; 12];
    sc.copy_from_slice(&blk[4..16]);
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let mut u1 = 1u8;
    let mut u2 = 2u8;
    for chunk in 0..4 {
        let (d1, min1, d2, min2) = decode_qk_chunk_scales(d, dmin, chunk, &sc);
        let ql = &qs[chunk * 32..(chunk + 1) * 32];
        let base = chunk * 64;
        for l in 0..32 {
            let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
            let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
            dst[base + l] = d1 * f32::from((ql[l] & 0x0F) + hi1) - min1;
            dst[base + 32 + l] = d2 * f32::from((ql[l] >> 4) + hi2) - min2;
        }
        u1 = u1.rotate_left(2);
        u2 = u2.rotate_left(2);
    }
}

fn dequant_q6k_block(blk: &[u8], dst: &mut [f32]) {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    let d = read_f16_le(blk, 208);
    for half in 0..2 {
        let ql_h = &ql[half * 64..(half + 1) * 64];
        let qh_h = &qh[half * 32..(half + 1) * 32];
        let sc_h = &sc[half * 8..(half + 1) * 8];
        let base = half * 128;
        for l in 0..32 {
            let is = l / 16;
            let [q1, q2, q3, q4] = decode_q6k_quad(ql_h, qh_h[l], l);
            dst[base + l] = d * f32::from(sc_h[is] as i8) * f32::from(q1);
            dst[base + l + 32] = d * f32::from(sc_h[is + 2] as i8) * f32::from(q2);
            dst[base + l + 64] = d * f32::from(sc_h[is + 4] as i8) * f32::from(q3);
            dst[base + l + 96] = d * f32::from(sc_h[is + 6] as i8) * f32::from(q4);
        }
    }
}

fn dequant_iq2_sub8(dl: f32, grid_u64: u64, signs: u8, dst: &mut [f32]) {
    for (j, slot) in dst[..8].iter_mut().enumerate() {
        *slot = dl * iq2_signed_val(grid_u64, signs, j);
    }
}

fn dequant_iq3_sub8(db: f32, grid1: u32, grid2: u32, signs: u8, dst: &mut [f32]) {
    for j in 0..4 {
        dst[j] = db * iq3_signed_val(grid1, signs, j, j);
        dst[j + 4] = db * iq3_signed_val(grid2, signs, j, j + 4);
    }
}

fn dequant_iq1_sub8(dl: f32, delta: f32, grid_u32: u32, dst: &mut [f32]) {
    for (j, slot) in dst[..8].iter_mut().enumerate() {
        *slot = dl * (iq1s_grid_elem(grid_u32, j) + delta);
    }
}

fn dequant_iq2xxs_block(blk: &[u8], dst: &mut [f32]) {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..66];
    for ib32 in 0..8 {
        let c = &qs[ib32 * 8..(ib32 + 1) * 8];
        let aux32_1 = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        let db = d * (0.5 + ((aux32_1 >> 28) as f32)) * 0.25;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[usize::from(c[l])];
            let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
            let off = ib32 * 32 + l * 8;
            dequant_iq2_sub8(db, grid, signs, &mut dst[off..off + 8]);
        }
    }
}

fn dequant_iq2xs_block(blk: &[u8], dst: &mut [f32]) {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..66];
    let scales = &blk[66..74];
    for (ib32, &sc) in scales[..8].iter().enumerate() {
        let db = [
            d * (0.5 + f32::from(sc & 0x0F)) * 0.25,
            d * (0.5 + f32::from(sc >> 4)) * 0.25,
        ];
        for l in 0..4 {
            let q_off = (ib32 * 4 + l) * 2;
            let q = u16::from_le_bytes([qs[q_off], qs[q_off + 1]]);
            let grid = IQ2XS_GRID[usize::from(q & 511)];
            let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
            let off = ib32 * 32 + l * 8;
            dequant_iq2_sub8(db[l / 2], grid, signs, &mut dst[off..off + 8]);
        }
    }
}

fn dequant_iq2s_block(blk: &[u8], dst: &mut [f32]) {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..34];
    let signs = &blk[34..66];
    let qh = &blk[66..74];
    let scales = &blk[74..82];
    for (ib32, &sc) in scales[..8].iter().enumerate() {
        let db = [
            d * (0.5 + f32::from(sc & 0x0F)) * 0.25,
            d * (0.5 + f32::from(sc >> 4)) * 0.25,
        ];
        let qh_b = usize::from(qh[ib32]);
        for l in 0..4 {
            let grid_idx = usize::from(qs[ib32 * 4 + l]) | ((qh_b << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[grid_idx];
            let off = ib32 * 32 + l * 8;
            dequant_iq2_sub8(db[l / 2], grid, signs[ib32 * 4 + l], &mut dst[off..off + 8]);
        }
    }
}

fn dequant_iq3xxs_block(blk: &[u8], dst: &mut [f32]) {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..66];
    let scales_and_signs = &blk[66..98];
    for ib32 in 0..8 {
        let s_off = 4 * ib32;
        let aux32 = u32::from_le_bytes([
            scales_and_signs[s_off],
            scales_and_signs[s_off + 1],
            scales_and_signs[s_off + 2],
            scales_and_signs[s_off + 3],
        ]);
        let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
        for l in 0..4 {
            let s_byte = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let grid1 = IQ3XXS_GRID[usize::from(qs[ib32 * 8 + 2 * l])];
            let grid2 = IQ3XXS_GRID[usize::from(qs[ib32 * 8 + 2 * l + 1])];
            let off = ib32 * 32 + l * 8;
            dequant_iq3_sub8(db, grid1, grid2, s_byte, &mut dst[off..off + 8]);
        }
    }
}

fn dequant_iq3s_block(blk: &[u8], dst: &mut [f32]) {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..66];
    let qh = &blk[66..74];
    let signs = &blk[74..106];
    let scales = &blk[106..110];
    for (ib_pair, &sc) in scales[..4].iter().enumerate() {
        let dbs = [
            d * (1 + 2 * i32::from(sc & 0x0F)) as f32,
            d * (1 + 2 * i32::from(sc >> 4)) as f32,
        ];
        for (half, &db) in dbs.iter().enumerate() {
            let ib32 = ib_pair * 2 + half;
            let qh_b = usize::from(qh[ib32]);
            for l in 0..4 {
                let idx1 = usize::from(qs[ib32 * 8 + 2 * l]) | ((qh_b << (8 - 2 * l)) & 256);
                let idx2 = usize::from(qs[ib32 * 8 + 2 * l + 1]) | ((qh_b << (7 - 2 * l)) & 256);
                let off = ib32 * 32 + l * 8;
                dequant_iq3_sub8(
                    db,
                    IQ3S_GRID[idx1],
                    IQ3S_GRID[idx2],
                    signs[ib32 * 4 + l],
                    &mut dst[off..off + 8],
                );
            }
        }
    }
}

fn dequant_iq1s_block(blk: &[u8], dst: &mut [f32]) {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..34];
    let qh = &blk[34..50];
    for ib in 0..8 {
        let qh_ib = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
        let dl = d * (2 * i32::from((qh_ib >> 12) & 7) + 1) as f32;
        let delta = if (qh_ib & 0x8000) != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        for l in 0..4 {
            let idx = usize::from(qs[4 * ib + l]) | ((usize::from(qh_ib >> (3 * l)) & 7) << 8);
            let off = ib * 32 + l * 8;
            dequant_iq1_sub8(dl, delta, IQ1S_GRID_GPU[idx], &mut dst[off..off + 8]);
        }
    }
}

fn dequant_iq1m_block(blk: &[u8], dst: &mut [f32]) {
    let (d, sc) = decode_iq1m_header(blk);
    let qs = &blk[0..32];
    let qh = &blk[32..48];
    for ib in 0..8 {
        let (dl1, dl2, idx, delta) = decode_iq1m_sub(
            d,
            &sc,
            &qs[4 * ib..4 * ib + 4],
            &qh[2 * ib..2 * ib + 2],
            ib,
        );
        for l in 0..4 {
            let dl = if l < 2 { dl1 } else { dl2 };
            let off = ib * 32 + l * 8;
            dequant_iq1_sub8(dl, delta[l], IQ1S_GRID_GPU[idx[l]], &mut dst[off..off + 8]);
        }
    }
}

fn dequant_iq4xs_block(blk: &[u8], dst: &mut [f32]) {
    let d = read_f16_le(blk, 0);
    let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
    let scales_l = &blk[4..8];
    let qs = &blk[8..136];
    for ib in 0..8 {
        let dl = decode_iq4xs_sub_scale(d, scales_h, scales_l, ib);
        dequant_lut4_block(
            dl,
            &qs[ib * 16..(ib + 1) * 16],
            &KVALUES_IQ4NL,
            &mut dst[ib * 32..(ib + 1) * 32],
        );
    }
}

fn dequant_tq10_block(blk: &[u8], dst: &mut [f32]) {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let d = read_f16_le(blk, 52);
    let mut out_idx = 0usize;
    for (range, n_trits) in [(0usize..32, 5usize), (32..48, 5), (48..52, 4)] {
        for &p in &POW3[..n_trits] {
            for &byte in &blk[range.clone()] {
                dst[out_idx] = tq1_trit(byte, p) * d;
                out_idx += 1;
            }
        }
    }
}

fn dequant_tq20_block(blk: &[u8], dst: &mut [f32]) {
    let qs = &blk[0..64];
    let d = read_f16_le(blk, 64);
    let mut out_idx = 0usize;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        for l in 0..4 {
            let shift = l * 2;
            for &byte in q {
                let qv = i32::from((byte >> shift) & 3) - 1;
                dst[out_idx] = (qv as f32) * d;
                out_idx += 1;
            }
        }
    }
}

/// Dequantizes a single row of raw GGML blocks into `out` (`out.len() == in_dim`).
pub fn dequant_ggml_row(
    kind: GgmlQuantKind,
    in_dim: usize,
    row_bytes: &[u8],
    out: &mut [f32],
) -> Result<(), HalError> {
    let rb = kind.row_bytes(in_dim)?;
    if row_bytes.len() < rb || out.len() < in_dim {
        return Err(HalError::InvalidArgument(
            "dequant_ggml_row buffer too small".to_owned(),
        ));
    }
    match kind {
        GgmlQuantKind::F32 => {
            for (i, slot) in out.iter_mut().enumerate().take(in_dim) {
                let off = i * 4;
                *slot = f32::from_le_bytes([
                    row_bytes[off],
                    row_bytes[off + 1],
                    row_bytes[off + 2],
                    row_bytes[off + 3],
                ]);
            }
        }
        GgmlQuantKind::F16 => {
            for (i, slot) in out.iter_mut().enumerate().take(in_dim) {
                *slot = read_f16_le(row_bytes, i * 2);
            }
        }
        GgmlQuantKind::Bf16 => {
            for (i, slot) in out.iter_mut().enumerate().take(in_dim) {
                let bits = u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]);
                *slot = bf16_bits_to_f32(bits);
            }
        }
        GgmlQuantKind::Q40 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                let d = read_f16_le(blk, 0);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[2 + j];
                    dst[j] = (f32::from(byte & 0x0F) - 8.0) * d;
                    dst[j + 16] = (f32::from(byte >> 4) - 8.0) * d;
                }
            }
        }
        GgmlQuantKind::Q41 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes[b * 20..(b + 1) * 20];
                let d = read_f16_le(blk, 0);
                let m = read_f16_le(blk, 2);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = blk[4 + j];
                    dst[j] = f32::from(byte & 0x0F) * d + m;
                    dst[j + 16] = f32::from(byte >> 4) * d + m;
                }
            }
        }
        GgmlQuantKind::Q50 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes[b * 22..(b + 1) * 22];
                let d = read_f16_le(blk, 0);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let (q0, q1) = decode_q5_pair(blk[6 + j], qh, j);
                    dst[j] = ((q0 as i32 - 16) as f32) * d;
                    dst[j + 16] = ((q1 as i32 - 16) as f32) * d;
                }
            }
        }
        GgmlQuantKind::Q51 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes[b * 24..(b + 1) * 24];
                let d = read_f16_le(blk, 0);
                let m = read_f16_le(blk, 2);
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let (q0, q1) = decode_q5_pair(blk[8 + j], qh, j);
                    dst[j] = (q0 as f32) * d + m;
                    dst[j + 16] = (q1 as f32) * d + m;
                }
            }
        }
        GgmlQuantKind::Q80 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes[b * 34..(b + 1) * 34];
                let d = read_f16_le(blk, 0);
                let dst = &mut out[b * 32..(b + 1) * 32];
                for j in 0..32 {
                    dst[j] = f32::from(blk[2 + j] as i8) * d;
                }
            }
        }
        GgmlQuantKind::Q2K => dequant_256_blocks(row_bytes, out, 84, dequant_q2k_block),
        GgmlQuantKind::Q3K => dequant_256_blocks(row_bytes, out, 110, dequant_q3k_block),
        GgmlQuantKind::Q4K => dequant_256_blocks(row_bytes, out, 144, dequant_q4k_block),
        GgmlQuantKind::Q5K => dequant_256_blocks(row_bytes, out, 176, dequant_q5k_block),
        GgmlQuantKind::Q6K => dequant_256_blocks(row_bytes, out, 210, dequant_q6k_block),
        GgmlQuantKind::Iq2Xxs => dequant_256_blocks(row_bytes, out, 66, dequant_iq2xxs_block),
        GgmlQuantKind::Iq2Xs => dequant_256_blocks(row_bytes, out, 74, dequant_iq2xs_block),
        GgmlQuantKind::Iq3Xxs => dequant_256_blocks(row_bytes, out, 98, dequant_iq3xxs_block),
        GgmlQuantKind::Iq1S => dequant_256_blocks(row_bytes, out, 50, dequant_iq1s_block),
        GgmlQuantKind::Iq4Nl => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                dequant_lut4_block(
                    read_f16_le(blk, 0),
                    &blk[2..18],
                    &KVALUES_IQ4NL,
                    &mut out[b * 32..(b + 1) * 32],
                );
            }
        }
        GgmlQuantKind::Iq3S => dequant_256_blocks(row_bytes, out, 110, dequant_iq3s_block),
        GgmlQuantKind::Iq2S => dequant_256_blocks(row_bytes, out, 82, dequant_iq2s_block),
        GgmlQuantKind::Iq4Xs => dequant_256_blocks(row_bytes, out, 136, dequant_iq4xs_block),
        GgmlQuantKind::Iq1M => dequant_256_blocks(row_bytes, out, 56, dequant_iq1m_block),
        GgmlQuantKind::Tq10 => dequant_256_blocks(row_bytes, out, 54, dequant_tq10_block),
        GgmlQuantKind::Tq20 => dequant_256_blocks(row_bytes, out, 66, dequant_tq20_block),
        GgmlQuantKind::Mxfp4 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes[b * 17..(b + 1) * 17];
                dequant_lut4_block(
                    e8m0_to_fp32_half(blk[0]),
                    &blk[1..17],
                    &KVALUES_MXFP4,
                    &mut out[b * 32..(b + 1) * 32],
                );
            }
        }
    }
    Ok(())
}

#[inline]
fn dequant_256_blocks(
    row_bytes: &[u8],
    out: &mut [f32],
    blk_bytes: usize,
    f: fn(&[u8], &mut [f32]),
) {
    let nb = out.len() / 256;
    for b in 0..nb {
        f(
            &row_bytes[b * blk_bytes..(b + 1) * blk_bytes],
            &mut out[b * 256..(b + 1) * 256],
        );
    }
}
