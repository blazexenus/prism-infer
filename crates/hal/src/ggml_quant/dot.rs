//! Fused row dot-product kernels for all 25 native GGML block formats.

use super::iq_tables::{
    IQ1S_DELTA, IQ1S_GRID_GPU, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KSIGNS_IQ2XS, KVALUES_IQ4NL, KVALUES_MXFP4,
};
use super::{
    GgmlQuantKind, bf16_bits_to_f32, decode_iq1m_header, decode_iq1m_sub, decode_iq4xs_sub_scale,
    decode_q3k_scales, decode_q5_pair, decode_q6k_quad, decode_qk_chunk_scales, e8m0_to_fp32_half,
    iq1s_grid_elem, iq2_signed_val, iq3_signed_val, read_f16_le, tq1_trit,
};

fn dot_lut4_block(d: f32, qs: &[u8], lut: &[i8; 16], xb: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for j in 0..16 {
        let byte = qs[j];
        acc += f32::from(lut[usize::from(byte & 0x0F)]) * xb[j]
            + f32::from(lut[usize::from(byte >> 4)]) * xb[j + 16];
    }
    acc * d
}

fn dot_q2k_block(blk: &[u8], xb: &[f32]) -> f32 {
    let scales = &blk[0..16];
    let qs = &blk[16..80];
    let d = read_f16_le(blk, 80);
    let dmin = read_f16_le(blk, 82);
    let mut x_off = 0usize;
    let mut is = 0usize;
    let mut acc = 0.0_f32;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        let mut shift = 0u32;
        for _ in 0..4 {
            for half_off in [0usize, 16] {
                let sc = scales[is];
                is += 1;
                let dl = d * f32::from(sc & 0x0F);
                let ml = dmin * f32::from(sc >> 4);
                let mut dot_q = 0.0_f32;
                let mut sum_x = 0.0_f32;
                for l in 0..16 {
                    let xv = xb[x_off + l];
                    dot_q += f32::from((q[half_off + l] >> shift) & 3) * xv;
                    sum_x += xv;
                }
                acc += dl * dot_q - ml * sum_x;
                x_off += 16;
            }
            shift += 2;
        }
    }
    acc
}

fn dot_q3k_block(blk: &[u8], xb: &[f32]) -> f32 {
    let hm = &blk[0..32];
    let qs = &blk[32..96];
    let sc = decode_q3k_scales(blk);
    let d_all = read_f16_le(blk, 108);
    let mut x_off = 0usize;
    let mut is = 0usize;
    let mut m = 1u8;
    let mut blk_acc = 0.0_f32;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        let mut shift = 0u32;
        for _ in 0..4 {
            for half_off in [0usize, 16] {
                let s = f32::from(sc[is]) - 32.0;
                is += 1;
                let mut p = 0.0_f32;
                for l in 0..16 {
                    let qv = i32::from((q[half_off + l] >> shift) & 3)
                        - if (hm[half_off + l] & m) != 0 { 0 } else { 4 };
                    p += (qv as f32) * xb[x_off + l];
                }
                blk_acc += s * p;
                x_off += 16;
            }
            shift += 2;
            m = m.rotate_left(1);
        }
    }
    d_all * blk_acc
}

fn dot_q4k_block(blk: &[u8], xb: &[f32]) -> f32 {
    let d = read_f16_le(blk, 0);
    let dmin = read_f16_le(blk, 2);
    let mut sc = [0u8; 12];
    sc.copy_from_slice(&blk[4..16]);
    let qs = &blk[16..144];
    let mut acc = 0.0_f32;
    for chunk in 0..4 {
        let (d1, min1, d2, min2) = decode_qk_chunk_scales(d, dmin, chunk, &sc);
        let q_slice = &qs[chunk * 32..(chunk + 1) * 32];
        let base = chunk * 64;
        let (mut dot1, mut sum_x1, mut dot2, mut sum_x2) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
        for l in 0..32 {
            let x1 = xb[base + l];
            let x2 = xb[base + 32 + l];
            dot1 += f32::from(q_slice[l] & 0x0F) * x1;
            sum_x1 += x1;
            dot2 += f32::from(q_slice[l] >> 4) * x2;
            sum_x2 += x2;
        }
        acc += (d1 * dot1 - min1 * sum_x1) + (d2 * dot2 - min2 * sum_x2);
    }
    acc
}

fn dot_q5k_block(blk: &[u8], xb: &[f32]) -> f32 {
    let d = read_f16_le(blk, 0);
    let dmin = read_f16_le(blk, 2);
    let mut sc = [0u8; 12];
    sc.copy_from_slice(&blk[4..16]);
    let qh = &blk[16..48];
    let qs = &blk[48..176];
    let mut u1 = 1u8;
    let mut u2 = 2u8;
    let mut acc = 0.0_f32;
    for chunk in 0..4 {
        let (d1, min1, d2, min2) = decode_qk_chunk_scales(d, dmin, chunk, &sc);
        let ql = &qs[chunk * 32..(chunk + 1) * 32];
        let base = chunk * 64;
        let (mut dot1, mut sum_x1, mut dot2, mut sum_x2) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
        for l in 0..32 {
            let x1 = xb[base + l];
            let x2 = xb[base + 32 + l];
            let hi1 = if (qh[l] & u1) != 0 { 16 } else { 0 };
            let hi2 = if (qh[l] & u2) != 0 { 16 } else { 0 };
            dot1 += f32::from((ql[l] & 0x0F) + hi1) * x1;
            sum_x1 += x1;
            dot2 += f32::from((ql[l] >> 4) + hi2) * x2;
            sum_x2 += x2;
        }
        acc += (d1 * dot1 - min1 * sum_x1) + (d2 * dot2 - min2 * sum_x2);
        u1 = u1.rotate_left(2);
        u2 = u2.rotate_left(2);
    }
    acc
}

fn dot_q6k_block(blk: &[u8], xb: &[f32]) -> f32 {
    let ql = &blk[0..128];
    let qh = &blk[128..192];
    let sc = &blk[192..208];
    let d = read_f16_le(blk, 208);
    let mut blk_acc = 0.0_f32;
    for half in 0..2 {
        let ql_h = &ql[half * 64..(half + 1) * 64];
        let qh_h = &qh[half * 32..(half + 1) * 32];
        let sc_h = &sc[half * 8..(half + 1) * 8];
        let base = half * 128;
        for l in 0..32 {
            let is = l / 16;
            let [q1, q2, q3, q4] = decode_q6k_quad(ql_h, qh_h[l], l);
            blk_acc += f32::from(sc_h[is] as i8) * f32::from(q1) * xb[base + l]
                + f32::from(sc_h[is + 2] as i8) * f32::from(q2) * xb[base + l + 32]
                + f32::from(sc_h[is + 4] as i8) * f32::from(q3) * xb[base + l + 64]
                + f32::from(sc_h[is + 6] as i8) * f32::from(q4) * xb[base + l + 96];
        }
    }
    blk_acc * d
}

fn dot_iq2_sub8(grid_u64: u64, signs: u8, xb: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (j, &xv) in xb[..8].iter().enumerate() {
        acc += iq2_signed_val(grid_u64, signs, j) * xv;
    }
    acc
}

fn dot_iq3_sub8(grid1: u32, grid2: u32, signs: u8, xb: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for j in 0..4 {
        acc += iq3_signed_val(grid1, signs, j, j) * xb[j]
            + iq3_signed_val(grid2, signs, j, j + 4) * xb[j + 4];
    }
    acc
}

fn dot_iq1_sub8(delta: f32, grid_u32: u32, xb: &[f32]) -> f32 {
    let mut acc = 0.0_f32;
    for (j, &xv) in xb[..8].iter().enumerate() {
        acc += (iq1s_grid_elem(grid_u32, j) + delta) * xv;
    }
    acc
}

fn dot_iq2xxs_block(blk: &[u8], xb: &[f32]) -> f32 {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..66];
    let mut acc = 0.0_f32;
    for ib32 in 0..8 {
        let c = &qs[ib32 * 8..(ib32 + 1) * 8];
        let aux32_1 = u32::from_le_bytes([c[4], c[5], c[6], c[7]]);
        let db = d * (0.5 + ((aux32_1 >> 28) as f32)) * 0.25;
        let mut sub_acc = 0.0_f32;
        for l in 0..4 {
            let grid = IQ2XXS_GRID[usize::from(c[l])];
            let signs = KSIGNS_IQ2XS[((aux32_1 >> (7 * l)) & 127) as usize];
            let off = ib32 * 32 + l * 8;
            sub_acc += dot_iq2_sub8(grid, signs, &xb[off..off + 8]);
        }
        acc += db * sub_acc;
    }
    acc
}

fn dot_iq2xs_block(blk: &[u8], xb: &[f32]) -> f32 {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..66];
    let scales = &blk[66..74];
    let mut acc = 0.0_f32;
    for (ib32, &sc) in scales[..8].iter().enumerate() {
        let db = [
            d * (0.5 + f32::from(sc & 0x0F)) * 0.25,
            d * (0.5 + f32::from(sc >> 4)) * 0.25,
        ];
        let mut half_acc = [0.0_f32; 2];
        for l in 0..4 {
            let q_off = (ib32 * 4 + l) * 2;
            let q = u16::from_le_bytes([qs[q_off], qs[q_off + 1]]);
            let grid = IQ2XS_GRID[usize::from(q & 511)];
            let signs = KSIGNS_IQ2XS[usize::from(q >> 9)];
            let off = ib32 * 32 + l * 8;
            half_acc[l / 2] += dot_iq2_sub8(grid, signs, &xb[off..off + 8]);
        }
        acc += db[0] * half_acc[0] + db[1] * half_acc[1];
    }
    acc
}

fn dot_iq2s_block(blk: &[u8], xb: &[f32]) -> f32 {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..34];
    let signs = &blk[34..66];
    let qh = &blk[66..74];
    let scales = &blk[74..82];
    let mut acc = 0.0_f32;
    for (ib32, &sc) in scales[..8].iter().enumerate() {
        let db = [
            d * (0.5 + f32::from(sc & 0x0F)) * 0.25,
            d * (0.5 + f32::from(sc >> 4)) * 0.25,
        ];
        let qh_b = usize::from(qh[ib32]);
        let mut half_acc = [0.0_f32; 2];
        for l in 0..4 {
            let grid_idx = usize::from(qs[ib32 * 4 + l]) | ((qh_b << (8 - 2 * l)) & 0x300);
            let grid = IQ2S_GRID[grid_idx];
            let off = ib32 * 32 + l * 8;
            half_acc[l / 2] += dot_iq2_sub8(grid, signs[ib32 * 4 + l], &xb[off..off + 8]);
        }
        acc += db[0] * half_acc[0] + db[1] * half_acc[1];
    }
    acc
}

fn dot_iq3xxs_block(blk: &[u8], xb: &[f32]) -> f32 {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..66];
    let scales_and_signs = &blk[66..98];
    let mut acc = 0.0_f32;
    for ib32 in 0..8 {
        let s_off = 4 * ib32;
        let aux32 = u32::from_le_bytes([
            scales_and_signs[s_off],
            scales_and_signs[s_off + 1],
            scales_and_signs[s_off + 2],
            scales_and_signs[s_off + 3],
        ]);
        let db = d * (0.5 + ((aux32 >> 28) as f32)) * 0.5;
        let mut sub_acc = 0.0_f32;
        for l in 0..4 {
            let s_byte = KSIGNS_IQ2XS[((aux32 >> (7 * l)) & 127) as usize];
            let grid1 = IQ3XXS_GRID[usize::from(qs[ib32 * 8 + 2 * l])];
            let grid2 = IQ3XXS_GRID[usize::from(qs[ib32 * 8 + 2 * l + 1])];
            let off = ib32 * 32 + l * 8;
            sub_acc += dot_iq3_sub8(grid1, grid2, s_byte, &xb[off..off + 8]);
        }
        acc += db * sub_acc;
    }
    acc
}

fn dot_iq3s_block(blk: &[u8], xb: &[f32]) -> f32 {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..66];
    let qh = &blk[66..74];
    let signs = &blk[74..106];
    let scales = &blk[106..110];
    let mut acc = 0.0_f32;
    for (ib_pair, &sc) in scales[..4].iter().enumerate() {
        let dbs = [
            d * (1 + 2 * i32::from(sc & 0x0F)) as f32,
            d * (1 + 2 * i32::from(sc >> 4)) as f32,
        ];
        for (half, &db) in dbs.iter().enumerate() {
            let ib32 = ib_pair * 2 + half;
            let qh_b = usize::from(qh[ib32]);
            let mut sub_acc = 0.0_f32;
            for l in 0..4 {
                let idx1 = usize::from(qs[ib32 * 8 + 2 * l]) | ((qh_b << (8 - 2 * l)) & 256);
                let idx2 = usize::from(qs[ib32 * 8 + 2 * l + 1]) | ((qh_b << (7 - 2 * l)) & 256);
                let off = ib32 * 32 + l * 8;
                sub_acc += dot_iq3_sub8(
                    IQ3S_GRID[idx1],
                    IQ3S_GRID[idx2],
                    signs[ib32 * 4 + l],
                    &xb[off..off + 8],
                );
            }
            acc += db * sub_acc;
        }
    }
    acc
}

fn dot_iq1s_block(blk: &[u8], xb: &[f32]) -> f32 {
    let d = read_f16_le(blk, 0);
    let qs = &blk[2..34];
    let qh = &blk[34..50];
    let mut acc = 0.0_f32;
    for ib in 0..8 {
        let qh_ib = u16::from_le_bytes([qh[2 * ib], qh[2 * ib + 1]]);
        let dl = d * (2 * i32::from((qh_ib >> 12) & 7) + 1) as f32;
        let delta = if (qh_ib & 0x8000) != 0 {
            -IQ1S_DELTA
        } else {
            IQ1S_DELTA
        };
        let mut sub_acc = 0.0_f32;
        for l in 0..4 {
            let idx = usize::from(qs[4 * ib + l]) | ((usize::from(qh_ib >> (3 * l)) & 7) << 8);
            let off = ib * 32 + l * 8;
            sub_acc += dot_iq1_sub8(delta, IQ1S_GRID_GPU[idx], &xb[off..off + 8]);
        }
        acc += dl * sub_acc;
    }
    acc
}

fn dot_iq1m_block(blk: &[u8], xb: &[f32]) -> f32 {
    let (d, sc) = decode_iq1m_header(blk);
    let qs = &blk[0..32];
    let qh = &blk[32..48];
    let mut acc = 0.0_f32;
    for ib in 0..8 {
        let (dl1, dl2, idx, delta) = decode_iq1m_sub(
            d,
            &sc,
            &qs[4 * ib..4 * ib + 4],
            &qh[2 * ib..2 * ib + 2],
            ib,
        );
        let mut half_acc = [0.0_f32; 2];
        for l in 0..4 {
            let off = ib * 32 + l * 8;
            half_acc[l / 2] += dot_iq1_sub8(delta[l], IQ1S_GRID_GPU[idx[l]], &xb[off..off + 8]);
        }
        acc += dl1 * half_acc[0] + dl2 * half_acc[1];
    }
    acc
}

fn dot_iq4xs_block(blk: &[u8], xb: &[f32]) -> f32 {
    let d = read_f16_le(blk, 0);
    let scales_h = u16::from_le_bytes([blk[2], blk[3]]);
    let scales_l = &blk[4..8];
    let qs = &blk[8..136];
    let mut acc = 0.0_f32;
    for ib in 0..8 {
        let dl = decode_iq4xs_sub_scale(d, scales_h, scales_l, ib);
        acc += dot_lut4_block(
            dl,
            &qs[ib * 16..(ib + 1) * 16],
            &KVALUES_IQ4NL,
            &xb[ib * 32..(ib + 1) * 32],
        );
    }
    acc
}

fn dot_tq10_block(blk: &[u8], xb: &[f32]) -> f32 {
    const POW3: [u8; 5] = [1, 3, 9, 27, 81];
    let d = read_f16_le(blk, 52);
    let mut x_idx = 0usize;
    let mut acc = 0.0_f32;
    for (range, n_trits) in [(0usize..32, 5usize), (32..48, 5), (48..52, 4)] {
        for &p in &POW3[..n_trits] {
            for &byte in &blk[range.clone()] {
                acc += tq1_trit(byte, p) * xb[x_idx];
                x_idx += 1;
            }
        }
    }
    acc * d
}

fn dot_tq20_block(blk: &[u8], xb: &[f32]) -> f32 {
    let qs = &blk[0..64];
    let d = read_f16_le(blk, 64);
    let mut x_idx = 0usize;
    let mut acc = 0.0_f32;
    for chunk in 0..2 {
        let q = &qs[chunk * 32..(chunk + 1) * 32];
        for l in 0..4 {
            let shift = l * 2;
            for &byte in q {
                let qv = i32::from((byte >> shift) & 3) - 1;
                acc += (qv as f32) * xb[x_idx];
                x_idx += 1;
            }
        }
    }
    acc * d
}

#[inline]
fn sum_256_blocks(row_bytes: &[u8], x: &[f32], blk_bytes: usize, f: fn(&[u8], &[f32]) -> f32) -> f32 {
    let mut sum = 0.0_f32;
    for b in 0..(x.len() / 256) {
        sum += f(
            &row_bytes[b * blk_bytes..(b + 1) * blk_bytes],
            &x[b * 256..(b + 1) * 256],
        );
    }
    sum
}

#[inline]
pub(super) fn dot_ggml_row(kind: GgmlQuantKind, row_bytes: &[u8], x: &[f32]) -> f32 {
    let mut sum = 0.0_f32;
    match kind {
        GgmlQuantKind::F32 => {
            for (i, &xv) in x.iter().enumerate() {
                let off = i * 4;
                let w = f32::from_le_bytes([
                    row_bytes[off],
                    row_bytes[off + 1],
                    row_bytes[off + 2],
                    row_bytes[off + 3],
                ]);
                sum += w * xv;
            }
        }
        GgmlQuantKind::F16 => {
            for (i, &xv) in x.iter().enumerate() {
                sum += read_f16_le(row_bytes, i * 2) * xv;
            }
        }
        GgmlQuantKind::Bf16 => {
            for (i, &xv) in x.iter().enumerate() {
                let bits = u16::from_le_bytes([row_bytes[i * 2], row_bytes[i * 2 + 1]]);
                sum += bf16_bits_to_f32(bits) * xv;
            }
        }
        GgmlQuantKind::Q40 => {
            for b in 0..(x.len() / 32) {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                let d = read_f16_le(blk, 0);
                let xb = &x[b * 32..(b + 1) * 32];
                let mut acc = 0.0_f32;
                for j in 0..16 {
                    let byte = blk[2 + j];
                    acc += (f32::from(byte & 0x0F) - 8.0) * xb[j]
                        + (f32::from(byte >> 4) - 8.0) * xb[j + 16];
                }
                sum += acc * d;
            }
        }
        GgmlQuantKind::Q41 => {
            for b in 0..(x.len() / 32) {
                let blk = &row_bytes[b * 20..(b + 1) * 20];
                let d = read_f16_le(blk, 0);
                let m = read_f16_le(blk, 2);
                let xb = &x[b * 32..(b + 1) * 32];
                let mut dot_q = 0.0_f32;
                let mut sum_x = 0.0_f32;
                for j in 0..16 {
                    let byte = blk[4 + j];
                    dot_q += f32::from(byte & 0x0F) * xb[j] + f32::from(byte >> 4) * xb[j + 16];
                    sum_x += xb[j] + xb[j + 16];
                }
                sum += dot_q * d + sum_x * m;
            }
        }
        GgmlQuantKind::Q50 => {
            for b in 0..(x.len() / 32) {
                let blk = &row_bytes[b * 22..(b + 1) * 22];
                let d = read_f16_le(blk, 0);
                let qh = u32::from_le_bytes([blk[2], blk[3], blk[4], blk[5]]);
                let xb = &x[b * 32..(b + 1) * 32];
                let mut acc = 0.0_f32;
                for j in 0..16 {
                    let (q0, q1) = decode_q5_pair(blk[6 + j], qh, j);
                    acc +=
                        ((q0 as i32 - 16) as f32) * xb[j] + ((q1 as i32 - 16) as f32) * xb[j + 16];
                }
                sum += acc * d;
            }
        }
        GgmlQuantKind::Q51 => {
            for b in 0..(x.len() / 32) {
                let blk = &row_bytes[b * 24..(b + 1) * 24];
                let d = read_f16_le(blk, 0);
                let m = read_f16_le(blk, 2);
                let qh = u32::from_le_bytes([blk[4], blk[5], blk[6], blk[7]]);
                let xb = &x[b * 32..(b + 1) * 32];
                let mut dot_q = 0.0_f32;
                let mut sum_x = 0.0_f32;
                for j in 0..16 {
                    let (q0, q1) = decode_q5_pair(blk[8 + j], qh, j);
                    dot_q += (q0 as f32) * xb[j] + (q1 as f32) * xb[j + 16];
                    sum_x += xb[j] + xb[j + 16];
                }
                sum += dot_q * d + sum_x * m;
            }
        }
        GgmlQuantKind::Q80 => {
            for b in 0..(x.len() / 32) {
                let blk = &row_bytes[b * 34..(b + 1) * 34];
                let d = read_f16_le(blk, 0);
                let xb = &x[b * 32..(b + 1) * 32];
                let mut acc = 0.0_f32;
                for j in 0..32 {
                    acc += f32::from(blk[2 + j] as i8) * xb[j];
                }
                sum += acc * d;
            }
        }
        GgmlQuantKind::Q2K => return sum_256_blocks(row_bytes, x, 84, dot_q2k_block),
        GgmlQuantKind::Q3K => return sum_256_blocks(row_bytes, x, 110, dot_q3k_block),
        GgmlQuantKind::Q4K => return sum_256_blocks(row_bytes, x, 144, dot_q4k_block),
        GgmlQuantKind::Q5K => return sum_256_blocks(row_bytes, x, 176, dot_q5k_block),
        GgmlQuantKind::Q6K => return sum_256_blocks(row_bytes, x, 210, dot_q6k_block),
        GgmlQuantKind::Iq2Xxs => return sum_256_blocks(row_bytes, x, 66, dot_iq2xxs_block),
        GgmlQuantKind::Iq2Xs => return sum_256_blocks(row_bytes, x, 74, dot_iq2xs_block),
        GgmlQuantKind::Iq3Xxs => return sum_256_blocks(row_bytes, x, 98, dot_iq3xxs_block),
        GgmlQuantKind::Iq1S => return sum_256_blocks(row_bytes, x, 50, dot_iq1s_block),
        GgmlQuantKind::Iq4Nl => {
            for b in 0..(x.len() / 32) {
                let blk = &row_bytes[b * 18..(b + 1) * 18];
                sum += dot_lut4_block(
                    read_f16_le(blk, 0),
                    &blk[2..18],
                    &KVALUES_IQ4NL,
                    &x[b * 32..(b + 1) * 32],
                );
            }
        }
        GgmlQuantKind::Iq3S => return sum_256_blocks(row_bytes, x, 110, dot_iq3s_block),
        GgmlQuantKind::Iq2S => return sum_256_blocks(row_bytes, x, 82, dot_iq2s_block),
        GgmlQuantKind::Iq4Xs => return sum_256_blocks(row_bytes, x, 136, dot_iq4xs_block),
        GgmlQuantKind::Iq1M => return sum_256_blocks(row_bytes, x, 56, dot_iq1m_block),
        GgmlQuantKind::Tq10 => return sum_256_blocks(row_bytes, x, 54, dot_tq10_block),
        GgmlQuantKind::Tq20 => return sum_256_blocks(row_bytes, x, 66, dot_tq20_block),
        GgmlQuantKind::Mxfp4 => {
            for b in 0..(x.len() / 32) {
                let blk = &row_bytes[b * 17..(b + 1) * 17];
                sum += dot_lut4_block(
                    e8m0_to_fp32_half(blk[0]),
                    &blk[1..17],
                    &KVALUES_MXFP4,
                    &x[b * 32..(b + 1) * 32],
                );
            }
        }
    }
    sum
}
