//! Emitters for the 3 GGML GEMV SPIR-V 1.3 modules covering all 25 ABI formats.

use std::collections::BTreeMap;

use crate::spirv::{OP_RETURN, emit_inst};

use super::builder::{CaseFn, SpvKernelBuilder};
use super::{
    ABI_BF16, ABI_F16, ABI_F32, ABI_IQ1_M, ABI_IQ1_S, ABI_IQ2_S, ABI_IQ2_XS, ABI_IQ2_XXS,
    ABI_IQ3_S, ABI_IQ3_XXS, ABI_IQ4_NL, ABI_IQ4_XS, ABI_MXFP4, ABI_Q2_K, ABI_Q3_K, ABI_Q4_0,
    ABI_Q4_1, ABI_Q4_K, ABI_Q5_0, ABI_Q5_1, ABI_Q5_K, ABI_Q6_K, ABI_Q8_0, ABI_TQ1_0, ABI_TQ2_0,
    IQ_OFF_IQ1S_GRID_GPU, IQ_OFF_IQ2S_GRID, IQ_OFF_IQ2XS_GRID, IQ_OFF_IQ2XXS_GRID,
    IQ_OFF_IQ3S_GRID, IQ_OFF_IQ3XXS_GRID, IQ_OFF_KSIGNS_IQ2XS, IQ_OFF_KVALUES_IQ4NL,
    IQ_OFF_KVALUES_MXFP4,
};

pub fn generate_modules() -> BTreeMap<&'static str, Vec<u32>> {
    let mut map = BTreeMap::new();
    map.insert(
        "ggml_gemv_std",
        build_gemv_module("ggml_gemv_std", emit_std_cases),
    );
    map.insert("ggml_gemv_k", build_gemv_module("ggml_gemv_k", emit_k_cases));
    map.insert(
        "ggml_gemv_iq",
        build_gemv_module("ggml_gemv_iq", emit_iq_cases),
    );
    map
}

type EmitCasesFn = fn(&mut SpvKernelBuilder, u32, u32, u32, u32, u32) -> Vec<(u32, CaseFn)>;

pub fn build_gemv_module(name: &str, emit_cases_fn: EmitCasesFn) -> Vec<u32> {
    let mut b = SpvKernelBuilder::new(name);

    let lid_v3 = b.load(b.v3u32_t, b.var_lid);
    let lid = b.extract(b.u32_t, lid_v3, 0);
    let wid_v3 = b.load(b.v3u32_t, b.var_wid);
    let wid = b.extract(b.u32_t, wid_v3, 0);
    let wid_y = b.extract(b.u32_t, wid_v3, 1);

    let out_dim = b.read_pc(0);
    let in_dim = b.read_pc(1);
    let row_offset = b.read_pc(2);
    let row_bytes = b.read_pc(3);
    let abi_kind = b.read_pc(4);

    let row = b.add(wid, row_offset);
    let x_elem_base = b.mul(wid_y, in_dim);
    let y_elem_base = b.mul(wid_y, out_dim);
    b.set_x_elem_base(x_elem_base);
    let c0_f = b.cf32(0.0);
    let acc_var = b.var_f32(Some(c0_f));

    let in_bounds_cond = b.ult(row, out_dim);
    b.if_then(in_bounds_cond, |b| {
        let row_base = b.mul(row, row_bytes);
        let cases = emit_cases_fn(b, lid, in_dim, row_base, acc_var, abi_kind);
        b.switch_cases(abi_kind, cases);

        // Workgroup 32-lane tree reduction in shared float[32]
        let acc_val = b.load(b.f32_t, acc_var);
        b.write_wg(lid, acc_val);
        b.barrier();

        let c16 = b.cu32(16);
        let stride_var = b.var_u32(Some(c16));

        b.while_gt0(
            stride_var,
            |b, stride| {
                let cond = b.ult(lid, stride);
                b.if_then(cond, |b| {
                    let s0 = b.read_wg(lid);
                    let idx1 = b.add(lid, stride);
                    let s1 = b.read_wg(idx1);
                    let sum = b.fadd(s0, s1);
                    b.write_wg(lid, sum);
                });
                b.barrier();
            },
            |b, cur| {
                let c1 = b.cu32(1);
                b.shr(cur, c1)
            },
        );

        let c0 = b.cu32(0);
        let is_lane0 = b.ieq(lid, c0);
        b.if_then(is_lane0, |b| {
            let y_idx = b.add(y_elem_base, row);
            let c0_wg = b.cu32(0);
            let val = b.read_wg(c0_wg);
            b.write_y(y_idx, val);
        });
    });

    emit_inst(&mut b.body, OP_RETURN, &[]);
    b.finalize()
}

fn emit_std_cases(
    b: &mut SpvKernelBuilder,
    lid: u32,
    in_dim: u32,
    row_base: u32,
    acc_var: u32,
    _abi: u32,
) -> Vec<(u32, CaseFn)> {
    let c15 = b.cu32(15);
    let j = b.band(lid, c15);
    let c4 = b.cu32(4);
    let lid_hi = b.shr(lid, c4);
    let c0 = b.cu32(0);
    let is_hi = b.ine(lid_hi, c0);

    vec![
        (
            ABI_F16,
            Box::new(move |b| {
                let c32 = b.cu32(32);
                b.for_loop(lid, in_dim, c32, |b, i| {
                    let c1 = b.cu32(1);
                    let sh = b.shl(i, c1);
                    let off = b.add(row_base, sh);
                    let raw16 = b.read_w_u16_le(off);
                    let w = b.f16_to_f32(raw16);
                    let acc = b.load(b.f32_t, acc_var);
                    let xv = b.read_x(i);
                    let prod = b.fmul(w, xv);
                    let sum = b.fadd(acc, prod);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_BF16,
            Box::new(move |b| {
                let c32 = b.cu32(32);
                b.for_loop(lid, in_dim, c32, |b, i| {
                    let c1 = b.cu32(1);
                    let sh = b.shl(i, c1);
                    let off = b.add(row_base, sh);
                    let raw16 = b.read_w_u16_le(off);
                    let w = b.bf16_to_f32(raw16);
                    let acc = b.load(b.f32_t, acc_var);
                    let xv = b.read_x(i);
                    let prod = b.fmul(w, xv);
                    let sum = b.fadd(acc, prod);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_Q4_0,
            Box::new(move |b| {
                let c5 = b.cu32(5);
                let n_blocks = b.shr(in_dim, c5);
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c18 = b.cu32(18);
                    let mul_rb = b.mul(blk_idx, c18);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c2 = b.cu32(2);
                    let c2_j = b.add(c2, j);
                    let bv_off = b.add(blk, c2_j);
                    let bv = b.read_w_u8(bv_off);
                    let c4 = b.cu32(4);
                    let hi = b.shr(bv, c4);
                    let c0f = b.cu32(0x0F);
                    let lo = b.band(bv, c0f);
                    let q_u = b.select(b.u32_t, is_hi, hi, lo);
                    let q_f = b.u2f(q_u);
                    let c8_f = b.cf32(8.0);
                    let q_sub = b.fsub(q_f, c8_f);
                    let w = b.fmul(q_sub, d);
                    let c5_sh = b.cu32(5);
                    let blk_sh = b.shl(blk_idx, c5_sh);
                    let x_idx = b.add(blk_sh, lid);
                    let xv = b.read_x(x_idx);
                    let acc = b.load(b.f32_t, acc_var);
                    let prod = b.fmul(w, xv);
                    let sum = b.fadd(acc, prod);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_Q8_0,
            Box::new(move |b| {
                let c5 = b.cu32(5);
                let n_blocks = b.shr(in_dim, c5);
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c34 = b.cu32(34);
                    let mul_rb = b.mul(blk_idx, c34);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c2 = b.cu32(2);
                    let c2_lid = b.add(c2, lid);
                    let q_off = b.add(blk, c2_lid);
                    let q = b.read_w_i8_f32(q_off);
                    let c5_sh = b.cu32(5);
                    let blk_sh = b.shl(blk_idx, c5_sh);
                    let x_idx = b.add(blk_sh, lid);
                    let xv = b.read_x(x_idx);
                    let acc = b.load(b.f32_t, acc_var);
                    let qd = b.fmul(q, d);
                    let prod = b.fmul(qd, xv);
                    let sum = b.fadd(acc, prod);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_F32,
            Box::new(move |b| {
                let c32 = b.cu32(32);
                b.for_loop(lid, in_dim, c32, |b, i| {
                    let c2 = b.cu32(2);
                    let sh = b.shl(i, c2);
                    let off = b.add(row_base, sh);
                    let raw32 = b.read_w_u32_le(off);
                    let w = b.bitcast(b.f32_t, raw32);
                    let acc = b.load(b.f32_t, acc_var);
                    let xv = b.read_x(i);
                    let prod = b.fmul(w, xv);
                    let sum = b.fadd(acc, prod);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_Q5_0,
            Box::new(move |b| {
                let c5 = b.cu32(5);
                let n_blocks = b.shr(in_dim, c5);
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c22 = b.cu32(22);
                    let mul_rb = b.mul(blk_idx, c22);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c2 = b.cu32(2);
                    let qh_off = b.add(blk, c2);
                    let qh = b.read_w_u32_le(qh_off);
                    let c6 = b.cu32(6);
                    let c6_j = b.add(c6, j);
                    let bv_off = b.add(blk, c6_j);
                    let bv = b.read_w_u8(bv_off);
                    let qh_sh = b.shr(qh, lid);
                    let c1_m = b.cu32(1);
                    let qh_bit = b.band(qh_sh, c1_m);
                    let c4 = b.cu32(4);
                    let xh = b.shl(qh_bit, c4);
                    let c4b = b.cu32(4);
                    let hi = b.shr(bv, c4b);
                    let c0f = b.cu32(0x0F);
                    let lo = b.band(bv, c0f);
                    let q_lo = b.select(b.u32_t, is_hi, hi, lo);
                    let q_u = b.bor(q_lo, xh);
                    let q_f = b.u2f(q_u);
                    let c16_f = b.cf32(16.0);
                    let q_sub = b.fsub(q_f, c16_f);
                    let w = b.fmul(q_sub, d);
                    let c5_sh = b.cu32(5);
                    let blk_sh = b.shl(blk_idx, c5_sh);
                    let x_idx = b.add(blk_sh, lid);
                    let xv = b.read_x(x_idx);
                    let acc = b.load(b.f32_t, acc_var);
                    let prod = b.fmul(w, xv);
                    let sum = b.fadd(acc, prod);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_Q5_1,
            Box::new(move |b| {
                let c5 = b.cu32(5);
                let n_blocks = b.shr(in_dim, c5);
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c24 = b.cu32(24);
                    let mul_rb = b.mul(blk_idx, c24);
                    let blk = b.add(row_base, mul_rb);
                    let dm_raw = b.read_w_u32_le(blk);
                    let (d, m) = b.unpack_half2x16(dm_raw);
                    let c4 = b.cu32(4);
                    let qh_off = b.add(blk, c4);
                    let qh = b.read_w_u32_le(qh_off);
                    let c8 = b.cu32(8);
                    let c8_j = b.add(c8, j);
                    let bv_off = b.add(blk, c8_j);
                    let bv = b.read_w_u8(bv_off);
                    let qh_sh = b.shr(qh, lid);
                    let c1_m = b.cu32(1);
                    let qh_bit = b.band(qh_sh, c1_m);
                    let c4b = b.cu32(4);
                    let xh = b.shl(qh_bit, c4b);
                    let c4c = b.cu32(4);
                    let hi = b.shr(bv, c4c);
                    let c0f = b.cu32(0x0F);
                    let lo = b.band(bv, c0f);
                    let q_lo = b.select(b.u32_t, is_hi, hi, lo);
                    let q_u = b.bor(q_lo, xh);
                    let q_f = b.u2f(q_u);
                    let qd = b.fmul(q_f, d);
                    let w = b.fadd(qd, m);
                    let c5_sh = b.cu32(5);
                    let blk_sh = b.shl(blk_idx, c5_sh);
                    let x_idx = b.add(blk_sh, lid);
                    let xv = b.read_x(x_idx);
                    let acc = b.load(b.f32_t, acc_var);
                    let prod = b.fmul(w, xv);
                    let sum = b.fadd(acc, prod);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_IQ4_NL,
            Box::new(move |b| {
                let c5 = b.cu32(5);
                let n_blocks = b.shr(in_dim, c5);
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c18 = b.cu32(18);
                    let mul_rb = b.mul(blk_idx, c18);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c2 = b.cu32(2);
                    let c2_j = b.add(c2, j);
                    let bv_off = b.add(blk, c2_j);
                    let bv = b.read_w_u8(bv_off);
                    let c4 = b.cu32(4);
                    let hi = b.shr(bv, c4);
                    let c0f = b.cu32(0x0F);
                    let lo = b.band(bv, c0f);
                    let nib = b.select(b.u32_t, is_hi, hi, lo);
                    let iq_base = b.cu32(IQ_OFF_KVALUES_IQ4NL);
                    let iq_off = b.add(iq_base, nib);
                    let q = b.read_iq_i8_f32(iq_off);
                    let c5_sh = b.cu32(5);
                    let blk_sh = b.shl(blk_idx, c5_sh);
                    let x_idx = b.add(blk_sh, lid);
                    let xv = b.read_x(x_idx);
                    let acc = b.load(b.f32_t, acc_var);
                    let qd = b.fmul(q, d);
                    let prod = b.fmul(qd, xv);
                    let sum = b.fadd(acc, prod);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_MXFP4,
            Box::new(move |b| {
                let c5 = b.cu32(5);
                let n_blocks = b.shr(in_dim, c5);
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c17 = b.cu32(17);
                    let mul_rb = b.mul(blk_idx, c17);
                    let blk = b.add(row_base, mul_rb);
                    let e = b.read_w_u8(blk);
                    let c_sub = b.cu32(0x0020_0000);
                    let c1_m = b.cu32(1);
                    let e_lsb = b.band(e, c1_m);
                    let sub_bits = b.shl(c_sub, e_lsb);
                    let c1_sub = b.cu32(1);
                    let e_m1 = b.sub(e, c1_sub);
                    let c23 = b.cu32(23);
                    let norm_bits = b.shl(e_m1, c23);
                    let c2 = b.cu32(2);
                    let e_lt2 = b.ult(e, c2);
                    let d_bits = b.select(b.u32_t, e_lt2, sub_bits, norm_bits);
                    let d = b.bitcast(b.f32_t, d_bits);
                    let c1_off = b.cu32(1);
                    let c1_j = b.add(c1_off, j);
                    let bv_off = b.add(blk, c1_j);
                    let bv = b.read_w_u8(bv_off);
                    let c4 = b.cu32(4);
                    let hi = b.shr(bv, c4);
                    let c0f = b.cu32(0x0F);
                    let lo = b.band(bv, c0f);
                    let nib = b.select(b.u32_t, is_hi, hi, lo);
                    let iq_base = b.cu32(IQ_OFF_KVALUES_MXFP4);
                    let iq_off = b.add(iq_base, nib);
                    let q = b.read_iq_i8_f32(iq_off);
                    let c5_sh = b.cu32(5);
                    let blk_sh = b.shl(blk_idx, c5_sh);
                    let x_idx = b.add(blk_sh, lid);
                    let xv = b.read_x(x_idx);
                    let acc = b.load(b.f32_t, acc_var);
                    let qd = b.fmul(q, d);
                    let prod = b.fmul(qd, xv);
                    let sum = b.fadd(acc, prod);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_Q4_1,
            Box::new(move |b| {
                let c5 = b.cu32(5);
                let n_blocks = b.shr(in_dim, c5);
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c20 = b.cu32(20);
                    let mul_rb = b.mul(blk_idx, c20);
                    let blk = b.add(row_base, mul_rb);
                    let dm_raw = b.read_w_u32_le(blk);
                    let (d, m) = b.unpack_half2x16(dm_raw);
                    let c4 = b.cu32(4);
                    let c4_j = b.add(c4, j);
                    let bv_off = b.add(blk, c4_j);
                    let bv = b.read_w_u8(bv_off);
                    let c4b = b.cu32(4);
                    let hi = b.shr(bv, c4b);
                    let c0f = b.cu32(0x0F);
                    let lo = b.band(bv, c0f);
                    let q_u = b.select(b.u32_t, is_hi, hi, lo);
                    let q_f = b.u2f(q_u);
                    let qd = b.fmul(q_f, d);
                    let w = b.fadd(qd, m);
                    let c5_sh = b.cu32(5);
                    let blk_sh = b.shl(blk_idx, c5_sh);
                    let x_idx = b.add(blk_sh, lid);
                    let xv = b.read_x(x_idx);
                    let acc = b.load(b.f32_t, acc_var);
                    let prod = b.fmul(w, xv);
                    let sum = b.fadd(acc, prod);
                    b.store(acc_var, sum);
                });
            }),
        ),
    ]
}

fn decode_q4k_q5k_chunk_scales(
    b: &mut SpvKernelBuilder,
    c: u32,
    s0: u32,
    s1: u32,
    s2: u32,
) -> (u32, u32, u32, u32) {
    let sc1_v = b.var_u32(None);
    let mn1_v = b.var_u32(None);
    let sc2_v = b.var_u32(None);
    let mn2_v = b.var_u32(None);

    let c2 = b.cu32(2);
    let cond = b.ult(c, c2);
    b.if_else(
        cond,
        |b| {
            let c4 = b.cu32(4);
            let sh_lo = b.shl(c, c4);
            let c8 = b.cu32(8);
            let sh_hi = b.add(sh_lo, c8);
            let s0_lo = b.shr(s0, sh_lo);
            let c63a = b.cu32(63);
            let sc1 = b.band(s0_lo, c63a);
            b.store(sc1_v, sc1);
            let s1_lo = b.shr(s1, sh_lo);
            let c63b = b.cu32(63);
            let mn1 = b.band(s1_lo, c63b);
            b.store(mn1_v, mn1);
            let s0_hi = b.shr(s0, sh_hi);
            let c63c = b.cu32(63);
            let sc2 = b.band(s0_hi, c63c);
            b.store(sc2_v, sc2);
            let s1_hi = b.shr(s1, sh_hi);
            let c63d = b.cu32(63);
            let mn2 = b.band(s1_hi, c63d);
            b.store(mn2_v, mn2);
        },
        |b| {
            let c2b = b.cu32(2);
            let c_m2 = b.sub(c, c2b);
            let c4 = b.cu32(4);
            let sh0 = b.shl(c_m2, c4);
            let c8 = b.cu32(8);
            let sh1 = b.add(sh0, c8);
            let c6a = b.cu32(6);
            let sh0_6 = b.add(sh0, c6a);
            let c6b = b.cu32(6);
            let sh1_6 = b.add(sh1, c6b);

            let s2_0 = b.shr(s2, sh0);
            let c0f_1 = b.cu32(0x0F);
            let sc1_lo = b.band(s2_0, c0f_1);
            let s0_0 = b.shr(s0, sh0_6);
            let c3_1 = b.cu32(3);
            let sc1_hi_b = b.band(s0_0, c3_1);
            let c4_1 = b.cu32(4);
            let sc1_hi = b.shl(sc1_hi_b, c4_1);
            let sc1 = b.bor(sc1_lo, sc1_hi);

            let c4_2 = b.cu32(4);
            let sh0_p4 = b.add(sh0, c4_2);
            let s2_m1 = b.shr(s2, sh0_p4);
            let c0f_2 = b.cu32(0x0F);
            let mn1_lo = b.band(s2_m1, c0f_2);
            let s1_0 = b.shr(s1, sh0_6);
            let c3_2 = b.cu32(3);
            let mn1_hi_b = b.band(s1_0, c3_2);
            let c4_3 = b.cu32(4);
            let mn1_hi = b.shl(mn1_hi_b, c4_3);
            let mn1 = b.bor(mn1_lo, mn1_hi);

            let s2_1 = b.shr(s2, sh1);
            let c0f_3 = b.cu32(0x0F);
            let sc2_lo = b.band(s2_1, c0f_3);
            let s0_1 = b.shr(s0, sh1_6);
            let c3_3 = b.cu32(3);
            let sc2_hi_b = b.band(s0_1, c3_3);
            let c4_4 = b.cu32(4);
            let sc2_hi = b.shl(sc2_hi_b, c4_4);
            let sc2 = b.bor(sc2_lo, sc2_hi);

            let c4_5 = b.cu32(4);
            let sh1_p4 = b.add(sh1, c4_5);
            let s2_m2 = b.shr(s2, sh1_p4);
            let c0f_4 = b.cu32(0x0F);
            let mn2_lo = b.band(s2_m2, c0f_4);
            let s1_1 = b.shr(s1, sh1_6);
            let c3_4 = b.cu32(3);
            let mn2_hi_b = b.band(s1_1, c3_4);
            let c4_6 = b.cu32(4);
            let mn2_hi = b.shl(mn2_hi_b, c4_6);
            let mn2 = b.bor(mn2_lo, mn2_hi);

            b.store(sc1_v, sc1);
            b.store(mn1_v, mn1);
            b.store(sc2_v, sc2);
            b.store(mn2_v, mn2);
        },
    );

    let r_sc1 = b.load(b.u32_t, sc1_v);
    let r_mn1 = b.load(b.u32_t, mn1_v);
    let r_sc2 = b.load(b.u32_t, sc2_v);
    let r_mn2 = b.load(b.u32_t, mn2_v);
    (r_sc1, r_mn1, r_sc2, r_mn2)
}

fn emit_k_cases(
    b: &mut SpvKernelBuilder,
    lid: u32,
    in_dim: u32,
    row_base: u32,
    acc_var: u32,
    _abi: u32,
) -> Vec<(u32, CaseFn)> {
    let c8 = b.cu32(8);
    let n_blocks = b.shr(in_dim, c8);
    let c4 = b.cu32(4);
    let half_idx = b.shr(lid, c4);

    vec![
        (
            ABI_Q4_K,
            Box::new(move |b| {
                let c3 = b.cu32(3);
                let c = b.shr(lid, c3);
                let c7 = b.cu32(7);
                let lid7 = b.band(lid, c7);
                let c2 = b.cu32(2);
                let m0 = b.shl(lid7, c2);
                let c2b = b.cu32(2);
                let qs_off = b.shl(lid, c2b);

                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c144 = b.cu32(144);
                    let mul_rb = b.mul(blk_idx, c144);
                    let blk = b.add(row_base, mul_rb);
                    let c8 = b.cu32(8);
                    let blk_sh8 = b.shl(blk_idx, c8);
                    let c6 = b.cu32(6);
                    let c_sh6 = b.shl(c, c6);
                    let cm = b.add(c_sh6, m0);
                    let x_base = b.add(blk_sh8, cm);
                    let dm_raw = b.read_w_u32_le(blk);
                    let (d, dmin) = b.unpack_half2x16(dm_raw);
                    let c4 = b.cu32(4);
                    let off4 = b.add(blk, c4);
                    let s0 = b.read_w_u32_le(off4);
                    let c8b = b.cu32(8);
                    let off8 = b.add(blk, c8b);
                    let s1 = b.read_w_u32_le(off8);
                    let c12 = b.cu32(12);
                    let off12 = b.add(blk, c12);
                    let s2 = b.read_w_u32_le(off12);
                    let (sc1, mn1, sc2, mn2) = decode_q4k_q5k_chunk_scales(b, c, s0, s1, s2);
                    let sc1_f = b.u2f(sc1);
                    let dl1 = b.fmul(d, sc1_f);
                    let mn1_f = b.u2f(mn1);
                    let ml1 = b.fmul(dmin, mn1_f);
                    let sc2_f = b.u2f(sc2);
                    let dl2 = b.fmul(d, sc2_f);
                    let mn2_f = b.u2f(mn2);
                    let ml2 = b.fmul(dmin, mn2_f);
                    let c16 = b.cu32(16);
                    let q4_rel = b.add(c16, qs_off);
                    let q4_off = b.add(blk, q4_rel);
                    let q4 = b.read_w_u32_le(q4_off);
                    let mut local_acc = b.load(b.f32_t, acc_var);
                    for k in 0..4u32 {
                        let ck8 = b.cu32(k * 8);
                        let q4_sh = b.shr(q4, ck8);
                        let cff = b.cu32(0xFF);
                        let qb = b.band(q4_sh, cff);
                        let c0f = b.cu32(0x0F);
                        let qb_lo = b.band(qb, c0f);
                        let qb_lo_f = b.u2f(qb_lo);
                        let dl1_q = b.fmul(dl1, qb_lo_f);
                        let w1 = b.fsub(dl1_q, ml1);
                        let c4_hi = b.cu32(4);
                        let qb_hi = b.shr(qb, c4_hi);
                        let qb_hi_f = b.u2f(qb_hi);
                        let dl2_q = b.fmul(dl2, qb_hi_f);
                        let w2 = b.fsub(dl2_q, ml2);
                        let ck = b.cu32(k);
                        let x1_idx = b.add(x_base, ck);
                        let x1 = b.read_x(x1_idx);
                        let c32k = b.cu32(32 + k);
                        let x2_idx = b.add(x_base, c32k);
                        let x2 = b.read_x(x2_idx);
                        let p1 = b.fmul(w1, x1);
                        local_acc = b.fadd(local_acc, p1);
                        let p2 = b.fmul(w2, x2);
                        local_acc = b.fadd(local_acc, p2);
                    }
                    b.store(acc_var, local_acc);
                });
            }),
        ),
        (
            ABI_Q6_K,
            Box::new(move |b| {
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c210 = b.cu32(210);
                    let mul_rb = b.mul(blk_idx, c210);
                    let blk = b.add(row_base, mul_rb);
                    let c208 = b.cu32(208);
                    let d_off = b.add(blk, c208);
                    let d_raw = b.read_w_u16_le(d_off);
                    let d = b.f16_to_f32(d_raw);
                    let mut b_acc = b.cf32(0.0);
                    for hi in 0..2u32 {
                        let c_ql = b.cu32(hi * 64);
                        let ql_base = b.add(blk, c_ql);
                        let c_qh = b.cu32(128 + hi * 32);
                        let qh_base = b.add(blk, c_qh);
                        let c_sc = b.cu32(192 + hi * 8);
                        let sc_base = b.add(blk, c_sc);
                        let c8 = b.cu32(8);
                        let blk_sh8 = b.shl(blk_idx, c8);
                        let c_xh = b.cu32(hi * 128);
                        let x_base = b.add(blk_sh8, c_xh);
                        let qh_off = b.add(qh_base, lid);
                        let qh_v = b.read_w_u8(qh_off);
                        let ql0_off = b.add(ql_base, lid);
                        let ql0 = b.read_w_u8(ql0_off);
                        let c32 = b.cu32(32);
                        let lid32 = b.add(lid, c32);
                        let ql1_off = b.add(ql_base, lid32);
                        let ql1 = b.read_w_u8(ql1_off);

                        // q1
                        let c0f_1 = b.cu32(0x0F);
                        let q1_lo = b.band(ql0, c0f_1);
                        let c3_1 = b.cu32(3);
                        let q1_hb = b.band(qh_v, c3_1);
                        let c4_1 = b.cu32(4);
                        let q1_hi = b.shl(q1_hb, c4_1);
                        let q1_u = b.bor(q1_lo, q1_hi);
                        let q1_f = b.u2f(q1_u);
                        let c32f_1 = b.cf32(32.0);
                        let q1 = b.fsub(q1_f, c32f_1);

                        // q2
                        let c0f_2 = b.cu32(0x0F);
                        let q2_lo = b.band(ql1, c0f_2);
                        let c2_2 = b.cu32(2);
                        let qh_sh2 = b.shr(qh_v, c2_2);
                        let c3_2 = b.cu32(3);
                        let q2_hb = b.band(qh_sh2, c3_2);
                        let c4_2 = b.cu32(4);
                        let q2_hi = b.shl(q2_hb, c4_2);
                        let q2_u = b.bor(q2_lo, q2_hi);
                        let q2_f = b.u2f(q2_u);
                        let c32f_2 = b.cf32(32.0);
                        let q2 = b.fsub(q2_f, c32f_2);

                        // q3
                        let c4_3a = b.cu32(4);
                        let q3_lo = b.shr(ql0, c4_3a);
                        let c4_3b = b.cu32(4);
                        let qh_sh4 = b.shr(qh_v, c4_3b);
                        let c3_3 = b.cu32(3);
                        let q3_hb = b.band(qh_sh4, c3_3);
                        let c4_3c = b.cu32(4);
                        let q3_hi = b.shl(q3_hb, c4_3c);
                        let q3_u = b.bor(q3_lo, q3_hi);
                        let q3_f = b.u2f(q3_u);
                        let c32f_3 = b.cf32(32.0);
                        let q3 = b.fsub(q3_f, c32f_3);

                        // q4
                        let c4_4 = b.cu32(4);
                        let q4_lo = b.shr(ql1, c4_4);
                        let c6_4 = b.cu32(6);
                        let qh_sh6 = b.shr(qh_v, c6_4);
                        let c3_4 = b.cu32(3);
                        let q4_hb = b.band(qh_sh6, c3_4);
                        let c4_4b = b.cu32(4);
                        let q4_hi = b.shl(q4_hb, c4_4b);
                        let q4_u = b.bor(q4_lo, q4_hi);
                        let q4_f = b.u2f(q4_u);
                        let c32f_4 = b.cf32(32.0);
                        let q4 = b.fsub(q4_f, c32f_4);

                        let s0_off = b.add(sc_base, half_idx);
                        let s0 = b.read_w_i8_f32(s0_off);
                        let c2_s = b.cu32(2);
                        let h_p2 = b.add(half_idx, c2_s);
                        let s1_off = b.add(sc_base, h_p2);
                        let s1 = b.read_w_i8_f32(s1_off);
                        let c4_s = b.cu32(4);
                        let h_p4 = b.add(half_idx, c4_s);
                        let s2_off = b.add(sc_base, h_p4);
                        let s2 = b.read_w_i8_f32(s2_off);
                        let c6_s = b.cu32(6);
                        let h_p6 = b.add(half_idx, c6_s);
                        let s3_off = b.add(sc_base, h_p6);
                        let s3 = b.read_w_i8_f32(s3_off);

                        let x0_idx = b.add(x_base, lid);
                        let x0 = b.read_x(x0_idx);
                        let c32_x = b.cu32(32);
                        let lid_p32 = b.add(lid, c32_x);
                        let x1_idx = b.add(x_base, lid_p32);
                        let x1 = b.read_x(x1_idx);
                        let c64_x = b.cu32(64);
                        let lid_p64 = b.add(lid, c64_x);
                        let x2_idx = b.add(x_base, lid_p64);
                        let x2 = b.read_x(x2_idx);
                        let c96_x = b.cu32(96);
                        let lid_p96 = b.add(lid, c96_x);
                        let x3_idx = b.add(x_base, lid_p96);
                        let x3 = b.read_x(x3_idx);

                        let sq1 = b.fmul(s0, q1);
                        let p0 = b.fmul(sq1, x0);
                        b_acc = b.fadd(b_acc, p0);
                        let sq2 = b.fmul(s1, q2);
                        let p1 = b.fmul(sq2, x1);
                        b_acc = b.fadd(b_acc, p1);
                        let sq3 = b.fmul(s2, q3);
                        let p2 = b.fmul(sq3, x2);
                        b_acc = b.fadd(b_acc, p2);
                        let sq4 = b.fmul(s3, q4);
                        let p3 = b.fmul(sq4, x3);
                        b_acc = b.fadd(b_acc, p3);
                    }
                    let acc = b.load(b.f32_t, acc_var);
                    let scaled = b.fmul(d, b_acc);
                    let sum = b.fadd(acc, scaled);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_Q3_K,
            Box::new(move |b| {
                let k_mask1 = b.cu32(0x0303_0303);
                let k_mask2 = b.cu32(0x0F0F_0F0F);
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c110 = b.cu32(110);
                    let mul_rb = b.mul(blk_idx, c110);
                    let blk = b.add(row_base, mul_rb);
                    let c96 = b.cu32(96);
                    let off96 = b.add(blk, c96);
                    let a0 = b.read_w_u32_le(off96);
                    let c100 = b.cu32(100);
                    let off100 = b.add(blk, c100);
                    let a1 = b.read_w_u32_le(off100);
                    let c104 = b.cu32(104);
                    let off104 = b.add(blk, c104);
                    let tmp = b.read_w_u32_le(off104);

                    // w_sc[0]
                    let w0_lo = b.band(a0, k_mask2);
                    let w0_tb = b.band(tmp, k_mask1);
                    let c4_0 = b.cu32(4);
                    let w0_hi = b.shl(w0_tb, c4_0);
                    let w0 = b.bor(w0_lo, w0_hi);

                    // w_sc[1]
                    let w1_lo = b.band(a1, k_mask2);
                    let c2_1 = b.cu32(2);
                    let t_sh2 = b.shr(tmp, c2_1);
                    let w1_tb = b.band(t_sh2, k_mask1);
                    let c4_1 = b.cu32(4);
                    let w1_hi = b.shl(w1_tb, c4_1);
                    let w1 = b.bor(w1_lo, w1_hi);

                    // w_sc[2]
                    let c4_2a = b.cu32(4);
                    let a0_sh4 = b.shr(a0, c4_2a);
                    let w2_lo = b.band(a0_sh4, k_mask2);
                    let c4_2b = b.cu32(4);
                    let t_sh4 = b.shr(tmp, c4_2b);
                    let w2_tb = b.band(t_sh4, k_mask1);
                    let c4_2c = b.cu32(4);
                    let w2_hi = b.shl(w2_tb, c4_2c);
                    let w2 = b.bor(w2_lo, w2_hi);

                    // w_sc[3]
                    let c4_3 = b.cu32(4);
                    let a1_sh4 = b.shr(a1, c4_3);
                    let w3_lo = b.band(a1_sh4, k_mask2);
                    let c6_3 = b.cu32(6);
                    let t_sh6 = b.shr(tmp, c6_3);
                    let w3_tb = b.band(t_sh6, k_mask1);
                    let c4_3b = b.cu32(4);
                    let w3_hi = b.shl(w3_tb, c4_3b);
                    let w3 = b.bor(w3_lo, w3_hi);

                    let w_sc = [w0, w1, w2, w3];

                    let c108 = b.cu32(108);
                    let d_off = b.add(blk, c108);
                    let d_raw = b.read_w_u16_le(d_off);
                    let d_all = b.f16_to_f32(d_raw);
                    let hm_off = b.add(blk, lid);
                    let hm_b = b.read_w_u8(hm_off);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);
                    let mut b_acc = b.cf32(0.0);
                    for chunk in 0..2u32 {
                        let c_qb_base = b.cu32(32 + chunk * 32);
                        let qb_rel = b.add(c_qb_base, lid);
                        let qb_off = b.add(blk, qb_rel);
                        let qb = b.read_w_u8(qb_off);
                        for it in 0..4u32 {
                            let m = b.cu32(1u32 << (chunk * 4 + it));
                            let hm_masked = b.band(hm_b, m);
                            let c0_hm = b.cu32(0);
                            let hm_zero = b.ine(hm_masked, c0_hm);
                            let c0_f = b.cf32(0.0);
                            let c4_f = b.cf32(4.0);
                            let hm_bias = b.select(b.f32_t, hm_zero, c0_f, c4_f);
                            let w_word = w_sc[(chunk * 2 + (it >> 1)) as usize];
                            let c_bp = b.cu32((it & 1) * 2);
                            let byte_pos = b.add(c_bp, half_idx);
                            let c3_sh = b.cu32(3);
                            let bp_sh = b.shl(byte_pos, c3_sh);
                            let w_sh = b.shr(w_word, bp_sh);
                            let cff = b.cu32(0xFF);
                            let sc_u = b.band(w_sh, cff);
                            let sc_f = b.u2f(sc_u);
                            let c32_f = b.cf32(32.0);
                            let s = b.fsub(sc_f, c32_f);
                            let c_it2 = b.cu32(it * 2);
                            let qb_sh = b.shr(qb, c_it2);
                            let c3_m = b.cu32(3);
                            let q2 = b.band(qb_sh, c3_m);
                            let q2_f = b.u2f(q2);
                            let qv = b.fsub(q2_f, hm_bias);
                            let c_xoff = b.cu32((chunk * 4 + it) * 32);
                            let x_rel = b.add(c_xoff, lid);
                            let x_idx = b.add(x_base, x_rel);
                            let xv = b.read_x(x_idx);
                            let sqv = b.fmul(s, qv);
                            let prod = b.fmul(sqv, xv);
                            b_acc = b.fadd(b_acc, prod);
                        }
                    }
                    let acc = b.load(b.f32_t, acc_var);
                    let scaled = b.fmul(d_all, b_acc);
                    let sum = b.fadd(acc, scaled);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_Q5_K,
            Box::new(move |b| {
                let c3 = b.cu32(3);
                let c = b.shr(lid, c3);
                let c7 = b.cu32(7);
                let lid7 = b.band(lid, c7);
                let c2 = b.cu32(2);
                let m0 = b.shl(lid7, c2);
                let c2b = b.cu32(2);
                let qs_off = b.shl(lid, c2b);
                let c1a = b.cu32(1);
                let c2_sh = b.shl(c, c1a);
                let c1b = b.cu32(1);
                let c2_p1 = b.add(c2_sh, c1b);

                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c176 = b.cu32(176);
                    let mul_rb = b.mul(blk_idx, c176);
                    let blk = b.add(row_base, mul_rb);
                    let c8 = b.cu32(8);
                    let blk_sh8 = b.shl(blk_idx, c8);
                    let c6 = b.cu32(6);
                    let c_sh6 = b.shl(c, c6);
                    let cm = b.add(c_sh6, m0);
                    let x_base = b.add(blk_sh8, cm);
                    let dm_raw = b.read_w_u32_le(blk);
                    let (d, dmin) = b.unpack_half2x16(dm_raw);
                    let c4 = b.cu32(4);
                    let off4 = b.add(blk, c4);
                    let s0 = b.read_w_u32_le(off4);
                    let c8b = b.cu32(8);
                    let off8 = b.add(blk, c8b);
                    let s1 = b.read_w_u32_le(off8);
                    let c12 = b.cu32(12);
                    let off12 = b.add(blk, c12);
                    let s2 = b.read_w_u32_le(off12);
                    let (sc1, mn1, sc2, mn2) = decode_q4k_q5k_chunk_scales(b, c, s0, s1, s2);
                    let sc1_f = b.u2f(sc1);
                    let dl1 = b.fmul(d, sc1_f);
                    let mn1_f = b.u2f(mn1);
                    let ml1 = b.fmul(dmin, mn1_f);
                    let sc2_f = b.u2f(sc2);
                    let dl2 = b.fmul(d, sc2_f);
                    let mn2_f = b.u2f(mn2);
                    let ml2 = b.fmul(dmin, mn2_f);
                    let c16 = b.cu32(16);
                    let qh4_rel = b.add(c16, m0);
                    let qh4_off = b.add(blk, qh4_rel);
                    let qh4 = b.read_w_u32_le(qh4_off);
                    let c48 = b.cu32(48);
                    let q4_rel = b.add(c48, qs_off);
                    let q4_off = b.add(blk, q4_rel);
                    let q4 = b.read_w_u32_le(q4_off);
                    let mut local_acc = b.load(b.f32_t, acc_var);
                    for k in 0..4u32 {
                        let ck8a = b.cu32(k * 8);
                        let q4_sh = b.shr(q4, ck8a);
                        let cff_a = b.cu32(0xFF);
                        let qb = b.band(q4_sh, cff_a);
                        let ck8b = b.cu32(k * 8);
                        let qh4_sh = b.shr(qh4, ck8b);
                        let cff_b = b.cu32(0xFF);
                        let qhb = b.band(qh4_sh, cff_b);
                        let qhb_c2 = b.shr(qhb, c2_sh);
                        let c1_1 = b.cu32(1);
                        let qhb_b1 = b.band(qhb_c2, c1_1);
                        let c4_1 = b.cu32(4);
                        let hi1 = b.shl(qhb_b1, c4_1);
                        let qhb_c2p1 = b.shr(qhb, c2_p1);
                        let c1_2 = b.cu32(1);
                        let qhb_b2 = b.band(qhb_c2p1, c1_2);
                        let c4_2 = b.cu32(4);
                        let hi2 = b.shl(qhb_b2, c4_2);
                        let c0f = b.cu32(0x0F);
                        let qb_lo = b.band(qb, c0f);
                        let q1 = b.add(qb_lo, hi1);
                        let c4_3 = b.cu32(4);
                        let qb_hi = b.shr(qb, c4_3);
                        let q2 = b.add(qb_hi, hi2);
                        let q1_f = b.u2f(q1);
                        let dl1_q = b.fmul(dl1, q1_f);
                        let w1 = b.fsub(dl1_q, ml1);
                        let q2_f = b.u2f(q2);
                        let dl2_q = b.fmul(dl2, q2_f);
                        let w2 = b.fsub(dl2_q, ml2);
                        let ck = b.cu32(k);
                        let x1_idx = b.add(x_base, ck);
                        let x1 = b.read_x(x1_idx);
                        let c32k = b.cu32(32 + k);
                        let x2_idx = b.add(x_base, c32k);
                        let x2 = b.read_x(x2_idx);
                        let p1 = b.fmul(w1, x1);
                        local_acc = b.fadd(local_acc, p1);
                        let p2 = b.fmul(w2, x2);
                        local_acc = b.fadd(local_acc, p2);
                    }
                    b.store(acc_var, local_acc);
                });
            }),
        ),
        (
            ABI_IQ4_XS,
            Box::new(move |b| {
                let c15 = b.cu32(15);
                let j = b.band(lid, c15);
                let c4 = b.cu32(4);
                let lid_hi = b.shr(lid, c4);
                let c0 = b.cu32(0);
                let is_hi = b.ine(lid_hi, c0);

                let c0_b = b.cu32(0);
                let c1_b = b.cu32(1);
                b.for_loop(c0_b, n_blocks, c1_b, |b, blk_idx| {
                    let c136 = b.cu32(136);
                    let mul_rb = b.mul(blk_idx, c136);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c2 = b.cu32(2);
                    let sh_off = b.add(blk, c2);
                    let scales_h = b.read_w_u16_le(sh_off);
                    let c4 = b.cu32(4);
                    let sl_off = b.add(blk, c4);
                    let scales_l = b.read_w_u32_le(sl_off);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);

                    let c0_s = b.cu32(0);
                    let c8_s = b.cu32(8);
                    let c1_s = b.cu32(1);
                    b.for_loop(c0_s, c8_s, c1_s, |b, ib| {
                        let c2 = b.cu32(2);
                        let ib_sh2 = b.shl(ib, c2);
                        let sl_sh = b.shr(scales_l, ib_sh2);
                        let c0f = b.cu32(0x0F);
                        let ls_lo = b.band(sl_sh, c0f);
                        let c1 = b.cu32(1);
                        let ib_sh1 = b.shl(ib, c1);
                        let sh_sh = b.shr(scales_h, ib_sh1);
                        let c3 = b.cu32(3);
                        let ls_hi_b = b.band(sh_sh, c3);
                        let c4 = b.cu32(4);
                        let ls_hi = b.shl(ls_hi_b, c4);
                        let ls = b.bor(ls_lo, ls_hi);
                        let ls_f = b.u2f(ls);
                        let c32_f = b.cf32(32.0);
                        let ls_sub = b.fsub(ls_f, c32_f);
                        let dl = b.fmul(d, ls_sub);
                        let c8 = b.cu32(8);
                        let c4b = b.cu32(4);
                        let ib_sh4 = b.shl(ib, c4b);
                        let ib_j = b.add(ib_sh4, j);
                        let bv_rel = b.add(c8, ib_j);
                        let bv_off = b.add(blk, bv_rel);
                        let bv = b.read_w_u8(bv_off);
                        let c4c = b.cu32(4);
                        let bv_hi = b.shr(bv, c4c);
                        let c0f_2 = b.cu32(0x0F);
                        let bv_lo = b.band(bv, c0f_2);
                        let nib = b.select(b.u32_t, is_hi, bv_hi, bv_lo);
                        let iq_base = b.cu32(IQ_OFF_KVALUES_IQ4NL);
                        let iq_off = b.add(iq_base, nib);
                        let q = b.read_iq_i8_f32(iq_off);
                        let c5 = b.cu32(5);
                        let ib_sh5 = b.shl(ib, c5);
                        let x_rel = b.add(ib_sh5, lid);
                        let x_idx = b.add(x_base, x_rel);
                        let xv = b.read_x(x_idx);
                        let acc = b.load(b.f32_t, acc_var);
                        let qdl = b.fmul(q, dl);
                        let prod = b.fmul(qdl, xv);
                        let sum = b.fadd(acc, prod);
                        b.store(acc_var, sum);
                    });
                });
            }),
        ),
        (
            ABI_Q2_K,
            Box::new(move |b| {
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c84 = b.cu32(84);
                    let mul_rb = b.mul(blk_idx, c84);
                    let blk = b.add(row_base, mul_rb);
                    let c80 = b.cu32(80);
                    let dm_off = b.add(blk, c80);
                    let dm_raw = b.read_w_u32_le(dm_off);
                    let (d, dmin) = b.unpack_half2x16(dm_raw);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);
                    let mut local_acc = b.load(b.f32_t, acc_var);
                    for chunk in 0..2u32 {
                        let c_qb = b.cu32(16 + chunk * 32);
                        let qb_rel = b.add(c_qb, lid);
                        let qb_off = b.add(blk, qb_rel);
                        let qb = b.read_w_u8(qb_off);
                        for it in 0..4u32 {
                            let c_sc = b.cu32(chunk * 8 + it * 2);
                            let sc_rel = b.add(c_sc, half_idx);
                            let sc_off = b.add(blk, sc_rel);
                            let sc = b.read_w_u8(sc_off);
                            let c0f = b.cu32(0x0F);
                            let sc_lo = b.band(sc, c0f);
                            let sc_lo_f = b.u2f(sc_lo);
                            let dl = b.fmul(d, sc_lo_f);
                            let c4 = b.cu32(4);
                            let sc_hi = b.shr(sc, c4);
                            let sc_hi_f = b.u2f(sc_hi);
                            let ml = b.fmul(dmin, sc_hi_f);
                            let c_it2 = b.cu32(it * 2);
                            let qb_sh = b.shr(qb, c_it2);
                            let c3 = b.cu32(3);
                            let qv = b.band(qb_sh, c3);
                            let qv_f = b.u2f(qv);
                            let dl_q = b.fmul(dl, qv_f);
                            let w = b.fsub(dl_q, ml);
                            let c_xoff = b.cu32(chunk * 128 + it * 32);
                            let x_rel = b.add(c_xoff, lid);
                            let x_idx = b.add(x_base, x_rel);
                            let xv = b.read_x(x_idx);
                            let prod = b.fmul(w, xv);
                            local_acc = b.fadd(local_acc, prod);
                        }
                    }
                    b.store(acc_var, local_acc);
                });
            }),
        ),
    ]
}

fn emit_iq_cases(
    b: &mut SpvKernelBuilder,
    lid: u32,
    in_dim: u32,
    row_base: u32,
    acc_var: u32,
    _abi: u32,
) -> Vec<(u32, CaseFn)> {
    let c8 = b.cu32(8);
    let n_blocks = b.shr(in_dim, c8);
    let c3 = b.cu32(3);
    let l = b.shr(lid, c3);
    let c7 = b.cu32(7);
    let j = b.band(lid, c7);
    let c1 = b.cu32(1);
    let sign_mask = b.shl(c1, j);
    let c2 = b.cu32(2);
    let l_lt2 = b.ult(l, c2);
    let c2b = b.cu32(2);
    let jh = b.shr(j, c2b);

    let iq_signed_w = move |b: &mut SpvKernelBuilder, mag: u32, signs: u32, db: u32| -> u32 {
        let masked = b.band(signs, sign_mask);
        let c0 = b.cu32(0);
        let neg_cond = b.ine(masked, c0);
        let neg_mag = b.fneg(mag);
        let signed_mag = b.select(b.f32_t, neg_cond, neg_mag, mag);
        b.fmul(db, signed_mag)
    };

    let iq1s_elem = move |b: &mut SpvKernelBuilder, grid_u32: u32| -> u32 {
        let c3a = b.cu32(3);
        let j_lo = b.band(j, c3a);
        let c3b = b.cu32(3);
        let sh_lo = b.shl(j_lo, c3b);
        let c2a = b.cu32(2);
        let j_hi = b.shr(j, c2a);
        let c2b = b.cu32(2);
        let sh_hi = b.shl(j_hi, c2b);
        let g_shift = b.add(sh_lo, sh_hi);
        let grid_sh = b.shr(grid_u32, g_shift);
        let c0f = b.cu32(0x0F);
        let nib = b.band(grid_sh, c0f);
        let nib_f = b.u2f(nib);
        let c1_f = b.cf32(1.0);
        b.fsub(nib_f, c1_f)
    };

    vec![
        (
            ABI_IQ2_XXS,
            Box::new(move |b| {
                let c7 = b.cu32(7);
                let sh_7l = b.mul(l, c7);
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c66 = b.cu32(66);
                    let mul_rb = b.mul(blk_idx, c66);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);

                    let c0_s = b.cu32(0);
                    let c8_s = b.cu32(8);
                    let c1_s = b.cu32(1);
                    b.for_loop(c0_s, c8_s, c1_s, |b, ib| {
                        let c2 = b.cu32(2);
                        let c3 = b.cu32(3);
                        let ib_sh3 = b.shl(ib, c3);
                        let c_rel = b.add(c2, ib_sh3);
                        let c = b.add(blk, c_rel);
                        let c4 = b.cu32(4);
                        let aux_off = b.add(c, c4);
                        let aux32 = b.read_w_u32_le(aux_off);
                        let c05 = b.cf32(0.5);
                        let c28 = b.cu32(28);
                        let aux_hi = b.shr(aux32, c28);
                        let aux_hi_f = b.u2f(aux_hi);
                        let sc_add = b.fadd(c05, aux_hi_f);
                        let d_sc = b.fmul(d, sc_add);
                        let c025 = b.cf32(0.25);
                        let db = b.fmul(d_sc, c025);
                        let grid_off = b.add(c, l);
                        let grid_idx = b.read_w_u8(grid_off);
                        let mag = b.read_iq_u64_mag_f32(IQ_OFF_IQ2XXS_GRID, grid_idx, j);
                        let aux_sh = b.shr(aux32, sh_7l);
                        let c127 = b.cu32(127);
                        let sign_idx = b.band(aux_sh, c127);
                        let ksigns_base = b.cu32(IQ_OFF_KSIGNS_IQ2XS);
                        let signs_off = b.add(ksigns_base, sign_idx);
                        let signs = b.read_iq_u8(signs_off);
                        let w = iq_signed_w(b, mag, signs, db);
                        let c5 = b.cu32(5);
                        let ib_sh5 = b.shl(ib, c5);
                        let x_rel = b.add(ib_sh5, lid);
                        let x_idx = b.add(x_base, x_rel);
                        let xv = b.read_x(x_idx);
                        let acc = b.load(b.f32_t, acc_var);
                        let prod = b.fmul(w, xv);
                        let sum = b.fadd(acc, prod);
                        b.store(acc_var, sum);
                    });
                });
            }),
        ),
        (
            ABI_IQ2_XS,
            Box::new(move |b| {
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c74 = b.cu32(74);
                    let mul_rb = b.mul(blk_idx, c74);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);

                    let c0_s = b.cu32(0);
                    let c8_s = b.cu32(8);
                    let c1_s = b.cu32(1);
                    b.for_loop(c0_s, c8_s, c1_s, |b, ib| {
                        let c66 = b.cu32(66);
                        let sc_rel = b.add(c66, ib);
                        let sc_off = b.add(blk, sc_rel);
                        let sc = b.read_w_u8(sc_off);
                        let c0f = b.cu32(0x0F);
                        let sc_lo = b.band(sc, c0f);
                        let c4 = b.cu32(4);
                        let sc_hi = b.shr(sc, c4);
                        let sc_nib = b.select(b.u32_t, l_lt2, sc_lo, sc_hi);
                        let c05 = b.cf32(0.5);
                        let sc_f = b.u2f(sc_nib);
                        let sc_add = b.fadd(c05, sc_f);
                        let d_sc = b.fmul(d, sc_add);
                        let c025 = b.cf32(0.25);
                        let db = b.fmul(d_sc, c025);
                        let c2 = b.cu32(2);
                        let c2b = b.cu32(2);
                        let ib_sh2 = b.shl(ib, c2b);
                        let ib_l = b.add(ib_sh2, l);
                        let c1 = b.cu32(1);
                        let q_sh = b.shl(ib_l, c1);
                        let q_rel = b.add(c2, q_sh);
                        let q_off = b.add(blk, q_rel);
                        let q = b.read_w_u16_le(q_off);
                        let c511 = b.cu32(511);
                        let q_lo = b.band(q, c511);
                        let mag = b.read_iq_u64_mag_f32(IQ_OFF_IQ2XS_GRID, q_lo, j);
                        let ksigns_base = b.cu32(IQ_OFF_KSIGNS_IQ2XS);
                        let c9 = b.cu32(9);
                        let q_hi = b.shr(q, c9);
                        let signs_off = b.add(ksigns_base, q_hi);
                        let signs = b.read_iq_u8(signs_off);
                        let w = iq_signed_w(b, mag, signs, db);
                        let c5 = b.cu32(5);
                        let ib_sh5 = b.shl(ib, c5);
                        let x_rel = b.add(ib_sh5, lid);
                        let x_idx = b.add(x_base, x_rel);
                        let xv = b.read_x(x_idx);
                        let acc = b.load(b.f32_t, acc_var);
                        let prod = b.fmul(w, xv);
                        let sum = b.fadd(acc, prod);
                        b.store(acc_var, sum);
                    });
                });
            }),
        ),
        (
            ABI_IQ3_XXS,
            Box::new(move |b| {
                let c7 = b.cu32(7);
                let sh_7l = b.mul(l, c7);
                let grid_word_base = b.cu32(IQ_OFF_IQ3XXS_GRID >> 2);
                let c3 = b.cu32(3);
                let j3 = b.band(j, c3);
                let c3b = b.cu32(3);
                let mag_sh = b.shl(j3, c3b);
                let c1_l = b.cu32(1);
                let l_sh1 = b.shl(l, c1_l);
                let sub_off = b.add(l_sh1, jh);

                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c98 = b.cu32(98);
                    let mul_rb = b.mul(blk_idx, c98);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);

                    let c0_s = b.cu32(0);
                    let c8_s = b.cu32(8);
                    let c1_s = b.cu32(1);
                    b.for_loop(c0_s, c8_s, c1_s, |b, ib| {
                        let c66 = b.cu32(66);
                        let c2 = b.cu32(2);
                        let ib_sh2 = b.shl(ib, c2);
                        let aux_rel = b.add(c66, ib_sh2);
                        let aux_off = b.add(blk, aux_rel);
                        let aux32 = b.read_w_u32_le(aux_off);
                        let c05_1 = b.cf32(0.5);
                        let c28 = b.cu32(28);
                        let aux_hi = b.shr(aux32, c28);
                        let aux_hi_f = b.u2f(aux_hi);
                        let sc_add = b.fadd(c05_1, aux_hi_f);
                        let d_sc = b.fmul(d, sc_add);
                        let c05_2 = b.cf32(0.5);
                        let db = b.fmul(d_sc, c05_2);
                        let ksigns_base = b.cu32(IQ_OFF_KSIGNS_IQ2XS);
                        let aux_sh = b.shr(aux32, sh_7l);
                        let c127 = b.cu32(127);
                        let sign_idx = b.band(aux_sh, c127);
                        let signs_off = b.add(ksigns_base, sign_idx);
                        let signs = b.read_iq_u8(signs_off);
                        let c2b = b.cu32(2);
                        let c3 = b.cu32(3);
                        let ib_sh3 = b.shl(ib, c3);
                        let ib_sub = b.add(ib_sh3, sub_off);
                        let grid_rel = b.add(c2b, ib_sub);
                        let grid_off = b.add(blk, grid_rel);
                        let grid_idx = b.read_w_u8(grid_off);
                        let gw_off = b.add(grid_word_base, grid_idx);
                        let grid = b.read_iq_word(gw_off);
                        let grid_sh = b.shr(grid, mag_sh);
                        let cff = b.cu32(0xFF);
                        let mag_u = b.band(grid_sh, cff);
                        let mag = b.u2f(mag_u);
                        let w = iq_signed_w(b, mag, signs, db);
                        let c5 = b.cu32(5);
                        let ib_sh5 = b.shl(ib, c5);
                        let x_rel = b.add(ib_sh5, lid);
                        let x_idx = b.add(x_base, x_rel);
                        let xv = b.read_x(x_idx);
                        let acc = b.load(b.f32_t, acc_var);
                        let prod = b.fmul(w, xv);
                        let sum = b.fadd(acc, prod);
                        b.store(acc_var, sum);
                    });
                });
            }),
        ),
        (
            ABI_IQ1_S,
            Box::new(move |b| {
                let c3 = b.cu32(3);
                let sh_3l = b.mul(l, c3);
                let grid_word_base = b.cu32(IQ_OFF_IQ1S_GRID_GPU >> 2);

                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c50 = b.cu32(50);
                    let mul_rb = b.mul(blk_idx, c50);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);

                    let c0_s = b.cu32(0);
                    let c8_s = b.cu32(8);
                    let c1_s = b.cu32(1);
                    b.for_loop(c0_s, c8_s, c1_s, |b, ib| {
                        let c34 = b.cu32(34);
                        let c1 = b.cu32(1);
                        let ib_sh1 = b.shl(ib, c1);
                        let qh_rel = b.add(c34, ib_sh1);
                        let qh_off = b.add(blk, qh_rel);
                        let qh_ib = b.read_w_u16_le(qh_off);
                        let c12 = b.cu32(12);
                        let qh_sh12 = b.shr(qh_ib, c12);
                        let c7 = b.cu32(7);
                        let qh_7 = b.band(qh_sh12, c7);
                        let c1_b = b.cu32(1);
                        let qh_sh = b.shl(qh_7, c1_b);
                        let c1_c = b.cu32(1);
                        let dl_sc = b.add(qh_sh, c1_c);
                        let dl_sc_f = b.u2f(dl_sc);
                        let dl = b.fmul(d, dl_sc_f);
                        let c8000 = b.cu32(0x8000);
                        let qh_delta = b.band(qh_ib, c8000);
                        let c0_d = b.cu32(0);
                        let delta_cond = b.ine(qh_delta, c0_d);
                        let cn0125 = b.cf32(-0.125);
                        let cp0125 = b.cf32(0.125);
                        let delta = b.select(b.f32_t, delta_cond, cn0125, cp0125);
                        let c2 = b.cu32(2);
                        let c2b = b.cu32(2);
                        let ib_sh2 = b.shl(ib, c2b);
                        let ib_l = b.add(ib_sh2, l);
                        let qs_rel = b.add(c2, ib_l);
                        let qs_off = b.add(blk, qs_rel);
                        let qs_v = b.read_w_u8(qs_off);
                        let qh_sh3l = b.shr(qh_ib, sh_3l);
                        let c7_b = b.cu32(7);
                        let qh_7b = b.band(qh_sh3l, c7_b);
                        let c8 = b.cu32(8);
                        let qh_hi = b.shl(qh_7b, c8);
                        let idx = b.bor(qs_v, qh_hi);
                        let gw_off = b.add(grid_word_base, idx);
                        let grid = b.read_iq_word(gw_off);
                        let elem = iq1s_elem(b, grid);
                        let elem_d = b.fadd(elem, delta);
                        let w = b.fmul(dl, elem_d);
                        let c5 = b.cu32(5);
                        let ib_sh5 = b.shl(ib, c5);
                        let x_rel = b.add(ib_sh5, lid);
                        let x_idx = b.add(x_base, x_rel);
                        let xv = b.read_x(x_idx);
                        let acc = b.load(b.f32_t, acc_var);
                        let prod = b.fmul(w, xv);
                        let sum = b.fadd(acc, prod);
                        b.store(acc_var, sum);
                    });
                });
            }),
        ),
        (
            ABI_IQ3_S,
            Box::new(move |b| {
                let grid_word_base = b.cu32(IQ_OFF_IQ3S_GRID >> 2);
                let c3 = b.cu32(3);
                let j3 = b.band(j, c3);
                let c3b = b.cu32(3);
                let mag_sh = b.shl(j3, c3b);
                let c1_l = b.cu32(1);
                let l_sh1 = b.shl(l, c1_l);
                let sub_off = b.add(l_sh1, jh);
                let c8 = b.cu32(8);
                let qh_sh = b.sub(c8, sub_off);

                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c110 = b.cu32(110);
                    let mul_rb = b.mul(blk_idx, c110);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);

                    let c0_s = b.cu32(0);
                    let c8_s = b.cu32(8);
                    let c1_s = b.cu32(1);
                    b.for_loop(c0_s, c8_s, c1_s, |b, ib| {
                        let c106 = b.cu32(106);
                        let c1_a = b.cu32(1);
                        let ib_sh1 = b.shr(ib, c1_a);
                        let sc_rel = b.add(c106, ib_sh1);
                        let sc_off = b.add(blk, sc_rel);
                        let sc = b.read_w_u8(sc_off);
                        let c1_b = b.cu32(1);
                        let ib_odd = b.band(ib, c1_b);
                        let c0_o = b.cu32(0);
                        let odd_cond = b.ine(ib_odd, c0_o);
                        let c4 = b.cu32(4);
                        let sc_hi = b.shr(sc, c4);
                        let c0f = b.cu32(0x0F);
                        let sc_lo = b.band(sc, c0f);
                        let sc_nib = b.select(b.u32_t, odd_cond, sc_hi, sc_lo);
                        let c1_c = b.cu32(1);
                        let c1_d = b.cu32(1);
                        let sc_sh1 = b.shl(sc_nib, c1_d);
                        let sc_val = b.add(c1_c, sc_sh1);
                        let sc_f = b.u2f(sc_val);
                        let db = b.fmul(d, sc_f);
                        let c66 = b.cu32(66);
                        let qh_rel = b.add(c66, ib);
                        let qh_off = b.add(blk, qh_rel);
                        let qh_b = b.read_w_u8(qh_off);
                        let c2 = b.cu32(2);
                        let c3 = b.cu32(3);
                        let ib_sh3 = b.shl(ib, c3);
                        let ib_sub = b.add(ib_sh3, sub_off);
                        let qs_rel = b.add(c2, ib_sub);
                        let qs_off = b.add(blk, qs_rel);
                        let qs_v = b.read_w_u8(qs_off);
                        let qh_shifted = b.shl(qh_b, qh_sh);
                        let c256 = b.cu32(256);
                        let qh_masked = b.band(qh_shifted, c256);
                        let idx = b.bor(qs_v, qh_masked);
                        let gw_off = b.add(grid_word_base, idx);
                        let grid = b.read_iq_word(gw_off);
                        let grid_sh = b.shr(grid, mag_sh);
                        let cff = b.cu32(0xFF);
                        let mag_u = b.band(grid_sh, cff);
                        let mag = b.u2f(mag_u);
                        let c74 = b.cu32(74);
                        let c2b = b.cu32(2);
                        let ib_sh2 = b.shl(ib, c2b);
                        let ib_l = b.add(ib_sh2, l);
                        let s_rel = b.add(c74, ib_l);
                        let s_off = b.add(blk, s_rel);
                        let signs = b.read_w_u8(s_off);
                        let w = iq_signed_w(b, mag, signs, db);
                        let c5 = b.cu32(5);
                        let ib_sh5 = b.shl(ib, c5);
                        let x_rel = b.add(ib_sh5, lid);
                        let x_idx = b.add(x_base, x_rel);
                        let xv = b.read_x(x_idx);
                        let acc = b.load(b.f32_t, acc_var);
                        let prod = b.fmul(w, xv);
                        let sum = b.fadd(acc, prod);
                        b.store(acc_var, sum);
                    });
                });
            }),
        ),
        (
            ABI_IQ2_S,
            Box::new(move |b| {
                let c8 = b.cu32(8);
                let c1 = b.cu32(1);
                let l_sh1 = b.shl(l, c1);
                let qh_sh = b.sub(c8, l_sh1);

                let c0 = b.cu32(0);
                let c1b = b.cu32(1);
                b.for_loop(c0, n_blocks, c1b, |b, blk_idx| {
                    let c82 = b.cu32(82);
                    let mul_rb = b.mul(blk_idx, c82);
                    let blk = b.add(row_base, mul_rb);
                    let d_raw = b.read_w_u16_le(blk);
                    let d = b.f16_to_f32(d_raw);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);

                    let c0_s = b.cu32(0);
                    let c8_s = b.cu32(8);
                    let c1_s = b.cu32(1);
                    b.for_loop(c0_s, c8_s, c1_s, |b, ib| {
                        let c74 = b.cu32(74);
                        let sc_rel = b.add(c74, ib);
                        let sc_off = b.add(blk, sc_rel);
                        let sc = b.read_w_u8(sc_off);
                        let c0f = b.cu32(0x0F);
                        let sc_lo = b.band(sc, c0f);
                        let c4 = b.cu32(4);
                        let sc_hi = b.shr(sc, c4);
                        let sc_nib = b.select(b.u32_t, l_lt2, sc_lo, sc_hi);
                        let c05 = b.cf32(0.5);
                        let sc_f = b.u2f(sc_nib);
                        let sc_add = b.fadd(c05, sc_f);
                        let d_sc = b.fmul(d, sc_add);
                        let c025 = b.cf32(0.25);
                        let db = b.fmul(d_sc, c025);
                        let c66 = b.cu32(66);
                        let qh_rel = b.add(c66, ib);
                        let qh_off = b.add(blk, qh_rel);
                        let qh_b = b.read_w_u8(qh_off);
                        let c2 = b.cu32(2);
                        let c2b = b.cu32(2);
                        let ib_sh2 = b.shl(ib, c2b);
                        let ib_l = b.add(ib_sh2, l);
                        let qs_rel = b.add(c2, ib_l);
                        let qs_off = b.add(blk, qs_rel);
                        let qs_v = b.read_w_u8(qs_off);
                        let qh_shifted = b.shl(qh_b, qh_sh);
                        let c300 = b.cu32(0x300);
                        let qh_masked = b.band(qh_shifted, c300);
                        let idx = b.bor(qs_v, qh_masked);
                        let mag = b.read_iq_u64_mag_f32(IQ_OFF_IQ2S_GRID, idx, j);
                        let c34 = b.cu32(34);
                        let c2c = b.cu32(2);
                        let ib_sh2b = b.shl(ib, c2c);
                        let ib_l2 = b.add(ib_sh2b, l);
                        let s_rel = b.add(c34, ib_l2);
                        let s_off = b.add(blk, s_rel);
                        let signs = b.read_w_u8(s_off);
                        let w = iq_signed_w(b, mag, signs, db);
                        let c5 = b.cu32(5);
                        let ib_sh5 = b.shl(ib, c5);
                        let x_rel = b.add(ib_sh5, lid);
                        let x_idx = b.add(x_base, x_rel);
                        let xv = b.read_x(x_idx);
                        let acc = b.load(b.f32_t, acc_var);
                        let prod = b.fmul(w, xv);
                        let sum = b.fadd(acc, prod);
                        b.store(acc_var, sum);
                    });
                });
            }),
        ),
        (
            ABI_IQ1_M,
            Box::new(move |b| {
                let c1a = b.cu32(1);
                let l_odd = b.band(l, c1a);
                let c0a = b.cu32(0);
                let l_even = b.ieq(l_odd, c0a);
                let c8a = b.cu32(8);
                let c4a = b.cu32(4);
                let qh_shift = b.select(b.u32_t, l_even, c8a, c4a);
                let c08 = b.cu32(0x08);
                let c80 = b.cu32(0x80);
                let delta_mask = b.select(b.u32_t, l_even, c08, c80);
                let c1b = b.cu32(1);
                let l_half = b.shr(l, c1b);
                let c0b = b.cu32(0);
                let c3a = b.cu32(3);
                let l_ge2_off = b.select(b.u32_t, l_lt2, c0b, c3a);
                let grid_word_base = b.cu32(IQ_OFF_IQ1S_GRID_GPU >> 2);

                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c56 = b.cu32(56);
                    let mul_rb = b.mul(blk_idx, c56);
                    let blk = b.add(row_base, mul_rb);
                    let c48 = b.cu32(48);
                    let sc01_off = b.add(blk, c48);
                    let sc01 = b.read_w_u32_le(sc01_off);
                    let c52 = b.cu32(52);
                    let sc23_off = b.add(blk, c52);
                    let sc23 = b.read_w_u32_le(sc23_off);
                    let cffff_a = b.cu32(0xFFFF);
                    let sc0 = b.band(sc01, cffff_a);
                    let c16_a = b.cu32(16);
                    let sc1 = b.shr(sc01, c16_a);
                    let cffff_b = b.cu32(0xFFFF);
                    let sc2 = b.band(sc23, cffff_b);
                    let c16_b = b.cu32(16);
                    let sc3 = b.shr(sc23, c16_b);

                    let c12 = b.cu32(12);
                    let p0 = b.shr(sc0, c12);
                    let c8_s = b.cu32(8);
                    let sc1_sh = b.shr(sc1, c8_s);
                    let c00f0 = b.cu32(0x00F0);
                    let p1 = b.band(sc1_sh, c00f0);
                    let lo_half = b.bor(p0, p1);

                    let c4_s = b.cu32(4);
                    let sc2_sh = b.shr(sc2, c4_s);
                    let c0f00 = b.cu32(0x0F00);
                    let p2 = b.band(sc2_sh, c0f00);
                    let cf000 = b.cu32(0xF000);
                    let p3 = b.band(sc3, cf000);
                    let hi_half = b.bor(p2, p3);

                    let scale_u16 = b.bor(lo_half, hi_half);
                    let d = b.f16_to_f32(scale_u16);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);

                    let c0_s = b.cu32(0);
                    let c8_s2 = b.cu32(8);
                    let c1_s = b.cu32(1);
                    b.for_loop(c0_s, c8_s2, c1_s, |b, ib| {
                        let c4 = b.cu32(4);
                        let ib4 = b.band(ib, c4);
                        let c0_p = b.cu32(0);
                        let pair_cond = b.ieq(ib4, c0_p);
                        let sc_pair = b.select(b.u32_t, pair_cond, sc01, sc23);
                        let c2 = b.cu32(2);
                        let ib2 = b.band(ib, c2);
                        let c3 = b.cu32(3);
                        let word_sh = b.shl(ib2, c3);
                        let pair_sh = b.shr(sc_pair, word_sh);
                        let cffff = b.cu32(0xFFFF);
                        let word = b.band(pair_sh, cffff);
                        let c1_w = b.cu32(1);
                        let ib1 = b.band(ib, c1_w);
                        let c6 = b.cu32(6);
                        let ib1_6 = b.mul(ib1, c6);
                        let sh = b.add(ib1_6, l_ge2_off);
                        let w_sh = b.shr(word, sh);
                        let c7 = b.cu32(7);
                        let w7 = b.band(w_sh, c7);
                        let c1_sh = b.cu32(1);
                        let w7_sh = b.shl(w7, c1_sh);
                        let c1_add = b.cu32(1);
                        let dl_sc = b.add(w7_sh, c1_add);
                        let dl_sc_f = b.u2f(dl_sc);
                        let dl = b.fmul(d, dl_sc_f);
                        let c32 = b.cu32(32);
                        let c1_qh = b.cu32(1);
                        let ib_sh1 = b.shl(ib, c1_qh);
                        let ib_lh = b.add(ib_sh1, l_half);
                        let qh_rel = b.add(c32, ib_lh);
                        let qh_off = b.add(blk, qh_rel);
                        let qh_byte = b.read_w_u8(qh_off);
                        let c2_qs = b.cu32(2);
                        let ib_sh2 = b.shl(ib, c2_qs);
                        let ib_l = b.add(ib_sh2, l);
                        let qs_off = b.add(blk, ib_l);
                        let qs_v = b.read_w_u8(qs_off);
                        let qh_shifted = b.shl(qh_byte, qh_shift);
                        let c700 = b.cu32(0x700);
                        let qh_masked = b.band(qh_shifted, c700);
                        let idx = b.bor(qs_v, qh_masked);
                        let qh_dmask = b.band(qh_byte, delta_mask);
                        let c0_d = b.cu32(0);
                        let delta_cond = b.ine(qh_dmask, c0_d);
                        let cn0125 = b.cf32(-0.125);
                        let cp0125 = b.cf32(0.125);
                        let delta = b.select(b.f32_t, delta_cond, cn0125, cp0125);
                        let gw_off = b.add(grid_word_base, idx);
                        let grid = b.read_iq_word(gw_off);
                        let elem = iq1s_elem(b, grid);
                        let elem_d = b.fadd(elem, delta);
                        let w = b.fmul(dl, elem_d);
                        let c5 = b.cu32(5);
                        let ib_sh5 = b.shl(ib, c5);
                        let x_rel = b.add(ib_sh5, lid);
                        let x_idx = b.add(x_base, x_rel);
                        let xv = b.read_x(x_idx);
                        let acc = b.load(b.f32_t, acc_var);
                        let prod = b.fmul(w, xv);
                        let sum = b.fadd(acc, prod);
                        b.store(acc_var, sum);
                    });
                });
            }),
        ),
        (
            ABI_TQ1_0,
            Box::new(move |b| {
                const POW3: [u32; 5] = [1, 3, 9, 27, 81];

                fn tq1_trit(b: &mut SpvKernelBuilder, byte_u: u32, p3: u32) -> u32 {
                    let cp3 = b.cu32(p3);
                    let prod = b.mul(byte_u, cp3);
                    let cff = b.cu32(0xFF);
                    let q = b.band(prod, cff);
                    let c3 = b.cu32(3);
                    let q3 = b.mul(q, c3);
                    let c8 = b.cu32(8);
                    let xi = b.shr(q3, c8);
                    let xi_f = b.u2f(xi);
                    let c1_f = b.cf32(1.0);
                    b.fsub(xi_f, c1_f)
                }

                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c54 = b.cu32(54);
                    let mul_rb = b.mul(blk_idx, c54);
                    let blk = b.add(row_base, mul_rb);
                    let c52 = b.cu32(52);
                    let d_off = b.add(blk, c52);
                    let d_raw = b.read_w_u16_le(d_off);
                    let d = b.f16_to_f32(d_raw);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);
                    let c0_f = b.cf32(0.0);
                    let b_acc_var = b.var_f32(Some(c0_f));

                    let b0_off = b.add(blk, lid);
                    let b0 = b.read_w_u8(b0_off);
                    let mut tmp0 = b.load(b.f32_t, b_acc_var);
                    for (n, &p3) in POW3.iter().enumerate() {
                        let cn32 = b.cu32((n as u32) * 32);
                        let x_rel = b.add(cn32, lid);
                        let x_idx = b.add(x_base, x_rel);
                        let xv = b.read_x(x_idx);
                        let t0 = tq1_trit(b, b0, p3);
                        let prod = b.fmul(t0, xv);
                        tmp0 = b.fadd(tmp0, prod);
                    }
                    b.store(b_acc_var, tmp0);

                    let c16 = b.cu32(16);
                    let cond_tail = b.ult(lid, c16);
                    b.if_then(cond_tail, |b| {
                        let c32 = b.cu32(32);
                        let b1_rel = b.add(c32, lid);
                        let b1_off = b.add(blk, b1_rel);
                        let b1 = b.read_w_u8(b1_off);
                        let mut tmp1 = b.load(b.f32_t, b_acc_var);
                        for (n, &p3) in POW3.iter().enumerate() {
                            let c160_n = b.cu32(160 + (n as u32) * 16);
                            let x_rel = b.add(c160_n, lid);
                            let x_idx = b.add(x_base, x_rel);
                            let xv = b.read_x(x_idx);
                            let t1 = tq1_trit(b, b1, p3);
                            let prod = b.fmul(t1, xv);
                            tmp1 = b.fadd(tmp1, prod);
                        }
                        let c48 = b.cu32(48);
                        let c3 = b.cu32(3);
                        let lid3 = b.band(lid, c3);
                        let b2_rel = b.add(c48, lid3);
                        let b2_off = b.add(blk, b2_rel);
                        let b2 = b.read_w_u8(b2_off);
                        let c4 = b.cu32(4);
                        let lt4 = b.ult(lid, c4);
                        let c1_p = b.cu32(1);
                        let c3_p = b.cu32(3);
                        let p2_lo = b.select(b.u32_t, lt4, c1_p, c3_p);
                        let c12 = b.cu32(12);
                        let lt12 = b.ult(lid, c12);
                        let c9_p = b.cu32(9);
                        let c27_p = b.cu32(27);
                        let p2_hi = b.select(b.u32_t, lt12, c9_p, c27_p);
                        let c8_t = b.cu32(8);
                        let lt8 = b.ult(lid, c8_t);
                        let p2 = b.select(b.u32_t, lt8, p2_lo, p2_hi);
                        let b2_p2 = b.mul(b2, p2);
                        let cff = b.cu32(0xFF);
                        let q2 = b.band(b2_p2, cff);
                        let c3_q = b.cu32(3);
                        let q2_3 = b.mul(q2, c3_q);
                        let c8_q = b.cu32(8);
                        let xi2 = b.shr(q2_3, c8_q);
                        let xi2_f = b.u2f(xi2);
                        let c1_f = b.cf32(1.0);
                        let t2 = b.fsub(xi2_f, c1_f);
                        let c240 = b.cu32(240);
                        let x2_rel = b.add(c240, lid);
                        let x2_idx = b.add(x_base, x2_rel);
                        let xv2 = b.read_x(x2_idx);
                        let prod2 = b.fmul(t2, xv2);
                        tmp1 = b.fadd(tmp1, prod2);
                        b.store(b_acc_var, tmp1);
                    });

                    let acc = b.load(b.f32_t, acc_var);
                    let b_acc = b.load(b.f32_t, b_acc_var);
                    let scaled = b.fmul(d, b_acc);
                    let sum = b.fadd(acc, scaled);
                    b.store(acc_var, sum);
                });
            }),
        ),
        (
            ABI_TQ2_0,
            Box::new(move |b| {
                let c0 = b.cu32(0);
                let c1 = b.cu32(1);
                b.for_loop(c0, n_blocks, c1, |b, blk_idx| {
                    let c66 = b.cu32(66);
                    let mul_rb = b.mul(blk_idx, c66);
                    let blk = b.add(row_base, mul_rb);
                    let c64 = b.cu32(64);
                    let d_off = b.add(blk, c64);
                    let d_raw = b.read_w_u16_le(d_off);
                    let d = b.f16_to_f32(d_raw);
                    let c8 = b.cu32(8);
                    let x_base = b.shl(blk_idx, c8);
                    let mut b_acc = b.cf32(0.0);
                    for chunk in 0..2u32 {
                        let c_qb = b.cu32(chunk * 32);
                        let qb_rel = b.add(c_qb, lid);
                        let qb_off = b.add(blk, qb_rel);
                        let qb = b.read_w_u8(qb_off);
                        for li in 0..4u32 {
                            let c_li2 = b.cu32(li * 2);
                            let qb_sh = b.shr(qb, c_li2);
                            let c3 = b.cu32(3);
                            let qv = b.band(qb_sh, c3);
                            let qv_f = b.u2f(qv);
                            let c1_f = b.cf32(1.0);
                            let w = b.fsub(qv_f, c1_f);
                            let c_xoff = b.cu32(chunk * 128 + li * 32);
                            let x_rel = b.add(c_xoff, lid);
                            let x_idx = b.add(x_base, x_rel);
                            let xv = b.read_x(x_idx);
                            let prod = b.fmul(w, xv);
                            b_acc = b.fadd(b_acc, prod);
                        }
                    }
                    let acc = b.load(b.f32_t, acc_var);
                    let scaled = b.fmul(d, b_acc);
                    let sum = b.fadd(acc, scaled);
                    b.store(acc_var, sum);
                });
            }),
        ),
    ]
}
