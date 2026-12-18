//! Emitters for all 7 Vulkan Full-Graph SPIR-V 1.3 compute shaders.

use std::collections::BTreeMap;

use crate::spirv::{LOCAL_SIZE_X, OP_RETURN, emit_inst};

use super::builder::{CaseFn, ElemKind, GraphSpvBuilder};

fn emit_tree_reduce_f32(
    b: &mut GraphSpvBuilder,
    arr_name: &str,
    lid: u32,
    local_val: u32,
    combine_fn: impl Fn(&mut GraphSpvBuilder, u32, u32) -> u32,
) -> u32 {
    b.write_wg_f32(arr_name, lid, local_val);
    b.barrier();
    let c16 = b.cu32(16);
    let stride_var = b.var_u32(Some(c16));

    b.while_gt0(
        stride_var,
        |b, stride| {
            let cond = b.ult(lid, stride);
            b.if_then(cond, |b| {
                let a = b.read_wg_f32(arr_name, lid);
                let idx1 = b.add(lid, stride);
                let c = b.read_wg_f32(arr_name, idx1);
                let comb = combine_fn(b, a, c);
                b.write_wg_f32(arr_name, lid, comb);
            });
            b.barrier();
        },
        |b, cur| {
            let c1 = b.cu32(1);
            b.shr(cur, c1)
        },
    );

    let c0 = b.cu32(0);
    b.read_wg_f32(arr_name, c0)
}

fn emit_safe_tanh(b: &mut GraphSpvBuilder, x: u32) -> u32 {
    let lo = b.cf32(-20.0);
    let hi = b.cf32(20.0);
    let clamped = b.fclamp(x, lo, hi);
    b.tanh(clamped)
}

fn emit_safe_sigmoid(b: &mut GraphSpvBuilder, x: u32) -> u32 {
    let lo = b.cf32(-80.0);
    let hi = b.cf32(80.0);
    let c = b.fclamp(x, lo, hi);
    let c1_a = b.cf32(1.0);
    let c1_b = b.cf32(1.0);
    let neg_c = b.fneg(c);
    let exp_nc = b.exp(neg_c);
    let denom = b.fadd(c1_b, exp_nc);
    let sig = b.fdiv(c1_a, denom);
    let c_n80 = b.cf32(-80.0);
    let is_under = b.flt(x, c_n80);
    let c0 = b.cf32(0.0);
    b.select(b.f32_t, is_under, c0, sig)
}

fn emit_quantize_i8x4_word(
    b: &mut GraphSpvBuilder,
    vals: [u32; 4],
    inv_scale: u32,
) -> u32 {
    let mut packed = b.cu32(0);
    for (k, &val) in vals.iter().enumerate() {
        let scaled = b.fmul(val, inv_scale);
        let lo = b.cf32(-127.0);
        let hi = b.cf32(127.0);
        let clamped = b.fclamp(scaled, lo, hi);
        let qf = b.round_even(clamped);
        let qi = b.f2s(qf);
        let qi_u = b.bitcast(b.u32_t, qi);
        let cff = b.cu32(0xFF);
        let mut qb = b.band(qi_u, cff);
        if k > 0 {
            let ck8 = b.cu32((k as u32) * 8);
            qb = b.shl(qb, ck8);
        }
        packed = if k == 0 { qb } else { b.bor(packed, qb) };
    }
    packed
}

fn emit_unpack_i8x4_f32(b: &mut GraphSpvBuilder, word: u32) -> [u32; 4] {
    let mut out = [0u32; 4];
    for (k, slot) in out.iter_mut().enumerate() {
        let sh_left = (3 - k as u32) * 8;
        let shifted = if sh_left > 0 {
            let c_sh = b.cu32(sh_left);
            b.shl(word, c_sh)
        } else {
            word
        };
        let bc = b.bitcast(b.i32_t, shifted);
        let ci24 = b.ci32(24);
        let s32 = b.ashr_i32(bc, ci24);
        *slot = b.s2f(s32);
    }
    out
}

pub fn build_embed_f16() -> Vec<u32> {
    let mut b = GraphSpvBuilder::new(
        "embed_f16",
        &[
            ("embed_f16", ElemKind::U32),
            ("token_ids", ElemKind::U32),
            ("out_x", ElemKind::F32),
            ("step_params", ElemKind::U32),
        ],
        5,
        &[],
    );
    let (lid, wg_x, wg_y) = b.ids();
    let hidden_size = b.read_pc(0);
    let vocab_size = b.read_pc(1);
    let use_token_ids = b.read_pc(2);
    let embed_scale_bits = b.read_pc(3);

    let c_ls = b.cu32(LOCAL_SIZE_X);
    let wg_off = b.mul(wg_x, c_ls);
    let pair = b.add(wg_off, lid);
    let c1 = b.cu32(1);
    let half_h = b.shr(hidden_size, c1);

    let in_bounds_cond = b.ult(pair, half_h);
    b.if_then(in_bounds_cond, |b| {
        let tok_var = b.var_u32(None);
        let c0_u = b.cu32(0);
        let use_ids_cond = b.ine(use_token_ids, c0_u);
        b.if_else(
            use_ids_cond,
            |b| {
                let tok = b.read_ssbo_u32(1, wg_y);
                b.store(tok_var, tok);
            },
            |b| {
                let c0 = b.cu32(0);
                let tok = b.read_ssbo_u32(3, c0);
                b.store(tok_var, tok);
            },
        );
        let tok = b.load(b.u32_t, tok_var);
        let raw_scale = b.bitcast(b.f32_t, embed_scale_bits);
        let c0_f = b.cf32(0.0);
        let scale_pos = b.fgt(raw_scale, c0_f);
        let c1_f = b.cf32(1.0);
        let scale = b.select(b.f32_t, scale_pos, raw_scale, c1_f);

        let c0_fa = b.cf32(0.0);
        let o0_var = b.var_f32(Some(c0_fa));
        let c0_fb = b.cf32(0.0);
        let o1_var = b.var_f32(Some(c0_fb));

        let valid_cond = b.ult(tok, vocab_size);
        b.if_then(valid_cond, |b| {
            let tok_off = b.mul(tok, half_h);
            let word_idx = b.add(tok_off, pair);
            let packed = b.read_ssbo_u32(0, word_idx);
            let (v0, v1) = b.unpack_half2x16(packed);
            let s0 = b.fmul(v0, scale);
            b.store(o0_var, s0);
            let s1 = b.fmul(v1, scale);
            b.store(o1_var, s1);
        });

        let row_off = b.mul(wg_y, hidden_size);
        let c1_sh = b.cu32(1);
        let pair2 = b.shl(pair, c1_sh);
        let out_base = b.add(row_off, pair2);
        let o0 = b.load(b.f32_t, o0_var);
        b.write_ssbo_f32(2, out_base, o0);
        let c1_o = b.cu32(1);
        let out1 = b.add(out_base, c1_o);
        let o1 = b.load(b.f32_t, o1_var);
        b.write_ssbo_f32(2, out1, o1);
    });

    emit_inst(&mut b.body, OP_RETURN, &[]);
    b.finalize()
}

pub fn build_rmsnorm() -> Vec<u32> {
    let mut b = GraphSpvBuilder::new(
        "rmsnorm",
        &[
            ("in_x", ElemKind::F32),
            ("weight", ElemKind::F32),
            ("out_y", ElemKind::F32),
        ],
        6,
        &[("red_sh", ElemKind::F32, LOCAL_SIZE_X)],
    );
    let (lid, wg_x, _) = b.ids();
    let num_rows = b.read_pc(0);
    let dim = b.read_pc(1);
    let eps_bits = b.read_pc(2);
    let eps = b.bitcast(b.f32_t, eps_bits);
    let w_mod_rows = b.read_pc(3);
    let row_stride = b.read_pc(4);
    let flags = b.read_pc(5);

    let cond_wg = b.ult(wg_x, num_rows);
    let c0_dim = b.cu32(0);
    let cond_dim = b.ugt(dim, c0_dim);
    let in_bounds_cond = b.land(cond_wg, cond_dim);

    b.if_then(in_bounds_cond, |b| {
        let c0_st = b.cu32(0);
        let st_zero = b.ieq(row_stride, c0_st);
        let stride = b.select(b.u32_t, st_zero, dim, row_stride);
        let row_base = b.mul(wg_x, stride);
        let c0_wb = b.cu32(0);
        let w_base_var = b.var_u32(Some(c0_wb));
        let c0_wm = b.cu32(0);
        let wm_nz = b.ine(w_mod_rows, c0_wm);
        b.if_then(wm_nz, |b| {
            let wm_idx = b.umod(wg_x, w_mod_rows);
            let wb = b.mul(wm_idx, dim);
            b.store(w_base_var, wb);
        });
        let w_base = b.load(b.u32_t, w_base_var);

        let c0_ss = b.cf32(0.0);
        let ss_var = b.var_f32(Some(c0_ss));

        let c_ls1 = b.cu32(LOCAL_SIZE_X);
        b.for_loop(lid, dim, c_ls1, |b, col| {
            let x_idx = b.add(row_base, col);
            let v = b.read_ssbo_f32(0, x_idx);
            let acc = b.load(b.f32_t, ss_var);
            let vv = b.fmul(v, v);
            let sum = b.fadd(acc, vv);
            b.store(ss_var, sum);
        });

        let ss_val = b.load(b.f32_t, ss_var);
        let total_ss = emit_tree_reduce_f32(b, "red_sh", lid, ss_val, |b, x, y| b.fadd(x, y));
        let dim_f = b.u2f(dim);
        let mean_sq = b.fdiv(total_ss, dim_f);
        let c1_f = b.cf32(1.0);
        let mean_eps = b.fadd(mean_sq, eps);
        let rms = b.sqrt(mean_eps);
        let inv_rms = b.fdiv(c1_f, rms);
        let c1_m = b.cu32(1);
        let f_bit = b.band(flags, c1_m);
        let c0_f = b.cu32(0);
        let skip_w = b.ine(f_bit, c0_f);

        let c_ls2 = b.cu32(LOCAL_SIZE_X);
        b.for_loop(lid, dim, c_ls2, |b, col| {
            let x_idx = b.add(row_base, col);
            let x_val = b.read_ssbo_f32(0, x_idx);
            let v = b.fmul(x_val, inv_rms);
            let val_var = b.var_f32(Some(v));
            let apply_w = b.lnot(skip_w);
            b.if_then(apply_w, |b| {
                let cur_v = b.load(b.f32_t, val_var);
                let w_idx = b.add(w_base, col);
                let w_val = b.read_ssbo_f32(1, w_idx);
                let scaled = b.fmul(cur_v, w_val);
                b.store(val_var, scaled);
            });
            let out_idx = b.add(row_base, col);
            let out_val = b.load(b.f32_t, val_var);
            b.write_ssbo_f32(2, out_idx, out_val);
        });
    });

    emit_inst(&mut b.body, OP_RETURN, &[]);
    b.finalize()
}

pub fn build_rope_kv8() -> Vec<u32> {
    let mut b = GraphSpvBuilder::new(
        "rope_kv8",
        &[
            ("q_buf", ElemKind::F32),
            ("k_buf", ElemKind::F32),
            ("v_buf", ElemKind::F32),
            ("inv_freq", ElemKind::F32),
            ("kv_k_i8", ElemKind::U32),
            ("kv_k_scale", ElemKind::F32),
            ("kv_v_i8", ElemKind::U32),
            ("kv_v_scale", ElemKind::F32),
            ("step_params", ElemKind::U32),
        ],
        8,
        &[
            ("vec_sh", ElemKind::F32, 512),
            ("red_sh", ElemKind::F32, LOCAL_SIZE_X),
        ],
    );
    let (lid, wg_x, wg_y) = b.ids();
    let num_q_heads = b.read_pc(0);
    let num_kv_heads = b.read_pc(1);
    let head_dim = b.read_pc(2);
    let rot_dim = b.read_pc(3);
    let flags = b.read_pc(4);
    let eps_bits = b.read_pc(5);
    let eps = b.bitcast(b.f32_t, eps_bits);
    let max_seq_len = b.read_pc(6);
    let kv_layer_offset_elems = b.read_pc(7);

    let total_heads = b.add(num_q_heads, num_kv_heads);

    let cond_wg = b.ult(wg_x, total_heads);
    let c0_hd = b.cu32(0);
    let cond_hd = b.ugt(head_dim, c0_hd);
    let in_bounds_cond = b.land(cond_wg, cond_hd);

    b.if_then(in_bounds_cond, |b| {
        let c1_sp = b.cu32(1);
        let start_pos = b.read_ssbo_u32(8, c1_sp);
        let pos = b.add(start_pos, wg_y);
        let pos_f = b.u2f(pos);

        let rot_lt_hd = b.ult(rot_dim, head_dim);
        let eff_rot = b.select(b.u32_t, rot_lt_hd, rot_dim, head_dim);
        let c1_hr = b.cu32(1);
        let half_r = b.shr(eff_rot, c1_hr);

        let c1_f1 = b.cu32(1);
        let f1_b = b.band(flags, c1_f1);
        let c0_f1 = b.cu32(0);
        let is_interleaved = b.ine(f1_b, c0_f1);

        let c2_f2 = b.cu32(2);
        let f2_b = b.band(flags, c2_f2);
        let c0_f2 = b.cu32(0);
        let do_vnorm = b.ine(f2_b, c0_f2);

        let c4_f4 = b.cu32(4);
        let f4_b = b.band(flags, c4_f4);
        let c0_f4 = b.cu32(0);
        let is_prop = b.ine(f4_b, c0_f4);

        let c1_ps = b.cu32(1);
        let hd_half = b.shr(head_dim, c1_ps);
        let pair_stride = b.select(b.u32_t, is_prop, hd_half, half_r);

        let emit_rope_pairs =
            |b: &mut GraphSpvBuilder, apply_fn: &dyn Fn(&mut GraphSpvBuilder, u32, u32, u32, u32)| {
                let c0_r = b.cu32(0);
                let has_rope = b.ugt(half_r, c0_r);
                b.if_then(has_rope, |b| {
                    let c_ls = b.cu32(LOCAL_SIZE_X);
                    b.for_loop(lid, half_r, c_ls, |b, p| {
                        let freq = b.read_ssbo_f32(3, p);
                        let angle = b.fmul(pos_f, freq);
                        let c = b.cos(angle);
                        let s = b.sin(angle);
                        let c1_a = b.cu32(1);
                        let p2_a = b.shl(p, c1_a);
                        let idx0 = b.select(b.u32_t, is_interleaved, p2_a, p);
                        let c1_b = b.cu32(1);
                        let p2_b = b.shl(p, c1_b);
                        let c1_c = b.cu32(1);
                        let p2_p1 = b.add(p2_b, c1_c);
                        let p_stride = b.add(p, pair_stride);
                        let idx1 = b.select(b.u32_t, is_interleaved, p2_p1, p_stride);
                        apply_fn(b, idx0, idx1, c, s);
                    });
                });
            };

        let is_q = b.ult(wg_x, num_q_heads);
        b.if_else(
            is_q,
            |b| {
                let q_row = b.mul(wg_y, num_q_heads);
                let q_head_idx = b.add(q_row, wg_x);
                let q_base = b.mul(q_head_idx, head_dim);
                emit_rope_pairs(b, &|b, idx0, idx1, c, s| {
                    let p0 = b.add(q_base, idx0);
                    let p1 = b.add(q_base, idx1);
                    let x0 = b.read_ssbo_f32(0, p0);
                    let x1 = b.read_ssbo_f32(0, p1);
                    let x0c = b.fmul(x0, c);
                    let x1s = b.fmul(x1, s);
                    let nx0 = b.fsub(x0c, x1s);
                    let x0s = b.fmul(x0, s);
                    let x1c = b.fmul(x1, c);
                    let nx1 = b.fadd(x0s, x1c);
                    b.write_ssbo_f32(0, p0, nx0);
                    b.write_ssbo_f32(0, p1, nx1);
                });
            },
            |b| {
                let kh = b.sub(wg_x, num_q_heads);
                let kv_row = b.mul(wg_y, num_kv_heads);
                let kv_head_idx = b.add(kv_row, kh);
                let k_base = b.mul(kv_head_idx, head_dim);

                let c_ls1 = b.cu32(LOCAL_SIZE_X);
                b.for_loop(lid, head_dim, c_ls1, |b, d| {
                    let k_idx = b.add(k_base, d);
                    let kv = b.read_ssbo_f32(1, k_idx);
                    b.write_wg_f32("vec_sh", d, kv);
                });
                b.barrier();

                emit_rope_pairs(b, &|b, idx0, idx1, c, s| {
                    let x0 = b.read_wg_f32("vec_sh", idx0);
                    let x1 = b.read_wg_f32("vec_sh", idx1);
                    let x0c = b.fmul(x0, c);
                    let x1s = b.fmul(x1, s);
                    let nx0 = b.fsub(x0c, x1s);
                    let x0s = b.fmul(x0, s);
                    let x1c = b.fmul(x1, c);
                    let nx1 = b.fadd(x0s, x1c);
                    b.write_wg_f32("vec_sh", idx0, nx0);
                    b.write_wg_f32("vec_sh", idx1, nx1);
                    let k0 = b.add(k_base, idx0);
                    b.write_ssbo_f32(1, k0, nx0);
                    let k1 = b.add(k_base, idx1);
                    b.write_ssbo_f32(1, k1, nx1);
                });
                b.barrier();

                let in_seq = b.ult(pos, max_seq_len);
                b.if_then(in_seq, |b| {
                    let c2_hw = b.cu32(2);
                    let head_words = b.shr(head_dim, c2_hw);
                    let pos_nkv = b.mul(pos, num_kv_heads);
                    let slot_head = b.add(pos_nkv, kh);
                    let c2_lo = b.cu32(2);
                    let lo_words = b.shr(kv_layer_offset_elems, c2_lo);
                    let slot_words = b.mul(slot_head, head_words);
                    let word_off = b.add(lo_words, slot_words);
                    let lo_scales = b.udiv(kv_layer_offset_elems, head_dim);
                    let scale_off = b.add(lo_scales, slot_head);

                    let quant_pack_vec_sh =
                        |b: &mut GraphSpvBuilder, i8_binding: usize, scale_binding: usize| {
                            let c0_am = b.cf32(0.0);
                            let amax_var = b.var_f32(Some(c0_am));

                            let c_ls2 = b.cu32(LOCAL_SIZE_X);
                            b.for_loop(lid, head_dim, c_ls2, |b, d| {
                                let vd = b.read_wg_f32("vec_sh", d);
                                let av = b.fabs(vd);
                                let cur_am = b.load(b.f32_t, amax_var);
                                let mx = b.fmax(cur_am, av);
                                b.store(amax_var, mx);
                            });

                            let amax_val = b.load(b.f32_t, amax_var);
                            let g_amax =
                                emit_tree_reduce_f32(b, "red_sh", lid, amax_val, |b, x, y| {
                                    b.fmax(x, y)
                                });
                            let c127_f = b.cf32(127.0);
                            let raw_sc = b.fdiv(g_amax, c127_f);
                            let c_eps = b.cf32(1e-8);
                            let scale = b.fmax(raw_sc, c_eps);
                            let c1_f = b.cf32(1.0);
                            let inv_scale = b.fdiv(c1_f, scale);
                            let c0_l0 = b.cu32(0);
                            let is_l0 = b.ieq(lid, c0_l0);
                            b.if_then(is_l0, |b| {
                                b.write_ssbo_f32(scale_binding, scale_off, scale);
                            });

                            let c_ls3 = b.cu32(LOCAL_SIZE_X);
                            b.for_loop(lid, head_words, c_ls3, |b, w| {
                                let c2_d4 = b.cu32(2);
                                let d4 = b.shl(w, c2_d4);
                                let v0 = b.read_wg_f32("vec_sh", d4);
                                let c1_v1 = b.cu32(1);
                                let i1 = b.add(d4, c1_v1);
                                let v1 = b.read_wg_f32("vec_sh", i1);
                                let c2_v2 = b.cu32(2);
                                let i2 = b.add(d4, c2_v2);
                                let v2 = b.read_wg_f32("vec_sh", i2);
                                let c3_v3 = b.cu32(3);
                                let i3 = b.add(d4, c3_v3);
                                let v3 = b.read_wg_f32("vec_sh", i3);
                                let packed = emit_quantize_i8x4_word(b, [v0, v1, v2, v3], inv_scale);
                                let out_w_idx = b.add(word_off, w);
                                b.write_ssbo_u32(i8_binding, out_w_idx, packed);
                            });
                        };

                    quant_pack_vec_sh(b, 4, 5);
                    b.barrier();

                    let c_ls4 = b.cu32(LOCAL_SIZE_X);
                    b.for_loop(lid, head_dim, c_ls4, |b, d| {
                        let v_idx = b.add(k_base, d);
                        let vv = b.read_ssbo_f32(2, v_idx);
                        b.write_wg_f32("vec_sh", d, vv);
                    });
                    b.barrier();

                    b.if_then(do_vnorm, |b| {
                        let c0_vs = b.cf32(0.0);
                        let vss_var = b.var_f32(Some(c0_vs));
                        let c_ls5 = b.cu32(LOCAL_SIZE_X);
                        b.for_loop(lid, head_dim, c_ls5, |b, d| {
                            let vv = b.read_wg_f32("vec_sh", d);
                            let cur_vss = b.load(b.f32_t, vss_var);
                            let vv2 = b.fmul(vv, vv);
                            let sum = b.fadd(cur_vss, vv2);
                            b.store(vss_var, sum);
                        });
                        let vss_val = b.load(b.f32_t, vss_var);
                        let tot_vss =
                            emit_tree_reduce_f32(b, "red_sh", lid, vss_val, |b, x, y| b.fadd(x, y));
                        let c1_f = b.cf32(1.0);
                        let hd_f = b.u2f(head_dim);
                        let mean_v = b.fdiv(tot_vss, hd_f);
                        let mean_ve = b.fadd(mean_v, eps);
                        let v_rms = b.sqrt(mean_ve);
                        let v_inv = b.fdiv(c1_f, v_rms);

                        let c_ls6 = b.cu32(LOCAL_SIZE_X);
                        b.for_loop(lid, head_dim, c_ls6, |b, d| {
                            let vd = b.read_wg_f32("vec_sh", d);
                            let nv = b.fmul(vd, v_inv);
                            b.write_wg_f32("vec_sh", d, nv);
                        });
                        b.barrier();
                    });

                    quant_pack_vec_sh(b, 6, 7);
                });
            },
        );
    });

    emit_inst(&mut b.body, OP_RETURN, &[]);
    b.finalize()
}

pub fn build_gqa_attn_kv8() -> Vec<u32> {
    let mut b = GraphSpvBuilder::new(
        "gqa_attn_kv8",
        &[
            ("q_buf", ElemKind::F32),
            ("kv_k_i8", ElemKind::U32),
            ("kv_k_scale", ElemKind::F32),
            ("kv_v_i8", ElemKind::U32),
            ("kv_v_scale", ElemKind::F32),
            ("out_buf", ElemKind::F32),
            ("step_params", ElemKind::U32),
        ],
        8,
        &[
            ("q_sh", ElemKind::F32, 256),
            ("acc_sh", ElemKind::F32, 256),
            ("red_sh", ElemKind::F32, LOCAL_SIZE_X),
        ],
    );
    let (lid, wg_x, wg_y) = b.ids();
    let num_q_heads = b.read_pc(0);
    let num_kv_heads = b.read_pc(1);
    let head_dim = b.read_pc(2);
    let sliding_window = b.read_pc(3);
    let attn_bits = b.read_pc(4);
    let attn_scale = b.bitcast(b.f32_t, attn_bits);
    let softcap_bits = b.read_pc(5);
    let softcap = b.bitcast(b.f32_t, softcap_bits);
    let max_seq_len = b.read_pc(6);

    let cond_wg = b.ult(wg_x, num_q_heads);
    let c0_ms = b.cu32(0);
    let cond_ms = b.ugt(max_seq_len, c0_ms);
    let c0_hd = b.cu32(0);
    let cond_hd = b.ugt(head_dim, c0_hd);
    let cond_mshd = b.land(cond_ms, cond_hd);
    let in_bounds_cond = b.land(cond_wg, cond_mshd);

    b.if_then(in_bounds_cond, |b| {
        let c1_sp = b.cu32(1);
        let sp = b.read_ssbo_u32(6, c1_sp);
        let raw_pos = b.add(sp, wg_y);
        let c1_mp = b.cu32(1);
        let max_pos = b.sub(max_seq_len, c1_mp);
        let pos_lt = b.ult(raw_pos, max_seq_len);
        let cur_pos = b.select(b.u32_t, pos_lt, raw_pos, max_pos);
        let qk_mul = b.mul(wg_x, num_kv_heads);
        let kv_head = b.udiv(qk_mul, num_q_heads);
        let q_row = b.mul(wg_y, num_q_heads);
        let q_head_idx = b.add(q_row, wg_x);
        let q_base = b.mul(q_head_idx, head_dim);
        let c2_hw = b.cu32(2);
        let head_words = b.shr(head_dim, c2_hw);
        let c0_sc = b.cf32(0.0);
        let has_softcap = b.fgt(softcap, c0_sc);

        let c1_cl = b.cu32(1);
        let cur_len = b.add(cur_pos, c1_cl);
        let c0_sw = b.cu32(0);
        let sw_pos = b.ugt(sliding_window, c0_sw);
        let len_gt_sw = b.ugt(cur_len, sliding_window);
        let use_swa = b.land(sw_pos, len_gt_sw);
        let sw_start = b.sub(cur_len, sliding_window);
        let c0_ts = b.cu32(0);
        let t_start = b.select(b.u32_t, use_swa, sw_start, c0_ts);

        let c_ls1 = b.cu32(LOCAL_SIZE_X);
        b.for_loop(lid, head_dim, c_ls1, |b, d| {
            let q_idx = b.add(q_base, d);
            let qv = b.read_ssbo_f32(0, q_idx);
            b.write_wg_f32("q_sh", d, qv);
            let c0_acc = b.cf32(0.0);
            b.write_wg_f32("acc_sh", d, c0_acc);
        });
        b.barrier();

        let c0_m = b.cf32(0.0);
        let m_var = b.var_f32(Some(c0_m));
        let c0_l = b.cf32(0.0);
        let l_var = b.var_f32(Some(c0_l));

        let c1_step = b.cu32(1);
        b.for_loop(t_start, cur_len, c1_step, |b, t| {
            let t_nkv = b.mul(t, num_kv_heads);
            let slot_head = b.add(t_nkv, kv_head);
            let word_base = b.mul(slot_head, head_words);
            let c0_dot = b.cf32(0.0);
            let dot_var = b.var_f32(Some(c0_dot));

            let c_ls2 = b.cu32(LOCAL_SIZE_X);
            b.for_loop(lid, head_words, c_ls2, |b, w| {
                let k_idx = b.add(word_base, w);
                let kw = b.read_ssbo_u32(1, k_idx);
                let [k0, k1, k2, k3] = emit_unpack_i8x4_f32(b, kw);
                let c2_d4 = b.cu32(2);
                let d4 = b.shl(w, c2_d4);
                let q0 = b.read_wg_f32("q_sh", d4);
                let c1_q = b.cu32(1);
                let i1 = b.add(d4, c1_q);
                let q1 = b.read_wg_f32("q_sh", i1);
                let c2_q = b.cu32(2);
                let i2 = b.add(d4, c2_q);
                let q2 = b.read_wg_f32("q_sh", i2);
                let c3_q = b.cu32(3);
                let i3 = b.add(d4, c3_q);
                let q3 = b.read_wg_f32("q_sh", i3);
                let p0 = b.fmul(q0, k0);
                let p1 = b.fmul(q1, k1);
                let s01 = b.fadd(p0, p1);
                let p2 = b.fmul(q2, k2);
                let p3 = b.fmul(q3, k3);
                let s23 = b.fadd(p2, p3);
                let part = b.fadd(s01, s23);
                let cur_dot = b.load(b.f32_t, dot_var);
                let next_dot = b.fadd(cur_dot, part);
                b.store(dot_var, next_dot);
            });

            let dot_val = b.load(b.f32_t, dot_var);
            let dot_sum = emit_tree_reduce_f32(b, "red_sh", lid, dot_val, |b, x, y| b.fadd(x, y));
            let k_scale = b.read_ssbo_f32(2, slot_head);
            let dot_k = b.fmul(dot_sum, k_scale);
            let raw_score = b.fmul(dot_k, attn_scale);
            let score_var = b.var_f32(Some(raw_score));
            b.if_then(has_softcap, |b| {
                let cur_s = b.load(b.f32_t, score_var);
                let ratio = b.fdiv(cur_s, softcap);
                let th = emit_safe_tanh(b, ratio);
                let capped = b.fmul(softcap, th);
                b.store(score_var, capped);
            });
            let score = b.load(b.f32_t, score_var);

            let c0_al = b.cf32(0.0);
            let alpha_var = b.var_f32(Some(c0_al));
            let c1_pv = b.cf32(1.0);
            let p_var = b.var_f32(Some(c1_pv));

            let is_first = b.ieq(t, t_start);
            b.if_else(
                is_first,
                |b| {
                    b.store(m_var, score);
                    let c1_l = b.cf32(1.0);
                    b.store(l_var, c1_l);
                    let c0_a = b.cf32(0.0);
                    b.store(alpha_var, c0_a);
                    let c1_p = b.cf32(1.0);
                    b.store(p_var, c1_p);
                },
                |b| {
                    let m_old = b.load(b.f32_t, m_var);
                    let m_new = b.fmax(m_old, score);
                    let dm = b.fsub(m_old, m_new);
                    let alpha = b.exp(dm);
                    let ds = b.fsub(score, m_new);
                    let p = b.exp(ds);
                    b.store(m_var, m_new);
                    let cur_l = b.load(b.f32_t, l_var);
                    let la = b.fmul(cur_l, alpha);
                    let next_l = b.fadd(la, p);
                    b.store(l_var, next_l);
                    b.store(alpha_var, alpha);
                    b.store(p_var, p);
                },
            );

            let alpha = b.load(b.f32_t, alpha_var);
            let p = b.load(b.f32_t, p_var);
            let v_scale = b.read_ssbo_f32(4, slot_head);
            let bv = b.fmul(p, v_scale);

            let c_ls3 = b.cu32(LOCAL_SIZE_X);
            b.for_loop(lid, head_words, c_ls3, |b, w| {
                let v_idx = b.add(word_base, w);
                let vw = b.read_ssbo_u32(3, v_idx);
                let vs = emit_unpack_i8x4_f32(b, vw);
                let c2_d4 = b.cu32(2);
                let d4 = b.shl(w, c2_d4);
                for (j, &vj) in vs.iter().enumerate() {
                    let idx = if j == 0 {
                        d4
                    } else {
                        let cj = b.cu32(j as u32);
                        b.add(d4, cj)
                    };
                    let cur_a = b.read_wg_f32("acc_sh", idx);
                    let aa = b.fmul(cur_a, alpha);
                    let bvv = b.fmul(bv, vj);
                    let next_a = b.fadd(aa, bvv);
                    b.write_wg_f32("acc_sh", idx, next_a);
                }
            });
            b.barrier();
        });

        let l_fin = b.load(b.f32_t, l_var);
        let c0_lf = b.cf32(0.0);
        let l_pos = b.fgt(l_fin, c0_lf);
        let c1_lf = b.cf32(1.0);
        let inv_l_div = b.fdiv(c1_lf, l_fin);
        let c0_lz = b.cf32(0.0);
        let inv_l = b.select(b.f32_t, l_pos, inv_l_div, c0_lz);

        let c_ls4 = b.cu32(LOCAL_SIZE_X);
        b.for_loop(lid, head_dim, c_ls4, |b, d| {
            let acc_d = b.read_wg_f32("acc_sh", d);
            let val = b.fmul(acc_d, inv_l);
            let out_idx = b.add(q_base, d);
            b.write_ssbo_f32(5, out_idx, val);
        });
    });

    emit_inst(&mut b.body, OP_RETURN, &[]);
    b.finalize()
}

pub fn build_act_mul() -> Vec<u32> {
    let mut b = GraphSpvBuilder::new(
        "act_mul",
        &[
            ("gate_buf", ElemKind::F32),
            ("up_buf", ElemKind::F32),
            ("out_buf", ElemKind::F32),
        ],
        4,
        &[],
    );
    let (lid, wg_x, _) = b.ids();
    let n_elems = b.read_pc(0);
    let act_kind = b.read_pc(1);
    let lim_bits = b.read_pc(2);
    let lim = b.bitcast(b.f32_t, lim_bits);

    let c_ls = b.cu32(LOCAL_SIZE_X);
    let wg_off = b.mul(wg_x, c_ls);
    let idx = b.add(wg_off, lid);

    let in_bounds_cond = b.ult(idx, n_elems);
    b.if_then(in_bounds_cond, |b| {
        let g_raw = b.read_ssbo_f32(0, idx);
        let u_raw = b.read_ssbo_f32(1, idx);
        let c0_lim = b.cf32(0.0);
        let has_lim = b.fgt(lim, c0_lim);
        let g_min = b.fmin(g_raw, lim);
        let g = b.select(b.f32_t, has_lim, g_min, g_raw);
        let neg_lim = b.fneg(lim);
        let u_clamped = b.fclamp(u_raw, neg_lim, lim);
        let u = b.select(b.f32_t, has_lim, u_clamped, u_raw);

        let c0_o = b.cf32(0.0);
        let out_var = b.var_f32(Some(c0_o));

        let cases: Vec<(u32, CaseFn<'_>)> = vec![
            (
                0,
                Box::new(move |b| {
                    let sig = emit_safe_sigmoid(b, g);
                    let c_n80 = b.cf32(-80.0);
                    let is_under = b.flt(g, c_n80);
                    let c0 = b.cf32(0.0);
                    let g_sig = b.fmul(g, sig);
                    let silu = b.select(b.f32_t, is_under, c0, g_sig);
                    let out = b.fmul(silu, u);
                    b.store(out_var, out);
                }),
            ),
            (
                1,
                Box::new(move |b| {
                    let g2 = b.fmul(g, g);
                    let g3 = b.fmul(g, g2);
                    let c_k0 = b.cf32(0.7978845608028654);
                    let c_k1 = b.cf32(0.044715);
                    let k1_g3 = b.fmul(c_k1, g3);
                    let g_plus = b.fadd(g, k1_g3);
                    let inner = b.fmul(c_k0, g_plus);
                    let th = emit_safe_tanh(b, inner);
                    let c05 = b.cf32(0.5);
                    let half_g = b.fmul(c05, g);
                    let c1 = b.cf32(1.0);
                    let one_th = b.fadd(c1, th);
                    let gelu_raw = b.fmul(half_g, one_th);
                    let c_n20 = b.cf32(-20.0);
                    let is_under = b.flt(g, c_n20);
                    let c0 = b.cf32(0.0);
                    let gelu = b.select(b.f32_t, is_under, c0, gelu_raw);
                    let out = b.fmul(gelu, u);
                    b.store(out_var, out);
                }),
            ),
            (
                2,
                Box::new(move |b| {
                    let c1702 = b.cf32(1.702);
                    let x = b.fmul(c1702, g);
                    let sig = emit_safe_sigmoid(b, x);
                    let c_n80 = b.cf32(-80.0);
                    let is_under = b.flt(x, c_n80);
                    let c0 = b.cf32(0.0);
                    let g_sig = b.fmul(g, sig);
                    let act = b.select(b.f32_t, is_under, c0, g_sig);
                    let c1 = b.cf32(1.0);
                    let u_p1 = b.fadd(u, c1);
                    let out = b.fmul(act, u_p1);
                    b.store(out_var, out);
                }),
            ),
        ];

        b.switch_cases(act_kind, cases);
        let out_val = b.load(b.f32_t, out_var);
        b.write_ssbo_f32(2, idx, out_val);
    });

    emit_inst(&mut b.body, OP_RETURN, &[]);
    b.finalize()
}

pub fn build_elem_ops() -> Vec<u32> {
    let mut b = GraphSpvBuilder::new(
        "elem_ops",
        &[("dst", ElemKind::F32), ("src", ElemKind::F32)],
        6,
        &[],
    );
    let (lid, wg_x, _) = b.ids();
    let num_rows = b.read_pc(0);
    let dim = b.read_pc(1);
    let mode = b.read_pc(2);
    let s0_bits = b.read_pc(3);
    let scale0 = b.bitcast(b.f32_t, s0_bits);
    let s1_bits = b.read_pc(4);
    let scale1 = b.bitcast(b.f32_t, s1_bits);
    let src_row_offset = b.read_pc(5);

    let total = b.mul(num_rows, dim);
    let c_ls = b.cu32(LOCAL_SIZE_X);
    let wg_off = b.mul(wg_x, c_ls);
    let i = b.add(wg_off, lid);

    let in_bounds_cond = b.ult(i, total);
    b.if_then(in_bounds_cond, |b| {
        let cases: Vec<(u32, CaseFn<'_>)> = vec![
            (
                0,
                Box::new(move |b| {
                    let d = b.read_ssbo_f32(0, i);
                    let s = b.read_ssbo_f32(1, i);
                    let ds0 = b.fmul(d, scale0);
                    let ss1 = b.fmul(s, scale1);
                    let sum = b.fadd(ds0, ss1);
                    b.write_ssbo_f32(0, i, sum);
                }),
            ),
            (
                1,
                Box::new(move |b| {
                    let col = b.umod(i, dim);
                    let d = b.read_ssbo_f32(0, i);
                    let s = b.read_ssbo_f32(1, col);
                    let sum = b.fadd(d, s);
                    b.write_ssbo_f32(0, i, sum);
                }),
            ),
            (
                2,
                Box::new(move |b| {
                    let c0_f = b.cf32(0.0);
                    let pos = b.fgt(scale0, c0_f);
                    b.if_then(pos, |b| {
                        let d = b.read_ssbo_f32(0, i);
                        let ratio = b.fdiv(d, scale0);
                        let th = emit_safe_tanh(b, ratio);
                        let capped = b.fmul(scale0, th);
                        b.write_ssbo_f32(0, i, capped);
                    });
                }),
            ),
            (
                3,
                Box::new(move |b| {
                    let s_row = b.mul(src_row_offset, dim);
                    let s_idx = b.add(s_row, i);
                    let s_val = b.read_ssbo_f32(1, s_idx);
                    b.write_ssbo_f32(0, i, s_val);
                }),
            ),
        ];
        b.switch_cases(mode, cases);
    });

    emit_inst(&mut b.body, OP_RETURN, &[]);
    b.finalize()
}

pub fn build_argmax() -> Vec<u32> {
    let mut b = GraphSpvBuilder::new(
        "argmax",
        &[("logits", ElemKind::F32), ("out_argmax", ElemKind::U32)],
        2,
        &[
            ("wg_val", ElemKind::F32, LOCAL_SIZE_X),
            ("wg_idx", ElemKind::U32, LOCAL_SIZE_X),
        ],
    );
    let (lid, _, _) = b.ids();
    let vocab_size = b.read_pc(0);

    let sentinel = b.cu32(0xFFFF_FFFF);
    let c0_f = b.cf32(0.0);
    let best_val_var = b.var_f32(Some(c0_f));
    let best_idx_var = b.var_u32(Some(sentinel));

    let c_ls = b.cu32(LOCAL_SIZE_X);
    b.for_loop(lid, vocab_size, c_ls, |b, i| {
        let v = b.read_ssbo_f32(0, i);
        let nan = b.is_nan(v);
        let not_nan = b.lnot(nan);

        b.if_then(not_nan, |b| {
            let cur_v = b.load(b.f32_t, best_val_var);
            let cur_i = b.load(b.u32_t, best_idx_var);
            let is_sent = b.ieq(cur_i, sentinel);
            let gt = b.fgt(v, cur_v);
            let eq = b.feq(v, cur_v);
            let idx_lt = b.ult(i, cur_i);
            let tie = b.land(eq, idx_lt);
            let gt_or_tie = b.lor(gt, tie);
            let better = b.lor(is_sent, gt_or_tie);

            b.if_then(better, |b| {
                b.store(best_val_var, v);
                b.store(best_idx_var, i);
            });
        });
    });

    let best_v = b.load(b.f32_t, best_val_var);
    b.write_wg_f32("wg_val", lid, best_v);
    let best_i = b.load(b.u32_t, best_idx_var);
    b.write_wg_u32("wg_idx", lid, best_i);
    b.barrier();

    let c16 = b.cu32(16);
    let stride_var = b.var_u32(Some(c16));

    b.while_gt0(
        stride_var,
        |b, stride| {
            let cond = b.ult(lid, stride);
            b.if_then(cond, |b| {
                let other_slot = b.add(lid, stride);
                let mv = b.read_wg_f32("wg_val", lid);
                let mi = b.read_wg_u32("wg_idx", lid);
                let ov = b.read_wg_f32("wg_val", other_slot);
                let oi = b.read_wg_u32("wg_idx", other_slot);

                let oi_valid = b.ine(oi, sentinel);
                let mi_sent = b.ieq(mi, sentinel);
                let ov_gt = b.fgt(ov, mv);
                let ov_eq = b.feq(ov, mv);
                let oi_lt = b.ult(oi, mi);
                let tie = b.land(ov_eq, oi_lt);
                let gt_or_tie = b.lor(ov_gt, tie);
                let better = b.lor(mi_sent, gt_or_tie);
                let take_other = b.land(oi_valid, better);

                b.if_then(take_other, |b| {
                    b.write_wg_f32("wg_val", lid, ov);
                    b.write_wg_u32("wg_idx", lid, oi);
                });
            });
            b.barrier();
        },
        |b, cur| {
            let c1 = b.cu32(1);
            b.shr(cur, c1)
        },
    );

    let c0_l0 = b.cu32(0);
    let is_l0 = b.ieq(lid, c0_l0);
    b.if_then(is_l0, |b| {
        let c0_wg = b.cu32(0);
        let winner = b.read_wg_u32("wg_idx", c0_wg);
        let is_sent = b.ieq(winner, sentinel);
        let c0_def = b.cu32(0);
        let final_idx = b.select(b.u32_t, is_sent, c0_def, winner);
        let c0_out = b.cu32(0);
        b.write_ssbo_u32(1, c0_out, final_idx);
    });

    emit_inst(&mut b.body, OP_RETURN, &[]);
    b.finalize()
}

pub fn generate_graph_modules() -> BTreeMap<&'static str, Vec<u32>> {
    let mut map = BTreeMap::new();
    map.insert("embed_f16", build_embed_f16());
    map.insert("rmsnorm", build_rmsnorm());
    map.insert("rope_kv8", build_rope_kv8());
    map.insert("gqa_attn_kv8", build_gqa_attn_kv8());
    map.insert("act_mul", build_act_mul());
    map.insert("elem_ops", build_elem_ops());
    map.insert("argmax", build_argmax());
    map
}
