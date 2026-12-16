//! Qwen3.5 Gated DeltaNet (GDN) single-token recurrent step.

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::scheduler::kv_pool::GdnLayerState;

use super::ops::{safe_sigmoid, safe_silu};
use super::types::{DecodeScratch, GdnLayer};

pub(super) fn run_gdn_step(
    device: &HalDevice,
    gdn: &GdnLayer,
    state: &mut GdnLayerState,
    rms_norm_eps: f32,
    output_gate_sigmoid: bool,
    v_heads_tiled: bool,
    scratch: &mut DecodeScratch,
) -> Result<(), InferError> {
    let h = scratch.norm_x.len();
    let d = gdn.dims;
    let key_dim = d.key_dim();
    let val_dim = d.val_dim();
    let conv_dim = d.conv_dim();
    let ck = d.conv_kernel;
    let state_len = ck.saturating_sub(1);

    gdn.in_proj_qkv
        .forward_vec(device, &scratch.norm_x, &mut scratch.gdn_qkv[..conv_dim])?;
    gdn.in_proj_z
        .forward_vec(device, &scratch.norm_x, &mut scratch.gdn_z[..val_dim])?;
    gdn.in_proj_a
        .forward_vec(device, &scratch.norm_x, &mut scratch.gdn_a[..d.num_v_heads])?;
    gdn.in_proj_b
        .forward_vec(device, &scratch.norm_x, &mut scratch.gdn_b[..d.num_v_heads])?;

    for c in 0..conv_dim {
        let x_new = scratch.gdn_qkv[c];
        let w = &gdn.conv1d_weight[c * ck..(c + 1) * ck];
        let sum = if ck == 0 {
            x_new
        } else if state_len == 0 {
            x_new * w[0]
        } else {
            let st = &mut state.conv_state[c * state_len..(c + 1) * state_len];
            let mut acc = x_new * w[state_len];
            for t in 0..state_len {
                acc += st[t] * w[t];
            }
            for t in 0..state_len - 1 {
                st[t] = st[t + 1];
            }
            st[state_len - 1] = x_new;
            acc
        };
        scratch.gdn_qkv[c] = safe_silu(sum);
    }

    let kh_cnt = d.num_k_heads;
    let kd = d.k_head_dim;
    let vh_cnt = d.num_v_heads;
    let vd = d.v_head_dim;
    let heads_per_k = (vh_cnt / kh_cnt.max(1)).max(1);
    let q_norm = &mut scratch.gdn_q_norm[..kd];
    let k_norm = &mut scratch.gdn_k_norm[..kd];

    for vh in 0..vh_cnt {
        let kh = if v_heads_tiled {
            vh % kh_cnt.max(1)
        } else {
            vh / heads_per_k
        };
        let q_sl = &scratch.gdn_qkv[kh * kd..(kh + 1) * kd];
        let k_sl = &scratch.gdn_qkv[key_dim + kh * kd..key_dim + (kh + 1) * kd];
        let v_sl = &scratch.gdn_qkv[2 * key_dim + vh * vd..2 * key_dim + (vh + 1) * vd];

        let sq: f32 = q_sl.iter().map(|v| v * v).sum();
        let sk: f32 = k_sl.iter().map(|v| v * v).sum();
        let q_scale = 1.0 / (sq + 1e-6).sqrt() / (kd as f32).sqrt();
        let k_scale = 1.0 / (sk + 1e-6).sqrt();
        for k_idx in 0..kd {
            q_norm[k_idx] = q_sl[k_idx] * q_scale;
            k_norm[k_idx] = k_sl[k_idx] * k_scale;
        }

        let x_sp = scratch.gdn_a[vh] + gdn.dt_bias[vh];
        let sp = if x_sp > 20.0 {
            x_sp
        } else {
            (1.0 + x_sp.exp()).ln()
        };
        let g = -gdn.a_log[vh].exp() * sp;
        let decay = g.exp();
        let beta = safe_sigmoid(scratch.gdn_b[vh]);

        let s_mat = &mut state.ssm_state[vh * kd * vd..(vh + 1) * kd * vd];
        for (v, &v_val) in v_sl.iter().enumerate().take(vd) {
            let mut kv_mem = 0.0f32;
            for (k, &kn) in k_norm.iter().enumerate().take(kd) {
                let idx = k * vd + v;
                s_mat[idx] *= decay;
                kv_mem += s_mat[idx] * kn;
            }
            let delta = (v_val - kv_mem) * beta;
            let mut ov = 0.0f32;
            for (k, (&kn, &qn)) in k_norm.iter().zip(q_norm.iter()).enumerate().take(kd) {
                let idx = k * vd + v;
                s_mat[idx] += kn * delta;
                ov += s_mat[idx] * qn;
            }
            scratch.gdn_out[vh * vd + v] = ov;
        }

        let out_h = &mut scratch.gdn_out[vh * vd..(vh + 1) * vd];
        let norm_tmp = &mut scratch.gdn_norm_tmp[..vd];
        device.rmsnorm_f32(out_h, &gdn.norm_weight, rms_norm_eps, norm_tmp)?;
        let zh = &scratch.gdn_z[vh * vd..(vh + 1) * vd];
        for idx in 0..vd {
            let gate = if output_gate_sigmoid {
                safe_sigmoid(zh[idx])
            } else {
                safe_silu(zh[idx])
            };
            out_h[idx] = norm_tmp[idx] * gate;
        }
    }

    gdn.out_proj
        .forward_vec(device, &scratch.gdn_out[..val_dim], &mut scratch.o_buf)?;
    for i in 0..h {
        scratch.x[i] += scratch.o_buf[i];
    }
    Ok(())
}
