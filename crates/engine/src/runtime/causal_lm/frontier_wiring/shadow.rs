//! Per-request state containers and bit-exact `ShadowSlot` capture/restore for frontier primitives.

use std::collections::HashMap;
use std::sync::{Mutex, MutexGuard};

use prism_hal::HalDevice;

use crate::error::InferError;
use crate::runtime::frontier::{DSparkShadow, DSparkState, EngramRequestState, EngramShadow};
use crate::runtime::mamba2::{Mamba2LayerState, Mamba2Scratch, Mamba2StateShadow};
use crate::runtime::mla::dsa::DsaIndexerCache;
use crate::runtime::mla::{MlaCacheSnapshot, MlaLatentCache};

use super::super::qwen4::{MtpDraftShadow, QsaIndexerShadow, QsaIndexerState, Qwen4MtpHead};
use super::FrontierRuntimeState;

pub(super) struct MlaReqEntry {
    pub(super) layers: Vec<Option<(MlaLatentCache, Option<DsaIndexerCache>)>>,
}

pub(super) struct Mamba2ReqEntry {
    pub(super) layer_to_slot: Vec<Option<usize>>,
    pub(super) states: Vec<Mamba2LayerState>,
    pub(super) scratch: Mamba2Scratch,
}

/// Bit-exact rollback snapshot for all per-request Phase 2C frontier states.
#[derive(Debug, Clone)]
pub(in crate::runtime::causal_lm) struct FrontierRequestShadow {
    mla: Vec<Option<(MlaCacheSnapshot, Option<usize>)>>,
    mamba2: Option<Mamba2StateShadow>,
    qsa: Vec<Option<QsaIndexerShadow>>,
    engram: Vec<Option<EngramShadow>>,
    dspark: Option<DSparkShadow>,
    mtp: Option<MtpDraftShadow>,
}

impl FrontierRequestShadow {
    pub(in crate::runtime::causal_lm) fn has_recurrent_or_sparse(&self) -> bool {
        self.mla.iter().any(Option::is_some)
            || self.mamba2.is_some()
            || self.qsa.iter().any(Option::is_some)
            || self.engram.iter().any(Option::is_some)
    }
}

pub(super) fn lock_unpoison<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    match mutex.lock() {
        Ok(g) => g,
        Err(poisoned) => poisoned.into_inner(),
    }
}

pub(super) fn lock_checked<'a, T>(
    mutex: &'a Mutex<HashMap<u64, T>>,
    label: &str,
) -> Result<MutexGuard<'a, HashMap<u64, T>>, InferError> {
    mutex
        .lock()
        .map_err(|_| InferError::InvalidRequest(format!("frontier {label} lock poisoned")))
}

impl FrontierRuntimeState {
    pub(in crate::runtime::causal_lm) fn capture_shadow(
        &self,
        req_id: u64,
        pos: usize,
        mtp_head: Option<&Qwen4MtpHead>,
        norm_x: &[f32],
        anchor_token: u32,
    ) -> FrontierRequestShadow {
        let mla = lock_unpoison(&self.mla_caches)
            .get(&req_id)
            .map(|entry| {
                entry
                    .layers
                    .iter()
                    .map(|opt| {
                        opt.as_ref().map(|(c, ic)| {
                            (c.snapshot(), ic.as_ref().map(DsaIndexerCache::seq_len))
                        })
                    })
                    .collect()
            })
            .unwrap_or_default();
        let mamba2 = lock_unpoison(&self.mamba2_states)
            .get(&req_id)
            .map(|entry| Mamba2StateShadow::capture(pos, &entry.states));
        let qsa = lock_unpoison(&self.qsa_states)
            .get(&req_id)
            .map(|vec| {
                vec.iter()
                    .map(|opt| opt.as_ref().map(QsaIndexerState::capture))
                    .collect()
            })
            .unwrap_or_default();
        let engram = lock_unpoison(&self.engram_states)
            .get(&req_id)
            .map(|vec| {
                vec.iter()
                    .map(|opt| opt.as_ref().map(EngramRequestState::capture_shadow))
                    .collect()
            })
            .unwrap_or_default();
        let dspark = lock_unpoison(&self.dspark_states)
            .get(&req_id)
            .map(DSparkState::capture_shadow);
        let mtp = mtp_head
            .filter(|_| !norm_x.is_empty())
            .map(|_| Qwen4MtpHead::capture_shadow(norm_x, anchor_token, pos));

        FrontierRequestShadow {
            mla,
            mamba2,
            qsa,
            engram,
            dspark,
            mtp,
        }
    }

    pub(in crate::runtime::causal_lm) fn restore_shadow(
        &self,
        device: &HalDevice,
        req_id: u64,
        shadow: &FrontierRequestShadow,
        mtp_head: Option<&Qwen4MtpHead>,
        norm_x: &mut [f32],
    ) -> Result<(), InferError> {
        if !shadow.mla.is_empty() {
            let mut guard = lock_checked(&self.mla_caches, "mla_caches")?;
            let entry = guard.get_mut(&req_id).ok_or_else(|| {
                InferError::InvalidArtifact("missing MLA state during rollback".to_owned())
            })?;
            for (slot, snap_opt) in entry.layers.iter_mut().zip(shadow.mla.iter()) {
                if let (Some((mla_c, idx_c)), Some((snap, idx_len))) = (slot.as_mut(), snap_opt) {
                    mla_c.restore(device, snap)?;
                    if let (Some(ic), Some(tlen)) = (idx_c.as_mut(), idx_len) {
                        ic.rollback_to(device, *tlen)?;
                    }
                }
            }
        }
        if let Some(m2_shadow) = &shadow.mamba2 {
            let mut guard = lock_checked(&self.mamba2_states, "mamba2_states")?;
            let entry = guard.get_mut(&req_id).ok_or_else(|| {
                InferError::InvalidArtifact("missing Mamba-2 state during rollback".to_owned())
            })?;
            m2_shadow.restore(&mut entry.states)?;
        }
        if !shadow.qsa.is_empty() {
            let mut guard = lock_checked(&self.qsa_states, "qsa_states")?;
            let states = guard.get_mut(&req_id).ok_or_else(|| {
                InferError::InvalidArtifact("missing QSA state during rollback".to_owned())
            })?;
            for (dst_opt, src_opt) in states.iter_mut().zip(shadow.qsa.iter()) {
                if let (Some(dst), Some(src)) = (dst_opt.as_mut(), src_opt) {
                    dst.restore(src);
                }
            }
        }
        if !shadow.engram.is_empty() {
            let mut guard = lock_checked(&self.engram_states, "engram_states")?;
            let states = guard.get_mut(&req_id).ok_or_else(|| {
                InferError::InvalidArtifact("missing Engram state during rollback".to_owned())
            })?;
            for (dst_opt, src_opt) in states.iter_mut().zip(shadow.engram.iter()) {
                if let (Some(dst), Some(src)) = (dst_opt.as_mut(), src_opt) {
                    dst.rollback_shadow(src)?;
                }
            }
        }
        if let Some(ds_shadow) = &shadow.dspark {
            let mut guard = lock_checked(&self.dspark_states, "dspark_states")?;
            if let Some(st) = guard.get_mut(&req_id) {
                st.rollback_shadow(ds_shadow);
            }
        }
        if let (Some(_), Some(mtp_shadow)) = (mtp_head, &shadow.mtp)
            && !norm_x.is_empty()
        {
            let _ = Qwen4MtpHead::restore_shadow(mtp_shadow, norm_x)?;
        }
        Ok(())
    }
}
