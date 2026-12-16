//! Versioned per-layer KV snapshot header codec and lossless block-level prefix slicing.

use crate::error::InferError;

use super::LayerKvCache;

const KV_SNAP_MAGIC_0: u32 = 0x5052_4B56;
const KV_SNAP_MAGIC_1: u32 = 0x5631_534E;
const KV_SNAP_TAG_MASK: u32 = 0xFFFF_0000;
const KV_SNAP_TAG_VAL: u32 = 0x3F80_0000;
const KV_SNAP_HEADER_BASE_LEN: usize = 6;
const KV_SNAP_LAYER_META_LEN: usize = 6;

#[derive(Debug, Clone, Copy)]
struct KvSnapshotLayerMeta {
    kv_dim: usize,
    sliding_window: usize,
    tokens: usize,
}

struct KvSnapshotHeader {
    tokens: usize,
    layers: Vec<KvSnapshotLayerMeta>,
    payload_offset: usize,
}

#[inline]
fn push_snap_u32(out: &mut Vec<f32>, val: u32) {
    let hi = KV_SNAP_TAG_VAL | (val >> 16);
    let lo = KV_SNAP_TAG_VAL | (val & 0xFFFF);
    out.push(f32::from_bits(hi));
    out.push(f32::from_bits(lo));
}

#[inline]
fn decode_snap_u32(slice: &[f32]) -> Option<u32> {
    if slice.len() < 2 {
        return None;
    }
    let hi_bits = slice[0].to_bits();
    let lo_bits = slice[1].to_bits();
    if (hi_bits & KV_SNAP_TAG_MASK) != KV_SNAP_TAG_VAL
        || (lo_bits & KV_SNAP_TAG_MASK) != KV_SNAP_TAG_VAL
    {
        return None;
    }
    Some(((hi_bits & 0xFFFF) << 16) | (lo_bits & 0xFFFF))
}

fn parse_kv_snapshot_header(snap: &[f32]) -> Option<KvSnapshotHeader> {
    if snap.len() < KV_SNAP_HEADER_BASE_LEN
        || snap[0].to_bits() != KV_SNAP_MAGIC_0
        || snap[1].to_bits() != KV_SNAP_MAGIC_1
    {
        return None;
    }
    let num_layers = decode_snap_u32(&snap[2..4])? as usize;
    let tokens = decode_snap_u32(&snap[4..6])? as usize;
    if num_layers == 0 || tokens == 0 {
        return None;
    }
    let meta_len = num_layers.checked_mul(KV_SNAP_LAYER_META_LEN)?;
    let payload_offset = KV_SNAP_HEADER_BASE_LEN.checked_add(meta_len)?;
    if snap.len() < payload_offset {
        return None;
    }
    let mut layers = Vec::with_capacity(num_layers);
    let mut total_payload = 0usize;
    for idx in 0..num_layers {
        let base = KV_SNAP_HEADER_BASE_LEN + idx * KV_SNAP_LAYER_META_LEN;
        let kv_dim = decode_snap_u32(&snap[base..base + 2])? as usize;
        let sliding_window = decode_snap_u32(&snap[base + 2..base + 4])? as usize;
        let layer_tokens = decode_snap_u32(&snap[base + 4..base + 6])? as usize;
        if kv_dim == 0 || layer_tokens == 0 || layer_tokens > tokens {
            return None;
        }
        let retained = if sliding_window > 0 {
            layer_tokens.min(sliding_window)
        } else {
            layer_tokens
        };
        let layer_elems = retained.checked_mul(kv_dim)?.checked_mul(2)?;
        total_payload = total_payload.checked_add(layer_elems)?;
        layers.push(KvSnapshotLayerMeta {
            kv_dim,
            sliding_window,
            tokens: layer_tokens,
        });
    }
    if payload_offset.checked_add(total_payload)? != snap.len() {
        return None;
    }
    Some(KvSnapshotHeader {
        tokens,
        layers,
        payload_offset,
    })
}

/// Returns `true` when `snap` carries a valid KV snapshot header and can be losslessly
/// truncated down to `target_tokens` (rejecting SWA snapshots that have wrapped past window).
#[must_use]
pub fn kv_snapshot_allows_prefix_slice(snap: &[f32], target_tokens: usize) -> bool {
    if target_tokens == 0 {
        return false;
    }
    let Some(header) = parse_kv_snapshot_header(snap) else {
        return false;
    };
    if target_tokens > header.tokens {
        return false;
    }
    header.layers.iter().all(|meta| {
        target_tokens <= meta.tokens
            && !(meta.sliding_window > 0
                && meta.tokens > meta.sliding_window
                && target_tokens < meta.tokens)
    })
}

/// Losslessly truncates a KV prefix snapshot of length `L` down to `target_tokens <= L`,
/// returning `None` if the snapshot lacks a valid header, `target_tokens == 0 || target_tokens > L`,
/// or an SWA ring layer already evicted `[0 .. L - window]`.
#[must_use]
pub fn slice_kv_snapshot_prefix(snap: &[f32], target_tokens: usize) -> Option<Vec<f32>> {
    if !kv_snapshot_allows_prefix_slice(snap, target_tokens) {
        return None;
    }
    let header = parse_kv_snapshot_header(snap)?;
    if target_tokens == header.tokens && header.layers.iter().all(|m| m.tokens == target_tokens) {
        return Some(snap.to_vec());
    }
    let mut payload_elems = 0usize;
    for meta in &header.layers {
        let retained = if meta.sliding_window > 0 {
            target_tokens.min(meta.sliding_window)
        } else {
            target_tokens
        };
        payload_elems = payload_elems.checked_add(retained.checked_mul(meta.kv_dim)?.checked_mul(2)?)?;
    }
    let mut out = Vec::with_capacity(header.payload_offset.checked_add(payload_elems)?);
    out.push(f32::from_bits(KV_SNAP_MAGIC_0));
    out.push(f32::from_bits(KV_SNAP_MAGIC_1));
    push_snap_u32(&mut out, header.layers.len() as u32);
    push_snap_u32(&mut out, target_tokens as u32);
    for meta in &header.layers {
        push_snap_u32(&mut out, meta.kv_dim as u32);
        push_snap_u32(&mut out, meta.sliding_window as u32);
        push_snap_u32(&mut out, target_tokens as u32);
    }
    let mut cursor = header.payload_offset;
    for meta in &header.layers {
        let orig_retained = if meta.sliding_window > 0 {
            meta.tokens.min(meta.sliding_window)
        } else {
            meta.tokens
        };
        let new_retained = if meta.sliding_window > 0 {
            target_tokens.min(meta.sliding_window)
        } else {
            target_tokens
        };
        let orig_elems = orig_retained * meta.kv_dim;
        let new_elems = new_retained * meta.kv_dim;
        out.extend_from_slice(&snap[cursor..cursor + new_elems]);
        out.extend_from_slice(&snap[cursor + orig_elems..cursor + orig_elems + new_elems]);
        cursor += 2 * orig_elems;
    }
    Some(out)
}

pub(super) fn snapshot_sequence_prefix(layers: &[LayerKvCache], tokens: usize) -> Vec<f32> {
    if tokens == 0 {
        return Vec::new();
    }
    let active_layers: Vec<&LayerKvCache> = layers
        .iter()
        .filter(|layer| layer.kv_dim > 0 && layer.max_seq_len > 0)
        .collect();
    if active_layers.is_empty() {
        return Vec::new();
    }
    let snap_tokens = active_layers
        .iter()
        .map(|layer| tokens.min(layer.seq_len))
        .max()
        .unwrap_or(0);
    if snap_tokens == 0 {
        return Vec::new();
    }
    let mut payload_elems = 0usize;
    for layer in &active_layers {
        let effective = tokens.min(layer.seq_len);
        if effective == 0 {
            return Vec::new();
        }
        let retained = layer.sliding_window.map_or(effective, |w| effective.min(w));
        payload_elems = payload_elems.saturating_add(retained.saturating_mul(layer.kv_dim).saturating_mul(2));
    }
    let header_len = KV_SNAP_HEADER_BASE_LEN + active_layers.len() * KV_SNAP_LAYER_META_LEN;
    let mut out = Vec::with_capacity(header_len.saturating_add(payload_elems));
    out.push(f32::from_bits(KV_SNAP_MAGIC_0));
    out.push(f32::from_bits(KV_SNAP_MAGIC_1));
    push_snap_u32(&mut out, active_layers.len() as u32);
    push_snap_u32(&mut out, snap_tokens as u32);
    for layer in &active_layers {
        let effective = tokens.min(layer.seq_len);
        push_snap_u32(&mut out, layer.kv_dim as u32);
        push_snap_u32(&mut out, layer.sliding_window.unwrap_or(0) as u32);
        push_snap_u32(&mut out, effective as u32);
    }
    for layer in &active_layers {
        let effective_tokens = tokens.min(layer.seq_len);
        if let Some(w) = layer.sliding_window {
            let retained = effective_tokens.min(w);
            let start = effective_tokens.saturating_sub(retained);
            for pos in start..effective_tokens {
                out.extend_from_slice(layer.key_at(pos));
            }
            for pos in start..effective_tokens {
                out.extend_from_slice(layer.val_at(pos));
            }
        } else {
            let take = effective_tokens * layer.kv_dim;
            out.extend_from_slice(&layer.k[..take]);
            out.extend_from_slice(&layer.v[..take]);
        }
    }
    out
}

pub(super) fn restore_sequence_prefix(
    layers: &mut [LayerKvCache],
    tokens: usize,
    snapshot: &[f32],
) -> Result<(), InferError> {
    if tokens == 0 {
        if !snapshot.is_empty() {
            return Err(InferError::InvalidArtifact(
                "corrupted radix KV snapshot trailing bytes".to_owned(),
            ));
        }
        for layer in layers {
            if layer.kv_dim > 0 && layer.max_seq_len > 0 {
                layer.seq_len = 0;
            }
        }
        return Ok(());
    }
    let header = parse_kv_snapshot_header(snapshot).ok_or_else(|| {
        InferError::InvalidArtifact("corrupted radix KV snapshot header".to_owned())
    })?;
    if header.tokens != tokens {
        return Err(InferError::InvalidArtifact(
            "radix KV snapshot token count mismatch".to_owned(),
        ));
    }
    let active_count = layers
        .iter()
        .filter(|layer| layer.kv_dim > 0 && layer.max_seq_len > 0)
        .count();
    if active_count != header.layers.len() {
        return Err(InferError::InvalidArtifact(
            "radix KV snapshot layer count mismatch".to_owned(),
        ));
    }
    let mut cursor = header.payload_offset;
    let mut meta_iter = header.layers.iter();
    for layer in layers {
        if layer.kv_dim == 0 || layer.max_seq_len == 0 {
            continue;
        }
        let meta = meta_iter.next().ok_or_else(|| {
            InferError::InvalidArtifact("radix KV snapshot layer metadata mismatch".to_owned())
        })?;
        if meta.kv_dim != layer.kv_dim
            || meta.sliding_window != layer.sliding_window.unwrap_or(0)
            || meta.tokens != tokens
        {
            return Err(InferError::InvalidArtifact(
                "radix KV snapshot layer layout mismatch".to_owned(),
            ));
        }
        if tokens > layer.max_seq_len {
            return Err(InferError::InvalidRequest("cached prefix exceeds max_seq_len".to_owned()));
        }
        if let Some(w) = layer.sliding_window {
            let retained = tokens.min(w);
            let elems = retained * layer.kv_dim;
            if cursor + 2 * elems > snapshot.len() {
                return Err(InferError::InvalidArtifact(
                    "corrupted radix SWA KV snapshot length".to_owned(),
                ));
            }
            let start_pos = tokens.saturating_sub(retained);
            let k_snap = &snapshot[cursor..cursor + elems];
            cursor += elems;
            let v_snap = &snapshot[cursor..cursor + elems];
            cursor += elems;
            for i in 0..retained {
                let pos = start_pos + i;
                let dst_off = layer.slot_index(pos) * layer.kv_dim;
                let src_off = i * layer.kv_dim;
                layer.k[dst_off..dst_off + layer.kv_dim]
                    .copy_from_slice(&k_snap[src_off..src_off + layer.kv_dim]);
                layer.v[dst_off..dst_off + layer.kv_dim]
                    .copy_from_slice(&v_snap[src_off..src_off + layer.kv_dim]);
            }
            layer.seq_len = tokens;
        } else {
            let elems = tokens * layer.kv_dim;
            if cursor + 2 * elems > snapshot.len() {
                return Err(InferError::InvalidArtifact(
                    "corrupted radix KV snapshot length".to_owned(),
                ));
            }
            layer.k[..elems].copy_from_slice(&snapshot[cursor..cursor + elems]);
            cursor += elems;
            layer.v[..elems].copy_from_slice(&snapshot[cursor..cursor + elems]);
            cursor += elems;
            layer.seq_len = tokens;
        }
    }
    if cursor != snapshot.len() {
        return Err(InferError::InvalidArtifact(
            "corrupted radix KV snapshot trailing bytes".to_owned(),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::slice_kv_snapshot_prefix;
    use crate::scheduler::kv_pool::SequenceKvState;

    #[test]
    fn slice_kv_snapshot_prefix_truncates_global_and_unwrapped_swa_but_rejects_wrapped_swa()
    -> Result<(), Box<dyn std::error::Error>> {
        let mut kv = SequenceKvState::allocate(2, 64, 4, false);
        for step in 0..40usize {
            let k = [step as f32, (step + 1) as f32, 0.5, -0.5];
            let v = [(step * 10) as f32, 1.0, 2.0, 3.0];
            for layer in &mut kv.layers {
                layer.append(&k, &v)?;
            }
        }
        let full_snap = kv.snapshot_prefix(40);
        let sliced_32 = slice_kv_snapshot_prefix(&full_snap, 32)
            .ok_or("expected 32-token snapshot slice")?;
        let mut restored = SequenceKvState::allocate(2, 64, 4, false);
        restored.restore_prefix(32, &sliced_32)?;
        assert_eq!(restored.seq_len(), 32);
        for layer_idx in 0..2 {
            for pos in 0..32 {
                assert_eq!(restored.layers[layer_idx].key_at(pos), kv.layers[layer_idx].key_at(pos));
                assert_eq!(restored.layers[layer_idx].val_at(pos), kv.layers[layer_idx].val_at(pos));
            }
        }
        assert!(slice_kv_snapshot_prefix(&full_snap, 0).is_none());
        assert!(slice_kv_snapshot_prefix(&full_snap, 41).is_none());
        assert!(slice_kv_snapshot_prefix(&[1.0; 64], 16).is_none());

        // Hybrid SWA (window = 24) + Global: <= 24 allows slicing; > 24 rejects truncation < L
        let mut hybrid = SequenceKvState::allocate_hybrid(64, 2, &[Some(24), None], false);
        for step in 0..20usize {
            for layer in &mut hybrid.layers {
                layer.append(&[step as f32, 1.0], &[step as f32 * 2.0, 3.0])?;
            }
        }
        let unwrapped_snap = hybrid.snapshot_prefix(20);
        let unwrapped_16 = slice_kv_snapshot_prefix(&unwrapped_snap, 16)
            .ok_or("unwrapped SWA should slice losslessly")?;
        let mut restored_hyb = SequenceKvState::allocate_hybrid(64, 2, &[Some(24), None], false);
        restored_hyb.restore_prefix(16, &unwrapped_16)?;
        assert_eq!(restored_hyb.seq_len(), 16);
        assert_eq!(restored_hyb.layers[0].key_at(15), hybrid.layers[0].key_at(15));

        for step in 20..40usize {
            for layer in &mut hybrid.layers {
                layer.append(&[step as f32, 1.0], &[step as f32 * 2.0, 3.0])?;
            }
        }
        let wrapped_snap = hybrid.snapshot_prefix(40);
        assert!(slice_kv_snapshot_prefix(&wrapped_snap, 32).is_none());
        assert!(slice_kv_snapshot_prefix(&wrapped_snap, 40).is_some());
        Ok(())
    }
}
