//! Resident GPU KV slot tracking and longest-prefix matching for `CausalLmModel`.

#[derive(Debug, Clone)]
pub(in crate::runtime) struct GpuKvSlotEntry {
    pub(in crate::runtime) cache_salt: String,
    pub(in crate::runtime) tokens: Vec<u32>,
    pub(in crate::runtime) last_used_seq: u64,
}

#[derive(Debug)]
pub(in crate::runtime) struct GpuKvPrefixPool {
    pub(in crate::runtime) slots: Vec<Option<GpuKvSlotEntry>>,
    pub(in crate::runtime) next_use_seq: u64,
}

pub(super) type MetalPrefixSnapshotSlots = Vec<Option<(String, Vec<u32>)>>;

pub(super) fn compute_slot_prefix_match(
    slot_salt: &str,
    slot_tokens: &[u32],
    cache_salt: &str,
    prompt_tokens: &[u32],
    min_sliding_window: Option<usize>,
    allow_exact_match: bool,
) -> usize {
    if slot_salt != cache_salt || prompt_tokens.is_empty() {
        return 0;
    }
    let match_cap = if allow_exact_match {
        prompt_tokens.len()
    } else {
        prompt_tokens.len().saturating_sub(1)
    };
    let matched = slot_tokens
        .iter()
        .zip(prompt_tokens.iter())
        .take_while(|(a, b)| a == b)
        .count()
        .min(match_cap);
    if min_sliding_window.is_some_and(|w| slot_tokens.len() > w && matched < slot_tokens.len()) {
        0
    } else {
        matched
    }
}

impl GpuKvPrefixPool {
    pub(super) fn new(slot_count: usize) -> Self {
        Self {
            slots: vec![None; slot_count.max(1)],
            next_use_seq: 1,
        }
    }

    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.slots.iter().all(Option::is_none)
    }

    pub(super) fn clear_all(&mut self) {
        self.slots.fill(None);
    }

    pub(super) fn slots_for_salt(&self, cache_salt: &str) -> Vec<usize> {
        self.slots
            .iter()
            .enumerate()
            .filter_map(|(idx, slot)| {
                slot.as_ref()
                    .is_some_and(|e| e.cache_salt == cache_salt)
                    .then_some(idx)
            })
            .collect()
    }

    pub(super) fn pick_free_or_lru_slot(&self) -> usize {
        if let Some((idx, _)) = self.slots.iter().enumerate().find(|(_, s)| s.is_none()) {
            return idx;
        }
        self.slots
            .iter()
            .enumerate()
            .min_by_key(|(_, s)| s.as_ref().map_or(0, |e| e.last_used_seq))
            .map_or(0, |(idx, _)| idx)
    }

    pub(super) fn select_slot_for_prompt(
        &self,
        cache_salt: &str,
        prompt_tokens: &[u32],
        min_sliding_window: Option<usize>,
        allow_reuse: bool,
        allow_exact_match: bool,
    ) -> (usize, usize) {
        if allow_reuse {
            let mut best: Option<(usize, usize, u64)> = None;
            for (idx, entry_opt) in self.slots.iter().enumerate() {
                let Some(entry) = entry_opt else { continue };
                let effective = compute_slot_prefix_match(
                    &entry.cache_salt,
                    &entry.tokens,
                    cache_salt,
                    prompt_tokens,
                    min_sliding_window,
                    allow_exact_match,
                );
                if effective > 0
                    && best.is_none_or(|(_, best_len, best_seq)| {
                        effective > best_len
                            || (effective == best_len && entry.last_used_seq > best_seq)
                    })
                {
                    best = Some((idx, effective, entry.last_used_seq));
                }
            }
            if let Some((idx, matched, _)) = best {
                return (idx, matched);
            }
        } else if let Some((idx, _)) = self
            .slots
            .iter()
            .enumerate()
            .find(|(_, e)| e.as_ref().is_some_and(|s| s.cache_salt == cache_salt))
        {
            return (idx, 0);
        }
        (self.pick_free_or_lru_slot(), 0)
    }

    pub(super) fn touch(&mut self, slot_idx: usize, cache_salt: String, tokens: Vec<u32>) {
        if let Some(slot) = self.slots.get_mut(slot_idx) {
            let seq = self.next_use_seq;
            self.next_use_seq = self.next_use_seq.saturating_add(1);
            *slot = Some(GpuKvSlotEntry {
                cache_salt,
                tokens,
                last_used_seq: seq,
            });
        }
    }

    pub(super) fn clear_slot(&mut self, slot_idx: usize) {
        if let Some(slot) = self.slots.get_mut(slot_idx) {
            *slot = None;
        }
    }
}
