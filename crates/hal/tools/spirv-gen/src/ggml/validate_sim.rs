//! Structural + CFG + SSA validator, 32-lane SPIR-V VM simulator, and 25-format differential verifier.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use crate::spirv::{
    BUILTIN_LOCAL_INVOCATION_ID, DEC_BINDING, DEC_BUILTIN, GLSL_UNPACK_HALF2X16, LOCAL_SIZE_X,
    OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_BRANCH,
    OP_BRANCH_COND, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_CONTROL_BARRIER, OP_CONVERT_STOF,
    OP_CONVERT_UTOF, OP_DECORATE, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_FADD, OP_FDIV, OP_FMUL,
    OP_FNEGATE, OP_FSUB, OP_FUNCTION, OP_FUNCTION_END, OP_IADD, OP_IEQUAL, OP_IMUL, OP_INOT_EQUAL,
    OP_ISUB, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_OR, OP_LOOP_MERGE, OP_RETURN, OP_SELECT,
    OP_SELECTION_MERGE, OP_SHL, OP_SHR_ARITH, OP_SHR_LOGICAL, OP_STORE, OP_SWITCH, OP_TYPE_ARRAY,
    OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_FUNCTION, OP_TYPE_INT, OP_TYPE_POINTER,
    OP_TYPE_RUNTIME_ARRAY, OP_TYPE_STRUCT, OP_TYPE_VECTOR, OP_TYPE_VOID, OP_UDIV,
    OP_UGREATER_THAN_EQUAL, OP_ULESS_THAN, OP_ULESS_THAN_EQUAL, OP_UMOD, OP_VARIABLE,
    PRISM_SPIRV_MAGIC, PRISM_SPIRV_VERSION_1_3, SC_FUNCTION, SC_PUSH_CONSTANT, SC_WORKGROUP,
    f16_bits_to_f32, f32_to_u32, u32_to_f32,
};

use super::{
    ABI_BF16, ABI_F16, ABI_F32, ABI_IQ1_M, ABI_IQ1_S, ABI_IQ2_S, ABI_IQ2_XS, ABI_IQ2_XXS,
    ABI_IQ3_S, ABI_IQ3_XXS, ABI_IQ4_NL, ABI_IQ4_XS, ABI_MXFP4, ABI_Q2_K, ABI_Q3_K, ABI_Q4_0,
    ABI_Q4_1, ABI_Q4_K, ABI_Q5_0, ABI_Q5_1, ABI_Q5_K, ABI_Q6_K, ABI_Q8_0, ABI_TQ1_0, ABI_TQ2_0,
    IQ_BLOB_BYTES, IQ_OFF_IQ1S_GRID_GPU, IQ_OFF_IQ2S_GRID, IQ_OFF_IQ2XS_GRID, IQ_OFF_IQ2XXS_GRID,
    IQ_OFF_IQ3S_GRID, IQ_OFF_IQ3XXS_GRID, IQ_OFF_KMASK_IQ2XS, IQ_OFF_KSIGNS_IQ2XS,
    IQ_OFF_KVALUES_IQ4NL, IQ_OFF_KVALUES_MXFP4,
};

fn op_spec(op: u32) -> Option<(bool, bool, &'static [usize])> {
    Some(match op {
        OP_EXT_INST_IMPORT => (false, true, &[]),
        OP_TYPE_VOID => (false, true, &[]),
        OP_TYPE_BOOL => (false, true, &[]),
        OP_TYPE_INT => (false, true, &[]),
        OP_TYPE_FLOAT => (false, true, &[]),
        OP_TYPE_VECTOR => (false, true, &[1]),
        OP_TYPE_ARRAY => (false, true, &[1, 2]),
        OP_TYPE_RUNTIME_ARRAY => (false, true, &[1]),
        OP_TYPE_STRUCT => (false, true, &[]),
        OP_TYPE_POINTER => (false, true, &[2]),
        OP_TYPE_FUNCTION => (false, true, &[]),
        OP_CONSTANT => (true, true, &[]),
        OP_VARIABLE => (true, true, &[]),
        OP_FUNCTION => (true, true, &[3]),
        OP_LABEL => (false, true, &[]),
        OP_LOAD => (true, true, &[2]),
        OP_STORE => (false, false, &[0, 1]),
        OP_ACCESS_CHAIN => (true, true, &[]),
        OP_COMPOSITE_EXTRACT => (true, true, &[2]),
        OP_EXT_INST => (true, true, &[2, 4]),
        OP_CONVERT_STOF | OP_CONVERT_UTOF | OP_BITCAST | OP_FNEGATE => (true, true, &[2]),
        OP_IADD | OP_FADD | OP_ISUB | OP_FSUB | OP_IMUL | OP_FMUL | OP_UDIV | OP_FDIV | OP_UMOD
        | OP_LOGICAL_OR | OP_LOGICAL_AND | OP_IEQUAL | OP_INOT_EQUAL | OP_UGREATER_THAN_EQUAL
        | OP_ULESS_THAN | OP_ULESS_THAN_EQUAL | OP_SHR_LOGICAL | OP_SHR_ARITH | OP_SHL
        | OP_BITWISE_OR | OP_BITWISE_XOR | OP_BITWISE_AND => (true, true, &[2, 3]),
        OP_SELECT => (true, true, &[2, 3, 4]),
        OP_CONTROL_BARRIER => (false, false, &[0, 1, 2]),
        OP_LOOP_MERGE => (false, false, &[0, 1]),
        OP_SELECTION_MERGE => (false, false, &[0]),
        OP_BRANCH => (false, false, &[0]),
        OP_BRANCH_COND => (false, false, &[0, 1, 2]),
        OP_SWITCH | OP_RETURN | OP_FUNCTION_END => (false, false, &[]),
        _ => return None,
    })
}

pub fn validate_spirv_words(name: &str, words: &[u32]) -> Result<(), String> {
    if words.len() < 6 {
        return Err(format!("{name}: word_count {} < 6", words.len()));
    }
    if words[0] != PRISM_SPIRV_MAGIC {
        return Err(format!("{name}: bad magic 0x{:08x}", words[0]));
    }
    if words[1] != PRISM_SPIRV_VERSION_1_3 {
        return Err(format!("{name}: bad version 0x{:08x}", words[1]));
    }
    let bound = words[3];
    if bound <= 1 || words[4] != 0 {
        return Err(format!("{name}: bad bound={bound} schema={}", words[4]));
    }

    let mut pos = 5usize;
    let mut insts: Vec<(u32, Vec<u32>)> = Vec::new();
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = hdr & 0xFFFF;
        if wc == 0 || pos + wc > words.len() {
            return Err(format!("{name}: invalid instruction wc={wc} at word {pos}"));
        }
        insts.push((op, words[pos + 1..pos + wc].to_vec()));
        pos += wc;
    }
    if pos != words.len() {
        return Err(format!("{name}: unaligned end {pos} != {}", words.len()));
    }

    let mut defined: BTreeMap<u32, usize> = BTreeMap::new();
    let mut global_defined: BTreeSet<u32> = BTreeSet::new();
    let mut labels: BTreeSet<u32> = BTreeSet::new();
    let mut func_idx: Option<usize> = None;

    for (idx, (op, args)) in insts.iter().enumerate() {
        if *op == OP_FUNCTION && func_idx.is_none() {
            func_idx = Some(idx);
        }
        if *op == OP_LABEL {
            labels.insert(args[0]);
        }
        if let Some((has_ty, has_res, _)) = op_spec(*op)
            && has_res
        {
            let rid = if has_ty { args[1] } else { args[0] };
            if !(1..bound).contains(&rid) {
                return Err(format!("{name}: out-of-range result id {rid}"));
            }
            if defined.contains_key(&rid) {
                return Err(format!("{name}: duplicate SSA id {rid}"));
            }
            defined.insert(rid, idx);
            if func_idx.is_none() {
                global_defined.insert(rid);
            }
        }
    }

    let Some(func_start) = func_idx else {
        return Err(format!("{name}: missing OpFunction"));
    };

    let mut blocks: BTreeMap<u32, Vec<(u32, Vec<u32>)>> = BTreeMap::new();
    let mut block_order: Vec<u32> = Vec::new();
    let mut cur_label: Option<u32> = None;
    let mut pending_merge: Option<(u32, Vec<u32>)> = None;

    for (op, args) in &insts[func_start + 1..] {
        let op = *op;
        if op == OP_FUNCTION_END {
            if let Some(lbl) = cur_label {
                return Err(format!(
                    "{name}: block {lbl} missing terminator before OpFunctionEnd"
                ));
            }
            break;
        }
        if op == OP_LABEL {
            if let Some(lbl) = cur_label {
                return Err(format!("{name}: block {lbl} fell through without terminator"));
            }
            let lbl = args[0];
            cur_label = Some(lbl);
            blocks.insert(lbl, Vec::new());
            block_order.push(lbl);
            continue;
        }
        let Some(lbl) = cur_label else {
            return Err(format!("{name}: instruction {op} outside basic block"));
        };
        if let Some(blk) = blocks.get_mut(&lbl) {
            blk.push((op, args.clone()));
        }
        if op == OP_VARIABLE {
            if lbl != block_order[0] {
                return Err(format!("{name}: Function OpVariable outside entry block"));
            }
            if args[2] != SC_FUNCTION {
                return Err(format!(
                    "{name}: OpVariable inside function has non-Function SC={}",
                    args[2]
                ));
            }
        }
        if op == OP_SELECTION_MERGE || op == OP_LOOP_MERGE {
            if pending_merge.is_some() {
                return Err(format!("{name}: consecutive merge instructions"));
            }
            pending_merge = Some((op, args.clone()));
        } else if let Some((mop, margs)) = pending_merge.take() {
            if mop == OP_SELECTION_MERGE && op != OP_BRANCH_COND && op != OP_SWITCH {
                return Err(format!(
                    "{name}: OpSelectionMerge not followed by BranchCond/Switch"
                ));
            }
            if mop == OP_LOOP_MERGE && op != OP_BRANCH && op != OP_BRANCH_COND {
                return Err(format!(
                    "{name}: OpLoopMerge not followed by Branch/BranchCond"
                ));
            }
            let check_count = if mop == OP_SELECTION_MERGE { 1 } else { 2 };
            for &t_lbl in &margs[..check_count] {
                if !labels.contains(&t_lbl) {
                    return Err(format!("{name}: merge target {t_lbl} is not a label"));
                }
            }
        }
        if matches!(op, OP_BRANCH | OP_BRANCH_COND | OP_SWITCH | OP_RETURN) {
            cur_label = None;
        }
    }

    let mut preds: BTreeMap<u32, Vec<u32>> = block_order.iter().map(|&l| (l, Vec::new())).collect();
    for &lbl in &block_order {
        let blk = blocks
            .get(&lbl)
            .ok_or_else(|| format!("{name}: missing block {lbl}"))?;
        let (term_op, term_args) = blk
            .last()
            .ok_or_else(|| format!("{name}: empty block {lbl}"))?;
        let mut targets: Vec<u32> = Vec::new();
        match *term_op {
            OP_BRANCH => targets.push(term_args[0]),
            OP_BRANCH_COND => {
                targets.push(term_args[1]);
                targets.push(term_args[2]);
            }
            OP_SWITCH => {
                targets.push(term_args[1]);
                for k in (3..term_args.len()).step_by(2) {
                    targets.push(term_args[k]);
                }
            }
            _ => {}
        }
        for t in targets {
            if !blocks.contains_key(&t) {
                return Err(format!("{name}: branch target {t} missing"));
            }
            if let Some(p) = preds.get_mut(&t) {
                p.push(lbl);
            }
        }
    }

    let entry = *block_order
        .first()
        .ok_or_else(|| format!("{name}: no basic blocks"))?;
    let all_b: BTreeSet<u32> = block_order.iter().copied().collect();
    let mut dom: BTreeMap<u32, BTreeSet<u32>> = block_order
        .iter()
        .map(|&lbl| {
            let mut s = if lbl == entry {
                BTreeSet::new()
            } else {
                all_b.clone()
            };
            if lbl == entry {
                s.insert(entry);
            }
            (lbl, s)
        })
        .collect();

    let mut changed = true;
    while changed {
        changed = false;
        for &lbl in &block_order[1..] {
            let p_list = &preds[&lbl];
            let mut new_d = if p_list.is_empty() {
                BTreeSet::new()
            } else {
                let mut iter = p_list.iter();
                let first = *iter.next().ok_or_else(|| "empty preds".to_string())?;
                let mut inter = dom[&first].clone();
                for p in iter {
                    let dp = &dom[p];
                    inter.retain(|x| dp.contains(x));
                }
                inter
            };
            new_d.insert(lbl);
            if new_d != dom[&lbl] {
                dom.insert(lbl, new_d);
                changed = true;
            }
        }
    }

    let mut def_block: BTreeMap<u32, u32> = BTreeMap::new();
    let mut def_pos: BTreeMap<u32, usize> = BTreeMap::new();
    for &lbl in &block_order {
        for (bi, (op, args)) in blocks[&lbl].iter().enumerate() {
            if let Some((has_ty, has_res, _)) = op_spec(*op)
                && has_res
            {
                let rid = if has_ty { args[1] } else { args[0] };
                def_block.insert(rid, lbl);
                def_pos.insert(rid, bi);
            }
        }
    }

    for &lbl in &block_order {
        for (bi, (op, args)) in blocks[&lbl].iter().enumerate() {
            let op = *op;
            let mut used_ids: Vec<u32> = Vec::new();
            match op {
                OP_SWITCH => used_ids.push(args[0]),
                OP_ACCESS_CHAIN => {
                    used_ids.push(args[0]);
                    used_ids.extend_from_slice(&args[2..]);
                }
                OP_VARIABLE => used_ids.push(args[0]),
                _ => {
                    let (has_ty, _, idxs) =
                        op_spec(op).ok_or_else(|| format!("{name}: unknown op {op}"))?;
                    if has_ty {
                        used_ids.push(args[0]);
                    }
                    for &i in idxs {
                        used_ids.push(args[i]);
                    }
                }
            }
            for uid in used_ids {
                if global_defined.contains(&uid) || labels.contains(&uid) {
                    continue;
                }
                let Some(&db) = def_block.get(&uid) else {
                    return Err(format!("{name}: undefined SSA id {uid} used in op {op}"));
                };
                if db == lbl {
                    if def_pos[&uid] >= bi {
                        return Err(format!(
                            "{name}: SSA id {uid} used before definition in block {lbl}"
                        ));
                    }
                } else if !dom[&lbl].contains(&db) {
                    return Err(format!(
                        "{name}: SSA id {uid} in block {db} does not dominate use in {lbl}"
                    ));
                }
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Minimal 32-Lane SPIR-V VM Simulator
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum RegVal {
    U32(u32),
    Bool(bool),
    Vec2(u32, u32),
    Vec3(u32, u32, u32),
    PtrSsbo(u32, u32),
    PtrPc(u32),
    PtrWg(u32),
}

impl RegVal {
    fn as_u32(self) -> Result<u32, String> {
        match self {
            Self::U32(v) => Ok(v),
            other => Err(format!("expected U32 register value, got {other:?}")),
        }
    }

    fn as_bool(self) -> Result<bool, String> {
        match self {
            Self::Bool(v) => Ok(v),
            other => Err(format!("expected Bool register value, got {other:?}")),
        }
    }
}

struct LaneState {
    lid: u32,
    regs: BTreeMap<u32, RegVal>,
    lmem: BTreeMap<u32, u32>,
    lbl: u32,
    ip: usize,
    done: bool,
}

pub struct GemvDispatch<'a> {
    pub x_f32: &'a [f32],
    pub w_bytes: &'a [u8],
    pub iq_bytes: &'a [u8],
    pub out_dim: u32,
    pub in_dim: u32,
    pub row_offset: u32,
    pub row_bytes: u32,
    pub abi_kind: u32,
    pub num_workgroups: u32,
    pub num_workgroups_y: u32,
}

pub fn simulate_spirv_gemv(
    words: &[u32],
    dispatch: &GemvDispatch<'_>,
) -> Result<BTreeMap<u32, f32>, String> {
    let GemvDispatch {
        x_f32,
        w_bytes,
        iq_bytes,
        out_dim,
        in_dim,
        row_offset,
        row_bytes,
        abi_kind,
        num_workgroups,
        num_workgroups_y,
    } = *dispatch;
    let mut w_pad = w_bytes.to_vec();
    let rem = w_pad.len() % 4;
    if rem != 0 {
        w_pad.resize(w_pad.len() + (4 - rem), 0);
    }
    let w_words: Vec<u32> = w_pad
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();
    let iq_words: Vec<u32> = iq_bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect();

    let mut y_buf: BTreeMap<u32, f32> = BTreeMap::new();

    let mut consts: BTreeMap<u32, RegVal> = BTreeMap::new();
    let mut var_sc: BTreeMap<u32, u32> = BTreeMap::new();
    let mut bindings: BTreeMap<u32, u32> = BTreeMap::new();
    let mut builtins: BTreeMap<u32, u32> = BTreeMap::new();
    let mut insts: Vec<(u32, Vec<u32>)> = Vec::new();
    let mut pos = 5usize;
    while pos < words.len() {
        let hdr = words[pos];
        let wc = (hdr >> 16) as usize;
        let op = hdr & 0xFFFF;
        insts.push((op, words[pos + 1..pos + wc].to_vec()));
        pos += wc;
    }

    let mut func_start = 0usize;
    for (idx, (op, args)) in insts.iter().enumerate() {
        if *op == OP_DECORATE && args[1] == DEC_BINDING {
            bindings.insert(args[0], args[2]);
        } else if *op == OP_DECORATE && args[1] == DEC_BUILTIN {
            builtins.insert(args[0], args[2]);
        } else if *op == OP_CONSTANT {
            consts.insert(args[1], RegVal::U32(args[2]));
        } else if *op == OP_VARIABLE {
            var_sc.insert(args[1], args[2]);
        } else if *op == OP_FUNCTION {
            func_start = idx;
            break;
        }
    }

    let mut blocks: BTreeMap<u32, Vec<(u32, Vec<u32>)>> = BTreeMap::new();
    let mut entry_lbl: Option<u32> = None;
    let mut cur_lbl: Option<u32> = None;
    let mut func_vars: Vec<u32> = Vec::new();
    for (op, args) in &insts[func_start + 1..] {
        if *op == OP_FUNCTION_END {
            break;
        }
        if *op == OP_LABEL {
            let lbl = args[0];
            if entry_lbl.is_none() {
                entry_lbl = Some(lbl);
            }
            cur_lbl = Some(lbl);
            blocks.insert(lbl, Vec::new());
        } else if let Some(lbl) = cur_lbl {
            if *op == OP_VARIABLE {
                func_vars.push(args[1]);
            } else if let Some(blk) = blocks.get_mut(&lbl) {
                blk.push((*op, args.clone()));
            }
        }
    }

    let entry_lbl = entry_lbl.ok_or_else(|| "missing entry label".to_string())?;
    let pc_vals = [out_dim, in_dim, row_offset, row_bytes, abi_kind, 0];

    for wid_y in 0..num_workgroups_y {
        for wid_x in 0..num_workgroups {
            let mut wg_shared = [0u32; LOCAL_SIZE_X as usize];
            let mut states: Vec<LaneState> = (0..LOCAL_SIZE_X)
                .map(|lid| LaneState {
                    lid,
                    regs: consts.clone(),
                    lmem: func_vars.iter().map(|&v| (v, 0u32)).collect(),
                    lbl: entry_lbl,
                    ip: 0,
                    done: false,
                })
                .collect();

            while !states.iter().all(|s| s.done) {
                for s in &mut states {
                    if s.done {
                        continue;
                    }
                    let lid = s.lid;
                    while !s.done {
                        let (op, args) = &blocks[&s.lbl][s.ip];
                        let op = *op;
                        s.ip += 1;

                        match op {
                            OP_CONTROL_BARRIER => break,
                            OP_RETURN => {
                                s.done = true;
                                break;
                            }
                            OP_SELECTION_MERGE | OP_LOOP_MERGE => continue,
                            OP_BRANCH => {
                                s.lbl = args[0];
                                s.ip = 0;
                                continue;
                            }
                            OP_BRANCH_COND => {
                                let cond = s.regs[&args[0]].as_bool()?;
                                s.lbl = if cond { args[1] } else { args[2] };
                                s.ip = 0;
                                continue;
                            }
                            OP_SWITCH => {
                                let sel = s.regs[&args[0]].as_u32()?;
                                let mut tgt = args[1];
                                for k in (2..args.len()).step_by(2) {
                                    if sel == args[k] {
                                        tgt = args[k + 1];
                                        break;
                                    }
                                }
                                s.lbl = tgt;
                                s.ip = 0;
                                continue;
                            }
                            OP_ACCESS_CHAIN => {
                                let base = args[2];
                                let mut idxs = Vec::with_capacity(args.len() - 3);
                                for x in &args[3..] {
                                    idxs.push(s.regs[x].as_u32()?);
                                }
                                let ptr_val = if let Some(&b) = bindings.get(&base) {
                                    let last = *idxs.last().ok_or_else(|| "empty access indices".to_string())?;
                                    RegVal::PtrSsbo(b, last)
                                } else if var_sc.get(&base) == Some(&SC_PUSH_CONSTANT) {
                                    RegVal::PtrPc(idxs[0])
                                } else if var_sc.get(&base) == Some(&SC_WORKGROUP) {
                                    RegVal::PtrWg(idxs[0])
                                } else {
                                    return Err(format!("Unsupported access chain base {base}"));
                                };
                                s.regs.insert(args[1], ptr_val);
                            }
                            OP_LOAD => {
                                let ptr = args[2];
                                let val = if let Some(&lv) = s.lmem.get(&ptr) {
                                    RegVal::U32(lv)
                                } else if let Some(&bi) = builtins.get(&ptr) {
                                    if bi == BUILTIN_LOCAL_INVOCATION_ID {
                                        RegVal::Vec3(lid, 0, 0)
                                    } else {
                                        RegVal::Vec3(wid_x, wid_y, 0)
                                    }
                                } else {
                                    match s.regs[&ptr] {
                                        RegVal::PtrPc(idx) => RegVal::U32(pc_vals[idx as usize]),
                                        RegVal::PtrWg(idx) => RegVal::U32(wg_shared[idx as usize]),
                                        RegVal::PtrSsbo(b_idx, idx) => match b_idx {
                                            0 => RegVal::U32(f32_to_u32(x_f32[idx as usize])),
                                            1 => RegVal::U32(w_words[idx as usize]),
                                            2 => RegVal::U32(f32_to_u32(y_buf[&idx])),
                                            3 => RegVal::U32(iq_words[idx as usize]),
                                            _ => return Err(format!("Unknown SSBO binding {b_idx}")),
                                        },
                                        other => return Err(format!("Invalid load ptr {other:?}")),
                                    }
                                };
                                s.regs.insert(args[1], val);
                            }
                            OP_STORE => {
                                let ptr = args[0];
                                let val = s.regs[&args[1]].as_u32()?;
                                if let Some(slot) = s.lmem.get_mut(&ptr) {
                                    *slot = val;
                                } else {
                                    match s.regs[&ptr] {
                                        RegVal::PtrWg(idx) => {
                                            wg_shared[idx as usize] = val;
                                        }
                                        RegVal::PtrSsbo(2, idx) => {
                                            y_buf.insert(idx, u32_to_f32(val));
                                        }
                                        other => return Err(format!("Invalid store ptr {other:?}")),
                                    }
                                }
                            }
                            OP_COMPOSITE_EXTRACT => {
                                let v = match s.regs[&args[2]] {
                                    RegVal::Vec2(a, b) => match args[3] {
                                        0 => a,
                                        1 => b,
                                        i => return Err(format!("Vec2 extract index {i} OOB")),
                                    },
                                    RegVal::Vec3(a, b, c) => match args[3] {
                                        0 => a,
                                        1 => b,
                                        2 => c,
                                        i => return Err(format!("Vec3 extract index {i} OOB")),
                                    },
                                    other => return Err(format!("Cannot extract from {other:?}")),
                                };
                                s.regs.insert(args[1], RegVal::U32(v));
                            }
                            OP_EXT_INST => {
                                if args[3] != GLSL_UNPACK_HALF2X16 {
                                    return Err(format!("Unexpected GLSL ext op {}", args[3]));
                                }
                                let u = s.regs[&args[4]].as_u32()?;
                                let lo = f32_to_u32(f16_bits_to_f32((u & 0xFFFF) as u16));
                                let hi = f32_to_u32(f16_bits_to_f32((u >> 16) as u16));
                                s.regs.insert(args[1], RegVal::Vec2(lo, hi));
                            }
                            OP_BITCAST => {
                                let v = s.regs[&args[2]].as_u32()?;
                                s.regs.insert(args[1], RegVal::U32(v));
                            }
                            OP_CONVERT_UTOF => {
                                let v = s.regs[&args[2]].as_u32()?;
                                s.regs.insert(args[1], RegVal::U32(f32_to_u32(v as f32)));
                            }
                            OP_CONVERT_STOF => {
                                let v = s.regs[&args[2]].as_u32()? as i32;
                                s.regs.insert(args[1], RegVal::U32(f32_to_u32(v as f32)));
                            }
                            OP_FNEGATE => {
                                let v = u32_to_f32(s.regs[&args[2]].as_u32()?);
                                s.regs.insert(args[1], RegVal::U32(f32_to_u32(-v)));
                            }
                            OP_IADD => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::U32(a.wrapping_add(b)));
                            }
                            OP_ISUB => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::U32(a.wrapping_sub(b)));
                            }
                            OP_IMUL => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::U32(a.wrapping_mul(b)));
                            }
                            OP_UDIV => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                if b == 0 {
                                    return Err("UDiv by zero".to_string());
                                }
                                s.regs.insert(args[1], RegVal::U32(a / b));
                            }
                            OP_UMOD => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                if b == 0 {
                                    return Err("UMod by zero".to_string());
                                }
                                s.regs.insert(args[1], RegVal::U32(a % b));
                            }
                            OP_FADD => {
                                let a = u32_to_f32(s.regs[&args[2]].as_u32()?);
                                let b = u32_to_f32(s.regs[&args[3]].as_u32()?);
                                s.regs.insert(args[1], RegVal::U32(f32_to_u32(a + b)));
                            }
                            OP_FSUB => {
                                let a = u32_to_f32(s.regs[&args[2]].as_u32()?);
                                let b = u32_to_f32(s.regs[&args[3]].as_u32()?);
                                s.regs.insert(args[1], RegVal::U32(f32_to_u32(a - b)));
                            }
                            OP_FMUL => {
                                let a = u32_to_f32(s.regs[&args[2]].as_u32()?);
                                let b = u32_to_f32(s.regs[&args[3]].as_u32()?);
                                s.regs.insert(args[1], RegVal::U32(f32_to_u32(a * b)));
                            }
                            OP_FDIV => {
                                let a = u32_to_f32(s.regs[&args[2]].as_u32()?);
                                let b = u32_to_f32(s.regs[&args[3]].as_u32()?);
                                s.regs.insert(args[1], RegVal::U32(f32_to_u32(a / b)));
                            }
                            OP_SHL => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let sh = s.regs[&args[3]].as_u32()?;
                                if sh >= 32 {
                                    return Err(format!("UB shift left {sh}"));
                                }
                                s.regs.insert(args[1], RegVal::U32(a << sh));
                            }
                            OP_SHR_LOGICAL => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let sh = s.regs[&args[3]].as_u32()?;
                                if sh >= 32 {
                                    return Err(format!("UB shift right {sh}"));
                                }
                                s.regs.insert(args[1], RegVal::U32(a >> sh));
                            }
                            OP_SHR_ARITH => {
                                let a = s.regs[&args[2]].as_u32()? as i32;
                                let sh = s.regs[&args[3]].as_u32()?;
                                if sh >= 32 {
                                    return Err(format!("UB ashr {sh}"));
                                }
                                s.regs.insert(args[1], RegVal::U32((a >> sh) as u32));
                            }
                            OP_BITWISE_OR => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::U32(a | b));
                            }
                            OP_BITWISE_XOR => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::U32(a ^ b));
                            }
                            OP_BITWISE_AND => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::U32(a & b));
                            }
                            OP_IEQUAL => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::Bool(a == b));
                            }
                            OP_INOT_EQUAL => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::Bool(a != b));
                            }
                            OP_ULESS_THAN => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::Bool(a < b));
                            }
                            OP_ULESS_THAN_EQUAL => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::Bool(a <= b));
                            }
                            OP_UGREATER_THAN_EQUAL => {
                                let a = s.regs[&args[2]].as_u32()?;
                                let b = s.regs[&args[3]].as_u32()?;
                                s.regs.insert(args[1], RegVal::Bool(a >= b));
                            }
                            OP_LOGICAL_AND => {
                                let a = s.regs[&args[2]].as_bool()?;
                                let b = s.regs[&args[3]].as_bool()?;
                                s.regs.insert(args[1], RegVal::Bool(a && b));
                            }
                            OP_LOGICAL_OR => {
                                let a = s.regs[&args[2]].as_bool()?;
                                let b = s.regs[&args[3]].as_bool()?;
                                s.regs.insert(args[1], RegVal::Bool(a || b));
                            }
                            OP_SELECT => {
                                let cond = s.regs[&args[2]].as_bool()?;
                                let chosen = if cond {
                                    s.regs[&args[3]]
                                } else {
                                    s.regs[&args[4]]
                                };
                                s.regs.insert(args[1], chosen);
                            }
                            _ => return Err(format!("Unhandled op {op}")),
                        }
                    }
                }
            }
        }
    }

    Ok(y_buf)
}

// ---------------------------------------------------------------------------
// IQ Table Loader & All-25 Differential Test Harness
// ---------------------------------------------------------------------------

enum IntFmt {
    U64,
    U32,
    U8,
    I8,
}

fn parse_c_int_token(tok: &str) -> Result<i128, String> {
    let mut s = tok.trim();
    while s.ends_with(['u', 'U', 'l', 'L']) {
        s = &s[..s.len() - 1];
    }
    if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        i128::from_str_radix(hex, 16).map_err(|e| format!("bad hex token '{tok}': {e}"))
    } else {
        s.parse::<i128>()
            .map_err(|e| format!("bad int token '{tok}': {e}"))
    }
}

pub fn load_iq_blob_from_header(iq_header_path: &Path) -> Result<Vec<u8>, String> {
    let txt = std::fs::read_to_string(iq_header_path)
        .map_err(|e| format!("failed to read {}: {e}", iq_header_path.display()))?;
    let start_idx = txt
        .find("k_blob")
        .ok_or_else(|| "Could not find k_blob in prism_ggml_iq_tables.h".to_string())?;
    let eq_rel = txt[start_idx..]
        .find('{')
        .ok_or_else(|| "Could not find k_blob initializer brace".to_string())?;
    let body_start = start_idx + eq_rel + 1;
    let end_rel = txt[body_start..]
        .find("};")
        .ok_or_else(|| "Could not find k_blob closing };".to_string())?;
    let blob_src = &txt[body_start..body_start + end_rel];

    let mut groups: Vec<&str> = Vec::new();
    let mut pos = 0usize;
    while let Some(open_rel) = blob_src[pos..].find('{') {
        let open = pos + open_rel + 1;
        let close_rel = blob_src[open..]
            .find('}')
            .ok_or_else(|| "Unclosed inner brace in k_blob".to_string())?;
        groups.push(&blob_src[open..open + close_rel]);
        pos = open + close_rel + 1;
    }

    let fmt_counts: [(IntFmt, usize); 11] = [
        (IntFmt::U64, 256),
        (IntFmt::U64, 512),
        (IntFmt::U64, 1024),
        (IntFmt::U32, 256),
        (IntFmt::U32, 512),
        (IntFmt::U32, 2048),
        (IntFmt::U8, 128),
        (IntFmt::U8, 8),
        (IntFmt::I8, 16),
        (IntFmt::I8, 16),
        (IntFmt::U8, 8),
    ];

    if groups.len() != fmt_counts.len() {
        return Err(format!(
            "Expected {} groups in k_blob, found {}",
            fmt_counts.len(),
            groups.len()
        ));
    }

    let mut buf = Vec::with_capacity(IQ_BLOB_BYTES);
    for ((fmt, count), grp) in fmt_counts.iter().zip(groups.iter()) {
        let mut vals = Vec::with_capacity(*count);
        for tok in grp.split(',') {
            let t = tok.trim();
            if t.is_empty() {
                continue;
            }
            vals.push(parse_c_int_token(t)?);
        }
        if vals.len() != *count {
            return Err(format!("Group expected {count}, got {}", vals.len()));
        }
        for v in vals {
            match fmt {
                IntFmt::U64 => buf.extend_from_slice(&(v as u64).to_le_bytes()),
                IntFmt::U32 => buf.extend_from_slice(&(v as u32).to_le_bytes()),
                IntFmt::U8 => buf.push(v as u8),
                IntFmt::I8 => buf.push((v as i8) as u8),
            }
        }
    }

    if buf.len() != IQ_BLOB_BYTES {
        return Err(format!(
            "IQ blob size mismatch: {} != {IQ_BLOB_BYTES}",
            buf.len()
        ));
    }
    Ok(buf)
}

struct FormatSpec {
    name: &'static str,
    abi_kind: u32,
    block_elems: usize,
    block_bytes: usize,
    mod_name: &'static str,
}

const ALL_25_SPEC: [FormatSpec; 25] = [
    FormatSpec { name: "F16", abi_kind: ABI_F16, block_elems: 1, block_bytes: 2, mod_name: "ggml_gemv_std" },
    FormatSpec { name: "BF16", abi_kind: ABI_BF16, block_elems: 1, block_bytes: 2, mod_name: "ggml_gemv_std" },
    FormatSpec { name: "Q4_0", abi_kind: ABI_Q4_0, block_elems: 32, block_bytes: 18, mod_name: "ggml_gemv_std" },
    FormatSpec { name: "Q8_0", abi_kind: ABI_Q8_0, block_elems: 32, block_bytes: 34, mod_name: "ggml_gemv_std" },
    FormatSpec { name: "Q4_K", abi_kind: ABI_Q4_K, block_elems: 256, block_bytes: 144, mod_name: "ggml_gemv_k" },
    FormatSpec { name: "Q6_K", abi_kind: ABI_Q6_K, block_elems: 256, block_bytes: 210, mod_name: "ggml_gemv_k" },
    FormatSpec { name: "F32", abi_kind: ABI_F32, block_elems: 1, block_bytes: 4, mod_name: "ggml_gemv_std" },
    FormatSpec { name: "Q5_0", abi_kind: ABI_Q5_0, block_elems: 32, block_bytes: 22, mod_name: "ggml_gemv_std" },
    FormatSpec { name: "Q5_1", abi_kind: ABI_Q5_1, block_elems: 32, block_bytes: 24, mod_name: "ggml_gemv_std" },
    FormatSpec { name: "Q3_K", abi_kind: ABI_Q3_K, block_elems: 256, block_bytes: 110, mod_name: "ggml_gemv_k" },
    FormatSpec { name: "Q5_K", abi_kind: ABI_Q5_K, block_elems: 256, block_bytes: 176, mod_name: "ggml_gemv_k" },
    FormatSpec { name: "IQ4_NL", abi_kind: ABI_IQ4_NL, block_elems: 32, block_bytes: 18, mod_name: "ggml_gemv_std" },
    FormatSpec { name: "IQ4_XS", abi_kind: ABI_IQ4_XS, block_elems: 256, block_bytes: 136, mod_name: "ggml_gemv_k" },
    FormatSpec { name: "MXFP4", abi_kind: ABI_MXFP4, block_elems: 32, block_bytes: 17, mod_name: "ggml_gemv_std" },
    FormatSpec { name: "Q4_1", abi_kind: ABI_Q4_1, block_elems: 32, block_bytes: 20, mod_name: "ggml_gemv_std" },
    FormatSpec { name: "Q2_K", abi_kind: ABI_Q2_K, block_elems: 256, block_bytes: 84, mod_name: "ggml_gemv_k" },
    FormatSpec { name: "IQ2_XXS", abi_kind: ABI_IQ2_XXS, block_elems: 256, block_bytes: 66, mod_name: "ggml_gemv_iq" },
    FormatSpec { name: "IQ2_XS", abi_kind: ABI_IQ2_XS, block_elems: 256, block_bytes: 74, mod_name: "ggml_gemv_iq" },
    FormatSpec { name: "IQ3_XXS", abi_kind: ABI_IQ3_XXS, block_elems: 256, block_bytes: 98, mod_name: "ggml_gemv_iq" },
    FormatSpec { name: "IQ1_S", abi_kind: ABI_IQ1_S, block_elems: 256, block_bytes: 50, mod_name: "ggml_gemv_iq" },
    FormatSpec { name: "IQ3_S", abi_kind: ABI_IQ3_S, block_elems: 256, block_bytes: 110, mod_name: "ggml_gemv_iq" },
    FormatSpec { name: "IQ2_S", abi_kind: ABI_IQ2_S, block_elems: 256, block_bytes: 82, mod_name: "ggml_gemv_iq" },
    FormatSpec { name: "IQ1_M", abi_kind: ABI_IQ1_M, block_elems: 256, block_bytes: 56, mod_name: "ggml_gemv_iq" },
    FormatSpec { name: "TQ1_0", abi_kind: ABI_TQ1_0, block_elems: 256, block_bytes: 54, mod_name: "ggml_gemv_iq" },
    FormatSpec { name: "TQ2_0", abi_kind: ABI_TQ2_0, block_elems: 256, block_bytes: 66, mod_name: "ggml_gemv_iq" },
];

fn make_test_blocks(
    abi_kind: u32,
    out_dim: usize,
    in_dim: usize,
    block_elems: usize,
    block_bytes: usize,
) -> Vec<u8> {
    let rb = (in_dim / block_elems) * block_bytes;
    let mut raw: Vec<u8> = (0..out_dim * rb)
        .map(|i| ((i * 37 + 46) & 0xFF) as u8)
        .collect();
    if abi_kind == ABI_F32 {
        for slot in 0..(raw.len() / 4) {
            let val = (slot as f32) * 0.125 - 2.0;
            raw[slot * 4..slot * 4 + 4].copy_from_slice(&val.to_le_bytes());
        }
        return raw;
    }
    if abi_kind == ABI_F16 {
        for slot in 0..(raw.len() / 2) {
            let sign = if slot % 3 == 0 { 0x8000u16 } else { 0u16 };
            let bits = sign | (0x3400u16 + ((slot * 17) as u16 & 0x07FF));
            raw[slot * 2..slot * 2 + 2].copy_from_slice(&bits.to_le_bytes());
        }
        return raw;
    }
    if abi_kind == ABI_BF16 {
        for slot in 0..(raw.len() / 2) {
            let val = (((slot % 19) as f32) - 9.0) * 0.25;
            let top = (val.to_bits() >> 16) as u16;
            raw[slot * 2..slot * 2 + 2].copy_from_slice(&top.to_le_bytes());
        }
        return raw;
    }

    let scales_f16: [(u8, u8); 4] = [(0x00, 0x38), (0x00, 0xB8), (0x00, 0x00), (0x00, 0x34)];
    let nb = in_dim / block_elems;
    for row in 0..out_dim {
        for b in 0..nb {
            let off = row * rb + b * block_bytes;
            let sc_pair = scales_f16[(row + b + 3) % scales_f16.len()];
            match abi_kind {
                ABI_MXFP4 => {
                    raw[off] = if row + b == 0 {
                        0
                    } else if row + b == 1 {
                        1
                    } else {
                        (126 + ((row + b) % 4)) as u8
                    };
                }
                ABI_Q2_K => {
                    raw[off + 80] = sc_pair.0;
                    raw[off + 81] = sc_pair.1;
                    raw[off + 82] = 0x00;
                    raw[off + 83] = 0x34;
                }
                ABI_Q3_K => {
                    raw[off + 108] = sc_pair.0;
                    raw[off + 109] = sc_pair.1;
                }
                ABI_Q4_1 | ABI_Q5_1 | ABI_Q4_K | ABI_Q5_K => {
                    raw[off] = sc_pair.0;
                    raw[off + 1] = sc_pair.1;
                    raw[off + 2] = 0x00;
                    raw[off + 3] = if (row + b) % 2 == 0 { 0x34 } else { 0xB4 };
                }
                ABI_Q6_K => {
                    raw[off + 208] = sc_pair.0;
                    raw[off + 209] = sc_pair.1;
                }
                ABI_IQ1_M => {
                    let s_bits = u16::from(sc_pair.0) | (u16::from(sc_pair.1) << 8);
                    for k in 0..4usize {
                        let w_off = off + 48 + k * 2;
                        let low = u16::from_le_bytes([raw[w_off], raw[w_off + 1]]) & 0x0FFF;
                        let nib = (s_bits >> (k * 4)) & 0x000F;
                        raw[w_off..w_off + 2].copy_from_slice(&(low | (nib << 12)).to_le_bytes());
                    }
                }
                ABI_TQ1_0 => {
                    for i in 0..48usize {
                        raw[off + i] %= 243;
                    }
                    for i in 48..52usize {
                        raw[off + i] %= 81;
                    }
                    raw[off + 52] = sc_pair.0;
                    raw[off + 53] = sc_pair.1;
                }
                ABI_TQ2_0 => {
                    raw[off + 64] = sc_pair.0;
                    raw[off + 65] = sc_pair.1;
                }
                _ => {
                    raw[off] = sc_pair.0;
                    raw[off + 1] = sc_pair.1;
                }
            }
        }
    }
    raw
}

#[inline]
fn rd_u16(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn rd_u32(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn rd_u64(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

fn ref_gemv_row(
    abi_kind: u32,
    row_bytes_data: &[u8],
    x: &[f32],
    iq_bytes: &[u8],
) -> Result<f64, String> {
    let iq4nl = &iq_bytes[IQ_OFF_KVALUES_IQ4NL as usize..IQ_OFF_KVALUES_IQ4NL as usize + 16];
    let mxfp4 = &iq_bytes[IQ_OFF_KVALUES_MXFP4 as usize..IQ_OFF_KVALUES_MXFP4 as usize + 16];
    let ksigns = &iq_bytes[IQ_OFF_KSIGNS_IQ2XS as usize..IQ_OFF_KSIGNS_IQ2XS as usize + 128];
    let kmask = &iq_bytes[IQ_OFF_KMASK_IQ2XS as usize..IQ_OFF_KMASK_IQ2XS as usize + 8];

    let in_dim = x.len();
    let mut acc = 0.0f64;

    match abi_kind {
        ABI_F32 => {
            for (i, &xi) in x.iter().enumerate() {
                let w = f32::from_bits(rd_u32(row_bytes_data, i * 4));
                acc += f64::from(w) * f64::from(xi);
            }
            Ok(acc)
        }
        ABI_F16 => {
            for (i, &xi) in x.iter().enumerate() {
                let w = f16_bits_to_f32(rd_u16(row_bytes_data, i * 2));
                acc += f64::from(w) * f64::from(xi);
            }
            Ok(acc)
        }
        ABI_BF16 => {
            for (i, &xi) in x.iter().enumerate() {
                let w = u32_to_f32(u32::from(rd_u16(row_bytes_data, i * 2)) << 16);
                acc += f64::from(w) * f64::from(xi);
            }
            Ok(acc)
        }
        ABI_Q4_0 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes_data[b * 18..(b + 1) * 18];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                for j in 0..16 {
                    let bv = blk[2 + j];
                    acc += f64::from((bv & 0x0F) as i32 - 8) * d * f64::from(x[b * 32 + j]);
                    acc += f64::from((bv >> 4) as i32 - 8) * d * f64::from(x[b * 32 + 16 + j]);
                }
            }
            Ok(acc)
        }
        ABI_Q4_1 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes_data[b * 20..(b + 1) * 20];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                let m = f64::from(f16_bits_to_f32(rd_u16(blk, 2)));
                for j in 0..16 {
                    let bv = blk[4 + j];
                    acc += (f64::from(bv & 0x0F) * d + m) * f64::from(x[b * 32 + j]);
                    acc += (f64::from(bv >> 4) * d + m) * f64::from(x[b * 32 + 16 + j]);
                }
            }
            Ok(acc)
        }
        ABI_Q5_0 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes_data[b * 22..(b + 1) * 22];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                let qh = rd_u32(blk, 2);
                for j in 0..16 {
                    let bv = blk[6 + j];
                    let q0 = (bv & 0x0F) | (((qh >> j) & 1) << 4) as u8;
                    let q1 = (bv >> 4) | (((qh >> (j + 16)) & 1) << 4) as u8;
                    acc += f64::from(q0 as i32 - 16) * d * f64::from(x[b * 32 + j]);
                    acc += f64::from(q1 as i32 - 16) * d * f64::from(x[b * 32 + 16 + j]);
                }
            }
            Ok(acc)
        }
        ABI_Q5_1 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes_data[b * 24..(b + 1) * 24];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                let m = f64::from(f16_bits_to_f32(rd_u16(blk, 2)));
                let qh = rd_u32(blk, 4);
                for j in 0..16 {
                    let bv = blk[8 + j];
                    let q0 = (bv & 0x0F) | (((qh >> j) & 1) << 4) as u8;
                    let q1 = (bv >> 4) | (((qh >> (j + 16)) & 1) << 4) as u8;
                    acc += (f64::from(q0) * d + m) * f64::from(x[b * 32 + j]);
                    acc += (f64::from(q1) * d + m) * f64::from(x[b * 32 + 16 + j]);
                }
            }
            Ok(acc)
        }
        ABI_Q8_0 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes_data[b * 34..(b + 1) * 34];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                for j in 0..32 {
                    let q = blk[2 + j] as i8;
                    acc += f64::from(q) * d * f64::from(x[b * 32 + j]);
                }
            }
            Ok(acc)
        }
        ABI_IQ4_NL => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes_data[b * 18..(b + 1) * 18];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                for j in 0..16 {
                    let bv = blk[2 + j];
                    let q0 = iq4nl[(bv & 0x0F) as usize] as i8;
                    let q1 = iq4nl[(bv >> 4) as usize] as i8;
                    acc += f64::from(q0) * d * f64::from(x[b * 32 + j]);
                    acc += f64::from(q1) * d * f64::from(x[b * 32 + 16 + j]);
                }
            }
            Ok(acc)
        }
        ABI_MXFP4 => {
            for b in 0..(in_dim / 32) {
                let blk = &row_bytes_data[b * 17..(b + 1) * 17];
                let ex = u32::from(blk[0]);
                let d_bits = if ex < 2 {
                    0x0020_0000u32 << ex
                } else {
                    (ex - 1) << 23
                };
                let d = f64::from(u32_to_f32(d_bits));
                for j in 0..16 {
                    let bv = blk[1 + j];
                    let q0 = mxfp4[(bv & 0x0F) as usize] as i8;
                    let q1 = mxfp4[(bv >> 4) as usize] as i8;
                    acc += f64::from(q0) * d * f64::from(x[b * 32 + j]);
                    acc += f64::from(q1) * d * f64::from(x[b * 32 + 16 + j]);
                }
            }
            Ok(acc)
        }
        ABI_Q2_K => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 84..(b + 1) * 84];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 80)));
                let dmin = f64::from(f16_bits_to_f32(rd_u16(blk, 82)));
                let mut is_idx = 0usize;
                let mut x_off = b * 256;
                for chunk in 0..2 {
                    let q = &blk[16 + chunk * 32..16 + (chunk + 1) * 32];
                    for it in 0..4 {
                        let sh = it * 2;
                        for half in 0..2 {
                            let sc = blk[is_idx];
                            is_idx += 1;
                            let dl = d * f64::from(sc & 0x0F);
                            let ml = dmin * f64::from(sc >> 4);
                            for lv in 0..16 {
                                let qv = (q[half * 16 + lv] >> sh) & 3;
                                acc += (dl * f64::from(qv) - ml) * f64::from(x[x_off + lv]);
                            }
                            x_off += 16;
                        }
                    }
                }
            }
            Ok(acc)
        }
        ABI_Q3_K => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 110..(b + 1) * 110];
                let a0 = rd_u32(blk, 96);
                let a1 = rd_u32(blk, 100);
                let tmp = rd_u32(blk, 104);
                let words = [
                    (a0 & 0x0F0F_0F0F) | ((tmp & 0x0303_0303) << 4),
                    (a1 & 0x0F0F_0F0F) | (((tmp >> 2) & 0x0303_0303) << 4),
                    ((a0 >> 4) & 0x0F0F_0F0F) | (((tmp >> 4) & 0x0303_0303) << 4),
                    ((a1 >> 4) & 0x0F0F_0F0F) | (((tmp >> 6) & 0x0303_0303) << 4),
                ];
                let mut sc = [0u8; 16];
                for (wi, w) in words.iter().enumerate() {
                    sc[wi * 4..wi * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
                let d_all = f64::from(f16_bits_to_f32(rd_u16(blk, 108)));
                let mut x_off = b * 256;
                let mut is_idx = 0usize;
                let mut m: u8 = 1;
                for chunk in 0..2 {
                    let q = &blk[32 + chunk * 32..32 + (chunk + 1) * 32];
                    for it in 0..4 {
                        let sh = it * 2;
                        for half in 0..2 {
                            let s = f64::from(sc[is_idx]) - 32.0;
                            is_idx += 1;
                            for lv in 0..16 {
                                let bias = if (blk[half * 16 + lv] & m) != 0 { 0 } else { 4 };
                                let qv = (((q[half * 16 + lv] >> sh) & 3) as i32) - bias;
                                acc += d_all * s * f64::from(qv) * f64::from(x[x_off + lv]);
                            }
                            x_off += 16;
                        }
                        m <<= 1;
                    }
                }
            }
            Ok(acc)
        }
        ABI_Q4_K | ABI_Q5_K => {
            let bb = if abi_kind == ABI_Q5_K { 176 } else { 144 };
            let qs_off = if abi_kind == ABI_Q5_K { 48 } else { 16 };
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * bb..(b + 1) * bb];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                let dmin = f64::from(f16_bits_to_f32(rd_u16(blk, 2)));
                let sc_bytes = &blk[4..16];
                let dec = |jj: usize| -> (u8, u8) {
                    if jj < 4 {
                        (sc_bytes[jj] & 63, sc_bytes[jj + 4] & 63)
                    } else {
                        (
                            (sc_bytes[jj + 4] & 0x0F) | ((sc_bytes[jj - 4] >> 6) << 4),
                            (sc_bytes[jj + 4] >> 4) | ((sc_bytes[jj] >> 6) << 4),
                        )
                    }
                };
                for chunk in 0..4 {
                    let (sc1, m1) = dec(chunk * 2);
                    let (sc2, m2) = dec(chunk * 2 + 1);
                    for lv in 0..32 {
                        let qb = blk[qs_off + chunk * 32 + lv];
                        let hi1 = if abi_kind == ABI_Q5_K && (blk[16 + lv] & (1 << (chunk * 2))) != 0 {
                            16
                        } else {
                            0
                        };
                        let hi2 = if abi_kind == ABI_Q5_K && (blk[16 + lv] & (1 << (chunk * 2 + 1))) != 0 {
                            16
                        } else {
                            0
                        };
                        acc += (d * f64::from(sc1) * f64::from((qb & 0x0F) + hi1)
                            - dmin * f64::from(m1))
                            * f64::from(x[b * 256 + chunk * 64 + lv]);
                        acc += (d * f64::from(sc2) * f64::from((qb >> 4) + hi2)
                            - dmin * f64::from(m2))
                            * f64::from(x[b * 256 + chunk * 64 + 32 + lv]);
                    }
                }
            }
            Ok(acc)
        }
        ABI_Q6_K => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 210..(b + 1) * 210];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 208)));
                for half in 0..2 {
                    let ql_h = &blk[half * 64..(half + 1) * 64];
                    let qh_h = &blk[128 + half * 32..128 + (half + 1) * 32];
                    let sc_h = &blk[192 + half * 8..192 + (half + 1) * 8];
                    let base = b * 256 + half * 128;
                    for lv in 0..32 {
                        let is_idx = lv / 16;
                        let qhv = qh_h[lv];
                        let q1 = ((ql_h[lv] & 0x0F) | ((qhv & 3) << 4)) as i32 - 32;
                        let q2 = ((ql_h[lv + 32] & 0x0F) | (((qhv >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql_h[lv] >> 4) | (((qhv >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql_h[lv + 32] >> 4) | (((qhv >> 6) & 3) << 4)) as i32 - 32;
                        acc += d * f64::from(sc_h[is_idx] as i8) * f64::from(q1) * f64::from(x[base + lv]);
                        acc += d * f64::from(sc_h[is_idx + 2] as i8) * f64::from(q2) * f64::from(x[base + lv + 32]);
                        acc += d * f64::from(sc_h[is_idx + 4] as i8) * f64::from(q3) * f64::from(x[base + lv + 64]);
                        acc += d * f64::from(sc_h[is_idx + 6] as i8) * f64::from(q4) * f64::from(x[base + lv + 96]);
                    }
                }
            }
            Ok(acc)
        }
        ABI_IQ4_XS => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 136..(b + 1) * 136];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                let sh = rd_u16(blk, 2);
                let sl = &blk[4..8];
                for ib in 0..8 {
                    let ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0x0F) as i32
                        | ((((sh >> (2 * ib)) & 3) as i32) << 4);
                    let dl = d * f64::from(ls - 32);
                    for jv in 0..16 {
                        let bv = blk[8 + ib * 16 + jv];
                        acc += f64::from(iq4nl[(bv & 0x0F) as usize] as i8) * dl * f64::from(x[b * 256 + ib * 32 + jv]);
                        acc += f64::from(iq4nl[(bv >> 4) as usize] as i8) * dl * f64::from(x[b * 256 + ib * 32 + 16 + jv]);
                    }
                }
            }
            Ok(acc)
        }
        ABI_IQ2_XXS => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 66..(b + 1) * 66];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                for ib in 0..8 {
                    let c = &blk[2 + ib * 8..2 + (ib + 1) * 8];
                    let aux32 = rd_u32(c, 4);
                    let db = d * (0.5 + f64::from(aux32 >> 28)) * 0.25;
                    for lv in 0..4 {
                        let grid = rd_u64(iq_bytes, IQ_OFF_IQ2XXS_GRID as usize + usize::from(c[lv]) * 8);
                        let signs = ksigns[((aux32 >> (7 * lv)) & 127) as usize];
                        for jv in 0..8 {
                            let mag = f64::from(((grid >> (8 * jv)) & 0xFF) as u32);
                            let w = db * if (signs & kmask[jv]) != 0 { -mag } else { mag };
                            acc += w * f64::from(x[b * 256 + ib * 32 + lv * 8 + jv]);
                        }
                    }
                }
            }
            Ok(acc)
        }
        ABI_IQ2_XS => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 74..(b + 1) * 74];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                for ib in 0..8 {
                    let sc = blk[66 + ib];
                    let dbs = [
                        d * (0.5 + f64::from(sc & 0x0F)) * 0.25,
                        d * (0.5 + f64::from(sc >> 4)) * 0.25,
                    ];
                    for lv in 0..4 {
                        let q = rd_u16(blk, 2 + (ib * 4 + lv) * 2);
                        let grid = rd_u64(iq_bytes, IQ_OFF_IQ2XS_GRID as usize + usize::from(q & 511) * 8);
                        let signs = ksigns[usize::from(q >> 9)];
                        for jv in 0..8 {
                            let mag = f64::from(((grid >> (8 * jv)) & 0xFF) as u32);
                            let w = dbs[lv / 2] * if (signs & kmask[jv]) != 0 { -mag } else { mag };
                            acc += w * f64::from(x[b * 256 + ib * 32 + lv * 8 + jv]);
                        }
                    }
                }
            }
            Ok(acc)
        }
        ABI_IQ3_XXS => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 98..(b + 1) * 98];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                for ib in 0..8 {
                    let aux32 = rd_u32(blk, 66 + 4 * ib);
                    let db = d * (0.5 + f64::from(aux32 >> 28)) * 0.5;
                    for lv in 0..4 {
                        let sb = ksigns[((aux32 >> (7 * lv)) & 127) as usize];
                        let g1 = rd_u32(iq_bytes, IQ_OFF_IQ3XXS_GRID as usize + usize::from(blk[2 + ib * 8 + 2 * lv]) * 4);
                        let g2 = rd_u32(iq_bytes, IQ_OFF_IQ3XXS_GRID as usize + usize::from(blk[2 + ib * 8 + 2 * lv + 1]) * 4);
                        for jv in 0..4 {
                            let m1 = f64::from((g1 >> (8 * jv)) & 0xFF);
                            let m2 = f64::from((g2 >> (8 * jv)) & 0xFF);
                            acc += db * if (sb & kmask[jv]) != 0 { -m1 } else { m1 } * f64::from(x[b * 256 + ib * 32 + lv * 8 + jv]);
                            acc += db * if (sb & kmask[jv + 4]) != 0 { -m2 } else { m2 } * f64::from(x[b * 256 + ib * 32 + lv * 8 + jv + 4]);
                        }
                    }
                }
            }
            Ok(acc)
        }
        ABI_IQ1_S => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 50..(b + 1) * 50];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                for ib in 0..8 {
                    let qh_ib = rd_u16(blk, 34 + 2 * ib);
                    let dl = d * f64::from(2 * ((qh_ib >> 12) & 7) + 1);
                    let delta = if (qh_ib & 0x8000) != 0 { -0.125 } else { 0.125 };
                    for lv in 0..4 {
                        let idx = usize::from(blk[2 + 4 * ib + lv]) | (usize::from((qh_ib >> (3 * lv)) & 7) << 8);
                        let grid = rd_u32(iq_bytes, IQ_OFF_IQ1S_GRID_GPU as usize + idx * 4);
                        for jv in 0..8 {
                            let sh = (jv & 3) * 8 + (jv >> 2) * 4;
                            let elem = ((grid >> sh) & 0x0F) as i32 - 1;
                            acc += dl * (f64::from(elem) + delta) * f64::from(x[b * 256 + ib * 32 + lv * 8 + jv]);
                        }
                    }
                }
            }
            Ok(acc)
        }
        ABI_IQ3_S => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 110..(b + 1) * 110];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                for ib in 0..8 {
                    let sc = blk[106 + (ib / 2)];
                    let sc_nib = if (ib & 1) != 0 { sc >> 4 } else { sc & 0x0F };
                    let db = d * f64::from(1 + 2 * sc_nib);
                    let qh_b = u32::from(blk[66 + ib]);
                    for lv in 0..4 {
                        let idx1 = usize::from(blk[2 + ib * 8 + 2 * lv]) | (((qh_b << (8 - 2 * lv)) & 256) as usize);
                        let idx2 = usize::from(blk[2 + ib * 8 + 2 * lv + 1]) | (((qh_b << (7 - 2 * lv)) & 256) as usize);
                        let g1 = rd_u32(iq_bytes, IQ_OFF_IQ3S_GRID as usize + idx1 * 4);
                        let g2 = rd_u32(iq_bytes, IQ_OFF_IQ3S_GRID as usize + idx2 * 4);
                        let sb = blk[74 + ib * 4 + lv];
                        for jv in 0..4 {
                            let m1 = f64::from((g1 >> (8 * jv)) & 0xFF);
                            let m2 = f64::from((g2 >> (8 * jv)) & 0xFF);
                            acc += db * if (sb & kmask[jv]) != 0 { -m1 } else { m1 } * f64::from(x[b * 256 + ib * 32 + lv * 8 + jv]);
                            acc += db * if (sb & kmask[jv + 4]) != 0 { -m2 } else { m2 } * f64::from(x[b * 256 + ib * 32 + lv * 8 + jv + 4]);
                        }
                    }
                }
            }
            Ok(acc)
        }
        ABI_IQ2_S => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 82..(b + 1) * 82];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 0)));
                for ib in 0..8 {
                    let sc = blk[74 + ib];
                    let dbs = [
                        d * (0.5 + f64::from(sc & 0x0F)) * 0.25,
                        d * (0.5 + f64::from(sc >> 4)) * 0.25,
                    ];
                    let qh_b = u32::from(blk[66 + ib]);
                    for lv in 0..4 {
                        let idx = usize::from(blk[2 + ib * 4 + lv]) | (((qh_b << (8 - 2 * lv)) & 0x300) as usize);
                        let grid = rd_u64(iq_bytes, IQ_OFF_IQ2S_GRID as usize + idx * 8);
                        let sb = blk[34 + ib * 4 + lv];
                        for jv in 0..8 {
                            let mag = f64::from(((grid >> (8 * jv)) & 0xFF) as u32);
                            let w = dbs[lv / 2] * if (sb & kmask[jv]) != 0 { -mag } else { mag };
                            acc += w * f64::from(x[b * 256 + ib * 32 + lv * 8 + jv]);
                        }
                    }
                }
            }
            Ok(acc)
        }
        ABI_IQ1_M => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 56..(b + 1) * 56];
                let sc_arr = [
                    rd_u16(blk, 48),
                    rd_u16(blk, 50),
                    rd_u16(blk, 52),
                    rd_u16(blk, 54),
                ];
                let scale_u16 = (sc_arr[0] >> 12)
                    | ((sc_arr[1] >> 8) & 0x00F0)
                    | ((sc_arr[2] >> 4) & 0x0F00)
                    | (sc_arr[3] & 0xF000);
                let d = f64::from(f16_bits_to_f32(scale_u16));
                for ib in 0..8 {
                    let word = sc_arr[ib / 2];
                    let sh = 6 * (ib % 2);
                    let dls = [
                        d * f64::from(2 * ((word >> sh) & 7) + 1),
                        d * f64::from(2 * ((word >> (sh + 3)) & 7) + 1),
                    ];
                    let qh0 = u32::from(blk[32 + 2 * ib]);
                    let qh1 = u32::from(blk[32 + 2 * ib + 1]);
                    let idxs = [
                        usize::from(blk[4 * ib]) | ((qh0 << 8) & 0x700) as usize,
                        usize::from(blk[4 * ib + 1]) | ((qh0 << 4) & 0x700) as usize,
                        usize::from(blk[4 * ib + 2]) | ((qh1 << 8) & 0x700) as usize,
                        usize::from(blk[4 * ib + 3]) | ((qh1 << 4) & 0x700) as usize,
                    ];
                    let deltas = [
                        if (qh0 & 0x08) != 0 { -0.125 } else { 0.125 },
                        if (qh0 & 0x80) != 0 { -0.125 } else { 0.125 },
                        if (qh1 & 0x08) != 0 { -0.125 } else { 0.125 },
                        if (qh1 & 0x80) != 0 { -0.125 } else { 0.125 },
                    ];
                    for lv in 0..4 {
                        let grid = rd_u32(iq_bytes, IQ_OFF_IQ1S_GRID_GPU as usize + idxs[lv] * 4);
                        for jv in 0..8 {
                            let gsh = (jv & 3) * 8 + (jv >> 2) * 4;
                            let elem = ((grid >> gsh) & 0x0F) as i32 - 1;
                            acc += dls[lv / 2] * (f64::from(elem) + deltas[lv]) * f64::from(x[b * 256 + ib * 32 + lv * 8 + jv]);
                        }
                    }
                }
            }
            Ok(acc)
        }
        ABI_TQ1_0 => {
            const POW3: [u32; 5] = [1, 3, 9, 27, 81];
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 54..(b + 1) * 54];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 52)));
                let mut xi_idx = b * 256;
                for (start, end, n_trits) in [(0usize, 32usize, 5usize), (32, 48, 5), (48, 52, 4)] {
                    for &p in &POW3[..n_trits] {
                        for &byte_val in &blk[start..end] {
                            let q = (u32::from(byte_val) * p) & 0xFF;
                            let trit = ((q * 3) >> 8) as i32 - 1;
                            acc += f64::from(trit) * d * f64::from(x[xi_idx]);
                            xi_idx += 1;
                        }
                    }
                }
            }
            Ok(acc)
        }
        ABI_TQ2_0 => {
            for b in 0..(in_dim / 256) {
                let blk = &row_bytes_data[b * 66..(b + 1) * 66];
                let d = f64::from(f16_bits_to_f32(rd_u16(blk, 64)));
                let mut xi_idx = b * 256;
                for chunk in 0..2 {
                    let q = &blk[chunk * 32..(chunk + 1) * 32];
                    for lv in 0..4 {
                        let sh = lv * 2;
                        for &byte_val in q {
                            let trit = ((byte_val >> sh) & 3) as i32 - 1;
                            acc += f64::from(trit) * d * f64::from(x[xi_idx]);
                            xi_idx += 1;
                        }
                    }
                }
            }
            Ok(acc)
        }
        _ => Err(format!("Unknown abi_kind {abi_kind}")),
    }
}

pub fn verify_all_25_formats(
    modules: &[(&'static str, Vec<u32>)],
    iq_header: &Path,
) -> Result<(), String> {
    let iq_bytes = load_iq_blob_from_header(iq_header)?;
    for (mod_name, words) in modules {
        validate_spirv_words(mod_name, words)?;
    }

    let find_mod = |name: &str| -> Result<&[u32], String> {
        modules
            .iter()
            .find(|(n, _)| *n == name)
            .map(|(_, w)| w.as_slice())
            .ok_or_else(|| format!("missing module {name}"))
    };

    for spec in &ALL_25_SPEC {
        let mod_words = find_mod(spec.mod_name)?;
        let in_dim = (spec.block_elems * 2).max(256);
        let rb = (in_dim / spec.block_elems) * spec.block_bytes;
        let out_dim = 5usize;
        let w_bytes = make_test_blocks(spec.abi_kind, out_dim, in_dim, spec.block_elems, spec.block_bytes);
        let x: Vec<f32> = (0..in_dim)
            .map(|i| (((i % 17) as f32) - 8.0) * 0.125)
            .collect();

        let y_head = simulate_spirv_gemv(
            mod_words,
            &GemvDispatch {
                x_f32: &x,
                w_bytes: &w_bytes,
                iq_bytes: &iq_bytes,
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                row_offset: 0,
                row_bytes: rb as u32,
                abi_kind: spec.abi_kind,
                num_workgroups: 2,
                num_workgroups_y: 1,
            },
        )?;
        let y_tail = simulate_spirv_gemv(
            mod_words,
            &GemvDispatch {
                x_f32: &x,
                w_bytes: &w_bytes,
                iq_bytes: &iq_bytes,
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                row_offset: 2,
                row_bytes: rb as u32,
                abi_kind: spec.abi_kind,
                num_workgroups: 4,
                num_workgroups_y: 1,
            },
        )?;
        let mut y_sim = y_head;
        y_sim.extend(y_tail);
        let expected_keys: Vec<u32> = (0..out_dim as u32).collect();
        let got_keys: Vec<u32> = y_sim.keys().copied().collect();
        if got_keys != expected_keys {
            return Err(format!("{}: output keys mismatch {:?}", spec.name, got_keys));
        }

        for row in 0..out_dim {
            let ref_val = ref_gemv_row(spec.abi_kind, &w_bytes[row * rb..(row + 1) * rb], &x, &iq_bytes)?;
            let got = f64::from(y_sim[&(row as u32)]);
            let tol = 1e-4_f64.max(ref_val.abs() * 1e-4);
            let diff = (got - ref_val).abs();
            if !got.is_finite() || diff > tol {
                return Err(format!(
                    "{} (abi={}) row={row}: sim={got} != ref={ref_val} (diff={diff})",
                    spec.name, spec.abi_kind
                ));
            }
        }
    }

    // 2D batched prefill (wg_y > 0, batch = 3)
    let batch_size = 3usize;
    for spec in &ALL_25_SPEC {
        let mod_words = find_mod(spec.mod_name)?;
        let in_dim = (spec.block_elems * 2).max(256);
        let rb = (in_dim / spec.block_elems) * spec.block_bytes;
        let out_dim = 5usize;
        let w_bytes = make_test_blocks(spec.abi_kind, out_dim, in_dim, spec.block_elems, spec.block_bytes);
        let mut x_batch = Vec::with_capacity(batch_size * in_dim);
        for b in 0..batch_size {
            for i in 0..in_dim {
                x_batch.push((((i + b * 5) % 17) as f32 - 8.0) * 0.125);
            }
        }

        let y_head = simulate_spirv_gemv(
            mod_words,
            &GemvDispatch {
                x_f32: &x_batch,
                w_bytes: &w_bytes,
                iq_bytes: &iq_bytes,
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                row_offset: 0,
                row_bytes: rb as u32,
                abi_kind: spec.abi_kind,
                num_workgroups: 2,
                num_workgroups_y: batch_size as u32,
            },
        )?;
        let y_tail = simulate_spirv_gemv(
            mod_words,
            &GemvDispatch {
                x_f32: &x_batch,
                w_bytes: &w_bytes,
                iq_bytes: &iq_bytes,
                out_dim: out_dim as u32,
                in_dim: in_dim as u32,
                row_offset: 2,
                row_bytes: rb as u32,
                abi_kind: spec.abi_kind,
                num_workgroups: 4,
                num_workgroups_y: batch_size as u32,
            },
        )?;
        let mut y_sim = y_head;
        y_sim.extend(y_tail);
        let expected_keys: Vec<u32> = (0..(batch_size * out_dim) as u32).collect();
        let got_keys: Vec<u32> = y_sim.keys().copied().collect();
        if got_keys != expected_keys {
            return Err(format!(
                "{} batch={batch_size}: output keys mismatch {:?}",
                spec.name, got_keys
            ));
        }
        for b in 0..batch_size {
            let x_tok = &x_batch[b * in_dim..(b + 1) * in_dim];
            for row in 0..out_dim {
                let ref_val =
                    ref_gemv_row(spec.abi_kind, &w_bytes[row * rb..(row + 1) * rb], x_tok, &iq_bytes)?;
                let got = f64::from(y_sim[&((b * out_dim + row) as u32)]);
                let tol = 1e-4_f64.max(ref_val.abs() * 1e-4);
                let diff = (got - ref_val).abs();
                if !got.is_finite() || diff > tol {
                    return Err(format!(
                        "{} (abi={}) batch={b} row={row}: sim={got} != ref={ref_val} (diff={diff})",
                        spec.name, spec.abi_kind
                    ));
                }
            }
        }
    }

    Ok(())
}
