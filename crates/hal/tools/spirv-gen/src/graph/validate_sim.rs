//! Structural + capability + CFG + SSA validator, lockstep 32-lane SPIR-V VM with barrier divergence
//! checking, and end-to-end numerical verification across all 7 graph shaders.

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

use crate::spirv::{
    BUILTIN_LOCAL_INVOCATION_ID, CAP_SHADER, DEC_BINDING, DEC_BUILTIN, EXEC_MODE_LOCALSIZE,
    GLSL_COS, GLSL_EXP, GLSL_FABS, GLSL_FCLAMP, GLSL_FMAX, GLSL_FMIN, GLSL_ROUND_EVEN, GLSL_SIN,
    GLSL_SQRT, GLSL_TANH, GLSL_UNPACK_HALF2X16, LOCAL_SIZE_X, OP_ACCESS_CHAIN, OP_BITCAST,
    OP_BITWISE_AND, OP_BITWISE_OR, OP_BITWISE_XOR, OP_BRANCH, OP_BRANCH_COND, OP_CAPABILITY,
    OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_CONSTANT_FALSE, OP_CONSTANT_TRUE, OP_CONTROL_BARRIER,
    OP_CONVERT_FTOS, OP_CONVERT_FTOU, OP_CONVERT_STOF, OP_CONVERT_UTOF, OP_DECORATE,
    OP_EXECUTION_MODE, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_F_ORD_EQUAL, OP_F_ORD_GREATER_THAN,
    OP_F_ORD_GREATER_THAN_EQUAL, OP_F_ORD_LESS_THAN, OP_F_ORD_LESS_THAN_EQUAL, OP_FADD, OP_FDIV,
    OP_FMUL, OP_FNEGATE, OP_FSUB, OP_FUNCTION, OP_FUNCTION_END, OP_IADD, OP_IEQUAL, OP_IMUL,
    OP_INOT_EQUAL, OP_IS_NAN, OP_ISUB, OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT,
    OP_LOGICAL_OR, OP_LOOP_MERGE, OP_RETURN, OP_SELECT, OP_SELECTION_MERGE, OP_SGREATER_THAN,
    OP_SHL, OP_SHR_ARITH, OP_SHR_LOGICAL, OP_SLESS_THAN, OP_STORE, OP_SWITCH, OP_TYPE_ARRAY,
    OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_FUNCTION, OP_TYPE_INT, OP_TYPE_POINTER,
    OP_TYPE_RUNTIME_ARRAY, OP_TYPE_STRUCT, OP_TYPE_VECTOR, OP_TYPE_VOID, OP_UDIV,
    OP_UGREATER_THAN, OP_UGREATER_THAN_EQUAL, OP_ULESS_THAN, OP_ULESS_THAN_EQUAL, OP_UMOD,
    OP_VARIABLE, PRISM_SPIRV_MAGIC, PRISM_SPIRV_VERSION_1_3, SC_FUNCTION, SC_PUSH_CONSTANT,
    SC_WORKGROUP, decode_str, f16_bits_to_f32, f32_to_f16_bits, f32_to_u32, u32_to_f32,
};

fn op_spec(op: u32) -> Option<(bool, bool, &'static [usize])> {
    Some(match op {
        OP_EXT_INST_IMPORT => (false, true, &[]),
        OP_TYPE_VOID | OP_TYPE_BOOL | OP_TYPE_INT | OP_TYPE_FLOAT | OP_TYPE_STRUCT
        | OP_TYPE_FUNCTION => (false, true, &[]),
        OP_TYPE_VECTOR | OP_TYPE_RUNTIME_ARRAY => (false, true, &[1]),
        OP_TYPE_ARRAY => (false, true, &[1, 2]),
        OP_TYPE_POINTER => (false, true, &[2]),
        OP_CONSTANT_TRUE | OP_CONSTANT_FALSE | OP_CONSTANT | OP_VARIABLE => (true, true, &[]),
        OP_FUNCTION => (true, true, &[3]),
        OP_LABEL => (false, true, &[]),
        OP_LOAD => (true, true, &[2]),
        OP_STORE => (false, false, &[0, 1]),
        OP_ACCESS_CHAIN => (true, true, &[]),
        OP_COMPOSITE_EXTRACT => (true, true, &[2]),
        OP_EXT_INST => (true, true, &[]),
        OP_CONVERT_FTOU | OP_CONVERT_FTOS | OP_CONVERT_STOF | OP_CONVERT_UTOF | OP_BITCAST
        | OP_FNEGATE | OP_IS_NAN | OP_LOGICAL_NOT => (true, true, &[2]),
        OP_IADD
        | OP_FADD
        | OP_ISUB
        | OP_FSUB
        | OP_IMUL
        | OP_FMUL
        | OP_UDIV
        | OP_FDIV
        | OP_UMOD
        | OP_LOGICAL_OR
        | OP_LOGICAL_AND
        | OP_IEQUAL
        | OP_INOT_EQUAL
        | OP_UGREATER_THAN
        | OP_SGREATER_THAN
        | OP_UGREATER_THAN_EQUAL
        | OP_ULESS_THAN
        | OP_SLESS_THAN
        | OP_ULESS_THAN_EQUAL
        | OP_F_ORD_EQUAL
        | OP_F_ORD_LESS_THAN
        | OP_F_ORD_GREATER_THAN
        | OP_F_ORD_LESS_THAN_EQUAL
        | OP_F_ORD_GREATER_THAN_EQUAL
        | OP_SHR_LOGICAL
        | OP_SHR_ARITH
        | OP_SHL
        | OP_BITWISE_OR
        | OP_BITWISE_XOR
        | OP_BITWISE_AND => (true, true, &[2, 3]),
        OP_SELECT => (true, true, &[2, 3, 4]),
        OP_CONTROL_BARRIER => (false, false, &[0, 1, 2]),
        OP_LOOP_MERGE => (false, false, &[0, 1]),
        OP_SELECTION_MERGE | OP_BRANCH => (false, false, &[0]),
        OP_BRANCH_COND => (false, false, &[0, 1, 2]),
        OP_SWITCH | OP_RETURN | OP_FUNCTION_END => (false, false, &[]),
        _ => return None,
    })
}

pub fn validate_graph_spirv_words(name: &str, words: &[u32]) -> Result<(), String> {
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
    let mut caps: Vec<u32> = Vec::new();
    let mut ext_imports: Vec<String> = Vec::new();
    let mut local_size: Option<(u32, u32, u32)> = None;

    for (idx, (op, args)) in insts.iter().enumerate() {
        if *op == OP_CAPABILITY {
            caps.push(args[0]);
        } else if *op == OP_EXT_INST_IMPORT {
            ext_imports.push(decode_str(&args[1..])?);
        } else if *op == OP_EXECUTION_MODE && args[1] == EXEC_MODE_LOCALSIZE {
            local_size = Some((args[2], args[3], args[4]));
        }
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

    if caps != [CAP_SHADER] {
        return Err(format!("{name}: expected pure Shader capability, got {caps:?}"));
    }
    if ext_imports != ["GLSL.std.450"] {
        return Err(format!("{name}: expected only GLSL.std.450, got {ext_imports:?}"));
    }
    if local_size != Some((LOCAL_SIZE_X, 1, 1)) {
        return Err(format!(
            "{name}: expected LocalSize ({LOCAL_SIZE_X}, 1, 1), got {local_size:?}"
        ));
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
            let Some((has_ty, has_res, _)) = op_spec(*op) else {
                return Err(format!("{name}: unknown op {op} in function body"));
            };
            if has_res {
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
                OP_EXT_INST => {
                    used_ids.push(args[0]);
                    used_ids.push(args[2]);
                    used_ids.extend_from_slice(&args[4..]);
                }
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
// General Lockstep 32-Lane SPIR-V VM Simulator
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
enum RegVal {
    U32(u32),
    Bool(bool),
    Vec2(u32, u32),
    Vec3(u32, u32, u32),
    PtrSsbo(usize, u32),
    PtrPc(u32),
    PtrWg(u32, u32),
}

impl RegVal {
    fn as_u32(self) -> Result<u32, String> {
        match self {
            Self::U32(v) => Ok(v),
            other => Err(format!("Expected U32 register value, got {other:?}")),
        }
    }

    fn as_bool(self) -> Result<bool, String> {
        match self {
            Self::Bool(v) => Ok(v),
            other => Err(format!("Expected Bool register value, got {other:?}")),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum StopSite {
    Done,
    Barrier(u32, usize),
}

struct LaneState {
    lid: u32,
    regs: BTreeMap<u32, RegVal>,
    lmem: BTreeMap<u32, u32>,
    lbl: u32,
    ip: usize,
    done: bool,
}

fn eval_glsl_ext(ext_op: u32, args: &[u32]) -> Result<RegVal, String> {
    match ext_op {
        GLSL_UNPACK_HALF2X16 => {
            let u = args[0];
            Ok(RegVal::Vec2(
                f32_to_u32(f16_bits_to_f32((u & 0xFFFF) as u16)),
                f32_to_u32(f16_bits_to_f32((u >> 16) as u16)),
            ))
        }
        GLSL_ROUND_EVEN => Ok(RegVal::U32(f32_to_u32(u32_to_f32(args[0]).round_ties_even()))),
        GLSL_FABS => Ok(RegVal::U32(f32_to_u32(u32_to_f32(args[0]).abs()))),
        GLSL_SIN => Ok(RegVal::U32(f32_to_u32(u32_to_f32(args[0]).sin()))),
        GLSL_COS => Ok(RegVal::U32(f32_to_u32(u32_to_f32(args[0]).cos()))),
        GLSL_TANH => Ok(RegVal::U32(f32_to_u32(u32_to_f32(args[0]).tanh()))),
        GLSL_EXP => Ok(RegVal::U32(f32_to_u32(u32_to_f32(args[0]).exp()))),
        GLSL_SQRT => Ok(RegVal::U32(f32_to_u32(u32_to_f32(args[0]).sqrt()))),
        GLSL_FMIN => {
            let a = u32_to_f32(args[0]);
            let b = u32_to_f32(args[1]);
            if a.is_nan() {
                Ok(RegVal::U32(args[1]))
            } else if b.is_nan() {
                Ok(RegVal::U32(args[0]))
            } else {
                Ok(RegVal::U32(f32_to_u32(a.min(b))))
            }
        }
        GLSL_FMAX => {
            let a = u32_to_f32(args[0]);
            let b = u32_to_f32(args[1]);
            if a.is_nan() {
                Ok(RegVal::U32(args[1]))
            } else if b.is_nan() {
                Ok(RegVal::U32(args[0]))
            } else {
                Ok(RegVal::U32(f32_to_u32(a.max(b))))
            }
        }
        GLSL_FCLAMP => {
            let x = u32_to_f32(args[0]);
            let lo = u32_to_f32(args[1]);
            let hi = u32_to_f32(args[2]);
            if x.is_nan() {
                Ok(RegVal::U32(args[1]))
            } else {
                Ok(RegVal::U32(f32_to_u32(x.max(lo).min(hi))))
            }
        }
        _ => Err(format!("Unhandled GLSL.std.450 op {ext_op}")),
    }
}

type SharedBuf = Rc<RefCell<Vec<u32>>>;

pub fn simulate_graph_spirv(
    words: &[u32],
    ssbo_u32_buffers: &BTreeMap<usize, SharedBuf>,
    pc_vals: &[u32],
    grid: (u32, u32, u32),
) -> Result<(), String> {
    let mut consts: BTreeMap<u32, RegVal> = BTreeMap::new();
    let mut var_sc: BTreeMap<u32, u32> = BTreeMap::new();
    let mut bindings: BTreeMap<u32, usize> = BTreeMap::new();
    let mut builtins: BTreeMap<u32, u32> = BTreeMap::new();
    let mut wg_sizes: BTreeMap<u32, usize> = BTreeMap::new();
    let mut arr_lengths: BTreeMap<u32, usize> = BTreeMap::new();
    let mut ptr_pointees: BTreeMap<u32, u32> = BTreeMap::new();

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
            bindings.insert(args[0], args[2] as usize);
        } else if *op == OP_DECORATE && args[1] == DEC_BUILTIN {
            builtins.insert(args[0], args[2]);
        } else if *op == OP_CONSTANT {
            consts.insert(args[1], RegVal::U32(args[2]));
        } else if *op == OP_CONSTANT_TRUE {
            consts.insert(args[1], RegVal::Bool(true));
        } else if *op == OP_CONSTANT_FALSE {
            consts.insert(args[1], RegVal::Bool(false));
        } else if *op == OP_TYPE_ARRAY {
            arr_lengths.insert(args[0], consts[&args[2]].as_u32()? as usize);
        } else if *op == OP_TYPE_POINTER {
            ptr_pointees.insert(args[0], args[2]);
        } else if *op == OP_VARIABLE {
            var_sc.insert(args[1], args[2]);
            if args[2] == SC_WORKGROUP {
                let arr_t = ptr_pointees[&args[0]];
                wg_sizes.insert(args[1], arr_lengths[&arr_t]);
            }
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
    let (gx, gy, gz) = grid;

    for wid_z in 0..gz {
        for wid_y in 0..gy {
            for wid_x in 0..gx {
                let mut wg_mem: BTreeMap<u32, Vec<u32>> = wg_sizes
                    .iter()
                    .map(|(&vid, &sz)| (vid, vec![0u32; sz]))
                    .collect();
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
                    let mut stop_sites: Vec<StopSite> = Vec::with_capacity(LOCAL_SIZE_X as usize);
                    for s in &mut states {
                        if s.done {
                            stop_sites.push(StopSite::Done);
                            continue;
                        }
                        let lid = s.lid;
                        while !s.done {
                            let lbl = s.lbl;
                            let ip = s.ip;
                            let (op, args) = &blocks[&lbl][ip];
                            let op = *op;
                            s.ip += 1;

                            match op {
                                OP_CONTROL_BARRIER => {
                                    stop_sites.push(StopSite::Barrier(lbl, ip));
                                    break;
                                }
                                OP_RETURN => {
                                    s.done = true;
                                    stop_sites.push(StopSite::Done);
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
                                        let last = *idxs
                                            .last()
                                            .ok_or_else(|| "empty access indices".to_string())?;
                                        RegVal::PtrSsbo(b, last)
                                    } else if var_sc.get(&base) == Some(&SC_PUSH_CONSTANT) {
                                        RegVal::PtrPc(idxs[0])
                                    } else if var_sc.get(&base) == Some(&SC_WORKGROUP) {
                                        RegVal::PtrWg(base, idxs[0])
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
                                            RegVal::Vec3(wid_x, wid_y, wid_z)
                                        }
                                    } else {
                                        match s.regs[&ptr] {
                                            RegVal::PtrPc(idx) => {
                                                RegVal::U32(pc_vals[idx as usize])
                                            }
                                            RegVal::PtrWg(vid, idx) => {
                                                RegVal::U32(wg_mem[&vid][idx as usize])
                                            }
                                            RegVal::PtrSsbo(b_idx, idx) => {
                                                let buf_rc = ssbo_u32_buffers.get(&b_idx).ok_or_else(|| {
                                                    format!("missing SSBO binding {b_idx}")
                                                })?;
                                                let buf = buf_rc.try_borrow().map_err(|e| {
                                                    format!("borrow error on SSBO {b_idx}: {e}")
                                                })?;
                                                let i = idx as usize;
                                                if i >= buf.len() {
                                                    return Err(format!(
                                                        "OOB SSBO read binding={b_idx} idx={i} len={}",
                                                        buf.len()
                                                    ));
                                                }
                                                RegVal::U32(buf[i])
                                            }
                                            other => {
                                                return Err(format!("Invalid load ptr {other:?}"));
                                            }
                                        }
                                    };
                                    s.regs.insert(args[1], val);
                                }
                                OP_STORE => {
                                    let ptr = args[0];
                                    let val_i = s.regs[&args[1]].as_u32()?;
                                    if let Some(slot) = s.lmem.get_mut(&ptr) {
                                        *slot = val_i;
                                    } else {
                                        match s.regs[&ptr] {
                                            RegVal::PtrWg(vid, idx) => {
                                                if let Some(wvec) = wg_mem.get_mut(&vid) {
                                                    wvec[idx as usize] = val_i;
                                                }
                                            }
                                            RegVal::PtrSsbo(b_idx, idx) => {
                                                let buf_rc = ssbo_u32_buffers.get(&b_idx).ok_or_else(|| {
                                                    format!("missing SSBO binding {b_idx}")
                                                })?;
                                                let mut buf = buf_rc.try_borrow_mut().map_err(|e| {
                                                    format!("mut borrow error on SSBO {b_idx}: {e}")
                                                })?;
                                                let i = idx as usize;
                                                if i >= buf.len() {
                                                    return Err(format!(
                                                        "OOB SSBO write binding={b_idx} idx={i} len={}",
                                                        buf.len()
                                                    ));
                                                }
                                                buf[i] = val_i;
                                            }
                                            other => {
                                                return Err(format!("Invalid store ptr {other:?}"));
                                            }
                                        }
                                    }
                                }
                                OP_COMPOSITE_EXTRACT => {
                                    let v = match s.regs[&args[2]] {
                                        RegVal::Vec2(a, b) => match args[3] {
                                            0 => a,
                                            1 => b,
                                            i => return Err(format!("Vec2 extract {i} OOB")),
                                        },
                                        RegVal::Vec3(a, b, c) => match args[3] {
                                            0 => a,
                                            1 => b,
                                            2 => c,
                                            i => return Err(format!("Vec3 extract {i} OOB")),
                                        },
                                        other => {
                                            return Err(format!("Cannot extract from {other:?}"));
                                        }
                                    };
                                    s.regs.insert(args[1], RegVal::U32(v));
                                }
                                OP_EXT_INST => {
                                    let ext_op = args[3];
                                    let mut ext_args = Vec::with_capacity(args.len() - 4);
                                    for x in &args[4..] {
                                        ext_args.push(s.regs[x].as_u32()?);
                                    }
                                    let res = eval_glsl_ext(ext_op, &ext_args)?;
                                    s.regs.insert(args[1], res);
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
                                OP_CONVERT_FTOS | OP_CONVERT_FTOU => {
                                    let fv = u32_to_f32(s.regs[&args[2]].as_u32()?);
                                    s.regs
                                        .insert(args[1], RegVal::U32((fv.trunc() as i64) as u32));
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
                                OP_UGREATER_THAN => {
                                    let a = s.regs[&args[2]].as_u32()?;
                                    let b = s.regs[&args[3]].as_u32()?;
                                    s.regs.insert(args[1], RegVal::Bool(a > b));
                                }
                                OP_UGREATER_THAN_EQUAL => {
                                    let a = s.regs[&args[2]].as_u32()?;
                                    let b = s.regs[&args[3]].as_u32()?;
                                    s.regs.insert(args[1], RegVal::Bool(a >= b));
                                }
                                OP_F_ORD_EQUAL => {
                                    let a = u32_to_f32(s.regs[&args[2]].as_u32()?);
                                    let b = u32_to_f32(s.regs[&args[3]].as_u32()?);
                                    s.regs.insert(
                                        args[1],
                                        RegVal::Bool(!a.is_nan() && !b.is_nan() && a == b),
                                    );
                                }
                                OP_F_ORD_LESS_THAN => {
                                    let a = u32_to_f32(s.regs[&args[2]].as_u32()?);
                                    let b = u32_to_f32(s.regs[&args[3]].as_u32()?);
                                    s.regs.insert(
                                        args[1],
                                        RegVal::Bool(!a.is_nan() && !b.is_nan() && a < b),
                                    );
                                }
                                OP_F_ORD_GREATER_THAN => {
                                    let a = u32_to_f32(s.regs[&args[2]].as_u32()?);
                                    let b = u32_to_f32(s.regs[&args[3]].as_u32()?);
                                    s.regs.insert(
                                        args[1],
                                        RegVal::Bool(!a.is_nan() && !b.is_nan() && a > b),
                                    );
                                }
                                OP_IS_NAN => {
                                    let a = u32_to_f32(s.regs[&args[2]].as_u32()?);
                                    s.regs.insert(args[1], RegVal::Bool(a.is_nan()));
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
                                OP_LOGICAL_NOT => {
                                    let a = s.regs[&args[2]].as_bool()?;
                                    s.regs.insert(args[1], RegVal::Bool(!a));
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

                    let first = stop_sites[0];
                    if stop_sites.iter().any(|&st| st != first) {
                        return Err(format!(
                            "Barrier divergence in workgroup ({wid_x},{wid_y},{wid_z}): {stop_sites:?}"
                        ));
                    }
                }
            }
        }
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// End-to-End Numerical Verification Suite (All 7 Graph Shaders)
// ---------------------------------------------------------------------------

fn f32s_to_u32s(vals: &[f32]) -> Vec<u32> {
    vals.iter().copied().map(f32_to_u32).collect()
}

fn u32s_to_f32s(words: &[u32]) -> Vec<f32> {
    words.iter().copied().map(u32_to_f32).collect()
}

fn mk_buf(words: Vec<u32>) -> SharedBuf {
    Rc::new(RefCell::new(words))
}

fn assert_close(tag: &str, got: &[f32], ref_vals: &[f64], tol: f64) -> Result<(), String> {
    if got.len() != ref_vals.len() {
        return Err(format!("{tag}: len {} != {}", got.len(), ref_vals.len()));
    }
    for (i, (&g, &r)) in got.iter().zip(ref_vals.iter()).enumerate() {
        let gf = f64::from(g);
        let err = (gf - r).abs();
        if !gf.is_finite() || err > tol.max(r.abs() * tol) {
            return Err(format!("{tag}[{i}]: got={gf} ref={r} err={err}"));
        }
    }
    Ok(())
}

pub fn verify_all_graph_shaders(modules: &BTreeMap<&'static str, Vec<u32>>) -> Result<(), String> {
    for (mod_name, words) in modules {
        validate_graph_spirv_words(mod_name, words)?;
    }

    // 1. embed_f16
    {
        let vocab_size = 5usize;
        let hidden_size = 70usize;
        let half_h = hidden_size / 2;
        let mut embed_f16_vals = Vec::with_capacity(vocab_size * hidden_size);
        for t in 0..vocab_size {
            for d in 0..hidden_size {
                let v = (((t * 17 + d * 7) % 23) as f32 - 11.0) * 0.25;
                embed_f16_vals.push(v);
            }
        }
        let embed_words: Vec<u32> = (0..embed_f16_vals.len())
            .step_by(2)
            .map(|i| {
                u32::from(f32_to_f16_bits(embed_f16_vals[i]))
                    | (u32::from(f32_to_f16_bits(embed_f16_vals[i + 1])) << 16)
            })
            .collect();

        let out_dec = mk_buf(vec![0u32; hidden_size]);
        let mut step = vec![3u32, 0, 1, 1];
        step.resize(16, 0);
        let mut bufs = BTreeMap::new();
        bufs.insert(0, mk_buf(embed_words.clone()));
        bufs.insert(1, mk_buf(vec![0]));
        bufs.insert(2, Rc::clone(&out_dec));
        bufs.insert(3, mk_buf(step));

        simulate_graph_spirv(
            &modules["embed_f16"],
            &bufs,
            &[
                hidden_size as u32,
                vocab_size as u32,
                0,
                f32_to_u32(2.5),
                0,
            ],
            ((half_h as u32).div_ceil(32), 1, 1),
        )?;
        let ref_dec: Vec<f64> = (0..hidden_size)
            .map(|d| {
                f64::from(f16_bits_to_f32(f32_to_f16_bits(
                    embed_f16_vals[3 * hidden_size + d],
                ))) * 2.5
            })
            .collect();
        let got_dec = u32s_to_f32s(&out_dec.try_borrow().map_err(|e| format!("{e}"))?);
        assert_close("embed_f16.decode", &got_dec, &ref_dec, 1e-5)?;

        let toks = [1u32, 99, 4];
        let out_pre = mk_buf(vec![0u32; toks.len() * hidden_size]);
        let mut bufs2 = BTreeMap::new();
        bufs2.insert(0, mk_buf(embed_words));
        bufs2.insert(1, mk_buf(toks.to_vec()));
        bufs2.insert(2, Rc::clone(&out_pre));
        bufs2.insert(3, mk_buf(vec![0u32; 16]));
        simulate_graph_spirv(
            &modules["embed_f16"],
            &bufs2,
            &[
                hidden_size as u32,
                vocab_size as u32,
                1,
                f32_to_u32(0.0),
                0,
            ],
            ((half_h as u32).div_ceil(32), toks.len() as u32, 1),
        )?;
        let mut ref_pre = Vec::with_capacity(toks.len() * hidden_size);
        for &t in &toks {
            if (t as usize) < vocab_size {
                for d in 0..hidden_size {
                    ref_pre.push(f64::from(f16_bits_to_f32(f32_to_f16_bits(
                        embed_f16_vals[(t as usize) * hidden_size + d],
                    ))));
                }
            } else {
                ref_pre.extend(std::iter::repeat_n(0.0, hidden_size));
            }
        }
        let got_pre = u32s_to_f32s(&out_pre.try_borrow().map_err(|e| format!("{e}"))?);
        assert_close("embed_f16.prefill_oob", &got_pre, &ref_pre, 1e-5)?;
    }

    // 2. rmsnorm
    let eps = 1e-5f64;
    {
        let x_rms: Vec<f32> = (0..3 * 70).map(|i| (((i % 13) as f32) - 6.0) * 0.3).collect();
        let w_rms: Vec<f32> = (0..70).map(|i| 0.5 + ((i % 7) as f32) * 0.1).collect();
        let y_rms = mk_buf(vec![0u32; x_rms.len()]);
        let mut bufs = BTreeMap::new();
        bufs.insert(0, mk_buf(f32s_to_u32s(&x_rms)));
        bufs.insert(1, mk_buf(f32s_to_u32s(&w_rms)));
        bufs.insert(2, Rc::clone(&y_rms));
        simulate_graph_spirv(
            &modules["rmsnorm"],
            &bufs,
            &[3, 70, f32_to_u32(eps as f32), 0, 0, 0],
            (3, 1, 1),
        )?;
        let mut ref_rms = Vec::with_capacity(x_rms.len());
        for r in 0..3 {
            let row = &x_rms[r * 70..(r + 1) * 70];
            let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv = 1.0 / (ss / 70.0 + eps).sqrt();
            for c in 0..70 {
                ref_rms.push(f64::from(row[c]) * inv * f64::from(w_rms[c]));
            }
        }
        let got_rms = u32s_to_f32s(&y_rms.try_borrow().map_err(|e| format!("{e}"))?);
        assert_close("rmsnorm.shared", &got_rms, &ref_rms, 1e-5)?;

        // Per-head cyclic + strided in-place
        let stride = 48usize;
        let dim_qk = 40usize;
        let num_rows_qk = 6usize;
        let init_vals: Vec<f32> = (0..num_rows_qk * stride)
            .map(|i| (((i % 11) as f32) - 5.0) * 0.25)
            .collect();
        let buf_inplace = mk_buf(f32s_to_u32s(&init_vals));
        let w_qk: Vec<f32> = (0..3 * dim_qk)
            .map(|i| 0.7 + ((i % 9) as f32) * 0.05)
            .collect();
        let mut ref_qk: Vec<f64> = init_vals.iter().map(|&v| f64::from(v)).collect();
        for r in 0..num_rows_qk {
            let base = r * stride;
            let wb = (r % 3) * dim_qk;
            let ss: f64 = ref_qk[base..base + dim_qk].iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / (dim_qk as f64) + eps).sqrt();
            for c in 0..dim_qk {
                ref_qk[base + c] = ref_qk[base + c] * inv * f64::from(w_qk[wb + c]);
            }
        }
        let mut bufs2 = BTreeMap::new();
        bufs2.insert(0, Rc::clone(&buf_inplace));
        bufs2.insert(1, mk_buf(f32s_to_u32s(&w_qk)));
        bufs2.insert(2, Rc::clone(&buf_inplace));
        simulate_graph_spirv(
            &modules["rmsnorm"],
            &bufs2,
            &[
                num_rows_qk as u32,
                dim_qk as u32,
                f32_to_u32(eps as f32),
                3,
                stride as u32,
                0,
            ],
            (num_rows_qk as u32, 1, 1),
        )?;
        let got_qk = u32s_to_f32s(&buf_inplace.try_borrow().map_err(|e| format!("{e}"))?);
        assert_close("rmsnorm.cyclic_inplace_strided", &got_qk, &ref_qk, 1e-5)?;

        // Unit-weight V-norm (flags=1)
        let x_vnorm: Vec<f32> = (0..2 * 40).map(|i| (((i % 9) as f32) - 4.0) * 0.4).collect();
        let y_vnorm = mk_buf(vec![0u32; 2 * 40]);
        let mut bufs3 = BTreeMap::new();
        bufs3.insert(0, mk_buf(f32s_to_u32s(&x_vnorm)));
        bufs3.insert(1, mk_buf(vec![0]));
        bufs3.insert(2, Rc::clone(&y_vnorm));
        simulate_graph_spirv(
            &modules["rmsnorm"],
            &bufs3,
            &[2, 40, f32_to_u32(eps as f32), 0, 0, 1],
            (2, 1, 1),
        )?;
        let mut ref_vn = Vec::with_capacity(2 * 40);
        for r in 0..2 {
            let row = &x_vnorm[r * 40..(r + 1) * 40];
            let ss: f64 = row.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
            let inv = 1.0 / (ss / 40.0 + eps).sqrt();
            for &v in row {
                ref_vn.push(f64::from(v) * inv);
            }
        }
        let got_vn = u32s_to_f32s(&y_vnorm.try_borrow().map_err(|e| format!("{e}"))?);
        assert_close("rmsnorm.unit_vnorm", &got_vn, &ref_vn, 1e-5)?;
    }

    // 3. rope_kv8
    struct RopeCase<'a> {
        tag: &'a str,
        batch: usize,
        start_pos: usize,
        nq: usize,
        nkv: usize,
        hd: usize,
        rot: usize,
        flags: u32,
        max_seq: usize,
        layer_off: usize,
    }
    let run_rope_case = |case: RopeCase<'_>| -> Result<(), String> {
        let RopeCase {
            tag,
            batch,
            start_pos,
            nq,
            nkv,
            hd,
            rot,
            flags,
            max_seq,
            layer_off,
        } = case;
        let q_in: Vec<f32> = (0..batch * nq * hd)
            .map(|i| (((i as f64) * 0.17 + 0.3).sin() * 1.5) as f32)
            .collect();
        let k_in: Vec<f32> = (0..batch * nkv * hd)
            .map(|i| (((i as f64) * 0.13 - 0.2).cos() * 1.4) as f32)
            .collect();
        let v_in: Vec<f32> = (0..batch * nkv * hd)
            .map(|i| (((i as f64) * 0.21 + 0.5).sin() * 1.6) as f32)
            .collect();
        let inv_f: Vec<f32> = (0..(rot / 2).max(1))
            .map(|p| (1.0 / 10000.0_f64.powf((2.0 * (p as f64)) / (rot.max(2) as f64))) as f32)
            .collect();
        let total_kv_elems = layer_off + max_seq * nkv * hd;
        let k_i8 = mk_buf(vec![0u32; total_kv_elems / 4]);
        let v_i8 = mk_buf(vec![0u32; total_kv_elems / 4]);
        let k_sc = mk_buf(vec![0u32; (layer_off / hd) + max_seq * nkv]);
        let v_sc = mk_buf(vec![0u32; (layer_off / hd) + max_seq * nkv]);
        let q_buf = mk_buf(f32s_to_u32s(&q_in));
        let k_buf = mk_buf(f32s_to_u32s(&k_in));

        let mut step = vec![0u32, start_pos as u32, (start_pos + batch) as u32, batch as u32];
        step.resize(16, 0);

        let mut bufs = BTreeMap::new();
        bufs.insert(0, Rc::clone(&q_buf));
        bufs.insert(1, Rc::clone(&k_buf));
        bufs.insert(2, mk_buf(f32s_to_u32s(&v_in)));
        bufs.insert(3, mk_buf(f32s_to_u32s(&inv_f)));
        bufs.insert(4, Rc::clone(&k_i8));
        bufs.insert(5, Rc::clone(&k_sc));
        bufs.insert(6, Rc::clone(&v_i8));
        bufs.insert(7, Rc::clone(&v_sc));
        bufs.insert(8, mk_buf(step));

        simulate_graph_spirv(
            &modules["rope_kv8"],
            &bufs,
            &[
                nq as u32,
                nkv as u32,
                hd as u32,
                rot as u32,
                flags,
                f32_to_u32(eps as f32),
                max_seq as u32,
                layer_off as u32,
            ],
            ((nq + nkv) as u32, batch as u32, 1),
        )?;

        let mut q_ref: Vec<f64> = q_in.iter().map(|&v| f64::from(v)).collect();
        let mut k_ref: Vec<f64> = k_in.iter().map(|&v| f64::from(v)).collect();
        let inter = (flags & 1) != 0;
        let vnorm = (flags & 2) != 0;
        let eff_rot = rot.min(hd);
        let half_r = eff_rot / 2;
        for b in 0..batch {
            let pos = (start_pos + b) as f64;
            for h in 0..nq {
                let qb = (b * nq + h) * hd;
                for (p, &freq) in inv_f.iter().enumerate().take(half_r) {
                    let ang = pos * f64::from(freq);
                    let (s, c) = ang.sin_cos();
                    let i0 = if inter { 2 * p } else { p };
                    let i1 = if inter { 2 * p + 1 } else { p + half_r };
                    let (x0, x1) = (q_ref[qb + i0], q_ref[qb + i1]);
                    q_ref[qb + i0] = x0 * c - x1 * s;
                    q_ref[qb + i1] = x0 * s + x1 * c;
                }
            }
            for kh in 0..nkv {
                let kb = (b * nkv + kh) * hd;
                for (p, &freq) in inv_f.iter().enumerate().take(half_r) {
                    let ang = pos * f64::from(freq);
                    let (s, c) = ang.sin_cos();
                    let i0 = if inter { 2 * p } else { p };
                    let i1 = if inter { 2 * p + 1 } else { p + half_r };
                    let (x0, x1) = (k_ref[kb + i0], k_ref[kb + i1]);
                    k_ref[kb + i0] = x0 * c - x1 * s;
                    k_ref[kb + i1] = x0 * s + x1 * c;
                }
            }
        }

        let q_got = u32s_to_f32s(&q_buf.try_borrow().map_err(|e| format!("{e}"))?);
        let k_got = u32s_to_f32s(&k_buf.try_borrow().map_err(|e| format!("{e}"))?);
        assert_close(&format!("{tag}.q_rope"), &q_got, &q_ref, 1e-5)?;
        assert_close(&format!("{tag}.k_rope"), &k_got, &k_ref, 1e-5)?;

        let k_i8_v = k_i8.try_borrow().map_err(|e| format!("{e}"))?;
        let v_i8_v = v_i8.try_borrow().map_err(|e| format!("{e}"))?;
        let k_sc_v = k_sc.try_borrow().map_err(|e| format!("{e}"))?;
        let v_sc_v = v_sc.try_borrow().map_err(|e| format!("{e}"))?;
        let k_sc_f = u32s_to_f32s(&k_sc_v);
        let v_sc_f = u32s_to_f32s(&v_sc_v);

        for b in 0..batch {
            let pos = start_pos + b;
            if pos >= max_seq {
                continue;
            }
            for kh in 0..nkv {
                let slot_h = pos * nkv + kh;
                let wb = (layer_off / 4) + slot_h * (hd / 4);
                let sb = (layer_off / hd) + slot_h;
                let mut k_deq = Vec::with_capacity(hd);
                let mut v_deq = Vec::with_capacity(hd);
                for w in 0..(hd / 4) {
                    let kw = k_i8_v[wb + w];
                    let vw = v_i8_v[wb + w];
                    for j in 0..4 {
                        let kb_val = ((kw >> (8 * j)) & 0xFF) as u8 as i8;
                        let vb_val = ((vw >> (8 * j)) & 0xFF) as u8 as i8;
                        k_deq.push(f32::from(kb_val) * k_sc_f[sb]);
                        v_deq.push(f32::from(vb_val) * v_sc_f[sb]);
                    }
                }
                let k_slice = &k_ref[(b * nkv + kh) * hd..(b * nkv + kh + 1) * hd];
                let mut v_slice: Vec<f64> = v_in[(b * nkv + kh) * hd..(b * nkv + kh + 1) * hd]
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect();
                if vnorm {
                    let ss: f64 = v_slice.iter().map(|x| x * x).sum();
                    let vinv = 1.0 / (ss / (hd as f64) + eps).sqrt();
                    for x in &mut v_slice {
                        *x *= vinv;
                    }
                }
                let k_max = k_slice.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
                let v_max = v_slice.iter().map(|x| x.abs()).fold(0.0f64, f64::max);
                let k_tol = 1e-3_f64.max(k_max / 120.0);
                let v_tol = 1e-3_f64.max(v_max / 120.0);
                assert_close(&format!("{tag}.k_kv8[b={b},kh={kh}]"), &k_deq, k_slice, k_tol)?;
                assert_close(&format!("{tag}.v_kv8[b={b},kh={kh}]"), &v_deq, &v_slice, v_tol)?;
            }
        }

        for pos in 0..max_seq {
            if pos >= start_pos && pos < start_pos + batch {
                continue;
            }
            for kh in 0..nkv {
                let slot_h = pos * nkv + kh;
                let sb = (layer_off / hd) + slot_h;
                if k_sc_v[sb] != 0 || v_sc_v[sb] != 0 {
                    return Err(format!("{tag}: unexpected write at pos={pos}, kh={kh}"));
                }
            }
        }
        Ok(())
    };

    run_rope_case(RopeCase { tag: "rope_kv8.neox_partial", batch: 2, start_pos: 3, nq: 4, nkv: 2, hd: 64, rot: 32, flags: 0, max_seq: 8, layer_off: 0 })?;
    run_rope_case(RopeCase { tag: "rope_kv8.interleaved_vnorm_off", batch: 2, start_pos: 1, nq: 4, nkv: 2, hd: 128, rot: 128, flags: 3, max_seq: 6, layer_off: 512 })?;
    run_rope_case(RopeCase { tag: "rope_kv8.nope_oob", batch: 3, start_pos: 4, nq: 2, nkv: 1, hd: 64, rot: 0, flags: 0, max_seq: 5, layer_off: 0 })?;

    // 4. gqa_attn_kv8
    struct AttnCase<'a> {
        tag: &'a str,
        batch: usize,
        start_pos: usize,
        nq: usize,
        nkv: usize,
        hd: usize,
        sw: usize,
        softcap: f64,
        max_seq: usize,
    }
    let run_attn_case = |case: AttnCase<'_>| -> Result<(), String> {
        let AttnCase {
            tag,
            batch,
            start_pos,
            nq,
            nkv,
            hd,
            sw,
            softcap,
            max_seq,
        } = case;
        let attn_scale = 1.0 / (hd as f64).sqrt();
        let q_in: Vec<f32> = (0..batch * nq * hd)
            .map(|i| (((i as f64) * 0.11 + 0.2).sin() * 0.9) as f32)
            .collect();
        let total_slots = max_seq * nkv;
        let mut k_i8 = vec![0u32; total_slots * (hd / 4)];
        let mut v_i8 = vec![0u32; total_slots * (hd / 4)];
        let k_sc_f: Vec<f32> = (0..total_slots)
            .map(|s| 0.02 + (((s * 7) % 11) as f32) * 0.003)
            .collect();
        let v_sc_f: Vec<f32> = (0..total_slots)
            .map(|s| 0.03 + (((s * 5) % 9) as f32) * 0.004)
            .collect();
        for s in 0..total_slots {
            let wb = s * (hd / 4);
            for w in 0..(hd / 4) {
                let mut kw = 0u32;
                let mut vw = 0u32;
                for j in 0..4 {
                    let kb = (((s * 19 + w * 13 + j * 7) % 201) as i32 - 100) as i8 as u8;
                    let vb = (((s * 23 + w * 11 + j * 5) % 201) as i32 - 100) as i8 as u8;
                    kw |= u32::from(kb) << (8 * j);
                    vw |= u32::from(vb) << (8 * j);
                }
                k_i8[wb + w] = kw;
                v_i8[wb + w] = vw;
            }
        }
        let out_buf = mk_buf(vec![0u32; batch * nq * hd]);
        let mut step = vec![0u32, start_pos as u32, (start_pos + batch) as u32, batch as u32];
        step.resize(16, 0);

        let mut bufs = BTreeMap::new();
        bufs.insert(0, mk_buf(f32s_to_u32s(&q_in)));
        bufs.insert(1, mk_buf(k_i8.clone()));
        bufs.insert(2, mk_buf(f32s_to_u32s(&k_sc_f)));
        bufs.insert(3, mk_buf(v_i8.clone()));
        bufs.insert(4, mk_buf(f32s_to_u32s(&v_sc_f)));
        bufs.insert(5, Rc::clone(&out_buf));
        bufs.insert(6, mk_buf(step));

        simulate_graph_spirv(
            &modules["gqa_attn_kv8"],
            &bufs,
            &[
                nq as u32,
                nkv as u32,
                hd as u32,
                sw as u32,
                f32_to_u32(attn_scale as f32),
                f32_to_u32(softcap as f32),
                max_seq as u32,
                0,
            ],
            (nq as u32, batch as u32, 1),
        )?;

        let unpack_vec = |buf: &[u32], slot: usize| -> Vec<i32> {
            let wb = slot * (hd / 4);
            let mut out = Vec::with_capacity(hd);
            for w in 0..(hd / 4) {
                let word = buf[wb + w];
                for j in 0..4 {
                    out.push(i32::from(((word >> (8 * j)) & 0xFF) as u8 as i8));
                }
            }
            out
        };

        let mut ref_vals = Vec::with_capacity(batch * nq * hd);
        for b in 0..batch {
            let cur_pos = (start_pos + b).min(max_seq - 1);
            let t_start = if sw > 0 && cur_pos + 1 > sw {
                cur_pos + 1 - sw
            } else {
                0
            };
            for qh in 0..nq {
                let kh = (qh * nkv) / nq;
                let qv = &q_in[(b * nq + qh) * hd..(b * nq + qh + 1) * hd];
                let mut scores = Vec::new();
                let mut vs = Vec::new();
                for t in t_start..=cur_pos {
                    let slot = t * nkv + kh;
                    let kv = unpack_vec(&k_i8, slot);
                    let vv = unpack_vec(&v_i8, slot);
                    let dot: f64 = qv
                        .iter()
                        .zip(kv.iter())
                        .map(|(&q, &k)| f64::from(q) * f64::from(k))
                        .sum();
                    let mut sc = dot * f64::from(k_sc_f[slot]) * attn_scale;
                    if softcap > 0.0 {
                        sc = softcap * (sc / softcap).tanh();
                    }
                    scores.push(sc);
                    let v_scaled: Vec<f64> = vv
                        .iter()
                        .map(|&v| f64::from(v) * f64::from(v_sc_f[slot]))
                        .collect();
                    vs.push(v_scaled);
                }
                let m_max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let exps: Vec<f64> = scores.iter().map(|&sc| (sc - m_max).exp()).collect();
                let denom: f64 = exps.iter().sum();
                let mut acc = vec![0.0f64; hd];
                for (e_w, vv) in exps.iter().zip(vs.iter()) {
                    let p = e_w / denom;
                    for d in 0..hd {
                        acc[d] += p * vv[d];
                    }
                }
                ref_vals.extend(acc);
            }
        }
        let got = u32s_to_f32s(&out_buf.try_borrow().map_err(|e| format!("{e}"))?);
        assert_close(tag, &got, &ref_vals, 1e-5)?;
        Ok(())
    };

    run_attn_case(AttnCase { tag: "gqa_attn.decode_hd80", batch: 1, start_pos: 5, nq: 6, nkv: 2, hd: 80, sw: 0, softcap: 0.0, max_seq: 8 })?;
    run_attn_case(AttnCase { tag: "gqa_attn.decode_pos0_neg_cap", batch: 1, start_pos: 0, nq: 4, nkv: 4, hd: 64, sw: 0, softcap: -5.0, max_seq: 8 })?;
    run_attn_case(AttnCase { tag: "gqa_attn.prefill_swa_softcap", batch: 4, start_pos: 2, nq: 4, nkv: 2, hd: 128, sw: 3, softcap: 50.0, max_seq: 8 })?;
    run_attn_case(AttnCase { tag: "gqa_attn.hd256_clamp_pos", batch: 2, start_pos: 3, nq: 2, nkv: 1, hd: 256, sw: 0, softcap: 30.0, max_seq: 4 })?;

    // 5. act_mul
    {
        let n_act = 77usize;
        let mut g_in: Vec<f32> = (0..n_act).map(|i| (((i % 23) as f32) - 11.0) * 0.9).collect();
        g_in[0] = -90.0;
        g_in[1] = 25.0;
        let mut u_in: Vec<f32> = (0..n_act).map(|i| (((i % 19) as f32) - 9.0) * 1.1).collect();
        u_in[0] = 12.0;
        u_in[1] = -12.0;
        for (kind, lim) in [(0u32, 0.0f64), (0, 7.0), (1, 0.0), (1, 5.0), (2, 7.0), (2, 0.0)] {
            let o_buf = mk_buf(vec![0u32; n_act]);
            let mut bufs = BTreeMap::new();
            bufs.insert(0, mk_buf(f32s_to_u32s(&g_in)));
            bufs.insert(1, mk_buf(f32s_to_u32s(&u_in)));
            bufs.insert(2, Rc::clone(&o_buf));
            simulate_graph_spirv(
                &modules["act_mul"],
                &bufs,
                &[n_act as u32, kind, f32_to_u32(lim as f32), 0],
                ((n_act as u32).div_ceil(32), 1, 1),
            )?;
            let mut ref_act = Vec::with_capacity(n_act);
            for (&g_f, &u_f) in g_in.iter().zip(u_in.iter()) {
                let mut g = f64::from(g_f);
                let mut u = f64::from(u_f);
                if lim > 0.0 {
                    g = g.min(lim);
                    u = u.clamp(-lim, lim);
                }
                if kind == 0 {
                    let sig = if g < -80.0 { 0.0 } else { 1.0 / (1.0 + (-g).exp()) };
                    ref_act.push(g * sig * u);
                } else if kind == 1 {
                    let inner = 0.797_884_560_802_865_4 * (g + 0.044_715 * g * g * g);
                    let th = inner.clamp(-20.0, 20.0).tanh();
                    ref_act.push(0.5 * g * (1.0 + th) * u);
                } else {
                    let x = 1.702 * g;
                    let sig = if x < -80.0 { 0.0 } else { 1.0 / (1.0 + (-x).exp()) };
                    ref_act.push(g * sig * (u + 1.0));
                }
            }
            let got = u32s_to_f32s(&o_buf.try_borrow().map_err(|e| format!("{e}"))?);
            assert_close(&format!("act_mul.kind{kind}_lim{lim}"), &got, &ref_act, 1e-5)?;
        }
    }

    // 6. elem_ops
    {
        let dst0: Vec<f32> = (0..3 * 35).map(|i| (i as f32) * 0.2 - 3.0).collect();
        let src0: Vec<f32> = (0..3 * 35).map(|i| (i as f32) * 0.1 + 1.0).collect();
        let b0 = mk_buf(f32s_to_u32s(&dst0));
        let mut bufs0 = BTreeMap::new();
        bufs0.insert(0, Rc::clone(&b0));
        bufs0.insert(1, mk_buf(f32s_to_u32s(&src0)));
        simulate_graph_spirv(
            &modules["elem_ops"],
            &bufs0,
            &[3, 35, 0, f32_to_u32(0.75), f32_to_u32(-0.5), 0],
            ((3 * 35u32).div_ceil(32), 1, 1),
        )?;
        let ref0: Vec<f64> = dst0
            .iter()
            .zip(src0.iter())
            .map(|(&d, &s)| f64::from(d) * 0.75 + f64::from(s) * -0.5)
            .collect();
        assert_close(
            "elem_ops.mode0",
            &u32s_to_f32s(&b0.try_borrow().map_err(|e| format!("{e}"))?),
            &ref0,
            1e-5,
        )?;

        let dst1: Vec<f32> = (0..4 * 37).map(|i| (i as f32) * 0.15).collect();
        let bias1: Vec<f32> = (0..37).map(|c| (((c % 7) as f32) - 3.0) * 0.4).collect();
        let b1 = mk_buf(f32s_to_u32s(&dst1));
        let mut bufs1 = BTreeMap::new();
        bufs1.insert(0, Rc::clone(&b1));
        bufs1.insert(1, mk_buf(f32s_to_u32s(&bias1)));
        simulate_graph_spirv(
            &modules["elem_ops"],
            &bufs1,
            &[4, 37, 1, 0, 0, 0],
            ((4 * 37u32).div_ceil(32), 1, 1),
        )?;
        let ref1: Vec<f64> = (0..4 * 37)
            .map(|i| f64::from(dst1[i]) + f64::from(bias1[i % 37]))
            .collect();
        assert_close(
            "elem_ops.mode1_bias",
            &u32s_to_f32s(&b1.try_borrow().map_err(|e| format!("{e}"))?),
            &ref1,
            1e-5,
        )?;

        let dst2: Vec<f32> = (0..50).map(|i| (((i % 21) as f32) - 10.0) * 6.0).collect();
        let b2 = mk_buf(f32s_to_u32s(&dst2));
        let mut bufs2 = BTreeMap::new();
        bufs2.insert(0, Rc::clone(&b2));
        bufs2.insert(1, mk_buf(vec![0]));
        simulate_graph_spirv(
            &modules["elem_ops"],
            &bufs2,
            &[1, 50, 2, f32_to_u32(30.0), 0, 0],
            (50u32.div_ceil(32), 1, 1),
        )?;
        let ref2: Vec<f64> = dst2
            .iter()
            .map(|&x| 30.0 * (f64::from(x) / 30.0).tanh())
            .collect();
        assert_close(
            "elem_ops.mode2_softcap",
            &u32s_to_f32s(&b2.try_borrow().map_err(|e| format!("{e}"))?),
            &ref2,
            1e-5,
        )?;

        let src3: Vec<f32> = (0..4 * 64).map(|i| (i as f32) * 0.25).collect();
        let dst3 = mk_buf(vec![0u32; 64]);
        let mut bufs3 = BTreeMap::new();
        bufs3.insert(0, Rc::clone(&dst3));
        bufs3.insert(1, mk_buf(f32s_to_u32s(&src3)));
        simulate_graph_spirv(
            &modules["elem_ops"],
            &bufs3,
            &[1, 64, 3, 0, 0, 2],
            (64u32.div_ceil(32), 1, 1),
        )?;
        let ref3: Vec<f64> = src3[2 * 64..3 * 64].iter().map(|&v| f64::from(v)).collect();
        assert_close(
            "elem_ops.mode3_rowcopy",
            &u32s_to_f32s(&dst3.try_borrow().map_err(|e| format!("{e}"))?),
            &ref3,
            1e-5,
        )?;
    }

    // 7. argmax
    {
        let mut logits_100: Vec<f32> = (0..100).map(|i| ((i as f64) * 0.3).sin() as f32).collect();
        logits_100[73] = 9.5;
        let mut logits_ties_same_lane = vec![1.0f32; 100];
        logits_ties_same_lane[5] = 7.25;
        logits_ties_same_lane[37] = 7.25;
        logits_ties_same_lane[69] = 7.25;
        let mut logits_ties_diff_lane = vec![-1.0f32; 100];
        logits_ties_diff_lane[11] = 4.5;
        logits_ties_diff_lane[25] = 4.5;
        logits_ties_diff_lane[70] = 4.5;

        let argmax_cases: [(&str, Vec<f32>, u32); 6] = [
            ("argmax.stride100", logits_100, 73),
            ("argmax.small7", vec![-5.0, -2.0, -3.5, -2.0, -9.0, -8.0, -10.0], 1),
            (
                "argmax.nan_neginf",
                vec![f32::NAN, f32::NEG_INFINITY, -1e38, f32::NAN, -4.5, -4.5],
                4,
            ),
            ("argmax.ties_same_lane", logits_ties_same_lane, 5),
            ("argmax.ties_diff_lane", logits_ties_diff_lane, 11),
            ("argmax.all_nan", vec![f32::NAN; 40], 0),
        ];

        for (tag, logits, expected) in argmax_cases {
            let out_idx = mk_buf(vec![9999u32]);
            let mut bufs = BTreeMap::new();
            bufs.insert(0, mk_buf(f32s_to_u32s(&logits)));
            bufs.insert(1, Rc::clone(&out_idx));
            simulate_graph_spirv(&modules["argmax"], &bufs, &[logits.len() as u32, 0], (1, 1, 1))?;
            let got = out_idx.try_borrow().map_err(|e| format!("{e}"))?[0];
            if got != expected {
                return Err(format!("{tag}: got={got} expected={expected}"));
            }
        }
    }

    Ok(())
}
