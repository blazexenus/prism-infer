//! Parameterized SSA builder emitting pure core SPIR-V 1.3 Vulkan Full-Graph compute shaders.

use std::collections::BTreeMap;

use crate::spirv::{
    ADDR_LOGICAL, BUILTIN_LOCAL_INVOCATION_ID, BUILTIN_WORKGROUP_ID, CAP_SHADER, DEC_ARRAY_STRIDE,
    DEC_BINDING, DEC_BLOCK, DEC_BUILTIN, DEC_DESCRIPTOR_SET, DEC_OFFSET, EXEC_MODE_LOCALSIZE,
    EXEC_MODEL_GLCOMPUTE, GLSL_COS, GLSL_EXP, GLSL_FABS, GLSL_FCLAMP, GLSL_FMAX, GLSL_FMIN,
    GLSL_ROUND_EVEN, GLSL_SIN, GLSL_SQRT, GLSL_TANH, GLSL_UNPACK_HALF2X16, LOCAL_SIZE_X,
    MEM_GLSL450, OP_ACCESS_CHAIN, OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BRANCH,
    OP_BRANCH_COND, OP_CAPABILITY, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_CONTROL_BARRIER, OP_CONVERT_FTOS, OP_CONVERT_STOF, OP_CONVERT_UTOF,
    OP_DECORATE, OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_EXT_INST, OP_EXT_INST_IMPORT, OP_F_ORD_EQUAL,
    OP_F_ORD_GREATER_THAN, OP_F_ORD_LESS_THAN, OP_FADD, OP_FDIV, OP_FMUL, OP_FNEGATE, OP_FSUB,
    OP_FUNCTION, OP_FUNCTION_END, OP_IADD, OP_IEQUAL, OP_IMUL, OP_INOT_EQUAL, OP_IS_NAN, OP_ISUB,
    OP_LABEL, OP_LOAD, OP_LOGICAL_AND, OP_LOGICAL_NOT, OP_LOGICAL_OR, OP_LOOP_MERGE,
    OP_MEMBER_DECORATE, OP_MEMORY_MODEL, OP_SELECT, OP_SELECTION_MERGE, OP_SHL, OP_SHR_ARITH,
    OP_SHR_LOGICAL, OP_STORE, OP_SWITCH, OP_TYPE_ARRAY, OP_TYPE_BOOL, OP_TYPE_FLOAT,
    OP_TYPE_FUNCTION, OP_TYPE_INT, OP_TYPE_POINTER, OP_TYPE_RUNTIME_ARRAY, OP_TYPE_STRUCT,
    OP_TYPE_VECTOR, OP_TYPE_VOID, OP_UDIV, OP_UGREATER_THAN, OP_ULESS_THAN,
    OP_UMOD, OP_VARIABLE, PRISM_SPIRV_MAGIC, PRISM_SPIRV_VERSION_1_3,
    SC_FUNCTION, SC_INPUT, SC_PUSH_CONSTANT, SC_STORAGE_BUFFER, SC_WORKGROUP, emit_inst, pack_str,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum ElemKind {
    F32,
    U32,
    I32,
    Bool,
}

pub type CaseFn<'a> = Box<dyn FnOnce(&mut GraphSpvBuilder) + 'a>;

pub struct GraphSpvBuilder {
    next_id: u32,
    pub pre_decs: Vec<u32>,
    pub decs: Vec<u32>,
    pub types_consts: Vec<u32>,
    pub func_vars: Vec<u32>,
    pub body: Vec<u32>,

    const_u32: BTreeMap<u32, u32>,
    const_i32: BTreeMap<u32, u32>,
    const_f32: BTreeMap<u32, u32>,

    pub glsl_id: u32,
    pub void_t: u32,
    pub bool_t: u32,
    pub u32_t: u32,
    pub i32_t: u32,
    pub f32_t: u32,
    pub v2f32_t: u32,
    pub v3u32_t: u32,
    pub fn_void_t: u32,

    pub ptr_in_v3u32: u32,
    pub var_lid: u32,
    pub var_wid: u32,

    pub ptr_fn_types: BTreeMap<ElemKind, u32>,
    pub elem_types: BTreeMap<ElemKind, u32>,
    pub ssbo_vars: BTreeMap<usize, (ElemKind, u32)>,
    pub ptr_ssbo_elem: BTreeMap<ElemKind, u32>,
    pub wg_vars: BTreeMap<String, (ElemKind, u32)>,
    pub ptr_wg_elem: BTreeMap<ElemKind, u32>,

    pub var_pc: Option<u32>,
    pub ptr_pc_u32: Option<u32>,

    pub main_id: u32,
    pub entry_label: u32,
}

impl GraphSpvBuilder {
    pub fn new(
        _name: &str,
        bindings: &[(&str, ElemKind)],
        pc_count: u32,
        shared_arrays: &[(&str, ElemKind, u32)],
    ) -> Self {
        let mut next_id = 1u32;
        let mut alloc = || {
            let id = next_id;
            next_id += 1;
            id
        };

        let mut b = Self {
            next_id: 1,
            pre_decs: Vec::new(),
            decs: Vec::new(),
            types_consts: Vec::new(),
            func_vars: Vec::new(),
            body: Vec::new(),
            const_u32: BTreeMap::new(),
            const_i32: BTreeMap::new(),
            const_f32: BTreeMap::new(),

            glsl_id: alloc(),
            void_t: alloc(),
            bool_t: alloc(),
            u32_t: alloc(),
            i32_t: alloc(),
            f32_t: alloc(),
            v2f32_t: alloc(),
            v3u32_t: alloc(),
            fn_void_t: alloc(),

            ptr_in_v3u32: alloc(),
            var_lid: alloc(),
            var_wid: alloc(),

            ptr_fn_types: BTreeMap::new(),
            elem_types: BTreeMap::new(),
            ssbo_vars: BTreeMap::new(),
            ptr_ssbo_elem: BTreeMap::new(),
            wg_vars: BTreeMap::new(),
            ptr_wg_elem: BTreeMap::new(),

            var_pc: None,
            ptr_pc_u32: None,

            main_id: alloc(),
            entry_label: alloc(),
        };
        b.next_id = next_id;
        b.init_module(bindings, pc_count, shared_arrays);
        b
    }

    pub fn new_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn init_module(
        &mut self,
        bindings: &[(&str, ElemKind)],
        pc_count: u32,
        shared_arrays: &[(&str, ElemKind, u32)],
    ) {
        emit_inst(&mut self.pre_decs, OP_CAPABILITY, &[CAP_SHADER]);
        let mut ext_ops = vec![self.glsl_id];
        ext_ops.extend(pack_str("GLSL.std.450"));
        emit_inst(&mut self.pre_decs, OP_EXT_INST_IMPORT, &ext_ops);
        emit_inst(&mut self.pre_decs, OP_MEMORY_MODEL, &[ADDR_LOGICAL, MEM_GLSL450]);
        let mut ep_ops = vec![EXEC_MODEL_GLCOMPUTE, self.main_id];
        ep_ops.extend(pack_str("main"));
        ep_ops.push(self.var_lid);
        ep_ops.push(self.var_wid);
        emit_inst(&mut self.pre_decs, OP_ENTRY_POINT, &ep_ops);
        emit_inst(
            &mut self.pre_decs,
            OP_EXECUTION_MODE,
            &[self.main_id, EXEC_MODE_LOCALSIZE, LOCAL_SIZE_X, 1, 1],
        );

        // Core types
        emit_inst(&mut self.types_consts, OP_TYPE_VOID, &[self.void_t]);
        emit_inst(&mut self.types_consts, OP_TYPE_BOOL, &[self.bool_t]);
        emit_inst(&mut self.types_consts, OP_TYPE_INT, &[self.u32_t, 32, 0]);
        emit_inst(&mut self.types_consts, OP_TYPE_INT, &[self.i32_t, 32, 1]);
        emit_inst(&mut self.types_consts, OP_TYPE_FLOAT, &[self.f32_t, 32]);
        emit_inst(&mut self.types_consts, OP_TYPE_VECTOR, &[self.v2f32_t, self.f32_t, 2]);
        emit_inst(&mut self.types_consts, OP_TYPE_VECTOR, &[self.v3u32_t, self.u32_t, 3]);
        emit_inst(&mut self.types_consts, OP_TYPE_FUNCTION, &[self.fn_void_t, self.void_t]);

        self.elem_types.insert(ElemKind::F32, self.f32_t);
        self.elem_types.insert(ElemKind::U32, self.u32_t);
        self.elem_types.insert(ElemKind::I32, self.i32_t);
        self.elem_types.insert(ElemKind::Bool, self.bool_t);

        // Pre-emit array length constants before array types
        for &(_, _, length) in shared_arrays {
            self.cu32(length);
        }

        // SSBO types (emit only kinds used by bindings, in insertion order)
        let mut used_ssbo_kinds: Vec<ElemKind> = Vec::new();
        for &(_, kind) in bindings {
            if !used_ssbo_kinds.contains(&kind) {
                used_ssbo_kinds.push(kind);
            }
        }
        let mut ssbo_ptr_struct: BTreeMap<ElemKind, u32> = BTreeMap::new();
        for kind in used_ssbo_kinds {
            let rt_t = self.new_id();
            let st_t = self.new_id();
            let ptr_st_t = self.new_id();
            let ptr_el_t = self.new_id();
            emit_inst(&mut self.decs, OP_DECORATE, &[rt_t, DEC_ARRAY_STRIDE, 4]);
            emit_inst(&mut self.decs, OP_DECORATE, &[st_t, DEC_BLOCK]);
            emit_inst(&mut self.decs, OP_MEMBER_DECORATE, &[st_t, 0, DEC_OFFSET, 0]);
            let el_ty = self.elem_types[&kind];
            emit_inst(&mut self.types_consts, OP_TYPE_RUNTIME_ARRAY, &[rt_t, el_ty]);
            emit_inst(&mut self.types_consts, OP_TYPE_STRUCT, &[st_t, rt_t]);
            emit_inst(
                &mut self.types_consts,
                OP_TYPE_POINTER,
                &[ptr_st_t, SC_STORAGE_BUFFER, st_t],
            );
            emit_inst(
                &mut self.types_consts,
                OP_TYPE_POINTER,
                &[ptr_el_t, SC_STORAGE_BUFFER, el_ty],
            );
            ssbo_ptr_struct.insert(kind, ptr_st_t);
            self.ptr_ssbo_elem.insert(kind, ptr_el_t);
        }

        for (idx, &(_, kind)) in bindings.iter().enumerate() {
            let vid = self.new_id();
            emit_inst(&mut self.decs, OP_DECORATE, &[vid, DEC_DESCRIPTOR_SET, 0]);
            emit_inst(&mut self.decs, OP_DECORATE, &[vid, DEC_BINDING, idx as u32]);
            emit_inst(
                &mut self.types_consts,
                OP_VARIABLE,
                &[ssbo_ptr_struct[&kind], vid, SC_STORAGE_BUFFER],
            );
            self.ssbo_vars.insert(idx, (kind, vid));
        }

        // Push constants (pc_count x u32)
        if pc_count > 0 {
            let pc_st = self.new_id();
            let ptr_pc_st = self.new_id();
            let ptr_pc_u32 = self.new_id();
            let var_pc = self.new_id();
            self.ptr_pc_u32 = Some(ptr_pc_u32);
            self.var_pc = Some(var_pc);
            emit_inst(&mut self.decs, OP_DECORATE, &[pc_st, DEC_BLOCK]);
            for m_idx in 0..pc_count {
                emit_inst(
                    &mut self.decs,
                    OP_MEMBER_DECORATE,
                    &[pc_st, m_idx, DEC_OFFSET, m_idx * 4],
                );
            }
            let mut st_ops = Vec::with_capacity(1 + pc_count as usize);
            st_ops.push(pc_st);
            for _ in 0..pc_count {
                st_ops.push(self.u32_t);
            }
            emit_inst(&mut self.types_consts, OP_TYPE_STRUCT, &st_ops);
            emit_inst(
                &mut self.types_consts,
                OP_TYPE_POINTER,
                &[ptr_pc_st, SC_PUSH_CONSTANT, pc_st],
            );
            emit_inst(
                &mut self.types_consts,
                OP_TYPE_POINTER,
                &[ptr_pc_u32, SC_PUSH_CONSTANT, self.u32_t],
            );
            emit_inst(
                &mut self.types_consts,
                OP_VARIABLE,
                &[ptr_pc_st, var_pc, SC_PUSH_CONSTANT],
            );
        }

        // Workgroup shared arrays
        let mut arr_cache: BTreeMap<(ElemKind, u32), (u32, u32)> = BTreeMap::new();
        for &(arr_name, kind, length) in shared_arrays {
            if !self.ptr_wg_elem.contains_key(&kind) {
                let p_el = self.new_id();
                emit_inst(
                    &mut self.types_consts,
                    OP_TYPE_POINTER,
                    &[p_el, SC_WORKGROUP, self.elem_types[&kind]],
                );
                self.ptr_wg_elem.insert(kind, p_el);
            }
            let key = (kind, length);
            let ptr_arr_t = if let Some(&(_, ptr_arr_t)) = arr_cache.get(&key) {
                ptr_arr_t
            } else {
                let arr_t = self.new_id();
                let ptr_arr_t = self.new_id();
                let len_cid = self.cu32(length);
                emit_inst(
                    &mut self.types_consts,
                    OP_TYPE_ARRAY,
                    &[arr_t, self.elem_types[&kind], len_cid],
                );
                emit_inst(
                    &mut self.types_consts,
                    OP_TYPE_POINTER,
                    &[ptr_arr_t, SC_WORKGROUP, arr_t],
                );
                arr_cache.insert(key, (arr_t, ptr_arr_t));
                ptr_arr_t
            };
            let vid = self.new_id();
            emit_inst(
                &mut self.types_consts,
                OP_VARIABLE,
                &[ptr_arr_t, vid, SC_WORKGROUP],
            );
            self.wg_vars.insert(arr_name.to_string(), (kind, vid));
        }

        // BuiltIn input variables
        emit_inst(
            &mut self.decs,
            OP_DECORATE,
            &[self.var_lid, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID],
        );
        emit_inst(
            &mut self.decs,
            OP_DECORATE,
            &[self.var_wid, DEC_BUILTIN, BUILTIN_WORKGROUP_ID],
        );
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_in_v3u32, SC_INPUT, self.v3u32_t],
        );
        emit_inst(
            &mut self.types_consts,
            OP_VARIABLE,
            &[self.ptr_in_v3u32, self.var_lid, SC_INPUT],
        );
        emit_inst(
            &mut self.types_consts,
            OP_VARIABLE,
            &[self.ptr_in_v3u32, self.var_wid, SC_INPUT],
        );

        // Function pointer types
        for kind in [ElemKind::U32, ElemKind::I32, ElemKind::F32, ElemKind::Bool] {
            let p_fn = self.new_id();
            emit_inst(
                &mut self.types_consts,
                OP_TYPE_POINTER,
                &[p_fn, SC_FUNCTION, self.elem_types[&kind]],
            );
            self.ptr_fn_types.insert(kind, p_fn);
        }
    }

    // ---- Constants ----

    pub fn cu32(&mut self, v: u32) -> u32 {
        if let Some(&cid) = self.const_u32.get(&v) {
            return cid;
        }
        let cid = self.new_id();
        self.const_u32.insert(v, cid);
        emit_inst(&mut self.types_consts, OP_CONSTANT, &[self.u32_t, cid, v]);
        cid
    }

    pub fn ci32(&mut self, v: i32) -> u32 {
        let uv = v as u32;
        if let Some(&cid) = self.const_i32.get(&uv) {
            return cid;
        }
        let cid = self.new_id();
        self.const_i32.insert(uv, cid);
        emit_inst(&mut self.types_consts, OP_CONSTANT, &[self.i32_t, cid, uv]);
        cid
    }

    pub fn cf32(&mut self, v: f64) -> u32 {
        let bits = (v as f32).to_bits();
        if let Some(&cid) = self.const_f32.get(&bits) {
            return cid;
        }
        let cid = self.new_id();
        self.const_f32.insert(bits, cid);
        emit_inst(&mut self.types_consts, OP_CONSTANT, &[self.f32_t, cid, bits]);
        cid
    }


    // ---- Function Variables & Memory Ops ----

    pub fn var_u32(&mut self, init: Option<u32>) -> u32 {
        let vid = self.new_id();
        emit_inst(
            &mut self.func_vars,
            OP_VARIABLE,
            &[self.ptr_fn_types[&ElemKind::U32], vid, SC_FUNCTION],
        );
        if let Some(val) = init {
            self.store(vid, val);
        }
        vid
    }

    pub fn var_f32(&mut self, init: Option<u32>) -> u32 {
        let vid = self.new_id();
        emit_inst(
            &mut self.func_vars,
            OP_VARIABLE,
            &[self.ptr_fn_types[&ElemKind::F32], vid, SC_FUNCTION],
        );
        if let Some(val) = init {
            self.store(vid, val);
        }
        vid
    }

    pub fn load(&mut self, ty: u32, ptr: u32) -> u32 {
        let r = self.new_id();
        emit_inst(&mut self.body, OP_LOAD, &[ty, r, ptr]);
        r
    }

    pub fn store(&mut self, ptr: u32, val: u32) {
        emit_inst(&mut self.body, OP_STORE, &[ptr, val]);
    }

    pub fn access(&mut self, ptr_ty: u32, base: u32, indices: &[u32]) -> u32 {
        let r = self.new_id();
        let mut ops = Vec::with_capacity(3 + indices.len());
        ops.push(ptr_ty);
        ops.push(r);
        ops.push(base);
        ops.extend_from_slice(indices);
        emit_inst(&mut self.body, OP_ACCESS_CHAIN, &ops);
        r
    }

    pub fn read_pc(&mut self, member_idx: u32) -> u32 {
        let var_pc = self.var_pc.unwrap_or(0);
        let ptr_pc_u32 = self.ptr_pc_u32.unwrap_or(0);
        let c = self.cu32(member_idx);
        let p = self.access(ptr_pc_u32, var_pc, &[c]);
        self.load(self.u32_t, p)
    }

    pub fn read_ssbo_f32(&mut self, binding: usize, idx: u32) -> u32 {
        let (kind, vid) = self.ssbo_vars[&binding];
        debug_assert_eq!(kind, ElemKind::F32);
        let c0 = self.cu32(0);
        let p = self.access(self.ptr_ssbo_elem[&ElemKind::F32], vid, &[c0, idx]);
        self.load(self.f32_t, p)
    }

    pub fn write_ssbo_f32(&mut self, binding: usize, idx: u32, val: u32) {
        let (kind, vid) = self.ssbo_vars[&binding];
        debug_assert_eq!(kind, ElemKind::F32);
        let c0 = self.cu32(0);
        let p = self.access(self.ptr_ssbo_elem[&ElemKind::F32], vid, &[c0, idx]);
        self.store(p, val);
    }

    pub fn read_ssbo_u32(&mut self, binding: usize, idx: u32) -> u32 {
        let (kind, vid) = self.ssbo_vars[&binding];
        debug_assert_eq!(kind, ElemKind::U32);
        let c0 = self.cu32(0);
        let p = self.access(self.ptr_ssbo_elem[&ElemKind::U32], vid, &[c0, idx]);
        self.load(self.u32_t, p)
    }

    pub fn write_ssbo_u32(&mut self, binding: usize, idx: u32, val: u32) {
        let (kind, vid) = self.ssbo_vars[&binding];
        debug_assert_eq!(kind, ElemKind::U32);
        let c0 = self.cu32(0);
        let p = self.access(self.ptr_ssbo_elem[&ElemKind::U32], vid, &[c0, idx]);
        self.store(p, val);
    }

    pub fn read_wg_f32(&mut self, arr_name: &str, idx: u32) -> u32 {
        let (kind, vid) = self.wg_vars[arr_name];
        debug_assert_eq!(kind, ElemKind::F32);
        let p = self.access(self.ptr_wg_elem[&ElemKind::F32], vid, &[idx]);
        self.load(self.f32_t, p)
    }

    pub fn write_wg_f32(&mut self, arr_name: &str, idx: u32, val: u32) {
        let (kind, vid) = self.wg_vars[arr_name];
        debug_assert_eq!(kind, ElemKind::F32);
        let p = self.access(self.ptr_wg_elem[&ElemKind::F32], vid, &[idx]);
        self.store(p, val);
    }

    pub fn read_wg_u32(&mut self, arr_name: &str, idx: u32) -> u32 {
        let (kind, vid) = self.wg_vars[arr_name];
        debug_assert_eq!(kind, ElemKind::U32);
        let p = self.access(self.ptr_wg_elem[&ElemKind::U32], vid, &[idx]);
        self.load(self.u32_t, p)
    }

    pub fn write_wg_u32(&mut self, arr_name: &str, idx: u32, val: u32) {
        let (kind, vid) = self.wg_vars[arr_name];
        debug_assert_eq!(kind, ElemKind::U32);
        let p = self.access(self.ptr_wg_elem[&ElemKind::U32], vid, &[idx]);
        self.store(p, val);
    }

    // ---- Arithmetic / Logical / Extended Ops ----

    fn bin(&mut self, op: u32, ty: u32, a: u32, b: u32) -> u32 {
        let r = self.new_id();
        emit_inst(&mut self.body, op, &[ty, r, a, b]);
        r
    }

    fn un(&mut self, op: u32, ty: u32, a: u32) -> u32 {
        let r = self.new_id();
        emit_inst(&mut self.body, op, &[ty, r, a]);
        r
    }

    fn ext(&mut self, ty: u32, ext_op: u32, args: &[u32]) -> u32 {
        let r = self.new_id();
        let mut ops = Vec::with_capacity(4 + args.len());
        ops.push(ty);
        ops.push(r);
        ops.push(self.glsl_id);
        ops.push(ext_op);
        ops.extend_from_slice(args);
        emit_inst(&mut self.body, OP_EXT_INST, &ops);
        r
    }

    pub fn add(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_IADD, self.u32_t, a, b)
    }

    pub fn sub(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_ISUB, self.u32_t, a, b)
    }

    pub fn mul(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_IMUL, self.u32_t, a, b)
    }

    pub fn udiv(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_UDIV, self.u32_t, a, b)
    }

    pub fn umod(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_UMOD, self.u32_t, a, b)
    }

    pub fn shl(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_SHL, self.u32_t, a, b)
    }

    pub fn shr(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_SHR_LOGICAL, self.u32_t, a, b)
    }

    pub fn ashr_i32(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_SHR_ARITH, self.i32_t, a, b)
    }

    pub fn bor(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_BITWISE_OR, self.u32_t, a, b)
    }

    pub fn band(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_BITWISE_AND, self.u32_t, a, b)
    }

    pub fn fadd(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_FADD, self.f32_t, a, b)
    }

    pub fn fsub(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_FSUB, self.f32_t, a, b)
    }

    pub fn fmul(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_FMUL, self.f32_t, a, b)
    }

    pub fn fdiv(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_FDIV, self.f32_t, a, b)
    }

    pub fn fneg(&mut self, a: u32) -> u32 {
        self.un(OP_FNEGATE, self.f32_t, a)
    }

    pub fn ult(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_ULESS_THAN, self.bool_t, a, b)
    }

    pub fn ugt(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_UGREATER_THAN, self.bool_t, a, b)
    }

    pub fn ieq(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_IEQUAL, self.bool_t, a, b)
    }

    pub fn ine(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_INOT_EQUAL, self.bool_t, a, b)
    }

    pub fn flt(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_F_ORD_LESS_THAN, self.bool_t, a, b)
    }

    pub fn fgt(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_F_ORD_GREATER_THAN, self.bool_t, a, b)
    }

    pub fn feq(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_F_ORD_EQUAL, self.bool_t, a, b)
    }

    pub fn is_nan(&mut self, x: u32) -> u32 {
        self.un(OP_IS_NAN, self.bool_t, x)
    }

    pub fn land(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_LOGICAL_AND, self.bool_t, a, b)
    }

    pub fn lor(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_LOGICAL_OR, self.bool_t, a, b)
    }

    pub fn lnot(&mut self, a: u32) -> u32 {
        self.un(OP_LOGICAL_NOT, self.bool_t, a)
    }

    pub fn select(&mut self, ty: u32, cond: u32, tval: u32, fval: u32) -> u32 {
        let r = self.new_id();
        emit_inst(&mut self.body, OP_SELECT, &[ty, r, cond, tval, fval]);
        r
    }

    pub fn bitcast(&mut self, ty: u32, a: u32) -> u32 {
        self.un(OP_BITCAST, ty, a)
    }

    pub fn u2f(&mut self, a: u32) -> u32 {
        self.un(OP_CONVERT_UTOF, self.f32_t, a)
    }

    pub fn s2f(&mut self, a: u32) -> u32 {
        self.un(OP_CONVERT_STOF, self.f32_t, a)
    }

    pub fn f2s(&mut self, a: u32) -> u32 {
        self.un(OP_CONVERT_FTOS, self.i32_t, a)
    }

    pub fn extract(&mut self, ty: u32, vec: u32, idx: u32) -> u32 {
        let r = self.new_id();
        emit_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty, r, vec, idx]);
        r
    }

    pub fn unpack_half2x16(&mut self, u32_val: u32) -> (u32, u32) {
        let v = self.ext(self.v2f32_t, GLSL_UNPACK_HALF2X16, &[u32_val]);
        let lo = self.extract(self.f32_t, v, 0);
        let hi = self.extract(self.f32_t, v, 1);
        (lo, hi)
    }

    pub fn round_even(&mut self, x: u32) -> u32 {
        self.ext(self.f32_t, GLSL_ROUND_EVEN, &[x])
    }

    pub fn fabs(&mut self, x: u32) -> u32 {
        self.ext(self.f32_t, GLSL_FABS, &[x])
    }

    pub fn sin(&mut self, x: u32) -> u32 {
        self.ext(self.f32_t, GLSL_SIN, &[x])
    }

    pub fn cos(&mut self, x: u32) -> u32 {
        self.ext(self.f32_t, GLSL_COS, &[x])
    }

    pub fn tanh(&mut self, x: u32) -> u32 {
        self.ext(self.f32_t, GLSL_TANH, &[x])
    }

    pub fn exp(&mut self, x: u32) -> u32 {
        self.ext(self.f32_t, GLSL_EXP, &[x])
    }

    pub fn sqrt(&mut self, x: u32) -> u32 {
        self.ext(self.f32_t, GLSL_SQRT, &[x])
    }

    pub fn fmin(&mut self, a: u32, b: u32) -> u32 {
        self.ext(self.f32_t, GLSL_FMIN, &[a, b])
    }

    pub fn fmax(&mut self, a: u32, b: u32) -> u32 {
        self.ext(self.f32_t, GLSL_FMAX, &[a, b])
    }

    pub fn fclamp(&mut self, x: u32, lo: u32, hi: u32) -> u32 {
        self.ext(self.f32_t, GLSL_FCLAMP, &[x, lo, hi])
    }

    pub fn barrier(&mut self) {
        let c2a = self.cu32(2);
        let c2b = self.cu32(2);
        let c108 = self.cu32(0x108);
        emit_inst(&mut self.body, OP_CONTROL_BARRIER, &[c2a, c2b, c108]);
    }

    // ---- Control Flow ----

    pub fn label(&mut self, lid: u32) {
        emit_inst(&mut self.body, OP_LABEL, &[lid]);
    }

    pub fn branch(&mut self, target: u32) {
        emit_inst(&mut self.body, OP_BRANCH, &[target]);
    }

    pub fn cond_branch(&mut self, cond: u32, t_lbl: u32, f_lbl: u32) {
        emit_inst(&mut self.body, OP_BRANCH_COND, &[cond, t_lbl, f_lbl]);
    }

    pub fn selection_merge(&mut self, merge_lbl: u32) {
        emit_inst(&mut self.body, OP_SELECTION_MERGE, &[merge_lbl, 0]);
    }

    pub fn loop_merge(&mut self, merge_lbl: u32, cont_lbl: u32) {
        emit_inst(&mut self.body, OP_LOOP_MERGE, &[merge_lbl, cont_lbl, 0]);
    }

    pub fn if_then(&mut self, cond: u32, then_fn: impl FnOnce(&mut Self)) {
        let then_lbl = self.new_id();
        let merge_lbl = self.new_id();
        self.selection_merge(merge_lbl);
        self.cond_branch(cond, then_lbl, merge_lbl);
        self.label(then_lbl);
        then_fn(self);
        self.branch(merge_lbl);
        self.label(merge_lbl);
    }

    pub fn if_else(
        &mut self,
        cond: u32,
        then_fn: impl FnOnce(&mut Self),
        else_fn: impl FnOnce(&mut Self),
    ) {
        let then_lbl = self.new_id();
        let else_lbl = self.new_id();
        let merge_lbl = self.new_id();
        self.selection_merge(merge_lbl);
        self.cond_branch(cond, then_lbl, else_lbl);
        self.label(then_lbl);
        then_fn(self);
        self.branch(merge_lbl);
        self.label(else_lbl);
        else_fn(self);
        self.branch(merge_lbl);
        self.label(merge_lbl);
    }

    pub fn for_loop(
        &mut self,
        start: u32,
        end: u32,
        step: u32,
        body_fn: impl FnOnce(&mut Self, u32),
    ) {
        let idx_var = self.var_u32(Some(start));
        let hdr = self.new_id();
        let body = self.new_id();
        let cont = self.new_id();
        let merge = self.new_id();
        self.branch(hdr);
        self.label(hdr);
        let cur = self.load(self.u32_t, idx_var);
        let cond = self.ult(cur, end);
        self.loop_merge(merge, cont);
        self.cond_branch(cond, body, merge);
        self.label(body);
        body_fn(self, cur);
        self.branch(cont);
        self.label(cont);
        let cur2 = self.load(self.u32_t, idx_var);
        let nxt = self.add(cur2, step);
        self.store(idx_var, nxt);
        self.branch(hdr);
        self.label(merge);
    }

    pub fn while_gt0(
        &mut self,
        var_ptr: u32,
        body_fn: impl FnOnce(&mut Self, u32),
        update_fn: impl FnOnce(&mut Self, u32) -> u32,
    ) {
        let hdr = self.new_id();
        let body = self.new_id();
        let cont = self.new_id();
        let merge = self.new_id();
        self.branch(hdr);
        self.label(hdr);
        let cur = self.load(self.u32_t, var_ptr);
        let c0 = self.cu32(0);
        let cond = self.ine(cur, c0);
        self.loop_merge(merge, cont);
        self.cond_branch(cond, body, merge);
        self.label(body);
        body_fn(self, cur);
        self.branch(cont);
        self.label(cont);
        let cur2 = self.load(self.u32_t, var_ptr);
        let nxt = update_fn(self, cur2);
        self.store(var_ptr, nxt);
        self.branch(hdr);
        self.label(merge);
    }

    pub fn switch_cases<'a>(&mut self, selector: u32, cases: Vec<(u32, CaseFn<'a>)>) {
        let merge_lbl = self.new_id();
        let default_lbl = self.new_id();
        let mut case_pairs = Vec::with_capacity(cases.len());
        let mut sw_args = Vec::with_capacity(2 + cases.len() * 2);
        sw_args.push(selector);
        sw_args.push(default_lbl);
        for (val, case_fn) in cases {
            let lbl = self.new_id();
            sw_args.push(val);
            sw_args.push(lbl);
            case_pairs.push((lbl, case_fn));
        }
        self.selection_merge(merge_lbl);
        emit_inst(&mut self.body, OP_SWITCH, &sw_args);
        for (lbl, case_fn) in case_pairs {
            self.label(lbl);
            case_fn(self);
            self.branch(merge_lbl);
        }
        self.label(default_lbl);
        self.branch(merge_lbl);
        self.label(merge_lbl);
    }

    pub fn ids(&mut self) -> (u32, u32, u32) {
        let lid_v3 = self.load(self.v3u32_t, self.var_lid);
        let lid = self.extract(self.u32_t, lid_v3, 0);
        let wid_v3 = self.load(self.v3u32_t, self.var_wid);
        let wg_x = self.extract(self.u32_t, wid_v3, 0);
        let wg_y = self.extract(self.u32_t, wid_v3, 1);
        (lid, wg_x, wg_y)
    }

    pub fn finalize(self) -> Vec<u32> {
        let mut words = vec![
            PRISM_SPIRV_MAGIC,
            PRISM_SPIRV_VERSION_1_3,
            0,
            self.next_id,
            0,
        ];
        words.extend_from_slice(&self.pre_decs);
        words.extend_from_slice(&self.decs);
        words.extend_from_slice(&self.types_consts);
        emit_inst(
            &mut words,
            OP_FUNCTION,
            &[self.void_t, self.main_id, 0, self.fn_void_t],
        );
        emit_inst(&mut words, OP_LABEL, &[self.entry_label]);
        words.extend_from_slice(&self.func_vars);
        words.extend_from_slice(&self.body);
        emit_inst(&mut words, OP_FUNCTION_END, &[]);
        words
    }
}
