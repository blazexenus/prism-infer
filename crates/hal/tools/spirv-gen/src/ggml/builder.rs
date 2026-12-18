//! Minimal SSA builder emitting SPIR-V 1.3 GGML GEMV compute shader words.

use std::collections::BTreeMap;

use crate::spirv::{
    ADDR_LOGICAL, BUILTIN_LOCAL_INVOCATION_ID, BUILTIN_WORKGROUP_ID, CAP_SHADER, DEC_ARRAY_STRIDE,
    DEC_BINDING, DEC_BLOCK, DEC_BUILTIN, DEC_DESCRIPTOR_SET, DEC_OFFSET, EXEC_MODE_LOCALSIZE,
    EXEC_MODEL_GLCOMPUTE, GLSL_UNPACK_HALF2X16, LOCAL_SIZE_X, MEM_GLSL450, OP_ACCESS_CHAIN,
    OP_BITCAST, OP_BITWISE_AND, OP_BITWISE_OR, OP_BRANCH, OP_BRANCH_COND,
    OP_CAPABILITY, OP_COMPOSITE_EXTRACT, OP_CONSTANT, OP_CONTROL_BARRIER, OP_CONVERT_STOF,
    OP_CONVERT_UTOF, OP_DECORATE, OP_ENTRY_POINT, OP_EXECUTION_MODE, OP_EXT_INST,
    OP_EXT_INST_IMPORT, OP_FADD, OP_FMUL, OP_FNEGATE, OP_FSUB, OP_FUNCTION,
    OP_FUNCTION_END, OP_IADD, OP_IEQUAL, OP_IMUL, OP_INOT_EQUAL, OP_ISUB, OP_LABEL, OP_LOAD,
    OP_LOOP_MERGE, OP_MEMBER_DECORATE, OP_MEMORY_MODEL, OP_SELECT,
    OP_SELECTION_MERGE, OP_SHL, OP_SHR_ARITH, OP_SHR_LOGICAL, OP_STORE, OP_SWITCH, OP_TYPE_ARRAY,
    OP_TYPE_BOOL, OP_TYPE_FLOAT, OP_TYPE_FUNCTION, OP_TYPE_INT, OP_TYPE_POINTER,
    OP_TYPE_RUNTIME_ARRAY, OP_TYPE_STRUCT, OP_TYPE_VECTOR, OP_TYPE_VOID, OP_ULESS_THAN, OP_VARIABLE,
    PRISM_SPIRV_MAGIC, PRISM_SPIRV_VERSION_1_3, SC_FUNCTION, SC_INPUT, SC_PUSH_CONSTANT,
    SC_STORAGE_BUFFER, SC_WORKGROUP, emit_inst, pack_str,
};

pub type CaseFn = Box<dyn FnOnce(&mut SpvKernelBuilder)>;

pub struct SpvKernelBuilder {
    next_id: u32,
    pub pre_decs: Vec<u32>,
    pub decs: Vec<u32>,
    pub types_consts: Vec<u32>,
    pub func_vars: Vec<u32>,
    pub body: Vec<u32>,

    const_u32: BTreeMap<u32, u32>,
    const_i32: BTreeMap<u32, u32>,
    const_f32: BTreeMap<u32, u32>,
    x_elem_base: Option<u32>,

    pub glsl_id: u32,
    pub void_t: u32,
    pub bool_t: u32,
    pub u32_t: u32,
    pub i32_t: u32,
    pub f32_t: u32,
    pub v2f32_t: u32,
    pub v3u32_t: u32,
    pub fn_void_t: u32,

    pub rt_f32_t: u32,
    pub ssbo_f32_t: u32,
    pub ptr_ssbo_f32_struct: u32,
    pub ptr_ssbo_f32: u32,

    pub rt_u32_t: u32,
    pub ssbo_u32_t: u32,
    pub ptr_ssbo_u32_struct: u32,
    pub ptr_ssbo_u32: u32,

    pub pc_struct_t: u32,
    pub ptr_pc_struct: u32,
    pub ptr_pc_u32: u32,

    pub arr_wg_f32_t: u32,
    pub ptr_wg_arr: u32,
    pub ptr_wg_f32: u32,

    pub ptr_in_v3u32: u32,
    pub ptr_fn_u32: u32,
    pub ptr_fn_f32: u32,

    pub var_x: u32,
    pub var_w: u32,
    pub var_y: u32,
    pub var_iq: u32,
    pub var_pc: u32,
    pub var_wg: u32,
    pub var_lid: u32,
    pub var_wid: u32,

    pub main_id: u32,
    pub entry_label: u32,
}

impl SpvKernelBuilder {
    pub fn new(_name: &str) -> Self {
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
            x_elem_base: None,

            glsl_id: alloc(),
            void_t: alloc(),
            bool_t: alloc(),
            u32_t: alloc(),
            i32_t: alloc(),
            f32_t: alloc(),
            v2f32_t: alloc(),
            v3u32_t: alloc(),
            fn_void_t: alloc(),

            rt_f32_t: alloc(),
            ssbo_f32_t: alloc(),
            ptr_ssbo_f32_struct: alloc(),
            ptr_ssbo_f32: alloc(),

            rt_u32_t: alloc(),
            ssbo_u32_t: alloc(),
            ptr_ssbo_u32_struct: alloc(),
            ptr_ssbo_u32: alloc(),

            pc_struct_t: alloc(),
            ptr_pc_struct: alloc(),
            ptr_pc_u32: alloc(),

            arr_wg_f32_t: alloc(),
            ptr_wg_arr: alloc(),
            ptr_wg_f32: alloc(),

            ptr_in_v3u32: alloc(),
            ptr_fn_u32: alloc(),
            ptr_fn_f32: alloc(),

            var_x: alloc(),
            var_w: alloc(),
            var_y: alloc(),
            var_iq: alloc(),
            var_pc: alloc(),
            var_wg: alloc(),
            var_lid: alloc(),
            var_wid: alloc(),

            main_id: alloc(),
            entry_label: alloc(),
        };
        b.next_id = next_id;
        b.init_module();
        b
    }

    pub fn new_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    fn init_module(&mut self) {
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

        // Decorations
        emit_inst(&mut self.decs, OP_DECORATE, &[self.rt_f32_t, DEC_ARRAY_STRIDE, 4]);
        emit_inst(&mut self.decs, OP_DECORATE, &[self.ssbo_f32_t, DEC_BLOCK]);
        emit_inst(&mut self.decs, OP_MEMBER_DECORATE, &[self.ssbo_f32_t, 0, DEC_OFFSET, 0]);

        emit_inst(&mut self.decs, OP_DECORATE, &[self.rt_u32_t, DEC_ARRAY_STRIDE, 4]);
        emit_inst(&mut self.decs, OP_DECORATE, &[self.ssbo_u32_t, DEC_BLOCK]);
        emit_inst(&mut self.decs, OP_MEMBER_DECORATE, &[self.ssbo_u32_t, 0, DEC_OFFSET, 0]);

        for (idx, var_id) in [self.var_x, self.var_w, self.var_y, self.var_iq]
            .into_iter()
            .enumerate()
        {
            emit_inst(&mut self.decs, OP_DECORATE, &[var_id, DEC_DESCRIPTOR_SET, 0]);
            emit_inst(&mut self.decs, OP_DECORATE, &[var_id, DEC_BINDING, idx as u32]);
        }

        emit_inst(&mut self.decs, OP_DECORATE, &[self.pc_struct_t, DEC_BLOCK]);
        for member_idx in 0..6u32 {
            emit_inst(
                &mut self.decs,
                OP_MEMBER_DECORATE,
                &[self.pc_struct_t, member_idx, DEC_OFFSET, member_idx * 4],
            );
        }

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

        // Core types
        emit_inst(&mut self.types_consts, OP_TYPE_VOID, &[self.void_t]);
        emit_inst(&mut self.types_consts, OP_TYPE_BOOL, &[self.bool_t]);
        emit_inst(&mut self.types_consts, OP_TYPE_INT, &[self.u32_t, 32, 0]);
        emit_inst(&mut self.types_consts, OP_TYPE_INT, &[self.i32_t, 32, 1]);
        emit_inst(&mut self.types_consts, OP_TYPE_FLOAT, &[self.f32_t, 32]);
        emit_inst(&mut self.types_consts, OP_TYPE_VECTOR, &[self.v2f32_t, self.f32_t, 2]);
        emit_inst(&mut self.types_consts, OP_TYPE_VECTOR, &[self.v3u32_t, self.u32_t, 3]);
        emit_inst(&mut self.types_consts, OP_TYPE_FUNCTION, &[self.fn_void_t, self.void_t]);

        let c_32 = self.cu32(LOCAL_SIZE_X);

        // SSBOs
        emit_inst(&mut self.types_consts, OP_TYPE_RUNTIME_ARRAY, &[self.rt_f32_t, self.f32_t]);
        emit_inst(&mut self.types_consts, OP_TYPE_STRUCT, &[self.ssbo_f32_t, self.rt_f32_t]);
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_ssbo_f32_struct, SC_STORAGE_BUFFER, self.ssbo_f32_t],
        );
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_ssbo_f32, SC_STORAGE_BUFFER, self.f32_t],
        );

        emit_inst(&mut self.types_consts, OP_TYPE_RUNTIME_ARRAY, &[self.rt_u32_t, self.u32_t]);
        emit_inst(&mut self.types_consts, OP_TYPE_STRUCT, &[self.ssbo_u32_t, self.rt_u32_t]);
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_ssbo_u32_struct, SC_STORAGE_BUFFER, self.ssbo_u32_t],
        );
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_ssbo_u32, SC_STORAGE_BUFFER, self.u32_t],
        );

        emit_inst(
            &mut self.types_consts,
            OP_VARIABLE,
            &[self.ptr_ssbo_f32_struct, self.var_x, SC_STORAGE_BUFFER],
        );
        emit_inst(
            &mut self.types_consts,
            OP_VARIABLE,
            &[self.ptr_ssbo_u32_struct, self.var_w, SC_STORAGE_BUFFER],
        );
        emit_inst(
            &mut self.types_consts,
            OP_VARIABLE,
            &[self.ptr_ssbo_f32_struct, self.var_y, SC_STORAGE_BUFFER],
        );
        emit_inst(
            &mut self.types_consts,
            OP_VARIABLE,
            &[self.ptr_ssbo_u32_struct, self.var_iq, SC_STORAGE_BUFFER],
        );

        // Push constants (6 x uint32)
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_STRUCT,
            &[
                self.pc_struct_t,
                self.u32_t,
                self.u32_t,
                self.u32_t,
                self.u32_t,
                self.u32_t,
                self.u32_t,
            ],
        );
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_pc_struct, SC_PUSH_CONSTANT, self.pc_struct_t],
        );
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_pc_u32, SC_PUSH_CONSTANT, self.u32_t],
        );
        emit_inst(
            &mut self.types_consts,
            OP_VARIABLE,
            &[self.ptr_pc_struct, self.var_pc, SC_PUSH_CONSTANT],
        );

        // Workgroup shared array float[32]
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_ARRAY,
            &[self.arr_wg_f32_t, self.f32_t, c_32],
        );
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_wg_arr, SC_WORKGROUP, self.arr_wg_f32_t],
        );
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_wg_f32, SC_WORKGROUP, self.f32_t],
        );
        emit_inst(
            &mut self.types_consts,
            OP_VARIABLE,
            &[self.ptr_wg_arr, self.var_wg, SC_WORKGROUP],
        );

        // BuiltIn input variables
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
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_fn_u32, SC_FUNCTION, self.u32_t],
        );
        emit_inst(
            &mut self.types_consts,
            OP_TYPE_POINTER,
            &[self.ptr_fn_f32, SC_FUNCTION, self.f32_t],
        );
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

    // ---- Function Variables & Primitive Ops ----

    pub fn var_u32(&mut self, init: Option<u32>) -> u32 {
        let vid = self.new_id();
        emit_inst(&mut self.func_vars, OP_VARIABLE, &[self.ptr_fn_u32, vid, SC_FUNCTION]);
        if let Some(val) = init {
            self.store(vid, val);
        }
        vid
    }

    pub fn var_f32(&mut self, init: Option<u32>) -> u32 {
        let vid = self.new_id();
        emit_inst(&mut self.func_vars, OP_VARIABLE, &[self.ptr_fn_f32, vid, SC_FUNCTION]);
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

    pub fn add(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_IADD, self.u32_t, a, b)
    }

    pub fn sub(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_ISUB, self.u32_t, a, b)
    }

    pub fn mul(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_IMUL, self.u32_t, a, b)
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

    pub fn fneg(&mut self, a: u32) -> u32 {
        self.un(OP_FNEGATE, self.f32_t, a)
    }

    pub fn ult(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_ULESS_THAN, self.bool_t, a, b)
    }

    pub fn ieq(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_IEQUAL, self.bool_t, a, b)
    }

    pub fn ine(&mut self, a: u32, b: u32) -> u32 {
        self.bin(OP_INOT_EQUAL, self.bool_t, a, b)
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

    pub fn extract(&mut self, ty: u32, vec: u32, idx: u32) -> u32 {
        let r = self.new_id();
        emit_inst(&mut self.body, OP_COMPOSITE_EXTRACT, &[ty, r, vec, idx]);
        r
    }

    pub fn unpack_half2x16(&mut self, u32_val: u32) -> (u32, u32) {
        let v = self.new_id();
        emit_inst(
            &mut self.body,
            OP_EXT_INST,
            &[self.v2f32_t, v, self.glsl_id, GLSL_UNPACK_HALF2X16, u32_val],
        );
        let lo = self.extract(self.f32_t, v, 0);
        let hi = self.extract(self.f32_t, v, 1);
        (lo, hi)
    }

    pub fn f16_to_f32(&mut self, u16_bits: u32) -> u32 {
        let mask = self.cu32(0xFFFF);
        let masked = self.band(u16_bits, mask);
        let (lo, _) = self.unpack_half2x16(masked);
        lo
    }

    pub fn bf16_to_f32(&mut self, u16_bits: u32) -> u32 {
        let c16 = self.cu32(16);
        let shifted = self.shl(u16_bits, c16);
        self.bitcast(self.f32_t, shifted)
    }

    pub fn u8_to_i8_f32(&mut self, u8_val: u32) -> u32 {
        let c24 = self.cu32(24);
        let shifted = self.shl(u8_val, c24);
        let bc = self.bitcast(self.i32_t, shifted);
        let ci24 = self.ci32(24);
        let s32 = self.ashr_i32(bc, ci24);
        self.s2f(s32)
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

    pub fn switch_cases(&mut self, selector: u32, cases: Vec<(u32, CaseFn)>) {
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

    // ---- Buffer Access Helpers ----

    pub fn set_x_elem_base(&mut self, base_id: u32) {
        self.x_elem_base = Some(base_id);
    }

    pub fn read_pc(&mut self, member_idx: u32) -> u32 {
        let idx = self.cu32(member_idx);
        let p = self.access(self.ptr_pc_u32, self.var_pc, &[idx]);
        self.load(self.u32_t, p)
    }

    pub fn read_x(&mut self, idx: u32) -> u32 {
        let actual_idx = match self.x_elem_base {
            Some(base) => self.add(base, idx),
            None => idx,
        };
        let c0 = self.cu32(0);
        let p = self.access(self.ptr_ssbo_f32, self.var_x, &[c0, actual_idx]);
        self.load(self.f32_t, p)
    }

    pub fn write_y(&mut self, idx: u32, val: u32) {
        let c0 = self.cu32(0);
        let p = self.access(self.ptr_ssbo_f32, self.var_y, &[c0, idx]);
        self.store(p, val);
    }

    pub fn read_w_word(&mut self, word_idx: u32) -> u32 {
        let c0 = self.cu32(0);
        let p = self.access(self.ptr_ssbo_u32, self.var_w, &[c0, word_idx]);
        self.load(self.u32_t, p)
    }

    pub fn read_iq_word(&mut self, word_idx: u32) -> u32 {
        let c0 = self.cu32(0);
        let p = self.access(self.ptr_ssbo_u32, self.var_iq, &[c0, word_idx]);
        self.load(self.u32_t, p)
    }

    pub fn read_wg(&mut self, idx: u32) -> u32 {
        let p = self.access(self.ptr_wg_f32, self.var_wg, &[idx]);
        self.load(self.f32_t, p)
    }

    pub fn write_wg(&mut self, idx: u32, val: u32) {
        let p = self.access(self.ptr_wg_f32, self.var_wg, &[idx]);
        self.store(p, val);
    }

    pub fn read_w_u8(&mut self, byte_off: u32) -> u32 {
        let c2 = self.cu32(2);
        let wi = self.shr(byte_off, c2);
        let c3a = self.cu32(3);
        let rem = self.band(byte_off, c3a);
        let c3b = self.cu32(3);
        let sh = self.shl(rem, c3b);
        let w = self.read_w_word(wi);
        let shifted = self.shr(w, sh);
        let cff = self.cu32(0xFF);
        self.band(shifted, cff)
    }

    pub fn read_w_i8_f32(&mut self, byte_off: u32) -> u32 {
        let u = self.read_w_u8(byte_off);
        self.u8_to_i8_f32(u)
    }

    pub fn read_w_u16_le(&mut self, byte_off: u32) -> u32 {
        let c2 = self.cu32(2);
        let wi = self.shr(byte_off, c2);
        let c3 = self.cu32(3);
        let rem = self.band(byte_off, c3);
        let w0 = self.read_w_word(wi);
        let out_var = self.var_u32(None);
        let c3_eq = self.cu32(3);
        let cond = self.ieq(rem, c3_eq);
        self.if_else(
            cond,
            |b| {
                let c1 = b.cu32(1);
                let wi1 = b.add(wi, c1);
                let w1 = b.read_w_word(wi1);
                let c24 = b.cu32(24);
                let lo = b.shr(w0, c24);
                let cff = b.cu32(0xFF);
                let w1_lo = b.band(w1, cff);
                let c8 = b.cu32(8);
                let hi = b.shl(w1_lo, c8);
                let v = b.bor(lo, hi);
                b.store(out_var, v);
            },
            |b| {
                let c3_sh = b.cu32(3);
                let sh = b.shl(rem, c3_sh);
                let shifted = b.shr(w0, sh);
                let cffff = b.cu32(0xFFFF);
                let v = b.band(shifted, cffff);
                b.store(out_var, v);
            },
        );
        self.load(self.u32_t, out_var)
    }

    pub fn read_w_u32_le(&mut self, byte_off: u32) -> u32 {
        let c2 = self.cu32(2);
        let wi = self.shr(byte_off, c2);
        let c3 = self.cu32(3);
        let rem = self.band(byte_off, c3);
        let w0 = self.read_w_word(wi);
        let out_var = self.var_u32(None);
        let c0 = self.cu32(0);
        let cond = self.ieq(rem, c0);
        self.if_else(
            cond,
            |b| {
                b.store(out_var, w0);
            },
            |b| {
                let c1 = b.cu32(1);
                let wi1 = b.add(wi, c1);
                let w1 = b.read_w_word(wi1);
                let c3_sh = b.cu32(3);
                let sh = b.shl(rem, c3_sh);
                let c32 = b.cu32(32);
                let inv_sh = b.sub(c32, sh);
                let lo = b.shr(w0, sh);
                let hi = b.shl(w1, inv_sh);
                let v = b.bor(lo, hi);
                b.store(out_var, v);
            },
        );
        self.load(self.u32_t, out_var)
    }

    pub fn read_iq_u8(&mut self, byte_off: u32) -> u32 {
        let c2 = self.cu32(2);
        let wi = self.shr(byte_off, c2);
        let c3a = self.cu32(3);
        let rem = self.band(byte_off, c3a);
        let c3b = self.cu32(3);
        let sh = self.shl(rem, c3b);
        let w = self.read_iq_word(wi);
        let shifted = self.shr(w, sh);
        let cff = self.cu32(0xFF);
        self.band(shifted, cff)
    }

    pub fn read_iq_i8_f32(&mut self, byte_off: u32) -> u32 {
        let u = self.read_iq_u8(byte_off);
        self.u8_to_i8_f32(u)
    }

    pub fn read_iq_u64_mag_f32(&mut self, grid_byte_off: u32, idx: u32, j: u32) -> u32 {
        let word_base = self.cu32(grid_byte_off >> 2);
        let c1 = self.cu32(1);
        let idx_sh = self.shl(idx, c1);
        let c2 = self.cu32(2);
        let j_sh = self.shr(j, c2);
        let off = self.add(idx_sh, j_sh);
        let wi = self.add(word_base, off);
        let w = self.read_iq_word(wi);
        let c3a = self.cu32(3);
        let rem = self.band(j, c3a);
        let c3b = self.cu32(3);
        let sh = self.shl(rem, c3b);
        let shifted = self.shr(w, sh);
        let cff = self.cu32(0xFF);
        let masked = self.band(shifted, cff);
        self.u2f(masked)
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
        emit_inst(&mut words, OP_FUNCTION, &[self.void_t, self.main_id, 0, self.fn_void_t]);
        emit_inst(&mut words, OP_LABEL, &[self.entry_label]);
        words.extend_from_slice(&self.func_vars);
        words.extend_from_slice(&self.body);
        emit_inst(&mut words, OP_FUNCTION_END, &[]);
        words
    }
}
