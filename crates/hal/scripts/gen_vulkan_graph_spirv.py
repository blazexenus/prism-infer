#!/usr/bin/env python3
"""Deterministic zero-SDK SPIR-V 1.3 emitter for Vulkan Full-Graph Runner kernels.

Emits 7 pure core SPIR-V 1.3 compute shader word arrays (using ONLY
`OpCapability Shader` + `GLSL.std.450`, 32-bit SSBOs, and `local_size_x = 32`):
  1. `prism_vk_spv_graph_embed_f16`
  2. `prism_vk_spv_graph_rmsnorm`
  3. `prism_vk_spv_graph_rope_kv8`
  4. `prism_vk_spv_graph_gqa_attn_kv8`
  5. `prism_vk_spv_graph_act_mul`
  6. `prism_vk_spv_graph_elem_ops`
  7. `prism_vk_spv_graph_argmax`

Includes:
  - Full structural, capability, type, SSA dominance, and structured CFG validator
  - Lockstep 32-lane SPIR-V VM simulator with explicit barrier-divergence checking
  - End-to-end numerical verification across all 7 kernels and their variants
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import struct
import sys
from typing import Callable

PRISM_SPIRV_MAGIC = 0x07230203
PRISM_SPIRV_VERSION_1_3 = 0x00010300
LOCAL_SIZE_X = 32

# SPIR-V opcodes (Khronos SPIR-V Unified Specification)
OP_EXT_INST_IMPORT = 11
OP_EXT_INST = 12
OP_MEMORY_MODEL = 14
OP_ENTRY_POINT = 15
OP_EXECUTION_MODE = 16
OP_CAPABILITY = 17
OP_TYPE_VOID = 19
OP_TYPE_BOOL = 20
OP_TYPE_INT = 21
OP_TYPE_FLOAT = 22
OP_TYPE_VECTOR = 23
OP_TYPE_ARRAY = 28
OP_TYPE_RUNTIME_ARRAY = 29
OP_TYPE_STRUCT = 30
OP_TYPE_POINTER = 32
OP_TYPE_FUNCTION = 33
OP_CONSTANT_TRUE = 41
OP_CONSTANT_FALSE = 42
OP_CONSTANT = 43
OP_FUNCTION = 54
OP_FUNCTION_END = 56
OP_VARIABLE = 59
OP_LOAD = 61
OP_STORE = 62
OP_ACCESS_CHAIN = 65
OP_DECORATE = 71
OP_MEMBER_DECORATE = 72
OP_COMPOSITE_EXTRACT = 81
OP_CONVERT_FTOU = 109
OP_CONVERT_FTOS = 110
OP_CONVERT_STOF = 111
OP_CONVERT_UTOF = 112
OP_BITCAST = 124
OP_FNEGATE = 127
OP_IADD = 128
OP_FADD = 129
OP_ISUB = 130
OP_FSUB = 131
OP_IMUL = 132
OP_FMUL = 133
OP_UDIV = 134
OP_FDIV = 136
OP_UMOD = 137
OP_IS_NAN = 156
OP_LOGICAL_OR = 166
OP_LOGICAL_AND = 167
OP_LOGICAL_NOT = 168
OP_SELECT = 169
OP_IEQUAL = 170
OP_INOT_EQUAL = 171
OP_UGREATER_THAN = 172
OP_SGREATER_THAN = 173
OP_UGREATER_THAN_EQUAL = 174
OP_ULESS_THAN = 176
OP_SLESS_THAN = 177
OP_ULESS_THAN_EQUAL = 178
OP_F_ORD_EQUAL = 180
OP_F_ORD_LESS_THAN = 184
OP_F_ORD_GREATER_THAN = 186
OP_F_ORD_LESS_THAN_EQUAL = 188
OP_F_ORD_GREATER_THAN_EQUAL = 190
OP_SHR_LOGICAL = 194
OP_SHR_ARITH = 195
OP_SHL = 196
OP_BITWISE_OR = 197
OP_BITWISE_XOR = 198
OP_BITWISE_AND = 199
OP_CONTROL_BARRIER = 224
OP_LOOP_MERGE = 246
OP_SELECTION_MERGE = 247
OP_LABEL = 248
OP_BRANCH = 249
OP_BRANCH_COND = 250
OP_SWITCH = 251
OP_RETURN = 253

# Constants for SPIR-V operands
CAP_SHADER = 1
ADDR_LOGICAL = 0
MEM_GLSL450 = 1
EXEC_MODEL_GLCOMPUTE = 5
EXEC_MODE_LOCALSIZE = 17

SC_INPUT = 1
SC_WORKGROUP = 4
SC_FUNCTION = 7
SC_PUSH_CONSTANT = 9
SC_STORAGE_BUFFER = 12

DEC_BLOCK = 2
DEC_ARRAY_STRIDE = 6
DEC_BUILTIN = 11
DEC_BINDING = 33
DEC_DESCRIPTOR_SET = 34
DEC_OFFSET = 35

BUILTIN_WORKGROUP_ID = 26
BUILTIN_LOCAL_INVOCATION_ID = 27

# GLSL.std.450 extended opcodes
GLSL_ROUND_EVEN = 2
GLSL_FABS = 4
GLSL_SIN = 13
GLSL_COS = 14
GLSL_TANH = 21
GLSL_EXP = 27
GLSL_SQRT = 31
GLSL_FMIN = 37
GLSL_FMAX = 40
GLSL_FCLAMP = 43
GLSL_UNPACK_HALF2X16 = 62

SHADER_SPECS: list[tuple[str, str]] = [
    ("embed_f16", "prism_vk_spv_graph_embed_f16"),
    ("rmsnorm", "prism_vk_spv_graph_rmsnorm"),
    ("rope_kv8", "prism_vk_spv_graph_rope_kv8"),
    ("gqa_attn_kv8", "prism_vk_spv_graph_gqa_attn_kv8"),
    ("act_mul", "prism_vk_spv_graph_act_mul"),
    ("elem_ops", "prism_vk_spv_graph_elem_ops"),
    ("argmax", "prism_vk_spv_graph_argmax"),
]


def pack_str(s: str) -> list[int]:
    raw = s.encode("utf-8") + b"\x00"
    while len(raw) % 4 != 0:
        raw += b"\x00"
    return [struct.unpack("<I", raw[i : i + 4])[0] for i in range(0, len(raw), 4)]


def inst(op: int, *operands: int) -> list[int]:
    wc = 1 + len(operands)
    return [(wc << 16) | op, *operands]


def fnv1a_words(words: list[int]) -> int:
    h = 0x811C9DC5
    for w in words:
        for s in (0, 8, 16, 24):
            h ^= (w >> s) & 0xFF
            h = (h * 0x01000193) & 0xFFFFFFFF
    return h


def f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def f16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def f32_to_f16_bits(val: float) -> int:
    return struct.unpack("<H", struct.pack("<e", float(val)))[0]


class GraphSpvBuilder:
    """Parameterized SSA builder emitting pure core SPIR-V 1.3 compute shaders."""

    def __init__(
        self,
        name: str,
        bindings: list[tuple[str, str]],
        pc_count: int,
        shared_arrays: list[tuple[str, str, int]],
    ) -> None:
        self.name = name
        self._next_id = 1
        self.pre_decs: list[int] = []
        self.decs: list[int] = []
        self.types_consts: list[int] = []
        self.func_vars: list[int] = []
        self.body: list[int] = []

        self._const_u32: dict[int, int] = {}
        self._const_i32: dict[int, int] = {}
        self._const_f32: dict[int, int] = {}
        self._const_bool: dict[bool, int] = {}

        # Core IDs
        self.glsl_id = self.new_id()
        self.void_t = self.new_id()
        self.bool_t = self.new_id()
        self.u32_t = self.new_id()
        self.i32_t = self.new_id()
        self.f32_t = self.new_id()
        self.v2f32_t = self.new_id()
        self.v3u32_t = self.new_id()
        self.fn_void_t = self.new_id()

        self.ptr_in_v3u32 = self.new_id()
        self.var_lid = self.new_id()
        self.var_wid = self.new_id()

        self.ptr_fn_types: dict[str, int] = {}
        self.elem_types: dict[str, int] = {}
        self.ssbo_vars: dict[int, tuple[str, int]] = {}
        self.ptr_ssbo_elem: dict[str, int] = {}
        self.wg_vars: dict[str, tuple[str, int]] = {}
        self.ptr_wg_elem: dict[str, int] = {}

        self.pc_count = pc_count
        self.var_pc: int | None = None
        self.ptr_pc_u32: int | None = None

        self.main_id = self.new_id()
        self.entry_label = self.new_id()

        self._init_module(bindings, pc_count, shared_arrays)

    def new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def _init_module(
        self,
        bindings: list[tuple[str, str]],
        pc_count: int,
        shared_arrays: list[tuple[str, str, int]],
    ) -> None:
        self.pre_decs += inst(OP_CAPABILITY, CAP_SHADER)
        self.pre_decs += inst(OP_EXT_INST_IMPORT, self.glsl_id, *pack_str("GLSL.std.450"))
        self.pre_decs += inst(OP_MEMORY_MODEL, ADDR_LOGICAL, MEM_GLSL450)
        self.pre_decs += inst(
            OP_ENTRY_POINT,
            EXEC_MODEL_GLCOMPUTE,
            self.main_id,
            *pack_str("main"),
            self.var_lid,
            self.var_wid,
        )
        self.pre_decs += inst(
            OP_EXECUTION_MODE, self.main_id, EXEC_MODE_LOCALSIZE, LOCAL_SIZE_X, 1, 1
        )

        # Core types
        self.types_consts += inst(OP_TYPE_VOID, self.void_t)
        self.types_consts += inst(OP_TYPE_BOOL, self.bool_t)
        self.types_consts += inst(OP_TYPE_INT, self.u32_t, 32, 0)
        self.types_consts += inst(OP_TYPE_INT, self.i32_t, 32, 1)
        self.types_consts += inst(OP_TYPE_FLOAT, self.f32_t, 32)
        self.types_consts += inst(OP_TYPE_VECTOR, self.v2f32_t, self.f32_t, 2)
        self.types_consts += inst(OP_TYPE_VECTOR, self.v3u32_t, self.u32_t, 3)
        self.types_consts += inst(OP_TYPE_FUNCTION, self.fn_void_t, self.void_t)

        self.elem_types = {
            "f32": self.f32_t,
            "u32": self.u32_t,
            "i32": self.i32_t,
            "bool": self.bool_t,
        }

        # Pre-emit array length constants before array types
        for _, _, length in shared_arrays:
            self.cu32(length)

        # SSBO types (emit only kinds used by bindings)
        used_ssbo_kinds: list[str] = []
        for _, kind in bindings:
            if kind not in used_ssbo_kinds:
                used_ssbo_kinds.append(kind)
        ssbo_ptr_struct: dict[str, int] = {}
        for kind in used_ssbo_kinds:
            rt_t = self.new_id()
            st_t = self.new_id()
            ptr_st_t = self.new_id()
            ptr_el_t = self.new_id()
            self.decs += inst(OP_DECORATE, rt_t, DEC_ARRAY_STRIDE, 4)
            self.decs += inst(OP_DECORATE, st_t, DEC_BLOCK)
            self.decs += inst(OP_MEMBER_DECORATE, st_t, 0, DEC_OFFSET, 0)
            self.types_consts += inst(OP_TYPE_RUNTIME_ARRAY, rt_t, self.elem_types[kind])
            self.types_consts += inst(OP_TYPE_STRUCT, st_t, rt_t)
            self.types_consts += inst(OP_TYPE_POINTER, ptr_st_t, SC_STORAGE_BUFFER, st_t)
            self.types_consts += inst(OP_TYPE_POINTER, ptr_el_t, SC_STORAGE_BUFFER, self.elem_types[kind])
            ssbo_ptr_struct[kind] = ptr_st_t
            self.ptr_ssbo_elem[kind] = ptr_el_t

        for idx, (_, kind) in enumerate(bindings):
            vid = self.new_id()
            self.decs += inst(OP_DECORATE, vid, DEC_DESCRIPTOR_SET, 0)
            self.decs += inst(OP_DECORATE, vid, DEC_BINDING, idx)
            self.types_consts += inst(OP_VARIABLE, ssbo_ptr_struct[kind], vid, SC_STORAGE_BUFFER)
            self.ssbo_vars[idx] = (kind, vid)

        # Push constants (pc_count x u32)
        if pc_count > 0:
            pc_st = self.new_id()
            ptr_pc_st = self.new_id()
            self.ptr_pc_u32 = self.new_id()
            self.var_pc = self.new_id()
            self.decs += inst(OP_DECORATE, pc_st, DEC_BLOCK)
            for m_idx in range(pc_count):
                self.decs += inst(OP_MEMBER_DECORATE, pc_st, m_idx, DEC_OFFSET, m_idx * 4)
            self.types_consts += inst(OP_TYPE_STRUCT, pc_st, *([self.u32_t] * pc_count))
            self.types_consts += inst(OP_TYPE_POINTER, ptr_pc_st, SC_PUSH_CONSTANT, pc_st)
            self.types_consts += inst(OP_TYPE_POINTER, self.ptr_pc_u32, SC_PUSH_CONSTANT, self.u32_t)
            self.types_consts += inst(OP_VARIABLE, ptr_pc_st, self.var_pc, SC_PUSH_CONSTANT)

        # Workgroup shared arrays
        arr_cache: dict[tuple[str, int], tuple[int, int]] = {}
        for arr_name, kind, length in shared_arrays:
            if kind not in self.ptr_wg_elem:
                p_el = self.new_id()
                self.types_consts += inst(OP_TYPE_POINTER, p_el, SC_WORKGROUP, self.elem_types[kind])
                self.ptr_wg_elem[kind] = p_el
            key = (kind, length)
            if key not in arr_cache:
                arr_t = self.new_id()
                ptr_arr_t = self.new_id()
                self.types_consts += inst(OP_TYPE_ARRAY, arr_t, self.elem_types[kind], self.cu32(length))
                self.types_consts += inst(OP_TYPE_POINTER, ptr_arr_t, SC_WORKGROUP, arr_t)
                arr_cache[key] = (arr_t, ptr_arr_t)
            _, ptr_arr_t = arr_cache[key]
            vid = self.new_id()
            self.types_consts += inst(OP_VARIABLE, ptr_arr_t, vid, SC_WORKGROUP)
            self.wg_vars[arr_name] = (kind, vid)

        # BuiltIn input variables
        self.decs += inst(OP_DECORATE, self.var_lid, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID)
        self.decs += inst(OP_DECORATE, self.var_wid, DEC_BUILTIN, BUILTIN_WORKGROUP_ID)
        self.types_consts += inst(OP_TYPE_POINTER, self.ptr_in_v3u32, SC_INPUT, self.v3u32_t)
        self.types_consts += inst(OP_VARIABLE, self.ptr_in_v3u32, self.var_lid, SC_INPUT)
        self.types_consts += inst(OP_VARIABLE, self.ptr_in_v3u32, self.var_wid, SC_INPUT)

        # Function pointer types
        for kind in ("u32", "i32", "f32", "bool"):
            p_fn = self.new_id()
            self.types_consts += inst(OP_TYPE_POINTER, p_fn, SC_FUNCTION, self.elem_types[kind])
            self.ptr_fn_types[kind] = p_fn

    # ---- Constants ----

    def cu32(self, v: int) -> int:
        v &= 0xFFFFFFFF
        if v not in self._const_u32:
            cid = self.new_id()
            self._const_u32[v] = cid
            self.types_consts += inst(OP_CONSTANT, self.u32_t, cid, v)
        return self._const_u32[v]

    def ci32(self, v: int) -> int:
        uv = v & 0xFFFFFFFF
        if uv not in self._const_i32:
            cid = self.new_id()
            self._const_i32[uv] = cid
            self.types_consts += inst(OP_CONSTANT, self.i32_t, cid, uv)
        return self._const_i32[uv]

    def cf32(self, v: float) -> int:
        bits = f32_to_u32(v)
        if bits not in self._const_f32:
            cid = self.new_id()
            self._const_f32[bits] = cid
            self.types_consts += inst(OP_CONSTANT, self.f32_t, cid, bits)
        return self._const_f32[bits]

    def cbool(self, v: bool) -> int:
        v = bool(v)
        if v not in self._const_bool:
            cid = self.new_id()
            self._const_bool[v] = cid
            self.types_consts += inst(OP_CONSTANT_TRUE if v else OP_CONSTANT_FALSE, self.bool_t, cid)
        return self._const_bool[v]

    # ---- Function Variables & Memory Ops ----

    def var_u32(self, init: int | None = None) -> int:
        vid = self.new_id()
        self.func_vars += inst(OP_VARIABLE, self.ptr_fn_types["u32"], vid, SC_FUNCTION)
        if init is not None:
            self.store(vid, init)
        return vid

    def var_f32(self, init: int | None = None) -> int:
        vid = self.new_id()
        self.func_vars += inst(OP_VARIABLE, self.ptr_fn_types["f32"], vid, SC_FUNCTION)
        if init is not None:
            self.store(vid, init)
        return vid

    def load(self, ty: int, ptr: int) -> int:
        r = self.new_id()
        self.body += inst(OP_LOAD, ty, r, ptr)
        return r

    def store(self, ptr: int, val: int) -> None:
        self.body += inst(OP_STORE, ptr, val)

    def access(self, ptr_ty: int, base: int, *indices: int) -> int:
        r = self.new_id()
        self.body += inst(OP_ACCESS_CHAIN, ptr_ty, r, base, *indices)
        return r

    def read_pc(self, member_idx: int) -> int:
        assert self.var_pc is not None and self.ptr_pc_u32 is not None
        p = self.access(self.ptr_pc_u32, self.var_pc, self.cu32(member_idx))
        return self.load(self.u32_t, p)

    def read_ssbo_f32(self, binding: int, idx: int) -> int:
        kind, vid = self.ssbo_vars[binding]
        assert kind == "f32"
        p = self.access(self.ptr_ssbo_elem["f32"], vid, self.cu32(0), idx)
        return self.load(self.f32_t, p)

    def write_ssbo_f32(self, binding: int, idx: int, val: int) -> None:
        kind, vid = self.ssbo_vars[binding]
        assert kind == "f32"
        p = self.access(self.ptr_ssbo_elem["f32"], vid, self.cu32(0), idx)
        self.store(p, val)

    def read_ssbo_u32(self, binding: int, idx: int) -> int:
        kind, vid = self.ssbo_vars[binding]
        assert kind == "u32"
        p = self.access(self.ptr_ssbo_elem["u32"], vid, self.cu32(0), idx)
        return self.load(self.u32_t, p)

    def write_ssbo_u32(self, binding: int, idx: int, val: int) -> None:
        kind, vid = self.ssbo_vars[binding]
        assert kind == "u32"
        p = self.access(self.ptr_ssbo_elem["u32"], vid, self.cu32(0), idx)
        self.store(p, val)

    def read_wg_f32(self, arr_name: str, idx: int) -> int:
        kind, vid = self.wg_vars[arr_name]
        assert kind == "f32"
        p = self.access(self.ptr_wg_elem["f32"], vid, idx)
        return self.load(self.f32_t, p)

    def write_wg_f32(self, arr_name: str, idx: int, val: int) -> None:
        kind, vid = self.wg_vars[arr_name]
        assert kind == "f32"
        p = self.access(self.ptr_wg_elem["f32"], vid, idx)
        self.store(p, val)

    def read_wg_u32(self, arr_name: str, idx: int) -> int:
        kind, vid = self.wg_vars[arr_name]
        assert kind == "u32"
        p = self.access(self.ptr_wg_elem["u32"], vid, idx)
        return self.load(self.u32_t, p)

    def write_wg_u32(self, arr_name: str, idx: int, val: int) -> None:
        kind, vid = self.wg_vars[arr_name]
        assert kind == "u32"
        p = self.access(self.ptr_wg_elem["u32"], vid, idx)
        self.store(p, val)

    # ---- Arithmetic / Logical / Extended Ops ----

    def _bin(self, op: int, ty: int, a: int, b: int) -> int:
        r = self.new_id()
        self.body += inst(op, ty, r, a, b)
        return r

    def _un(self, op: int, ty: int, a: int) -> int:
        r = self.new_id()
        self.body += inst(op, ty, r, a)
        return r

    def _ext(self, ty: int, ext_op: int, *args: int) -> int:
        r = self.new_id()
        self.body += inst(OP_EXT_INST, ty, r, self.glsl_id, ext_op, *args)
        return r

    def add(self, a: int, b: int) -> int:
        return self._bin(OP_IADD, self.u32_t, a, b)

    def sub(self, a: int, b: int) -> int:
        return self._bin(OP_ISUB, self.u32_t, a, b)

    def mul(self, a: int, b: int) -> int:
        return self._bin(OP_IMUL, self.u32_t, a, b)

    def udiv(self, a: int, b: int) -> int:
        return self._bin(OP_UDIV, self.u32_t, a, b)

    def umod(self, a: int, b: int) -> int:
        return self._bin(OP_UMOD, self.u32_t, a, b)

    def shl(self, a: int, b: int) -> int:
        return self._bin(OP_SHL, self.u32_t, a, b)

    def shr(self, a: int, b: int) -> int:
        return self._bin(OP_SHR_LOGICAL, self.u32_t, a, b)

    def ashr_i32(self, a: int, b: int) -> int:
        return self._bin(OP_SHR_ARITH, self.i32_t, a, b)

    def bor(self, a: int, b: int) -> int:
        return self._bin(OP_BITWISE_OR, self.u32_t, a, b)

    def band(self, a: int, b: int) -> int:
        return self._bin(OP_BITWISE_AND, self.u32_t, a, b)

    def fadd(self, a: int, b: int) -> int:
        return self._bin(OP_FADD, self.f32_t, a, b)

    def fsub(self, a: int, b: int) -> int:
        return self._bin(OP_FSUB, self.f32_t, a, b)

    def fmul(self, a: int, b: int) -> int:
        return self._bin(OP_FMUL, self.f32_t, a, b)

    def fdiv(self, a: int, b: int) -> int:
        return self._bin(OP_FDIV, self.f32_t, a, b)

    def fneg(self, a: int) -> int:
        return self._un(OP_FNEGATE, self.f32_t, a)

    def ult(self, a: int, b: int) -> int:
        return self._bin(OP_ULESS_THAN, self.bool_t, a, b)

    def ulte(self, a: int, b: int) -> int:
        return self._bin(OP_ULESS_THAN_EQUAL, self.bool_t, a, b)

    def ugt(self, a: int, b: int) -> int:
        return self._bin(OP_UGREATER_THAN, self.bool_t, a, b)

    def ugte(self, a: int, b: int) -> int:
        return self._bin(OP_UGREATER_THAN_EQUAL, self.bool_t, a, b)

    def ieq(self, a: int, b: int) -> int:
        return self._bin(OP_IEQUAL, self.bool_t, a, b)

    def ine(self, a: int, b: int) -> int:
        return self._bin(OP_INOT_EQUAL, self.bool_t, a, b)

    def flt(self, a: int, b: int) -> int:
        return self._bin(OP_F_ORD_LESS_THAN, self.bool_t, a, b)

    def fgt(self, a: int, b: int) -> int:
        return self._bin(OP_F_ORD_GREATER_THAN, self.bool_t, a, b)

    def feq(self, a: int, b: int) -> int:
        return self._bin(OP_F_ORD_EQUAL, self.bool_t, a, b)

    def is_nan(self, x: int) -> int:
        return self._un(OP_IS_NAN, self.bool_t, x)

    def land(self, a: int, b: int) -> int:
        return self._bin(OP_LOGICAL_AND, self.bool_t, a, b)

    def lor(self, a: int, b: int) -> int:
        return self._bin(OP_LOGICAL_OR, self.bool_t, a, b)

    def lnot(self, a: int) -> int:
        return self._un(OP_LOGICAL_NOT, self.bool_t, a)

    def select(self, ty: int, cond: int, tval: int, fval: int) -> int:
        r = self.new_id()
        self.body += inst(OP_SELECT, ty, r, cond, tval, fval)
        return r

    def bitcast(self, ty: int, a: int) -> int:
        return self._un(OP_BITCAST, ty, a)

    def u2f(self, a: int) -> int:
        return self._un(OP_CONVERT_UTOF, self.f32_t, a)

    def s2f(self, a: int) -> int:
        return self._un(OP_CONVERT_STOF, self.f32_t, a)

    def f2s(self, a: int) -> int:
        return self._un(OP_CONVERT_FTOS, self.i32_t, a)

    def extract(self, ty: int, vec: int, idx: int) -> int:
        r = self.new_id()
        self.body += inst(OP_COMPOSITE_EXTRACT, ty, r, vec, idx)
        return r

    def unpack_half2x16(self, u32_val: int) -> tuple[int, int]:
        v = self._ext(self.v2f32_t, GLSL_UNPACK_HALF2X16, u32_val)
        return (self.extract(self.f32_t, v, 0), self.extract(self.f32_t, v, 1))

    def round_even(self, x: int) -> int:
        return self._ext(self.f32_t, GLSL_ROUND_EVEN, x)

    def fabs(self, x: int) -> int:
        return self._ext(self.f32_t, GLSL_FABS, x)

    def sin(self, x: int) -> int:
        return self._ext(self.f32_t, GLSL_SIN, x)

    def cos(self, x: int) -> int:
        return self._ext(self.f32_t, GLSL_COS, x)

    def tanh(self, x: int) -> int:
        return self._ext(self.f32_t, GLSL_TANH, x)

    def exp(self, x: int) -> int:
        return self._ext(self.f32_t, GLSL_EXP, x)

    def sqrt(self, x: int) -> int:
        return self._ext(self.f32_t, GLSL_SQRT, x)

    def fmin(self, a: int, b: int) -> int:
        return self._ext(self.f32_t, GLSL_FMIN, a, b)

    def fmax(self, a: int, b: int) -> int:
        return self._ext(self.f32_t, GLSL_FMAX, a, b)

    def fclamp(self, x: int, lo: int, hi: int) -> int:
        return self._ext(self.f32_t, GLSL_FCLAMP, x, lo, hi)

    def barrier(self) -> None:
        self.body += inst(OP_CONTROL_BARRIER, self.cu32(2), self.cu32(2), self.cu32(0x108))

    # ---- Control Flow ----

    def label(self, lid: int) -> None:
        self.body += inst(OP_LABEL, lid)

    def branch(self, target: int) -> None:
        self.body += inst(OP_BRANCH, target)

    def cond_branch(self, cond: int, t_lbl: int, f_lbl: int) -> None:
        self.body += inst(OP_BRANCH_COND, cond, t_lbl, f_lbl)

    def selection_merge(self, merge_lbl: int) -> None:
        self.body += inst(OP_SELECTION_MERGE, merge_lbl, 0)

    def loop_merge(self, merge_lbl: int, cont_lbl: int) -> None:
        self.body += inst(OP_LOOP_MERGE, merge_lbl, cont_lbl, 0)

    def if_then(self, cond: int, then_fn: Callable[[], None]) -> None:
        then_lbl = self.new_id()
        merge_lbl = self.new_id()
        self.selection_merge(merge_lbl)
        self.cond_branch(cond, then_lbl, merge_lbl)
        self.label(then_lbl)
        then_fn()
        self.branch(merge_lbl)
        self.label(merge_lbl)

    def if_else(self, cond: int, then_fn: Callable[[], None], else_fn: Callable[[], None]) -> None:
        then_lbl = self.new_id()
        else_lbl = self.new_id()
        merge_lbl = self.new_id()
        self.selection_merge(merge_lbl)
        self.cond_branch(cond, then_lbl, else_lbl)
        self.label(then_lbl)
        then_fn()
        self.branch(merge_lbl)
        self.label(else_lbl)
        else_fn()
        self.branch(merge_lbl)
        self.label(merge_lbl)

    def for_loop(self, start: int, end: int, step: int, body_fn: Callable[[int], None]) -> None:
        idx_var = self.var_u32(start)
        hdr = self.new_id()
        body = self.new_id()
        cont = self.new_id()
        merge = self.new_id()
        self.branch(hdr)
        self.label(hdr)
        cur = self.load(self.u32_t, idx_var)
        cond = self.ult(cur, end)
        self.loop_merge(merge, cont)
        self.cond_branch(cond, body, merge)
        self.label(body)
        body_fn(cur)
        self.branch(cont)
        self.label(cont)
        nxt = self.add(self.load(self.u32_t, idx_var), step)
        self.store(idx_var, nxt)
        self.branch(hdr)
        self.label(merge)

    def while_gt0(
        self, var_ptr: int, body_fn: Callable[[int], None], update_fn: Callable[[int], int]
    ) -> None:
        hdr = self.new_id()
        body = self.new_id()
        cont = self.new_id()
        merge = self.new_id()
        self.branch(hdr)
        self.label(hdr)
        cur = self.load(self.u32_t, var_ptr)
        cond = self.ine(cur, self.cu32(0))
        self.loop_merge(merge, cont)
        self.cond_branch(cond, body, merge)
        self.label(body)
        body_fn(cur)
        self.branch(cont)
        self.label(cont)
        nxt = update_fn(self.load(self.u32_t, var_ptr))
        self.store(var_ptr, nxt)
        self.branch(hdr)
        self.label(merge)

    def switch_cases(self, selector: int, cases: list[tuple[int, Callable[[], None]]]) -> None:
        merge_lbl = self.new_id()
        default_lbl = self.new_id()
        case_pairs: list[tuple[int, int, Callable[[], None]]] = []
        sw_args: list[int] = []
        for val, fn in cases:
            lbl = self.new_id()
            case_pairs.append((val, lbl, fn))
            sw_args.extend((val, lbl))
        self.selection_merge(merge_lbl)
        self.body += inst(OP_SWITCH, selector, default_lbl, *sw_args)
        for _, lbl, fn in case_pairs:
            self.label(lbl)
            fn()
            self.branch(merge_lbl)
        self.label(default_lbl)
        self.branch(merge_lbl)
        self.label(merge_lbl)

    def ids(self) -> tuple[int, int, int]:
        """Returns (lid_x, wg_x, wg_y)."""
        lid_v3 = self.load(self.v3u32_t, self.var_lid)
        lid = self.extract(self.u32_t, lid_v3, 0)
        wid_v3 = self.load(self.v3u32_t, self.var_wid)
        wg_x = self.extract(self.u32_t, wid_v3, 0)
        wg_y = self.extract(self.u32_t, wid_v3, 1)
        return lid, wg_x, wg_y

    def finalize(self) -> list[int]:
        words: list[int] = [
            PRISM_SPIRV_MAGIC,
            PRISM_SPIRV_VERSION_1_3,
            0,
            self._next_id,
            0,
        ]
        words.extend(self.pre_decs)
        words.extend(self.decs)
        words.extend(self.types_consts)
        words.extend(inst(OP_FUNCTION, self.void_t, self.main_id, 0, self.fn_void_t))
        words.extend(inst(OP_LABEL, self.entry_label))
        words.extend(self.func_vars)
        words.extend(self.body)
        words.extend(inst(OP_FUNCTION_END))
        return words


# ---------------------------------------------------------------------------
# Shared Kernel Building Blocks
# ---------------------------------------------------------------------------


def emit_tree_reduce_f32(
    b: GraphSpvBuilder, arr_name: str, lid: int, local_val: int, combine_fn: Callable[[int, int], int]
) -> int:
    """Writes local_val to shared arr_name[lid], performs uniform 32-lane tree reduction, returns arr_name[0]."""
    b.write_wg_f32(arr_name, lid, local_val)
    b.barrier()
    stride_var = b.var_u32(b.cu32(16))

    def step(stride: int) -> None:
        def do_combine() -> None:
            a = b.read_wg_f32(arr_name, lid)
            c = b.read_wg_f32(arr_name, b.add(lid, stride))
            b.write_wg_f32(arr_name, lid, combine_fn(a, c))

        b.if_then(b.ult(lid, stride), do_combine)
        b.barrier()

    b.while_gt0(stride_var, step, lambda cur: b.shr(cur, b.cu32(1)))
    return b.read_wg_f32(arr_name, b.cu32(0))


def emit_safe_tanh(b: GraphSpvBuilder, x: int) -> int:
    return b.tanh(b.fclamp(x, b.cf32(-20.0), b.cf32(20.0)))


def emit_safe_sigmoid(b: GraphSpvBuilder, x: int) -> int:
    c = b.fclamp(x, b.cf32(-80.0), b.cf32(80.0))
    sig = b.fdiv(b.cf32(1.0), b.fadd(b.cf32(1.0), b.exp(b.fneg(c))))
    return b.select(b.f32_t, b.flt(x, b.cf32(-80.0)), b.cf32(0.0), sig)


def emit_quantize_i8x4_word(b: GraphSpvBuilder, vals: tuple[int, int, int, int], inv_scale: int) -> int:
    """Quantizes 4 f32 values to signed int8 [-127, 127] and packs little-endian into u32."""
    packed = b.cu32(0)
    for k, val in enumerate(vals):
        qf = b.round_even(b.fclamp(b.fmul(val, inv_scale), b.cf32(-127.0), b.cf32(127.0)))
        qi = b.f2s(qf)
        qb = b.band(b.bitcast(b.u32_t, qi), b.cu32(0xFF))
        if k > 0:
            qb = b.shl(qb, b.cu32(k * 8))
        packed = qb if k == 0 else b.bor(packed, qb)
    return packed


def emit_unpack_i8x4_f32(b: GraphSpvBuilder, word: int) -> tuple[int, int, int, int]:
    """Unpacks 4 signed int8 bytes from a u32 word via arithmetic right shift."""
    out: list[int] = []
    for k in range(4):
        sh_left = (3 - k) * 8
        shifted = b.shl(word, b.cu32(sh_left)) if sh_left > 0 else word
        s32 = b.ashr_i32(b.bitcast(b.i32_t, shifted), b.ci32(24))
        out.append(b.s2f(s32))
    return (out[0], out[1], out[2], out[3])


# ---------------------------------------------------------------------------
# 7 Graph Kernel Builders
# ---------------------------------------------------------------------------


def build_embed_f16() -> list[int]:
    """1. F16 Embedding lookup -> F32 activation."""
    b = GraphSpvBuilder(
        "embed_f16",
        bindings=[("embed_f16", "u32"), ("token_ids", "u32"), ("out_x", "f32"), ("step_params", "u32")],
        pc_count=5,
        shared_arrays=[],
    )
    lid, wg_x, wg_y = b.ids()
    hidden_size = b.read_pc(0)
    vocab_size = b.read_pc(1)
    use_token_ids = b.read_pc(2)
    embed_scale_bits = b.read_pc(3)

    pair = b.add(b.mul(wg_x, b.cu32(LOCAL_SIZE_X)), lid)
    half_h = b.shr(hidden_size, b.cu32(1))

    def in_bounds() -> None:
        tok_var = b.var_u32()
        b.if_else(
            b.ine(use_token_ids, b.cu32(0)),
            lambda: b.store(tok_var, b.read_ssbo_u32(1, wg_y)),
            lambda: b.store(tok_var, b.read_ssbo_u32(3, b.cu32(0))),
        )
        tok = b.load(b.u32_t, tok_var)
        raw_scale = b.bitcast(b.f32_t, embed_scale_bits)
        scale = b.select(b.f32_t, b.fgt(raw_scale, b.cf32(0.0)), raw_scale, b.cf32(1.0))

        o0_var = b.var_f32(b.cf32(0.0))
        o1_var = b.var_f32(b.cf32(0.0))

        def valid_tok() -> None:
            word_idx = b.add(b.mul(tok, half_h), pair)
            packed = b.read_ssbo_u32(0, word_idx)
            v0, v1 = b.unpack_half2x16(packed)
            b.store(o0_var, b.fmul(v0, scale))
            b.store(o1_var, b.fmul(v1, scale))

        b.if_then(b.ult(tok, vocab_size), valid_tok)
        out_base = b.add(b.mul(wg_y, hidden_size), b.shl(pair, b.cu32(1)))
        b.write_ssbo_f32(2, out_base, b.load(b.f32_t, o0_var))
        b.write_ssbo_f32(2, b.add(out_base, b.cu32(1)), b.load(b.f32_t, o1_var))

    b.if_then(b.ult(pair, half_h), in_bounds)
    b.body += inst(OP_RETURN)
    return b.finalize()


def build_rmsnorm() -> list[int]:
    """2. General 2D RMSNorm (shared/cyclic weight, optional stride, unit-weight V-norm, in-place safe)."""
    b = GraphSpvBuilder(
        "rmsnorm",
        bindings=[("in_x", "f32"), ("weight", "f32"), ("out_y", "f32")],
        pc_count=6,
        shared_arrays=[("red_sh", "f32", LOCAL_SIZE_X)],
    )
    lid, wg_x, _ = b.ids()
    num_rows = b.read_pc(0)
    dim = b.read_pc(1)
    eps = b.bitcast(b.f32_t, b.read_pc(2))
    w_mod_rows = b.read_pc(3)
    row_stride = b.read_pc(4)
    flags = b.read_pc(5)

    def in_bounds() -> None:
        stride = b.select(b.u32_t, b.ieq(row_stride, b.cu32(0)), dim, row_stride)
        row_base = b.mul(wg_x, stride)
        w_base_var = b.var_u32(b.cu32(0))
        b.if_then(
            b.ine(w_mod_rows, b.cu32(0)),
            lambda: b.store(w_base_var, b.mul(b.umod(wg_x, w_mod_rows), dim)),
        )
        w_base = b.load(b.u32_t, w_base_var)

        ss_var = b.var_f32(b.cf32(0.0))

        def sum_step(col: int) -> None:
            v = b.read_ssbo_f32(0, b.add(row_base, col))
            b.store(ss_var, b.fadd(b.load(b.f32_t, ss_var), b.fmul(v, v)))

        b.for_loop(lid, dim, b.cu32(LOCAL_SIZE_X), sum_step)
        total_ss = emit_tree_reduce_f32(b, "red_sh", lid, b.load(b.f32_t, ss_var), b.fadd)
        mean_sq = b.fdiv(total_ss, b.u2f(dim))
        inv_rms = b.fdiv(b.cf32(1.0), b.sqrt(b.fadd(mean_sq, eps)))
        skip_w = b.ine(b.band(flags, b.cu32(1)), b.cu32(0))

        def write_step(col: int) -> None:
            v = b.fmul(b.read_ssbo_f32(0, b.add(row_base, col)), inv_rms)
            val_var = b.var_f32(v)
            b.if_then(
                b.lnot(skip_w),
                lambda: b.store(
                    val_var,
                    b.fmul(b.load(b.f32_t, val_var), b.read_ssbo_f32(1, b.add(w_base, col))),
                ),
            )
            b.write_ssbo_f32(2, b.add(row_base, col), b.load(b.f32_t, val_var))

        b.for_loop(lid, dim, b.cu32(LOCAL_SIZE_X), write_step)

    b.if_then(b.land(b.ult(wg_x, num_rows), b.ugt(dim, b.cu32(0))), in_bounds)
    b.body += inst(OP_RETURN)
    return b.finalize()


def build_rope_kv8() -> list[int]:
    """3. Q/K RoPE + online K/V KV8 quantize & pack (NeoX/Interleaved/Partial/NoPE/V-Norm)."""
    b = GraphSpvBuilder(
        "rope_kv8",
        bindings=[
            ("q_buf", "f32"),
            ("k_buf", "f32"),
            ("v_buf", "f32"),
            ("inv_freq", "f32"),
            ("kv_k_i8", "u32"),
            ("kv_k_scale", "f32"),
            ("kv_v_i8", "u32"),
            ("kv_v_scale", "f32"),
            ("step_params", "u32"),
        ],
        pc_count=8,
        shared_arrays=[("vec_sh", "f32", 512), ("red_sh", "f32", LOCAL_SIZE_X)],
    )
    lid, wg_x, wg_y = b.ids()
    num_q_heads = b.read_pc(0)
    num_kv_heads = b.read_pc(1)
    head_dim = b.read_pc(2)
    rot_dim = b.read_pc(3)
    flags = b.read_pc(4)
    eps = b.bitcast(b.f32_t, b.read_pc(5))
    max_seq_len = b.read_pc(6)
    kv_layer_offset_elems = b.read_pc(7)

    total_heads = b.add(num_q_heads, num_kv_heads)

    def in_bounds() -> None:
        start_pos = b.read_ssbo_u32(8, b.cu32(1))
        pos = b.add(start_pos, wg_y)
        pos_f = b.u2f(pos)

        eff_rot = b.select(b.u32_t, b.ult(rot_dim, head_dim), rot_dim, head_dim)
        half_r = b.shr(eff_rot, b.cu32(1))
        is_interleaved = b.ine(b.band(flags, b.cu32(1)), b.cu32(0))
        do_vnorm = b.ine(b.band(flags, b.cu32(2)), b.cu32(0))
        is_prop = b.ine(b.band(flags, b.cu32(4)), b.cu32(0))
        pair_stride = b.select(b.u32_t, is_prop, b.shr(head_dim, b.cu32(1)), half_r)

        def emit_rope_pairs(apply_fn: Callable[[int, int, int, int], None]) -> None:
            def do_rope() -> None:
                def pair_step(p: int) -> None:
                    freq = b.read_ssbo_f32(3, p)
                    angle = b.fmul(pos_f, freq)
                    c = b.cos(angle)
                    s = b.sin(angle)
                    idx0 = b.select(b.u32_t, is_interleaved, b.shl(p, b.cu32(1)), p)
                    idx1 = b.select(
                        b.u32_t,
                        is_interleaved,
                        b.add(b.shl(p, b.cu32(1)), b.cu32(1)),
                        b.add(p, pair_stride),
                    )
                    apply_fn(idx0, idx1, c, s)

                b.for_loop(lid, half_r, b.cu32(LOCAL_SIZE_X), pair_step)

            b.if_then(b.ugt(half_r, b.cu32(0)), do_rope)

        def on_q() -> None:
            q_base = b.mul(b.add(b.mul(wg_y, num_q_heads), wg_x), head_dim)

            def apply_q(idx0: int, idx1: int, c: int, s: int) -> None:
                p0 = b.add(q_base, idx0)
                p1 = b.add(q_base, idx1)
                x0 = b.read_ssbo_f32(0, p0)
                x1 = b.read_ssbo_f32(0, p1)
                nx0 = b.fsub(b.fmul(x0, c), b.fmul(x1, s))
                nx1 = b.fadd(b.fmul(x0, s), b.fmul(x1, c))
                b.write_ssbo_f32(0, p0, nx0)
                b.write_ssbo_f32(0, p1, nx1)

            emit_rope_pairs(apply_q)

        def on_kv() -> None:
            kh = b.sub(wg_x, num_q_heads)
            k_base = b.mul(b.add(b.mul(wg_y, num_kv_heads), kh), head_dim)

            # Stage K into vec_sh so RoPE + absmax + 4-way pack have zero SSBO hazard
            def load_k(d: int) -> None:
                b.write_wg_f32("vec_sh", d, b.read_ssbo_f32(1, b.add(k_base, d)))

            b.for_loop(lid, head_dim, b.cu32(LOCAL_SIZE_X), load_k)
            b.barrier()

            def apply_k(idx0: int, idx1: int, c: int, s: int) -> None:
                x0 = b.read_wg_f32("vec_sh", idx0)
                x1 = b.read_wg_f32("vec_sh", idx1)
                nx0 = b.fsub(b.fmul(x0, c), b.fmul(x1, s))
                nx1 = b.fadd(b.fmul(x0, s), b.fmul(x1, c))
                b.write_wg_f32("vec_sh", idx0, nx0)
                b.write_wg_f32("vec_sh", idx1, nx1)
                b.write_ssbo_f32(1, b.add(k_base, idx0), nx0)
                b.write_ssbo_f32(1, b.add(k_base, idx1), nx1)

            emit_rope_pairs(apply_k)
            b.barrier()

            def write_kv_cache() -> None:
                head_words = b.shr(head_dim, b.cu32(2))
                slot_head = b.add(b.mul(pos, num_kv_heads), kh)
                word_off = b.add(
                    b.shr(kv_layer_offset_elems, b.cu32(2)), b.mul(slot_head, head_words)
                )
                scale_off = b.add(b.udiv(kv_layer_offset_elems, head_dim), slot_head)

                def quant_pack_vec_sh(i8_binding: int, scale_binding: int) -> None:
                    amax_var = b.var_f32(b.cf32(0.0))

                    def amax_step(d: int) -> None:
                        av = b.fabs(b.read_wg_f32("vec_sh", d))
                        b.store(amax_var, b.fmax(b.load(b.f32_t, amax_var), av))

                    b.for_loop(lid, head_dim, b.cu32(LOCAL_SIZE_X), amax_step)
                    g_amax = emit_tree_reduce_f32(
                        b, "red_sh", lid, b.load(b.f32_t, amax_var), b.fmax
                    )
                    scale = b.fmax(b.fdiv(g_amax, b.cf32(127.0)), b.cf32(1e-8))
                    inv_scale = b.fdiv(b.cf32(1.0), scale)
                    b.if_then(
                        b.ieq(lid, b.cu32(0)),
                        lambda: b.write_ssbo_f32(scale_binding, scale_off, scale),
                    )

                    def pack_step(w: int) -> None:
                        d4 = b.shl(w, b.cu32(2))
                        vals = (
                            b.read_wg_f32("vec_sh", d4),
                            b.read_wg_f32("vec_sh", b.add(d4, b.cu32(1))),
                            b.read_wg_f32("vec_sh", b.add(d4, b.cu32(2))),
                            b.read_wg_f32("vec_sh", b.add(d4, b.cu32(3))),
                        )
                        packed = emit_quantize_i8x4_word(b, vals, inv_scale)
                        b.write_ssbo_u32(i8_binding, b.add(word_off, w), packed)

                    b.for_loop(lid, head_words, b.cu32(LOCAL_SIZE_X), pack_step)

                # Quantize & store K
                quant_pack_vec_sh(4, 5)
                b.barrier()

                # Load V into vec_sh
                def load_v(d: int) -> None:
                    b.write_wg_f32("vec_sh", d, b.read_ssbo_f32(2, b.add(k_base, d)))

                b.for_loop(lid, head_dim, b.cu32(LOCAL_SIZE_X), load_v)
                b.barrier()

                # Optional unit-weight V-Norm
                def apply_vnorm() -> None:
                    vss_var = b.var_f32(b.cf32(0.0))

                    def vss_step(d: int) -> None:
                        vv = b.read_wg_f32("vec_sh", d)
                        b.store(vss_var, b.fadd(b.load(b.f32_t, vss_var), b.fmul(vv, vv)))

                    b.for_loop(lid, head_dim, b.cu32(LOCAL_SIZE_X), vss_step)
                    tot_vss = emit_tree_reduce_f32(
                        b, "red_sh", lid, b.load(b.f32_t, vss_var), b.fadd
                    )
                    v_inv = b.fdiv(b.cf32(1.0), b.sqrt(b.fadd(b.fdiv(tot_vss, b.u2f(head_dim)), eps)))

                    def norm_v_step(d: int) -> None:
                        b.write_wg_f32("vec_sh", d, b.fmul(b.read_wg_f32("vec_sh", d), v_inv))

                    b.for_loop(lid, head_dim, b.cu32(LOCAL_SIZE_X), norm_v_step)
                    b.barrier()

                b.if_then(do_vnorm, apply_vnorm)

                # Quantize & store V
                quant_pack_vec_sh(6, 7)

            b.if_then(b.ult(pos, max_seq_len), write_kv_cache)

        b.if_else(b.ult(wg_x, num_q_heads), on_q, on_kv)

    b.if_then(b.land(b.ult(wg_x, total_heads), b.ugt(head_dim, b.cu32(0))), in_bounds)
    b.body += inst(OP_RETURN)
    return b.finalize()


def build_gqa_attn_kv8() -> list[int]:
    """4. Decode + Causal Prefill GQA KV8 Flash-Decoding Attention (SWA & Softcap)."""
    b = GraphSpvBuilder(
        "gqa_attn_kv8",
        bindings=[
            ("q_buf", "f32"),
            ("kv_k_i8", "u32"),
            ("kv_k_scale", "f32"),
            ("kv_v_i8", "u32"),
            ("kv_v_scale", "f32"),
            ("out_buf", "f32"),
            ("step_params", "u32"),
        ],
        pc_count=8,
        shared_arrays=[("q_sh", "f32", 256), ("acc_sh", "f32", 256), ("red_sh", "f32", LOCAL_SIZE_X)],
    )
    lid, wg_x, wg_y = b.ids()
    num_q_heads = b.read_pc(0)
    num_kv_heads = b.read_pc(1)
    head_dim = b.read_pc(2)
    sliding_window = b.read_pc(3)
    attn_scale = b.bitcast(b.f32_t, b.read_pc(4))
    softcap = b.bitcast(b.f32_t, b.read_pc(5))
    max_seq_len = b.read_pc(6)

    def in_bounds() -> None:
        raw_pos = b.add(b.read_ssbo_u32(6, b.cu32(1)), wg_y)
        max_pos = b.sub(max_seq_len, b.cu32(1))
        cur_pos = b.select(b.u32_t, b.ult(raw_pos, max_seq_len), raw_pos, max_pos)
        kv_head = b.udiv(b.mul(wg_x, num_kv_heads), num_q_heads)
        q_base = b.mul(b.add(b.mul(wg_y, num_q_heads), wg_x), head_dim)
        head_words = b.shr(head_dim, b.cu32(2))
        has_softcap = b.fgt(softcap, b.cf32(0.0))

        cur_len = b.add(cur_pos, b.cu32(1))
        use_swa = b.land(b.ugt(sliding_window, b.cu32(0)), b.ugt(cur_len, sliding_window))
        t_start = b.select(b.u32_t, use_swa, b.sub(cur_len, sliding_window), b.cu32(0))

        def init_sh(d: int) -> None:
            b.write_wg_f32("q_sh", d, b.read_ssbo_f32(0, b.add(q_base, d)))
            b.write_wg_f32("acc_sh", d, b.cf32(0.0))

        b.for_loop(lid, head_dim, b.cu32(LOCAL_SIZE_X), init_sh)
        b.barrier()

        m_var = b.var_f32(b.cf32(0.0))
        l_var = b.var_f32(b.cf32(0.0))

        def kv_step(t: int) -> None:
            slot_head = b.add(b.mul(t, num_kv_heads), kv_head)
            word_base = b.mul(slot_head, head_words)
            dot_var = b.var_f32(b.cf32(0.0))

            def dot_word(w: int) -> None:
                kw = b.read_ssbo_u32(1, b.add(word_base, w))
                k0, k1, k2, k3 = emit_unpack_i8x4_f32(b, kw)
                d4 = b.shl(w, b.cu32(2))
                q0 = b.read_wg_f32("q_sh", d4)
                q1 = b.read_wg_f32("q_sh", b.add(d4, b.cu32(1)))
                q2 = b.read_wg_f32("q_sh", b.add(d4, b.cu32(2)))
                q3 = b.read_wg_f32("q_sh", b.add(d4, b.cu32(3)))
                part = b.fadd(
                    b.fadd(b.fmul(q0, k0), b.fmul(q1, k1)),
                    b.fadd(b.fmul(q2, k2), b.fmul(q3, k3)),
                )
                b.store(dot_var, b.fadd(b.load(b.f32_t, dot_var), part))

            b.for_loop(lid, head_words, b.cu32(LOCAL_SIZE_X), dot_word)
            dot_sum = emit_tree_reduce_f32(
                b, "red_sh", lid, b.load(b.f32_t, dot_var), b.fadd
            )
            k_scale = b.read_ssbo_f32(2, slot_head)
            raw_score = b.fmul(b.fmul(dot_sum, k_scale), attn_scale)
            score_var = b.var_f32(raw_score)
            b.if_then(
                has_softcap,
                lambda: b.store(
                    score_var,
                    b.fmul(
                        softcap,
                        emit_safe_tanh(b, b.fdiv(b.load(b.f32_t, score_var), softcap)),
                    ),
                ),
            )
            score = b.load(b.f32_t, score_var)

            alpha_var = b.var_f32(b.cf32(0.0))
            p_var = b.var_f32(b.cf32(1.0))

            def on_first() -> None:
                b.store(m_var, score)
                b.store(l_var, b.cf32(1.0))
                b.store(alpha_var, b.cf32(0.0))
                b.store(p_var, b.cf32(1.0))

            def on_next() -> None:
                m_old = b.load(b.f32_t, m_var)
                m_new = b.fmax(m_old, score)
                alpha = b.exp(b.fsub(m_old, m_new))
                p = b.exp(b.fsub(score, m_new))
                b.store(m_var, m_new)
                b.store(l_var, b.fadd(b.fmul(b.load(b.f32_t, l_var), alpha), p))
                b.store(alpha_var, alpha)
                b.store(p_var, p)

            b.if_else(b.ieq(t, t_start), on_first, on_next)
            alpha = b.load(b.f32_t, alpha_var)
            p = b.load(b.f32_t, p_var)
            v_scale = b.read_ssbo_f32(4, slot_head)
            bv = b.fmul(p, v_scale)

            def acc_word(w: int) -> None:
                vw = b.read_ssbo_u32(3, b.add(word_base, w))
                vs = emit_unpack_i8x4_f32(b, vw)
                d4 = b.shl(w, b.cu32(2))
                for j in range(4):
                    idx = d4 if j == 0 else b.add(d4, b.cu32(j))
                    cur_a = b.read_wg_f32("acc_sh", idx)
                    b.write_wg_f32("acc_sh", idx, b.fadd(b.fmul(cur_a, alpha), b.fmul(bv, vs[j])))

            b.for_loop(lid, head_words, b.cu32(LOCAL_SIZE_X), acc_word)
            # Uniform barrier prevents WAR on red_sh[0] across t iterations and syncs acc_sh at loop exit
            b.barrier()

        b.for_loop(t_start, cur_len, b.cu32(1), kv_step)

        l_fin = b.load(b.f32_t, l_var)
        inv_l = b.select(
            b.f32_t, b.fgt(l_fin, b.cf32(0.0)), b.fdiv(b.cf32(1.0), l_fin), b.cf32(0.0)
        )

        def write_out(d: int) -> None:
            val = b.fmul(b.read_wg_f32("acc_sh", d), inv_l)
            b.write_ssbo_f32(5, b.add(q_base, d), val)

        b.for_loop(lid, head_dim, b.cu32(LOCAL_SIZE_X), write_out)

    b.if_then(
        b.land(
            b.ult(wg_x, num_q_heads),
            b.land(b.ugt(max_seq_len, b.cu32(0)), b.ugt(head_dim, b.cu32(0))),
        ),
        in_bounds,
    )
    b.body += inst(OP_RETURN)
    return b.finalize()


def build_act_mul() -> list[int]:
    """5. SwiGLU / GeGLU / GPT-OSS SwiGLU + optional swiglu_limit clamp."""
    b = GraphSpvBuilder(
        "act_mul",
        bindings=[("gate_buf", "f32"), ("up_buf", "f32"), ("out_buf", "f32")],
        pc_count=4,
        shared_arrays=[],
    )
    lid, wg_x, _ = b.ids()
    n_elems = b.read_pc(0)
    act_kind = b.read_pc(1)
    lim = b.bitcast(b.f32_t, b.read_pc(2))

    idx = b.add(b.mul(wg_x, b.cu32(LOCAL_SIZE_X)), lid)

    def in_bounds() -> None:
        g_raw = b.read_ssbo_f32(0, idx)
        u_raw = b.read_ssbo_f32(1, idx)
        has_lim = b.fgt(lim, b.cf32(0.0))
        g = b.select(b.f32_t, has_lim, b.fmin(g_raw, lim), g_raw)
        u = b.select(b.f32_t, has_lim, b.fclamp(u_raw, b.fneg(lim), lim), u_raw)

        out_var = b.var_f32(b.cf32(0.0))

        def on_swiglu() -> None:
            sig = emit_safe_sigmoid(b, g)
            silu = b.select(b.f32_t, b.flt(g, b.cf32(-80.0)), b.cf32(0.0), b.fmul(g, sig))
            b.store(out_var, b.fmul(silu, u))

        def on_geglu() -> None:
            g3 = b.fmul(g, b.fmul(g, g))
            inner = b.fmul(
                b.cf32(0.7978845608028654), b.fadd(g, b.fmul(b.cf32(0.044715), g3))
            )
            th = emit_safe_tanh(b, inner)
            gelu_raw = b.fmul(b.fmul(b.cf32(0.5), g), b.fadd(b.cf32(1.0), th))
            gelu = b.select(b.f32_t, b.flt(g, b.cf32(-20.0)), b.cf32(0.0), gelu_raw)
            b.store(out_var, b.fmul(gelu, u))

        def on_gpt_oss() -> None:
            x = b.fmul(b.cf32(1.702), g)
            sig = emit_safe_sigmoid(b, x)
            act = b.select(b.f32_t, b.flt(x, b.cf32(-80.0)), b.cf32(0.0), b.fmul(g, sig))
            b.store(out_var, b.fmul(act, b.fadd(u, b.cf32(1.0))))

        b.switch_cases(act_kind, [(0, on_swiglu), (1, on_geglu), (2, on_gpt_oss)])
        b.write_ssbo_f32(2, idx, b.load(b.f32_t, out_var))

    b.if_then(b.ult(idx, n_elems), in_bounds)
    b.body += inst(OP_RETURN)
    return b.finalize()


def build_elem_ops() -> list[int]:
    """6. Residual Add / Broadcast Bias Add / Final Logit Softcap / Row Copy."""
    b = GraphSpvBuilder(
        "elem_ops",
        bindings=[("dst", "f32"), ("src", "f32")],
        pc_count=6,
        shared_arrays=[],
    )
    lid, wg_x, _ = b.ids()
    num_rows = b.read_pc(0)
    dim = b.read_pc(1)
    mode = b.read_pc(2)
    scale0 = b.bitcast(b.f32_t, b.read_pc(3))
    scale1 = b.bitcast(b.f32_t, b.read_pc(4))
    src_row_offset = b.read_pc(5)

    total = b.mul(num_rows, dim)
    i = b.add(b.mul(wg_x, b.cu32(LOCAL_SIZE_X)), lid)

    def in_bounds() -> None:
        def mode0_add() -> None:
            d = b.read_ssbo_f32(0, i)
            s = b.read_ssbo_f32(1, i)
            b.write_ssbo_f32(0, i, b.fadd(b.fmul(d, scale0), b.fmul(s, scale1)))

        def mode1_bias() -> None:
            col = b.umod(i, dim)
            d = b.read_ssbo_f32(0, i)
            s = b.read_ssbo_f32(1, col)
            b.write_ssbo_f32(0, i, b.fadd(d, s))

        def mode2_softcap() -> None:
            def do_cap() -> None:
                d = b.read_ssbo_f32(0, i)
                b.write_ssbo_f32(0, i, b.fmul(scale0, emit_safe_tanh(b, b.fdiv(d, scale0))))

            b.if_then(b.fgt(scale0, b.cf32(0.0)), do_cap)

        def mode3_row_copy() -> None:
            s_idx = b.add(b.mul(src_row_offset, dim), i)
            b.write_ssbo_f32(0, i, b.read_ssbo_f32(1, s_idx))

        b.switch_cases(
            mode,
            [(0, mode0_add), (1, mode1_bias), (2, mode2_softcap), (3, mode3_row_copy)],
        )

    b.if_then(b.ult(i, total), in_bounds)
    b.body += inst(OP_RETURN)
    return b.finalize()


def build_argmax() -> list[int]:
    """7. F32 Logits Argmax (ignores NaNs, tie-breaks to smaller index)."""
    b = GraphSpvBuilder(
        "argmax",
        bindings=[("logits", "f32"), ("out_argmax", "u32")],
        pc_count=2,
        shared_arrays=[("wg_val", "f32", LOCAL_SIZE_X), ("wg_idx", "u32", LOCAL_SIZE_X)],
    )
    lid, _, _ = b.ids()
    vocab_size = b.read_pc(0)

    sentinel = b.cu32(0xFFFFFFFF)
    best_val_var = b.var_f32(b.cf32(0.0))
    best_idx_var = b.var_u32(sentinel)

    def scan_step(i: int) -> None:
        v = b.read_ssbo_f32(0, i)
        not_nan = b.lnot(b.is_nan(v))

        def consider() -> None:
            cur_v = b.load(b.f32_t, best_val_var)
            cur_i = b.load(b.u32_t, best_idx_var)
            better = b.lor(
                b.ieq(cur_i, sentinel),
                b.lor(b.fgt(v, cur_v), b.land(b.feq(v, cur_v), b.ult(i, cur_i))),
            )

            def update() -> None:
                b.store(best_val_var, v)
                b.store(best_idx_var, i)

            b.if_then(better, update)

        b.if_then(not_nan, consider)

    b.for_loop(lid, vocab_size, b.cu32(LOCAL_SIZE_X), scan_step)

    b.write_wg_f32("wg_val", lid, b.load(b.f32_t, best_val_var))
    b.write_wg_u32("wg_idx", lid, b.load(b.u32_t, best_idx_var))
    b.barrier()

    stride_var = b.var_u32(b.cu32(16))

    def reduce_step(stride: int) -> None:
        def do_cmp() -> None:
            other_slot = b.add(lid, stride)
            mv = b.read_wg_f32("wg_val", lid)
            mi = b.read_wg_u32("wg_idx", lid)
            ov = b.read_wg_f32("wg_val", other_slot)
            oi = b.read_wg_u32("wg_idx", other_slot)

            take_other = b.land(
                b.ine(oi, sentinel),
                b.lor(
                    b.ieq(mi, sentinel),
                    b.lor(b.fgt(ov, mv), b.land(b.feq(ov, mv), b.ult(oi, mi))),
                ),
            )

            def swap_in() -> None:
                b.write_wg_f32("wg_val", lid, ov)
                b.write_wg_u32("wg_idx", lid, oi)

            b.if_then(take_other, swap_in)

        b.if_then(b.ult(lid, stride), do_cmp)
        b.barrier()

    b.while_gt0(stride_var, reduce_step, lambda cur: b.shr(cur, b.cu32(1)))

    def write_final() -> None:
        winner = b.read_wg_u32("wg_idx", b.cu32(0))
        final_idx = b.select(b.u32_t, b.ieq(winner, sentinel), b.cu32(0), winner)
        b.write_ssbo_u32(1, b.cu32(0), final_idx)

    b.if_then(b.ieq(lid, b.cu32(0)), write_final)
    b.body += inst(OP_RETURN)
    return b.finalize()


def generate_graph_modules() -> dict[str, list[int]]:
    return {
        "embed_f16": build_embed_f16(),
        "rmsnorm": build_rmsnorm(),
        "rope_kv8": build_rope_kv8(),
        "gqa_attn_kv8": build_gqa_attn_kv8(),
        "act_mul": build_act_mul(),
        "elem_ops": build_elem_ops(),
        "argmax": build_argmax(),
    }


# ---------------------------------------------------------------------------
# Structural + Capability + CFG + SSA Validator (Zero-SDK)
# ---------------------------------------------------------------------------

_VALUE_OPS: dict[int, tuple[bool, bool, tuple[int, ...]]] = {
    OP_EXT_INST_IMPORT: (False, True, ()),
    OP_TYPE_VOID: (False, True, ()),
    OP_TYPE_BOOL: (False, True, ()),
    OP_TYPE_INT: (False, True, ()),
    OP_TYPE_FLOAT: (False, True, ()),
    OP_TYPE_VECTOR: (False, True, (1,)),
    OP_TYPE_ARRAY: (False, True, (1, 2)),
    OP_TYPE_RUNTIME_ARRAY: (False, True, (1,)),
    OP_TYPE_STRUCT: (False, True, ()),
    OP_TYPE_POINTER: (False, True, (2,)),
    OP_TYPE_FUNCTION: (False, True, ()),
    OP_CONSTANT_TRUE: (True, True, ()),
    OP_CONSTANT_FALSE: (True, True, ()),
    OP_CONSTANT: (True, True, ()),
    OP_VARIABLE: (True, True, ()),
    OP_FUNCTION: (True, True, (3,)),
    OP_LABEL: (False, True, ()),
    OP_LOAD: (True, True, (2,)),
    OP_STORE: (False, False, (0, 1)),
    OP_ACCESS_CHAIN: (True, True, ()),
    OP_COMPOSITE_EXTRACT: (True, True, (2,)),
    OP_EXT_INST: (True, True, ()),  # checked dynamically: ext_set at 2, args at 4..
    OP_CONVERT_FTOU: (True, True, (2,)),
    OP_CONVERT_FTOS: (True, True, (2,)),
    OP_CONVERT_STOF: (True, True, (2,)),
    OP_CONVERT_UTOF: (True, True, (2,)),
    OP_BITCAST: (True, True, (2,)),
    OP_FNEGATE: (True, True, (2,)),
    OP_IADD: (True, True, (2, 3)),
    OP_FADD: (True, True, (2, 3)),
    OP_ISUB: (True, True, (2, 3)),
    OP_FSUB: (True, True, (2, 3)),
    OP_IMUL: (True, True, (2, 3)),
    OP_FMUL: (True, True, (2, 3)),
    OP_UDIV: (True, True, (2, 3)),
    OP_FDIV: (True, True, (2, 3)),
    OP_UMOD: (True, True, (2, 3)),
    OP_IS_NAN: (True, True, (2,)),
    OP_LOGICAL_OR: (True, True, (2, 3)),
    OP_LOGICAL_AND: (True, True, (2, 3)),
    OP_LOGICAL_NOT: (True, True, (2,)),
    OP_SELECT: (True, True, (2, 3, 4)),
    OP_IEQUAL: (True, True, (2, 3)),
    OP_INOT_EQUAL: (True, True, (2, 3)),
    OP_UGREATER_THAN: (True, True, (2, 3)),
    OP_SGREATER_THAN: (True, True, (2, 3)),
    OP_UGREATER_THAN_EQUAL: (True, True, (2, 3)),
    OP_ULESS_THAN: (True, True, (2, 3)),
    OP_SLESS_THAN: (True, True, (2, 3)),
    OP_ULESS_THAN_EQUAL: (True, True, (2, 3)),
    OP_F_ORD_EQUAL: (True, True, (2, 3)),
    OP_F_ORD_LESS_THAN: (True, True, (2, 3)),
    OP_F_ORD_GREATER_THAN: (True, True, (2, 3)),
    OP_F_ORD_LESS_THAN_EQUAL: (True, True, (2, 3)),
    OP_F_ORD_GREATER_THAN_EQUAL: (True, True, (2, 3)),
    OP_SHR_LOGICAL: (True, True, (2, 3)),
    OP_SHR_ARITH: (True, True, (2, 3)),
    OP_SHL: (True, True, (2, 3)),
    OP_BITWISE_OR: (True, True, (2, 3)),
    OP_BITWISE_XOR: (True, True, (2, 3)),
    OP_BITWISE_AND: (True, True, (2, 3)),
    OP_CONTROL_BARRIER: (False, False, (0, 1, 2)),
    OP_LOOP_MERGE: (False, False, (0, 1)),
    OP_SELECTION_MERGE: (False, False, (0,)),
    OP_BRANCH: (False, False, (0,)),
    OP_BRANCH_COND: (False, False, (0, 1, 2)),
    OP_SWITCH: (False, False, ()),
    OP_RETURN: (False, False, ()),
    OP_FUNCTION_END: (False, False, ()),
}


def _decode_str(words: list[int]) -> str:
    raw = b"".join(struct.pack("<I", w) for w in words)
    return raw.split(b"\x00", 1)[0].decode("utf-8")


def validate_graph_spirv_words(name: str, words: list[int]) -> None:
    if len(words) < 6:
        raise ValueError(f"{name}: word_count {len(words)} < 6")
    if words[0] != PRISM_SPIRV_MAGIC:
        raise ValueError(f"{name}: bad magic 0x{words[0]:08x}")
    if words[1] != PRISM_SPIRV_VERSION_1_3:
        raise ValueError(f"{name}: bad version 0x{words[1]:08x}")
    bound = words[3]
    if bound <= 1 or words[4] != 0:
        raise ValueError(f"{name}: bad bound={bound} schema={words[4]}")

    pos = 5
    insts: list[tuple[int, list[int]]] = []
    while pos < len(words):
        hdr = words[pos]
        wc = hdr >> 16
        op = hdr & 0xFFFF
        if wc == 0 or pos + wc > len(words):
            raise ValueError(f"{name}: invalid instruction wc={wc} at word {pos}")
        insts.append((op, words[pos + 1 : pos + wc]))
        pos += wc
    if pos != len(words):
        raise ValueError(f"{name}: unaligned end {pos} != {len(words)}")

    defined: dict[int, int] = {}
    global_defined: set[int] = set()
    labels: set[int] = set()
    func_idx = None
    caps: list[int] = []
    ext_imports: list[str] = []
    local_size: tuple[int, int, int] | None = None

    for idx, (op, args) in enumerate(insts):
        if op == OP_CAPABILITY:
            caps.append(args[0])
        elif op == OP_EXT_INST_IMPORT:
            ext_imports.append(_decode_str(args[1:]))
        elif op == OP_EXECUTION_MODE and args[1] == EXEC_MODE_LOCALSIZE:
            local_size = (args[2], args[3], args[4])
        if op == OP_FUNCTION and func_idx is None:
            func_idx = idx
        if op == OP_LABEL:
            labels.add(args[0])
        if op in _VALUE_OPS:
            has_ty, has_res, _ = _VALUE_OPS[op]
            if has_res:
                rid = args[1] if has_ty else args[0]
                if not (1 <= rid < bound):
                    raise ValueError(f"{name}: out-of-range result id {rid}")
                if rid in defined:
                    raise ValueError(f"{name}: duplicate SSA id {rid}")
                defined[rid] = idx
                if func_idx is None:
                    global_defined.add(rid)

    if caps != [CAP_SHADER]:
        raise ValueError(f"{name}: expected pure Shader capability, got {caps}")
    if ext_imports != ["GLSL.std.450"]:
        raise ValueError(f"{name}: expected only GLSL.std.450, got {ext_imports}")
    if local_size != (LOCAL_SIZE_X, 1, 1):
        raise ValueError(f"{name}: expected LocalSize ({LOCAL_SIZE_X}, 1, 1), got {local_size}")
    if func_idx is None:
        raise ValueError(f"{name}: missing OpFunction")

    blocks: dict[int, list[tuple[int, list[int]]]] = {}
    block_order: list[int] = []
    cur_label: int | None = None
    terminators = {OP_BRANCH, OP_BRANCH_COND, OP_SWITCH, OP_RETURN}
    pending_merge: tuple[int, list[int]] | None = None

    for op, args in insts[func_idx + 1 :]:
        if op == OP_FUNCTION_END:
            if cur_label is not None:
                raise ValueError(f"{name}: block {cur_label} missing terminator before OpFunctionEnd")
            break
        if op == OP_LABEL:
            if cur_label is not None:
                raise ValueError(f"{name}: block {cur_label} fell through without terminator")
            cur_label = args[0]
            blocks[cur_label] = []
            block_order.append(cur_label)
            continue
        if cur_label is None:
            raise ValueError(f"{name}: instruction {op} outside basic block")
        blocks[cur_label].append((op, args))
        if op == OP_VARIABLE:
            if cur_label != block_order[0]:
                raise ValueError(f"{name}: Function OpVariable outside entry block")
            if args[2] != SC_FUNCTION:
                raise ValueError(f"{name}: OpVariable inside function has non-Function SC={args[2]}")
        if op in (OP_SELECTION_MERGE, OP_LOOP_MERGE):
            if pending_merge is not None:
                raise ValueError(f"{name}: consecutive merge instructions")
            pending_merge = (op, args)
        elif pending_merge is not None:
            mop, margs = pending_merge
            pending_merge = None
            if mop == OP_SELECTION_MERGE and op not in (OP_BRANCH_COND, OP_SWITCH):
                raise ValueError(f"{name}: OpSelectionMerge not followed by BranchCond/Switch")
            if mop == OP_LOOP_MERGE and op not in (OP_BRANCH, OP_BRANCH_COND):
                raise ValueError(f"{name}: OpLoopMerge not followed by Branch/BranchCond")
            for t_lbl in margs[: (1 if mop == OP_SELECTION_MERGE else 2)]:
                if t_lbl not in labels:
                    raise ValueError(f"{name}: merge target {t_lbl} is not a label")
        if op in terminators:
            cur_label = None

    preds: dict[int, list[int]] = {lbl: [] for lbl in block_order}
    succs: dict[int, list[int]] = {lbl: [] for lbl in block_order}
    for lbl in block_order:
        if not blocks[lbl]:
            raise ValueError(f"{name}: empty block {lbl}")
        term_op, term_args = blocks[lbl][-1]
        targets: list[int] = []
        if term_op == OP_BRANCH:
            targets = [term_args[0]]
        elif term_op == OP_BRANCH_COND:
            targets = [term_args[1], term_args[2]]
        elif term_op == OP_SWITCH:
            targets = [term_args[1], *term_args[3::2]]
        for t in targets:
            if t not in blocks:
                raise ValueError(f"{name}: branch target {t} missing")
            succs[lbl].append(t)
            preds[t].append(lbl)

    entry = block_order[0]
    all_b = set(block_order)
    dom: dict[int, set[int]] = {lbl: ({entry} if lbl == entry else set(all_b)) for lbl in block_order}
    changed = True
    while changed:
        changed = False
        for lbl in block_order[1:]:
            if not preds[lbl]:
                new_d = {lbl}
            else:
                new_d = set.intersection(*(dom[p] for p in preds[lbl])) | {lbl}
            if new_d != dom[lbl]:
                dom[lbl] = new_d
                changed = True

    def_block: dict[int, int] = {}
    def_pos: dict[int, int] = {}
    for lbl in block_order:
        for bi, (op, args) in enumerate(blocks[lbl]):
            if op not in _VALUE_OPS:
                raise ValueError(f"{name}: unknown op {op} in function body")
            has_ty, has_res, _ = _VALUE_OPS[op]
            if has_res:
                rid = args[1] if has_ty else args[0]
                def_block[rid] = lbl
                def_pos[rid] = bi

    for lbl in block_order:
        for bi, (op, args) in enumerate(blocks[lbl]):
            if op == OP_SWITCH:
                used_ids = [args[0]]
            elif op == OP_ACCESS_CHAIN:
                used_ids = [args[0], *args[2:]]
            elif op == OP_VARIABLE:
                used_ids = [args[0]]
            elif op == OP_EXT_INST:
                used_ids = [args[0], args[2], *args[4:]]
            else:
                has_ty, _, idxs = _VALUE_OPS[op]
                used_ids = ([args[0]] if has_ty else []) + [args[i] for i in idxs]
            for uid in used_ids:
                if uid in global_defined or uid in labels:
                    continue
                if uid not in def_block:
                    raise ValueError(f"{name}: undefined SSA id {uid} used in op {op}")
                db = def_block[uid]
                if db == lbl:
                    if def_pos[uid] >= bi:
                        raise ValueError(f"{name}: SSA id {uid} used before definition in block {lbl}")
                elif db not in dom[lbl]:
                    raise ValueError(f"{name}: SSA id {uid} in block {db} does not dominate use in {lbl}")


# ---------------------------------------------------------------------------
# General Lockstep 32-Lane SPIR-V VM Simulator
# ---------------------------------------------------------------------------


def _eval_glsl_ext(ext_op: int, args: list[int]) -> object:
    if ext_op == GLSL_UNPACK_HALF2X16:
        u = args[0] & 0xFFFFFFFF
        return (f32_to_u32(f16_bits_to_f32(u & 0xFFFF)), f32_to_u32(f16_bits_to_f32(u >> 16)))
    if ext_op == GLSL_ROUND_EVEN:
        return f32_to_u32(float(round(u32_to_f32(args[0]))))
    if ext_op == GLSL_FABS:
        return f32_to_u32(abs(u32_to_f32(args[0])))
    if ext_op == GLSL_SIN:
        return f32_to_u32(math.sin(u32_to_f32(args[0])))
    if ext_op == GLSL_COS:
        return f32_to_u32(math.cos(u32_to_f32(args[0])))
    if ext_op == GLSL_TANH:
        return f32_to_u32(math.tanh(u32_to_f32(args[0])))
    if ext_op == GLSL_EXP:
        return f32_to_u32(math.exp(u32_to_f32(args[0])))
    if ext_op == GLSL_SQRT:
        return f32_to_u32(math.sqrt(u32_to_f32(args[0])))
    if ext_op == GLSL_FMIN:
        a, b = u32_to_f32(args[0]), u32_to_f32(args[1])
        if math.isnan(a):
            return args[1]
        if math.isnan(b):
            return args[0]
        return f32_to_u32(min(a, b))
    if ext_op == GLSL_FMAX:
        a, b = u32_to_f32(args[0]), u32_to_f32(args[1])
        if math.isnan(a):
            return args[1]
        if math.isnan(b):
            return args[0]
        return f32_to_u32(max(a, b))
    if ext_op == GLSL_FCLAMP:
        x, lo, hi = u32_to_f32(args[0]), u32_to_f32(args[1]), u32_to_f32(args[2])
        if math.isnan(x):
            return args[1]
        return f32_to_u32(min(max(x, lo), hi))
    raise RuntimeError(f"Unhandled GLSL.std.450 op {ext_op}")


def _as_int(v: object) -> int:
    if isinstance(v, bool) or not isinstance(v, int):
        raise TypeError(f"Expected int register value, got {type(v).__name__}")
    return v


def _as_tuple(v: object) -> tuple[object, ...]:
    if not isinstance(v, tuple):
        raise TypeError(f"Expected tuple register value, got {type(v).__name__}")
    return v


def simulate_graph_spirv(
    words: list[int],
    ssbo_u32_buffers: dict[int, list[int]],
    pc_vals: list[int],
    grid: tuple[int, int, int],
) -> None:
    """Executes any graph SPIR-V module across (gx, gy, gz) x 32 lanes with barrier lockstep verification."""
    consts: dict[int, object] = {}
    var_sc: dict[int, int] = {}
    bindings: dict[int, int] = {}
    builtins: dict[int, int] = {}
    wg_sizes: dict[int, int] = {}
    arr_lengths: dict[int, int] = {}
    ptr_pointees: dict[int, int] = {}

    insts: list[tuple[int, list[int]]] = []
    pos = 5
    while pos < len(words):
        hdr = words[pos]
        wc = hdr >> 16
        op = hdr & 0xFFFF
        insts.append((op, words[pos + 1 : pos + wc]))
        pos += wc

    func_start = 0
    for idx, (op, args) in enumerate(insts):
        if op == OP_DECORATE and args[1] == DEC_BINDING:
            bindings[args[0]] = args[2]
        elif op == OP_DECORATE and args[1] == DEC_BUILTIN:
            builtins[args[0]] = args[2]
        elif op == OP_CONSTANT:
            consts[args[1]] = args[2]
        elif op == OP_CONSTANT_TRUE:
            consts[args[1]] = True
        elif op == OP_CONSTANT_FALSE:
            consts[args[1]] = False
        elif op == OP_TYPE_ARRAY:
            arr_lengths[args[0]] = _as_int(consts[args[2]])
        elif op == OP_TYPE_POINTER:
            ptr_pointees[args[0]] = args[2]
        elif op == OP_VARIABLE:
            var_sc[args[1]] = args[2]
            if args[2] == SC_WORKGROUP:
                arr_t = ptr_pointees[args[0]]
                wg_sizes[args[1]] = arr_lengths[arr_t]
        elif op == OP_FUNCTION:
            func_start = idx
            break

    blocks: dict[int, list[tuple[int, list[int]]]] = {}
    cur_lbl: int | None = None
    func_vars: list[int] = []
    for op, args in insts[func_start + 1 :]:
        if op == OP_FUNCTION_END:
            break
        if op == OP_LABEL:
            cur_lbl = args[0]
            blocks[cur_lbl] = []
        elif cur_lbl is not None:
            if op == OP_VARIABLE:
                func_vars.append(args[1])
            else:
                blocks[cur_lbl].append((op, args))

    entry_lbl = next(iter(blocks))
    gx, gy, gz = grid

    for wid_z in range(gz):
        for wid_y in range(gy):
            for wid_x in range(gx):
                wg_mem: dict[int, list[int]] = {vid: [0] * sz for vid, sz in wg_sizes.items()}
                states: list[dict[str, object]] = []
                for lid in range(LOCAL_SIZE_X):
                    regs: dict[int, object] = dict(consts)
                    lmem: dict[int, int] = {vid: 0 for vid in func_vars}
                    states.append(
                        {
                            "lid": lid,
                            "regs": regs,
                            "lmem": lmem,
                            "lbl": entry_lbl,
                            "ip": 0,
                            "done": False,
                        }
                    )

                while not all(bool(s["done"]) for s in states):
                    stop_sites: list[object] = []
                    for s in states:
                        if bool(s["done"]):
                            stop_sites.append(("done", None))
                            continue
                        lid = _as_int(s["lid"])
                        regs = s["regs"]
                        lmem = s["lmem"]
                        assert isinstance(regs, dict) and isinstance(lmem, dict)
                        while not bool(s["done"]):
                            lbl = _as_int(s["lbl"])
                            ip = _as_int(s["ip"])
                            op, args = blocks[lbl][ip]
                            s["ip"] = ip + 1

                            if op == OP_CONTROL_BARRIER:
                                stop_sites.append(("barrier", (lbl, ip)))
                                break
                            if op == OP_RETURN:
                                s["done"] = True
                                stop_sites.append(("done", None))
                                break
                            if op in (OP_SELECTION_MERGE, OP_LOOP_MERGE):
                                continue
                            if op == OP_BRANCH:
                                s["lbl"] = args[0]
                                s["ip"] = 0
                                continue
                            if op == OP_BRANCH_COND:
                                s["lbl"] = args[1] if regs[args[0]] else args[2]
                                s["ip"] = 0
                                continue
                            if op == OP_SWITCH:
                                sel = regs[args[0]]
                                tgt = args[1]
                                for k in range(2, len(args), 2):
                                    if sel == args[k]:
                                        tgt = args[k + 1]
                                        break
                                s["lbl"] = tgt
                                s["ip"] = 0
                                continue

                            if op == OP_ACCESS_CHAIN:
                                base = args[2]
                                idxs = [_as_int(regs[x]) for x in args[3:]]
                                if base in bindings:
                                    regs[args[1]] = ("ssbo", bindings[base], idxs[-1])
                                elif var_sc.get(base) == SC_PUSH_CONSTANT:
                                    regs[args[1]] = ("pc", idxs[0])
                                elif var_sc.get(base) == SC_WORKGROUP:
                                    regs[args[1]] = ("wg", base, idxs[0])
                                else:
                                    raise RuntimeError(f"Unsupported access chain base {base}")
                            elif op == OP_LOAD:
                                ptr = args[2]
                                if ptr in lmem:
                                    regs[args[1]] = lmem[ptr]
                                elif ptr in builtins:
                                    bi = builtins[ptr]
                                    regs[args[1]] = (
                                        (lid, 0, 0)
                                        if bi == BUILTIN_LOCAL_INVOCATION_ID
                                        else (wid_x, wid_y, wid_z)
                                    )
                                else:
                                    ptr_tup = _as_tuple(regs[ptr])
                                    kind = ptr_tup[0]
                                    if kind == "pc":
                                        regs[args[1]] = pc_vals[_as_int(ptr_tup[1])]
                                    elif kind == "wg":
                                        regs[args[1]] = wg_mem[_as_int(ptr_tup[1])][_as_int(ptr_tup[2])]
                                    elif kind == "ssbo":
                                        b_idx = _as_int(ptr_tup[1])
                                        idx = _as_int(ptr_tup[2])
                                        buf = ssbo_u32_buffers[b_idx]
                                        if idx < 0 or idx >= len(buf):
                                            raise IndexError(
                                                f"OOB SSBO read binding={b_idx} idx={idx} len={len(buf)}"
                                            )
                                        regs[args[1]] = buf[idx]
                            elif op == OP_STORE:
                                ptr = args[0]
                                val_i = _as_int(regs[args[1]])
                                if ptr in lmem:
                                    lmem[ptr] = val_i
                                else:
                                    ptr_tup = _as_tuple(regs[ptr])
                                    kind = ptr_tup[0]
                                    if kind == "wg":
                                        wg_mem[_as_int(ptr_tup[1])][_as_int(ptr_tup[2])] = val_i
                                    elif kind == "ssbo":
                                        b_idx = _as_int(ptr_tup[1])
                                        idx = _as_int(ptr_tup[2])
                                        buf = ssbo_u32_buffers[b_idx]
                                        if idx < 0 or idx >= len(buf):
                                            raise IndexError(
                                                f"OOB SSBO write binding={b_idx} idx={idx} len={len(buf)}"
                                            )
                                        buf[idx] = val_i & 0xFFFFFFFF
                            elif op == OP_COMPOSITE_EXTRACT:
                                regs[args[1]] = _as_tuple(regs[args[2]])[args[3]]
                            elif op == OP_EXT_INST:
                                ext_op = args[3]
                                ext_args = [_as_int(regs[x]) for x in args[4:]]
                                regs[args[1]] = _eval_glsl_ext(ext_op, ext_args)
                            elif op == OP_BITCAST:
                                regs[args[1]] = _as_int(regs[args[2]]) & 0xFFFFFFFF
                            elif op == OP_CONVERT_UTOF:
                                regs[args[1]] = f32_to_u32(float(_as_int(regs[args[2]]) & 0xFFFFFFFF))
                            elif op == OP_CONVERT_STOF:
                                v = _as_int(regs[args[2]]) & 0xFFFFFFFF
                                if v & 0x80000000:
                                    v -= 0x100000000
                                regs[args[1]] = f32_to_u32(float(v))
                            elif op in (OP_CONVERT_FTOS, OP_CONVERT_FTOU):
                                fv = u32_to_f32(_as_int(regs[args[2]]))
                                regs[args[1]] = int(fv) & 0xFFFFFFFF
                            elif op == OP_FNEGATE:
                                regs[args[1]] = f32_to_u32(-u32_to_f32(_as_int(regs[args[2]])))
                            elif op == OP_IADD:
                                regs[args[1]] = (_as_int(regs[args[2]]) + _as_int(regs[args[3]])) & 0xFFFFFFFF
                            elif op == OP_ISUB:
                                regs[args[1]] = (_as_int(regs[args[2]]) - _as_int(regs[args[3]])) & 0xFFFFFFFF
                            elif op == OP_IMUL:
                                regs[args[1]] = (_as_int(regs[args[2]]) * _as_int(regs[args[3]])) & 0xFFFFFFFF
                            elif op == OP_UDIV:
                                d = _as_int(regs[args[3]]) & 0xFFFFFFFF
                                assert d != 0, "UDiv by zero"
                                regs[args[1]] = ((_as_int(regs[args[2]]) & 0xFFFFFFFF) // d) & 0xFFFFFFFF
                            elif op == OP_UMOD:
                                d = _as_int(regs[args[3]]) & 0xFFFFFFFF
                                assert d != 0, "UMod by zero"
                                regs[args[1]] = ((_as_int(regs[args[2]]) & 0xFFFFFFFF) % d) & 0xFFFFFFFF
                            elif op == OP_FADD:
                                regs[args[1]] = f32_to_u32(
                                    u32_to_f32(_as_int(regs[args[2]])) + u32_to_f32(_as_int(regs[args[3]]))
                                )
                            elif op == OP_FSUB:
                                regs[args[1]] = f32_to_u32(
                                    u32_to_f32(_as_int(regs[args[2]])) - u32_to_f32(_as_int(regs[args[3]]))
                                )
                            elif op == OP_FMUL:
                                regs[args[1]] = f32_to_u32(
                                    u32_to_f32(_as_int(regs[args[2]])) * u32_to_f32(_as_int(regs[args[3]]))
                                )
                            elif op == OP_FDIV:
                                regs[args[1]] = f32_to_u32(
                                    u32_to_f32(_as_int(regs[args[2]])) / u32_to_f32(_as_int(regs[args[3]]))
                                )
                            elif op == OP_SHL:
                                sh = _as_int(regs[args[3]]) & 0xFFFFFFFF
                                assert sh < 32, f"UB shift left {sh}"
                                regs[args[1]] = ((_as_int(regs[args[2]]) & 0xFFFFFFFF) << sh) & 0xFFFFFFFF
                            elif op == OP_SHR_LOGICAL:
                                sh = _as_int(regs[args[3]]) & 0xFFFFFFFF
                                assert sh < 32, f"UB shift right {sh}"
                                regs[args[1]] = (_as_int(regs[args[2]]) & 0xFFFFFFFF) >> sh
                            elif op == OP_SHR_ARITH:
                                v = _as_int(regs[args[2]]) & 0xFFFFFFFF
                                if v & 0x80000000:
                                    v -= 0x100000000
                                sh = _as_int(regs[args[3]]) & 0xFFFFFFFF
                                assert sh < 32, f"UB ashr {sh}"
                                regs[args[1]] = (v >> sh) & 0xFFFFFFFF
                            elif op == OP_BITWISE_OR:
                                regs[args[1]] = (_as_int(regs[args[2]]) | _as_int(regs[args[3]])) & 0xFFFFFFFF
                            elif op == OP_BITWISE_XOR:
                                regs[args[1]] = (_as_int(regs[args[2]]) ^ _as_int(regs[args[3]])) & 0xFFFFFFFF
                            elif op == OP_BITWISE_AND:
                                regs[args[1]] = (_as_int(regs[args[2]]) & _as_int(regs[args[3]])) & 0xFFFFFFFF
                            elif op == OP_IEQUAL:
                                regs[args[1]] = regs[args[2]] == regs[args[3]]
                            elif op == OP_INOT_EQUAL:
                                regs[args[1]] = regs[args[2]] != regs[args[3]]
                            elif op == OP_ULESS_THAN:
                                regs[args[1]] = (_as_int(regs[args[2]]) & 0xFFFFFFFF) < (_as_int(regs[args[3]]) & 0xFFFFFFFF)
                            elif op == OP_ULESS_THAN_EQUAL:
                                regs[args[1]] = (_as_int(regs[args[2]]) & 0xFFFFFFFF) <= (_as_int(regs[args[3]]) & 0xFFFFFFFF)
                            elif op == OP_UGREATER_THAN:
                                regs[args[1]] = (_as_int(regs[args[2]]) & 0xFFFFFFFF) > (_as_int(regs[args[3]]) & 0xFFFFFFFF)
                            elif op == OP_UGREATER_THAN_EQUAL:
                                regs[args[1]] = (_as_int(regs[args[2]]) & 0xFFFFFFFF) >= (_as_int(regs[args[3]]) & 0xFFFFFFFF)
                            elif op == OP_F_ORD_EQUAL:
                                a, b = u32_to_f32(_as_int(regs[args[2]])), u32_to_f32(_as_int(regs[args[3]]))
                                regs[args[1]] = (not math.isnan(a)) and (not math.isnan(b)) and (a == b)
                            elif op == OP_F_ORD_LESS_THAN:
                                a, b = u32_to_f32(_as_int(regs[args[2]])), u32_to_f32(_as_int(regs[args[3]]))
                                regs[args[1]] = (not math.isnan(a)) and (not math.isnan(b)) and (a < b)
                            elif op == OP_F_ORD_GREATER_THAN:
                                a, b = u32_to_f32(_as_int(regs[args[2]])), u32_to_f32(_as_int(regs[args[3]]))
                                regs[args[1]] = (not math.isnan(a)) and (not math.isnan(b)) and (a > b)
                            elif op == OP_IS_NAN:
                                regs[args[1]] = math.isnan(u32_to_f32(_as_int(regs[args[2]])))
                            elif op == OP_LOGICAL_AND:
                                regs[args[1]] = bool(regs[args[2]]) and bool(regs[args[3]])
                            elif op == OP_LOGICAL_OR:
                                regs[args[1]] = bool(regs[args[2]]) or bool(regs[args[3]])
                            elif op == OP_LOGICAL_NOT:
                                regs[args[1]] = not bool(regs[args[2]])
                            elif op == OP_SELECT:
                                regs[args[1]] = regs[args[3]] if regs[args[2]] else regs[args[4]]
                            else:
                                raise RuntimeError(f"Unhandled op {op}")

                    if len(set(stop_sites)) != 1:
                        raise RuntimeError(
                            f"Barrier divergence in workgroup ({wid_x},{wid_y},{wid_z}): {set(stop_sites)}"
                        )


# ---------------------------------------------------------------------------
# End-to-End Numerical Verification Suite (All 7 Graph Shaders)
# ---------------------------------------------------------------------------


def _f32s_to_u32s(vals: list[float]) -> list[int]:
    return [f32_to_u32(v) for v in vals]


def _u32s_to_f32s(words: list[int]) -> list[float]:
    return [u32_to_f32(w) for w in words]


def _assert_close(tag: str, got: list[float], ref: list[float], tol: float) -> None:
    if len(got) != len(ref):
        raise AssertionError(f"{tag}: len {len(got)} != {len(ref)}")
    for i, (g, r) in enumerate(zip(got, ref)):
        err = abs(g - r)
        if not math.isfinite(g) or err > max(tol, abs(r) * tol):
            raise AssertionError(f"{tag}[{i}]: got={g} ref={r} err={err}")


def verify_all_graph_shaders(modules: dict[str, list[int]]) -> None:
    for mod_name, words in modules.items():
        validate_graph_spirv_words(mod_name, words)

    # 1. embed_f16: decode single token with scale + prefill batch=3 with OOB token & scale<=0
    vocab_size = 5
    hidden_size = 70  # non-multiple of 64
    half_h = hidden_size // 2
    embed_f16_vals = [
        ((t * 17 + d * 7) % 23 - 11) * 0.25 for t in range(vocab_size) for d in range(hidden_size)
    ]
    embed_words = [
        f32_to_f16_bits(embed_f16_vals[i]) | (f32_to_f16_bits(embed_f16_vals[i + 1]) << 16)
        for i in range(0, len(embed_f16_vals), 2)
    ]
    out_dec = [0] * hidden_size
    simulate_graph_spirv(
        modules["embed_f16"],
        {0: embed_words, 1: [0], 2: out_dec, 3: [3, 0, 1, 1] + [0] * 12},
        [hidden_size, vocab_size, 0, f32_to_u32(2.5), 0],
        ((half_h + 31) // 32, 1, 1),
    )
    ref_dec = [
        f16_bits_to_f32(f32_to_f16_bits(embed_f16_vals[3 * hidden_size + d])) * 2.5
        for d in range(hidden_size)
    ]
    _assert_close("embed_f16.decode", _u32s_to_f32s(out_dec), ref_dec, 1e-5)

    toks = [1, 99, 4]  # includes OOB token 99 -> 0.0
    out_pre = [0] * (len(toks) * hidden_size)
    simulate_graph_spirv(
        modules["embed_f16"],
        {0: embed_words, 1: toks, 2: out_pre, 3: [0] * 16},
        [hidden_size, vocab_size, 1, f32_to_u32(0.0), 0],
        ((half_h + 31) // 32, len(toks), 1),
    )
    ref_pre: list[float] = []
    for t in toks:
        if t < vocab_size:
            ref_pre.extend(
                f16_bits_to_f32(f32_to_f16_bits(embed_f16_vals[t * hidden_size + d]))
                for d in range(hidden_size)
            )
        else:
            ref_pre.extend([0.0] * hidden_size)
    _assert_close("embed_f16.prefill_oob", _u32s_to_f32s(out_pre), ref_pre, 1e-5)

    # 2. rmsnorm: shared weight, per-head cyclic weight, in-place strided, unit-weight V-norm
    eps = 1e-5
    x_rms = [((i % 13) - 6) * 0.3 for i in range(3 * 70)]
    w_rms = [0.5 + (i % 7) * 0.1 for i in range(70)]
    y_rms = [0] * len(x_rms)
    simulate_graph_spirv(
        modules["rmsnorm"],
        {0: _f32s_to_u32s(x_rms), 1: _f32s_to_u32s(w_rms), 2: y_rms},
        [3, 70, f32_to_u32(eps), 0, 0, 0],
        (3, 1, 1),
    )
    ref_rms: list[float] = []
    for r in range(3):
        row = x_rms[r * 70 : (r + 1) * 70]
        inv = 1.0 / math.sqrt(sum(v * v for v in row) / 70.0 + eps)
        ref_rms.extend(row[c] * inv * w_rms[c] for c in range(70))
    _assert_close("rmsnorm.shared", _u32s_to_f32s(y_rms), ref_rms, 1e-5)

    # Per-head cyclic + strided in-place (w_mod_rows=3, dim=40, row_stride=48)
    stride = 48
    dim_qk = 40
    num_rows_qk = 6
    buf_inplace = _f32s_to_u32s([((i % 11) - 5) * 0.25 for i in range(num_rows_qk * stride)])
    w_qk = [0.7 + (i % 9) * 0.05 for i in range(3 * dim_qk)]
    ref_qk = _u32s_to_f32s(buf_inplace)
    for r in range(num_rows_qk):
        base = r * stride
        wb = (r % 3) * dim_qk
        inv = 1.0 / math.sqrt(sum(ref_qk[base + c] ** 2 for c in range(dim_qk)) / dim_qk + eps)
        for c in range(dim_qk):
            ref_qk[base + c] = ref_qk[base + c] * inv * w_qk[wb + c]
    simulate_graph_spirv(
        modules["rmsnorm"],
        {0: buf_inplace, 1: _f32s_to_u32s(w_qk), 2: buf_inplace},
        [num_rows_qk, dim_qk, f32_to_u32(eps), 3, stride, 0],
        (num_rows_qk, 1, 1),
    )
    _assert_close("rmsnorm.cyclic_inplace_strided", _u32s_to_f32s(buf_inplace), ref_qk, 1e-5)

    # Unit-weight V-norm (flags=1)
    y_vnorm = [0] * (2 * 40)
    x_vnorm = [((i % 9) - 4) * 0.4 for i in range(2 * 40)]
    simulate_graph_spirv(
        modules["rmsnorm"],
        {0: _f32s_to_u32s(x_vnorm), 1: [0], 2: y_vnorm},
        [2, 40, f32_to_u32(eps), 0, 0, 1],
        (2, 1, 1),
    )
    ref_vn: list[float] = []
    for r in range(2):
        row = x_vnorm[r * 40 : (r + 1) * 40]
        inv = 1.0 / math.sqrt(sum(v * v for v in row) / 40.0 + eps)
        ref_vn.extend(v * inv for v in row)
    _assert_close("rmsnorm.unit_vnorm", _u32s_to_f32s(y_vnorm), ref_vn, 1e-5)

    # 3. rope_kv8: NeoX partial RoPE, Interleaved + V-norm + layer offset, NoPE, OOB guard
    def run_rope_case(
        tag: str,
        batch: int,
        start_pos: int,
        nq: int,
        nkv: int,
        hd: int,
        rot: int,
        flags: int,
        max_seq: int,
        layer_off: int = 0,
    ) -> None:
        q_in = [math.sin(i * 0.17 + 0.3) * 1.5 for i in range(batch * nq * hd)]
        k_in = [math.cos(i * 0.13 - 0.2) * 1.4 for i in range(batch * nkv * hd)]
        v_in = [math.sin(i * 0.21 + 0.5) * 1.6 for i in range(batch * nkv * hd)]
        inv_f = [1.0 / (10000.0 ** ((2.0 * p) / max(rot, 2))) for p in range(max(rot // 2, 1))]
        total_kv_elems = layer_off + max_seq * nkv * hd
        k_i8 = [0] * (total_kv_elems // 4)
        v_i8 = [0] * (total_kv_elems // 4)
        k_sc = [0] * ((layer_off // hd) + max_seq * nkv)
        v_sc = [0] * ((layer_off // hd) + max_seq * nkv)

        q_buf = _f32s_to_u32s(q_in)
        k_buf = _f32s_to_u32s(k_in)
        simulate_graph_spirv(
            modules["rope_kv8"],
            {
                0: q_buf,
                1: k_buf,
                2: _f32s_to_u32s(v_in),
                3: _f32s_to_u32s(inv_f),
                4: k_i8,
                5: k_sc,
                6: v_i8,
                7: v_sc,
                8: [0, start_pos, start_pos + batch, batch] + [0] * 12,
            },
            [nq, nkv, hd, rot, flags, f32_to_u32(eps), max_seq, layer_off],
            (nq + nkv, batch, 1),
        )

        # Reference
        q_ref = list(q_in)
        k_ref = list(k_in)
        inter = (flags & 1) != 0
        vnorm = (flags & 2) != 0
        eff_rot = min(rot, hd)
        half_r = eff_rot // 2
        for b in range(batch):
            pos = start_pos + b
            for h in range(nq):
                qb = (b * nq + h) * hd
                for p in range(half_r):
                    ang = pos * inv_f[p]
                    c, s = math.cos(ang), math.sin(ang)
                    i0 = 2 * p if inter else p
                    i1 = 2 * p + 1 if inter else p + half_r
                    x0, x1 = q_ref[qb + i0], q_ref[qb + i1]
                    q_ref[qb + i0] = x0 * c - x1 * s
                    q_ref[qb + i1] = x0 * s + x1 * c
            for kh in range(nkv):
                kb = (b * nkv + kh) * hd
                for p in range(half_r):
                    ang = pos * inv_f[p]
                    c, s = math.cos(ang), math.sin(ang)
                    i0 = 2 * p if inter else p
                    i1 = 2 * p + 1 if inter else p + half_r
                    x0, x1 = k_ref[kb + i0], k_ref[kb + i1]
                    k_ref[kb + i0] = x0 * c - x1 * s
                    k_ref[kb + i1] = x0 * s + x1 * c

        _assert_close(f"{tag}.q_rope", _u32s_to_f32s(q_buf), q_ref, 1e-5)
        _assert_close(f"{tag}.k_rope", _u32s_to_f32s(k_buf), k_ref, 1e-5)

        k_sc_f = _u32s_to_f32s(k_sc)
        v_sc_f = _u32s_to_f32s(v_sc)
        for b in range(batch):
            pos = start_pos + b
            if pos >= max_seq:
                continue
            for kh in range(nkv):
                slot_h = pos * nkv + kh
                wb = (layer_off // 4) + slot_h * (hd // 4)
                sb = (layer_off // hd) + slot_h
                k_deq: list[float] = []
                v_deq: list[float] = []
                for w in range(hd // 4):
                    kw, vw = k_i8[wb + w], v_i8[wb + w]
                    for j in range(4):
                        kb_val = (kw >> (8 * j)) & 0xFF
                        vb_val = (vw >> (8 * j)) & 0xFF
                        if kb_val & 0x80:
                            kb_val -= 256
                        if vb_val & 0x80:
                            vb_val -= 256
                        k_deq.append(kb_val * k_sc_f[sb])
                        v_deq.append(vb_val * v_sc_f[sb])
                k_slice = k_ref[(b * nkv + kh) * hd : (b * nkv + kh + 1) * hd]
                v_slice = list(v_in[(b * nkv + kh) * hd : (b * nkv + kh + 1) * hd])
                if vnorm:
                    vinv = 1.0 / math.sqrt(sum(x * x for x in v_slice) / hd + eps)
                    v_slice = [x * vinv for x in v_slice]
                # KV8 max quant error is 0.5 * scale (~amax/254) + scale fp rounding
                k_tol = max(1e-3, max(abs(x) for x in k_slice) / 120.0)
                v_tol = max(1e-3, max(abs(x) for x in v_slice) / 120.0)
                _assert_close(f"{tag}.k_kv8[b={b},kh={kh}]", k_deq, k_slice, k_tol)
                _assert_close(f"{tag}.v_kv8[b={b},kh={kh}]", v_deq, v_slice, v_tol)

        # Verify OOB positions were not touched
        for pos in range(max_seq):
            if start_pos <= pos < start_pos + batch:
                continue
            for kh in range(nkv):
                slot_h = pos * nkv + kh
                sb = (layer_off // hd) + slot_h
                if k_sc[sb] != 0 or v_sc[sb] != 0:
                    raise AssertionError(f"{tag}: unexpected write at pos={pos}, kh={kh}")

    run_rope_case("rope_kv8.neox_partial", batch=2, start_pos=3, nq=4, nkv=2, hd=64, rot=32, flags=0, max_seq=8)
    run_rope_case(
        "rope_kv8.interleaved_vnorm_off",
        batch=2,
        start_pos=1,
        nq=4,
        nkv=2,
        hd=128,
        rot=128,
        flags=3,
        max_seq=6,
        layer_off=512,
    )
    run_rope_case("rope_kv8.nope_oob", batch=3, start_pos=4, nq=2, nkv=1, hd=64, rot=0, flags=0, max_seq=5)

    # 4. gqa_attn_kv8: decode + causal prefill + SWA + softcap + head_dim=256
    def run_attn_case(
        tag: str,
        batch: int,
        start_pos: int,
        nq: int,
        nkv: int,
        hd: int,
        sw: int,
        softcap: float,
        max_seq: int,
    ) -> None:
        attn_scale = 1.0 / math.sqrt(float(hd))
        q_in = [math.sin(i * 0.11 + 0.2) * 0.9 for i in range(batch * nq * hd)]
        total_slots = max_seq * nkv
        k_i8 = [0] * (total_slots * (hd // 4))
        v_i8 = [0] * (total_slots * (hd // 4))
        k_sc_f = [0.02 + ((s * 7) % 11) * 0.003 for s in range(total_slots)]
        v_sc_f = [0.03 + ((s * 5) % 9) * 0.004 for s in range(total_slots)]
        for s in range(total_slots):
            wb = s * (hd // 4)
            for w in range(hd // 4):
                kw, vw = 0, 0
                for j in range(4):
                    kb = ((s * 19 + w * 13 + j * 7) % 201) - 100
                    vb = ((s * 23 + w * 11 + j * 5) % 201) - 100
                    kw |= (kb & 0xFF) << (8 * j)
                    vw |= (vb & 0xFF) << (8 * j)
                k_i8[wb + w] = kw
                v_i8[wb + w] = vw
        out_buf = [0] * (batch * nq * hd)
        simulate_graph_spirv(
            modules["gqa_attn_kv8"],
            {
                0: _f32s_to_u32s(q_in),
                1: k_i8,
                2: _f32s_to_u32s(k_sc_f),
                3: v_i8,
                4: _f32s_to_u32s(v_sc_f),
                5: out_buf,
                6: [0, start_pos, start_pos + batch, batch] + [0] * 12,
            },
            [nq, nkv, hd, sw, f32_to_u32(attn_scale), f32_to_u32(softcap), max_seq, 0],
            (nq, batch, 1),
        )

        # Python reference
        def unpack_vec(buf: list[int], slot: int) -> list[int]:
            wb = slot * (hd // 4)
            out: list[int] = []
            for w in range(hd // 4):
                word = buf[wb + w]
                for j in range(4):
                    b = (word >> (8 * j)) & 0xFF
                    out.append(b - 256 if (b & 0x80) else b)
            return out

        ref: list[float] = []
        for b in range(batch):
            cur_pos = min(start_pos + b, max_seq - 1)
            t_start = (cur_pos + 1 - sw) if (sw > 0 and cur_pos + 1 > sw) else 0
            for qh in range(nq):
                kh = (qh * nkv) // nq
                qv = q_in[(b * nq + qh) * hd : (b * nq + qh + 1) * hd]
                scores: list[float] = []
                vs: list[list[float]] = []
                for t in range(t_start, cur_pos + 1):
                    slot = t * nkv + kh
                    kv = unpack_vec(k_i8, slot)
                    vv = unpack_vec(v_i8, slot)
                    sc = sum(qv[d] * kv[d] for d in range(hd)) * k_sc_f[slot] * attn_scale
                    if softcap > 0.0:
                        sc = softcap * math.tanh(sc / softcap)
                    scores.append(sc)
                    vs.append([vv[d] * v_sc_f[slot] for d in range(hd)])
                m_max = max(scores)
                exps = [math.exp(sc - m_max) for sc in scores]
                denom = sum(exps)
                acc = [0.0] * hd
                for e_w, vv in zip(exps, vs):
                    p = e_w / denom
                    for d in range(hd):
                        acc[d] += p * vv[d]
                ref.extend(acc)
        _assert_close(tag, _u32s_to_f32s(out_buf), ref, 1e-5)

    run_attn_case("gqa_attn.decode_hd80", batch=1, start_pos=5, nq=6, nkv=2, hd=80, sw=0, softcap=0.0, max_seq=8)
    run_attn_case("gqa_attn.decode_pos0_neg_cap", batch=1, start_pos=0, nq=4, nkv=4, hd=64, sw=0, softcap=-5.0, max_seq=8)
    run_attn_case("gqa_attn.prefill_swa_softcap", batch=4, start_pos=2, nq=4, nkv=2, hd=128, sw=3, softcap=50.0, max_seq=8)
    run_attn_case("gqa_attn.hd256_clamp_pos", batch=2, start_pos=3, nq=2, nkv=1, hd=256, sw=0, softcap=30.0, max_seq=4)

    # 5. act_mul: SwiGLU, GeGLU, GPT-OSS SwiGLU (clamped & unclamped)
    n_act = 77
    g_in = [((i % 23) - 11) * 0.9 for i in range(n_act)]
    g_in[0], g_in[1] = -90.0, 25.0
    u_in = [((i % 19) - 9) * 1.1 for i in range(n_act)]
    u_in[0], u_in[1] = 12.0, -12.0
    for kind, lim in [(0, 0.0), (0, 7.0), (1, 0.0), (1, 5.0), (2, 7.0), (2, 0.0)]:
        o_buf = [0] * n_act
        simulate_graph_spirv(
            modules["act_mul"],
            {0: _f32s_to_u32s(g_in), 1: _f32s_to_u32s(u_in), 2: o_buf},
            [n_act, kind, f32_to_u32(lim), 0],
            ((n_act + 31) // 32, 1, 1),
        )
        ref_act: list[float] = []
        for g, u in zip(g_in, u_in):
            if lim > 0.0:
                g = min(g, lim)
                u = min(max(u, -lim), lim)
            if kind == 0:
                sig = 0.0 if g < -80.0 else 1.0 / (1.0 + math.exp(-g))
                ref_act.append(g * sig * u)
            elif kind == 1:
                inner = 0.7978845608028654 * (g + 0.044715 * g * g * g)
                th = math.tanh(min(max(inner, -20.0), 20.0))
                ref_act.append(0.5 * g * (1.0 + th) * u)
            else:
                x = 1.702 * g
                sig = 0.0 if x < -80.0 else 1.0 / (1.0 + math.exp(-x))
                ref_act.append(g * sig * (u + 1.0))
        _assert_close(f"act_mul.kind{kind}_lim{lim}", _u32s_to_f32s(o_buf), ref_act, 1e-5)

    # 6. elem_ops: modes 0, 1, 2, 3
    dst0 = [i * 0.2 - 3.0 for i in range(3 * 35)]
    src0 = [i * 0.1 + 1.0 for i in range(3 * 35)]
    b0 = _f32s_to_u32s(dst0)
    simulate_graph_spirv(
        modules["elem_ops"],
        {0: b0, 1: _f32s_to_u32s(src0)},
        [3, 35, 0, f32_to_u32(0.75), f32_to_u32(-0.5), 0],
        ((3 * 35 + 31) // 32, 1, 1),
    )
    _assert_close("elem_ops.mode0", _u32s_to_f32s(b0), [d * 0.75 + s * (-0.5) for d, s in zip(dst0, src0)], 1e-5)

    dst1 = [i * 0.15 for i in range(4 * 37)]
    bias1 = [((c % 7) - 3) * 0.4 for c in range(37)]
    b1 = _f32s_to_u32s(dst1)
    simulate_graph_spirv(
        modules["elem_ops"],
        {0: b1, 1: _f32s_to_u32s(bias1)},
        [4, 37, 1, 0, 0, 0],
        ((4 * 37 + 31) // 32, 1, 1),
    )
    _assert_close(
        "elem_ops.mode1_bias",
        _u32s_to_f32s(b1),
        [dst1[i] + bias1[i % 37] for i in range(4 * 37)],
        1e-5,
    )

    dst2 = [((i % 21) - 10) * 6.0 for i in range(50)]
    b2 = _f32s_to_u32s(dst2)
    simulate_graph_spirv(
        modules["elem_ops"],
        {0: b2, 1: [0]},
        [1, 50, 2, f32_to_u32(30.0), 0, 0],
        ((50 + 31) // 32, 1, 1),
    )
    _assert_close("elem_ops.mode2_softcap", _u32s_to_f32s(b2), [30.0 * math.tanh(x / 30.0) for x in dst2], 1e-5)

    src3 = [float(i) * 0.25 for i in range(4 * 64)]
    dst3 = [0] * 64
    simulate_graph_spirv(
        modules["elem_ops"],
        {0: dst3, 1: _f32s_to_u32s(src3)},
        [1, 64, 3, 0, 0, 2],
        ((64 + 31) // 32, 1, 1),
    )
    _assert_close("elem_ops.mode3_rowcopy", _u32s_to_f32s(dst3), src3[2 * 64 : 3 * 64], 1e-5)

    # 7. argmax: stride>32, <32, NaNs, -inf, ties across lanes, all-NaN
    logits_100 = [math.sin(i * 0.3) for i in range(100)]
    logits_100[73] = 9.5
    logits_ties_same_lane = [1.0] * 100
    logits_ties_same_lane[5] = 7.25
    logits_ties_same_lane[37] = 7.25
    logits_ties_same_lane[69] = 7.25
    logits_ties_diff_lane = [-1.0] * 100
    logits_ties_diff_lane[11] = 4.5
    logits_ties_diff_lane[25] = 4.5
    logits_ties_diff_lane[70] = 4.5
    argmax_cases: list[tuple[str, list[float], int]] = [
        ("argmax.stride100", logits_100, 73),
        ("argmax.small7", [-5.0, -2.0, -3.5, -2.0, -9.0, -8.0, -10.0], 1),
        ("argmax.nan_neginf", [float("nan"), float("-inf"), -1e38, float("nan"), -4.5, -4.5], 4),
        ("argmax.ties_same_lane", logits_ties_same_lane, 5),
        ("argmax.ties_diff_lane", logits_ties_diff_lane, 11),
        ("argmax.all_nan", [float("nan")] * 40, 0),
    ]
    for tag, logits, expected in argmax_cases:
        out_idx = [9999]
        simulate_graph_spirv(
            modules["argmax"],
            {0: _f32s_to_u32s(logits), 1: out_idx},
            [len(logits), 0],
            (1, 1, 1),
        )
        if out_idx[0] != expected:
            raise AssertionError(f"{tag}: got={out_idx[0]} expected={expected}")


# ---------------------------------------------------------------------------
# C Header Generation
# ---------------------------------------------------------------------------


def format_graph_header(modules: dict[str, list[int]]) -> str:
    lines: list[str] = [
        "#ifndef PRISM_VULKAN_GRAPH_SPIRV_SHADERS_H",
        "#define PRISM_VULKAN_GRAPH_SPIRV_SHADERS_H",
        "",
        "/* AUTO-GENERATED by crates/hal/scripts/gen_vulkan_graph_spirv.py. DO NOT EDIT. */",
        "",
        "#include <stddef.h>",
        "#include <stdint.h>",
        "",
        "#ifndef PRISM_SPIRV_MAGIC",
        "#define PRISM_SPIRV_MAGIC 0x07230203u",
        "#endif",
        "#ifndef PRISM_SPIRV_VERSION_1_3",
        "#define PRISM_SPIRV_VERSION_1_3 0x00010300u",
        "#endif",
        "",
        f"#define PRISM_VK_SPV_GRAPH_MODULE_COUNT {len(SHADER_SPECS)}u",
        f"#define PRISM_VK_SPV_GRAPH_LOCAL_SIZE_X {LOCAL_SIZE_X}u",
        "",
    ]

    for key, sym in SHADER_SPECS:
        words = modules[key]
        csum = fnv1a_words(words)
        macro = sym.upper()
        lines.append(f"#define {macro}_WORDS {len(words)}u")
        lines.append(f"#define {macro}_FNV1A 0x{csum:08X}u")
        lines.append(f"static const uint32_t {sym}[{len(words)}] = {{")
        for i in range(0, len(words), 8):
            chunk = ", ".join(f"0x{w:08X}u" for w in words[i : i + 8])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")

    lines.append("#endif /* PRISM_VULKAN_GRAPH_SPIRV_SHADERS_H */")
    lines.append("")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate & verify pure SPIR-V 1.3 Vulkan Full-Graph compute shaders."
    )
    parser.add_argument(
        "--check", action="store_true", help="Verify header matches generator without writing"
    )
    parser.add_argument(
        "--no-sim", action="store_true", help="Skip 32-lane SPIR-V VM numerical tests"
    )
    args = parser.parse_args()

    hal_dir = Path(__file__).resolve().parents[1]
    out_header = hal_dir / "csrc" / "vulkan" / "vulkan_graph_spirv_shaders.h"

    modules = generate_graph_modules()
    for mod_name, words in modules.items():
        validate_graph_spirv_words(mod_name, words)
    if not args.no_sim:
        verify_all_graph_shaders(modules)

    header_text = format_graph_header(modules)
    if args.check:
        if not out_header.exists():
            print(f"ERROR: missing {out_header}", file=sys.stderr)
            return 1
        existing = out_header.read_text(encoding="utf-8")
        if existing != header_text:
            print(
                "ERROR: vulkan_graph_spirv_shaders.h is out of date with gen_vulkan_graph_spirv.py",
                file=sys.stderr,
            )
            return 1
        print("OK: vulkan_graph_spirv_shaders.h matches gen_vulkan_graph_spirv.py")
    else:
        out_header.write_text(header_text, encoding="utf-8")
        print(f"Generated {out_header}")

    for key, sym in SHADER_SPECS:
        words = modules[key]
        print(f"  {sym}: {len(words)} words, fnv1a=0x{fnv1a_words(words):08X}")
    if not args.no_sim:
        print("  Simulated & verified all 7 Vulkan graph shaders across 32-lane lockstep SPIR-V VM.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
