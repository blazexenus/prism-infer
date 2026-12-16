#!/usr/bin/env python3
"""Deterministic zero-SDK SPIR-V 1.3 emitter for all 25 native GGML GEMV kernels.

Emits three compact, portable SPIR-V 1.3 compute shader word arrays using ONLY
`OpCapability Shader` and `GLSL.std.450` (`UnpackHalf2x16`), standard 32-bit
`uint` SSBO reads with bit-shifts (no `VK_KHR_8bit_storage`, no `Int64`, no
subgroup portability risk), and `local_size_x = 32` Workgroup shared tree
reduction:
  1. `ggml_gemv_std`: F16(0), BF16(1), Q4_0(2), Q8_0(3), F32(6), Q5_0(7),
                      Q5_1(8), IQ4_NL(11), MXFP4(13), Q4_1(14)
  2. `ggml_gemv_k`:   Q4_K(4), Q6_K(5), Q3_K(9), Q5_K(10), IQ4_XS(12), Q2_K(15)
  3. `ggml_gemv_iq`:  IQ2_XXS(16), IQ2_XS(17), IQ3_XXS(18), IQ1_S(19),
                      IQ3_S(20), IQ2_S(21), IQ1_M(22), TQ1_0(23), TQ2_0(24)

Includes:
  - Full structural + SSA dominance + structured CFG validator
  - Full 32-lane SPIR-V VM simulator executing the emitted binary words across
    all 25 GGML formats against an independent Python reference decoder
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import re
import struct
import sys
from typing import Callable

PRISM_SPIRV_MAGIC = 0x07230203
PRISM_SPIRV_VERSION_1_3 = 0x00010300

# PrismGgmlIqTableBlob byte offsets (matches csrc/prism_ggml_iq_tables.h)
IQ_OFF_IQ2XXS_GRID = 0
IQ_OFF_IQ2XS_GRID = 2048
IQ_OFF_IQ2S_GRID = 6144
IQ_OFF_IQ3XXS_GRID = 14336
IQ_OFF_IQ3S_GRID = 15360
IQ_OFF_IQ1S_GRID_GPU = 17408
IQ_OFF_KSIGNS_IQ2XS = 25600
IQ_OFF_KMASK_IQ2XS = 25728
IQ_OFF_KVALUES_IQ4NL = 25736
IQ_OFF_KVALUES_MXFP4 = 25752
IQ_BLOB_BYTES = 25776

# Frozen ABI kinds (matches GgmlQuantKind::as_abi_u32() in src/ggml_quant.rs)
ABI_F16 = 0
ABI_BF16 = 1
ABI_Q4_0 = 2
ABI_Q8_0 = 3
ABI_Q4_K = 4
ABI_Q6_K = 5
ABI_F32 = 6
ABI_Q5_0 = 7
ABI_Q5_1 = 8
ABI_Q3_K = 9
ABI_Q5_K = 10
ABI_IQ4_NL = 11
ABI_IQ4_XS = 12
ABI_MXFP4 = 13
ABI_Q4_1 = 14
ABI_Q2_K = 15
ABI_IQ2_XXS = 16
ABI_IQ2_XS = 17
ABI_IQ3_XXS = 18
ABI_IQ1_S = 19
ABI_IQ3_S = 20
ABI_IQ2_S = 21
ABI_IQ1_M = 22
ABI_TQ1_0 = 23
ABI_TQ2_0 = 24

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
OP_LOGICAL_OR = 166
OP_LOGICAL_AND = 167
OP_SELECT = 169
OP_IEQUAL = 170
OP_INOT_EQUAL = 171
OP_UGREATER_THAN_EQUAL = 174
OP_ULESS_THAN = 176
OP_ULESS_THAN_EQUAL = 178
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

GLSL_UNPACK_HALF2X16 = 62

LOCAL_SIZE_X = 32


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


class SpvKernelBuilder:
    """Minimal SSA builder emitting SPIR-V 1.3 compute shader words."""

    def __init__(self, name: str) -> None:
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
        self._x_elem_base: int | None = None

        # Standard preamble IDs
        self.glsl_id = self.new_id()
        self.void_t = self.new_id()
        self.bool_t = self.new_id()
        self.u32_t = self.new_id()
        self.i32_t = self.new_id()
        self.f32_t = self.new_id()
        self.v2f32_t = self.new_id()
        self.v3u32_t = self.new_id()
        self.fn_void_t = self.new_id()

        self.rt_f32_t = self.new_id()
        self.ssbo_f32_t = self.new_id()
        self.ptr_ssbo_f32_struct = self.new_id()
        self.ptr_ssbo_f32 = self.new_id()

        self.rt_u32_t = self.new_id()
        self.ssbo_u32_t = self.new_id()
        self.ptr_ssbo_u32_struct = self.new_id()
        self.ptr_ssbo_u32 = self.new_id()

        self.pc_struct_t = self.new_id()
        self.ptr_pc_struct = self.new_id()
        self.ptr_pc_u32 = self.new_id()

        self.arr_wg_f32_t = self.new_id()
        self.ptr_wg_arr = self.new_id()
        self.ptr_wg_f32 = self.new_id()

        self.ptr_in_v3u32 = self.new_id()
        self.ptr_fn_u32 = self.new_id()
        self.ptr_fn_f32 = self.new_id()

        # Global variables
        self.var_x = self.new_id()
        self.var_w = self.new_id()
        self.var_y = self.new_id()
        self.var_iq = self.new_id()
        self.var_pc = self.new_id()
        self.var_wg = self.new_id()
        self.var_lid = self.new_id()
        self.var_wid = self.new_id()

        self.main_id = self.new_id()
        self.entry_label = self.new_id()

        self._init_module()

    def new_id(self) -> int:
        i = self._next_id
        self._next_id += 1
        return i

    def _init_module(self) -> None:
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

        # Decorations
        self.decs += inst(OP_DECORATE, self.rt_f32_t, DEC_ARRAY_STRIDE, 4)
        self.decs += inst(OP_DECORATE, self.ssbo_f32_t, DEC_BLOCK)
        self.decs += inst(OP_MEMBER_DECORATE, self.ssbo_f32_t, 0, DEC_OFFSET, 0)

        self.decs += inst(OP_DECORATE, self.rt_u32_t, DEC_ARRAY_STRIDE, 4)
        self.decs += inst(OP_DECORATE, self.ssbo_u32_t, DEC_BLOCK)
        self.decs += inst(OP_MEMBER_DECORATE, self.ssbo_u32_t, 0, DEC_OFFSET, 0)

        for idx, var_id in enumerate((self.var_x, self.var_w, self.var_y, self.var_iq)):
            self.decs += inst(OP_DECORATE, var_id, DEC_DESCRIPTOR_SET, 0)
            self.decs += inst(OP_DECORATE, var_id, DEC_BINDING, idx)

        self.decs += inst(OP_DECORATE, self.pc_struct_t, DEC_BLOCK)
        for member_idx in range(6):
            self.decs += inst(
                OP_MEMBER_DECORATE, self.pc_struct_t, member_idx, DEC_OFFSET, member_idx * 4
            )

        self.decs += inst(OP_DECORATE, self.var_lid, DEC_BUILTIN, BUILTIN_LOCAL_INVOCATION_ID)
        self.decs += inst(OP_DECORATE, self.var_wid, DEC_BUILTIN, BUILTIN_WORKGROUP_ID)

        # Core types
        self.types_consts += inst(OP_TYPE_VOID, self.void_t)
        self.types_consts += inst(OP_TYPE_BOOL, self.bool_t)
        self.types_consts += inst(OP_TYPE_INT, self.u32_t, 32, 0)
        self.types_consts += inst(OP_TYPE_INT, self.i32_t, 32, 1)
        self.types_consts += inst(OP_TYPE_FLOAT, self.f32_t, 32)
        self.types_consts += inst(OP_TYPE_VECTOR, self.v2f32_t, self.f32_t, 2)
        self.types_consts += inst(OP_TYPE_VECTOR, self.v3u32_t, self.u32_t, 3)
        self.types_consts += inst(OP_TYPE_FUNCTION, self.fn_void_t, self.void_t)

        c_32 = self.cu32(LOCAL_SIZE_X)

        # SSBOs
        self.types_consts += inst(OP_TYPE_RUNTIME_ARRAY, self.rt_f32_t, self.f32_t)
        self.types_consts += inst(OP_TYPE_STRUCT, self.ssbo_f32_t, self.rt_f32_t)
        self.types_consts += inst(
            OP_TYPE_POINTER, self.ptr_ssbo_f32_struct, SC_STORAGE_BUFFER, self.ssbo_f32_t
        )
        self.types_consts += inst(
            OP_TYPE_POINTER, self.ptr_ssbo_f32, SC_STORAGE_BUFFER, self.f32_t
        )

        self.types_consts += inst(OP_TYPE_RUNTIME_ARRAY, self.rt_u32_t, self.u32_t)
        self.types_consts += inst(OP_TYPE_STRUCT, self.ssbo_u32_t, self.rt_u32_t)
        self.types_consts += inst(
            OP_TYPE_POINTER, self.ptr_ssbo_u32_struct, SC_STORAGE_BUFFER, self.ssbo_u32_t
        )
        self.types_consts += inst(
            OP_TYPE_POINTER, self.ptr_ssbo_u32, SC_STORAGE_BUFFER, self.u32_t
        )

        self.types_consts += inst(OP_VARIABLE, self.ptr_ssbo_f32_struct, self.var_x, SC_STORAGE_BUFFER)
        self.types_consts += inst(OP_VARIABLE, self.ptr_ssbo_u32_struct, self.var_w, SC_STORAGE_BUFFER)
        self.types_consts += inst(OP_VARIABLE, self.ptr_ssbo_f32_struct, self.var_y, SC_STORAGE_BUFFER)
        self.types_consts += inst(OP_VARIABLE, self.ptr_ssbo_u32_struct, self.var_iq, SC_STORAGE_BUFFER)

        # Push constants (6 x uint32)
        self.types_consts += inst(OP_TYPE_STRUCT, self.pc_struct_t, *([self.u32_t] * 6))
        self.types_consts += inst(
            OP_TYPE_POINTER, self.ptr_pc_struct, SC_PUSH_CONSTANT, self.pc_struct_t
        )
        self.types_consts += inst(OP_TYPE_POINTER, self.ptr_pc_u32, SC_PUSH_CONSTANT, self.u32_t)
        self.types_consts += inst(OP_VARIABLE, self.ptr_pc_struct, self.var_pc, SC_PUSH_CONSTANT)

        # Workgroup shared array float[32]
        self.types_consts += inst(OP_TYPE_ARRAY, self.arr_wg_f32_t, self.f32_t, c_32)
        self.types_consts += inst(OP_TYPE_POINTER, self.ptr_wg_arr, SC_WORKGROUP, self.arr_wg_f32_t)
        self.types_consts += inst(OP_TYPE_POINTER, self.ptr_wg_f32, SC_WORKGROUP, self.f32_t)
        self.types_consts += inst(OP_VARIABLE, self.ptr_wg_arr, self.var_wg, SC_WORKGROUP)

        # BuiltIn input variables
        self.types_consts += inst(OP_TYPE_POINTER, self.ptr_in_v3u32, SC_INPUT, self.v3u32_t)
        self.types_consts += inst(OP_VARIABLE, self.ptr_in_v3u32, self.var_lid, SC_INPUT)
        self.types_consts += inst(OP_VARIABLE, self.ptr_in_v3u32, self.var_wid, SC_INPUT)

        # Function pointer types
        self.types_consts += inst(OP_TYPE_POINTER, self.ptr_fn_u32, SC_FUNCTION, self.u32_t)
        self.types_consts += inst(OP_TYPE_POINTER, self.ptr_fn_f32, SC_FUNCTION, self.f32_t)

    # ---- Constants (always emitted in types_consts section) ----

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
        bits = struct.unpack("<I", struct.pack("<f", float(v)))[0]
        if bits not in self._const_f32:
            cid = self.new_id()
            self._const_f32[bits] = cid
            self.types_consts += inst(OP_CONSTANT, self.f32_t, cid, bits)
        return self._const_f32[bits]

    # ---- Function Variables & Primitive Ops ----

    def var_u32(self, init: int | None = None) -> int:
        vid = self.new_id()
        self.func_vars += inst(OP_VARIABLE, self.ptr_fn_u32, vid, SC_FUNCTION)
        if init is not None:
            self.store(vid, init)
        return vid

    def var_f32(self, init: int | None = None) -> int:
        vid = self.new_id()
        self.func_vars += inst(OP_VARIABLE, self.ptr_fn_f32, vid, SC_FUNCTION)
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

    def _bin(self, op: int, ty: int, a: int, b: int) -> int:
        r = self.new_id()
        self.body += inst(op, ty, r, a, b)
        return r

    def _un(self, op: int, ty: int, a: int) -> int:
        r = self.new_id()
        self.body += inst(op, ty, r, a)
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

    def bxor(self, a: int, b: int) -> int:
        return self._bin(OP_BITWISE_XOR, self.u32_t, a, b)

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

    def ugte(self, a: int, b: int) -> int:
        return self._bin(OP_UGREATER_THAN_EQUAL, self.bool_t, a, b)

    def ieq(self, a: int, b: int) -> int:
        return self._bin(OP_IEQUAL, self.bool_t, a, b)

    def ine(self, a: int, b: int) -> int:
        return self._bin(OP_INOT_EQUAL, self.bool_t, a, b)

    def land(self, a: int, b: int) -> int:
        return self._bin(OP_LOGICAL_AND, self.bool_t, a, b)

    def lor(self, a: int, b: int) -> int:
        return self._bin(OP_LOGICAL_OR, self.bool_t, a, b)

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

    def extract(self, ty: int, vec: int, idx: int) -> int:
        r = self.new_id()
        self.body += inst(OP_COMPOSITE_EXTRACT, ty, r, vec, idx)
        return r

    def unpack_half2x16(self, u32_val: int) -> tuple[int, int]:
        v = self.new_id()
        self.body += inst(OP_EXT_INST, self.v2f32_t, v, self.glsl_id, GLSL_UNPACK_HALF2X16, u32_val)
        return (self.extract(self.f32_t, v, 0), self.extract(self.f32_t, v, 1))

    def f16_to_f32(self, u16_bits: int) -> int:
        lo, _ = self.unpack_half2x16(self.band(u16_bits, self.cu32(0xFFFF)))
        return lo

    def bf16_to_f32(self, u16_bits: int) -> int:
        return self.bitcast(self.f32_t, self.shl(u16_bits, self.cu32(16)))

    def u8_to_i8_f32(self, u8_val: int) -> int:
        shifted = self.shl(u8_val, self.cu32(24))
        s32 = self.ashr_i32(self.bitcast(self.i32_t, shifted), self.ci32(24))
        return self.s2f(s32)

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

    def while_gt0(self, var_ptr: int, body_fn: Callable[[int], None], update_fn: Callable[[int], int]) -> None:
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

    # ---- Buffer Access Helpers ----

    def set_x_elem_base(self, base_id: int) -> None:
        self._x_elem_base = base_id

    def read_pc(self, member_idx: int) -> int:
        p = self.access(self.ptr_pc_u32, self.var_pc, self.cu32(member_idx))
        return self.load(self.u32_t, p)

    def read_x(self, idx: int) -> int:
        actual_idx = self.add(self._x_elem_base, idx) if self._x_elem_base is not None else idx
        p = self.access(self.ptr_ssbo_f32, self.var_x, self.cu32(0), actual_idx)
        return self.load(self.f32_t, p)

    def write_y(self, idx: int, val: int) -> None:
        p = self.access(self.ptr_ssbo_f32, self.var_y, self.cu32(0), idx)
        self.store(p, val)

    def read_w_word(self, word_idx: int) -> int:
        p = self.access(self.ptr_ssbo_u32, self.var_w, self.cu32(0), word_idx)
        return self.load(self.u32_t, p)

    def read_iq_word(self, word_idx: int) -> int:
        p = self.access(self.ptr_ssbo_u32, self.var_iq, self.cu32(0), word_idx)
        return self.load(self.u32_t, p)

    def read_wg(self, idx: int) -> int:
        p = self.access(self.ptr_wg_f32, self.var_wg, idx)
        return self.load(self.f32_t, p)

    def write_wg(self, idx: int, val: int) -> None:
        p = self.access(self.ptr_wg_f32, self.var_wg, idx)
        self.store(p, val)

    def read_w_u8(self, byte_off: int) -> int:
        wi = self.shr(byte_off, self.cu32(2))
        sh = self.shl(self.band(byte_off, self.cu32(3)), self.cu32(3))
        w = self.read_w_word(wi)
        return self.band(self.shr(w, sh), self.cu32(0xFF))

    def read_w_i8_f32(self, byte_off: int) -> int:
        return self.u8_to_i8_f32(self.read_w_u8(byte_off))

    def read_w_u16_le(self, byte_off: int) -> int:
        wi = self.shr(byte_off, self.cu32(2))
        rem = self.band(byte_off, self.cu32(3))
        w0 = self.read_w_word(wi)
        out_var = self.var_u32()

        def on_rem3() -> None:
            w1 = self.read_w_word(self.add(wi, self.cu32(1)))
            v = self.bor(self.shr(w0, self.cu32(24)), self.shl(self.band(w1, self.cu32(0xFF)), self.cu32(8)))
            self.store(out_var, v)

        def on_aligned() -> None:
            v = self.band(self.shr(w0, self.shl(rem, self.cu32(3))), self.cu32(0xFFFF))
            self.store(out_var, v)

        self.if_else(self.ieq(rem, self.cu32(3)), on_rem3, on_aligned)
        return self.load(self.u32_t, out_var)

    def read_w_u32_le(self, byte_off: int) -> int:
        wi = self.shr(byte_off, self.cu32(2))
        rem = self.band(byte_off, self.cu32(3))
        w0 = self.read_w_word(wi)
        out_var = self.var_u32()

        def on_rem0() -> None:
            self.store(out_var, w0)

        def on_unaligned() -> None:
            w1 = self.read_w_word(self.add(wi, self.cu32(1)))
            sh = self.shl(rem, self.cu32(3))
            inv_sh = self.sub(self.cu32(32), sh)
            self.store(out_var, self.bor(self.shr(w0, sh), self.shl(w1, inv_sh)))

        self.if_else(self.ieq(rem, self.cu32(0)), on_rem0, on_unaligned)
        return self.load(self.u32_t, out_var)

    def read_iq_u8(self, byte_off: int) -> int:
        wi = self.shr(byte_off, self.cu32(2))
        sh = self.shl(self.band(byte_off, self.cu32(3)), self.cu32(3))
        w = self.read_iq_word(wi)
        return self.band(self.shr(w, sh), self.cu32(0xFF))

    def read_iq_i8_f32(self, byte_off: int) -> int:
        return self.u8_to_i8_f32(self.read_iq_u8(byte_off))

    def read_iq_u64_mag_f32(self, grid_byte_off: int, idx: int, j: int) -> int:
        word_base = self.cu32(grid_byte_off >> 2)
        wi = self.add(word_base, self.add(self.shl(idx, self.cu32(1)), self.shr(j, self.cu32(2))))
        w = self.read_iq_word(wi)
        sh = self.shl(self.band(j, self.cu32(3)), self.cu32(3))
        return self.u2f(self.band(self.shr(w, sh), self.cu32(0xFF)))

    # ---- Finalization ----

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
# Kernel Emitters (3 compact modules covering all 25 GGML ABI kinds 0..=24)
# ---------------------------------------------------------------------------


def build_gemv_module(
    name: str,
    emit_cases_fn: Callable[[SpvKernelBuilder, int, int, int, int, int], list[tuple[int, Callable[[], None]]]],
) -> list[int]:
    b = SpvKernelBuilder(name)

    lid_v3 = b.load(b.v3u32_t, b.var_lid)
    lid = b.extract(b.u32_t, lid_v3, 0)
    wid_v3 = b.load(b.v3u32_t, b.var_wid)
    wid = b.extract(b.u32_t, wid_v3, 0)
    wid_y = b.extract(b.u32_t, wid_v3, 1)

    out_dim = b.read_pc(0)
    in_dim = b.read_pc(1)
    row_offset = b.read_pc(2)
    row_bytes = b.read_pc(3)
    abi_kind = b.read_pc(4)

    row = b.add(wid, row_offset)
    x_elem_base = b.mul(wid_y, in_dim)
    y_elem_base = b.mul(wid_y, out_dim)
    b.set_x_elem_base(x_elem_base)
    acc_var = b.var_f32(b.cf32(0.0))

    def in_bounds() -> None:
        row_base = b.mul(row, row_bytes)
        cases = emit_cases_fn(b, lid, in_dim, row_base, acc_var, abi_kind)
        b.switch_cases(abi_kind, cases)

        # Workgroup 32-lane tree reduction in shared float[32]
        b.write_wg(lid, b.load(b.f32_t, acc_var))
        b.barrier()

        stride_var = b.var_u32(b.cu32(16))

        def reduce_step(stride: int) -> None:
            def do_add() -> None:
                s0 = b.read_wg(lid)
                s1 = b.read_wg(b.add(lid, stride))
                b.write_wg(lid, b.fadd(s0, s1))

            b.if_then(b.ult(lid, stride), do_add)
            b.barrier()

        b.while_gt0(stride_var, reduce_step, lambda cur: b.shr(cur, b.cu32(1)))

        b.if_then(
            b.ieq(lid, b.cu32(0)),
            lambda: b.write_y(b.add(y_elem_base, row), b.read_wg(b.cu32(0))),
        )

    b.if_then(b.ult(row, out_dim), in_bounds)
    b.body += inst(OP_RETURN)
    return b.finalize()


def emit_std_cases(
    b: SpvKernelBuilder, lid: int, in_dim: int, row_base: int, acc_var: int, _abi: int
) -> list[tuple[int, Callable[[], None]]]:
    j = b.band(lid, b.cu32(15))
    is_hi = b.ine(b.shr(lid, b.cu32(4)), b.cu32(0))

    def emit_f16() -> None:
        def step(i: int) -> None:
            w = b.f16_to_f32(b.read_w_u16_le(b.add(row_base, b.shl(i, b.cu32(1)))))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, b.read_x(i))))

        b.for_loop(lid, in_dim, b.cu32(32), step)

    def emit_bf16() -> None:
        def step(i: int) -> None:
            w = b.bf16_to_f32(b.read_w_u16_le(b.add(row_base, b.shl(i, b.cu32(1)))))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, b.read_x(i))))

        b.for_loop(lid, in_dim, b.cu32(32), step)

    def emit_f32() -> None:
        def step(i: int) -> None:
            w = b.bitcast(b.f32_t, b.read_w_u32_le(b.add(row_base, b.shl(i, b.cu32(2)))))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, b.read_x(i))))

        b.for_loop(lid, in_dim, b.cu32(32), step)

    def emit_q4_0() -> None:
        n_blocks = b.shr(in_dim, b.cu32(5))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(18)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            bv = b.read_w_u8(b.add(blk, b.add(b.cu32(2), j)))
            q_u = b.select(b.u32_t, is_hi, b.shr(bv, b.cu32(4)), b.band(bv, b.cu32(0x0F)))
            w = b.fmul(b.fsub(b.u2f(q_u), b.cf32(8.0)), d)
            xv = b.read_x(b.add(b.shl(blk_idx, b.cu32(5)), lid))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_q4_1() -> None:
        n_blocks = b.shr(in_dim, b.cu32(5))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(20)))
            d, m = b.unpack_half2x16(b.read_w_u32_le(blk))
            bv = b.read_w_u8(b.add(blk, b.add(b.cu32(4), j)))
            q_u = b.select(b.u32_t, is_hi, b.shr(bv, b.cu32(4)), b.band(bv, b.cu32(0x0F)))
            w = b.fadd(b.fmul(b.u2f(q_u), d), m)
            xv = b.read_x(b.add(b.shl(blk_idx, b.cu32(5)), lid))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_q5_0() -> None:
        n_blocks = b.shr(in_dim, b.cu32(5))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(22)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            qh = b.read_w_u32_le(b.add(blk, b.cu32(2)))
            bv = b.read_w_u8(b.add(blk, b.add(b.cu32(6), j)))
            xh = b.shl(b.band(b.shr(qh, lid), b.cu32(1)), b.cu32(4))
            q_lo = b.select(b.u32_t, is_hi, b.shr(bv, b.cu32(4)), b.band(bv, b.cu32(0x0F)))
            q_u = b.bor(q_lo, xh)
            w = b.fmul(b.fsub(b.u2f(q_u), b.cf32(16.0)), d)
            xv = b.read_x(b.add(b.shl(blk_idx, b.cu32(5)), lid))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_q5_1() -> None:
        n_blocks = b.shr(in_dim, b.cu32(5))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(24)))
            d, m = b.unpack_half2x16(b.read_w_u32_le(blk))
            qh = b.read_w_u32_le(b.add(blk, b.cu32(4)))
            bv = b.read_w_u8(b.add(blk, b.add(b.cu32(8), j)))
            xh = b.shl(b.band(b.shr(qh, lid), b.cu32(1)), b.cu32(4))
            q_lo = b.select(b.u32_t, is_hi, b.shr(bv, b.cu32(4)), b.band(bv, b.cu32(0x0F)))
            q_u = b.bor(q_lo, xh)
            w = b.fadd(b.fmul(b.u2f(q_u), d), m)
            xv = b.read_x(b.add(b.shl(blk_idx, b.cu32(5)), lid))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_q8_0() -> None:
        n_blocks = b.shr(in_dim, b.cu32(5))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(34)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            q = b.read_w_i8_f32(b.add(blk, b.add(b.cu32(2), lid)))
            xv = b.read_x(b.add(b.shl(blk_idx, b.cu32(5)), lid))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(b.fmul(q, d), xv)))

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_iq4_nl() -> None:
        n_blocks = b.shr(in_dim, b.cu32(5))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(18)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            bv = b.read_w_u8(b.add(blk, b.add(b.cu32(2), j)))
            nib = b.select(b.u32_t, is_hi, b.shr(bv, b.cu32(4)), b.band(bv, b.cu32(0x0F)))
            q = b.read_iq_i8_f32(b.add(b.cu32(IQ_OFF_KVALUES_IQ4NL), nib))
            xv = b.read_x(b.add(b.shl(blk_idx, b.cu32(5)), lid))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(b.fmul(q, d), xv)))

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_mxfp4() -> None:
        n_blocks = b.shr(in_dim, b.cu32(5))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(17)))
            e = b.read_w_u8(blk)
            # e8m0_to_fp32_half: (e < 2) ? (0x00200000 << (e & 1)) : ((e - 1) << 23)
            sub_bits = b.shl(b.cu32(0x00200000), b.band(e, b.cu32(1)))
            norm_bits = b.shl(b.sub(e, b.cu32(1)), b.cu32(23))
            d = b.bitcast(b.f32_t, b.select(b.u32_t, b.ult(e, b.cu32(2)), sub_bits, norm_bits))
            bv = b.read_w_u8(b.add(blk, b.add(b.cu32(1), j)))
            nib = b.select(b.u32_t, is_hi, b.shr(bv, b.cu32(4)), b.band(bv, b.cu32(0x0F)))
            q = b.read_iq_i8_f32(b.add(b.cu32(IQ_OFF_KVALUES_MXFP4), nib))
            xv = b.read_x(b.add(b.shl(blk_idx, b.cu32(5)), lid))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(b.fmul(q, d), xv)))

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    return [
        (ABI_F16, emit_f16),
        (ABI_BF16, emit_bf16),
        (ABI_Q4_0, emit_q4_0),
        (ABI_Q8_0, emit_q8_0),
        (ABI_F32, emit_f32),
        (ABI_Q5_0, emit_q5_0),
        (ABI_Q5_1, emit_q5_1),
        (ABI_IQ4_NL, emit_iq4_nl),
        (ABI_MXFP4, emit_mxfp4),
        (ABI_Q4_1, emit_q4_1),
    ]


def _decode_q4k_q5k_chunk_scales(
    b: SpvKernelBuilder, c: int, s0: int, s1: int, s2: int
) -> tuple[int, int, int, int]:
    """Returns (sc1_u32, mn1_u32, sc2_u32, mn2_u32) for chunk `c` in 0..3."""
    sc1_v = b.var_u32()
    mn1_v = b.var_u32()
    sc2_v = b.var_u32()
    mn2_v = b.var_u32()

    def low_chunks() -> None:
        sh_lo = b.shl(c, b.cu32(4))  # (c * 2) * 8
        sh_hi = b.add(sh_lo, b.cu32(8))  # (c * 2 + 1) * 8
        b.store(sc1_v, b.band(b.shr(s0, sh_lo), b.cu32(63)))
        b.store(mn1_v, b.band(b.shr(s1, sh_lo), b.cu32(63)))
        b.store(sc2_v, b.band(b.shr(s0, sh_hi), b.cu32(63)))
        b.store(mn2_v, b.band(b.shr(s1, sh_hi), b.cu32(63)))

    def high_chunks() -> None:
        sh0 = b.shl(b.sub(c, b.cu32(2)), b.cu32(4))  # ((c - 2) * 2) * 8
        sh1 = b.add(sh0, b.cu32(8))
        sh0_6 = b.add(sh0, b.cu32(6))
        sh1_6 = b.add(sh1, b.cu32(6))
        sc1 = b.bor(
            b.band(b.shr(s2, sh0), b.cu32(0x0F)),
            b.shl(b.band(b.shr(s0, sh0_6), b.cu32(3)), b.cu32(4)),
        )
        mn1 = b.bor(
            b.band(b.shr(s2, b.add(sh0, b.cu32(4))), b.cu32(0x0F)),
            b.shl(b.band(b.shr(s1, sh0_6), b.cu32(3)), b.cu32(4)),
        )
        sc2 = b.bor(
            b.band(b.shr(s2, sh1), b.cu32(0x0F)),
            b.shl(b.band(b.shr(s0, sh1_6), b.cu32(3)), b.cu32(4)),
        )
        mn2 = b.bor(
            b.band(b.shr(s2, b.add(sh1, b.cu32(4))), b.cu32(0x0F)),
            b.shl(b.band(b.shr(s1, sh1_6), b.cu32(3)), b.cu32(4)),
        )
        b.store(sc1_v, sc1)
        b.store(mn1_v, mn1)
        b.store(sc2_v, sc2)
        b.store(mn2_v, mn2)

    b.if_else(b.ult(c, b.cu32(2)), low_chunks, high_chunks)
    return (
        b.load(b.u32_t, sc1_v),
        b.load(b.u32_t, mn1_v),
        b.load(b.u32_t, sc2_v),
        b.load(b.u32_t, mn2_v),
    )


def emit_k_cases(
    b: SpvKernelBuilder, lid: int, in_dim: int, row_base: int, acc_var: int, _abi: int
) -> list[tuple[int, Callable[[], None]]]:
    n_blocks = b.shr(in_dim, b.cu32(8))
    half_idx = b.shr(lid, b.cu32(4))

    def emit_q4_k() -> None:
        c = b.shr(lid, b.cu32(3))
        m0 = b.shl(b.band(lid, b.cu32(7)), b.cu32(2))
        qs_off = b.shl(lid, b.cu32(2))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(144)))
            x_base = b.add(b.shl(blk_idx, b.cu32(8)), b.add(b.shl(c, b.cu32(6)), m0))
            d, dmin = b.unpack_half2x16(b.read_w_u32_le(blk))
            s0 = b.read_w_u32_le(b.add(blk, b.cu32(4)))
            s1 = b.read_w_u32_le(b.add(blk, b.cu32(8)))
            s2 = b.read_w_u32_le(b.add(blk, b.cu32(12)))
            sc1, mn1, sc2, mn2 = _decode_q4k_q5k_chunk_scales(b, c, s0, s1, s2)
            dl1 = b.fmul(d, b.u2f(sc1))
            ml1 = b.fmul(dmin, b.u2f(mn1))
            dl2 = b.fmul(d, b.u2f(sc2))
            ml2 = b.fmul(dmin, b.u2f(mn2))
            q4 = b.read_w_u32_le(b.add(blk, b.add(b.cu32(16), qs_off)))
            local_acc = b.load(b.f32_t, acc_var)
            for k in range(4):
                qb = b.band(b.shr(q4, b.cu32(k * 8)), b.cu32(0xFF))
                w1 = b.fsub(b.fmul(dl1, b.u2f(b.band(qb, b.cu32(0x0F)))), ml1)
                w2 = b.fsub(b.fmul(dl2, b.u2f(b.shr(qb, b.cu32(4)))), ml2)
                x1 = b.read_x(b.add(x_base, b.cu32(k)))
                x2 = b.read_x(b.add(x_base, b.cu32(32 + k)))
                local_acc = b.fadd(local_acc, b.fmul(w1, x1))
                local_acc = b.fadd(local_acc, b.fmul(w2, x2))
            b.store(acc_var, local_acc)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_q5_k() -> None:
        c = b.shr(lid, b.cu32(3))
        m0 = b.shl(b.band(lid, b.cu32(7)), b.cu32(2))
        qs_off = b.shl(lid, b.cu32(2))
        c2 = b.shl(c, b.cu32(1))
        c2_p1 = b.add(c2, b.cu32(1))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(176)))
            x_base = b.add(b.shl(blk_idx, b.cu32(8)), b.add(b.shl(c, b.cu32(6)), m0))
            d, dmin = b.unpack_half2x16(b.read_w_u32_le(blk))
            s0 = b.read_w_u32_le(b.add(blk, b.cu32(4)))
            s1 = b.read_w_u32_le(b.add(blk, b.cu32(8)))
            s2 = b.read_w_u32_le(b.add(blk, b.cu32(12)))
            sc1, mn1, sc2, mn2 = _decode_q4k_q5k_chunk_scales(b, c, s0, s1, s2)
            dl1 = b.fmul(d, b.u2f(sc1))
            ml1 = b.fmul(dmin, b.u2f(mn1))
            dl2 = b.fmul(d, b.u2f(sc2))
            ml2 = b.fmul(dmin, b.u2f(mn2))
            qh4 = b.read_w_u32_le(b.add(blk, b.add(b.cu32(16), m0)))
            q4 = b.read_w_u32_le(b.add(blk, b.add(b.cu32(48), qs_off)))
            local_acc = b.load(b.f32_t, acc_var)
            for k in range(4):
                qb = b.band(b.shr(q4, b.cu32(k * 8)), b.cu32(0xFF))
                qhb = b.band(b.shr(qh4, b.cu32(k * 8)), b.cu32(0xFF))
                hi1 = b.shl(b.band(b.shr(qhb, c2), b.cu32(1)), b.cu32(4))
                hi2 = b.shl(b.band(b.shr(qhb, c2_p1), b.cu32(1)), b.cu32(4))
                q1 = b.add(b.band(qb, b.cu32(0x0F)), hi1)
                q2 = b.add(b.shr(qb, b.cu32(4)), hi2)
                w1 = b.fsub(b.fmul(dl1, b.u2f(q1)), ml1)
                w2 = b.fsub(b.fmul(dl2, b.u2f(q2)), ml2)
                x1 = b.read_x(b.add(x_base, b.cu32(k)))
                x2 = b.read_x(b.add(x_base, b.cu32(32 + k)))
                local_acc = b.fadd(local_acc, b.fmul(w1, x1))
                local_acc = b.fadd(local_acc, b.fmul(w2, x2))
            b.store(acc_var, local_acc)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_q6_k() -> None:
        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(210)))
            d = b.f16_to_f32(b.read_w_u16_le(b.add(blk, b.cu32(208))))
            b_acc = b.cf32(0.0)
            for hi in range(2):
                ql_base = b.add(blk, b.cu32(hi * 64))
                qh_base = b.add(blk, b.cu32(128 + hi * 32))
                sc_base = b.add(blk, b.cu32(192 + hi * 8))
                x_base = b.add(b.shl(blk_idx, b.cu32(8)), b.cu32(hi * 128))
                qh_v = b.read_w_u8(b.add(qh_base, lid))
                ql0 = b.read_w_u8(b.add(ql_base, lid))
                ql1 = b.read_w_u8(b.add(ql_base, b.add(lid, b.cu32(32))))

                q1 = b.fsub(b.u2f(b.bor(b.band(ql0, b.cu32(0x0F)), b.shl(b.band(qh_v, b.cu32(3)), b.cu32(4)))), b.cf32(32.0))
                q2 = b.fsub(b.u2f(b.bor(b.band(ql1, b.cu32(0x0F)), b.shl(b.band(b.shr(qh_v, b.cu32(2)), b.cu32(3)), b.cu32(4)))), b.cf32(32.0))
                q3 = b.fsub(b.u2f(b.bor(b.shr(ql0, b.cu32(4)), b.shl(b.band(b.shr(qh_v, b.cu32(4)), b.cu32(3)), b.cu32(4)))), b.cf32(32.0))
                q4 = b.fsub(b.u2f(b.bor(b.shr(ql1, b.cu32(4)), b.shl(b.band(b.shr(qh_v, b.cu32(6)), b.cu32(3)), b.cu32(4)))), b.cf32(32.0))

                s0 = b.read_w_i8_f32(b.add(sc_base, half_idx))
                s1 = b.read_w_i8_f32(b.add(sc_base, b.add(half_idx, b.cu32(2))))
                s2 = b.read_w_i8_f32(b.add(sc_base, b.add(half_idx, b.cu32(4))))
                s3 = b.read_w_i8_f32(b.add(sc_base, b.add(half_idx, b.cu32(6))))

                x0 = b.read_x(b.add(x_base, lid))
                x1 = b.read_x(b.add(x_base, b.add(lid, b.cu32(32))))
                x2 = b.read_x(b.add(x_base, b.add(lid, b.cu32(64))))
                x3 = b.read_x(b.add(x_base, b.add(lid, b.cu32(96))))

                b_acc = b.fadd(b_acc, b.fmul(b.fmul(s0, q1), x0))
                b_acc = b.fadd(b_acc, b.fmul(b.fmul(s1, q2), x1))
                b_acc = b.fadd(b_acc, b.fmul(b.fmul(s2, q3), x2))
                b_acc = b.fadd(b_acc, b.fmul(b.fmul(s3, q4), x3))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(d, b_acc)))

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_q3_k() -> None:
        k_mask1 = b.cu32(0x03030303)
        k_mask2 = b.cu32(0x0F0F0F0F)

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(110)))
            a0 = b.read_w_u32_le(b.add(blk, b.cu32(96)))
            a1 = b.read_w_u32_le(b.add(blk, b.cu32(100)))
            tmp = b.read_w_u32_le(b.add(blk, b.cu32(104)))
            w_sc = [
                b.bor(b.band(a0, k_mask2), b.shl(b.band(tmp, k_mask1), b.cu32(4))),
                b.bor(b.band(a1, k_mask2), b.shl(b.band(b.shr(tmp, b.cu32(2)), k_mask1), b.cu32(4))),
                b.bor(b.band(b.shr(a0, b.cu32(4)), k_mask2), b.shl(b.band(b.shr(tmp, b.cu32(4)), k_mask1), b.cu32(4))),
                b.bor(b.band(b.shr(a1, b.cu32(4)), k_mask2), b.shl(b.band(b.shr(tmp, b.cu32(6)), k_mask1), b.cu32(4))),
            ]
            d_all = b.f16_to_f32(b.read_w_u16_le(b.add(blk, b.cu32(108))))
            hm_b = b.read_w_u8(b.add(blk, lid))
            x_base = b.shl(blk_idx, b.cu32(8))
            b_acc = b.cf32(0.0)
            for chunk in range(2):
                qb = b.read_w_u8(b.add(blk, b.add(b.cu32(32 + chunk * 32), lid)))
                for it in range(4):
                    m = b.cu32(1 << (chunk * 4 + it))
                    hm_zero = b.ine(b.band(hm_b, m), b.cu32(0))
                    hm_bias = b.select(b.f32_t, hm_zero, b.cf32(0.0), b.cf32(4.0))
                    w_word = w_sc[chunk * 2 + (it >> 1)]
                    byte_pos = b.add(b.cu32((it & 1) * 2), half_idx)
                    sc_u = b.band(b.shr(w_word, b.shl(byte_pos, b.cu32(3))), b.cu32(0xFF))
                    s = b.fsub(b.u2f(sc_u), b.cf32(32.0))
                    q2 = b.band(b.shr(qb, b.cu32(it * 2)), b.cu32(3))
                    qv = b.fsub(b.u2f(q2), hm_bias)
                    xv = b.read_x(b.add(x_base, b.add(b.cu32((chunk * 4 + it) * 32), lid)))
                    b_acc = b.fadd(b_acc, b.fmul(b.fmul(s, qv), xv))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(d_all, b_acc)))

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_q2_k() -> None:
        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(84)))
            d, dmin = b.unpack_half2x16(b.read_w_u32_le(b.add(blk, b.cu32(80))))
            x_base = b.shl(blk_idx, b.cu32(8))
            local_acc = b.load(b.f32_t, acc_var)
            for chunk in range(2):
                qb = b.read_w_u8(b.add(blk, b.add(b.cu32(16 + chunk * 32), lid)))
                for it in range(4):
                    sc = b.read_w_u8(b.add(blk, b.add(b.cu32(chunk * 8 + it * 2), half_idx)))
                    dl = b.fmul(d, b.u2f(b.band(sc, b.cu32(0x0F))))
                    ml = b.fmul(dmin, b.u2f(b.shr(sc, b.cu32(4))))
                    qv = b.band(b.shr(qb, b.cu32(it * 2)), b.cu32(3))
                    w = b.fsub(b.fmul(dl, b.u2f(qv)), ml)
                    xv = b.read_x(b.add(x_base, b.add(b.cu32(chunk * 128 + it * 32), lid)))
                    local_acc = b.fadd(local_acc, b.fmul(w, xv))
            b.store(acc_var, local_acc)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_iq4_xs() -> None:
        j = b.band(lid, b.cu32(15))
        is_hi = b.ine(b.shr(lid, b.cu32(4)), b.cu32(0))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(136)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            scales_h = b.read_w_u16_le(b.add(blk, b.cu32(2)))
            scales_l = b.read_w_u32_le(b.add(blk, b.cu32(4)))
            x_base = b.shl(blk_idx, b.cu32(8))

            def sub_step(ib: int) -> None:
                ls_lo = b.band(b.shr(scales_l, b.shl(ib, b.cu32(2))), b.cu32(0x0F))
                ls_hi = b.shl(b.band(b.shr(scales_h, b.shl(ib, b.cu32(1))), b.cu32(3)), b.cu32(4))
                dl = b.fmul(d, b.fsub(b.u2f(b.bor(ls_lo, ls_hi)), b.cf32(32.0)))
                bv = b.read_w_u8(b.add(blk, b.add(b.cu32(8), b.add(b.shl(ib, b.cu32(4)), j))))
                nib = b.select(b.u32_t, is_hi, b.shr(bv, b.cu32(4)), b.band(bv, b.cu32(0x0F)))
                q = b.read_iq_i8_f32(b.add(b.cu32(IQ_OFF_KVALUES_IQ4NL), nib))
                xv = b.read_x(b.add(x_base, b.add(b.shl(ib, b.cu32(5)), lid)))
                b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(b.fmul(q, dl), xv)))

            b.for_loop(b.cu32(0), b.cu32(8), b.cu32(1), sub_step)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    return [
        (ABI_Q4_K, emit_q4_k),
        (ABI_Q6_K, emit_q6_k),
        (ABI_Q3_K, emit_q3_k),
        (ABI_Q5_K, emit_q5_k),
        (ABI_IQ4_XS, emit_iq4_xs),
        (ABI_Q2_K, emit_q2_k),
    ]


def emit_iq_cases(
    b: SpvKernelBuilder, lid: int, in_dim: int, row_base: int, acc_var: int, _abi: int
) -> list[tuple[int, Callable[[], None]]]:
    n_blocks = b.shr(in_dim, b.cu32(8))
    l = b.shr(lid, b.cu32(3))
    j = b.band(lid, b.cu32(7))
    sign_mask = b.shl(b.cu32(1), j)
    l_lt2 = b.ult(l, b.cu32(2))
    jh = b.shr(j, b.cu32(2))

    def iq_signed_w(mag: int, signs: int, db: int) -> int:
        neg_cond = b.ine(b.band(signs, sign_mask), b.cu32(0))
        signed_mag = b.select(b.f32_t, neg_cond, b.fneg(mag), mag)
        return b.fmul(db, signed_mag)

    def iq1s_elem(grid_u32: int) -> int:
        g_shift = b.add(b.shl(b.band(j, b.cu32(3)), b.cu32(3)), b.shl(b.shr(j, b.cu32(2)), b.cu32(2)))
        return b.fsub(b.u2f(b.band(b.shr(grid_u32, g_shift), b.cu32(0x0F))), b.cf32(1.0))

    def emit_iq2_xxs() -> None:
        sh_7l = b.mul(l, b.cu32(7))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(66)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            x_base = b.shl(blk_idx, b.cu32(8))

            def sub_step(ib: int) -> None:
                c = b.add(blk, b.add(b.cu32(2), b.shl(ib, b.cu32(3))))
                aux32 = b.read_w_u32_le(b.add(c, b.cu32(4)))
                db = b.fmul(b.fmul(d, b.fadd(b.cf32(0.5), b.u2f(b.shr(aux32, b.cu32(28))))), b.cf32(0.25))
                grid_idx = b.read_w_u8(b.add(c, l))
                mag = b.read_iq_u64_mag_f32(IQ_OFF_IQ2XXS_GRID, grid_idx, j)
                sign_idx = b.band(b.shr(aux32, sh_7l), b.cu32(127))
                signs = b.read_iq_u8(b.add(b.cu32(IQ_OFF_KSIGNS_IQ2XS), sign_idx))
                w = iq_signed_w(mag, signs, db)
                xv = b.read_x(b.add(x_base, b.add(b.shl(ib, b.cu32(5)), lid)))
                b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

            b.for_loop(b.cu32(0), b.cu32(8), b.cu32(1), sub_step)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_iq2_xs() -> None:
        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(74)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            x_base = b.shl(blk_idx, b.cu32(8))

            def sub_step(ib: int) -> None:
                sc = b.read_w_u8(b.add(blk, b.add(b.cu32(66), ib)))
                sc_nib = b.select(b.u32_t, l_lt2, b.band(sc, b.cu32(0x0F)), b.shr(sc, b.cu32(4)))
                db = b.fmul(b.fmul(d, b.fadd(b.cf32(0.5), b.u2f(sc_nib))), b.cf32(0.25))
                q = b.read_w_u16_le(b.add(blk, b.add(b.cu32(2), b.shl(b.add(b.shl(ib, b.cu32(2)), l), b.cu32(1)))))
                mag = b.read_iq_u64_mag_f32(IQ_OFF_IQ2XS_GRID, b.band(q, b.cu32(511)), j)
                signs = b.read_iq_u8(b.add(b.cu32(IQ_OFF_KSIGNS_IQ2XS), b.shr(q, b.cu32(9))))
                w = iq_signed_w(mag, signs, db)
                xv = b.read_x(b.add(x_base, b.add(b.shl(ib, b.cu32(5)), lid)))
                b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

            b.for_loop(b.cu32(0), b.cu32(8), b.cu32(1), sub_step)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_iq3_xxs() -> None:
        sh_7l = b.mul(l, b.cu32(7))
        grid_word_base = b.cu32(IQ_OFF_IQ3XXS_GRID >> 2)
        mag_sh = b.shl(b.band(j, b.cu32(3)), b.cu32(3))
        sub_off = b.add(b.shl(l, b.cu32(1)), jh)

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(98)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            x_base = b.shl(blk_idx, b.cu32(8))

            def sub_step(ib: int) -> None:
                aux32 = b.read_w_u32_le(b.add(blk, b.add(b.cu32(66), b.shl(ib, b.cu32(2)))))
                db = b.fmul(b.fmul(d, b.fadd(b.cf32(0.5), b.u2f(b.shr(aux32, b.cu32(28))))), b.cf32(0.5))
                signs = b.read_iq_u8(b.add(b.cu32(IQ_OFF_KSIGNS_IQ2XS), b.band(b.shr(aux32, sh_7l), b.cu32(127))))
                grid_idx = b.read_w_u8(b.add(blk, b.add(b.cu32(2), b.add(b.shl(ib, b.cu32(3)), sub_off))))
                grid = b.read_iq_word(b.add(grid_word_base, grid_idx))
                mag = b.u2f(b.band(b.shr(grid, mag_sh), b.cu32(0xFF)))
                w = iq_signed_w(mag, signs, db)
                xv = b.read_x(b.add(x_base, b.add(b.shl(ib, b.cu32(5)), lid)))
                b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

            b.for_loop(b.cu32(0), b.cu32(8), b.cu32(1), sub_step)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_iq1_s() -> None:
        sh_3l = b.mul(l, b.cu32(3))
        grid_word_base = b.cu32(IQ_OFF_IQ1S_GRID_GPU >> 2)

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(50)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            x_base = b.shl(blk_idx, b.cu32(8))

            def sub_step(ib: int) -> None:
                qh_ib = b.read_w_u16_le(b.add(blk, b.add(b.cu32(34), b.shl(ib, b.cu32(1)))))
                dl_sc = b.add(b.shl(b.band(b.shr(qh_ib, b.cu32(12)), b.cu32(7)), b.cu32(1)), b.cu32(1))
                dl = b.fmul(d, b.u2f(dl_sc))
                delta = b.select(
                    b.f32_t,
                    b.ine(b.band(qh_ib, b.cu32(0x8000)), b.cu32(0)),
                    b.cf32(-0.125),
                    b.cf32(0.125),
                )
                qs_v = b.read_w_u8(b.add(blk, b.add(b.cu32(2), b.add(b.shl(ib, b.cu32(2)), l))))
                idx = b.bor(qs_v, b.shl(b.band(b.shr(qh_ib, sh_3l), b.cu32(7)), b.cu32(8)))
                grid = b.read_iq_word(b.add(grid_word_base, idx))
                w = b.fmul(dl, b.fadd(iq1s_elem(grid), delta))
                xv = b.read_x(b.add(x_base, b.add(b.shl(ib, b.cu32(5)), lid)))
                b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

            b.for_loop(b.cu32(0), b.cu32(8), b.cu32(1), sub_step)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_iq3_s() -> None:
        grid_word_base = b.cu32(IQ_OFF_IQ3S_GRID >> 2)
        mag_sh = b.shl(b.band(j, b.cu32(3)), b.cu32(3))
        sub_off = b.add(b.shl(l, b.cu32(1)), jh)
        qh_sh = b.sub(b.cu32(8), sub_off)

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(110)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            x_base = b.shl(blk_idx, b.cu32(8))

            def sub_step(ib: int) -> None:
                sc = b.read_w_u8(b.add(blk, b.add(b.cu32(106), b.shr(ib, b.cu32(1)))))
                sc_nib = b.select(
                    b.u32_t,
                    b.ine(b.band(ib, b.cu32(1)), b.cu32(0)),
                    b.shr(sc, b.cu32(4)),
                    b.band(sc, b.cu32(0x0F)),
                )
                db = b.fmul(d, b.u2f(b.add(b.cu32(1), b.shl(sc_nib, b.cu32(1)))))
                qh_b = b.read_w_u8(b.add(blk, b.add(b.cu32(66), ib)))
                qs_v = b.read_w_u8(b.add(blk, b.add(b.cu32(2), b.add(b.shl(ib, b.cu32(3)), sub_off))))
                idx = b.bor(qs_v, b.band(b.shl(qh_b, qh_sh), b.cu32(256)))
                grid = b.read_iq_word(b.add(grid_word_base, idx))
                mag = b.u2f(b.band(b.shr(grid, mag_sh), b.cu32(0xFF)))
                signs = b.read_w_u8(b.add(blk, b.add(b.cu32(74), b.add(b.shl(ib, b.cu32(2)), l))))
                w = iq_signed_w(mag, signs, db)
                xv = b.read_x(b.add(x_base, b.add(b.shl(ib, b.cu32(5)), lid)))
                b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

            b.for_loop(b.cu32(0), b.cu32(8), b.cu32(1), sub_step)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_iq2_s() -> None:
        qh_sh = b.sub(b.cu32(8), b.shl(l, b.cu32(1)))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(82)))
            d = b.f16_to_f32(b.read_w_u16_le(blk))
            x_base = b.shl(blk_idx, b.cu32(8))

            def sub_step(ib: int) -> None:
                sc = b.read_w_u8(b.add(blk, b.add(b.cu32(74), ib)))
                sc_nib = b.select(b.u32_t, l_lt2, b.band(sc, b.cu32(0x0F)), b.shr(sc, b.cu32(4)))
                db = b.fmul(b.fmul(d, b.fadd(b.cf32(0.5), b.u2f(sc_nib))), b.cf32(0.25))
                qh_b = b.read_w_u8(b.add(blk, b.add(b.cu32(66), ib)))
                qs_v = b.read_w_u8(b.add(blk, b.add(b.cu32(2), b.add(b.shl(ib, b.cu32(2)), l))))
                idx = b.bor(qs_v, b.band(b.shl(qh_b, qh_sh), b.cu32(0x300)))
                mag = b.read_iq_u64_mag_f32(IQ_OFF_IQ2S_GRID, idx, j)
                signs = b.read_w_u8(b.add(blk, b.add(b.cu32(34), b.add(b.shl(ib, b.cu32(2)), l))))
                w = iq_signed_w(mag, signs, db)
                xv = b.read_x(b.add(x_base, b.add(b.shl(ib, b.cu32(5)), lid)))
                b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

            b.for_loop(b.cu32(0), b.cu32(8), b.cu32(1), sub_step)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_iq1_m() -> None:
        l_even = b.ieq(b.band(l, b.cu32(1)), b.cu32(0))
        qh_shift = b.select(b.u32_t, l_even, b.cu32(8), b.cu32(4))
        delta_mask = b.select(b.u32_t, l_even, b.cu32(0x08), b.cu32(0x80))
        l_half = b.shr(l, b.cu32(1))
        l_ge2_off = b.select(b.u32_t, l_lt2, b.cu32(0), b.cu32(3))
        grid_word_base = b.cu32(IQ_OFF_IQ1S_GRID_GPU >> 2)

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(56)))
            sc01 = b.read_w_u32_le(b.add(blk, b.cu32(48)))
            sc23 = b.read_w_u32_le(b.add(blk, b.cu32(52)))
            sc0 = b.band(sc01, b.cu32(0xFFFF))
            sc1 = b.shr(sc01, b.cu32(16))
            sc2 = b.band(sc23, b.cu32(0xFFFF))
            sc3 = b.shr(sc23, b.cu32(16))
            scale_u16 = b.bor(
                b.bor(b.shr(sc0, b.cu32(12)), b.band(b.shr(sc1, b.cu32(8)), b.cu32(0x00F0))),
                b.bor(b.band(b.shr(sc2, b.cu32(4)), b.cu32(0x0F00)), b.band(sc3, b.cu32(0xF000))),
            )
            d = b.f16_to_f32(scale_u16)
            x_base = b.shl(blk_idx, b.cu32(8))

            def sub_step(ib: int) -> None:
                sc_pair = b.select(b.u32_t, b.ieq(b.band(ib, b.cu32(4)), b.cu32(0)), sc01, sc23)
                word_sh = b.shl(b.band(ib, b.cu32(2)), b.cu32(3))
                word = b.band(b.shr(sc_pair, word_sh), b.cu32(0xFFFF))
                sh = b.add(b.mul(b.band(ib, b.cu32(1)), b.cu32(6)), l_ge2_off)
                dl_sc = b.add(b.shl(b.band(b.shr(word, sh), b.cu32(7)), b.cu32(1)), b.cu32(1))
                dl = b.fmul(d, b.u2f(dl_sc))
                qh_byte = b.read_w_u8(b.add(blk, b.add(b.cu32(32), b.add(b.shl(ib, b.cu32(1)), l_half))))
                qs_v = b.read_w_u8(b.add(blk, b.add(b.shl(ib, b.cu32(2)), l)))
                idx = b.bor(qs_v, b.band(b.shl(qh_byte, qh_shift), b.cu32(0x700)))
                delta = b.select(
                    b.f32_t,
                    b.ine(b.band(qh_byte, delta_mask), b.cu32(0)),
                    b.cf32(-0.125),
                    b.cf32(0.125),
                )
                grid = b.read_iq_word(b.add(grid_word_base, idx))
                w = b.fmul(dl, b.fadd(iq1s_elem(grid), delta))
                xv = b.read_x(b.add(x_base, b.add(b.shl(ib, b.cu32(5)), lid)))
                b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(w, xv)))

            b.for_loop(b.cu32(0), b.cu32(8), b.cu32(1), sub_step)

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_tq1_0() -> None:
        pow3 = (1, 3, 9, 27, 81)

        def tq1_trit(byte_u: int, p3: int) -> int:
            q = b.band(b.mul(byte_u, b.cu32(p3)), b.cu32(0xFF))
            xi = b.shr(b.mul(q, b.cu32(3)), b.cu32(8))
            return b.fsub(b.u2f(xi), b.cf32(1.0))

        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(54)))
            d = b.f16_to_f32(b.read_w_u16_le(b.add(blk, b.cu32(52))))
            x_base = b.shl(blk_idx, b.cu32(8))
            b_acc_var = b.var_f32(b.cf32(0.0))

            b0 = b.read_w_u8(b.add(blk, lid))
            tmp0 = b.load(b.f32_t, b_acc_var)
            for n in range(5):
                xv = b.read_x(b.add(x_base, b.add(b.cu32(n * 32), lid)))
                tmp0 = b.fadd(tmp0, b.fmul(tq1_trit(b0, pow3[n]), xv))
            b.store(b_acc_var, tmp0)

            def tail_16() -> None:
                b1 = b.read_w_u8(b.add(blk, b.add(b.cu32(32), lid)))
                tmp1 = b.load(b.f32_t, b_acc_var)
                for n in range(5):
                    xv = b.read_x(b.add(x_base, b.add(b.cu32(160 + n * 16), lid)))
                    tmp1 = b.fadd(tmp1, b.fmul(tq1_trit(b1, pow3[n]), xv))
                b2 = b.read_w_u8(b.add(blk, b.add(b.cu32(48), b.band(lid, b.cu32(3)))))
                p2_lo = b.select(b.u32_t, b.ult(lid, b.cu32(4)), b.cu32(1), b.cu32(3))
                p2_hi = b.select(b.u32_t, b.ult(lid, b.cu32(12)), b.cu32(9), b.cu32(27))
                p2 = b.select(b.u32_t, b.ult(lid, b.cu32(8)), p2_lo, p2_hi)
                q2 = b.band(b.mul(b2, p2), b.cu32(0xFF))
                xi2 = b.shr(b.mul(q2, b.cu32(3)), b.cu32(8))
                t2 = b.fsub(b.u2f(xi2), b.cf32(1.0))
                xv2 = b.read_x(b.add(x_base, b.add(b.cu32(240), lid)))
                tmp1 = b.fadd(tmp1, b.fmul(t2, xv2))
                b.store(b_acc_var, tmp1)

            b.if_then(b.ult(lid, b.cu32(16)), tail_16)
            b.store(
                acc_var,
                b.fadd(b.load(b.f32_t, acc_var), b.fmul(d, b.load(b.f32_t, b_acc_var))),
            )

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    def emit_tq2_0() -> None:
        def step(blk_idx: int) -> None:
            blk = b.add(row_base, b.mul(blk_idx, b.cu32(66)))
            d = b.f16_to_f32(b.read_w_u16_le(b.add(blk, b.cu32(64))))
            x_base = b.shl(blk_idx, b.cu32(8))
            b_acc = b.cf32(0.0)
            for chunk in range(2):
                qb = b.read_w_u8(b.add(blk, b.add(b.cu32(chunk * 32), lid)))
                for li in range(4):
                    qv = b.band(b.shr(qb, b.cu32(li * 2)), b.cu32(3))
                    w = b.fsub(b.u2f(qv), b.cf32(1.0))
                    xv = b.read_x(b.add(x_base, b.add(b.cu32(chunk * 128 + li * 32), lid)))
                    b_acc = b.fadd(b_acc, b.fmul(w, xv))
            b.store(acc_var, b.fadd(b.load(b.f32_t, acc_var), b.fmul(d, b_acc)))

        b.for_loop(b.cu32(0), n_blocks, b.cu32(1), step)

    return [
        (ABI_IQ2_XXS, emit_iq2_xxs),
        (ABI_IQ2_XS, emit_iq2_xs),
        (ABI_IQ3_XXS, emit_iq3_xxs),
        (ABI_IQ1_S, emit_iq1_s),
        (ABI_IQ3_S, emit_iq3_s),
        (ABI_IQ2_S, emit_iq2_s),
        (ABI_IQ1_M, emit_iq1_m),
        (ABI_TQ1_0, emit_tq1_0),
        (ABI_TQ2_0, emit_tq2_0),
    ]


# ---------------------------------------------------------------------------
# Structural + CFG + SSA Validator (Zero-SDK)
# ---------------------------------------------------------------------------

# Format specification: (has_type, has_result, operand_id_indices)
# Indices are relative to instruction words[1:] (i.e. 0 is first arg word).
_VALUE_OPS: dict[int, tuple[bool, bool, tuple[int, ...]]] = {
    OP_EXT_INST_IMPORT: (False, True, ()),
    OP_TYPE_VOID: (False, True, ()),
    OP_TYPE_BOOL: (False, True, ()),
    OP_TYPE_INT: (False, True, ()),
    OP_TYPE_FLOAT: (False, True, ()),
    OP_TYPE_VECTOR: (False, True, (1,)),
    OP_TYPE_ARRAY: (False, True, (1, 2)),
    OP_TYPE_RUNTIME_ARRAY: (False, True, (1,)),
    OP_TYPE_STRUCT: (False, True, ()),  # checked dynamically
    OP_TYPE_POINTER: (False, True, (2,)),
    OP_TYPE_FUNCTION: (False, True, ()),  # checked dynamically
    OP_CONSTANT: (True, True, ()),
    OP_VARIABLE: (True, True, ()),  # optional initializer not emitted
    OP_FUNCTION: (True, True, (3,)),
    OP_LABEL: (False, True, ()),
    OP_LOAD: (True, True, (2,)),
    OP_STORE: (False, False, (0, 1)),
    OP_ACCESS_CHAIN: (True, True, ()),  # checked dynamically
    OP_COMPOSITE_EXTRACT: (True, True, (2,)),
    OP_EXT_INST: (True, True, (2, 4)),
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
    OP_LOGICAL_OR: (True, True, (2, 3)),
    OP_LOGICAL_AND: (True, True, (2, 3)),
    OP_SELECT: (True, True, (2, 3, 4)),
    OP_IEQUAL: (True, True, (2, 3)),
    OP_INOT_EQUAL: (True, True, (2, 3)),
    OP_UGREATER_THAN_EQUAL: (True, True, (2, 3)),
    OP_ULESS_THAN: (True, True, (2, 3)),
    OP_ULESS_THAN_EQUAL: (True, True, (2, 3)),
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


def validate_spirv_words(name: str, words: list[int]) -> None:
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

    for idx, (op, args) in enumerate(insts):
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

    if func_idx is None:
        raise ValueError(f"{name}: missing OpFunction")

    # Verify structured blocks, merges, SSA dominance within blocks, and uniform barriers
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

    # Verify every operand is defined before use along CFG
    preds: dict[int, list[int]] = {lbl: [] for lbl in block_order}
    succs: dict[int, list[int]] = {lbl: [] for lbl in block_order}
    for lbl in block_order:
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

    # Compute dominator sets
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
# Minimal 32-Lane SPIR-V VM Simulator (executes emitted binary directly!)
# ---------------------------------------------------------------------------


def _f16_bits_to_f32(bits: int) -> float:
    return struct.unpack("<e", struct.pack("<H", bits & 0xFFFF))[0]


def _f32_to_u32(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", val))[0]


def _u32_to_f32(bits: int) -> float:
    return struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]


def simulate_spirv_gemv(
    words: list[int],
    x_f32: list[float],
    w_bytes: bytes,
    iq_bytes: bytes,
    out_dim: int,
    in_dim: int,
    row_offset: int,
    row_bytes: int,
    abi_kind: int,
    num_workgroups: int,
    num_workgroups_y: int = 1,
) -> dict[int, float]:
    """Executes the emitted SPIR-V binary across 32 threads per workgroup."""
    # Pad W to 4-byte boundary exactly as vk_alloc_buf_ex_unlocked does
    w_pad = w_bytes + b"\x00" * ((4 - (len(w_bytes) % 4)) % 4)
    w_words = list(struct.unpack(f"<{len(w_pad) // 4}I", w_pad))
    iq_words = list(struct.unpack(f"<{len(iq_bytes) // 4}I", iq_bytes))
    y_buf: dict[int, float] = {}

    # Parse module once
    consts: dict[int, int] = {}
    var_sc: dict[int, int] = {}
    bindings: dict[int, int] = {}
    builtins: dict[int, int] = {}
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
        elif op == OP_VARIABLE:
            var_sc[args[1]] = args[2]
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
    pc_vals = [out_dim, in_dim, row_offset, row_bytes, abi_kind, 0]

    for wid_y in range(num_workgroups_y):
        for wid_x in range(num_workgroups):
            wg_shared = [0] * LOCAL_SIZE_X
            # Per-lane state for lockstep barrier simulation
            states = []
            for lid in range(LOCAL_SIZE_X):
                regs: dict[int, object] = dict(consts)
                lmem: dict[int, int] = {vid: 0 for vid in func_vars}
                states.append({"lid": lid, "regs": regs, "lmem": lmem, "lbl": entry_lbl, "ip": 0, "done": False})

            while not all(s["done"] for s in states):
                for s in states:
                    if s["done"]:
                        continue
                    lid = s["lid"]
                    regs = s["regs"]
                    lmem = s["lmem"]
                    while not s["done"]:
                        lbl = s["lbl"]
                        ip = s["ip"]
                        op, args = blocks[lbl][ip]
                        s["ip"] += 1

                        if op == OP_CONTROL_BARRIER:
                            break
                        if op == OP_RETURN:
                            s["done"] = True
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
                            idxs = [regs[x] for x in args[3:]]
                            if base in bindings:
                                regs[args[1]] = ("ssbo", bindings[base], idxs[-1])
                            elif var_sc.get(base) == SC_PUSH_CONSTANT:
                                regs[args[1]] = ("pc", idxs[0])
                            elif var_sc.get(base) == SC_WORKGROUP:
                                regs[args[1]] = ("wg", idxs[0])
                            else:
                                raise RuntimeError(f"Unsupported access chain base {base}")
                        elif op == OP_LOAD:
                            ptr = args[2]
                            if ptr in lmem:
                                regs[args[1]] = lmem[ptr]
                            elif ptr in builtins:
                                bi = builtins[ptr]
                                regs[args[1]] = (lid, 0, 0) if bi == BUILTIN_LOCAL_INVOCATION_ID else (wid_x, wid_y, 0)
                            else:
                                kind, *rest = regs[ptr]
                                if kind == "pc":
                                    regs[args[1]] = pc_vals[rest[0]]
                                elif kind == "wg":
                                    regs[args[1]] = wg_shared[rest[0]]
                                elif kind == "ssbo":
                                    b_idx, idx = rest
                                    if b_idx == 0:
                                        regs[args[1]] = _f32_to_u32(x_f32[idx])
                                    elif b_idx == 1:
                                        regs[args[1]] = w_words[idx]
                                    elif b_idx == 2:
                                        regs[args[1]] = _f32_to_u32(y_buf[idx])
                                    elif b_idx == 3:
                                        regs[args[1]] = iq_words[idx]
                        elif op == OP_STORE:
                            ptr, val = args[0], regs[args[1]]
                            if ptr in lmem:
                                lmem[ptr] = val
                            else:
                                kind, *rest = regs[ptr]
                                if kind == "wg":
                                    wg_shared[rest[0]] = val
                                elif kind == "ssbo" and rest[0] == 2:
                                    y_buf[rest[1]] = _u32_to_f32(val)
                        elif op == OP_COMPOSITE_EXTRACT:
                            regs[args[1]] = regs[args[2]][args[3]]
                        elif op == OP_EXT_INST:
                            # UnpackHalf2x16
                            assert args[3] == GLSL_UNPACK_HALF2X16
                            u = regs[args[4]] & 0xFFFFFFFF
                            regs[args[1]] = (_f32_to_u32(_f16_bits_to_f32(u & 0xFFFF)), _f32_to_u32(_f16_bits_to_f32(u >> 16)))
                        elif op == OP_BITCAST:
                            regs[args[1]] = regs[args[2]] & 0xFFFFFFFF
                        elif op == OP_CONVERT_UTOF:
                            regs[args[1]] = _f32_to_u32(float(regs[args[2]] & 0xFFFFFFFF))
                        elif op == OP_CONVERT_STOF:
                            v = regs[args[2]] & 0xFFFFFFFF
                            if v & 0x80000000:
                                v -= 0x100000000
                            regs[args[1]] = _f32_to_u32(float(v))
                        elif op == OP_FNEGATE:
                            regs[args[1]] = _f32_to_u32(-_u32_to_f32(regs[args[2]]))
                        elif op == OP_IADD:
                            regs[args[1]] = (regs[args[2]] + regs[args[3]]) & 0xFFFFFFFF
                        elif op == OP_ISUB:
                            regs[args[1]] = (regs[args[2]] - regs[args[3]]) & 0xFFFFFFFF
                        elif op == OP_IMUL:
                            regs[args[1]] = (regs[args[2]] * regs[args[3]]) & 0xFFFFFFFF
                        elif op == OP_UDIV:
                            regs[args[1]] = (regs[args[2]] // regs[args[3]]) & 0xFFFFFFFF
                        elif op == OP_UMOD:
                            regs[args[1]] = (regs[args[2]] % regs[args[3]]) & 0xFFFFFFFF
                        elif op == OP_FADD:
                            regs[args[1]] = _f32_to_u32(_u32_to_f32(regs[args[2]]) + _u32_to_f32(regs[args[3]]))
                        elif op == OP_FSUB:
                            regs[args[1]] = _f32_to_u32(_u32_to_f32(regs[args[2]]) - _u32_to_f32(regs[args[3]]))
                        elif op == OP_FMUL:
                            regs[args[1]] = _f32_to_u32(_u32_to_f32(regs[args[2]]) * _u32_to_f32(regs[args[3]]))
                        elif op == OP_FDIV:
                            regs[args[1]] = _f32_to_u32(_u32_to_f32(regs[args[2]]) / _u32_to_f32(regs[args[3]]))
                        elif op == OP_SHL:
                            sh = regs[args[3]] & 0xFFFFFFFF
                            assert sh < 32, f"UB shift left {sh}"
                            regs[args[1]] = ((regs[args[2]] & 0xFFFFFFFF) << sh) & 0xFFFFFFFF
                        elif op == OP_SHR_LOGICAL:
                            sh = regs[args[3]] & 0xFFFFFFFF
                            assert sh < 32, f"UB shift right {sh}"
                            regs[args[1]] = (regs[args[2]] & 0xFFFFFFFF) >> sh
                        elif op == OP_SHR_ARITH:
                            v = regs[args[2]] & 0xFFFFFFFF
                            if v & 0x80000000:
                                v -= 0x100000000
                            sh = regs[args[3]] & 0xFFFFFFFF
                            assert sh < 32, f"UB ashr {sh}"
                            regs[args[1]] = (v >> sh) & 0xFFFFFFFF
                        elif op == OP_BITWISE_OR:
                            regs[args[1]] = (regs[args[2]] | regs[args[3]]) & 0xFFFFFFFF
                        elif op == OP_BITWISE_XOR:
                            regs[args[1]] = (regs[args[2]] ^ regs[args[3]]) & 0xFFFFFFFF
                        elif op == OP_BITWISE_AND:
                            regs[args[1]] = (regs[args[2]] & regs[args[3]]) & 0xFFFFFFFF
                        elif op == OP_IEQUAL:
                            regs[args[1]] = regs[args[2]] == regs[args[3]]
                        elif op == OP_INOT_EQUAL:
                            regs[args[1]] = regs[args[2]] != regs[args[3]]
                        elif op == OP_ULESS_THAN:
                            regs[args[1]] = (regs[args[2]] & 0xFFFFFFFF) < (regs[args[3]] & 0xFFFFFFFF)
                        elif op == OP_ULESS_THAN_EQUAL:
                            regs[args[1]] = (regs[args[2]] & 0xFFFFFFFF) <= (regs[args[3]] & 0xFFFFFFFF)
                        elif op == OP_UGREATER_THAN_EQUAL:
                            regs[args[1]] = (regs[args[2]] & 0xFFFFFFFF) >= (regs[args[3]] & 0xFFFFFFFF)
                        elif op == OP_LOGICAL_AND:
                            regs[args[1]] = bool(regs[args[2]]) and bool(regs[args[3]])
                        elif op == OP_LOGICAL_OR:
                            regs[args[1]] = bool(regs[args[2]]) or bool(regs[args[3]])
                        elif op == OP_SELECT:
                            regs[args[1]] = regs[args[3]] if regs[args[2]] else regs[args[4]]
                        else:
                            raise RuntimeError(f"Unhandled op {op}")

    return y_buf


# ---------------------------------------------------------------------------
# IQ Table Loader & All-25 Differential Test Harness
# ---------------------------------------------------------------------------


def load_iq_blob_from_header(iq_header_path: Path) -> bytes:
    """Parses the exact PrismGgmlIqTableBlob initializer from prism_ggml_iq_tables.h."""
    txt = iq_header_path.read_text(encoding="utf-8")
    m = re.search(r"k_blob\s*=\s*\{(.*?)\};\s*return\s*&k_blob;", txt, re.S)
    if not m:
        raise RuntimeError("Could not parse k_blob from prism_ggml_iq_tables.h")
    # Extract the 11 inner brace groups
    groups = re.findall(r"\{([^}]*)\}", m.group(1))
    if len(groups) != 11:
        raise RuntimeError(f"Expected 11 groups in k_blob, found {len(groups)}")

    def parse_ints(s: str) -> list[int]:
        out = []
        for tok in s.split(","):
            tok = tok.strip()
            if not tok:
                continue
            tok = tok.rstrip("uUlL")
            out.append(int(tok, 0))
        return out

    fmt_counts = [
        ("Q", 256),
        ("Q", 512),
        ("Q", 1024),
        ("I", 256),
        ("I", 512),
        ("I", 2048),
        ("B", 128),
        ("B", 8),
        ("b", 16),
        ("b", 16),
        ("B", 8),
    ]
    buf = bytearray()
    for (code, count), grp in zip(fmt_counts, groups):
        vals = parse_ints(grp)
        if len(vals) != count:
            raise RuntimeError(f"Group {code} expected {count}, got {len(vals)}")
        buf.extend(struct.pack(f"<{count}{code}", *vals))
    assert len(buf) == IQ_BLOB_BYTES
    return bytes(buf)


_ALL_25_SPEC: list[tuple[str, int, int, int, str]] = [
    ("F16", ABI_F16, 1, 2, "std"),
    ("BF16", ABI_BF16, 1, 2, "std"),
    ("Q4_0", ABI_Q4_0, 32, 18, "std"),
    ("Q8_0", ABI_Q8_0, 32, 34, "std"),
    ("Q4_K", ABI_Q4_K, 256, 144, "k"),
    ("Q6_K", ABI_Q6_K, 256, 210, "k"),
    ("F32", ABI_F32, 1, 4, "std"),
    ("Q5_0", ABI_Q5_0, 32, 22, "std"),
    ("Q5_1", ABI_Q5_1, 32, 24, "std"),
    ("Q3_K", ABI_Q3_K, 256, 110, "k"),
    ("Q5_K", ABI_Q5_K, 256, 176, "k"),
    ("IQ4_NL", ABI_IQ4_NL, 32, 18, "std"),
    ("IQ4_XS", ABI_IQ4_XS, 256, 136, "k"),
    ("MXFP4", ABI_MXFP4, 32, 17, "std"),
    ("Q4_1", ABI_Q4_1, 32, 20, "std"),
    ("Q2_K", ABI_Q2_K, 256, 84, "k"),
    ("IQ2_XXS", ABI_IQ2_XXS, 256, 66, "iq"),
    ("IQ2_XS", ABI_IQ2_XS, 256, 74, "iq"),
    ("IQ3_XXS", ABI_IQ3_XXS, 256, 98, "iq"),
    ("IQ1_S", ABI_IQ1_S, 256, 50, "iq"),
    ("IQ3_S", ABI_IQ3_S, 256, 110, "iq"),
    ("IQ2_S", ABI_IQ2_S, 256, 82, "iq"),
    ("IQ1_M", ABI_IQ1_M, 256, 56, "iq"),
    ("TQ1_0", ABI_TQ1_0, 256, 54, "iq"),
    ("TQ2_0", ABI_TQ2_0, 256, 66, "iq"),
]


def _make_test_blocks(abi_kind: int, out_dim: int, in_dim: int, block_elems: int, block_bytes: int) -> bytes:
    rb = (in_dim // block_elems) * block_bytes
    raw = bytearray(((i * 37 + 46) & 0xFF) for i in range(out_dim * rb))
    if abi_kind == ABI_F32:
        for slot in range(len(raw) // 4):
            struct.pack_into("<f", raw, slot * 4, slot * 0.125 - 2.0)
        return bytes(raw)
    if abi_kind == ABI_F16:
        for slot in range(len(raw) // 2):
            sign = 0x8000 if (slot % 3 == 0) else 0
            bits = sign | (0x3400 + ((slot * 17) & 0x07FF))
            struct.pack_into("<H", raw, slot * 2, bits)
        return bytes(raw)
    if abi_kind == ABI_BF16:
        for slot in range(len(raw) // 2):
            val = ((slot % 19) - 9.0) * 0.25
            top = struct.unpack("<I", struct.pack("<f", val))[0] >> 16
            struct.pack_into("<H", raw, slot * 2, top)
        return bytes(raw)

    scales_f16 = [(0x00, 0x38), (0x00, 0xB8), (0x00, 0x00), (0x00, 0x34)]
    nb = in_dim // block_elems
    for row in range(out_dim):
        for b in range(nb):
            off = row * rb + b * block_bytes
            sc_pair = scales_f16[(row + b + 3) % len(scales_f16)]
            if abi_kind == ABI_MXFP4:
                raw[off] = (0 if (row + b) == 0 else (1 if (row + b) == 1 else (126 + ((row + b) % 4))))
            elif abi_kind == ABI_Q2_K:
                raw[off + 80], raw[off + 81] = sc_pair
                raw[off + 82], raw[off + 83] = 0x00, 0x34
            elif abi_kind == ABI_Q3_K:
                raw[off + 108], raw[off + 109] = sc_pair
            elif abi_kind in (ABI_Q4_1, ABI_Q5_1, ABI_Q4_K, ABI_Q5_K):
                raw[off], raw[off + 1] = sc_pair
                raw[off + 2] = 0x00
                raw[off + 3] = 0x34 if ((row + b) % 2 == 0) else 0xB4
            elif abi_kind == ABI_Q6_K:
                raw[off + 208], raw[off + 209] = sc_pair
            elif abi_kind == ABI_IQ1_M:
                s_bits = sc_pair[0] | (sc_pair[1] << 8)
                for k in range(4):
                    w_off = off + 48 + k * 2
                    low = struct.unpack_from("<H", raw, w_off)[0] & 0x0FFF
                    nib = (s_bits >> (k * 4)) & 0x000F
                    struct.pack_into("<H", raw, w_off, low | (nib << 12))
            elif abi_kind == ABI_TQ1_0:
                for i in range(48):
                    raw[off + i] %= 243
                for i in range(48, 52):
                    raw[off + i] %= 81
                raw[off + 52], raw[off + 53] = sc_pair
            elif abi_kind == ABI_TQ2_0:
                raw[off + 64], raw[off + 65] = sc_pair
            else:
                raw[off], raw[off + 1] = sc_pair
    return bytes(raw)


def _ref_gemv_row(abi_kind: int, row_bytes_data: bytes, x: list[float], iq_bytes: bytes) -> float:
    iq4nl = struct.unpack_from("<16b", iq_bytes, IQ_OFF_KVALUES_IQ4NL)
    mxfp4 = struct.unpack_from("<16b", iq_bytes, IQ_OFF_KVALUES_MXFP4)
    ksigns = struct.unpack_from("<128B", iq_bytes, IQ_OFF_KSIGNS_IQ2XS)
    kmask = struct.unpack_from("<8B", iq_bytes, IQ_OFF_KMASK_IQ2XS)
    iq2xxs_g = struct.unpack_from("<256Q", iq_bytes, IQ_OFF_IQ2XXS_GRID)
    iq2xs_g = struct.unpack_from("<512Q", iq_bytes, IQ_OFF_IQ2XS_GRID)
    iq2s_g = struct.unpack_from("<1024Q", iq_bytes, IQ_OFF_IQ2S_GRID)
    iq3xxs_g = struct.unpack_from("<256I", iq_bytes, IQ_OFF_IQ3XXS_GRID)
    iq3s_g = struct.unpack_from("<512I", iq_bytes, IQ_OFF_IQ3S_GRID)
    iq1s_g = struct.unpack_from("<2048I", iq_bytes, IQ_OFF_IQ1S_GRID_GPU)

    in_dim = len(x)
    acc = 0.0
    if abi_kind == ABI_F32:
        for i in range(in_dim):
            acc += struct.unpack_from("<f", row_bytes_data, i * 4)[0] * x[i]
        return acc
    if abi_kind == ABI_F16:
        for i in range(in_dim):
            acc += _f16_bits_to_f32(struct.unpack_from("<H", row_bytes_data, i * 2)[0]) * x[i]
        return acc
    if abi_kind == ABI_BF16:
        for i in range(in_dim):
            acc += _u32_to_f32(struct.unpack_from("<H", row_bytes_data, i * 2)[0] << 16) * x[i]
        return acc

    if abi_kind == ABI_Q4_0:
        for b in range(in_dim // 32):
            blk = row_bytes_data[b * 18 : (b + 1) * 18]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            for j in range(16):
                bv = blk[2 + j]
                acc += ((bv & 0x0F) - 8) * d * x[b * 32 + j]
                acc += ((bv >> 4) - 8) * d * x[b * 32 + 16 + j]
        return acc
    if abi_kind == ABI_Q4_1:
        for b in range(in_dim // 32):
            blk = row_bytes_data[b * 20 : (b + 1) * 20]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            m = _f16_bits_to_f32(struct.unpack_from("<H", blk, 2)[0])
            for j in range(16):
                bv = blk[4 + j]
                acc += ((bv & 0x0F) * d + m) * x[b * 32 + j]
                acc += ((bv >> 4) * d + m) * x[b * 32 + 16 + j]
        return acc
    if abi_kind == ABI_Q5_0:
        for b in range(in_dim // 32):
            blk = row_bytes_data[b * 22 : (b + 1) * 22]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            qh = struct.unpack_from("<I", blk, 2)[0]
            for j in range(16):
                bv = blk[6 + j]
                q0 = (bv & 0x0F) | (((qh >> j) & 1) << 4)
                q1 = (bv >> 4) | (((qh >> (j + 16)) & 1) << 4)
                acc += (q0 - 16) * d * x[b * 32 + j]
                acc += (q1 - 16) * d * x[b * 32 + 16 + j]
        return acc
    if abi_kind == ABI_Q5_1:
        for b in range(in_dim // 32):
            blk = row_bytes_data[b * 24 : (b + 1) * 24]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            m = _f16_bits_to_f32(struct.unpack_from("<H", blk, 2)[0])
            qh = struct.unpack_from("<I", blk, 4)[0]
            for j in range(16):
                bv = blk[8 + j]
                q0 = (bv & 0x0F) | (((qh >> j) & 1) << 4)
                q1 = (bv >> 4) | (((qh >> (j + 16)) & 1) << 4)
                acc += (q0 * d + m) * x[b * 32 + j]
                acc += (q1 * d + m) * x[b * 32 + 16 + j]
        return acc
    if abi_kind == ABI_Q8_0:
        for b in range(in_dim // 32):
            blk = row_bytes_data[b * 34 : (b + 1) * 34]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            qs = struct.unpack_from("<32b", blk, 2)
            for j in range(32):
                acc += qs[j] * d * x[b * 32 + j]
        return acc
    if abi_kind == ABI_IQ4_NL:
        for b in range(in_dim // 32):
            blk = row_bytes_data[b * 18 : (b + 1) * 18]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            for j in range(16):
                bv = blk[2 + j]
                acc += iq4nl[bv & 0x0F] * d * x[b * 32 + j]
                acc += iq4nl[bv >> 4] * d * x[b * 32 + 16 + j]
        return acc
    if abi_kind == ABI_MXFP4:
        for b in range(in_dim // 32):
            blk = row_bytes_data[b * 17 : (b + 1) * 17]
            ex = blk[0]
            d = _u32_to_f32((0x00200000 << ex) if ex < 2 else ((ex - 1) << 23))
            for j in range(16):
                bv = blk[1 + j]
                acc += mxfp4[bv & 0x0F] * d * x[b * 32 + j]
                acc += mxfp4[bv >> 4] * d * x[b * 32 + 16 + j]
        return acc
    if abi_kind == ABI_Q2_K:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 84 : (b + 1) * 84]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 80)[0])
            dmin = _f16_bits_to_f32(struct.unpack_from("<H", blk, 82)[0])
            is_idx = 0
            x_off = b * 256
            for chunk in range(2):
                q = blk[16 + chunk * 32 : 16 + (chunk + 1) * 32]
                for it in range(4):
                    sh = it * 2
                    for half in range(2):
                        sc = blk[is_idx]
                        is_idx += 1
                        dl = d * (sc & 0x0F)
                        ml = dmin * (sc >> 4)
                        for lv in range(16):
                            qv = (q[half * 16 + lv] >> sh) & 3
                            acc += (dl * qv - ml) * x[x_off + lv]
                        x_off += 16
        return acc
    if abi_kind == ABI_Q3_K:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 110 : (b + 1) * 110]
            a0, a1, tmp = struct.unpack_from("<3I", blk, 96)
            words = [
                (a0 & 0x0F0F0F0F) | ((tmp & 0x03030303) << 4),
                (a1 & 0x0F0F0F0F) | (((tmp >> 2) & 0x03030303) << 4),
                ((a0 >> 4) & 0x0F0F0F0F) | (((tmp >> 4) & 0x03030303) << 4),
                ((a1 >> 4) & 0x0F0F0F0F) | (((tmp >> 6) & 0x03030303) << 4),
            ]
            sc = [b_val for w in words for b_val in struct.pack("<I", w)]
            d_all = _f16_bits_to_f32(struct.unpack_from("<H", blk, 108)[0])
            x_off = b * 256
            is_idx = 0
            m = 1
            for chunk in range(2):
                q = blk[32 + chunk * 32 : 32 + (chunk + 1) * 32]
                for it in range(4):
                    sh = it * 2
                    for half in range(2):
                        s = sc[is_idx] - 32.0
                        is_idx += 1
                        for lv in range(16):
                            qv = ((q[half * 16 + lv] >> sh) & 3) - (0 if (blk[half * 16 + lv] & m) else 4)
                            acc += d_all * s * qv * x[x_off + lv]
                        x_off += 16
                    m <<= 1
        return acc
    if abi_kind in (ABI_Q4_K, ABI_Q5_K):
        bb = 176 if abi_kind == ABI_Q5_K else 144
        qs_off = 48 if abi_kind == ABI_Q5_K else 16
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * bb : (b + 1) * bb]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            dmin = _f16_bits_to_f32(struct.unpack_from("<H", blk, 2)[0])
            sc_bytes = blk[4:16]
            for chunk in range(4):
                def dec(jj: int) -> tuple[int, int]:
                    if jj < 4:
                        return sc_bytes[jj] & 63, sc_bytes[jj + 4] & 63
                    return (
                        (sc_bytes[jj + 4] & 0x0F) | ((sc_bytes[jj - 4] >> 6) << 4),
                        (sc_bytes[jj + 4] >> 4) | ((sc_bytes[jj] >> 6) << 4),
                    )
                sc1, m1 = dec(chunk * 2)
                sc2, m2 = dec(chunk * 2 + 1)
                for lv in range(32):
                    qb = blk[qs_off + chunk * 32 + lv]
                    hi1 = 16 if (abi_kind == ABI_Q5_K and (blk[16 + lv] & (1 << (chunk * 2)))) else 0
                    hi2 = 16 if (abi_kind == ABI_Q5_K and (blk[16 + lv] & (1 << (chunk * 2 + 1)))) else 0
                    acc += (d * sc1 * ((qb & 0x0F) + hi1) - dmin * m1) * x[b * 256 + chunk * 64 + lv]
                    acc += (d * sc2 * ((qb >> 4) + hi2) - dmin * m2) * x[b * 256 + chunk * 64 + 32 + lv]
        return acc
    if abi_kind == ABI_Q6_K:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 210 : (b + 1) * 210]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 208)[0])
            sc = struct.unpack_from("<16b", blk, 192)
            for half in range(2):
                ql_h = blk[half * 64 : (half + 1) * 64]
                qh_h = blk[128 + half * 32 : 128 + (half + 1) * 32]
                sc_h = sc[half * 8 : (half + 1) * 8]
                base = b * 256 + half * 128
                for lv in range(32):
                    is_idx = lv // 16
                    qhv = qh_h[lv]
                    q1 = ((ql_h[lv] & 0x0F) | ((qhv & 3) << 4)) - 32
                    q2 = ((ql_h[lv + 32] & 0x0F) | (((qhv >> 2) & 3) << 4)) - 32
                    q3 = ((ql_h[lv] >> 4) | (((qhv >> 4) & 3) << 4)) - 32
                    q4 = ((ql_h[lv + 32] >> 4) | (((qhv >> 6) & 3) << 4)) - 32
                    acc += d * sc_h[is_idx] * q1 * x[base + lv]
                    acc += d * sc_h[is_idx + 2] * q2 * x[base + lv + 32]
                    acc += d * sc_h[is_idx + 4] * q3 * x[base + lv + 64]
                    acc += d * sc_h[is_idx + 6] * q4 * x[base + lv + 96]
        return acc
    if abi_kind == ABI_IQ4_XS:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 136 : (b + 1) * 136]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            sh = struct.unpack_from("<H", blk, 2)[0]
            sl = blk[4:8]
            for ib in range(8):
                ls = ((sl[ib // 2] >> (4 * (ib % 2))) & 0x0F) | (((sh >> (2 * ib)) & 3) << 4)
                dl = d * (ls - 32)
                for jv in range(16):
                    bv = blk[8 + ib * 16 + jv]
                    acc += iq4nl[bv & 0x0F] * dl * x[b * 256 + ib * 32 + jv]
                    acc += iq4nl[bv >> 4] * dl * x[b * 256 + ib * 32 + 16 + jv]
        return acc
    if abi_kind == ABI_IQ2_XXS:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 66 : (b + 1) * 66]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            for ib in range(8):
                c = blk[2 + ib * 8 : 2 + (ib + 1) * 8]
                aux32 = struct.unpack_from("<I", c, 4)[0]
                db = d * (0.5 + (aux32 >> 28)) * 0.25
                for lv in range(4):
                    grid = iq2xxs_g[c[lv]]
                    signs = ksigns[(aux32 >> (7 * lv)) & 127]
                    for jv in range(8):
                        mag = float((grid >> (8 * jv)) & 0xFF)
                        w = db * (-mag if (signs & kmask[jv]) else mag)
                        acc += w * x[b * 256 + ib * 32 + lv * 8 + jv]
        return acc
    if abi_kind == ABI_IQ2_XS:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 74 : (b + 1) * 74]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            for ib in range(8):
                sc = blk[66 + ib]
                dbs = [d * (0.5 + (sc & 0x0F)) * 0.25, d * (0.5 + (sc >> 4)) * 0.25]
                for lv in range(4):
                    q = struct.unpack_from("<H", blk, 2 + (ib * 4 + lv) * 2)[0]
                    grid = iq2xs_g[q & 511]
                    signs = ksigns[q >> 9]
                    for jv in range(8):
                        mag = float((grid >> (8 * jv)) & 0xFF)
                        w = dbs[lv // 2] * (-mag if (signs & kmask[jv]) else mag)
                        acc += w * x[b * 256 + ib * 32 + lv * 8 + jv]
        return acc
    if abi_kind == ABI_IQ3_XXS:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 98 : (b + 1) * 98]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            for ib in range(8):
                aux32 = struct.unpack_from("<I", blk, 66 + 4 * ib)[0]
                db = d * (0.5 + (aux32 >> 28)) * 0.5
                for lv in range(4):
                    sb = ksigns[(aux32 >> (7 * lv)) & 127]
                    g1 = iq3xxs_g[blk[2 + ib * 8 + 2 * lv]]
                    g2 = iq3xxs_g[blk[2 + ib * 8 + 2 * lv + 1]]
                    for jv in range(4):
                        m1 = float((g1 >> (8 * jv)) & 0xFF)
                        m2 = float((g2 >> (8 * jv)) & 0xFF)
                        acc += db * (-m1 if (sb & kmask[jv]) else m1) * x[b * 256 + ib * 32 + lv * 8 + jv]
                        acc += db * (-m2 if (sb & kmask[jv + 4]) else m2) * x[b * 256 + ib * 32 + lv * 8 + jv + 4]
        return acc
    if abi_kind == ABI_IQ1_S:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 50 : (b + 1) * 50]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            for ib in range(8):
                qh_ib = struct.unpack_from("<H", blk, 34 + 2 * ib)[0]
                dl = d * (2 * ((qh_ib >> 12) & 7) + 1)
                delta = -0.125 if (qh_ib & 0x8000) else 0.125
                for lv in range(4):
                    idx = blk[2 + 4 * ib + lv] | (((qh_ib >> (3 * lv)) & 7) << 8)
                    grid = iq1s_g[idx]
                    for jv in range(8):
                        sh = (jv & 3) * 8 + (jv >> 2) * 4
                        elem = ((grid >> sh) & 0x0F) - 1
                        acc += dl * (elem + delta) * x[b * 256 + ib * 32 + lv * 8 + jv]
        return acc
    if abi_kind == ABI_IQ3_S:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 110 : (b + 1) * 110]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            for ib in range(8):
                sc = blk[106 + (ib // 2)]
                db = d * (1 + 2 * ((sc >> 4) if (ib & 1) else (sc & 0x0F)))
                qh_b = blk[66 + ib]
                for lv in range(4):
                    idx1 = blk[2 + ib * 8 + 2 * lv] | ((qh_b << (8 - 2 * lv)) & 256)
                    idx2 = blk[2 + ib * 8 + 2 * lv + 1] | ((qh_b << (7 - 2 * lv)) & 256)
                    g1 = iq3s_g[idx1]
                    g2 = iq3s_g[idx2]
                    sb = blk[74 + ib * 4 + lv]
                    for jv in range(4):
                        m1 = float((g1 >> (8 * jv)) & 0xFF)
                        m2 = float((g2 >> (8 * jv)) & 0xFF)
                        acc += db * (-m1 if (sb & kmask[jv]) else m1) * x[b * 256 + ib * 32 + lv * 8 + jv]
                        acc += db * (-m2 if (sb & kmask[jv + 4]) else m2) * x[b * 256 + ib * 32 + lv * 8 + jv + 4]
        return acc
    if abi_kind == ABI_IQ2_S:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 82 : (b + 1) * 82]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 0)[0])
            for ib in range(8):
                sc = blk[74 + ib]
                dbs = [d * (0.5 + (sc & 0x0F)) * 0.25, d * (0.5 + (sc >> 4)) * 0.25]
                qh_b = blk[66 + ib]
                for lv in range(4):
                    idx = blk[2 + ib * 4 + lv] | ((qh_b << (8 - 2 * lv)) & 0x300)
                    grid = iq2s_g[idx]
                    sb = blk[34 + ib * 4 + lv]
                    for jv in range(8):
                        mag = float((grid >> (8 * jv)) & 0xFF)
                        w = dbs[lv // 2] * (-mag if (sb & kmask[jv]) else mag)
                        acc += w * x[b * 256 + ib * 32 + lv * 8 + jv]
        return acc
    if abi_kind == ABI_IQ1_M:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 56 : (b + 1) * 56]
            sc_arr = struct.unpack_from("<4H", blk, 48)
            scale_u16 = (
                (sc_arr[0] >> 12)
                | ((sc_arr[1] >> 8) & 0x00F0)
                | ((sc_arr[2] >> 4) & 0x0F00)
                | (sc_arr[3] & 0xF000)
            )
            d = _f16_bits_to_f32(scale_u16)
            for ib in range(8):
                word = sc_arr[ib // 2]
                sh = 6 * (ib % 2)
                dls = [d * (2 * ((word >> sh) & 7) + 1), d * (2 * ((word >> (sh + 3)) & 7) + 1)]
                qh0, qh1 = blk[32 + 2 * ib], blk[32 + 2 * ib + 1]
                idxs = [
                    blk[4 * ib + 0] | ((qh0 << 8) & 0x700),
                    blk[4 * ib + 1] | ((qh0 << 4) & 0x700),
                    blk[4 * ib + 2] | ((qh1 << 8) & 0x700),
                    blk[4 * ib + 3] | ((qh1 << 4) & 0x700),
                ]
                deltas = [
                    -0.125 if (qh0 & 0x08) else 0.125,
                    -0.125 if (qh0 & 0x80) else 0.125,
                    -0.125 if (qh1 & 0x08) else 0.125,
                    -0.125 if (qh1 & 0x80) else 0.125,
                ]
                for lv in range(4):
                    grid = iq1s_g[idxs[lv]]
                    for jv in range(8):
                        gsh = (jv & 3) * 8 + (jv >> 2) * 4
                        elem = ((grid >> gsh) & 0x0F) - 1
                        acc += dls[lv // 2] * (elem + deltas[lv]) * x[b * 256 + ib * 32 + lv * 8 + jv]
        return acc
    if abi_kind == ABI_TQ1_0:
        pow3 = (1, 3, 9, 27, 81)
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 54 : (b + 1) * 54]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 52)[0])
            xi_idx = b * 256
            for rng, n_trits in ((range(0, 32), 5), (range(32, 48), 5), (range(48, 52), 4)):
                for p in pow3[:n_trits]:
                    for byte_val in blk[rng.start : rng.stop]:
                        q = (byte_val * p) & 0xFF
                        trit = ((q * 3) >> 8) - 1
                        acc += trit * d * x[xi_idx]
                        xi_idx += 1
        return acc
    if abi_kind == ABI_TQ2_0:
        for b in range(in_dim // 256):
            blk = row_bytes_data[b * 66 : (b + 1) * 66]
            d = _f16_bits_to_f32(struct.unpack_from("<H", blk, 64)[0])
            xi_idx = b * 256
            for chunk in range(2):
                q = blk[chunk * 32 : (chunk + 1) * 32]
                for lv in range(4):
                    sh = lv * 2
                    for byte_val in q:
                        acc += (((byte_val >> sh) & 3) - 1) * d * x[xi_idx]
                        xi_idx += 1
        return acc
    raise ValueError(f"Unknown abi_kind {abi_kind}")


def generate_modules() -> dict[str, list[int]]:
    return {
        "ggml_gemv_std": build_gemv_module("ggml_gemv_std", emit_std_cases),
        "ggml_gemv_k": build_gemv_module("ggml_gemv_k", emit_k_cases),
        "ggml_gemv_iq": build_gemv_module("ggml_gemv_iq", emit_iq_cases),
    }


def verify_all_25_formats(modules: dict[str, list[int]], iq_header: Path) -> None:
    iq_bytes = load_iq_blob_from_header(iq_header)
    for mod_name, words in modules.items():
        validate_spirv_words(mod_name, words)

    for fmt_name, abi_kind, be, bb, mod_suffix in _ALL_25_SPEC:
        mod_words = modules[f"ggml_gemv_{mod_suffix}"]
        in_dim = max(be * 2, 256)
        rb = (in_dim // be) * bb
        out_dim = 5  # exercises odd alignment across rows (17B, 18B, 22B, 50B, 54B, 66B, 110B, 210B)
        w_bytes = _make_test_blocks(abi_kind, out_dim, in_dim, be, bb)
        x = [(((i % 17) - 8.0) * 0.125) for i in range(in_dim)]

        # Exercise chunked dispatch via non-zero row_offset=2, num_workgroups=4 (1 OOB row guarded!)
        y_head = simulate_spirv_gemv(mod_words, x, w_bytes, iq_bytes, out_dim, in_dim, 0, rb, abi_kind, 2)
        y_tail = simulate_spirv_gemv(mod_words, x, w_bytes, iq_bytes, out_dim, in_dim, 2, rb, abi_kind, 4)
        y_sim = {**y_head, **y_tail}
        if sorted(y_sim.keys()) != list(range(out_dim)):
            raise AssertionError(f"{fmt_name}: output keys mismatch {sorted(y_sim.keys())}")

        for row in range(out_dim):
            ref = _ref_gemv_row(abi_kind, w_bytes[row * rb : (row + 1) * rb], x, iq_bytes)
            got = y_sim[row]
            tol = max(1e-4, abs(ref) * 1e-4)
            if not math.isfinite(got) or abs(got - ref) > tol:
                raise AssertionError(
                    f"{fmt_name} (abi={abi_kind}) row={row}: sim={got} != ref={ref} (diff={abs(got - ref)})"
                )

    # Verify 2D batched prefill (wg_y > 0, batch = 3) across std/k/iq modules with chunked row_offset
    batch_size = 3
    for fmt_name, abi_kind, be, bb, mod_suffix in _ALL_25_SPEC:
        mod_words = modules[f"ggml_gemv_{mod_suffix}"]
        in_dim = max(be * 2, 256)
        rb = (in_dim // be) * bb
        out_dim = 5
        w_bytes = _make_test_blocks(abi_kind, out_dim, in_dim, be, bb)
        x_batch: list[float] = []
        for b in range(batch_size):
            x_batch.extend((((i + b * 5) % 17) - 8.0) * 0.125 for i in range(in_dim))

        y_head = simulate_spirv_gemv(
            mod_words, x_batch, w_bytes, iq_bytes, out_dim, in_dim, 0, rb, abi_kind, 2, batch_size
        )
        y_tail = simulate_spirv_gemv(
            mod_words, x_batch, w_bytes, iq_bytes, out_dim, in_dim, 2, rb, abi_kind, 4, batch_size
        )
        y_sim = {**y_head, **y_tail}
        if sorted(y_sim.keys()) != list(range(batch_size * out_dim)):
            raise AssertionError(f"{fmt_name} batch={batch_size}: output keys mismatch {sorted(y_sim.keys())}")
        for b in range(batch_size):
            x_tok = x_batch[b * in_dim : (b + 1) * in_dim]
            for row in range(out_dim):
                ref = _ref_gemv_row(abi_kind, w_bytes[row * rb : (row + 1) * rb], x_tok, iq_bytes)
                got = y_sim[b * out_dim + row]
                tol = max(1e-4, abs(ref) * 1e-4)
                if not math.isfinite(got) or abs(got - ref) > tol:
                    raise AssertionError(
                        f"{fmt_name} (abi={abi_kind}) batch={b} row={row}: sim={got} != ref={ref} (diff={abs(got - ref)})"
                    )


def format_c_header_section(modules: dict[str, list[int]]) -> str:
    lines: list[str] = [
        "/* BEGIN GENERATED GGML SPIR-V MODULES (gen_vulkan_ggml_spirv.py) */",
        "#define PRISM_SPIRV_GGML_MODULE_COUNT 3u",
        "",
    ]
    descs: list[str] = []
    for mod_name, words in modules.items():
        csum = fnv1a_words(words)
        lines.append(f"static const uint32_t kPrismSpirv_{mod_name}[{len(words)}] = {{")
        for i in range(0, len(words), 8):
            chunk = ", ".join(f"0x{w:08X}u" for w in words[i : i + 8])
            lines.append(f"    {chunk},")
        lines.append("};")
        lines.append("")
        descs.append(
            f'    {{ "{mod_name}", kPrismSpirv_{mod_name}, {len(words)}u, '
            f"PRISM_SPIRV_VERSION_1_3, 0x{csum:08X}u, {LOCAL_SIZE_X}u, 1u, 1u }},"
        )
    lines.append(
        "static const PrismSpirvModuleDesc kPrismSpirvGgmlModules[PRISM_SPIRV_GGML_MODULE_COUNT] = {"
    )
    lines.extend(descs)
    lines.append("};")
    lines.append("/* END GENERATED GGML SPIR-V MODULES */")
    return "\n".join(lines)


def update_header_file(header_path: Path, section: str) -> None:
    text = header_path.read_text(encoding="utf-8")
    pattern = re.compile(
        r"/\* BEGIN GENERATED GGML SPIR-V MODULES.*?/\* END GENERATED GGML SPIR-V MODULES \*/",
        re.S,
    )
    if pattern.search(text):
        updated = pattern.sub(section, text, count=1)
    else:
        anchor = "static inline uint32_t prism_spirv_fnv1a_words("
        if anchor not in text:
            raise RuntimeError(f"Could not find anchor `{anchor}` in {header_path}")
        updated = text.replace(anchor, section + "\n\n" + anchor, 1)
    header_path.write_text(updated, encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate & verify SPIR-V 1.3 GGML GEMV kernels.")
    parser.add_argument("--check", action="store_true", help="Verify header matches generator without writing")
    parser.add_argument("--no-sim", action="store_true", help="Skip 32-lane SPIR-V VM differential test")
    args = parser.parse_args()

    hal_dir = Path(__file__).resolve().parents[1]
    iq_header = hal_dir / "csrc" / "prism_ggml_iq_tables.h"
    spirv_header = hal_dir / "csrc" / "vulkan" / "vulkan_spirv_shaders.h"

    modules = generate_modules()
    for mod_name, words in modules.items():
        validate_spirv_words(mod_name, words)
    if not args.no_sim:
        verify_all_25_formats(modules, iq_header)

    section = format_c_header_section(modules)
    if args.check:
        text = spirv_header.read_text(encoding="utf-8")
        if section not in text:
            print("ERROR: vulkan_spirv_shaders.h is out of date with gen_vulkan_ggml_spirv.py", file=sys.stderr)
            return 1
        print("OK: vulkan_spirv_shaders.h matches gen_vulkan_ggml_spirv.py")
    else:
        update_header_file(spirv_header, section)
        print(f"Updated {spirv_header}")

    for mod_name, words in modules.items():
        print(f"  {mod_name}: {len(words)} words, fnv1a=0x{fnv1a_words(words):08X}")
    if not args.no_sim:
        print("  Simulated & verified all 25 GGML formats across 32-lane SPIR-V VM.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
