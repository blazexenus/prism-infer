//! Shared SPIR-V 1.3 constants, binary encoding helpers, FNV-1a checksums, and IEEE-754 f16/f32 utilities.

pub const PRISM_SPIRV_MAGIC: u32 = 0x0723_0203;
pub const PRISM_SPIRV_VERSION_1_3: u32 = 0x0001_0300;
pub const LOCAL_SIZE_X: u32 = 32;

// SPIR-V opcodes (Khronos SPIR-V Unified Specification)
pub const OP_EXT_INST_IMPORT: u32 = 11;
pub const OP_EXT_INST: u32 = 12;
pub const OP_MEMORY_MODEL: u32 = 14;
pub const OP_ENTRY_POINT: u32 = 15;
pub const OP_EXECUTION_MODE: u32 = 16;
pub const OP_CAPABILITY: u32 = 17;
pub const OP_TYPE_VOID: u32 = 19;
pub const OP_TYPE_BOOL: u32 = 20;
pub const OP_TYPE_INT: u32 = 21;
pub const OP_TYPE_FLOAT: u32 = 22;
pub const OP_TYPE_VECTOR: u32 = 23;
pub const OP_TYPE_ARRAY: u32 = 28;
pub const OP_TYPE_RUNTIME_ARRAY: u32 = 29;
pub const OP_TYPE_STRUCT: u32 = 30;
pub const OP_TYPE_POINTER: u32 = 32;
pub const OP_TYPE_FUNCTION: u32 = 33;
pub const OP_CONSTANT_TRUE: u32 = 41;
pub const OP_CONSTANT_FALSE: u32 = 42;
pub const OP_CONSTANT: u32 = 43;
pub const OP_FUNCTION: u32 = 54;
pub const OP_FUNCTION_END: u32 = 56;
pub const OP_VARIABLE: u32 = 59;
pub const OP_LOAD: u32 = 61;
pub const OP_STORE: u32 = 62;
pub const OP_ACCESS_CHAIN: u32 = 65;
pub const OP_DECORATE: u32 = 71;
pub const OP_MEMBER_DECORATE: u32 = 72;
pub const OP_COMPOSITE_EXTRACT: u32 = 81;
pub const OP_CONVERT_FTOU: u32 = 109;
pub const OP_CONVERT_FTOS: u32 = 110;
pub const OP_CONVERT_STOF: u32 = 111;
pub const OP_CONVERT_UTOF: u32 = 112;
pub const OP_BITCAST: u32 = 124;
pub const OP_FNEGATE: u32 = 127;
pub const OP_IADD: u32 = 128;
pub const OP_FADD: u32 = 129;
pub const OP_ISUB: u32 = 130;
pub const OP_FSUB: u32 = 131;
pub const OP_IMUL: u32 = 132;
pub const OP_FMUL: u32 = 133;
pub const OP_UDIV: u32 = 134;
pub const OP_FDIV: u32 = 136;
pub const OP_UMOD: u32 = 137;
pub const OP_IS_NAN: u32 = 156;
pub const OP_LOGICAL_OR: u32 = 166;
pub const OP_LOGICAL_AND: u32 = 167;
pub const OP_LOGICAL_NOT: u32 = 168;
pub const OP_SELECT: u32 = 169;
pub const OP_IEQUAL: u32 = 170;
pub const OP_INOT_EQUAL: u32 = 171;
pub const OP_UGREATER_THAN: u32 = 172;
pub const OP_SGREATER_THAN: u32 = 173;
pub const OP_UGREATER_THAN_EQUAL: u32 = 174;
pub const OP_ULESS_THAN: u32 = 176;
pub const OP_SLESS_THAN: u32 = 177;
pub const OP_ULESS_THAN_EQUAL: u32 = 178;
pub const OP_F_ORD_EQUAL: u32 = 180;
pub const OP_F_ORD_LESS_THAN: u32 = 184;
pub const OP_F_ORD_GREATER_THAN: u32 = 186;
pub const OP_F_ORD_LESS_THAN_EQUAL: u32 = 188;
pub const OP_F_ORD_GREATER_THAN_EQUAL: u32 = 190;
pub const OP_SHR_LOGICAL: u32 = 194;
pub const OP_SHR_ARITH: u32 = 195;
pub const OP_SHL: u32 = 196;
pub const OP_BITWISE_OR: u32 = 197;
pub const OP_BITWISE_XOR: u32 = 198;
pub const OP_BITWISE_AND: u32 = 199;
pub const OP_CONTROL_BARRIER: u32 = 224;
pub const OP_LOOP_MERGE: u32 = 246;
pub const OP_SELECTION_MERGE: u32 = 247;
pub const OP_LABEL: u32 = 248;
pub const OP_BRANCH: u32 = 249;
pub const OP_BRANCH_COND: u32 = 250;
pub const OP_SWITCH: u32 = 251;
pub const OP_RETURN: u32 = 253;

// Operand constants
pub const CAP_SHADER: u32 = 1;
pub const ADDR_LOGICAL: u32 = 0;
pub const MEM_GLSL450: u32 = 1;
pub const EXEC_MODEL_GLCOMPUTE: u32 = 5;
pub const EXEC_MODE_LOCALSIZE: u32 = 17;

pub const SC_INPUT: u32 = 1;
pub const SC_WORKGROUP: u32 = 4;
pub const SC_FUNCTION: u32 = 7;
pub const SC_PUSH_CONSTANT: u32 = 9;
pub const SC_STORAGE_BUFFER: u32 = 12;

pub const DEC_BLOCK: u32 = 2;
pub const DEC_ARRAY_STRIDE: u32 = 6;
pub const DEC_BUILTIN: u32 = 11;
pub const DEC_BINDING: u32 = 33;
pub const DEC_DESCRIPTOR_SET: u32 = 34;
pub const DEC_OFFSET: u32 = 35;

pub const BUILTIN_WORKGROUP_ID: u32 = 26;
pub const BUILTIN_LOCAL_INVOCATION_ID: u32 = 27;

// GLSL.std.450 extended opcodes
pub const GLSL_ROUND_EVEN: u32 = 2;
pub const GLSL_FABS: u32 = 4;
pub const GLSL_SIN: u32 = 13;
pub const GLSL_COS: u32 = 14;
pub const GLSL_TANH: u32 = 21;
pub const GLSL_EXP: u32 = 27;
pub const GLSL_SQRT: u32 = 31;
pub const GLSL_FMIN: u32 = 37;
pub const GLSL_FMAX: u32 = 40;
pub const GLSL_FCLAMP: u32 = 43;
pub const GLSL_UNPACK_HALF2X16: u32 = 62;

pub fn pack_str(s: &str) -> Vec<u32> {
    let mut raw = s.as_bytes().to_vec();
    raw.push(0);
    while !raw.len().is_multiple_of(4) {
        raw.push(0);
    }
    raw.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

pub fn decode_str(words: &[u32]) -> Result<String, String> {
    let mut bytes = Vec::with_capacity(words.len() * 4);
    for &w in words {
        bytes.extend_from_slice(&w.to_le_bytes());
    }
    let nul_pos = bytes.iter().position(|&b| b == 0).unwrap_or(bytes.len());
    String::from_utf8(bytes[..nul_pos].to_vec())
        .map_err(|e| format!("invalid UTF-8 string in SPIR-V operand: {e}"))
}

pub fn emit_inst(out: &mut Vec<u32>, op: u32, operands: &[u32]) {
    let wc = 1 + operands.len() as u32;
    out.push((wc << 16) | op);
    out.extend_from_slice(operands);
}

pub fn fnv1a_words(words: &[u32]) -> u32 {
    let mut h: u32 = 0x811C_9DC5;
    for &w in words {
        for s in [0u32, 8, 16, 24] {
            h ^= (w >> s) & 0xFF;
            h = h.wrapping_mul(0x0100_0193);
        }
    }
    h
}

#[inline]
pub fn f32_to_u32(val: f32) -> u32 {
    val.to_bits()
}

#[inline]
pub fn u32_to_f32(bits: u32) -> f32 {
    f32::from_bits(bits)
}

pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits & 0x8000) << 16;
    let exp = (bits >> 10) & 0x1F;
    let frac = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            let shift = frac.leading_zeros() - 21;
            let norm_frac = (frac << shift) & 0x03FF;
            let new_exp = 127 - 14 - shift;
            sign | (new_exp << 23) | (norm_frac << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (frac << 13)
    } else {
        let new_exp = u32::from(exp) + (127 - 15);
        sign | (new_exp << 23) | (frac << 13)
    };
    f32::from_bits(f32_bits)
}

pub fn f32_to_f16_bits(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
        if frac == 0 {
            return sign | 0x7C00;
        }
        let nan_payload = ((frac >> 13) as u16).max(1);
        return sign | 0x7E00 | nan_payload;
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -25 {
        return sign;
    }
    if unbiased < -14 {
        let mant = 0x0080_0000 | frac;
        let shift = (-14 - unbiased) as u32 + 13;
        let half = 1u32 << (shift - 1);
        let remainder = mant & ((1u32 << shift) - 1);
        let mut sub = (mant >> shift) as u16;
        if remainder > half || (remainder == half && (sub & 1) != 0) {
            sub += 1;
        }
        return sign | sub;
    }

    let half = 1u32 << 12;
    let remainder = frac & 0x1FFF;
    let mut mant16 = (frac >> 13) as u16;
    let mut exp16 = (unbiased + 15) as u16;
    if remainder > half || (remainder == half && (mant16 & 1) != 0) {
        mant16 += 1;
        if mant16 == 0x0400 {
            mant16 = 0;
            exp16 += 1;
            if exp16 >= 31 {
                return sign | 0x7C00;
            }
        }
    }
    sign | (exp16 << 10) | mant16
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pack_and_decode_str_roundtrip() {
        for s in ["", "a", "ab", "abc", "abcd", "GLSL.std.450", "main"] {
            let packed = pack_str(s);
            let decoded = decode_str(&packed);
            assert_eq!(decoded.as_deref(), Ok(s));
        }
    }

    #[test]
    fn f16_roundtrip_and_ties_to_even() {
        for bits in 0u16..=u16::MAX {
            let f = f16_bits_to_f32(bits);
            if f.is_nan() {
                assert!(f16_bits_to_f32(f32_to_f16_bits(f)).is_nan());
            } else {
                let back = f32_to_f16_bits(f);
                assert_eq!(back, bits, "mismatch for bits=0x{bits:04X}, f={f}");
            }
        }
        // Tie-to-even: halfway between 1.0 (0x3C00) and 1.0 + 2^-10 (0x3C01)
        let mid_even = 1.0f32 + 2.0f32.powi(-11);
        assert_eq!(f32_to_f16_bits(mid_even), 0x3C00);
        let mid_odd = 1.0f32 + 3.0f32 * 2.0f32.powi(-11);
        assert_eq!(f32_to_f16_bits(mid_odd), 0x3C02);
        // Subnormal tie-to-even around 2^-25
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-25)), 0x0000);
        assert_eq!(f32_to_f16_bits(2.0f32.powi(-25) * 1.1), 0x0001);
    }

    #[test]
    fn fnv1a_deterministic() {
        assert_eq!(fnv1a_words(&[]), 0x811C_9DC5);
        assert_ne!(fnv1a_words(&[PRISM_SPIRV_MAGIC]), 0x811C_9DC5);
    }
}
