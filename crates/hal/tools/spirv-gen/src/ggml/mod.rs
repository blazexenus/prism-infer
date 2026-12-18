//! GGML GEMV SPIR-V 1.3 generator, validator, 32-lane VM verifier, and C header formatter.

pub mod builder;
pub mod kernels;
pub mod validate_sim;

use std::fmt::Write as _;
use std::path::Path;

use crate::spirv::{LOCAL_SIZE_X, fnv1a_words};

// PrismGgmlIqTableBlob byte offsets (matches csrc/prism_ggml_iq_tables.h)
pub const IQ_OFF_IQ2XXS_GRID: u32 = 0;
pub const IQ_OFF_IQ2XS_GRID: u32 = 2048;
pub const IQ_OFF_IQ2S_GRID: u32 = 6144;
pub const IQ_OFF_IQ3XXS_GRID: u32 = 14336;
pub const IQ_OFF_IQ3S_GRID: u32 = 15360;
pub const IQ_OFF_IQ1S_GRID_GPU: u32 = 17408;
pub const IQ_OFF_KSIGNS_IQ2XS: u32 = 25600;
pub const IQ_OFF_KMASK_IQ2XS: u32 = 25728;
pub const IQ_OFF_KVALUES_IQ4NL: u32 = 25736;
pub const IQ_OFF_KVALUES_MXFP4: u32 = 25752;
pub const IQ_BLOB_BYTES: usize = 25776;

// Frozen ABI kinds (matches GgmlQuantKind::as_abi_u32())
pub const ABI_F16: u32 = 0;
pub const ABI_BF16: u32 = 1;
pub const ABI_Q4_0: u32 = 2;
pub const ABI_Q8_0: u32 = 3;
pub const ABI_Q4_K: u32 = 4;
pub const ABI_Q6_K: u32 = 5;
pub const ABI_F32: u32 = 6;
pub const ABI_Q5_0: u32 = 7;
pub const ABI_Q5_1: u32 = 8;
pub const ABI_Q3_K: u32 = 9;
pub const ABI_Q5_K: u32 = 10;
pub const ABI_IQ4_NL: u32 = 11;
pub const ABI_IQ4_XS: u32 = 12;
pub const ABI_MXFP4: u32 = 13;
pub const ABI_Q4_1: u32 = 14;
pub const ABI_Q2_K: u32 = 15;
pub const ABI_IQ2_XXS: u32 = 16;
pub const ABI_IQ2_XS: u32 = 17;
pub const ABI_IQ3_XXS: u32 = 18;
pub const ABI_IQ1_S: u32 = 19;
pub const ABI_IQ3_S: u32 = 20;
pub const ABI_IQ2_S: u32 = 21;
pub const ABI_IQ1_M: u32 = 22;
pub const ABI_TQ1_0: u32 = 23;
pub const ABI_TQ2_0: u32 = 24;

pub fn generate_modules_ordered() -> Vec<(&'static str, Vec<u32>)> {
    let map = kernels::generate_modules();
    ["ggml_gemv_std", "ggml_gemv_k", "ggml_gemv_iq"]
        .into_iter()
        .filter_map(|name| map.get(name).map(|w| (name, w.clone())))
        .collect()
}

pub fn format_c_header_section(modules: &[(&'static str, Vec<u32>)]) -> String {
    let mut lines = vec![
        "/* BEGIN GENERATED GGML SPIR-V MODULES (gen_vulkan_ggml_spirv.py) */".to_string(),
        "#define PRISM_SPIRV_GGML_MODULE_COUNT 3u".to_string(),
        String::new(),
    ];
    let mut descs = Vec::with_capacity(modules.len());
    for (mod_name, words) in modules {
        let csum = fnv1a_words(words);
        lines.push(format!(
            "static const uint32_t kPrismSpirv_{mod_name}[{}] = {{",
            words.len()
        ));
        for chunk in words.chunks(8) {
            let mut row = String::from("    ");
            for (i, w) in chunk.iter().enumerate() {
                if i > 0 {
                    row.push_str(", ");
                }
                let _ = write!(row, "0x{w:08X}u");
            }
            row.push(',');
            lines.push(row);
        }
        lines.push("};".to_string());
        lines.push(String::new());
        descs.push(format!(
            "    {{ \"{mod_name}\", kPrismSpirv_{mod_name}, {}u, PRISM_SPIRV_VERSION_1_3, 0x{csum:08X}u, {LOCAL_SIZE_X}u, 1u, 1u }},",
            words.len()
        ));
    }
    lines.push(
        "static const PrismSpirvModuleDesc kPrismSpirvGgmlModules[PRISM_SPIRV_GGML_MODULE_COUNT] = {"
            .to_string(),
    );
    lines.extend(descs);
    lines.push("};".to_string());
    lines.push("/* END GENERATED GGML SPIR-V MODULES */".to_string());
    lines.join("\n")
}

fn update_header_file(header_path: &Path, section: &str) -> Result<(), String> {
    let text = std::fs::read_to_string(header_path)
        .map_err(|e| format!("failed to read {}: {e}", header_path.display()))?;
    let begin_marker = "/* BEGIN GENERATED GGML SPIR-V MODULES";
    let end_marker = "/* END GENERATED GGML SPIR-V MODULES */";
    let updated = if let Some(start) = text.find(begin_marker) {
        let end_rel = text[start..]
            .find(end_marker)
            .ok_or_else(|| format!("unterminated GGML section in {}", header_path.display()))?;
        let end = start + end_rel + end_marker.len();
        let mut out = String::with_capacity(text.len());
        out.push_str(&text[..start]);
        out.push_str(section);
        out.push_str(&text[end..]);
        out
    } else {
        let anchor = "static inline uint32_t prism_spirv_fnv1a_words(";
        let pos = text
            .find(anchor)
            .ok_or_else(|| format!("Could not find anchor `{anchor}` in {}", header_path.display()))?;
        let mut out = String::with_capacity(text.len() + section.len() + 2);
        out.push_str(&text[..pos]);
        out.push_str(section);
        out.push_str("\n\n");
        out.push_str(&text[pos..]);
        out
    };
    std::fs::write(header_path, updated)
        .map_err(|e| format!("failed to write {}: {e}", header_path.display()))
}

pub fn run(hal_dir: &Path, check: bool, no_sim: bool) -> Result<(), String> {
    let iq_header = hal_dir.join("csrc").join("prism_ggml_iq_tables.h");
    let spirv_header = hal_dir
        .join("csrc")
        .join("vulkan")
        .join("vulkan_spirv_shaders.h");

    let modules = generate_modules_ordered();
    for (mod_name, words) in &modules {
        validate_sim::validate_spirv_words(mod_name, words)?;
    }
    if !no_sim {
        validate_sim::verify_all_25_formats(&modules, &iq_header)?;
    }

    let section = format_c_header_section(&modules);
    if check {
        let text = std::fs::read_to_string(&spirv_header)
            .map_err(|e| format!("failed to read {}: {e}", spirv_header.display()))?
            .replace("\r\n", "\n");
        if !text.contains(&section) {
            return Err("vulkan_spirv_shaders.h is out of date with prism-spirv-gen ggml".to_string());
        }
        println!("OK: vulkan_spirv_shaders.h matches prism-spirv-gen ggml");
    } else {
        update_header_file(&spirv_header, &section)?;
        println!("Updated {}", spirv_header.display());
    }

    for (mod_name, words) in &modules {
        println!(
            "  {mod_name}: {} words, fnv1a=0x{:08X}",
            words.len(),
            fnv1a_words(words)
        );
    }
    if !no_sim {
        println!("  Simulated & verified all 25 GGML formats across 32-lane SPIR-V VM.");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use super::*;

    fn hal_dir() -> std::path::PathBuf {
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .map(Path::to_path_buf)
            .unwrap_or_default()
    }

    #[test]
    fn ggml_modules_bit_exact_and_checksums() {
        let modules = generate_modules_ordered();
        assert_eq!(modules.len(), 3);
        let expected = [
            ("ggml_gemv_std", 3765usize, 0xC8E4_03ADu32),
            ("ggml_gemv_k", 9065usize, 0xCA7B_C346u32),
            ("ggml_gemv_iq", 7217usize, 0xC442_A98Bu32),
        ];
        for ((name, words), (exp_name, exp_len, exp_crc)) in modules.iter().zip(expected.iter()) {
            assert_eq!(name, exp_name);
            assert_eq!(words.len(), *exp_len);
            assert_eq!(fnv1a_words(words), *exp_crc);
            assert!(validate_sim::validate_spirv_words(name, words).is_ok());
        }
        let section = format_c_header_section(&modules);
        let header_path = hal_dir()
            .join("csrc")
            .join("vulkan")
            .join("vulkan_spirv_shaders.h");
        let existing = std::fs::read_to_string(header_path);
        assert!(existing.is_ok());
        if let Ok(text) = existing {
            assert!(text.replace("\r\n", "\n").contains(&section));
        }
    }

    #[test]
    fn ggml_vm_all_25_formats() {
        let modules = generate_modules_ordered();
        let iq_header = hal_dir().join("csrc").join("prism_ggml_iq_tables.h");
        let res = validate_sim::verify_all_25_formats(&modules, &iq_header);
        assert!(res.is_ok(), "verify_all_25_formats failed: {res:?}");
    }

    #[test]
    fn ggml_validator_rejects_corrupt_header() {
        let mut modules = generate_modules_ordered();
        modules[0].1[0] = 0xDEAD_BEEF;
        assert!(validate_sim::validate_spirv_words("bad_magic", &modules[0].1).is_err());
    }
}
