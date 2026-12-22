fn main() {
    println!("cargo:rerun-if-changed=csrc/prism_hal.h");
    println!("cargo:rerun-if-changed=csrc/prism_hal_cpu_simd.h");
    println!("cargo:rerun-if-changed=csrc/prism_hal_cpu_gemm.h");
    println!("cargo:rerun-if-changed=csrc/prism_coproc.h");
    println!("cargo:rerun-if-changed=csrc/prism_async_storage.h");
    println!("cargo:rerun-if-changed=csrc/coproc/prism_coproc_abi.h");
    println!("cargo:rerun-if-changed=csrc/prism_mem_pressure.h");
    println!("cargo:rerun-if-changed=csrc/prism_mem_pressure_mac.m");
    println!("cargo:rerun-if-changed=csrc/prism_mem_pressure_win.c");
    println!("cargo:rerun-if-changed=csrc/prism_mem_pressure_linux.c");
    println!("cargo:rerun-if-changed=csrc/vulkan/vulkan_loader.h");
    println!("cargo:rerun-if-changed=csrc/vulkan/vulkan_spirv_shaders.h");
    println!("cargo:rerun-if-changed=csrc/vulkan/vulkan_graph_spirv_shaders.h");
    println!("cargo:rerun-if-changed=csrc/vulkan/vulkan_graph_gemm_shaders.h");
    println!("cargo:rerun-if-changed=csrc/vulkan/vulkan_graph_runtime.h");
    println!("cargo:rerun-if-changed=csrc/vulkan/prism_hal_vulkan.c");
    println!("cargo:rerun-if-changed=csrc/prism_hal_metal_graph.h");
    println!("cargo:rerun-if-changed=csrc/prism_hal_encoder_graph.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_encoder_graph.m");
    println!("cargo:rerun-if-changed=csrc/prism_hal_cpu.c");
    println!("cargo:rerun-if-changed=csrc/prism_hal_cpu_simd_unit.c");
    println!("cargo:rerun-if-changed=csrc/prism_exec_runtime.c");
    println!("cargo:rerun-if-changed=csrc/prism_hal_metal.m");
    println!("cargo:rerun-if-changed=csrc/prism_hal_mac_io.m");
    println!("cargo:rerun-if-changed=csrc/prism_hal_win_io.c");
    println!("cargo:rerun-if-changed=csrc/prism_hal_linux_io.c");
    println!("cargo:rerun-if-changed=csrc/metal/metal_common.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_core.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_attn_gdn.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_moe_qwen4.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_moe_gather.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_moe_gather_common.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_ggml.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_fp8_moe_ext.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_m4_tensor.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_m4_ggml.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_sampling.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_quant_desc.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_runtime_ext.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_runtime_ext_moe.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_runtime_moe.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_runtime_moe_gather.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_runtime_sampling.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_runtime_async_kv.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_paged_varlen.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_repack.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_repack.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_runtime_paged_varlen.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_msl_varlen_ops.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_runtime_varlen_special.h");
    println!("cargo:rerun-if-changed=csrc/metal/metal_loader.m");
    println!("cargo:rerun-if-changed=csrc/metal/metal_runtime.m");
    println!("cargo:rerun-if-changed=csrc/metal/metal_decode_floor.m");
    println!("cargo:rerun-if-changed=csrc/metal/metal_phase2.m");

    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");

    let target_os = cargo_env("CARGO_CFG_TARGET_OS");
    println!("cargo:rerun-if-env-changed=MACOSX_DEPLOYMENT_TARGET");
    let target_arch = cargo_env("CARGO_CFG_TARGET_ARCH");
    let target_env = cargo_env("CARGO_CFG_TARGET_ENV");
    let is_msvc = target_env == "msvc";
    let macos_min_flag = (target_os == "macos"
        && cargo_env("MACOSX_DEPLOYMENT_TARGET").trim().is_empty())
    .then_some("-mmacosx-version-min=13.0");

    let mut cpu_build = new_c_build(macos_min_flag);
    cpu_build
        .file("csrc/prism_hal_cpu.c")
        .file("csrc/prism_exec_runtime.c");

    if target_os == "macos" {
        cpu_build
            .define("PRISM_HAL_USE_ACCELERATE", "1")
            .define("ACCELERATE_NEW_LAPACK", "1");
        println!("cargo:rustc-link-lib=framework=Accelerate");
    }

    if target_arch == "x86_64" {
        cpu_build.define("PRISM_HAL_HAS_AVX2_UNIT", "1");
        if !is_msvc {
            cpu_build.define("PRISM_HAL_HAS_AVX512_UNIT", "1");
        }
    } else if target_arch == "aarch64" && !is_msvc {
        cpu_build.define("PRISM_HAL_HAS_DOTPROD_UNIT", "1");
    }

    cpu_build.compile("prism_hal_cpu");

    compile_simd_unit(
        "prism_hal_cpu_simd_base",
        "prism_cpu_simd_ops_baseline",
        &[],
        macos_min_flag,
    );
    if target_arch == "x86_64" {
        let avx2_flags: &[&str] = if is_msvc {
            &["/arch:AVX2"]
        } else {
            &["-mavx2", "-mfma"]
        };
        compile_simd_unit(
            "prism_hal_cpu_simd_avx2",
            "prism_cpu_simd_ops_avx2",
            avx2_flags,
            macos_min_flag,
        );
        if !is_msvc {
            compile_simd_unit(
                "prism_hal_cpu_simd_avx512",
                "prism_cpu_simd_ops_avx512",
                &["-mavx512f", "-mavx512bw", "-mavx512vnni"],
                macos_min_flag,
            );
        }
    } else if target_arch == "aarch64" && !is_msvc {
        compile_simd_unit(
            "prism_hal_cpu_simd_dotprod",
            "prism_cpu_simd_ops_dotprod",
            &["-march=armv8.2-a+dotprod"],
            macos_min_flag,
        );
    }

    let mut vk_build = new_c_build(macos_min_flag);
    vk_build.file("csrc/vulkan/prism_hal_vulkan.c");
    vk_build.compile("prism_hal_vulkan");

    if target_os == "macos" {
        let mut metal_build = new_objc_build(macos_min_flag);
        metal_build
            .file("csrc/prism_hal_metal.m")
            .file("csrc/metal/metal_loader.m")
            .file("csrc/metal/metal_runtime.m")
            .file("csrc/metal/metal_decode_floor.m")
            .file("csrc/metal/metal_phase2.m")
            .file("csrc/metal/metal_encoder_graph.m");
        metal_build.compile("prism_hal_metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=MetalPerformanceShaders");
        println!("cargo:rustc-link-lib=framework=Foundation");

        let mut mac_io_build = new_objc_build(macos_min_flag);
        mac_io_build.file("csrc/prism_hal_mac_io.m");
        mac_io_build.compile("prism_hal_storage");
        println!("cargo:rustc-link-lib=framework=IOKit");
        println!("cargo:rustc-link-lib=framework=CoreFoundation");

        let mut mac_mp_build = new_objc_build(macos_min_flag);
        mac_mp_build.file("csrc/prism_mem_pressure_mac.m");
        mac_mp_build.compile("prism_mem_pressure");

        link_macos_clang_rt();
    } else if target_os == "windows" {
        let mut win_io_build = new_c_build(macos_min_flag);
        win_io_build.file("csrc/prism_hal_win_io.c");
        win_io_build.compile("prism_hal_storage");

        let mut win_mp_build = new_c_build(macos_min_flag);
        win_mp_build.file("csrc/prism_mem_pressure_win.c");
        win_mp_build.compile("prism_mem_pressure");
        println!("cargo:rustc-link-lib=kernel32");
    } else if target_os == "linux" {
        let mut linux_io_build = new_c_build(macos_min_flag);
        linux_io_build.file("csrc/prism_hal_linux_io.c");
        linux_io_build.compile("prism_hal_storage");

        let mut linux_mp_build = new_c_build(macos_min_flag);
        linux_mp_build.file("csrc/prism_mem_pressure_linux.c");
        linux_mp_build.compile("prism_mem_pressure");
        println!("cargo:rustc-link-lib=pthread");
        println!("cargo:rustc-link-lib=dl");
        println!("cargo:rustc-link-lib=m");
    }
}

fn cargo_env(key: &str) -> String {
    std::env::vars_os()
        .find_map(|(k, v)| (k == key).then(|| v.to_string_lossy().into_owned()))
        .unwrap_or_default()
}

fn new_c_build(macos_min_flag: Option<&str>) -> cc::Build {
    let mut build = cc::Build::new();
    build.include("csrc").std("c11").opt_level(3).warnings(true);
    if let Some(flag) = macos_min_flag {
        build.flag(flag);
    }
    build
}

fn new_objc_build(macos_min_flag: Option<&str>) -> cc::Build {
    let mut build = cc::Build::new();
    build.include("csrc").flag("-fobjc-arc").opt_level(3).warnings(true);
    if let Some(flag) = macos_min_flag {
        build.flag(flag);
    }
    build
}

fn compile_simd_unit(
    lib_name: &str,
    symbol: &str,
    extra_flags: &[&str],
    macos_min_flag: Option<&str>,
) {
    let mut unit = new_c_build(macos_min_flag);
    unit.file("csrc/prism_hal_cpu_simd_unit.c")
        .define("PRISM_SIMD_OPS_SYMBOL", symbol);
    for flag in extra_flags {
        unit.flag(flag);
    }
    unit.compile(lib_name);
}

fn link_macos_clang_rt() {
    let compiler = cc::Build::new().get_compiler();
    let Ok(out) = compiler.to_command().arg("--print-resource-dir").output() else {
        return;
    };
    if !out.status.success() {
        return;
    }
    let resource_dir = String::from_utf8_lossy(&out.stdout).trim().to_owned();
    if resource_dir.is_empty() {
        return;
    }
    let darwin_lib_dir = std::path::Path::new(&resource_dir).join("lib").join("darwin");
    if darwin_lib_dir.join("libclang_rt.osx.a").is_file() {
        println!("cargo:rustc-link-search=native={}", darwin_lib_dir.display());
        println!("cargo:rustc-link-lib=static=clang_rt.osx");
    }
}
