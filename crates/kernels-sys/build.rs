#[path = "../apple-cpu/build.rs"]
mod apple_cpu;
#[path = "../arm-cpu/build.rs"]
mod arm_flags;
// Builds the vendored ggml subset plus our shims with EXACTLY the flags llama.cpp uses for the
// library each item comes from (read from the pinned build's build.ninja, KleidiAI off):
//   ggml-cpu  (repack kernels, arm quants, vec.cpp, ported ops):
//             -O3 -DNDEBUG -march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme
//   ggml-base (ggml-quants.c: quantize_row_q8_K_ref, dequantize_row_*): -O3 -DNDEBUG, no -march
// Scalar float code is FMA-contracted by GCC (-ffp-contract=fast is the GNU default), so the
// flags and the compiler are part of the numerics; see PROVENANCE.md.
use std::path::PathBuf;

const CPU_ARCH: &str = "-march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme";

fn main() {
    println!("cargo:rustc-check-cfg=cfg(draft_asm)");
    println!("cargo:rustc-check-cfg=cfg(forge_asm)");
    // O-174: the kernels are aarch64 (NEON, dotprod, i8mm). On any other target nothing is
    // compiled and every kernel entry point is a stub that refuses (src/lib.rs `ffi_decls!`), so
    // the crates above build for `oxe-server --engine stub` (x86_64 CI). aarch64: unchanged.
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("aarch64") {
        println!("cargo:rustc-env=OXE_KERNEL_CFLAGS=none (not aarch64: kernels not built)");
        return;
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let vendor = root.join("vendor/ggml-subset");
    let generated = vendor.join("generated");
    let upstream = generated.join("upstream");
    let csrc = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
        cc::Build::new()
            .flag("-march=armv9.2-a+sme2")
            .file(csrc.join("ordered.S"))
            .file(csrc.join("ordered_za.c"))
            .compile("oxe_ordered");
        cc::Build::new()
            .cpp(true)
            .flag("-std=c++17")
            .flag("-fobjc-arc")
            .file(csrc.join("apple.mm"))
            .compile("oxe_metal");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
    }
    let darwin = apple_cpu::darwin();
    // Linux native kernels keep their ISA floor even when Rust targets Apple Silicon.
    // Preserve the Apple load policy for those builds despite the native I8MM macro.
    println!("cargo:rerun-if-env-changed=OXE_C_TARGET_CPU");
    println!("cargo:rerun-if-env-changed=CARGO_ENCODED_RUSTFLAGS");
    let rustflags = std::env::var("CARGO_ENCODED_RUSTFLAGS").unwrap_or_default();
    let rust_cpu = rustflags
        .split('\x1f')
        .rev()
        .find_map(|flag| flag.trim_start_matches("-C").strip_prefix("target-cpu="));
    let c_cpu = std::env::var("OXE_C_TARGET_CPU").ok();
    let target_cpu = c_cpu
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(rust_cpu);
    let apple_linux = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux")
        && std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() == Ok("aarch64")
        && match target_cpu {
            Some(cpu) if cpu != "native" => cpu.starts_with("apple-"),
            _ => {
                cfg!(target_os = "linux")
                    && std::env::var("HOST").ok() == std::env::var("TARGET").ok()
                    && std::fs::read("/proc/device-tree/compatible")
                        .or_else(|_| std::fs::read("/sys/firmware/devicetree/base/compatible"))
                        .is_ok_and(|dt| {
                            dt.split(|&b| b == 0)
                                .any(|id| matches!(id, b"apple,t8112" | b"apple,arm-platform"))
                        })
            }
        };

    let arch = if darwin { apple_cpu::M1 } else { CPU_ARCH };
    let base = |b: &mut cc::Build| {
        b.opt_level(3)
            .define("NDEBUG", None)
            .define("_GNU_SOURCE", None)
            .define("_XOPEN_SOURCE", "600")
            .warnings(false);
        // cc adds its own -march/-mcpu for some targets only when asked; be explicit about none
        b.flag_if_supported("-fno-fast-math");
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos") {
            b.flag("-ffp-contract=off");
        }
    };

    println!("cargo:rerun-if-env-changed=OXE_ASM_KERNELS");
    let use_asm = matches!(
        std::env::var("CARGO_CFG_TARGET_OS").as_deref(),
        Ok("linux" | "macos")
    ) && std::env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little")
        && std::env::var("OXE_ASM_KERNELS").as_deref() != Ok("off");

    if use_asm {
        let out = PathBuf::from(std::env::var_os("OUT_DIR").unwrap());
        let mut compiler = cc::Build::new().cpp(true).get_compiler().to_command();
        compiler.arg("-march=armv8.2-a+dotprod");
        if darwin || cc::Build::new().cpp(true).get_compiler().is_like_clang() {
            compiler.arg("-ffp-contract=off");
        }
        println!("cargo:rerun-if-env-changed=OXE_FORGE_PROFILE");
        let apple = match std::env::var("OXE_FORGE_PROFILE").as_deref() {
            Ok("apple") => true,
            Ok("oryon") => false,
            Err(_) => darwin,
            _ => panic!("invalid Forge profile"),
        };
        println!("cargo:rustc-env=FORGE_APPLE={apple}");
        let mut mm = cc::Build::new().cpp(true).get_compiler().to_command();
        mm.arg(arch);
        if darwin || cc::Build::new().cpp(true).get_compiler().is_like_clang() {
            mm.arg("-ffp-contract=off");
        }
        oxe_forge::production::emit_gemm(&root, &out, mm);
        oxe_forge::production::emit(&root, &out, compiler, apple, darwin);
        cc::Build::new()
            .flag(arch)
            .file(out.join("forge_mm.S"))
            .file(out.join("forge.S"))
            .file(out.join("dense.S"))
            .compile("oxe_forge");
        println!("cargo:rustc-cfg=forge_asm");
    }
    // ggml-cpu C items
    let mut c1 = cc::Build::new();
    base(&mut c1);
    if use_asm {
        c1.define("KERNELS_SYS_WAVE2", None);
        c1.file(csrc.join("oxe_mixed_dot.S"));
    }
    let actual = arm_flags::configure(&mut c1, arch, true);
    c1.include(&vendor)
        .include(&generated)
        .file(csrc.join("oxe_quants.c"))
        .file(csrc.join("oxe_mixed.c"))
        .file(csrc.join("oxe_cohort_kv.c"))
        .file(csrc.join("oxe_exact_delta.c"))
        .flag("-std=gnu11")
        .compile("oxe_ggml_c");

    // ggml-cpu C++: repack kernels + interleavers (shim includes repack_subset.cpp)
    let mut cpp = cc::Build::new();
    base(&mut cpp);
    cpp.cpp(true)
        .include(&vendor)
        .include(&generated)
        .include(&csrc)
        .flag("-std=gnu++17")
        .file(csrc.join("oxe_shim.cpp"))
        .file(csrc.join("oxe_plane_head.cpp"))
        .file(csrc.join("oxe_native_quant.cpp"));
    let mut cpp_m1 = cpp.clone();
    if darwin {
        cpp_m1.define("M1_PACKED_TILES", None);
        if use_asm {
            // Wave 4 quantization uses baseline NEON and resolves signed
            // ties in memory order, including the first negative maximum.
            cpp_m1
                .define("KERNELS_SYS_WAVE4_KV", None)
                .define("M1_WAVE10", None)
                .file(csrc.join("oxe_wave13_ldnp.S"));
        } else {
            cpp_m1.define("NO_ASM_KERNELS", None);
        }
    }
    if use_asm {
        cpp.define("KERNELS_SYS_WAVE13", None)
            .file(csrc.join("oxe_wave13_ldnp.S"));
        cpp.define("KERNELS_SYS_WAVE4_KV", None);
        cpp.define("KERNELS_SYS_WAVE2", None);
        cpp.define("KERNELS_SYS_Q4K_ASM", None);
        cpp.define("KERNELS_SYS_WIDE", None)
            .file(csrc.join("oxe_wide_q4k.S"))
            .file(csrc.join("oxe_wide_q5k.S"))
            .file(csrc.join("oxe_wide_q6k.S"));
        println!("cargo:rerun-if-env-changed=OXE_Q4K_PAIR");
        if std::env::var("OXE_Q4K_PAIR").as_deref() != Ok("off") {
            cpp.define("KERNELS_SYS_Q4K_PAIR", None)
                .file(csrc.join("oxe_q4k_narrow.S"));
        }
        cpp.define("KERNELS_SYS_WAVE8_DOWN", None)
            .file(csrc.join("oxe_wave8_down.S"));
        cpp.define("KERNELS_SYS_Q6K_ASM", None);
        cpp.define("KERNELS_SYS_WAVE12", None)
            .file(csrc.join("oxe_wave12_decode.S"));
        cpp.define("KERNELS_SYS_WAVE14", None)
            .file(csrc.join("oxe_wave14_head_dense.S"))
            .file(csrc.join("oxe_apple_q6_panel.S"));
        cpp.define("KERNELS_SYS_WAVE11", None)
            .file(csrc.join("oxe_wave11_prefill.S"));
        cpp.define("KERNELS_SYS_PLANE_ASM", None)
            .define("KERNELS_SYS_PLANE3", None)
            .file(csrc.join("oxe_plane_head3_arm64.S"))
            .file(csrc.join("oxe_plane_head_asm.S"));
    } else {
        cpp.define("NO_ASM_KERNELS", None);
    }
    if darwin {
        apple_cpu::variants("oxe_ggml_cpp", &mut cpp_m1, &mut cpp, CPU_ARCH);
    } else {
        // Clang can contract vmlaq/vmlsq in some lanes but leave the
        // reference split. Match the GCC NEON fold in both builds. Explicit
        // vfmaq operations still fuse. Keep ops and score flags separate.
        cpp.flag("-ffp-contract=off");
        if apple_linux {
            cpp.define("KERNELS_SYS_APPLE_LINUX", None);
        }
        arm_flags::configure(&mut cpp, CPU_ARCH, true);
        cpp.compile("oxe_ggml_cpp");
    }

    // ggml-cpu C++: upstream vec.cpp verbatim + the ported ops (against the upstream headers)
    let mut ops = cc::Build::new();
    base(&mut ops);
    // Wave 6 score scaling requires a single rounding, unlike quantized GEMV.
    ops.flag("-ffp-contract=fast");
    ops.cpp(true)
        .include(upstream.join("src"))
        .include(upstream.join("src/ggml-cpu"))
        .include(upstream.join("include"))
        .flag("-std=gnu++17");
    let vec = upstream.join("src/ggml-cpu/vec.cpp");
    if darwin {
        // One shared copy owns the GELU tables. The ISA benchmark checks
        // individual features before selecting an instruction loop.
        ops.clone().flag(apple_cpu::M1).file(vec).compile("oxe_vec");
        ops.clone()
            .flag(CPU_ARCH)
            .file(csrc.join("oxe_isa_roof.cpp"))
            .compile("oxe_isa_roof");
    } else {
        ops.file(vec);
    }
    ops.file(csrc.join("oxe_ops.cpp"))
        .file(csrc.join("oxe_pfa2x.cpp"))
        .file(csrc.join("oxe_pfg.cpp"));
    if use_asm {
        ops.define("KERNELS_SYS_WAVE4_KV", None);
        ops.define("KERNELS_SYS_WAVE2", None);
        ops.define("KERNELS_SYS_WAVE5", None);
        ops.define("KERNELS_SYS_PFA2X_ASM", None);
        ops.define("KERNELS_SYS_WAVE11", None);
        if !darwin {
            ops.define("KERNELS_SYS_PFG_ELEM", None)
                .file(csrc.join("oxe_pfg_elem.S"));
        }
    } else {
        ops.define("NO_ASM_KERNELS", None);
    }
    if darwin {
        // Keep the FP32 GDN and FP16 attention leaves on M1. Only QK8
        // assembly needs I8MM, guarded separately in oxe_ops.cpp.
        apple_cpu::variants("oxe_ggml_ops", &mut ops.clone(), &mut ops, CPU_ARCH);
    } else {
        if apple_linux {
            ops.define("KERNELS_SYS_APPLE_LINUX", None);
        }
        arm_flags::configure(&mut ops, CPU_ARCH, true);
        ops.file(csrc.join("oxe_isa_roof.cpp"))
            .compile("oxe_ggml_ops");
    }

    if use_asm {
        println!("cargo:rustc-cfg=draft_asm");
        let mut asm = cc::Build::new();
        if apple_linux {
            asm.define("KERNELS_SYS_APPLE_LINUX", None);
        }
        arm_flags::configure(&mut asm, CPU_ARCH, false);
        asm.clone()
            .file(csrc.join("prefill_glue.S"))
            .compile("oxe_prefill_glue");
        asm.define("KERNELS_SYS_WAVE2", None)
            .define("KERNELS_SYS_WAVE4", None)
            .define("KERNELS_SYS_WAVE4_KV", None)
            .file(csrc.join("oxe_wave4_kv_quant.S"))
            .file(csrc.join("oxe_wave2.S"))
            .file(csrc.join("oxe_minicpm5_down.S"))
            .file(csrc.join("oxe_oxq3p_arm64.S"))
            .compile("oxe_wave2");
    }

    // ggml-base items (no -march), C. Compiled (and so linked) LAST: oxe_ggml_cpp calls
    // quantize_row_q8_K_ref, and a single-pass static link only resolves it from a later archive
    // (the kernels-sys lib test failed to link in CI otherwise). Link order only; same objects.
    let mut c0 = cc::Build::new();
    base(&mut c0);
    if !darwin
        && std::env::var("OXE_CLANG_THINLTO").as_deref() == Ok("1")
        && c0.get_compiler().is_like_clang()
    {
        c0.flag("-ffp-contract=off");
    }
    c0.include(&vendor)
        .include(&generated)
        .file(generated.join("quants_base.c"))
        .flag("-std=gnu11")
        .compile("oxe_ggml_base");

    println!(
        "cargo:rerun-if-changed={}",
        root.join("npu/oxn/common").display()
    );
    println!("cargo:rerun-if-changed={}", vendor.display());
    println!("cargo:rerun-if-changed={}", csrc.display());
    println!("cargo:rerun-if-changed=../qwen4exp/csrc/plane_head.inc");
    println!("cargo:rustc-env=OXE_KERNEL_CFLAGS=ggml-cpu: -O3 -DNDEBUG {actual}; ggml-base: -O3 -DNDEBUG");
}
