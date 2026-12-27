#[path = "../apple-cpu/build.rs"]
mod apple_cpu;
#[path = "../arm-cpu/build.rs"]
mod arm_flags;
// Builds the vendored Flash kernel subset (vendor/ggml-flash, see its PROVENANCE.md) with the same
// ggml-cpu flags as crates/kernels-sys: -O3 -DNDEBUG -std=gnu11 -march=armv8.6-a+dotprod+i8mm+fp16+fp16fml+bf16+nosve+nosme.
// GCC FMA contraction (-ffp-contract=fast, the GNU default) is part of the numerics.
use std::path::PathBuf;
use std::process::Command;

const CPU_ARCH: &str = "-march=armv8.6-a+dotprod+i8mm+fp16+fp16fml+bf16+nosve+nosme";

fn main() {
    println!("cargo:rerun-if-changed=../metal/src/archive.h");
    // Everything below is aarch64-only: the Flash C subset and the prefill tiles are compiled with
    // -march=armv8.6-a, the graph port with -mcpu=oryon-1, and the graph port is linked against a
    // pre-existing PRODUCTION ggml archive. On any other target nothing is compiled, no archive is
    // looked for, and no ld/objcopy/ar runs; every fg_* / oxf_* entry point is a stub that refuses
    // (kernel_decls! in src/lib.rs), so a non-aarch64 build checks and cannot fabricate results.
    // Same guard as kernels-sys' and int8-gemm's build.rs. aarch64: unchanged.
    println!("cargo:rustc-check-cfg=cfg(qsa_asm)");
    record_git_commit();
    if std::env::var("CARGO_CFG_TARGET_ARCH").as_deref() != Ok("aarch64") {
        println!("cargo:rustc-env=OXF_KERNEL_CFLAGS=none (not aarch64: Flash kernels not built)");
        return;
    }
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let v = root.join("vendor/ggml-flash");
    let g = v.join("generated");
    let up = g.join("upstream");
    let mut b = cc::Build::new();
    b.opt_level(3)
        .define("NDEBUG", None)
        .define("_GNU_SOURCE", None)
        .warnings(false)
        .flag("-std=gnu11")
        .flag_if_supported("-fno-fast-math")
        .include(&v)
        .include(&g)
        .include(up.join("include"))
        .include(up.join("src"))
        .include(up.join("src/ggml-cpu"))
        .file(v.join("oxf_kernels.c"))
        .file(up.join("src/ggml-cpu/expert-r4.c"));
    if v.join("compat.c").exists() {
        b.file(v.join("compat.c"));
    }
    let actual = if apple_cpu::darwin() {
        // Upstream otherwise aborts gemm4 without MATMUL_INT8. Keep R4's
        // four-token fold using the SDOT implementation in dotprod.h.
        let mut m1 = b.clone();
        m1.define("R4_HAVE_GEMM", "1");
        apple_cpu::variants("oxf_flash", &mut m1, &mut b, CPU_ARCH);
        CPU_ARCH.to_owned()
    } else {
        let flag = arm_flags::configure(&mut b, CPU_ARCH, true);
        b.compile("oxf_flash");
        flag
    };

    // PREFILL expert tiles (csrc/pf_expert.c + the tiles of pf_kernels.c), FMA contraction OFF: the fold is explicit
    let mut pf = cc::Build::new();
    println!("cargo:rerun-if-env-changed=OXE_ASM_KERNELS");
    let darwin = std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos");
    // The ordered FITQ CPU graph has no optional native fallback on ARM64.
    if darwin || std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
        println!("cargo:rerun-if-changed=src/fitq_engine/fitq_ordered.S");
        println!("cargo:rerun-if-changed=src/fitq_engine/fitq_bf16.S");
        println!("cargo:rerun-if-changed=../kernels-sys/csrc/oxe_asm_macros.h");
        cc::Build::new()
            .file("src/fitq_engine/fitq_ordered.S")
            .file("csrc/fitq_panels.S")
            .compile("oxe_fitq_cpu");
    }
    let use_asm = (darwin || std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux"))
        && std::env::var("CARGO_CFG_TARGET_ENDIAN").as_deref() == Ok("little")
        && std::env::var("OXE_ASM_KERNELS").as_deref() != Ok("off");
    pf.opt_level(3)
        .define("NDEBUG", None)
        .define("_GNU_SOURCE", None)
        .warnings(false)
        .flag("-std=gnu11")
        .flag("-ffp-contract=off")
        .flag("-fno-fast-math")
        .include(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc"))
        .include(&v)
        .include(&g)
        .include(up.join("include"))
        .include(up.join("src"))
        .include(up.join("src/ggml-cpu"))
        .file(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc/pf_expert.c"))
        .file(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc/pf_expert_iq3.c"))
        .file(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc/pf_expert_iq3s.c"))
        .file(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc/pf_expert_iq4xs.c"))
        .file(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc/pf_expert_lut4.c"))
        .file(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc/pf_expert_down.c"))
        .file(PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc/pf_kernels.c"));
    let mut pf_m1 = pf.clone();
    if use_asm && !darwin {
        pf.define("PF_UNPACK_ASM", None).file("csrc/pf_unpack.S");
    }
    if darwin && use_asm {
        pf_m1
            .define("FG_WAVE4", None)
            .file("csrc/iq4xs_decode.S")
            .file("csrc/iq4xs_four.S")
            .file("csrc/oxe_lowrank_asm.S");
    }
    if use_asm {
        println!("cargo:rerun-if-changed=csrc/stq_rotate.S");
        cc::Build::new()
            .file("csrc/stq_rotate.S")
            .compile("oxe_qwen4_rotate");
        println!("cargo:rerun-if-changed=../kernels-sys/csrc/oxe_asm_macros.h");
        pf.define("QWEN4_LUT4_ASM", None)
            .define("FG_WAVE4", None)
            .file("csrc/iq4xs_eight.S")
            .file("csrc/pf_lut4.S")
            .file("csrc/wave11_prefill.S")
            .file("csrc/iq4xs_decode.S")
            .file("csrc/iq4xs_four.S")
            .file("csrc/oxe_lowrank_asm.S");
    } else {
        pf.define("NO_ASM_KERNELS", None);
    }
    if darwin {
        apple_cpu::variants("oxf_pf", &mut pf_m1, &mut pf, CPU_ARCH);
    } else {
        arm_flags::configure(&mut pf, CPU_ARCH, true);
        pf.compile("oxf_pf");
    }

    // The qwen4exp graph port, linked against the PRODUCTION ggml objects (tools/sync_ggml_prod.sh).
    // Compiled with the production ggml-cpu C++ flags; it does no float arithmetic of its own.
    let home = std::env::var("HOME").unwrap_or_default();
    let prod = std::env::var("OXF_GGML_PROD")
        .unwrap_or_else(|_| format!("{home}/.cache/local-ai/snapdragon-engine/ggml-prod"));
    let prod = PathBuf::from(prod);
    if !prod.join("lib/libggml-cpu.a").exists() {
        panic!(
            "{}: production ggml missing, run tools/sync_ggml_prod.sh",
            prod.display()
        );
    }
    let csrc = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("csrc");
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    if use_asm {
        println!("cargo:rerun-if-changed=csrc/stq_high.S.inc");
        println!("cargo:rerun-if-changed=csrc/oxe_qwen4_stq.S");
        println!("cargo:rerun-if-changed=csrc/oxe_qwen4_stq_rows.S");
        cc::Build::new()
            .file(csrc.join("oxe_qwen4_stq.S"))
            .file(csrc.join("oxe_qwen4_stq_rows.S"))
            .compile("oxe_qwen4_stq");
    }
    let all = graph_object(&prod, &csrc, use_asm, false);
    if darwin {
        let baseline = graph_object(&prod, &csrc, use_asm, true);
        apple_cpu::dispatch("oxf_flash_graph", vec![baseline], vec![all]);
    } else {
        let lib = out.join("liboxf_flash_graph.a");
        std::fs::remove_file(&lib).ok();
        let st = Command::new("ar")
            .arg("crs")
            .arg(&lib)
            .arg(&all)
            .status()
            .expect("ar");
        assert!(st.success(), "ar failed");
    }
    println!("cargo:rustc-link-search=native={}", out.display());
    println!("cargo:rustc-link-lib=static=oxf_flash_graph");
    if darwin {
        let omp_static = PathBuf::from("/opt/homebrew/opt/libomp/lib/libomp.a");
        assert!(omp_static.exists(), "Flash requires static libomp.a");
        println!("cargo:rustc-link-lib=static=omp");
        let shader = csrc.join("../../metal/src/gdn.metal");
        println!("cargo:rerun-if-changed={}", shader.display());
        let source = std::fs::read_to_string(shader).expect("read Metal recurrence");
        std::fs::write(out.join("gdn_source.h"), format!("R\"gdn({source})gdn\""))
            .expect("embed Metal recurrence");
        let matrix = csrc.join("../../kernels-sys/csrc/apple_matrix.metal");
        println!("cargo:rerun-if-changed={}", matrix.display());
        let panels = std::fs::read_to_string(matrix).expect("read Metal projections");
        let qsa = std::fs::read_to_string(csrc.join("qsa.metal")).expect("read Metal QSA");
        std::fs::write(out.join("qsa_source.h"), format!("R\"qsa({qsa})qsa\""))
            .expect("embed Metal QSA");
        let grouped =
            std::fs::read_to_string(csrc.join("grouped.metal")).expect("read Metal experts");
        std::fs::write(out.join("grouped_source.h"),
            format!("R\"moe(#include <metal_stdlib>\nusing namespace metal;\n#define RESIDENT_PANEL 1\n#define QWEN_GROUPED 1\n{panels}\n{grouped})moe\""))
            .expect("embed Metal experts");
        let chain = std::fs::read_to_string(csrc.join("chain.metal")).expect("read Metal chain");
        std::fs::write(out.join("chain_source.h"),
            format!("R\"metal(#include <metal_stdlib>\nusing namespace metal;\n#define RESIDENT_PANEL 1\n#define QWEN_GROUPED 1\n{panels}\n{grouped}\n{source}\n{qsa}\n{chain})metal\""))
            .expect("embed Metal chain");
        let planes = std::fs::read_to_string(csrc.join("planes.metal")).expect("read Metal planes");
        let step = std::fs::read_to_string(csrc.join("step.metal")).expect("read Metal step");
        let shader = format!("#include <metal_stdlib>\nusing namespace metal;\n#define RESIDENT_PANEL 1\n#define QWEN_GROUPED 1\n#define QWEN_STEP 1\n{panels}\n{grouped}\n{source}\n{qsa}\n{chain}\n{step}\n{planes}");
        std::fs::write(
            out.join("step_source.h"),
            format!("R\"metal({shader})metal\""),
        )
        .expect("embed Metal step");
        let mut metal = cc::Build::new();
        if precompile_step(&out, &shader) {
            metal.define("QWEN_EMBED_STEP", None);
        }
        metal
            .cpp(true)
            .flag("-std=c++17")
            .flag("-fobjc-arc")
            .include(&out)
            .include(prod.join("include"))
            .file(csrc.join("gdn_audit.mm"))
            .file(csrc.join("grouped.mm"))
            .file(csrc.join("chain.mm"))
            .define(
                "PROFILE_ENV",
                Some(format!("\"{}\"", "OXE_METAL_RESIDENT_PROFILE").as_str()),
            )
            .file(csrc.join("qsa.mm"))
            .compile("oxf_wy_audit");
        println!("cargo:rustc-link-lib=framework=Metal");
        println!("cargo:rustc-link-lib=framework=Foundation");
        println!("cargo:rustc-link-lib=framework=Accelerate");
        println!("cargo:rustc-link-lib=dylib=c++");
    } else {
        println!("cargo:rustc-link-lib=dylib=gomp");
        println!("cargo:rustc-link-lib=dylib=stdc++");
        // flash-m0 (timing prototype, dummy activations) still links kernels-sys's vendored repack
        // kernels, which production's libggml-cpu.a also defines; its numerics are not checked, so it
        // may take either copy. The exactness binaries never reference kernels-sys.
        println!("cargo:rustc-link-arg-bin=flash-m0=-Wl,--allow-multiple-definition");
    }
    println!("cargo:rerun-if-changed={}", csrc.display());
    println!("cargo:rerun-if-changed={}", prod.join("MANIFEST").display());
    println!("cargo:rerun-if-changed={}", prod.join("lib").display());
    println!("cargo:rerun-if-env-changed=OXF_GGML_PROD");
    let manifest = std::fs::read_to_string(prod.join("MANIFEST")).unwrap_or_default();
    let cpu_sha = manifest
        .lines()
        .find(|l| l.ends_with("lib/libggml-cpu.a"))
        .and_then(|l| l.split_whitespace().next())
        .unwrap_or("unknown");
    println!("cargo:rustc-env=OXF_GGML_PROD_CPU_SHA={cpu_sha}");
    println!("cargo:rerun-if-changed={}", v.display());
    println!("cargo:rustc-env=OXF_KERNEL_CFLAGS=-O3 -DNDEBUG -std=gnu11 {actual}");
}

// Keep source compilation available without the optional Metal toolchain.
fn precompile_step(out: &std::path::Path, source: &str) -> bool {
    use std::fmt::Write;
    std::fs::write(out.join("step.metal"), source).expect("stage Metal step");
    let status = Command::new("xcrun")
        .current_dir(out)
        .args([
            "metal",
            "-std=metal3.2",
            "-mmacosx-version-min=15.0",
            "-fmetal-math-mode=safe",
            "-fmetal-math-fp32-functions=precise",
            "-fmodules-cache-path=metal-modules",
            "-DQWEN_STEP_TILES=1",
            "step.metal",
            "-o",
            "step.metallib",
        ])
        .output();
    if !status.is_ok_and(|o| o.status.success()) {
        return false;
    }
    let bytes = std::fs::read(out.join("step.metallib")).expect("read compiled Metal step");
    let mut data = String::new();
    for line in bytes.chunks(64) {
        data.push('"');
        for byte in line {
            write!(data, "\\x{byte:02x}").unwrap();
        }
        data.push_str("\"\n");
    }
    std::fs::write(out.join("step_binary.h"), data).unwrap();
    true
}

/// Record the engine commit (plus "-dirty") in the M0 report; runs on every target, so a
/// non-aarch64 build keeps the `ENGINE_COMMIT` constant defined.
fn record_git_commit() {
    let rev = Command::new("git")
        .args(["rev-parse", "--short=12", "HEAD"])
        .output()
        .ok()
        .filter(|o| o.status.success());
    let dirty = Command::new("git")
        .args(["status", "--porcelain", "--untracked-files=no"])
        .output()
        .ok()
        .map(|o| !o.stdout.is_empty())
        .unwrap_or(false);
    let mut s = rev
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .unwrap_or_else(|| "unknown".into());
    if dirty {
        s.push_str("-dirty");
    }
    println!("cargo:rustc-env=OXE_GIT_COMMIT={s}");
    for item in ["HEAD", "index"] {
        if let Ok(path) = Command::new("git")
            .args(["rev-parse", "--git-path", item])
            .output()
        {
            if path.status.success() {
                println!(
                    "cargo:rerun-if-changed={}",
                    String::from_utf8_lossy(&path.stdout).trim()
                );
            }
        }
    }
}

fn graph_object(
    prod: &std::path::Path,
    csrc: &std::path::Path,
    use_asm: bool,
    m1: bool,
) -> PathBuf {
    let darwin = apple_cpu::darwin();
    let arch = if m1 { apple_cpu::M1 } else { CPU_ARCH };
    let libs = prod.join(if m1 { "lib/m1" } else { "lib" });
    let out = PathBuf::from(std::env::var("OUT_DIR").unwrap());
    let out = if m1 { out.join("m1") } else { out };
    std::fs::create_dir_all(&out).unwrap();
    let mut graph_cc = cc::Build::new();
    graph_cc.out_dir(&out);
    graph_cc.define(
        "QWEN_METAL_ENV",
        Some(format!("\"{}\"", "OXE_METAL_QWEN_PREFILL").as_str()),
    );
    graph_cc.define(
        "WY_AUDIT_ENV",
        Some(format!("\"{}\"", "OXE_METAL_WY_AUDIT").as_str()),
    );
    if cfg!(feature = "hyperdrive") {
        graph_cc.define("FG_HYPERDRIVE", None);
    }
    if use_asm {
        if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("linux") {
            graph_cc
                .define("FG_MTP_SCREEN_ASM", None)
                .file(csrc.join("mtp_screen_asm.S"))
                .define("FG_Q2_0_ASM", None)
                .file(csrc.join("oxe_q2_0.S"));
        }
        let wave6 = csrc.join("../../kernels-sys/csrc/oxe_wave6_qwen.S");
        println!("cargo:rerun-if-changed={}", wave6.display());
        graph_cc.define("FG_WAVE6", None).file(wave6);
        println!("cargo:rustc-cfg=qsa_asm");
        graph_cc
            .define("FG_WAVE8", None)
            .file(csrc.join("mtp_q45.S"))
            .file(csrc.join("wave11_prefill.S"))
            .file(csrc.join("wave8.S"))
            .file(csrc.join("wave9.S"))
            .file(csrc.join("mtp_q6.S"))
            .file(csrc.join("hc_post.S"))
            .file(csrc.join("qsa_decode.S"))
            .file(csrc.join("mtp_raw.S"))
            .define("FG_WAVE3", None)
            .define("FG_WAVE4", None)
            .file(csrc.join("oxe_gdn_qsa_asm.S"));
    } else {
        graph_cc.define("PF_ATTN_INTRINSICS", None);
    }
    if darwin {
        let omp = PathBuf::from("/opt/homebrew/opt/libomp");
        graph_cc
            .flag(arch)
            .flag("-Xpreprocessor")
            .flag("-fopenmp")
            .include(omp.join("include"));
        println!(
            "cargo:rustc-link-search=native={}",
            omp.join("lib").display()
        );
    } else {
        // The graph passes through ld -r and objcopy before Rust sees it.
        graph_cc.cpp(true).flag("-fopenmp");
        arm_flags::configure(&mut graph_cc, CPU_ARCH, false);
    }
    let objs = graph_cc
        .cpp(true)
        .opt_level(3)
        .define("NDEBUG", None)
        .warnings(false)
        .flag("-std=c++17")
        .include(prod.join("include"))
        .include(csrc)
        .file(csrc.join("flash_graph.cpp"))
        .file(csrc.join("flash_dense.cpp"))
        .file(csrc.join("pf_attn.cpp"))
        .file(csrc.join("pf_phase.cpp"))
        .compile_intermediates();
    // prefill tiles (WORKSTREAM PREFILL): C, FMA contraction OFF (the fold order is the contract, see pf_kernels.c)
    let mut tiles = cc::Build::new();
    tiles.out_dir(&out);
    if m1 {
        tiles.flag("-include").flag("../apple-cpu/dotprod.h");
    }
    if use_asm && !darwin {
        tiles
            .define("PF_DENSE_ASM", None)
            .file(csrc.join("pf_dense_asm.S"));
    }
    arm_flags::configure(&mut tiles, arch, false);
    let pf_objs = tiles
        .opt_level(3)
        .define("NDEBUG", None)
        .warnings(true)
        .flag("-std=gnu11")
        .flag("-ffp-contract=off")
        .flag("-fno-fast-math")
        .include(csrc)
        .file(csrc.join("pf_kernels.c"))
        .compile_intermediates();
    // One relocatable object = the graph port + the production ggml members it needs, with every
    // symbol but the fg_* C API made local. Production ggml is then invisible to the rest of the
    // link (kernels-sys vendors other copies of some ggml kernels for the oxe engine; no clash,
    // no symbol interposition either way). The code is unchanged: same objects, same machine code.

    let all = out.join("fg_prod_all.o");
    let mut ld = Command::new("ld");
    ld.arg("-r").arg("-o").arg(&all);
    if !darwin {
        ld.arg("--wrap=GOMP_barrier");
    }
    // ld -r otherwise accepts missing assembly definitions. Check before
    // localization, independently of which server features consume the graph.
    let required = [
        "pf_wave11_v4",
        "fg_mtp_q45",
        "fg_w8_qk",
        "fg_w8_pv",
        "fg_mtp_raw",
        "fg_w8_gdn",
        "fg_w9_qk2",
        "fg_w9_combine",
        "fg_mtp_q6",
        "fg_hc_tap4",
        "fg_hc_ffn4",
        "fg_qsa_decode_f32",
    ];
    if use_asm && !darwin {
        for symbol in required.into_iter().chain([
            "fg_mtp_screen4",
            "pf_dense_q6",
            "pf_dense_q8",
            "pf_dense_q8_fma",
        ]) {
            ld.arg(format!("--require-defined={symbol}"));
        }
    }
    for o in objs.iter().chain(pf_objs.iter()) {
        ld.arg(o);
    }
    if darwin {
        ld.arg(libs.join("libggml-cpu.a"))
            .arg(libs.join("libggml-base.a"));
        assert!(
            ld.status().expect("ld -r").success(),
            "Mach-O graph link failed"
        );
        let symbols = Command::new("nm")
            .args(["-gjU"])
            .arg(&all)
            .output()
            .expect("nm");
        assert!(symbols.status.success());
        let exports = out.join("exports");
        let names = String::from_utf8(symbols.stdout).unwrap();
        if use_asm {
            for symbol in required {
                assert!(
                    names
                        .lines()
                        .any(|name| name.strip_prefix('_') == Some(symbol)),
                    "missing {symbol}"
                );
            }
        }
        std::fs::write(
            &exports,
            names
                .lines()
                .filter(|s| s.starts_with("_fg_"))
                .collect::<Vec<_>>()
                .join("\n")
                + "\n",
        )
        .unwrap();
        assert!(Command::new("nmedit")
            .arg("-s")
            .arg(exports)
            .arg(&all)
            .status()
            .expect("nmedit")
            .success());
    } else {
        ld.arg("--start-group")
            .arg(libs.join("libggml-cpu.a"))
            .arg(libs.join("libggml-base.a"))
            .arg("--end-group");
        let st = ld.status().expect("ld -r");
        assert!(st.success(), "ld -r failed");
        let st = Command::new("objcopy")
            .arg("-w")
            .arg("--keep-global-symbol=fg_*")
            .arg(&all)
            .status()
            .expect("objcopy");
        assert!(st.success(), "objcopy failed");
    }
    all
}
