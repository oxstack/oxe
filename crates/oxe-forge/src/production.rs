//! Specialize the pinned NEON reduction itself. Keep the same compiler
//! and contraction settings as the reference translation unit.
use std::{fmt::Write, fs, path::Path, process::Command};

pub fn emit(root: &Path, out: &Path, mut compiler: Command, apple: bool, macho: bool) {
    let vendor = root.join("vendor/ggml-subset");
    let src = fs::read_to_string(vendor.join("generated/repack_subset.cpp")).unwrap();
    let dense = fs::read_to_string(root.join("crates/kernels-sys/csrc/oxe_wave6_dense.S")).unwrap();
    let mut cpp = src.split_once("// ---- fn ggml_gemv").unwrap().0.to_owned();
    cpp.push_str(
        &src[src.find("static inline void decode_q_Kx8").unwrap()
            ..src.find("// ---- fn ggml_gemv_q4_K_8x8_q8_K  ").unwrap()],
    );
    let mut asm = String::from(".text\n");
    let (l1, l2) = if apple { (256, 1024) } else { (512, 2048) };
    for k in [
        512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 8192, 10240, 10752, 12288, 14336,
    ] {
        for (fmt, name, block, ptr) in [
            ("q4", "q4_K_8x8_q8_K", 256, "(q4_ptr+b)"),
            ("q6", "q6_K_8x8_q8_K", 256, "(q6_ptr+b)"),
            ("q8", "q8_0_4x8_q8_0", 32, "b_ptr"),
        ] {
            let start = src.find(&format!("void ggml_gemv_{name}(")).unwrap();
            let body = src[start..]
                .split_once("\n}")
                .unwrap()
                .0
                .split_once("int                        nc) {")
                .unwrap()
                .1;
            let (pre, rest) = body
                .split_once("        for (int b = 0; b < nb; b++) {")
                .unwrap();
            let (step, post) = rest.split_once("\n        }").unwrap();
            assert!(post.starts_with("  // for b") || post.starts_with("\n        vst1"));
            let post = post.split_once("    ggml_gemv_").unwrap().0;
            // Pair rows in the same panel loop. Each accumulator has its own
            // dependency chain and the compiler can reuse the weight loads.
            for pair in [false, true] {
                let extra = if pair {
                    ",float *s2,const void *vy2"
                } else {
                    ""
                };
                let suffix = if pair { "_pair" } else { "" };
                writeln!(cpp,r#"extern "C" void forge_{fmt}{suffix}_{k}(float *s,const void *vx,const void *vy,int nc{extra}) {{ constexpr int n={k}; {pre}"#).unwrap();
                let second = if !pair {
                    String::new()
                } else if fmt == "q8" {
                    cpp.push_str("const block_q8_0 *act2=(const block_q8_0*)vy2; float32x4_t sum2=vdupq_n_f32(0);");
                    step.replace("a_ptr", "act2")
                        .replace("acc", "sum2")
                        .replace("b_ptr++;", "")
                } else {
                    cpp.push_str(
                        "const block_q8_K *q8_2=(const block_q8_K*)vy2; float32x4_t sum2[2]={};",
                    );
                    step.replace("q8_ptr", "q8_2").replace("acc_f32", "sum2")
                };

                writeln!(
                    cpp,
                    "\n#pragma GCC unroll 4\nfor(int b=0;b<{};++b) {{",
                    k / block
                )
                .unwrap();
                {
                    writeln!(
                        cpp,
                        r#"{{
 asm volatile("prfm pldl1keep,[%0,#{l1}]\n\tprfm pldl2keep,[%0,#{l2}]" :: "r"({ptr}));
 {{{second}}}
 {{{step}}}
 }}"#
                    )
                    .unwrap();
                }
                cpp.push('}');
                if pair {
                    cpp.push_str(if fmt == "q8" {
                        "vst1q_f32(s2+c,sum2);"
                    } else {
                        "vst1q_f32(s2+x*8,sum2[0]);vst1q_f32(s2+x*8+4,sum2[1]);"
                    });
                }
                writeln!(cpp, "{post}\n}}").unwrap();
            }
        }
        let prefix = if macho { "_" } else { "" };
        let mut specialized = dense
            .replace(
                "    mov x6,x3\n2:",
                &format!(
                    "    .rept {}\n    prfm pldl1keep,[x0,#{l1}]\n    prfm pldl2keep,[x0,#{l2}]",
                    k / 256
                ),
            )
            .replace("    subs x6,x6,#1", "")
            .replace("    b.ne 2b", "    .endr")
            .replace("    prfm pldl1strm,[x0,#1024]\n", "");
        assert_eq!(specialized.matches(".rept").count(), 2);
        for q in [4, 6] {
            let sym = format!("{prefix}forge_dense{q}_{k}");
            let entry_hdr = if macho {
                format!(".p2align 5\n.globl {sym}\n{sym}:")
            } else {
                format!(".p2align 5\n.globl {sym}\n.type {sym},%function\n{sym}:")
            };
            let finish_ftr = if macho {
                "ret".to_owned()
            } else {
                format!("ret\n.size {sym},.-{sym}")
            };
            specialized = specialized
                .replace(&format!("entry oxe_w6_dense{q}"), &entry_hdr)
                .replace(&format!("finish oxe_w6_dense{q}"), &finish_ftr);
        }
        asm.push_str(&specialized);
    }
    // Wave 7 v2 panels use four output columns and up to four
    // independent activation rows per SDOT tile. Larger M uses two tiles.
    let wide = fs::read_to_string(root.join("crates/kernels-sys/csrc/oxe_wave7.S")).unwrap();
    let definitions = wide
        .split_once("w7_kernel oxe_w7_q4_m2_dot")
        .unwrap()
        .0
        .replace("#include \"oxe_asm_macros.h\"", "")
        .replace("w7_kernel name,q,m,mm", "w7_kernel name,q,m,mm,blocks")
        .replace(
            "entry \\name",
            if macho {
                ".p2align 5\n.globl \\name\n\\name:"
            } else {
                ".p2align 5\n.globl \\name\n.type \\name,%function\n\\name:"
            },
        )
        .replace(
            "finish \\name",
            if macho {
                "ret"
            } else {
                "ret\n.size \\name,.-\\name"
            },
        )
        .replace(
            "    mov x7,x3\n2:",
            &format!("    .rept \\blocks\n    prfm pldl2keep,[x0,#{l2}]"),
        )
        .replace("    subs x7,x7,#1\n    b.ne 2b", "    .endr")
        .replace(
            "prfm pldl1strm,[x0,#1024]",
            &format!("prfm pldl1keep,[x0,#{l1}]"),
        );
    assert!(definitions.contains(".rept \\blocks") && !definitions.contains("b.ne 2b"));
    asm.push_str(&definitions);
    let prefix = if macho { "_" } else { "" };
    for k in [
        512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 8192, 10240, 10752, 12288, 14336,
    ] {
        for q in [4, 6] {
            for m in 1..=4 {
                writeln!(
                    asm,
                    "w7_kernel {prefix}forge_v2_q{q}_{k}_m{m},{q},{m},0,{}",
                    k / 256
                )
                .unwrap();
            }
        }
    }
    if !macho {
        asm.push_str(".section .note.GNU-stack,\"\",%progbits\n");
    }
    if !apple {
        cpp = cpp.replace("pldl1keep", "pldl1strm");
        asm = asm.replace("pldl1keep", "pldl1strm");
        // LDNP has no post-index form. Advance the weight pointer explicitly.
        asm = asm
            .lines()
            .map(|line| {
                if line.contains("ldp q") && line.contains("[x0") {
                    line.replace("ldp q", "ldnp q")
                        .replace("[x0],#32", "[x0]\n    add x0,x0,#32")
                } else {
                    line.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
    }
    let input = out.join("forge.cpp");
    fs::write(&input, cpp).unwrap();
    fs::write(out.join("dense.S"), asm).unwrap();
    let path = out.join("forge.S");
    assert!(compiler
        .args(["-S", "-O3", "-std=gnu++17", "-DNDEBUG", "-g0", "-I"])
        .arg(&vendor)
        .arg("-I")
        .arg(vendor.join("generated"))
        .arg(input)
        .arg("-o")
        .arg(&path)
        .status()
        .unwrap()
        .success());
    let code = fs::read_to_string(&path).unwrap();
    if !apple {
        // Only non-writeback register-based SIMD pairs have an equivalent LDNP.
        // Preserve stack reloads, scalar pairs and all address updates.
        let mut scheduled = String::with_capacity(code.len());
        for line in code.lines() {
            let mut fields = line.split_whitespace();
            if fields.next() == Some("ldp")
                && fields.next().is_some_and(|v| v.starts_with('q'))
                && line.contains("[x")
                && line.trim_end().ends_with(']')
            {
                writeln!(scheduled, "{}", line.replacen("ldp", "ldnp", 1)).unwrap();
            } else {
                writeln!(scheduled, "{line}").unwrap();
            }
        }
        fs::write(path, scheduled).unwrap();
    }
    assert!(code.contains("sdot") && code.contains("pldl2keep"));
}

/// Preserve the interleaved four-row activation layout and the exact I8MM
/// reduction order. The caller supplies the same ISA flags as repack_subset.
pub fn emit_gemm(root: &Path, out: &Path, mut compiler: Command) {
    let vendor = root.join("vendor/ggml-subset");
    let src = fs::read_to_string(vendor.join("generated/repack_subset.cpp")).unwrap();
    let mut cpp = src.split_once("// ---- fn ggml_gemv").unwrap().0.to_owned();
    cpp.push_str(
        &src[src.find("static inline void decode_q_Kx8").unwrap()
            ..src.find("// ---- fn ggml_gemv_q4_K_8x8_q8_K  ").unwrap()],
    );
    cpp.push_str("\n#if defined(__APPLE__) && !defined(__ARM_FEATURE_MATMUL_INT8)\n#include \"dotprod.h\"\n#define __ARM_FEATURE_MATMUL_INT8 1\n#endif\n");
    for (q, name) in [
        (4, "q4_K_8x8_q8_K"),
        (6, "q6_K_8x8_q8_K"),
        (8, "q8_0_4x8_q8_0"),
    ] {
        let body = src
            .split_once(&format!("void ggml_gemm_{name}("))
            .unwrap()
            .1
            .split_once("\n}")
            .unwrap()
            .0;
        let body = body
            .split_once("int                        nc) {")
            .unwrap()
            .1
            .split_once(&format!("ggml_gemm_{name}_generic("))
            .unwrap()
            .0;
        for k in [
            512, 1024, 1536, 2048, 2560, 3072, 3584, 4096, 5120, 6144, 8192, 10240, 10752, 12288,
            14336,
        ] {
            writeln!(cpp,r#"extern "C" void forge_mm{q}_{k}(float * __restrict s,size_t bs,const void * __restrict vx,const void * __restrict vy,int nr,int nc) {{ constexpr int n={k}; {body} }}"#).unwrap();
        }
    }
    let input = out.join("forge_mm.cpp");
    fs::write(&input, cpp).unwrap();
    let path = out.join("forge_mm.S");
    assert!(compiler
        .args(["-S", "-O3", "-std=gnu++17", "-DNDEBUG", "-g0", "-I"])
        .arg(&vendor)
        .arg("-I")
        .arg(root.join("crates/apple-cpu"))
        .arg("-I")
        .arg(vendor.join("generated"))
        .arg(input)
        .arg("-o")
        .arg(&path)
        .status()
        .unwrap()
        .success());
    let code = fs::read_to_string(path).unwrap();
    assert!(code.contains("smmla") || code.contains("sdot"));
}
