fn main() {
    if cfg!(feature = "image") {
        let metal = std::env::var("TARGET").as_deref() == Ok("aarch64-apple-darwin");
        if metal {
            println!("cargo:rerun-if-env-changed=PATH");
            cc::Build::new()
                .cpp(true)
                .flag("-std=c++17")
                .flag("-fobjc-arc")
                .file("src/image_metal.mm")
                .compile("oxe_image_metal");
            println!("cargo:rerun-if-changed=src/image_metal.mm");
            println!("cargo:rerun-if-changed=src/klein.h");
            println!("cargo:rustc-link-lib=framework=Metal");
            println!("cargo:rustc-link-lib=framework=Foundation");
        }
        // A Metal build needs no Vulkan SDK. Once the optional compiler is
        // known to be absent, emit the empty include_bytes! inputs directly.
        // Keep diagnostics for failed compilations and other launch errors.
        let mut metal_only = false;
        for (src, name, flag) in [
            ("src/llm.comp", "llm.spv", "-DSCALAR"),
            ("src/llm.comp", "llm_coop.spv", "-DCOOP"),
            ("src/te.comp", "te.spv", "-DTE"),
            ("src/image_attn.comp", "vae_attn.spv", "-DVAE"),
            ("src/image_attn.comp", "image_attn.spv", "-DFULL"),
            ("src/image_attn.comp", "image_attn_half.spv", "-DHALF"),
            ("src/image_conv.comp", "conv.spv", "-DCONV"),
            ("src/image_conv_tiled.comp", "conv_tiled.spv", "-DTILED"),
            ("src/image_gemm.comp", "tile.spv", "-DTILE"),
            ("src/image_gemm.comp", "coop.spv", "-DCOOP"),
            ("src/image_gemm.comp", "qcoop.spv", "-DQCOOP"),
            ("src/image_gemm.comp", "qtile.spv", "-DQUANT"),
        ] {
            println!("cargo:rerun-if-changed={src}");
            let out = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join(name);
            if !metal_only {
                match std::process::Command::new("glslangValidator")
                    .args(["-V", "--target-env", "vulkan1.2", "-Os", flag, src, "-o"])
                    .arg(&out)
                    .status()
                {
                    Ok(status) if status.success() => continue,
                    Err(e) if metal && e.kind() == std::io::ErrorKind::NotFound => {
                        metal_only = true;
                    }
                    _ => println!("cargo:warning=Image Vulkan {name} unavailable, using fallback"),
                }
            }
            std::fs::write(out, []).unwrap();
        }
    }
    if cfg!(feature = "suffix") {
        compile("../triple/src/suffix.comp", "suffix.spv");
    }
    if cfg!(feature = "hyperdrive") {
        fitq_shaders();
        compile("src/mixed.comp", "mixed.spv");
        compile("src/dense.comp", "dense.spv");
    }
}
fn compile(src: &str, name: &str) {
    println!("cargo:rerun-if-changed={src}");
    let spv = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join(name);
    // SPIR-V 1.5 emits literal LocalSize without requiring maintenance4.
    let status = std::process::Command::new("glslangValidator")
        .args([
            "-V",
            "--target-env",
            "vulkan1.3",
            "--target-env",
            "spirv1.5",
            "-Os",
            src,
            "-o",
        ])
        .arg(spv)
        .status()
        .expect("install glslang to build Adreno shaders");
    assert!(status.success(), "failed to compile {src}");
}

fn fitq_shaders() {
    use std::process::Command;
    println!("cargo:rerun-if-changed=src/fitq2.comp");
    println!("cargo:rerun-if-changed=src/fitq2_inv_argmax.comp");
    let output =
        std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap()).join("fitq2_inv_argmax.spv");
    assert!(Command::new("glslangValidator")
        .args([
            "-V",
            "--target-env",
            "vulkan1.3",
            "--target-env",
            "spirv1.5",
            "-Os",
            "--spirv-val",
            "src/fitq2_inv_argmax.comp",
            "-o"
        ])
        .arg(output)
        .status()
        .expect("install glslang")
        .success());
    for (id, b, f, q, c) in [
        ("t1p5", 6, 0, 0, 32347),
        ("fq2", 8, 0, 3, 45),
        ("fq2p5", 10, 0, 3, 45),
        ("fq3", 8, 1, 2, 38),
        ("fq3p5", 6, 2, 2, 42),
        ("fq4", 8, 2, 3, 57),
        ("fq6", 8, 4, 4, 240),
    ] {
        for (suffix, rows) in [
            ("", 4),
            ("_gemv", 1),
            ("_six", 6),
            ("_eight", 8),
            ("_nine", 9),
            ("_twelve", 12),
            ("_sixteen", 16),
            ("_head13", 13),
            ("_head14", 14),
            ("_head15", 15),
            ("_head16", 16),
            ("_m2", 4),
            ("_m2_six", 6),
            ("_m2_eight", 8),
            ("_m2_nine", 9),
            ("_m2_twelve", 12),
            ("_m2_sixteen", 16),
            ("_coop", 8),
        ] {
            let head = suffix.starts_with("_head");
            let m2 = suffix.starts_with("_m2");
            let coop = suffix == "_coop";
            let packed = matches!(id, "fq3" | "fq3p5" | "fq4" | "fq6");
            if (head && id != "fq6")
                || (coop && !packed)
                || (m2 && id != "fq3p5" && !(packed && matches!(rows, 4 | 8)))
            {
                continue;
            }
            let path = std::path::PathBuf::from(std::env::var_os("OUT_DIR").unwrap())
                .join(format!("{id}{suffix}.spv"));
            // Use glslang's integrated SPIRV-Tools on headless builders too.
            let mut compiler = Command::new("glslangValidator");
            if coop {
                compiler.arg("-DCOOP");
            }
            let result = compiler
                .args([
                    "-V",
                    "--target-env",
                    "vulkan1.3",
                    "--target-env",
                    "spirv1.5",
                    "-Os",
                    "--spirv-val",
                    "--spirv-dis",
                    &format!("-DB={b}"),
                    &format!("-DF={f}"),
                    &format!("-DQ={q}"),
                    &format!("-DCENTER2={c}"),
                    &format!("-DROWS={rows}"),
                    &format!("-DM2={}", u8::from(m2)),
                    &format!("-DHEAD={}", u8::from(head)),
                    "src/fitq2.comp",
                    "-o",
                ])
                .arg(&path)
                .output()
                .expect("install glslang with SPIRV-Tools to build FITQ");
            let dis = String::from_utf8_lossy(&result.stdout);
            let err = String::from_utf8_lossy(&result.stderr);
            // Older Adreno builders may have integer dot but no KHR matrix frontend.
            if coop
                && (err.contains("extension not supported")
                    || dis.contains("extension not supported"))
            {
                println!("cargo:warning={id} cooperative matrices unavailable with this glslang");
                std::fs::write(path, []).unwrap();
                continue;
            }
            assert!(
                result.status.success()
                    && (if coop {
                        dis.contains("OpCooperativeMatrixMulAddKHR ")
                            && dis.contains("NoContraction")
                    } else if m2 {
                        dis.contains("OpDot ")
                    } else {
                        dis.lines().any(|l| {
                            l.contains("OpSUDot ") && l.contains("PackedVectorFormat4x8Bit")
                        })
                    }),
                "{id}{suffix} unexpected projection instructions: {err}\n{dis}"
            );
        }
    }
}
