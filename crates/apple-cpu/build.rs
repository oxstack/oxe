// Shared by the three native build scripts. Mach-O lacks ELF ifunc. Keep
// intra-variant calls direct and put a tail branch only at the C ABI boundary.
use std::{collections::BTreeSet, env, fs, path::PathBuf, process::Command};

pub const M1: &str = "-mcpu=apple-m1";

pub fn darwin() -> bool {
    env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("macos")
}

pub fn baseline(b: &mut cc::Build) -> &mut cc::Build {
    b.flag(M1).flag("-include").flag("../apple-cpu/dotprod.h")
}

#[allow(dead_code)]
pub fn compile(name: &str, build: &mut cc::Build, arch: &str) {
    if !darwin() {
        build.flag(arch).compile(name);
        return;
    }
    variants(name, &mut build.clone(), build, arch);
}

pub fn variants(name: &str, m1: &mut cc::Build, build: &mut cc::Build, arch: &str) {
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap()).join(name);
    fs::create_dir_all(&out).unwrap();
    let base = baseline(m1.out_dir(out).define("NO_ASM_KERNELS", None)).compile_intermediates();
    let fast = build.flag(arch).compile_intermediates();
    dispatch(name, base, fast);
}

fn symbols(objects: &[PathBuf]) -> BTreeSet<String> {
    let nm = Command::new("nm")
        .arg("-gU")
        .args(objects)
        .output()
        .unwrap();
    assert!(
        nm.status.success(),
        "nm failed: {}",
        String::from_utf8_lossy(&nm.stderr)
    );
    String::from_utf8(nm.stdout)
        .unwrap()
        .lines()
        .filter_map(|line| {
            line.split_once(" T ")
                .map(|(_, name)| name.trim().to_owned())
        })
        .filter(|s| s.starts_with('_') && !s.starts_with("__Z"))
        .collect()
}

pub fn dispatch(name: &str, base: Vec<PathBuf>, fast: Vec<PathBuf>) {
    println!("cargo:rerun-if-changed=../apple-cpu");
    let out = PathBuf::from(env::var_os("OUT_DIR").unwrap());
    let libdir = Command::new(env::var_os("RUSTC").unwrap())
        .args(["--print", "target-libdir"])
        .output()
        .unwrap();
    assert!(libdir.status.success());
    let libdir = PathBuf::from(String::from_utf8(libdir.stdout).unwrap().trim());
    let objcopy = libdir.parent().unwrap().join("bin/rust-objcopy");
    let mut members = Vec::new();
    let names = symbols(&base);
    let accelerated = symbols(&fast);
    let common: Vec<_> = names.intersection(&accelerated).collect();
    assert!(!common.is_empty(), "no common entry points for {name}");
    // Rename definitions AND references together, including calls between
    // objects. Never expose a fast-only helper under a public entry name.
    for (tag, objects, symbols) in [("m1", &base, &names), ("v86", &fast, &accelerated)] {
        let map = out.join(format!("{name}_{tag}.map"));
        let mut mapping = String::new();
        for s in symbols {
            // FP16 Wave 11 is also called by the separate attention archive.
            if s != "_oxe_wave11_pg" && (tag == "v86" || accelerated.contains(s)) {
                mapping.push_str(&format!("{s} _{name}_{tag}{s}\n"));
            }
        }
        fs::write(&map, mapping).unwrap();
        for (i, obj) in objects.iter().enumerate() {
            let member = out.join(format!("{name}_{tag}_{i}.o"));
            assert!(Command::new(&objcopy)
                .arg("--redefine-syms")
                .arg(&map)
                .arg(obj)
                .arg(&member)
                .status()
                .expect("rust-objcopy")
                .success());
            members.push(member);
        }
    }
    let asm = out.join(format!("{name}_dispatch.S"));
    let mut src = format!(".text\n.private_extern _{name}_v86\n");
    for s in common {
        // x16 is the AAPCS64 linker scratch register. No argument, stack
        // or return-address changes, including for indirect struct returns.
        src.push_str(&format!(".p2align 2\n.globl {s}\n{s}:\n adrp x16, _{name}_v86@PAGE\n ldrb w16, [x16, _{name}_v86@PAGEOFF]\n cbz w16, 1f\n b _{name}_v86{s}\n1: b _{name}_m1{s}\n"));
    }
    fs::write(&asm, src).unwrap();
    let flag = format!("{name}_v86");
    cc::Build::new()
        .flag(M1)
        .define("CPU_FLAG", flag.as_str())
        .file("../apple-cpu/features.c")
        .file(asm)
        .objects(members)
        .compile(name);
}
