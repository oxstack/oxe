use oxe_forge::*;
use std::{fs, process::Command};
fn spec(target: SiliconTarget, quant: QuantFmt, m: u32) -> KernelSpec {
    KernelSpec {
        target,
        quant,
        m,
        k: 256,
        n: 6,
        has_bias: m.is_multiple_of(2),
        fused_epilogue: m.is_multiple_of(3),
        activation_stationary: true,
    }
}

#[test]
fn metal_tails() {
    for m in 1..=16 {
        for fmt in [QuantFmt::Q4K, QuantFmt::Q6K, QuantFmt::Q8_0, QuantFmt::BF16] {
            let mut s = spec(SiliconTarget::AppleM4ProMetal, fmt, m);
            s.k = 259;
            s.n = if m % 2 == 0 { 19 } else { 5 };
            let (src, p) = emit_metal(s).unwrap();
            p.reduction.verify(s).unwrap();
            assert_eq!(p.reduction.groups, 33);
            for term in [
                "simdgroup_half8x8",
                "simdgroup_float8x8",
                "g<33",
                "threadgroup_barrier",
                "row<M && t<K",
                "col<N && t<K",
                "simdgroup_multiply_accumulate",
                "i/C<M && col<N",
            ] {
                assert!(src.contains(term))
            }
            assert!(p.mr >= m && p.registers <= 128);
        }
    }
}

// Independent scalar evaluation and packing of both operand panels.
fn panels(s: KernelSpec) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut a = vec![];
    let mut w = vec![];
    let mut y = vec![];
    let mut bias = vec![];
    let q4 = s.quant == QuantFmt::Q4K;
    let x = |r: u32, g: u32, i: u32| ((r * 71 + g * 193 + i * 13 + 128) as i8) as i32;
    let b = |c: u32, g: u32, i: u32| {
        let z = c * 29 + g * 73 + i * 7 + i * i;
        if q4 {
            ((z + i / 11) % 16) as i32
        } else {
            z as i8 as i32
        }
    };
    let dx = |r: u32, g: u32| (r + g + 1) as f32 * 0.013;
    let dw = |c: u32, g: u32| (c + g + 3) as f32 * 0.017;
    let min = |c: u32, g: u32| (c + 2 * g + 1) as f32 * 0.19;
    let groups = s.k / 32;
    for g in 0..groups {
        for r in 0..s.m {
            let mut sum = 0;
            for i in 0..32 {
                sum += x(r, g, i);
                a.push(x(r, g, i) as u8)
            }
            a.extend(dx(r, g).to_le_bytes());
            a.extend((sum as f32).to_le_bytes())
        }
    }
    for pair in (0..s.n).step_by(2) {
        for g in 0..groups {
            for c in pair..pair + 2 {
                if q4 {
                    for i in 0..16 {
                        w.push((b(c, g, i) + 16 * b(c, g, i + 16)) as u8)
                    }
                } else {
                    for i in 0..32 {
                        w.push(b(c, g, i) as u8)
                    }
                }
            }
            for c in pair..pair + 2 {
                w.extend(dw(c, g).to_le_bytes())
            }
            for c in pair..pair + 2 {
                if s.quant == QuantFmt::Q6K {
                    w.extend([2, 0, 253, 255]);
                } else {
                    w.extend(min(c, g).to_le_bytes())
                }
            }
        }
    }
    for r in 0..s.m {
        for c in 0..s.n {
            let mut result = 0f32;
            for g in 0..groups {
                let dot: i32 = (0..32)
                    .map(|i| {
                        x(r, g, i)
                            * b(c, g, i)
                            * if s.quant != QuantFmt::Q6K {
                                1
                            } else if i < 16 {
                                2
                            } else {
                                -3
                            }
                    })
                    .sum();
                let sum: i32 = (0..32).map(|i| x(r, g, i)).sum();
                let mut z = dot as f32 * dw(c, g);
                if q4 {
                    z -= sum as f32 * min(c, g)
                }
                result += z * dx(r, g);
            }
            let offset = c as f32 - 2.75;
            if r == 0 {
                bias.extend(offset.to_le_bytes())
            }
            if s.has_bias {
                result += offset
            }
            if s.fused_epilogue {
                result = result.max(0.)
            }
            y.extend(result.to_le_bytes())
        }
    }
    (a, w, bias, y)
}

#[test]
fn arm_shapes() {
    for target in [
        SiliconTarget::SnapdragonOryon,
        SiliconTarget::AppleM2Avalanche,
    ] {
        for quant in [QuantFmt::Q4K, QuantFmt::Q6K, QuantFmt::Q8_0] {
            for m in 1..=8 {
                let s = spec(target, quant, m);
                let (src, p) = emit_arm(s).unwrap();
                assert!(src.contains(
                    if target == SiliconTarget::SnapdragonOryon && quant != QuantFmt::Q6K {
                        "smmla "
                    } else {
                        "sdot "
                    }
                ));
                assert!(!src.contains("sp") && p.registers <= 24);
                if target == SiliconTarget::SnapdragonOryon {
                    assert!(src.contains("ldnp") && src.contains("prfm pldl1strm"));
                } else {
                    assert!(!src.contains("ldnp") && src.contains("prfm pldl1keep"));
                }
            }
        }
    }
}

struct Cleanup(std::path::PathBuf);
impl Drop for Cleanup {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
// Freestanding Linux harness, no target libc/sysroot needed.
#[test]
#[ignore = "requires clang, rust-lld and qemu-aarch64-static"]
fn execute() {
    let dir = std::env::temp_dir().join(format!("oxe-forge-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let _guard = Cleanup(dir.clone());
    let rustc = Command::new("rustc")
        .args(["--print", "target-libdir"])
        .output()
        .unwrap();
    let linker = std::path::PathBuf::from(std::str::from_utf8(&rustc.stdout).unwrap().trim())
        .join("../bin/rust-lld");
    for target in [
        SiliconTarget::SnapdragonOryon,
        SiliconTarget::AppleM2Avalanche,
    ] {
        for quant in [QuantFmt::Q4K, QuantFmt::Q6K, QuantFmt::Q8_0] {
            for m in 1..=8 {
                let s = spec(target, quant, m);
                let (mut src, _) = emit_arm(s).unwrap();
                let (a, w, bias, y) = panels(s);
                for (name, data) in [("a", a), ("w", w), ("bias", bias)] {
                    fs::write(dir.join(name), data).unwrap()
                }
                src.push_str(&format!(
                    r#"
.globl _start
_start:
adr x0,A
adr x1,W
adr x2,Y
adr x3,B
bl oxe_tile
mov x0,#1
adr x1,Y
mov x2,#{0}
mov x8,#64
svc #0
mov x0,#0
mov x8,#93
svc #0
.data
A: .incbin "a"
W: .incbin "w"
B: .incbin "bias"
Y: .zero {0}
"#,
                    y.len()
                ));
                fs::write(dir.join("tile.S"), src).unwrap();
                assert!(Command::new("clang")
                    .current_dir(&dir)
                    .args([
                        "--target=aarch64-linux-gnu",
                        "-march=armv8.6-a+dotprod+i8mm",
                        "-c",
                        "tile.S"
                    ])
                    .status()
                    .unwrap()
                    .success());
                assert!(Command::new(&linker)
                    .current_dir(&dir)
                    .args(["-flavor", "gnu", "-static", "tile.o", "-o", "tile"])
                    .status()
                    .unwrap()
                    .success());
                let out = Command::new("qemu-aarch64-static")
                    .current_dir(&dir)
                    .args(["-cpu", "max", "./tile"])
                    .output()
                    .unwrap();
                assert!(out.status.success());
                assert_eq!(out.stdout, y, "{s:?}");
            }
        }
    }
}

#[test]
#[ignore = "requires C++20 with _Float16"]
fn metal_host_semantics() {
    let dir = std::env::temp_dir().join(format!("oxe-metal-{}", std::process::id()));
    fs::create_dir(&dir).unwrap();
    let _guard = Cleanup(dir.clone());
    let mut source = String::from(include_str!("metal_host.hpp"));
    let mut main = String::from("int main(){\n");
    for m in 1..=16 {
        for (quant, block, bytes) in [
            (QuantFmt::Q4K, 256, 144),
            (QuantFmt::Q6K, 256, 210),
            (QuantFmt::BF16, 1, 2),
            (QuantFmt::Q8_0, 32, 34),
        ] {
            let mut s = spec(SiliconTarget::AppleM4ProMetal, quant, m);
            s.k = 259;
            s.n = if m % 2 == 0 { 19 } else { 5 };
            let (code, p) = emit_metal(s).unwrap();
            let namespace = format!("k{m}_{bytes}");
            let body = code
                .replace("#include <metal_stdlib>", "")
                .replace("i+=32", "i+=1");
            source.push_str(&format!("namespace {namespace} {{\n{body}\n}}\n"));
            main.push_str(&format!(
                "check({namespace}::oxe_tile,{m},{},259,{},{block},{bytes},{},{});\n",
                s.n, p.nr, s.has_bias, s.fused_epilogue
            ));
        }
    }
    fs::write(dir.join("test.cpp"), source + &main + "}").unwrap();
    assert!(Command::new("clang++")
        .current_dir(&dir)
        .args([
            "-std=c++20",
            "-Wno-unknown-attributes",
            "test.cpp",
            "-o",
            "test"
        ])
        .status()
        .unwrap()
        .success());
    assert!(Command::new(dir.join("test")).status().unwrap().success());
}
