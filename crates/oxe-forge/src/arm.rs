//! AAPCS64 leaf. x0 points to group-major X rows (32 signed bytes,
//! f32 scale, f32 exact signed sum). x1 points to column-pair-major W,
//! each group containing two 32-byte Q8 or 16-byte Q4 columns (low
//! nibbles first), f32 scale[2], f32 min[2]. x2 row-major Y, x3 bias.
//! Q6 uses signed expanded bytes and four i16 subscales instead of minima.
//! Packed scales absorb the GGUF Q4_K six-bit subscale and super-scale.
use super::*;
use std::fmt::Write;

pub fn emit_arm(s: KernelSpec) -> Result<(String, Schedule), &'static str> {
    let p = synthesize(s)?;
    if !matches!(p.op, Op::Sdot | Op::Smmla) {
        return Err("expected ARM target");
    }
    p.reduction.verify(s)?;
    let q4 = s.quant == QuantFmt::Q4K;
    let bytes = if q4 { 32 } else { 64 };
    let mut a = String::from(
        r#"#ifdef __APPLE__
.globl _oxe_tile
_oxe_tile:
#else
.text
.globl oxe_tile
.type oxe_tile,%function
oxe_tile:
#endif
"#,
    );
    writeln!(
        a,
        "ldr x4, ={}\nldr x7, ={}\n1:\nmov x5,x0\nldr x6, ={}",
        s.n / 2,
        s.n * 4,
        p.reduction.groups / p.unroll
    )
    .unwrap();
    for r in 0..p.mr {
        writeln!(a, "movi v{}.2s,#0", 24 + r).unwrap()
    }
    a.push_str("2:\n");
    for _ in &p.reduction.offsets {
        writeln!(a, "prfm pldl1strm,[x1,#{}]", p.prefetch).unwrap();
        if q4 {
            a.push_str("ldnp q0,q2,[x1]\nmovi v4.16b,#15\nushr v1.16b,v0.16b,#4\nushr v3.16b,v2.16b,#4\nand v0.16b,v0.16b,v4.16b\nand v2.16b,v2.16b,v4.16b\n");
        } else {
            a.push_str("ldnp q0,q1,[x1]\nldnp q2,q3,[x1,#32]\n")
        }
        writeln!(a, "ldp d16,d17,[x1,#{bytes}]\nadd x1,x1,#{}", bytes + 16).unwrap();
        if p.op == Op::Smmla {
            for i in 0..4 {
                writeln!(
                    a,
                    "zip{} v{}.2d,v{}.2d,v{}.2d",
                    1 + i % 2,
                    20 + i,
                    i / 2,
                    2 + i / 2
                )
                .unwrap()
            }
        }
        for r in (0..p.mr).step_by(if p.op == Op::Smmla { 2 } else { 1 }) {
            a.push_str("ldnp q4,q5,[x5]\nmovi v18.4s,#0\n");
            if s.quant == QuantFmt::Q6K {
                // Fold the two signed 16-value subscales into each integer dot
                // before the sole FP32 conversion. v17 holds [a0,a1,b0,b1].
                a.push_str(
                    "movi v19.4s,#0
movi v6.4s,#0
movi v7.4s,#0
sdot v18.4s,v4.16b,v0.16b
sdot v19.4s,v5.16b,v1.16b
sdot v6.4s,v4.16b,v2.16b
sdot v7.4s,v5.16b,v3.16b
addp v18.4s,v18.4s,v19.4s
addp v6.4s,v6.4s,v7.4s
addp v18.4s,v18.4s,v6.4s
sshll v19.4s,v17.4h,#0
mul v18.4s,v18.4s,v19.4s
addp v18.4s,v18.4s,v18.4s
",
                );
            } else if p.op == Op::Sdot {
                a.push_str(
                    "movi v19.4s,#0
sdot v18.4s,v4.16b,v0.16b
sdot v19.4s,v4.16b,v2.16b
sdot v18.4s,v5.16b,v1.16b
sdot v19.4s,v5.16b,v3.16b
addp v18.4s,v18.4s,v19.4s
addp v18.4s,v18.4s,v18.4s
",
                );
            } else {
                if r + 1 < p.mr {
                    a.push_str("ldur q6,[x5,#40]\nldur q7,[x5,#56]\n")
                } else {
                    a.push_str("mov v6.16b,v4.16b\nmov v7.16b,v5.16b\n")
                }
                for i in 0..4 {
                    writeln!(
                        a,
                        "zip{} v19.2d,v{}.2d,v{}.2d\nsmmla v18.4s,v19.16b,v{}.16b",
                        1 + i % 2,
                        4 + i / 2,
                        6 + i / 2,
                        20 + i
                    )
                    .unwrap()
                }
            }
            a.push_str("scvtf v18.4s,v18.4s\n");
            let rows = if p.op == Op::Smmla && r + 1 < p.mr {
                2
            } else {
                1
            };
            for j in 0..rows {
                if j == 1 {
                    a.push_str("ext v18.16b,v18.16b,v18.16b,#8\n")
                }
                let acc = 24 + r + j;
                a.push_str("ldr d4,[x5,#32]\nadd x5,x5,#40\n");
                // Dot and conversion were shared by both rows above.
                for step in &p.reduction.body[2..] {
                    match step {
                        Step::WeightScale => a.push_str("fmul v5.2s,v18.2s,v16.2s\n"),
                        Step::SubtractMinTimesSum => {
                            a.push_str("fmul v6.2s,v17.2s,v4.s[1]\nfsub v5.2s,v5.2s,v6.2s\n")
                        }
                        Step::ActivationScale => a.push_str("fmul v5.2s,v5.2s,v4.s[0]\n"),
                        Step::Add => writeln!(a, "fadd v{acc}.2s,v{acc}.2s,v5.2s").unwrap(),
                        _ => return Err("unexpected ARM reduction step"),
                    }
                }
            }
        }
    }
    a.push_str("subs x6,x6,#1\nb.ne 2b\nmov x5,x2\n");
    if s.has_bias {
        a.push_str("ldr d0,[x3],#8\n")
    }
    if s.fused_epilogue {
        a.push_str("movi v1.2s,#0\n")
    }
    for i in 24..24 + p.mr {
        if s.has_bias {
            writeln!(a, "fadd v{i}.2s,v{i}.2s,v0.2s").unwrap()
        }
        if s.fused_epilogue {
            writeln!(a, "fmax v{i}.2s,v{i}.2s,v1.2s").unwrap()
        }
        writeln!(a, "str d{i},[x5]\nadd x5,x5,x7").unwrap()
    }
    a.push_str("add x2,x2,#8\nsubs x4,x4,#1\nb.ne 1b\nret\n");
    a.push_str("#ifndef __APPLE__\n.size oxe_tile,.-oxe_tile\n.section .note.GNU-stack,\"\",%progbits\n.text\n#endif\n");
    if s.target == SiliconTarget::AppleM2Avalanche {
        a = a.replace("ldnp ", "ldp ").replace("pldl1strm", "pldl1keep");
    }
    check_registers(&a, p.registers)?;
    Ok((a, p))
}

// Audit the actual vector operands as well as the scheduler bound.
// The leaf has no stack and never touches AAPCS64 preserved vectors.
fn check_registers(src: &str, budget: u32) -> Result<(), &'static str> {
    let mut used = 0u32;
    for token in src.split(|c: char| !c.is_ascii_alphanumeric()) {
        if token == "sp" {
            return Err("stack access");
        }
        if let Some(reg) = token
            .strip_prefix(['v', 'q', 'd'])
            .and_then(|n| n.parse::<u32>().ok())
        {
            if reg >= 32 || (8..16).contains(&reg) {
                return Err("unavailable vector");
            }
            used |= 1 << reg;
        }
    }
    if used.count_ones() > budget {
        return Err("vector register budget exceeded");
    }
    Ok(())
}
