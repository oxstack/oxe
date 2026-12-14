use super::{Op::*, *};

fn encode(ops: &[Op]) -> Vec<u32> {
    let mut code = vec![];
    for op in ops {
        packet(&mut code, &[*op], false).unwrap()
    }
    code
}

#[test]
fn parse_and_hardware_loop() {
    for count in 1..=4 {
        let mut code = vec![];
        packet(&mut code, &[Nop; 4][..count], false).unwrap();
        assert_eq!(code.pop(), Some(0x7f00c000));
        assert_eq!(code, vec![0x7f004000; count - 1]);
    }
    let mut code = encode(&[Loop0(4)]);
    packet(&mut code, &[AddI(1, 1, 128), Nop], true).unwrap();
    assert_eq!(code, [0x6900c028, 0xb0019001, 0x7f00c000]);
    assert_eq!(encode(&[Loop0(1023)]), [0x691fc0eb]);
    verify_t0(&code).unwrap();
    for bad in [
        &[][..],
        &[Nop; 5],
        &[Add(1, 0, 0), AddI(1, 2, 0)],
        &[Load(1, 0), Nop],
        &[DotUb(0, 0, 0, 0), Nop],
        &[Nop, Nop, Nop, DotHf(0, 0, 0, 0)],
        &[Add(0, 32, 0)],
        &[Loop0(0)],
        &[Loop0(1024)],
        &[VMpyH(1, 2, 3)],
    ] {
        assert!(packet(&mut code, bad, false).is_err());
    }
    assert!(packet(&mut code, &[Nop], true).is_err());
    assert_eq!(code.len(), 3);
}

#[test]
fn matrix_forms() {
    // The nonzero-register fixture in build-open-llvm.sh.
    let code = encode(&[
        Clear,
        DotUb(31, 0, 1, 30),
        AfterUb(28, 3, true),
        AfterUb(5, 6, false),
        AfterUh(7, 8),
        AfterHf(9, 10),
    ]);
    assert_eq!(
        code,
        [0xa6e0c011, 0x921f40e0, 0x9201fee0, 0xa6fcc30e, 0xa6e5c606, 0xa6e7e80b, 0xa6e9ea04]
    );
    verify_t0(&code).unwrap();
    let fp = encode(&[
        ClearHf,
        Bias(3),
        DotHf(8, 5, 9, 5),
        CvtHf(6),
        StoreCvt(2, 1),
    ]);
    assert_eq!(
        fp,
        [0xa6e0c013, 0x9203c3fe, 0x920845e2, 0x9209e5ef, 0xa6e6da10, 0xa6e2c118]
    );
    verify_t0(&fp).unwrap();
    assert!(verify_t0(&[fp[2], code[2]]).is_err());
    assert!(verify_t0(&[fp[2]]).is_err());
    assert!(verify_t0(&[fp[3]]).is_err());
}

const VECTOR: [Op; 5] = [
    Load(0, 0),
    Store(3, 1),
    VAddW(2, 3, 4),
    VMpyH(2, 3, 4),
    VShuffH(2, 3),
];

#[test]
fn hvx_and_negative_audits() {
    let vector = encode(&VECTOR);
    assert_eq!(
        vector,
        [0x2800c000, 0x2821c003, 0x1c44c302, 0x1c04c3e2, 0x1e01c3e2]
    );
    assert!(verify_t0(&[0x7f004000; 4]).is_err());
    assert!(verify_t0(&[0x7f004000, 0x7f004000, 0x7f004000, 0x7f004000, 0x7f00c000]).is_err());
    let mut code = microkernel(32, 32, 2048).unwrap();
    for word in vector.into_iter().chain([0xffffffff, 0, 0x7f000000]) {
        code[0] = word;
        assert!(verify_t0(&code).is_err());
    }
}

// Interpret the emitted scalar subset with packet-snapshot reads. Compare
// every actual matrix address/range and every store with the tiled reference.
#[test]
fn no_spills_or_branch_and_exact_panel_coverage() {
    for (m, n, k) in [
        (32, 32, 32),
        (64, 32, 64),
        (64, 256, 2048),
        (128, 512, 2048),
        (64, 96, 2048),
        (96, 128, 2560),
        (64, 64, 2016),
        (64, 32, 16384),
        (128, 256, 288),
    ] {
        let code = microkernel(m, n, k).unwrap();
        let mut r = [0u32; 12];
        let mut ext = None;
        let (mut tile, mut consumed, mut clears) = (0, 0, 0);
        let packets = code.split_inclusive(|w| w & END == END);
        for p in packets {
            let old = r;
            for &word in p {
                let w = word & !END;
                let d = (w & 31) as usize;
                let s = ((w >> 16) & 31) as usize;
                let t = ((w >> 8) & 31) as usize;
                match w {
                    0x920303fe => assert_eq!(p.as_ptr(), code.as_ptr()),
                    0xa6e00013 => {
                        assert_eq!(clears, tile);
                        clears += 1;
                    }
                    0xa6e02704 => {
                        assert_eq!(old[7], 0);
                        assert_eq!(old[0], tile * 2048);
                        assert_eq!(consumed, k * 64);
                        tile += 1;
                        consumed = 0;
                    }
                    0x529f0000 => assert_eq!(p.as_ptr(), code.last_chunk::<1>().unwrap().as_ptr()),
                    _ if w >> 24 == 0x92 => {
                        assert_eq!(p.len(), 4);
                        assert_eq!(clears, tile + 1);
                        let bytes = (k * 64 - consumed).min(65536);
                        assert_eq!(old[t] + 1, bytes);
                        let col = tile % (n / 32);
                        let row = tile / (n / 32);
                        match w & !0x001f1f00 {
                            0x920000e2 => assert_eq!(old[s], row * k * 64 + consumed),
                            0x920020ef => {
                                assert_eq!(old[s], col * k * 64 + consumed);
                                consumed += bytes;
                            }
                            _ => panic!("unknown matrix op"),
                        }
                    }
                    _ if w >> 24 == 0xf3 => r[d] = old[s] + old[t],
                    _ if w >> 28 == 0xb => {
                        r[d] = old[s] + ((w >> 5) & 511) + (((w >> 21) & 127) << 9)
                    }
                    _ if w >> 24 == 0x78 => {
                        r[d] = ext
                            .take()
                            .unwrap_or(((w >> 16) & 31) << 9 | ((w >> 22) & 1) << 14)
                            | ((w >> 5) & 511)
                    }
                    _ if w >> 24 == 0 => ext = Some((w & 0x3fff) << 6 | (w >> 16) << 20),
                    _ => panic!("unexpected word {word:x}"),
                }
            }
        }
        assert_eq!(tile, m * n / 1024);
        assert_eq!(code.last(), Some(&0x529fc000));
    }
    for dim in [0, 31, 33, 16385, u32::MAX] {
        assert!(microkernel(32, 32, dim).is_err());
    }
    assert!(microkernel(2048, 2048, 2048).is_err());
}

fn field(b: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(b[offset..offset + 4].try_into().unwrap())
}
#[test]
fn dynamic_image() {
    let (name, b) = kernel_image(64, 32, 2560).unwrap();
    assert_eq!(&b[..7], b"\x7fELF\x01\x01\x01");
    assert_eq!(field(&b, 16), 164 << 16 | 3);
    assert_eq!(field(&b, 36), 0x73);
    assert_eq!(field(&b, 28), 52);
    for (pos, ty, flags) in [(52, 1, 5), (84, 1, 6), (116, 2, 6)] {
        assert_eq!(field(&b, pos), ty);
        assert_eq!(field(&b, pos + 24), flags);
        assert_eq!(field(&b, pos + 4), field(&b, pos + 8));
    }
    let rw = field(&b, 88) as usize;
    assert_eq!(rw % 4096, 0);
    assert_eq!(field(&b, 120) as usize, rw);
    let strings = field(&b, rw + 36) as usize;
    let lookup = |off| {
        b[strings + field(&b, off) as usize..]
            .split(|&c| c == 0)
            .next()
            .unwrap()
    };
    for (off, tag, value) in [(0, 1, "libc.so"), (8, 1, "libgcc.so"), (16, 14, &name)] {
        assert_eq!(field(&b, rw + off), tag);
        assert_eq!(lookup(rw + off + 4), value.as_bytes());
    }
    let sym = field(&b, rw + 44) as usize + 16;
    assert_eq!(lookup(sym), b"oxn_fp16_64x32x2560");
    assert_eq!(field(&b, sym + 12), 0x40012);
    let last = field(&b, 32) as usize + 7 * 40;
    assert_eq!(field(&b, last + 4), 0xd3574956);
    let swiv = field(&b, last + 16) as usize;
    assert_eq!(swiv + 16, b.len());
    assert_eq!(&b[swiv..swiv + 4], b"SWIV");
    assert_eq!(&b[swiv + 8..], &[0; 8]);
    assert!(shared_object("bad\0name", &[0]).is_err());
    assert!(shared_object("leaf", &[]).is_err());
}

fn pipe(tool: &str, args: &[&str], data: &[u8]) -> Vec<u8> {
    use std::{
        io::Write,
        process::{Command, Stdio},
    };
    let mut child = Command::new(tool)
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(data).unwrap();
    let result = child.wait_with_output().unwrap();
    assert!(result.status.success(), "{tool} {args:?}");
    result.stdout
}

#[test]
fn swiv_matches_reference() {
    if std::process::Command::new("python3")
        .arg("-V")
        .output()
        .is_err()
    {
        return;
    }
    let (_, image) = kernel_image(512, 512, 2560).unwrap();
    pipe(
        "python3",
        &[
            "-I",
            "-c",
            r#"
import io, runpy, sys, struct
ref=runpy.run_path('../../npu/oxn/dsp/ggml/htp-swiv.py')
f=io.BytesIO(sys.stdin.buffer.read())
eh=ref['Elf32_Ehdr'](f.read(52))
f.seek(eh.e_phoff)
ph=[ref['Elf32_Phdr'](f.read(eh.e_phentsize)) for _ in range(eh.e_phnum)]
crc=ref['crc32_calculate'](f,ph)
assert f.getvalue()[-16:]==struct.pack('<4sIQ',b'SWIV',crc,0)
"#,
        ],
        &image,
    );
}

#[test]
fn llvm_cross_check() {
    use std::process::Command;
    let Ok(version) = Command::new("llvm-objdump").arg("--version").output() else {
        return;
    };
    if !String::from_utf8_lossy(&version.stdout).contains("hexagon") {
        return;
    }
    let mut code = encode(&VECTOR);
    code.extend(encode(&[Loop0(4)]));
    packet(&mut code, &[AddI(1, 1, 128), Nop], true).unwrap();
    code.extend(encode(&[AddI(7, 5, -1)]));
    for n in [2047, 32767, 32768, 65535, 65536, 1048576] {
        constant(&mut code, 4, n);
    }
    code.extend(encode(&[Return]));
    let mut asm = String::from(
        "v0=vmem(r0+#0)
vmem(r1+#0)=v3
v2.w=vadd(v3.w,v4.w)
v3:2.w=vmpy(v3.h,v4.h)
v2.h=vshuff(v3.h)
loop0(.L,#4)
.L:
{ r1=add(r1,#128)
nop }:endloop0
r7=add(r5,#-1)
r4=#2047
r4=#32767
r4=##32768
r4=##65535
r4=##65536
r4=##1048576
jumpr r31
",
    );
    let mc = Command::new("llvm-mc")
        .args(["-triple=hexagon", "-mcpu=hexagonv73", "-mattr=help"])
        .output();
    let hmx = mc
        .as_ref()
        .is_ok_and(|info| String::from_utf8_lossy(&info.stderr).contains("hmx"));
    let features = if hmx {
        code.extend(encode(&[ClearHf, Bias(3)]));
        packet(
            &mut code,
            &[Add(8, 8, 4), Add(9, 9, 4), DotHf(8, 5, 9, 5)],
            false,
        )
        .unwrap();
        code.extend(encode(&[CvtHf(6), StoreCvt(2, 1)]));
        asm.push_str(
            "mxclracc.hf
bias=mxmem2(r3)
{ r8=add(r8,r4)
r9=add(r9,r4)
activation.hf=mxmem(r8,r5):deep
weight.hf=mxmem(r9,r5) }
cvt.hf=acc(r6)
mxmem(r2,r1)=cvt
",
        );
        "--mattr=+hvxv73,+hvx-length128b,+hmx"
    } else {
        "--mattr=+hvxv73,+hvx-length128b"
    };
    let dump = |bytes: &[u8]| {
        String::from_utf8(pipe(
            "llvm-objdump",
            &["-d", "--mcpu=hexagonv73", features, "-"],
            bytes,
        ))
        .unwrap()
    };
    let dis = dump(&shared_object("probe", &code).unwrap());
    for token in ["vadd", "vmpy", "vshuff", "vmem", "endloop0", "jumpr"] {
        assert!(dis.contains(token), "{dis}");
    }
    assert!(!dis.contains("unknown"), "{dis}");
    if hmx {
        let (_, image) = kernel_image(64, 96, 2560).unwrap();
        let kernel = dump(&image);
        for (token, count) in [
            ("activation.hf", 18),
            ("weight.hf", 18),
            ("mxclracc.hf", 6),
            ("a6e0e704", 6),
        ] {
            assert_eq!(kernel.matches(token).count(), count, "{kernel}");
        }
        // LLVM may lack the legacy fused store. Account for every unknown.
        for line in kernel.lines().filter(|line| line.contains("unknown")) {
            assert!(line.contains("a6e0e704"), "{line}");
        }
    }
    if mc.is_ok() {
        let obj = pipe(
            "llvm-mc",
            &[
                "-triple=hexagon",
                "-mcpu=hexagonv73",
                features,
                "-filetype=obj",
                "-o",
                "-",
            ],
            asm.as_bytes(),
        );
        let assembled = dump(&obj);
        let actual: Vec<_> = assembled
            .lines()
            .filter_map(|line| u32::from_str_radix(line.split_whitespace().nth(5)?, 16).ok())
            .collect();
        assert_eq!(actual, code, "{assembled}");
    }
}
