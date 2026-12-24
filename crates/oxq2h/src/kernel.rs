use crate::codec::Block;
use crate::Coding;

#[cfg(oxq2h_asm)]
fn rotate_block(mut block: Block) -> Block {
    unsafe extern "C" {
        fn oxq2h_rotate16(src: *const f32, dst: *mut f32);
    }
    // SAFETY: all 16 inputs load before any of the 16 outputs are stored.
    let ptr = block.as_mut_ptr();
    unsafe { oxq2h_rotate16(ptr, ptr) };
    block
}

#[cfg(not(oxq2h_asm))]
use crate::codec::had as rotate_block;

#[cfg(oxq2h_asm)]
fn quant_block(b: &Block, scale: f32) -> [i8; 16] {
    unsafe extern "C" {
        fn oxq2h_quant16(src: *const f32, dst: *mut i8, scale: f32);
    }
    let mut values = [0; 16];
    // SAFETY: one complete input block and a distinct 16-byte output.
    unsafe { oxq2h_quant16(b.as_ptr(), values.as_mut_ptr(), scale) };
    values
}

#[cfg(any(test, not(oxq2h_asm)))]
fn quant_scalar(b: &Block, scale: f32) -> [i8; 16] {
    if scale == 0. {
        [0; 16]
    } else {
        b.map(|v| (v / scale).round() as i8)
    }
}

#[cfg(not(oxq2h_asm))]
use quant_scalar as quant_block;

#[test]
fn block_transform_bits() {
    for value in [
        -0.0,
        f32::NAN,
        f32::INFINITY,
        f32::NEG_INFINITY,
        500.0,
        -500.0,
    ] {
        let b = [value; 16];
        for (actual, expected) in rotate_block(b).into_iter().zip(crate::codec::had(b)) {
            if expected.is_nan() {
                assert!(actual.is_nan());
            } else {
                assert_eq!(actual.to_bits(), expected.to_bits());
            }
        }
        for scale in [0.0, -0.0, 1.0] {
            assert_eq!(quant_block(&b, scale), quant_scalar(&b, scale));
        }
    }
    for i in 0..257 {
        let b = std::array::from_fn(|j| ((i * 71 + j * 13) % 257) as f32 - 128.);
        assert_eq!(
            rotate_block(b).map(f32::to_bits),
            crate::codec::had(b).map(f32::to_bits)
        );
        for scale in [0., 2., 0.125, 0.818] {
            assert_eq!(quant_block(&b, scale), quant_scalar(&b, scale));
        }
    }
}

pub fn rotate(input: &[f32], m: usize, out: &mut Vec<Block>) {
    let width = input.len() / m;
    out.clear();
    out.reserve(width.div_ceil(16) * m);
    for i in (0..width).step_by(16) {
        for token in input.chunks_exact(width) {
            let mut x = [0.; 16];
            let n = (width - i).min(16);
            x[..n].copy_from_slice(&token[i..i + n]);
            out.push(rotate_block(x));
        }
    }
}

#[cfg(any(test, not(oxq2h_asm)))]
fn scalar(data: &[u8], x: &[Block], m: usize, q4: bool, coding: Coding) -> [f32; 8] {
    let mut acc = [[0f32; 4]; 8];
    for (block, tokens) in data
        .chunks_exact(if q4 { 8 } else { 3 })
        .zip(x.chunks_exact(m))
    {
        let w = if q4 {
            crate::codec::decode_q4(block)
        } else {
            crate::trellis::decode(block, coding)
        };
        for (a, t) in acc.iter_mut().zip(tokens) {
            for i in 0..16 {
                a[i % 4] = w[i].mul_add(t[i], a[i % 4]);
            }
        }
    }
    acc.map(|[a, b, c, d]| (a + b) + (c + d))
}

#[cfg(not(oxq2h_asm))]
pub fn dot(data: &[u8], x: &[Block], m: usize, q4: bool, coding: Coding) -> [f32; 8] {
    scalar(data, x, m, q4, coding)
}
#[cfg(oxq2h_asm)]
pub fn dot(data: &[u8], x: &[Block], m: usize, q4: bool, coding: Coding) -> [f32; 8] {
    unsafe extern "C" {
        fn oxq2h_trellis(
            data: *const u8,
            x: *const Block,
            blocks: usize,
            m: usize,
            y: *mut f32,
            book: *const [i8; 4],
        );
        fn oxq2h_syav(data: *const u8, x: *const Block, blocks: usize, m: usize, y: *mut f32);
        fn oxq2h_q4(data: *const u8, x: *const Block, blocks: usize, m: usize, y: *mut f32);
    }
    let bytes = if q4 { 8 } else { 3 };
    let blocks = data.len() / bytes;
    assert!(
        (1..=8).contains(&m) && blocks > 0 && data.len() == blocks * bytes && x.len() == blocks * m
    );
    let mut out = [0.; 8];
    if !q4 && coding != Coding::Legacy {
        let book = if coding == Coding::Vq {
            crate::trellis::BOOK.as_ptr()
        } else {
            std::ptr::null()
        };
        // SAFETY: lengths checked above. Each block reads exactly three bytes.
        // Non-null book indices are six bits and BOOK has 64 entries.
        unsafe { oxq2h_trellis(data.as_ptr(), x.as_ptr(), blocks, m, out.as_mut_ptr(), book) };
        return out;
    }
    let f = if q4 { oxq2h_q4 } else { oxq2h_syav };
    // SAFETY: checked complete blocks, M contiguous activation blocks per
    // weight block, and room for M results. Both kernels allow unaligned data.
    unsafe { f(data.as_ptr(), x.as_ptr(), blocks, m, out.as_mut_ptr()) };
    out
}

#[test]
fn parity() {
    for m in 1..=8 {
        for blocks in [1, 3, 129] {
            let mut x = Vec::new();
            rotate(
                &(0..blocks * m * 16)
                    .map(|i| ((i * 937 % 1021) as f32 - 510.) / 19.)
                    .collect::<Vec<_>>(),
                m,
                &mut x,
            );
            for (q4, coding) in [
                (true, Coding::Legacy),
                (false, Coding::Legacy),
                (false, Coding::Vq),
                (false, Coding::Trellis),
            ] {
                let data = (0..blocks * if q4 { 8 } else { 3 })
                    .map(|i| (i * 139 + 79) as u8)
                    .collect::<Vec<_>>();
                assert_eq!(
                    dot(&data, &x, m, q4, coding).map(f32::to_bits),
                    scalar(&data, &x, m, q4, coding).map(f32::to_bits)
                );
            }
        }
    }
}

#[repr(C)]
pub(crate) struct Q8 {
    values: [i8; 16],
    scale: f32,
}

pub(crate) fn quantize(x: &[Block], out: &mut Vec<Q8>) {
    out.clear();
    out.extend(x.iter().map(|b| {
        let scale = b.iter().fold(0f32, |a, v| a.max(v.abs())) / 127.;
        let values = quant_block(b, scale);
        Q8 { values, scale }
    }));
}

pub(crate) type PanelDot = fn(&[u8], &[Q8], usize) -> [f32; 8];

pub(crate) fn sdot() -> Option<PanelDot> {
    #[cfg(oxq2h_asm)]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        return Some(vq);
    }
    None
}

#[cfg(oxq2h_asm)]
fn vq(data: &[u8], x: &[Q8], m: usize) -> [f32; 8] {
    let blocks = data.len() / 3;
    assert!(
        (1..=8).contains(&m) && blocks > 0 && data.len() == blocks * 3 && x.len() == blocks * m
    );
    let mut out = [0.; 8];
    unsafe extern "C" {
        fn oxq2h_vq_sdot(
            data: *const u8,
            x: *const Q8,
            blocks: usize,
            m: usize,
            y: *mut f32,
            book: *const [i8; 4],
        );
    }
    // SAFETY: caller selected dotprod. Each three-byte block consumes
    // M repr(C) panels and the kernel stores exactly eight results.
    unsafe {
        oxq2h_vq_sdot(
            data.as_ptr(),
            x.as_ptr(),
            blocks,
            m,
            out.as_mut_ptr(),
            crate::trellis::BOOK.as_ptr(),
        )
    }
    out
}

#[cfg(test)]
pub(crate) fn vq_reference(data: &[u8], x: &[Q8], m: usize) -> [f32; 8] {
    let mut out = [0.; 8];
    for (bytes, panel) in data.as_chunks::<3>().0.iter().zip(x.chunks_exact(m)) {
        let word = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], 0]);
        for (acc, token) in out.iter_mut().zip(panel) {
            let mut sum = 0;
            for (i, quad) in token.values.as_chunks::<4>().0.iter().enumerate() {
                let w = crate::trellis::BOOK[((word >> (6 * i)) & 63) as usize];
                for (&v, weight) in quad.iter().zip(w) {
                    sum += i32::from(v) * i32::from(weight);
                }
            }
            *acc = (sum as f32).mul_add(token.scale, *acc);
        }
    }
    out
}

#[cfg(oxq2h_asm)]
#[test]
#[ignore = "explicit SDOT benchmark on dotprod hardware or QEMU max"]
fn bench_vq() {
    use std::{hint::black_box, time::Instant};
    let asm = sdot().expect("benchmark requires dotprod");
    let row: Vec<_> = (0..384).map(|i| (i * 139 + 79) as u8).collect();
    for m in 1..=8 {
        let x = vec![[0.25; 16]; 128 * m];
        let mut q = vec![];
        quantize(&x, &mut q);
        assert_eq!(
            asm(&row, &q, m).map(f32::to_bits),
            vq_reference(&row, &q, m).map(f32::to_bits)
        );
        for sdot in [false, true] {
            let t = Instant::now();
            for _ in 0..512 {
                black_box(if sdot {
                    asm(black_box(&row), &q, m)
                } else {
                    dot(black_box(&row), &x, m, false, Coding::Vq)
                });
            }
            eprintln!("M={m} SDOT={sdot} 512x2048 {:?}", t.elapsed());
        }
    }
}

pub(crate) fn panel() -> Option<PanelDot> {
    #[cfg(oxq2h_asm)]
    if sdot().is_some() {
        return Some(vq_panel);
    }
    None
}

pub(crate) fn quantize_panel(x: &[Block], out: &mut Vec<Q8>, m: usize) {
    out.clear();
    for group in x.chunks(16 * m) {
        let mut scales = [0f32; 8];
        for (i, b) in group.iter().enumerate() {
            scales[i % m] = b.iter().fold(scales[i % m], |a, v| a.max(v.abs()));
        }
        for (i, b) in group.iter().enumerate() {
            let scale = scales[i % m] / 127.;
            let values = quant_block(b, scale);
            out.push(Q8 { values, scale });
        }
    }
}
#[cfg(oxq2h_asm)]
fn vq_panel(data: &[u8], x: &[Q8], m: usize) -> [f32; 8] {
    let blocks = data.len() / 3;
    assert!(
        (1..=8).contains(&m) && blocks > 0 && data.len() == blocks * 3 && x.len() == blocks * m
    );
    let mut out = [0.; 8];
    unsafe extern "C" {
        fn oxq2h_vq_sdot_t8_panel(
            data: *const u8,
            x: *const Q8,
            blocks: usize,
            m: usize,
            y: *mut f32,
            book: *const [i8; 4],
        );
    }
    // SAFETY: caller selected dotprod. Each three-byte block consumes
    // M repr(C) panels and the kernel updates M zero-initialized results.
    unsafe {
        oxq2h_vq_sdot_t8_panel(
            data.as_ptr(),
            x.as_ptr(),
            blocks,
            m,
            out.as_mut_ptr(),
            crate::trellis::BOOK.as_ptr(),
        )
    }
    out
}

#[cfg(oxq2h_asm)]
#[test]
fn native_panel_integer_parity() {
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return;
    }
    let dot = panel().unwrap();
    for m in 1..=8 {
        for blocks in [1, 15, 16, 17, 22, 24, 27, 128] {
            let row: Vec<_> = (0..blocks * 3).map(|i| (i * 173 + 43) as u8).collect();
            let x: Vec<_> = (0..m * blocks)
                .map(|i| std::array::from_fn(|j| ((i * 37 + j * 19) % 257) as f32 - 128.))
                .collect();
            let mut q = Vec::new();
            quantize_panel(&x, &mut q, m);
            let mut reference = [0f32; 8];
            for (g, bytes) in row.chunks(48).enumerate() {
                let mut sums = [0i32; 8];
                for (b, triple) in bytes.as_chunks::<3>().0.iter().enumerate() {
                    let bits = u32::from_le_bytes([triple[0], triple[1], triple[2], 0]);
                    for (lane, sum) in sums[..m].iter_mut().enumerate() {
                        let activation = &q[(16 * g + b) * m + lane];
                        for (j, &v) in activation.values.iter().enumerate() {
                            let code = (bits >> (6 * (j / 4))) & 63;
                            *sum += i32::from(v)
                                * i32::from(crate::trellis::BOOK[code as usize][j % 4]);
                        }
                    }
                }
                for lane in 0..m {
                    reference[lane] =
                        (sums[lane] as f32).mul_add(q[16 * g * m + lane].scale, reference[lane]);
                }
            }
            assert_eq!(
                dot(&row, &q, m).map(f32::to_bits),
                reference.map(f32::to_bits)
            );
        }
    }
}

#[cfg(oxq2h_asm)]
#[test]
#[ignore = "physical dotprod CPU benchmark, run with an idle core"]
fn bench_cpm_panel() {
    use std::{hint::black_box, time::Instant};
    let row: Vec<_> = (0..384).map(|i| (i * 139 + 79) as u8).collect();
    let old = sdot().expect("native SDOT required");
    let new = panel().expect("native SDOT panel required");
    for m in 1..=8 {
        let x = vec![[0.25; 16]; 128 * m];
        let mut q = Vec::new();
        quantize_panel(&x, &mut q, m);
        let bench = |f: PanelDot| {
            let t = Instant::now();
            for _ in 0..8192 {
                black_box(f(black_box(&row), black_box(&q), m));
            }
            t.elapsed().as_secs_f64()
        };
        let mut ratios = std::array::from_fn::<_, 7, _>(|_| bench(old) / bench(new));
        ratios.sort_by(f64::total_cmp);
        eprintln!("M={m} K=2048 median {:.3}x", ratios[3]);
        if m == 8 {
            assert!(ratios[3] > 1.);
        }
    }
}
