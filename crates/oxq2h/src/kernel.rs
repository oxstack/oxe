use crate::codec::{had, Block};
use crate::Coding;

pub fn rotate(input: &[f32], m: usize, out: &mut Vec<Block>) {
    let width = input.len() / m;
    out.clear();
    out.reserve(width.div_ceil(16) * m);
    for i in (0..width).step_by(16) {
        for token in input.chunks_exact(width) {
            let mut x = [0.; 16];
            let n = (width - i).min(16);
            x[..n].copy_from_slice(&token[i..i + n]);
            out.push(had(x));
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
