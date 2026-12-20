#[cfg(any(test, not(nemo_stq_asm), feature = "portable-stq"))]
use super::kernel::decode;
use super::{f16, mxfp4, rotation, search, Rate, Result, NANO};

// One contiguous record per hidden channel. Interleave 16 trellis paths
// so a step yields 16 adjacent output coordinates in one table lookup.
pub(super) fn pack(rate: Rate, raw: &[u8]) -> Result<Vec<u8>> {
    use rayon::prelude::*;
    let stride = NANO.latent / 128 * (2 + rate.bytes());
    let mut bytes = vec![0; NANO.hidden * stride];
    bytes
        .par_chunks_mut(stride)
        .enumerate()
        .try_for_each(|(c, col)| {
            let mut x = [0.; NANO.latent];
            for (v, row) in x
                .iter_mut()
                .zip(raw.as_chunks::<{ NANO.hidden / 32 * 17 }>().0.iter())
            {
                let b = &row[c / 32 * 17..];
                *v = mxfp4::dequant(b[0], (b[1 + c % 16] >> (4 * (c % 32 / 16))) & 15);
            }
            rotation::rotate(&mut x);
            // State zero restricts the first symbol to an asymmetric LUT.
            // Mirror the codebook on alternate columns so its residual
            // does not add coherently under nonnegative squared ReLU.
            let sign = if c % 2 == 0 { 1. } else { -1. };
            for (tile, w) in x
                .as_chunks::<128>()
                .0
                .iter()
                .zip(col.chunks_exact_mut(2 + rate.bytes()))
            {
                let scale = f16::from_f32(
                    sign * (tile.iter().map(|v| v * v).sum::<f32>() / 128.).sqrt() / 42.,
                );
                if !scale.is_finite() {
                    return Err("invalid STQ column scale".to_owned());
                }
                w[..2].copy_from_slice(&scale.to_le_bytes());
                for r in 0..4 {
                    let path = std::array::from_fn(|i| tile[i / 4 * 16 + r * 4 + i % 4]);
                    search(rate, &path, scale.to_f32(), &mut w[2..], r);
                }
            }
            Ok(())
        })?;
    Ok(bytes)
}

#[cfg(any(test, not(nemo_stq_asm), feature = "portable-stq"))]
fn reference(rate: Rate, col: &[u8], offsets: &[usize], values: &[f32], out: &mut [f32]) {
    for (b, w) in col.chunks_exact(2 + rate.bytes()).enumerate() {
        let scale = f16::from_le_bytes([w[0], w[1]]).to_f32();
        let mut weights = [0.; 128];
        decode(rate, &w[2..], |r, i, q| {
            weights[i / 4 * 16 + r * 4 + i % 4] = q as f32;
        });
        for (&offset, &h) in offsets.iter().zip(values) {
            let factor = h * scale;
            let dst = &mut out[offset / 4 + b * 128..][..128];
            for (y, &q) in dst.iter_mut().zip(&weights) {
                *y = q.mul_add(factor, *y);
            }
        }
    }
}

#[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub(super) struct SparseCol1 {
    pub w_off: u32,
    pub val: f32,
}

#[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub(super) struct SparseCol {
    pub w_off: u32,
    pub n: u32,
    pub off: [u16; 4],
    pub val: [f32; 4],
}

#[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
#[repr(C, align(8))]
#[derive(Clone, Copy)]
pub(super) struct SparseCol8 {
    pub w_off: u32,
    pub n: u32,
    pub off: [u16; 8],
    pub val: [f32; 8],
}

#[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
mod arm {
    use super::{SparseCol, SparseCol1, SparseCol8};
    #[cfg(test)]
    type Column = unsafe extern "C" fn(
        *const u8,
        *const usize,
        *mut f32,
        *const i8,
        *const f32,
        usize,
        usize,
    );
    type Batch1 =
        unsafe extern "C" fn(*const u8, *const SparseCol1, *mut f32, *const i8, usize, usize);
    type Batch =
        unsafe extern "C" fn(*const u8, *const SparseCol, *mut f32, *const i8, usize, usize);
    type Batch8 =
        unsafe extern "C" fn(*const u8, *const SparseCol8, *mut f32, *const i8, usize, usize);
    #[cfg(test)]
    macro_rules! columns {
        ($table:ident, $($name:ident),*)=>{
            unsafe extern "C" {$(fn $name(w:*const u8,offsets:*const usize,y:*mut f32,lut:*const i8,h:*const f32,n:usize,tiles:usize);)*}
            pub(super) const $table:[Column;3]=[$($name),*];
        }
    }
    #[cfg(test)]
    columns!(TABLE, oxe_stq_column_4, oxe_stq_column_5, oxe_stq_column_6);
    #[cfg(test)]
    columns!(WIDE, oxe_stq_wide_4, oxe_stq_wide_5, oxe_stq_wide_6);
    unsafe extern "C" {
        fn oxe_stq_sparse_batch1_4(
            w: *const u8,
            cols: *const SparseCol1,
            y: *mut f32,
            lut: *const i8,
            count: usize,
            tiles: usize,
        );
        fn oxe_stq_sparse_batch1_5(
            w: *const u8,
            cols: *const SparseCol1,
            y: *mut f32,
            lut: *const i8,
            count: usize,
            tiles: usize,
        );
        fn oxe_stq_sparse_batch1_6(
            w: *const u8,
            cols: *const SparseCol1,
            y: *mut f32,
            lut: *const i8,
            count: usize,
            tiles: usize,
        );
        fn oxe_stq_sparse_batch_4(
            w: *const u8,
            cols: *const SparseCol,
            y: *mut f32,
            lut: *const i8,
            count: usize,
            tiles: usize,
        );
        fn oxe_stq_sparse_batch_5(
            w: *const u8,
            cols: *const SparseCol,
            y: *mut f32,
            lut: *const i8,
            count: usize,
            tiles: usize,
        );
        fn oxe_stq_sparse_batch_6(
            w: *const u8,
            cols: *const SparseCol,
            y: *mut f32,
            lut: *const i8,
            count: usize,
            tiles: usize,
        );
        fn oxe_stq_sparse_batch8_4(
            w: *const u8,
            cols: *const SparseCol8,
            y: *mut f32,
            lut: *const i8,
            count: usize,
            tiles: usize,
        );
        fn oxe_stq_sparse_batch8_5(
            w: *const u8,
            cols: *const SparseCol8,
            y: *mut f32,
            lut: *const i8,
            count: usize,
            tiles: usize,
        );
        fn oxe_stq_sparse_batch8_6(
            w: *const u8,
            cols: *const SparseCol8,
            y: *mut f32,
            lut: *const i8,
            count: usize,
            tiles: usize,
        );
    }
    pub(super) const BATCH1: [Batch1; 3] = [
        oxe_stq_sparse_batch1_4,
        oxe_stq_sparse_batch1_5,
        oxe_stq_sparse_batch1_6,
    ];
    pub(super) const BATCH: [Batch; 3] = [
        oxe_stq_sparse_batch_4,
        oxe_stq_sparse_batch_5,
        oxe_stq_sparse_batch_6,
    ];
    pub(super) const BATCH8: [Batch8; 3] = [
        oxe_stq_sparse_batch8_4,
        oxe_stq_sparse_batch8_5,
        oxe_stq_sparse_batch8_6,
    ];
}

#[cfg(all(
    test,
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "macos"),
    target_endian = "little",
    not(feature = "portable-stq")
))]
pub(super) fn uses_native_asm(rows: usize) -> bool {
    #[cfg(nemo_stq_asm)]
    {
        (1..=8).contains(&rows) && std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(nemo_stq_asm))]
    {
        let _ = rows;
        false
    }
}

#[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
#[inline(always)]
pub(super) fn flush_batch1(
    rate: Rate,
    w: &[u8],
    cols: &[SparseCol1],
    out: &mut [f32],
    tiles: usize,
) {
    if cols.is_empty() {
        return;
    }
    let levels = rate.levels();
    // SAFETY: callers validate that every col.w_off + tiles * (2 + rate.bytes()) <= w.len()
    // and out holds at least tiles*128 floats.
    unsafe {
        arm::BATCH1[rate as usize - 4](
            w.as_ptr(),
            cols.as_ptr(),
            out.as_mut_ptr(),
            levels.as_ptr(),
            cols.len(),
            tiles,
        );
    }
}

#[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
#[inline(always)]
pub(super) fn flush_batch(rate: Rate, w: &[u8], cols: &[SparseCol], out: &mut [f32], tiles: usize) {
    if cols.is_empty() {
        return;
    }
    let levels = rate.levels();
    // SAFETY: callers validate that every col.w_off + tiles * (2 + rate.bytes()) <= w.len(),
    // col.n is in 1..=4, and every col.off[..col.n] addresses a full tiles*128 float output row.
    unsafe {
        arm::BATCH[rate as usize - 4](
            w.as_ptr(),
            cols.as_ptr(),
            out.as_mut_ptr(),
            levels.as_ptr(),
            cols.len(),
            tiles,
        );
    }
}

#[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
#[inline(always)]
pub(super) fn flush_batch8(
    rate: Rate,
    w: &[u8],
    cols: &[SparseCol8],
    out: &mut [f32],
    tiles: usize,
) {
    if cols.is_empty() {
        return;
    }
    let levels = rate.levels();
    // SAFETY: callers validate that every col.w_off + tiles * (2 + rate.bytes()) <= w.len(),
    // col.n is in 1..=8, and every col.off[..col.n] addresses a full tiles*128 float output row.
    unsafe {
        arm::BATCH8[rate as usize - 4](
            w.as_ptr(),
            cols.as_ptr(),
            out.as_mut_ptr(),
            levels.as_ptr(),
            cols.len(),
            tiles,
        );
    }
}

#[cfg(all(test, nemo_stq_asm, not(feature = "portable-stq")))]
pub(super) fn test_old_project(rate: Rate, w: &[u8], h: &[f32], out: &mut [f32]) -> u64 {
    let stride = NANO.latent / 128 * (2 + rate.bytes());
    out.fill(0.);
    // Select once per panel. The unrolled stores favor aligned rows,
    // and narrow panels cannot reliably amortize the register setup.
    let column = if h.len() >= 4 * NANO.hidden && out.as_ptr().cast::<u128>().is_aligned() {
        arm::WIDE[rate as usize - 4]
    } else {
        arm::TABLE[rate as usize - 4]
    };
    let mut active = 0;
    let mut offsets = [0; 8];
    let mut values = [0.; 8];
    for c in 0..NANO.hidden {
        let mut n = 0;
        for (r, row) in h.as_chunks::<{ NANO.hidden }>().0.iter().enumerate() {
            if row[c] != 0. {
                offsets[n] = r * NANO.latent * 4;
                values[n] = row[c];
                n += 1;
            }
        }
        if n == 0 {
            continue;
        }
        active += n;
        let col = &w[c * stride..][..stride];
        // SAFETY: a complete column, 1..=8 offsets to full output rows,
        // both arrays initialized to eight entries, and a live 16-entry LUT.
        unsafe {
            column(
                col.as_ptr(),
                offsets.as_ptr(),
                out.as_mut_ptr(),
                rate.levels().as_ptr(),
                values.as_ptr(),
                n,
                NANO.latent / 128,
            )
        }
    }
    (h.len() - active) as u64
}

pub(super) fn project(rate: Rate, w: &[u8], h: &[f32], out: &mut [f32]) -> u64 {
    let stride = NANO.latent / 128 * (2 + rate.bytes());
    assert_eq!(w.len(), stride * NANO.hidden);
    assert!(h.len().is_multiple_of(NANO.hidden) && h.len() <= 8 * NANO.hidden);
    assert_eq!(out.len(), h.len() / NANO.hidden * NANO.latent);
    out.fill(0.);
    #[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
    {
        assert!(
            std::arch::is_aarch64_feature_detected!("dotprod"),
            "dotprod missing for OXSTQ2 sparse projection"
        );
        let rows = h.len() / NANO.hidden;
        let h_rows = h.as_chunks::<{ NANO.hidden }>().0;
        let tiles = NANO.latent / 128;
        let mut active = 0usize;
        if rows == 1 {
            let mut batch = [SparseCol1 { w_off: 0, val: 0. }; 64];
            let mut nb = 0usize;
            for (c, &v) in h_rows[0].iter().enumerate() {
                if v != 0. {
                    active += 1;
                    batch[nb] = SparseCol1 {
                        w_off: (c * stride) as u32,
                        val: v,
                    };
                    nb += 1;
                    if nb == batch.len() {
                        flush_batch1(rate, w, &batch[..nb], out, tiles);
                        nb = 0;
                    }
                }
            }
            flush_batch1(rate, w, &batch[..nb], out, tiles);
        } else if rows <= 4 {
            let mut batch = [SparseCol {
                w_off: 0,
                n: 0,
                off: [0; 4],
                val: [0.; 4],
            }; 64];
            let mut nb = 0usize;
            for c in 0..NANO.hidden {
                let mut col = SparseCol {
                    w_off: (c * stride) as u32,
                    n: 0,
                    off: [0; 4],
                    val: [0.; 4],
                };
                let mut n = 0usize;
                for (r, row) in h_rows.iter().enumerate() {
                    let v = row[c];
                    if v != 0. {
                        col.off[n] = (r * NANO.latent * 4) as u16;
                        col.val[n] = v;
                        n += 1;
                    }
                }
                if n == 0 {
                    continue;
                }
                col.n = n as u32;
                active += n;
                batch[nb] = col;
                nb += 1;
                if nb == batch.len() {
                    flush_batch(rate, w, &batch[..nb], out, tiles);
                    nb = 0;
                }
            }
            flush_batch(rate, w, &batch[..nb], out, tiles);
        } else {
            let mut batch = [SparseCol8 {
                w_off: 0,
                n: 0,
                off: [0; 8],
                val: [0.; 8],
            }; 64];
            let mut nb = 0usize;
            for c in 0..NANO.hidden {
                let mut col = SparseCol8 {
                    w_off: (c * stride) as u32,
                    n: 0,
                    off: [0; 8],
                    val: [0.; 8],
                };
                let mut n = 0usize;
                for (r, row) in h_rows.iter().enumerate() {
                    let v = row[c];
                    if v != 0. {
                        col.off[n] = (r * NANO.latent * 4) as u16;
                        col.val[n] = v;
                        n += 1;
                    }
                }
                if n == 0 {
                    continue;
                }
                col.n = n as u32;
                active += n;
                batch[nb] = col;
                nb += 1;
                if nb == batch.len() {
                    flush_batch8(rate, w, &batch[..nb], out, tiles);
                    nb = 0;
                }
            }
            flush_batch8(rate, w, &batch[..nb], out, tiles);
        }
        (h.len() - active) as u64
    }
    #[cfg(any(not(nemo_stq_asm), feature = "portable-stq"))]
    {
        let mut active = 0;
        let mut offsets = [0; 8];
        let mut values = [0.; 8];
        for c in 0..NANO.hidden {
            let mut n = 0;
            for (r, row) in h.as_chunks::<{ NANO.hidden }>().0.iter().enumerate() {
                if row[c] != 0. {
                    offsets[n] = r * NANO.latent * 4;
                    values[n] = row[c];
                    n += 1;
                }
            }
            if n == 0 {
                continue;
            }
            active += n;
            let col = &w[c * stride..][..stride];
            reference(rate, col, &offsets[..n], &values[..n], out);
        }
        (h.len() - active) as u64
    }
}

#[cfg(all(test, nemo_stq_asm, not(feature = "portable-stq")))]
#[test]
fn column_parity() {
    let mut seed = 73u32;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for rate in [Rate::Two, Rate::TwoAndHalf, Rate::Three] {
        let mut col = vec![0; 1 + 6 * (rate.bytes() + 2)];
        let mut out = vec![0.; 8 * NANO.latent];
        let mut expected = out.clone();
        for case in 0..60000 {
            let table = if case < 30000 { arm::TABLE } else { arm::WIDE };
            let n = case % 8 + 1;
            let tiles = if case < 30000 { 6 } else { 1 + case / 8 % 6 };
            let col = &mut col[1..][..tiles * (rate.bytes() + 2)];
            for w in col.chunks_exact_mut(rate.bytes() + 2) {
                for b in &mut w[2..] {
                    *b = rand() as u8;
                }
                w[..2].copy_from_slice(
                    &(((rand() % 0x7c00) as u16) | ((rand() as u16 & 1) << 15)).to_le_bytes(),
                );
            }
            let offsets: [usize; 8] =
                std::array::from_fn(|i| ((i * 3 + case) % 8) * NANO.latent * 4);
            let values: [f32; 8] = std::array::from_fn(|i| match (case / 48 + i) % 16 {
                0 => -0.0,
                1 => 0.0,
                2 => f32::from_bits(1),
                _ => rand() as f32 / 1e9,
            });
            for &offset in &offsets[..n] {
                let range = offset / 4..offset / 4 + tiles * 128;
                out[range.clone()].fill(rand() as i32 as f32 / 1e8);
                expected[range.clone()].copy_from_slice(&out[range]);
            }
            reference(rate, col, &offsets[..n], &values[..n], &mut expected);
            // SAFETY: offsets select distinct full rows and col holds tiles complete records.
            unsafe {
                table[rate as usize - 4](
                    col.as_ptr(),
                    offsets.as_ptr(),
                    out.as_mut_ptr(),
                    rate.levels().as_ptr(),
                    values.as_ptr(),
                    n,
                    tiles,
                )
            }
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(&out),
                bytemuck::cast_slice::<_, u32>(&expected),
                "{rate:?} {case}"
            );
        }
    }
}

#[cfg(all(test, nemo_stq_asm, not(feature = "portable-stq")))]
#[test]
fn sparse_batch_parity() {
    let mut seed = 109u32;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    let tiles = NANO.latent / 128;
    for rate in [Rate::Two, Rate::TwoAndHalf, Rate::Three] {
        let stride = tiles * (2 + rate.bytes());
        let mut raw = vec![0u8; 1 + 768 * stride];
        let w = &mut raw[1..];
        for col in w.chunks_exact_mut(stride) {
            for tile in col.chunks_exact_mut(2 + rate.bytes()) {
                let sc = ((rand() % 0x7c00) as u16) | ((rand() as u16 & 1) << 15);
                tile[..2].copy_from_slice(&sc.to_le_bytes());
                for b in &mut tile[2..] {
                    *b = rand() as u8;
                }
            }
        }
        let mut full_w = vec![0u8; 1 + NANO.hidden * stride];
        full_w[1..][..768 * stride].copy_from_slice(w);
        for active_cols in [0usize, 1, 2, 3, 7, 63, 64, 65, 768] {
            for rows in 1..=8 {
                let mut h = vec![0f32; rows * NANO.hidden];
                let mut expected = vec![0f32; rows * NANO.latent];
                let mut got = expected.clone();
                for c in 0..active_cols {
                    for r in 0..rows {
                        let v = if rows == 1 || (rand() % 3 == 0) {
                            match (c + r) % 16 {
                                0 => -0.0,
                                1 => 0.0,
                                2 => f32::from_bits(1),
                                _ => (rand() as i32 as f32) / 1e9,
                            }
                        } else {
                            0.0
                        };
                        h[r * NANO.hidden + c] = v;
                    }
                    let mut offsets = [0usize; 8];
                    let mut vals = [0f32; 8];
                    let mut n = 0usize;
                    for r in 0..rows {
                        let v = h[r * NANO.hidden + c];
                        if v != 0. {
                            offsets[n] = r * NANO.latent * 4;
                            vals[n] = v;
                            n += 1;
                        }
                    }
                    if n != 0 {
                        reference(
                            rate,
                            &full_w[1..][c * stride..][..stride],
                            &offsets[..n],
                            &vals[..n],
                            &mut expected,
                        );
                    }
                }
                project(rate, &full_w[1..], &h, &mut got);
                assert_eq!(
                    bytemuck::cast_slice::<_, u32>(&got),
                    bytemuck::cast_slice::<_, u32>(&expected),
                    "{rate:?} rows={rows} active_cols={active_cols}"
                );
            }
        }
    }
}

#[test]
fn empty_and_partial_panels() {
    let rate = Rate::Two;
    let mut w = vec![0; NANO.hidden * (NANO.latent / 128) * (2 + rate.bytes())];
    w[..2].copy_from_slice(&f16::ONE.to_le_bytes());
    for rows in 1..=8 {
        let mut h = vec![-0.; rows * NANO.hidden];
        for start in 0..2 {
            let mut dst = vec![42.; start + rows * NANO.latent];
            let out = &mut dst[start..];
            assert_eq!(project(rate, &w, &h, out), h.len() as u64);
            assert!(out.iter().all(|v| v.to_bits() == 0));
            let last = (rows - 1) * NANO.hidden;
            h[last] = 1.;
            assert_eq!(project(rate, &w, &h, out), h.len() as u64 - 1);
            let base = (rows - 1) * NANO.latent;
            assert!(out[..base].iter().all(|v| v.to_bits() == 0));
            assert_eq!(out[base..base + 128], [-90.; 128]);
            assert!(out[base + 128..].iter().all(|v| v.to_bits() == 0));
            h[last] = -0.;
        }
    }
}
