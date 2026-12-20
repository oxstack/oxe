//! Standalone kernel and oracle for cross-architecture parity tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Rate {
    Two = 4,
    TwoAndHalf = 5,
    Three = 6,
}

impl Rate {
    pub(crate) fn bytes(self) -> usize {
        self as usize * 8
    }
    pub(crate) fn tile(self) -> usize {
        8 + 4 * self.bytes()
    }
    pub(crate) fn levels(self) -> [i8; 16] {
        match self {
            Self::Two => [-90, -60, -34, -11, 11, 34, 60, 90, 0, 0, 0, 0, 0, 0, 0, 0],
            Self::TwoAndHalf => [
                -90, -60, -34, -11, 11, 34, 60, 90, -112, -74, -47, -22, 0, 22, 47, 74,
            ],
            Self::Three => [
                -112, -90, -74, -60, -47, -34, -22, -11, 0, 11, 22, 34, 47, 60, 74, 90,
            ],
        }
    }
    pub(crate) fn wide(self, t: usize) -> bool {
        self == Self::Three || self == Self::TwoAndHalf && t % 2 == 1
    }
}

#[cfg(all(
    nemo_stq_asm,
    not(feature = "portable-stq"),
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "macos"),
    target_endian = "little"
))]
mod arm {
    // The projection uses the same block macro as the standalone tile.
    #[cfg(target_os = "macos")]
    std::arch::global_asm!(".set OXE_DARWIN, 1");
    std::arch::global_asm!(
        include_str!("../../csrc/oxe_stq_arm64.S"),
        include_str!("../../csrc/oxe_stq_rows_arm64.S"),
        include_str!("../../csrc/oxe_stq_wide_arm64.S"),
        include_str!("../../csrc/oxe_stq_verify_arm64.S"),
        options(raw)
    );
    pub(super) type Matrix = unsafe extern "C" fn(
        *const u8,
        *const i8,
        *mut f32,
        *const i8,
        *const f32,
        usize,
        usize,
        usize,
    );
    macro_rules! mat_symbols {
        ($table:ident, $n:expr, $($name:ident),*) => {
            unsafe extern "C" {
                $(fn $name(w: *const u8, q: *const i8, out: *mut f32, levels: *const i8, factors: *const f32, tiles: usize, groups: usize, out_stride: usize);)*
            }
            pub(super) const $table: [Matrix; $n] = [$($name),*];
        };
    }
    mat_symbols!(
        MAT_G1,
        24,
        oxe_stq_mat_g1_1_4,
        oxe_stq_mat_g1_1_5,
        oxe_stq_mat_g1_1_6,
        oxe_stq_mat_g1_2_4,
        oxe_stq_mat_g1_2_5,
        oxe_stq_mat_g1_2_6,
        oxe_stq_mat_g1_3_4,
        oxe_stq_mat_g1_3_5,
        oxe_stq_mat_g1_3_6,
        oxe_stq_mat_g1_4_4,
        oxe_stq_mat_g1_4_5,
        oxe_stq_mat_g1_4_6,
        oxe_stq_mat_g1_5_4,
        oxe_stq_mat_g1_5_5,
        oxe_stq_mat_g1_5_6,
        oxe_stq_mat_g1_6_4,
        oxe_stq_mat_g1_6_5,
        oxe_stq_mat_g1_6_6,
        oxe_stq_mat_g1_7_4,
        oxe_stq_mat_g1_7_5,
        oxe_stq_mat_g1_7_6,
        oxe_stq_mat_g1_8_4,
        oxe_stq_mat_g1_8_5,
        oxe_stq_mat_g1_8_6
    );
    mat_symbols!(
        MAT_G2,
        9,
        oxe_stq_mat_g2_2_4,
        oxe_stq_mat_g2_2_5,
        oxe_stq_mat_g2_2_6,
        oxe_stq_mat_g2_3_4,
        oxe_stq_mat_g2_3_5,
        oxe_stq_mat_g2_3_6,
        oxe_stq_mat_g2_4_4,
        oxe_stq_mat_g2_4_5,
        oxe_stq_mat_g2_4_6
    );
    type Kernel = unsafe extern "C" fn(*const u8, *const i8, *mut i32, *const i8);
    macro_rules! symbols {
        ($($name:ident),*) => {
            unsafe extern "C" {
                $(fn $name(w: *const u8, x: *const i8, y: *mut i32, l: *const i8);)*
            }
            pub(super) const TABLE: [Kernel; 24] = [$($name),*];
        };
    }
    #[cfg(test)]
    pub(super) type Rows =
        unsafe extern "C" fn(*const u8, *const i8, *mut f32, *const i8, *const f32, usize, usize);
    #[cfg(test)]
    macro_rules! row_symbols {
        ($($name:ident),*) => {
            unsafe extern "C" {
                $(fn $name(w: *const u8, x: *const i8, out: *mut f32, levels: *const i8, factors: *const f32, tiles: usize, stride: usize);)*
            }
            pub(super) const ROWS: [Rows; 9] = [$($name),*];
        };
    }
    #[cfg(test)]
    row_symbols!(
        oxe_stq_rows_1_4,
        oxe_stq_rows_1_5,
        oxe_stq_rows_1_6,
        oxe_stq_rows_4_4,
        oxe_stq_rows_4_5,
        oxe_stq_rows_4_6,
        oxe_stq_rows_8_4,
        oxe_stq_rows_8_5,
        oxe_stq_rows_8_6
    );
    symbols!(
        oxe_stq_1_4,
        oxe_stq_1_5,
        oxe_stq_1_6,
        oxe_stq_2_4,
        oxe_stq_2_5,
        oxe_stq_2_6,
        oxe_stq_3_4,
        oxe_stq_3_5,
        oxe_stq_3_6,
        oxe_stq_4_4,
        oxe_stq_4_5,
        oxe_stq_4_6,
        oxe_stq_5_4,
        oxe_stq_5_5,
        oxe_stq_5_6,
        oxe_stq_6_4,
        oxe_stq_6_5,
        oxe_stq_6_6,
        oxe_stq_7_4,
        oxe_stq_7_5,
        oxe_stq_7_6,
        oxe_stq_8_4,
        oxe_stq_8_5,
        oxe_stq_8_6
    );
}

#[cfg(all(
    test,
    target_arch = "aarch64",
    any(target_os = "linux", target_os = "macos"),
    target_endian = "little",
    not(feature = "portable-stq")
))]
pub(super) fn uses_native_asm(m: usize) -> bool {
    #[cfg(nemo_stq_asm)]
    {
        (1..=8).contains(&m) && std::arch::is_aarch64_feature_detected!("dotprod")
    }
    #[cfg(not(nemo_stq_asm))]
    {
        let _ = m;
        false
    }
}

#[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
pub(crate) fn multiply<const M: usize>(
    rate: Rate,
    w: &[u8],
    cols: usize,
    q: &[[i8; 32]],
    factors: &[f32],
    dst: &mut [f32],
) {
    multiply_with_stride::<M>(rate, w, cols, q, factors, dst, dst.len() / M)
}

#[cfg(all(nemo_stq_asm, not(feature = "portable-stq")))]
#[inline(always)]
pub(super) fn multiply_with_stride<const M: usize>(
    rate: Rate,
    w: &[u8],
    cols: usize,
    q: &[[i8; 32]],
    factors: &[f32],
    dst: &mut [f32],
    row_stride: usize,
) {
    assert!((1..=8).contains(&M) && cols > 0 && cols.is_multiple_of(128));
    let tiles = cols / 128;
    let blocks = tiles * 4 * M;
    assert!(q.len() >= blocks && factors.len() >= blocks);
    let group_bytes = tiles.checked_mul(rate.tile()).unwrap();
    let groups = w.chunks_exact(group_bytes);
    let ngroups = groups.len();
    assert!(groups.remainder().is_empty() && row_stride >= ngroups * 4);
    assert!(dst.len() >= (M - 1) * row_stride + ngroups * 4);
    let stride = row_stride * size_of::<f32>();
    let levels = rate.levels();
    let kernel = if (2..=4).contains(&M) && ngroups >= 2 {
        arm::MAT_G2[(M - 2) * 3 + rate as usize - 4]
    } else {
        arm::MAT_G1[(M - 1) * 3 + rate as usize - 4]
    };
    // SAFETY: caller checked dotprod, complete group tiles, M*blocks Q8 inputs
    // and factors, and disjoint destination rows spanning at least ngroups*4 floats.
    unsafe {
        kernel(
            w.as_ptr(),
            q.as_ptr().cast(),
            dst.as_mut_ptr(),
            levels.as_ptr(),
            factors.as_ptr(),
            tiles,
            ngroups,
            stride,
        );
    }
}

#[cfg(all(test, nemo_stq_asm, not(feature = "portable-stq")))]
#[allow(clippy::too_many_arguments)]
pub(super) fn test_mat_variant<const M: usize>(
    variant: usize,
    rate: Rate,
    w: &[u8],
    cols: usize,
    q: &[[i8; 32]],
    factors: &[f32],
    dst: &mut [f32],
    row_stride: usize,
) {
    let tiles = cols / 128;
    let ngroups = w.len() / (tiles * rate.tile());
    let stride = row_stride * size_of::<f32>();
    let levels = rate.levels();
    let kernel = match variant {
        0 => arm::MAT_G1[(M - 1) * 3 + rate as usize - 4],
        1 if (2..=4).contains(&M) => arm::MAT_G2[(M - 2) * 3 + rate as usize - 4],
        _ => unreachable!(),
    };
    unsafe {
        kernel(
            w.as_ptr(),
            q.as_ptr().cast(),
            dst.as_mut_ptr(),
            levels.as_ptr(),
            factors.as_ptr(),
            tiles,
            ngroups,
            stride,
        );
    }
}

#[cfg(all(test, nemo_stq_asm, not(feature = "portable-stq")))]
pub(super) fn test_rows_orig<const M: usize>(
    rate: Rate,
    w: &[u8],
    cols: usize,
    q: &[[i8; 32]],
    factors: &[f32],
    dst: &mut [f32],
) {
    let tiles = cols / 128;
    let group_bytes = tiles * rate.tile();
    let stride = dst.len() / M * size_of::<f32>();
    let kernel = arm::ROWS[M / 4 * 3 + rate as usize - 4];
    let levels = rate.levels();
    for (i, group) in w.chunks_exact(group_bytes).enumerate() {
        unsafe {
            kernel(
                group.as_ptr(),
                q.as_ptr().cast(),
                dst[i * 4..].as_mut_ptr(),
                levels.as_ptr(),
                factors.as_ptr(),
                tiles,
                stride,
            );
        }
    }
}

fn symbol(rate: Rate, w: &[u8], i: usize, t: usize) -> usize {
    let lo = (w[16 * (t / 4) + i] >> (2 * (t % 4))) & 3;
    let hi = match rate {
        Rate::Two => 0,
        Rate::TwoAndHalf if t.is_multiple_of(2) => 0,
        Rate::TwoAndHalf => w[32 + i % 8] >> (t / 2 + 4 * (i / 8)),
        Rate::Three => w[32 + i] >> t,
    };
    (lo | ((hi & 1) << 2)) as usize
}

pub(crate) fn decode(rate: Rate, w: &[u8], mut visit: impl FnMut(usize, usize, i8)) {
    let lut = rate.levels();
    for i in 0..16 {
        let mut state = 0;
        for t in 0..8 {
            let q = symbol(rate, w, i, t);
            visit(i / 4, t * 4 + i % 4, lut[2 * q + state]);
            state = q & 1;
        }
    }
}

fn reference(rate: Rate, w: &[u8], x: &[[i8; 32]], out: &mut [[i32; 4]]) {
    out.fill([0; 4]);
    decode(rate, w, |r, c, v| {
        for (y, a) in out.iter_mut().zip(x) {
            y[r] += v as i32 * a[c] as i32;
        }
    });
}

/// Integer tile primitive. Each output row contains four independent sums.
#[inline(always)]
pub fn dot(rate: Rate, w: &[u8], x: &[[i8; 32]], out: &mut [[i32; 4]]) {
    assert_eq!(w.len(), rate.bytes());
    assert_eq!(x.len(), out.len());
    assert!((1..=8).contains(&x.len()));
    #[cfg(all(
        nemo_stq_asm,
        not(feature = "portable-stq"),
        target_arch = "aarch64",
        any(target_os = "linux", target_os = "macos"),
        target_endian = "little"
    ))]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        let kernel = arm::TABLE[(x.len() - 1) * 3 + rate as usize - 4];
        // SAFETY: checked complete tile, M input/output arrays and 16 LUT entries.
        unsafe {
            kernel(
                w.as_ptr(),
                x.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                rate.levels().as_ptr(),
            )
        }
        return;
    }
    reference(rate, w, x, out)
}

#[test]
fn tile_parity() {
    fn random(seed: &mut u32) -> u8 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 17;
        *seed ^= *seed << 5;
        *seed as u8
    }
    let mut seed = 1;
    for rate in [Rate::Two, Rate::TwoAndHalf, Rate::Three] {
        for m in [1, 4, 8] {
            for _ in 0..10000 {
                let w: Vec<_> = (0..rate.bytes()).map(|_| random(&mut seed)).collect();
                let x: Vec<[i8; 32]> = (0..m)
                    .map(|_| std::array::from_fn(|_| random(&mut seed) as i8))
                    .collect();
                let mut a = vec![[0; 4]; m];
                let mut b = a.clone();
                reference(rate, &w, &x, &mut a);
                dot(rate, &w, &x, &mut b);
                assert_eq!(a, b);
            }
        }
    }
}

#[test]
#[ignore = "native single-core tile timings"]
fn bench_tiles() {
    use std::{hint::black_box, time::Instant};
    const TILES: usize = 1024 * 3072 / 128;
    for rate in [Rate::Two, Rate::TwoAndHalf, Rate::Three] {
        let weights = vec![133; TILES * rate.bytes()];
        for m in [1, 4, 8] {
            let x = vec![[5i8; 32]; m];
            let mut out = vec![[0; 4]; m];
            let mut times = [0; 55];
            for time in &mut times {
                let start = Instant::now();
                for w in weights.chunks_exact(rate.bytes()) {
                    dot(rate, w, &x, black_box(&mut out));
                }
                *time = start.elapsed().as_nanos();
            }
            times.sort_unstable();
            println!(
                "{rate:?} M{m} {:.3} ns/tile",
                times[27] as f64 / TILES as f64
            );
        }
    }
}
