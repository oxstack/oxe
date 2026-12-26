//! Standalone kernel and oracle for cross-architecture parity tests.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Rate {
    Two = 4,
    TwoAndHalf = 5,
    Three = 6,
    ThreeAndHalf = 7,
}

impl Rate {
    pub(super) const ALL: [Self; 4] =
        [Self::Two, Self::TwoAndHalf, Self::Three, Self::ThreeAndHalf];
    pub(crate) fn bytes(self) -> usize {
        self as usize * 8
    }
    pub(crate) fn tile(self) -> usize {
        8 + 4 * self.bytes()
    }
    pub(crate) const fn levels(self) -> [i8; 32] {
        let base = match self {
            Self::Two => [-90, -60, -34, -11, 11, 34, 60, 90, 0, 0, 0, 0, 0, 0, 0, 0],
            Self::TwoAndHalf => [
                -90, -60, -34, -11, 11, 34, 60, 90, -112, -74, -47, -22, 0, 22, 47, 74,
            ],
            Self::Three | Self::ThreeAndHalf => [
                -112, -90, -74, -60, -47, -34, -22, -11, 0, 11, 22, 34, 47, 60, 74, 90,
            ],
        };
        // The fourth bit on odd steps selects the interstitial levels.
        // The low bit still selects the next state, including on wide steps.
        let extra = [
            -101, -82, -67, -54, -41, -28, -16, -5, 5, 16, 28, 41, 54, 67, 82, 108,
        ];
        let mut table = [0; 32];
        let mut i = 0;
        while i < 16 {
            table[i] = base[i];
            table[16 + i] = extra[i];
            i += 1;
        }
        table
    }
    pub(super) fn branches(self, t: usize) -> usize {
        1 << ((self as usize + t % 2) / 2)
    }
}

#[cfg(qsa_asm)]
mod arm {
    type Kernel = unsafe extern "C" fn(*const u8, *const i8, *mut i32, *const i8);
    macro_rules! symbols {
        ($($name:ident),*) => {
            unsafe extern "C" {
                $(fn $name(w: *const u8, x: *const i8, y: *mut i32, l: *const i8);)*
            }
            pub(super) const TABLE: [Kernel; 12] = [$($name),*];
        };
    }
    symbols!(
        oxe_qwen4_stq_1_4,
        oxe_qwen4_stq_1_5,
        oxe_qwen4_stq_1_6,
        oxe_qwen4_stq_1_7,
        oxe_qwen4_stq_4_4,
        oxe_qwen4_stq_4_5,
        oxe_qwen4_stq_4_6,
        oxe_qwen4_stq_4_7,
        oxe_qwen4_stq_8_4,
        oxe_qwen4_stq_8_5,
        oxe_qwen4_stq_8_6,
        oxe_qwen4_stq_8_7
    );
    // Each index is a window of the packed low plane. Bit 0 carries
    // state, bits 2..3 the current pair and bit 1 the optional high bit.
    const fn windows(rate: super::Rate) -> [i8; 32] {
        let levels = rate.levels();
        let mut table = [0; 32];
        let mut i = 0;
        while i < 32 {
            let high = if matches!(rate, super::Rate::Two) {
                0
            } else {
                (i & 2) << 2
            };
            table[i] = levels[(i & 16) | high | ((i & 12) >> 1) | (i & 1)];
            i += 1;
        }
        table
    }

    pub(super) static WINDOWS: [[i8; 32]; 4] = [
        windows(super::Rate::Two),
        windows(super::Rate::TwoAndHalf),
        windows(super::Rate::Three),
        windows(super::Rate::ThreeAndHalf),
    ];

    type Rows = unsafe extern "C" fn(*const u8, *const i8, *mut f32, *const i8, *const f32, usize);
    macro_rules! row_symbols {
        ($($name:ident),*) => {
            unsafe extern "C" {
                $(fn $name(w: *const u8, x: *const i8, y: *mut f32, l: *const i8,f:*const f32,n:usize);)*
            }
            pub(super) const ROWS: [Rows; 32] = [$($name),*];
        };
    }
    row_symbols!(
        oxe_qwen4_rows_1_4,
        oxe_qwen4_rows_1_5,
        oxe_qwen4_rows_1_6,
        oxe_qwen4_rows_1_7,
        oxe_qwen4_rows_2_4,
        oxe_qwen4_rows_2_5,
        oxe_qwen4_rows_2_6,
        oxe_qwen4_rows_2_7,
        oxe_qwen4_rows_3_4,
        oxe_qwen4_rows_3_5,
        oxe_qwen4_rows_3_6,
        oxe_qwen4_rows_3_7,
        oxe_qwen4_rows_4_4,
        oxe_qwen4_rows_4_5,
        oxe_qwen4_rows_4_6,
        oxe_qwen4_rows_4_7,
        oxe_qwen4_rows_5_4,
        oxe_qwen4_rows_5_5,
        oxe_qwen4_rows_5_6,
        oxe_qwen4_rows_5_7,
        oxe_qwen4_rows_6_4,
        oxe_qwen4_rows_6_5,
        oxe_qwen4_rows_6_6,
        oxe_qwen4_rows_6_7,
        oxe_qwen4_rows_7_4,
        oxe_qwen4_rows_7_5,
        oxe_qwen4_rows_7_6,
        oxe_qwen4_rows_7_7,
        oxe_qwen4_rows_8_4,
        oxe_qwen4_rows_8_5,
        oxe_qwen4_rows_8_6,
        oxe_qwen4_rows_8_7
    );
}

fn symbol(rate: Rate, w: &[u8], i: usize, t: usize) -> usize {
    let lo = (w[16 * (t / 4) + i] >> (2 * (t % 4))) & 3;
    let hi = match rate {
        Rate::Two => 0,
        Rate::TwoAndHalf if t.is_multiple_of(2) => 0,
        Rate::TwoAndHalf => w[32 + i % 8] >> (t / 2 + 4 * (i / 8)),
        Rate::Three | Rate::ThreeAndHalf => w[32 + i] >> t,
    };
    let top = if rate == Rate::ThreeAndHalf && t % 2 == 1 {
        (w[48 + i % 8] >> (t / 2 + 4 * (i / 8))) & 1
    } else {
        0
    };
    (lo | ((hi & 1) << 2) | (top << 3)) as usize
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

pub(super) fn reference(rate: Rate, w: &[u8], x: &[[i8; 32]], out: &mut [[i32; 4]]) {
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
    assert!(matches!(x.len(), 1 | 4 | 8));
    #[cfg(qsa_asm)]
    if std::arch::is_aarch64_feature_detected!("dotprod") {
        let kernel = arm::TABLE[x.len() / 4 * 4 + rate as usize - 4];
        // SAFETY: checked complete tile, M input/output arrays and 32 LUT entries.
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

#[cfg(qsa_asm)]
pub(super) fn rows<const M: usize>(
    rate: Rate,
    w: &[u8],
    q: &[[i8; 32]],
    factors: &[f32],
    out: &mut [[f32; 4]; M],
) {
    let tiles = w.len() / rate.tile();
    assert!((1..=8).contains(&M) && matches!(tiles, 4 | 16));
    assert!(q.len() >= tiles * 4 * M && factors.len() >= tiles * 4 * M);
    let kernel = arm::ROWS[(M - 1) * 4 + rate as usize - 4];
    // SAFETY: complete four-row group, four M-wide Q8 blocks per tile,
    // matched scale arrays and M output vectors. Caller checked dotprod.
    unsafe {
        kernel(
            w.as_ptr(),
            q.as_ptr().cast(),
            out.as_mut_ptr().cast(),
            arm::WINDOWS[rate as usize - 4].as_ptr(),
            factors.as_ptr(),
            tiles,
        )
    }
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
    for rate in Rate::ALL {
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
