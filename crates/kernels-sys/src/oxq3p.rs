//! Fixed-size MiniCPM5 projections. No scalar dispatch.
pub const MATRIX: usize = 4096 * 102;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Format {
    V1,
    G32,
    G64,
}

impl Format {
    pub const fn matrix(self) -> usize {
        match self {
            Self::G32 => 4096 * 106,
            Self::G64 | Self::V1 => MATRIX,
        }
    }
}

#[cfg(draft_asm)]
type Wide = unsafe extern "C" fn(*const u8, *const *const u8, *const *mut f32, usize, usize);
#[cfg(draft_asm)]
type Narrow =
    unsafe extern "C" fn(*const u8, *const u8, *const u8, *mut f32, *mut f32, usize, usize);

#[cfg(draft_asm)]
macro_rules! wide {
    ($($name:ident),+) => {
        unsafe extern "C" {
            $(fn $name(w: *const u8, a: *const *const u8, y: *const *mut f32,
                       groups: usize, blocks: usize);)+
        }
    };
}
#[cfg(draft_asm)]
macro_rules! narrow {
    ($($name:ident),+) => {
        unsafe extern "C" {
            $(fn $name(w: *const u8, a: *const u8, b: *const u8, y: *mut f32,
                       z: *mut f32, groups: usize, blocks: usize);)+
        }
    };
}
#[cfg(draft_asm)]
wide!(
    oxe_oxq3p_four,
    oxe_oxq3p_eight,
    oxe_oxq3p_v2_g32_smmla,
    oxe_oxq3p_v2_g32_four,
    oxe_oxq3p_v2_g32_eight,
    oxe_oxq3p_v2_g64_smmla,
    oxe_oxq3p_v2_g64_four,
    oxe_oxq3p_v2_g64_eight
);
#[cfg(draft_asm)]
narrow!(
    oxe_oxq3p_sdot,
    oxe_oxq3p_smmla,
    oxe_oxq3p_v2_g32_sdot,
    oxe_oxq3p_v2_g64_sdot
);

#[cfg(draft_asm)]
unsafe fn paired(leaf: Wide, w: &[u8], k: usize, a: &[*const u8], y: &[*mut f32]) {
    // 16.5 KiB per worker, shared across projections. Pack once for all
    // output rows so each SMMLA needs just one aligned activation load.
    #[repr(align(16))]
    struct Pairs([[[u8; 528]; 8]; 4]);
    thread_local! {
        static BUFFER: std::cell::RefCell<Pairs> = const {
            std::cell::RefCell::new(Pairs([[[0; 528]; 8]; 4]))
        };
    }
    BUFFER.with_borrow_mut(|scratch| {
        let mut inputs = [std::ptr::null(); 4];
        for (i, &[lo, hi]) in a.as_chunks::<2>().0.iter().enumerate() {
            let dst = &mut scratch.0[i];
            // SAFETY: each input has k/256 complete Q8_K blocks.
            let rows = [lo, hi]
                .map(|ptr| unsafe { std::slice::from_raw_parts(ptr.cast::<[u8; 292]>(), k / 256) });
            for (b, block) in dst[..k / 256].iter_mut().enumerate() {
                for (lane, row) in rows.iter().enumerate() {
                    block[512 + 4 * lane..][..4].copy_from_slice(&row[b][..4]);
                    for (stripe, bytes) in block[..512]
                        .as_chunks_mut::<16>()
                        .0
                        .iter_mut()
                        .zip(row[b][4..260].as_chunks::<8>().0.iter())
                    {
                        stripe[8 * lane..][..8].copy_from_slice(bytes);
                    }
                }
            }
            inputs[i] = dst[0].as_ptr();
        }
        // SAFETY: the selected leaf consumes exactly a.len()/2 initialized
        // streams and writes only the corresponding disjoint output rows.
        unsafe {
            leaf(
                w.as_ptr(),
                inputs.as_ptr(),
                y.as_ptr(),
                1048576 / k / 8,
                k / 256,
            )
        }
    });
}

/// # Safety
/// Same requirements as [project_format].
pub unsafe fn project(w: &[u8], k: usize, a: &[*const u8], y: &[*mut f32]) {
    // SAFETY: forward unchanged caller-owned rows.
    unsafe { project_format(Format::V1, w, k, a, y) }
}

/// # Safety
/// Each activation spans k/256 Q8_K blocks. Each disjoint output owns
/// 1048576/k floats and does not overlap any input.
#[cfg_attr(not(draft_asm), allow(unused_variables))]
pub unsafe fn project_format(format: Format, w: &[u8], k: usize, a: &[*const u8], y: &[*mut f32]) {
    assert!(crate::minicpm5::expert_supported());
    assert!(
        matches!(k, 512 | 2048)
            && w.len() == format.matrix()
            && a.len() == y.len()
            && (1..=16).contains(&a.len())
    );
    #[cfg(draft_asm)]
    {
        let (four, eight, sdot, pair): (Wide, Wide, Narrow, Option<Wide>) = match format {
            Format::V1 => (oxe_oxq3p_four, oxe_oxq3p_eight, oxe_oxq3p_sdot, None),
            Format::G32 => (
                oxe_oxq3p_v2_g32_four,
                oxe_oxq3p_v2_g32_eight,
                oxe_oxq3p_v2_g32_sdot,
                Some(oxe_oxq3p_v2_g32_smmla),
            ),
            Format::G64 => (
                oxe_oxq3p_v2_g64_four,
                oxe_oxq3p_v2_g64_eight,
                oxe_oxq3p_v2_g64_sdot,
                Some(oxe_oxq3p_v2_g64_smmla),
            ),
        };
        let mut i = 0;
        while a.len() - i >= 2 {
            let (leaf, n) = if a.len() - i >= 8 {
                (eight, 8)
            } else if a.len() - i >= 4 {
                (four, 4)
            } else if let Some(leaf) = pair {
                (leaf, 2)
            } else {
                break;
            };
            if pair.is_some() {
                // SAFETY: n is 2, 4 or 8, with complete inputs and outputs.
                unsafe {
                    paired(leaf, w, k, &a[i..i + n], &y[i..i + n]);
                }
            } else {
                // SAFETY: at least n complete rows remain in each pointer table.
                unsafe {
                    leaf(
                        w.as_ptr(),
                        a[i..].as_ptr(),
                        y[i..].as_ptr(),
                        1048576 / k / 8,
                        k / 256,
                    )
                }
            }
            i += n;
        }
        for i in (i..a.len()).step_by(2) {
            let j = (i + 1).min(a.len() - 1);
            let leaf = if i == j { sdot } else { oxe_oxq3p_smmla };
            // SAFETY: checked matrix extent, complete caller-owned rows. The
            // singleton leaf ignores the second activation and output.
            unsafe { leaf(w.as_ptr(), a[i], a[j], y[i], y[j], 1048576 / k / 8, k / 256) }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn native_against_scalar() {
        if !crate::minicpm5::expert_supported() {
            return;
        }
        for format in [Format::V1, Format::G32, Format::G64] {
            let panel = format.matrix() / 512;
            let group = if format == Format::G32 { 32 } else { 64 };
            for k in [512, 2048] {
                let mut seed = 123u32;
                let mut random = || {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    (seed >> 24) as u8
                };
                let mut w: Vec<_> = (0..format.matrix()).map(|_| random()).collect();
                for p in w.chunks_exact_mut(panel) {
                    for h in p[..16].as_chunks_mut::<2>().0 {
                        h.copy_from_slice(&(0x3800u16 + u16::from(random())).to_le_bytes());
                    }
                }
                let mut a: Vec<Vec<_>> = (0..16)
                    .map(|_| (0..k / 256 * 292).map(|_| random()).collect())
                    .collect();
                for lane in &mut a {
                    for b in lane.as_chunks_mut::<292>().0 {
                        b[..4]
                            .copy_from_slice(&((random() as i8 as f32 + 0.5) / 127.).to_le_bytes());
                    }
                }
                let acts: Vec<_> = a.iter().map(|v| v.as_ptr()).collect();
                let rows = 1048576 / k;
                let mut y = vec![vec![0f32; rows]; 16];
                let mut expected = y.clone();
                for (lane, reference) in a.iter().zip(&mut expected) {
                    for (row, out) in reference.iter_mut().enumerate() {
                        for (b, x) in lane.as_chunks::<292>().0.iter().enumerate() {
                            let p = &w[(row / 8 * (k / 256) + b) * panel..];
                            let r = row % 8;
                            let mut sum = 0i32;
                            for j in 0..256 {
                                let off = panel - 768 + 192 * (j / 64) + 8 * r + j % 8;
                                let q = if format == Format::V1 {
                                    let low =
                                        (p[off + 64 + 64 * (j / 32 % 2)] >> (2 * (j / 8 % 4))) & 3;
                                    let sign = (p[off] >> (j / 8 % 8)) & 1;
                                    low as i32 - 4 * sign as i32
                                } else {
                                    let word =
                                        u32::from_be_bytes([0, p[off], p[off + 64], p[off + 128]]);
                                    ((word << (8 + 3 * (j / 8 % 8))) as i32) >> 29
                                };
                                sum += q
                                    * x[4 + j] as i8 as i32
                                    * p[16 + 8 * (j / group) + r] as i8 as i32;
                            }
                            let half = u16::from_le_bytes([p[2 * r], p[2 * r + 1]]);
                            let d = f32::from_bits((u32::from(half) + 112 * 1024) << 13);
                            let act = f32::from_le_bytes(x[..4].try_into().unwrap());
                            *out = (sum as f32).mul_add(d * act, *out);
                        }
                    }
                }
                for t in 1..=16 {
                    for row in &mut y {
                        row.fill(f32::NAN);
                    }
                    let outputs: Vec<_> = y.iter_mut().map(|v| v.as_mut_ptr()).collect();
                    // SAFETY: complete activation rows and distinct output buffers.
                    unsafe {
                        project_format(format, &w, k, &acts[..t], &outputs[..t]);
                    }
                    for (actual, gold) in
                        y[..t].iter().flatten().zip(expected[..t].iter().flatten())
                    {
                        assert_eq!(actual.to_bits(), gold.to_bits(), "{format:?} k={k} t={t}");
                    }
                }
            }
        }
    }
}
