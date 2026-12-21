//! Fixed-size MiniCPM5 projections. No scalar dispatch.
pub const MATRIX: usize = 4096 * 102;

#[cfg(draft_asm)]
unsafe extern "C" {
    fn oxe_oxq3p_four(
        w: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
        groups: usize,
        blocks: usize,
    );
    fn oxe_oxq3p_eight(
        w: *const u8,
        a: *const *const u8,
        y: *const *mut f32,
        groups: usize,
        blocks: usize,
    );
    fn oxe_oxq3p_sdot(
        w: *const u8,
        a: *const u8,
        b: *const u8,
        y: *mut f32,
        z: *mut f32,
        groups: usize,
        blocks: usize,
    );
    fn oxe_oxq3p_smmla(
        w: *const u8,
        a: *const u8,
        b: *const u8,
        y: *mut f32,
        z: *mut f32,
        groups: usize,
        blocks: usize,
    );
}

/// # Safety
/// Each activation spans k/256 Q8_K blocks. Each disjoint output owns
/// 1048576/k floats and does not overlap any input.
#[cfg_attr(not(draft_asm), allow(unused_variables))]
pub unsafe fn project(w: &[u8], k: usize, a: &[*const u8], y: &[*mut f32]) {
    assert!(crate::minicpm5::expert_supported());
    assert!(
        matches!(k, 512 | 2048)
            && w.len() == MATRIX
            && a.len() == y.len()
            && (1..=16).contains(&a.len())
    );
    #[cfg(draft_asm)]
    {
        let mut i = 0;
        while a.len() - i >= 4 {
            let (leaf, n) = if a.len() - i >= 8 {
                (oxe_oxq3p_eight as unsafe extern "C" fn(_, _, _, _, _), 8)
            } else {
                (oxe_oxq3p_four as unsafe extern "C" fn(_, _, _, _, _), 4)
            };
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
            i += n;
        }
        for i in (i..a.len()).step_by(2) {
            let j = (i + 1).min(a.len() - 1);
            let leaf = if i == j {
                oxe_oxq3p_sdot
            } else {
                oxe_oxq3p_smmla
            };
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
        for k in [512, 2048] {
            let mut seed = 123u32;
            let mut random = || {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            };
            let mut w: Vec<_> = (0..MATRIX).map(|_| random()).collect();
            for p in w.as_chunks_mut::<816>().0 {
                for h in p[..16].as_chunks_mut::<2>().0 {
                    h.copy_from_slice(&0x3c00u16.to_le_bytes());
                }
            }
            let mut a: Vec<Vec<_>> = (0..16)
                .map(|_| (0..k / 256 * 292).map(|_| random()).collect())
                .collect();
            for lane in &mut a {
                for b in lane.as_chunks_mut::<292>().0 {
                    b[..4].copy_from_slice(&1f32.to_le_bytes());
                }
            }
            let acts: Vec<_> = a.iter().map(|v| v.as_ptr()).collect();
            let rows = 1048576 / k;
            let mut y = vec![vec![0f32; rows]; 16];
            let mut expected = y.clone();
            for (lane, reference) in a.iter().zip(&mut expected) {
                for (row, out) in reference.iter_mut().enumerate() {
                    for (b, x) in lane.as_chunks::<292>().0.iter().enumerate() {
                        let p = &w[(row / 8 * (k / 256) + b) * 816..];
                        let r = row % 8;
                        let mut sum = 0i32;
                        for j in 0..256 {
                            let off = 48 + 192 * (j / 64) + 8 * r + j % 8;
                            let low = (p[off + 64 + 64 * (j / 32 % 2)] >> (2 * (j / 8 % 4))) & 3;
                            let sign = (p[off] >> (j / 8 % 8)) & 1;
                            let q = low as i32 - 4 * sign as i32;
                            sum +=
                                q * x[4 + j] as i8 as i32 * p[16 + 8 * (j / 64) + r] as i8 as i32;
                        }
                        *out += sum as f32;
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
                    project(&w, k, &acts[..t], &outputs[..t]);
                }
                for (actual, gold) in y[..t].iter().flatten().zip(expected[..t].iter().flatten()) {
                    assert_eq!(actual.to_bits(), gold.to_bits(), "k={k} t={t}");
                }
            }
        }
    }
}
