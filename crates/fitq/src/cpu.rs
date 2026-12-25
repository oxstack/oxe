// SPDX-License-Identifier: MIT
use crate::{activation::Activation128, descriptor::MatrixPlan, Result};
#[derive(Clone, Copy, Debug)]
pub enum Backend {
    Auto,
    Sdot,
    I8mm,
}
#[cfg(target_arch = "aarch64")]
mod native {
    use super::*;
    use crate::{check, code::CodeId, invalid};
    #[repr(C)]
    struct Strip {
        count: usize,
        column_bytes: usize,
        phase_bytes: usize,
        output_bytes: usize,
        denom: i32,
        correction: i32,
    }
    const _: () = assert!(std::mem::size_of::<Strip>() == 40);
    unsafe extern "C" {
        fn fitq_strip_sdot(
            w: *const u8,
            a: *const Activation128,
            out: *mut f32,
            t: usize,
            c: u32,
            k: usize,
            strip: &Strip,
            panel: *mut i32,
        );
        #[cfg(test)]
        fn fitq_sdot(w: *const u8, a: *const i8, y: *mut i32, t: usize, c: CodeId, stride: usize);
        fn fitq_strip_i8mm(
            w: *const u8,
            a: *const Activation128,
            out: *mut f32,
            t: usize,
            c: u32,
            k: usize,
            strip: &Strip,
            panel: *mut i32,
        );
        #[cfg(test)]
        fn fitq_i8mm(w: *const u8, a: *const i8, y: *mut i32, t: usize, c: CodeId, stride: usize);
        fn fitq_scale_ordered(x: *mut f32, scales: *const f32, n: usize, unit: f32);
        fn fitq_scale(x: *mut f32, scales: *const f32, n: usize, unit: f32);
        fn fitq_inverse(x: *mut f32, s: *const u8);
    }
    // Conservative crossovers from repeated full projections on X Plus.
    // Fq6 did not show a sustained advantage at the larger batch sizes.
    fn faster_mm(code: CodeId, t: usize) -> bool {
        match code {
            CodeId::Fq2p5 => t >= 8,
            CodeId::Fq3p5 => t >= 8 || (sched::is_snapdragon() && t >= 4),
            CodeId::T3p5 | CodeId::T4 | CodeId::T5 => sched::is_snapdragon() && t >= 6,
            CodeId::Fq2 | CodeId::Fq3 | CodeId::Fq4 | CodeId::T1p5 => t >= 4,
            // On X Plus the unpaired fifth token still costs more than SDOT.
            CodeId::Fq4p5 | CodeId::Fq5 | CodeId::Fq5p5 | CodeId::Fq6 => t == 4 || t >= 6,
            CodeId::Plain8 => t >= 4,
            _ => false,
        }
    }
    fn use_mm(backend: Backend, t: usize, code: CodeId) -> Result<bool> {
        check(std::arch::is_aarch64_feature_detected!("dotprod"))?;
        let mm = std::arch::is_aarch64_feature_detected!("i8mm");
        match backend {
            Backend::I8mm if !mm => Err(invalid()),
            Backend::I8mm => Ok(true),
            Backend::Auto if mm && faster_mm(code, t) => Ok(true),
            _ => Ok(false),
        }
    }
    #[cfg(test)]
    pub(crate) fn one(
        code: CodeId,
        w: &[u8],
        a: &[Activation128],
        backend: Backend,
    ) -> Result<[[i32; 16]; 16]> {
        check(w.len() == code.spec().tile_bytes && (1..=16).contains(&a.len()))?;
        let mut out = [[0; 16]; 16];
        let mm = use_mm(backend, a.len(), code)?;
        let run = if mm { fitq_i8mm } else { fitq_sdot };
        // SAFETY: exactly one tile, one 16-byte activation per token, T bounded above.
        unsafe {
            run(
                w.as_ptr(),
                a.as_ptr().cast(),
                out.as_mut_ptr().cast(),
                a.len(),
                code,
                16,
            )
        };
        Ok(out)
    }
    #[cfg(test)]
    pub(crate) fn blocks(
        p: MatrixPlan,
        w: &[u8],
        a: &[Activation128],
        backend: Backend,
        visit: impl FnMut(usize, usize, usize, &[i32; 16]),
    ) -> Result<()> {
        strip(p, w, a, backend, 0..p.n, visit)
    }
    #[cfg(test)]
    fn strip(
        p: MatrixPlan,
        w: &[u8],
        a: &[Activation128],
        backend: Backend,
        cols: std::ops::Range<usize>,
        mut visit: impl FnMut(usize, usize, usize, &[i32; 16]),
    ) -> Result<()> {
        check(p.bytes()? == w.len() && p.k.is_multiple_of(128))?;
        let nb = p.k / 128;
        let t = a.len() / nb;
        check((1..=16).contains(&t) && a.len() == nb * t)?;
        let mm = use_mm(backend, t, p.code)?;
        let run = if mm { fitq_i8mm } else { fitq_sdot };
        // Fixed 8 KiB panel. At decode this streams 128 adjacent tiles per phase.
        let mut panel = [[0i32; 16]; 128];
        let width = panel.len() / t;
        for b in 0..nb {
            for start in (cols.start / 16..cols.end / 16).step_by(width) {
                let count = (cols.end / 16 - start).min(width);
                let partial = &mut panel[..count * t];
                partial.fill([0; 16]);
                for phase in 0..8 {
                    for (i, rows) in partial.chunks_exact_mut(t).enumerate() {
                        let off = p.tile(start + i, b * 8 + phase);
                        // SAFETY: checked full matrix extent and tile grid, plain8 uses K stride.
                        // Block-major layout guarantees T consecutive 136-byte structs and
                        // phase*16+16 <= 128. Each kernel updates exactly T rows of 16 i32.
                        unsafe {
                            run(
                                w[off..].as_ptr(),
                                a.as_ptr().add(b * t).cast::<i8>().add(phase * 16),
                                rows.as_mut_ptr().cast(),
                                t,
                                p.code,
                                p.k,
                            )
                        };
                    }
                }
                for (i, rows) in partial.chunks_exact(t).enumerate() {
                    for (token, row) in rows[..t].iter().enumerate() {
                        visit(b, token, (start + i) * 16, row);
                    }
                }
            }
        }
        Ok(())
    }
    pub(super) fn project<const HMX_ORDER: bool>(
        start: usize,
        len: usize,
        m: &Projection<'_>,
        a: &[Activation128],
        out: &mut [f32],
        backend: Backend,
        validated: Option<&ValidatedScales<'_>>,
    ) -> Result<()> {
        let p = m.plan;
        check(p.bytes()? == m.weights.len() && p.k.is_multiple_of(128))?;
        let t = a.len() / (p.k / 128);
        check(
            (1..=16).contains(&t)
                && a.len() == (p.k / 128) * t
                && len > 0
                && start <= p.n
                && len <= p.n - start
                && start.is_multiple_of(16)
                && len.is_multiple_of(16)
                && len.checked_mul(t) == Some(out.len())
                && m.scales.len() == p.n
                && (validated.is_some_and(|v| std::ptr::eq(v.values(), m.scales))
                    || m.scales[start..start + len]
                        .iter()
                        .all(|s| s.is_finite() && *s != 0.))
                && m.out_signs.is_none_or(|s| {
                    start.is_multiple_of(128)
                        && len.is_multiple_of(128)
                        && p.n.is_multiple_of(128)
                        && s.len() == p.n / 8
                }),
        )?;
        check(
            a.iter()
                .all(|x| x.scale.is_finite() && x.scale > 0. && (-16384..=16384).contains(&x.sum)),
        )?;
        let spec = p.code.spec();
        // SyAv has a 1/256 centre. A doubled integer would lose 7 bits.
        let denom = if spec.centre * 2.0 == (spec.centre * 2.0).trunc() {
            2
        } else {
            256
        };
        let correction = ((spec.offset as f32 - spec.centre) * denom as f32) as i32;
        check(a.len() == t * (p.k / 128))?;
        let run = if use_mm(backend, t, p.code)? {
            fitq_strip_i8mm
        } else {
            fitq_strip_sdot
        };
        // Grouped dispatch entries gather a tile from the original row base.
        let grouped = p.order == crate::descriptor::TileOrder::Grouped32;
        let dispatch = match (grouped, p.code) {
            (true, CodeId::T1p5) => 18,
            (true, CodeId::T2) => 19,
            (true, CodeId::T2p5) => 20,
            _ => p.code as u32,
        };
        let (column_bytes, phase_bytes) = if grouped {
            (p.k / 16 * spec.tile_bytes, 0)
        } else if p.code == CodeId::Plain8 {
            (16 * p.k, 16)
        } else if p.order == crate::descriptor::TileOrder::InputMajor {
            (spec.tile_bytes, p.n / 16 * spec.tile_bytes)
        } else {
            (p.k / 16 * spec.tile_bytes, spec.tile_bytes)
        };
        out.fill(0.);
        // Assembly writes each scratch row before the epilogue reads it.
        let mut panel = [std::mem::MaybeUninit::<[i32; 16]>::uninit(); 128];
        let width = panel.len() / t;
        for col in (0..len / 16).step_by(width) {
            let strip = Strip {
                count: width.min(len / 16 - col),
                column_bytes,
                phase_bytes,
                output_bytes: len * 4,
                denom,
                correction,
            };
            let off = p.tile(start / 16 + col, 0);
            // SAFETY: the validated tile grid spans the full weight slice. Each
            // of K/128 blocks reads T contiguous activations and uses count*T
            // scratch rows. Each output row has len/16 complete tiles.
            unsafe {
                run(
                    m.weights[off..].as_ptr(),
                    a.as_ptr(),
                    out[col * 16..].as_mut_ptr(),
                    t,
                    dispatch,
                    p.k,
                    &strip,
                    panel.as_mut_ptr().cast(),
                )
            };
        }
        for row in out.chunks_exact_mut(len) {
            if HMX_ORDER {
                // SAFETY: both slices span len lanes, a positive multiple of 16.
                unsafe {
                    fitq_scale_ordered(row.as_mut_ptr(), m.scales[start..].as_ptr(), len, p.unit)
                };
            } else {
                // SAFETY: both slices have N lanes, a positive multiple of 16.
                unsafe { fitq_scale(row.as_mut_ptr(), m.scales[start..].as_ptr(), len, p.unit) };
            }
            if let Some(signs) = m.out_signs {
                for (x, s) in row
                    .as_chunks_mut::<128>()
                    .0
                    .iter_mut()
                    .zip(signs[start / 8..].as_chunks::<16>().0)
                {
                    // SAFETY: complete 128-lane block and corresponding 16 sign bytes.
                    unsafe { fitq_inverse(x.as_mut_ptr(), s.as_ptr()) };
                }
            }
        }
        Ok(())
    }
}
#[cfg(all(test, target_arch = "aarch64"))]
pub(crate) use native::{blocks, one};
pub struct Projection<'a> {
    pub plan: MatrixPlan,
    pub weights: &'a [u8],
    pub scales: &'a [f32],
    pub out_signs: Option<&'a [u8]>,
}
impl Projection<'_> {
    /// Block-major A8 input, token-major FP32 output. No scalar decoder is linked.
    pub fn project(&self, a: &[Activation128], out: &mut [f32], backend: Backend) -> Result<()> {
        self.project_range(0, self.plan.n, a, out, backend)
    }
    /// Native A8 projection with the strict Hexagon scaling order for wide FQ6 layers.
    #[cfg(target_arch = "aarch64")]
    pub fn project_hexagon_order(
        &self,
        start: usize,
        len: usize,
        a: &[Activation128],
        out: &mut [f32],
        backend: Backend,
    ) -> Result<()> {
        crate::check(self.plan.code == crate::code::CodeId::Fq6)?;
        native::project::<true>(start, len, self, a, out, backend, None)
    }

    /// Compact token-major output for a complete set of aligned output tiles.
    pub fn project_range(
        &self,
        start: usize,
        len: usize,
        a: &[Activation128],
        out: &mut [f32],
        backend: Backend,
    ) -> Result<()> {
        #[cfg(target_arch = "aarch64")]
        {
            native::project::<false>(start, len, self, a, out, backend, None)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (start, len, a, out, backend);
            Err(crate::invalid())
        }
    }
}

/// Proof tied to an immutable scale slice. Other slices still take the
/// ordinary validation path even if they have the same length.
pub struct ValidatedScales<'a>(std::borrow::Cow<'a, [f32]>);
impl<'a> ValidatedScales<'a> {
    pub fn positive(scales: &'a [f32]) -> Result<Self> {
        crate::check(scales.iter().all(|&s| s.is_normal() && s > 0.))?;
        Ok(Self(scales.into()))
    }
    pub fn values(&self) -> &[f32] {
        &self.0
    }
    pub fn owned(scales: Vec<f32>) -> Result<Self> {
        crate::check(scales.iter().all(|&s| s.is_normal() && s > 0.))?;
        Ok(Self(scales.into()))
    }
    pub fn project_range(
        &self,
        p: &Projection<'_>,
        start: usize,
        a: &[Activation128],
        out: &mut [f32],
        backend: Backend,
    ) -> Result<()> {
        let blocks = p.plan.k / 128;
        let t = a.len().checked_div(blocks).ok_or_else(crate::invalid)?;
        let len = out.len().checked_div(t).ok_or_else(crate::invalid)?;
        #[cfg(target_arch = "aarch64")]
        {
            native::project::<false>(start, len, p, a, out, backend, Some(self))
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            p.project_range(start, len, a, out, backend)
        }
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn scale_proof_is_bound_to_slice() {
    use crate::{code::CodeId, descriptor::TileOrder};
    let plan = MatrixPlan {
        code: CodeId::Fq6,
        k: 128,
        n: 16,
        order: TileOrder::InputMajor,
        unit: 1.,
    };
    let scales = [1.; 16];
    let proof = ValidatedScales::positive(&scales).unwrap();
    let mut bad = scales;
    bad[1] = f32::NAN;
    assert!(ValidatedScales::positive(&bad).is_err());
    let mut p = Projection {
        plan,
        weights: &vec![0; plan.bytes().unwrap()],
        scales: &scales,
        out_signs: None,
    };
    let a = [Activation128::prepare(&[1.; 128], None).unwrap()];
    let mut out = [0.; 16];
    proof
        .project_range(&p, 0, &a, &mut out, Backend::Sdot)
        .unwrap();
    p.scales = &bad;
    assert!(proof
        .project_range(&p, 0, &a, &mut out, Backend::Sdot)
        .is_err());
    assert!(p.project(&a, &mut out, Backend::Sdot).is_err());
}

#[test]
#[cfg(target_arch = "aarch64")]
fn fq6_hexagon_order_rounds_after_unit_before_row_scale() {
    use crate::{code::CodeId, descriptor::TileOrder};
    let plan = MatrixPlan {
        code: CodeId::Fq6,
        k: 256,
        n: 128,
        order: TileOrder::InputMajor,
        unit: CodeId::Fq6.spec().unit,
    };
    let weights: Vec<_> = (0..plan.bytes().unwrap())
        .map(|i| (i * 53 + i / 17) as u8)
        .collect();
    let scales: [f32; 128] = std::array::from_fn(|i| (i + 1) as f32 / 131.);
    let a: Vec<_> = (0..32)
        .map(|b| {
            let x = std::array::from_fn(|i| ((i + b * 7) % 31) as f32 - 15.);
            Activation128::prepare(&x, None).unwrap()
        })
        .collect();
    let p = Projection {
        plan,
        weights: &weights,
        scales: &scales,
        out_signs: None,
    };
    let raw = Projection {
        plan: MatrixPlan { unit: 1., ..plan },
        scales: &[1.; 128],
        ..p
    };
    let mut reference = vec![0.; 16 * 128];
    raw.project(&a, &mut reference, Backend::Sdot).unwrap();
    let mut ordered = vec![0.; reference.len()];
    p.project_hexagon_order(0, 128, &a, &mut ordered, Backend::Sdot)
        .unwrap();
    let mut different = false;
    for (i, (&x, &y)) in reference.iter().zip(&ordered).enumerate() {
        let scale = scales[i % 128];
        assert_eq!(y.to_bits(), ((x * plan.unit) * scale).to_bits());
        different |= y.to_bits() != (x * (plan.unit * scale)).to_bits();
    }
    assert!(different);
}
