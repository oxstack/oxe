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
        up: *const u8,
        blocks: usize,
        accumulate: usize,
    }
    const _: () = assert!(std::mem::size_of::<Strip>() == 64);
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
    fn faster_mm(code: CodeId, t: usize) -> bool {
        // X Elite, three full projection shapes. The duplicated odd row at
        // M5 loses to the inlined SDOT banks on the three wider codes.
        if sched::placement::calibrated_x_elite() && CodeId::RCO.contains(&code) {
            return t >= 4
                && !(t == 5 && matches!(code, CodeId::Fq3p5 | CodeId::Fq4 | CodeId::Fq6));
        }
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
    fn validate(
        start: usize,
        len: usize,
        m: &Projection<'_>,
        a: &[Activation128],
        validated: Option<&ValidatedScales<'_>>,
    ) -> Result<usize> {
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
        Ok(t)
    }

    // 128 KiB of integer partials plus up to 8 metadata bytes per row.
    // Static TLS avoids both first-use allocation and large worker stack frames.
    const PARTIAL_ROWS: usize = 2048;
    const PANEL_ROWS: usize = PARTIAL_ROWS + PARTIAL_ROWS / 8;
    thread_local! {
        static PANEL: std::cell::RefCell<[[i32; 16]; PANEL_ROWS]> =
            const { std::cell::RefCell::new([[0; 16]; PANEL_ROWS]) };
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
        let t = validate(start, len, m, a, validated)?;
        check(len.checked_mul(t) == Some(out.len()))?;
        strips(start, m, None, a, out, backend)?;
        finish::<HMX_ORDER>(start, len, m, out);
        Ok(())
    }

    fn strips(
        start: usize,
        m: &Projection<'_>,
        up: Option<&Projection<'_>>,
        a: &[Activation128],
        out: &mut [f32],
        backend: Backend,
    ) -> Result<()> {
        let p = m.plan;
        let t = a.len() / (p.k / 128);
        let len = out.len() / t;
        let spec = p.code.spec();
        // SyAv has a 1/256 centre. A doubled integer would lose 7 bits.
        let denom = if spec.centre * 2.0 == (spec.centre * 2.0).trunc() {
            2
        } else {
            256
        };
        let correction = ((spec.offset as f32 - spec.centre) * denom as f32) as i32;
        check(
            a.iter()
                .all(|x| x.scale.is_finite() && x.scale > 0. && (-16384..=16384).contains(&x.sum)),
        )?;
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
        // Each gate/up pair must fit in a single strip.
        // Ordinary strips target at most 128 KiB of integer partials.
        let width = if up.is_some() {
            len / 16
        } else {
            (PARTIAL_ROWS / a.len()).clamp(1, 128 / t).min(len / 16)
        };
        // Split large K at complete Grouped32 boundaries (four blocks).
        // width * t <= 128, including paired gate/up projections.
        let chunk_blocks = if a.len() <= PARTIAL_ROWS / width {
            a.len() / t
        } else {
            (PARTIAL_ROWS / (width * t)) & !3
        };
        PANEL.with_borrow_mut(|panel| {
            for (chunk, input) in a.chunks(chunk_blocks * t).enumerate() {
                for col in (0..len / 16).step_by(width) {
                    let off = p.tile(start / 16 + col, chunk * chunk_blocks * 8);
                    let strip = Strip {
                        blocks: input.len() / t,
                        accumulate: usize::from(chunk != 0),
                        count: width.min(len / 16 - col),
                        column_bytes,
                        phase_bytes,
                        output_bytes: len * 4,
                        denom,
                        correction,
                        up: up.map_or(std::ptr::null(), |u| u.weights[off..].as_ptr()),
                    };
                    // SAFETY: validation covers the tile range in each matrix.
                    // The paired case is one strip with count/2 tiles per matrix.
                    // The kernel writes count * input.len() rows of 16 i32 and eight
                    // metadata bytes per activation, then reads only those bytes.
                    unsafe {
                        run(
                            m.weights[off..].as_ptr(),
                            input.as_ptr(),
                            out[col * 16..].as_mut_ptr(),
                            t,
                            dispatch,
                            if grouped { strip.blocks * 128 } else { p.k },
                            &strip,
                            panel.as_mut_ptr().cast(),
                        )
                    };
                }
            }
            Ok(())
        })
    }

    fn finish<const HMX_ORDER: bool>(
        start: usize,
        len: usize,
        m: &Projection<'_>,
        out: &mut [f32],
    ) {
        let p = m.plan;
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
    }

    pub(super) fn gate_up(
        start: usize,
        gate: &Projection<'_>,
        up: &Projection<'_>,
        a: &[Activation128],
        signs: Option<&[u8]>,
        dst: &mut [Activation128],
        backend: Backend,
    ) -> Result<()> {
        let t = a.len().checked_div(gate.plan.k / 128).ok_or_else(invalid)?;
        check((1..=8).contains(&t) && (1..=8).contains(&dst.len()) && dst.len().is_multiple_of(t))?;
        let len = dst.len() / t * 128;
        validate(start, len, gate, a, None)?;
        let p = gate.plan;
        check(
            signs.is_none_or(|s| s.len() == len / 8)
                && CodeId::RCO.contains(&p.code)
                && p.code == up.plan.code
                && p.order == up.plan.order
                && p.k == up.plan.k
                && p.n == up.plan.n,
        )?;
        validate(start, len, up, a, None)?;
        thread_local! {
            static PAIR: std::cell::RefCell<[f32; 8 * 256]> =
                const { std::cell::RefCell::new([0.; 8 * 256]) };
        }
        PAIR.with_borrow_mut(|pair| {
            let pair = &mut pair[..t * 2 * len];
            strips(start, gate, Some(up), a, pair, backend)?;
            for (r, row) in pair.chunks_exact_mut(2 * len).enumerate() {
                let (g, u) = row.split_at_mut(len);
                finish::<false>(start, len, gate, g);
                finish::<false>(start, len, up, u);
                for (v, &b) in g.iter_mut().zip(u.iter()) {
                    *v = *v / (1. + (-*v).exp()) * b;
                }
                for (b, x) in g.as_chunks::<128>().0.iter().enumerate() {
                    dst[b * t + r] =
                        Activation128::prepare(x, signs.map(|s| &s.as_chunks::<16>().0[b]))?;
                }
            }
            Ok(())
        })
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
    /// Project a pair of matching FQ matrices into up to eight down
    /// activations. Both rotations and row scales are independent.
    #[cfg(target_arch = "aarch64")]
    pub fn gate_up_blocks(
        &self,
        up: &Self,
        start: usize,
        a: &[Activation128],
        signs: Option<&[u8]>,
        dst: &mut [Activation128],
        backend: Backend,
    ) -> Result<()> {
        native::gate_up(start, self, up, a, signs, dst, backend)
    }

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

#[cfg(all(test, target_arch = "aarch64"))]
mod fitq_oryon {
    use super::*;
    use crate::{code::CodeId, descriptor::TileOrder};

    fn bytes(n: usize) -> Vec<u8> {
        let mut seed = 0x1748u32;
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed >> 24) as u8
            })
            .collect()
    }

    fn inputs(k: usize, t: usize) -> Vec<Activation128> {
        (0..t * k / 128)
            .map(|b| {
                let row = std::array::from_fn(|i| {
                    ((i * 71 + b * 17) % 137) as f32 / (73 + b) as f32 - 0.5
                });
                Activation128::prepare(&row, Some(&[0x35; 16])).unwrap()
            })
            .collect()
    }

    #[test]
    fn fitq_multi_panel_preserves_block_order() {
        // A 15-token batch spans two panels with a short final group.
        // Single-token projections fit in one panel.
        let (k, t) = (141 * 128, 15);
        let a = inputs(k, t);
        for (code, order) in [
            (CodeId::Fq3p5, TileOrder::InputMajor),
            (CodeId::Plain8, TileOrder::InputMajor),
            (CodeId::T2p5, TileOrder::Grouped32),
            (CodeId::T4, TileOrder::OutputMajor),
        ] {
            let plan = MatrixPlan {
                code,
                order,
                k,
                n: 32,
                unit: 1.,
            };
            let p = Projection {
                plan,
                weights: &bytes(plan.bytes().unwrap()),
                scales: &[1.; 32],
                out_signs: None,
            };
            let mut expected = vec![0.; t * 32];
            for (token, row) in expected.as_chunks_mut::<32>().0.iter_mut().enumerate() {
                let single: Vec<_> = a.iter().skip(token).step_by(t).copied().collect();
                p.project(&single, row, Backend::Sdot).unwrap();
            }
            for backend in [Backend::Sdot, Backend::I8mm] {
                if matches!(backend, Backend::I8mm)
                    && !std::arch::is_aarch64_feature_detected!("i8mm")
                {
                    continue;
                }
                let mut actual = vec![f32::NAN; t * 32];
                p.project(&a, &mut actual, backend).unwrap();
                for (x, y) in actual.iter().zip(&expected) {
                    assert_eq!(x.to_bits(), y.to_bits(), "{code:?} {backend:?}");
                }
            }
        }
    }

    #[test]
    fn ordered_reference() {
        use sha2::{Digest, Sha256};
        let mut digest = Sha256::new();
        let (k, n) = (2048, 128);
        let signs = bytes(n / 8);
        let scales: Vec<_> = (0..n).map(|i| (i + 1) as f32 / 137.).collect();
        for code in CodeId::RCO {
            let spec = code.spec();
            let plan = MatrixPlan {
                code,
                k,
                n,
                order: TileOrder::InputMajor,
                unit: spec.unit,
            };
            let w = bytes(plan.bytes().unwrap());
            let mut decoded = vec![0i16; n * k];
            for (i, tile) in w.chunks_exact(spec.tile_bytes).enumerate() {
                let q = crate::reference::decode(code, tile, 256).unwrap();
                for (j, v) in q.into_iter().enumerate() {
                    let col = i % (n / 16) * 16 + j / 16;
                    decoded[col * k + i / (n / 16) * 16 + j % 16] =
                        2 * i16::from(v) - (spec.centre * 2.) as i16;
                }
            }
            for t in 1..=16 {
                let a = inputs(k, t);
                let mut want = vec![0.; t * n];
                for (j, v) in want.iter_mut().enumerate() {
                    let col = j % n;
                    for (b, block) in decoded[col * k..][..k]
                        .as_chunks::<128>()
                        .0
                        .iter()
                        .enumerate()
                    {
                        let x = &a[b * t + j / n];
                        let num: i32 = block
                            .iter()
                            .zip(x.q)
                            .map(|(&w, q)| i32::from(w) * i32::from(q))
                            .sum();
                        *v += num as f32 * (x.scale * 0.5);
                    }
                    *v *= scales[col] * spec.unit;
                }
                for rotate in [false, true] {
                    if rotate {
                        for row in want.as_chunks_mut::<128>().0.iter_mut() {
                            for stage in 0..7 {
                                let h = 1 << stage;
                                for pair in row.chunks_exact_mut(2 * h) {
                                    let (l, r) = pair.split_at_mut(h);
                                    for (u, v) in l.iter_mut().zip(r) {
                                        (*u, *v) = (*u + *v, *u - *v);
                                    }
                                }
                            }
                            for (i, v) in row.iter_mut().enumerate() {
                                *v *= 0.088388346;
                                if signs[i / 8] >> (i % 8) & 1 != 0 {
                                    *v = -*v;
                                }
                            }
                        }
                    }
                    let p = Projection {
                        plan,
                        weights: &w,
                        scales: &scales,
                        out_signs: rotate.then_some(&signs),
                    };
                    for be in [Backend::Auto, Backend::Sdot, Backend::I8mm] {
                        if matches!(be, Backend::I8mm)
                            && !std::arch::is_aarch64_feature_detected!("i8mm")
                        {
                            continue;
                        }
                        let mut y = vec![f32::NAN; n * t];
                        p.project(&a, &mut y, be).unwrap();
                        for (idx, (&v, &expected)) in y.iter().zip(&want).enumerate() {
                            assert_eq!(
                                v.to_bits(),
                                expected.to_bits(),
                                "{code:?} M={t} {rotate} {be:?} {idx}"
                            );
                            digest.update(v.to_le_bytes());
                        }
                    }
                }
            }
        }
        eprintln!("ordered FP32 {:x}", digest.finalize());
    }

    #[test]
    fn paired_rotations_and_silu() {
        let (k, n) = (2176, 256);
        for code in CodeId::RCO {
            let plan = MatrixPlan {
                code,
                k,
                n,
                order: TileOrder::InputMajor,
                unit: code.spec().unit,
            };
            let w = bytes(plan.bytes().unwrap() * 2);
            let (a, b) = w.split_at(w.len() / 2);
            let signs = bytes(32);
            let gate = Projection {
                plan,
                weights: a,
                scales: &[0.014; 256],
                out_signs: Some(&signs),
            };
            let up = Projection {
                plan: MatrixPlan {
                    unit: 0.067,
                    ..plan
                },
                weights: b,
                scales: &[0.011; 256],
                out_signs: None,
            };
            for t in 1..=8 {
                let input = inputs(k, t);
                for width in [128, 256] {
                    if width * t > 8 * 128 {
                        continue;
                    }
                    let start = n - width;
                    let mut g = vec![0.; t * width];
                    let mut u = vec![0.; t * width];
                    gate.project_range(start, width, &input, &mut g, Backend::Sdot)
                        .unwrap();
                    up.project_range(start, width, &input, &mut u, Backend::Sdot)
                        .unwrap();
                    for (v, b) in g.iter_mut().zip(u) {
                        *v = *v / (1. + (-*v).exp()) * b;
                    }
                    for be in [Backend::Sdot, Backend::I8mm] {
                        if matches!(be, Backend::I8mm)
                            && !std::arch::is_aarch64_feature_detected!("i8mm")
                        {
                            continue;
                        }
                        let mut actual = vec![input[0]; t * width / 128];
                        let rotation = Some(&signs[..width / 8]);
                        gate.gate_up_blocks(&up, start, &input, rotation, &mut actual, be)
                            .unwrap();
                        let mut reference = actual.clone();
                        Activation128::prepare_rows(&g, width, rotation, &mut reference).unwrap();
                        for (dst, expected) in actual.iter().zip(reference) {
                            assert_eq!(dst.q, expected.q, "{code:?} {be:?} M={t}");
                            assert_eq!(dst.scale.to_bits(), expected.scale.to_bits());
                            assert_eq!(dst.sum, expected.sum);
                        }
                    }
                }
            }
            let input = inputs(k, 1);
            let short = Projection {
                weights: &b[..b.len() - 1],
                ..up
            };
            assert!(gate
                .gate_up_blocks(&short, 128, &input, None, &mut [input[0]], Backend::Auto)
                .is_err());
        }
    }

    #[cfg(target_os = "linux")]
    fn measure(sweep: bool) {
        use std::time::Instant;
        sched::pin_current_thread(7).unwrap();
        for (k, n) in [(2048, 512), (512, 2048), (2048, 4096)] {
            let scales = vec![0.001; n];
            let signs = bytes(n / 8);
            for code in CodeId::RCO {
                if !sweep && !matches!(code, CodeId::Fq3p5 | CodeId::Fq4 | CodeId::Fq6) {
                    continue;
                }
                let plan = MatrixPlan {
                    code,
                    k,
                    n,
                    order: TileOrder::InputMajor,
                    unit: code.spec().unit,
                };
                let weights = bytes(plan.bytes().unwrap());
                let p = Projection {
                    plan,
                    weights: &weights,
                    scales: &scales,
                    out_signs: Some(&signs),
                };
                for t in [1, 2, 3, 4, 5, 6, 8, 12, 16] {
                    if !sweep && !matches!(t, 1 | 4 | 6 | 8) {
                        continue;
                    }
                    let a = inputs(k, t);
                    let mut y = vec![0.; t * n];
                    let mut run = |be| {
                        p.project(&a, &mut y, be).unwrap();
                        std::hint::black_box(&y);
                    };
                    let mut sample = |be| {
                        run(be);
                        let reps = if k * n > 1 << 20 { 2 } else { 10 };
                        let start = Instant::now();
                        for _ in 0..reps {
                            run(be);
                        }
                        start.elapsed().as_nanos() / reps
                    };
                    if sweep {
                        let s = Backend::Sdot;
                        let m = Backend::I8mm;
                        let pairs = [sample(s), sample(m), sample(m), sample(s)];
                        println!("sweep {k} {n} {code:?} {t} {pairs:?}");
                    } else {
                        let mut times = std::array::from_fn::<_, 5, _>(|_| sample(Backend::Auto));
                        times.sort_unstable();
                        println!("proj {k} {n} {code:?} {t} {}", times[2]);
                    }
                }
            }
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "physical X Elite release timing"]
    fn projections() {
        measure(false)
    }

    #[cfg(target_os = "linux")]
    #[test]
    #[ignore = "physical X Elite SDOT/I8MM ABBA"]
    fn crossovers() {
        measure(true)
    }
}
