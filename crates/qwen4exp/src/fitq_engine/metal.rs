//! Strict FQ6 and 3.5-bit projections. Errors propagate to the engine without CPU retry.
use super::{invalid, Weight};
#[cfg(test)]
use fitq::descriptor::TileOrder;
use fitq::{activation::Activation128, code::CodeId, cpu::Projection};
use std::io::{Error, Result};

const SOURCE: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n#pragma clang fp contract(off)\n",
    include_str!("../../../metal/src/fitq2.metal"),
    "\0"
);

unsafe extern "C" {
    fn oxe_fitq_create(
        source: *const u8,
        dims: *const u32,
        w: *const u8,
        bytes: usize,
        offset: usize,
        scales: *const f32,
        signs: *const u8,
    ) -> usize;
    fn oxe_fitq_destroy(handle: usize);
    fn oxe_fitq_head(
        handle: usize,
        acts: *const Activation128,
        rows: u32,
        greedy: bool,
        out: *mut u32,
        benchmark: *mut f64,
    ) -> bool;
}

fn validate(m: &Projection<'_>) -> Result<()> {
    let p = m.plan;
    if !matches!(p.code, CodeId::Fq6 | CodeId::Fq3p5 | CodeId::T3p5)
        || !(128..=262144).contains(&p.n)
        || !(128..=8192).contains(&p.k)
        || !(p.n | p.k).is_multiple_of(128)
        || p.bytes()? != m.weights.len()
        || m.scales.len() != p.n
        || m.out_signs.is_none_or(|v| v.len() != p.n / 8)
    {
        return Err(invalid());
    }
    Ok(())
}

// Include only complete pages within the original immutable shard. A tensor
// may begin at a 256-byte boundary within the first of those pages.
pub(super) fn region<'a>(mapping: &'a [u8], m: &Projection<'_>) -> Result<(&'a [u8], usize)> {
    validate(m)?;
    // SAFETY: sysconf takes a constant and no pointers.
    let page =
        usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).map_err(|_| invalid())?;
    if !page.is_power_of_two() || mapping.as_ptr().align_offset(page) != 0 {
        return Err(invalid());
    }
    let off = (m.weights.as_ptr() as usize)
        .checked_sub(mapping.as_ptr() as usize)
        .ok_or_else(invalid)?;
    let end = off
        .checked_add(m.weights.len())
        .and_then(|x| x.checked_next_multiple_of(page))
        .ok_or_else(invalid)?;
    let start = off / page * page;
    if !off.is_multiple_of(4) {
        return Err(invalid());
    }
    Ok((mapping.get(start..end).ok_or_else(invalid)?, off - start))
}

// The page binding cannot outlive the immutable mapping. Each dispatch
// exclusively borrows this session's activation and reduction scratch.
pub(super) struct Head<'a> {
    handle: usize,
    _pages: &'a [u8],
    n: usize,
    blocks: usize,
}
impl Drop for Head<'_> {
    fn drop(&mut self) {
        // SAFETY: unique owner, all commands are synchronous.
        unsafe { oxe_fitq_destroy(self.handle) }
    }
}
impl<'a> Head<'a> {
    pub(super) fn new(mapping: &'a [u8], m: &Projection<'_>) -> Result<Self> {
        let (pages, offset) = region(mapping, m)?;
        if m.scales.iter().any(|s| !s.is_finite() || *s == 0.) {
            return Err(invalid());
        }
        let p = m.plan;
        let blocks = p.k / 128;
        let dims = [
            p.n as u32,
            blocks as u32,
            match p.code {
                CodeId::Fq3p5 => 1,
                CodeId::T3p5 => 2,
                _ => 0,
            },
            p.unit.to_bits(),
        ];
        // SAFETY: region checked every plane. Only pages are borrowed after creation.
        let handle = unsafe {
            oxe_fitq_create(
                SOURCE.as_ptr(),
                dims.as_ptr(),
                pages.as_ptr(),
                pages.len(),
                offset,
                m.scales.as_ptr(),
                m.out_signs.unwrap().as_ptr(),
            )
        };
        if handle == 0 {
            return Err(Error::other("Metal FITQ binding failed"));
        }
        Ok(Self {
            handle,
            _pages: pages,
            n: p.n,
            blocks,
        })
    }
    fn submit(&mut self, acts: &[Activation128], greedy: bool) -> Result<Vec<u32>> {
        self.dispatch(acts, greedy, None)
    }
    fn dispatch(
        &mut self,
        acts: &[Activation128],
        greedy: bool,
        benchmark: Option<&mut f64>,
    ) -> Result<Vec<u32>> {
        let rows = acts.len() / self.blocks;
        if !(1..=16).contains(&rows) || acts.len() != rows * self.blocks {
            return Err(invalid());
        }
        let mut out = vec![0; rows * if greedy { 12 } else { self.n }];
        // SAFETY: checked full A8 rows and matching output record count.
        if !unsafe {
            oxe_fitq_head(
                self.handle,
                acts.as_ptr(),
                rows as u32,
                greedy,
                out.as_mut_ptr(),
                benchmark.map_or(std::ptr::null_mut(), std::ptr::from_mut),
            )
        } {
            return Err(Error::other("Metal FITQ dispatch failed"));
        }
        Ok(out)
    }
}

fn project_chunks(
    head: &mut Head<'_>,
    k: usize,
    x: &[f32],
    greedy: bool,
    mut prepare: impl FnMut(&[f32], &mut Vec<Activation128>) -> Result<()>,
) -> Result<Vec<u32>> {
    if k != head.blocks * 128 || x.is_empty() || !x.len().is_multiple_of(k) {
        return Err(invalid());
    }
    let rows = x.len() / k;
    let row_words = if greedy { 12 } else { head.n };
    let mut acts = Vec::new();
    let mut out = Vec::with_capacity(rows.checked_mul(row_words).ok_or_else(invalid)?);
    for chunk in x.chunks(16 * k) {
        prepare(chunk, &mut acts)?;
        out.extend_from_slice(&head.submit(&acts, greedy)?);
    }
    Ok(out)
}

fn project(head: &mut Head<'_>, weight: &Weight<'_>, x: &[f32], greedy: bool) -> Result<Vec<u32>> {
    let Weight::Packed(m) = weight else {
        return Err(invalid());
    };
    let p = m.projection();
    validate(&p)?;
    if p.plan.n != head.n {
        return Err(invalid());
    }
    project_chunks(head, p.plan.k, x, greedy, |chunk, acts| {
        crate::fitq_experts::prepare_into(m, chunk, acts)
    })
}

pub(super) fn proposal(
    head: &mut Head<'_>,
    weight: &Weight<'_>,
    x: &[f32],
    check: bool,
) -> Result<(usize, f32)> {
    let r = project(head, weight, x, true)?;
    if r.len() != 12 || r[5] != 0 || r[0] >= r[6] || r[1] >= r[6] || r[6] as usize != head.n {
        return Err(invalid());
    }
    Ok((
        r[0] as usize,
        if check {
            f32::from_bits(r[4])
        } else {
            f32::INFINITY
        },
    ))
}

pub(super) fn run(
    head: &mut Head<'_>,
    weight: &Weight<'_>,
    x: &[f32],
    winners: Option<&mut Vec<Option<u32>>>,
) -> Result<Vec<f32>> {
    let out = project(head, weight, x, winners.is_some())?;
    if let Some(ids) = winners {
        *ids = out
            .as_chunks::<12>()
            .0
            .iter()
            .map(|r| {
                (r[5] == 0 && r[0] < r[6] && r[1] < r[6] && r[6] as usize == head.n).then_some(r[0])
            })
            .collect();
        Ok(Vec::new())
    } else {
        Ok(out.into_iter().map(f32::from_bits).collect())
    }
}

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq() {
    check_head(CodeId::Fq6, 512, 4096, &[1, 4, 8, 9, 16, 32], 20);
}

#[test]
#[ignore = "requires Apple GPU and 364 MiB of synthetic head weights"]
fn metal_fitq_vocab() {
    check_head(CodeId::Fq6, 2048, 248320, &[1, 4, 8, 9, 16], 3);
}

#[cfg(test)]
fn check_head(code: CodeId, k: usize, n: usize, widths: &[usize], reps: usize) {
    use fitq::{cpu::Backend, descriptor::MatrixPlan};
    let plan = MatrixPlan {
        code,
        order: if code == CodeId::T3p5 {
            TileOrder::OutputMajor
        } else {
            TileOrder::InputMajor
        },
        k,
        n,
        unit: code.spec().unit,
    };
    let mut weights = memmap2::MmapMut::map_anon(plan.bytes().unwrap()).unwrap();
    let mut seed = 777u32;
    for v in weights.iter_mut() {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        *v = (seed >> 24) as u8;
    }
    let scales: Vec<_> = (0..n).map(|i| 1. / (1 + i % 17) as f32).collect();
    let p = Projection {
        plan,
        weights: &weights,
        scales: &scales,
        out_signs: Some(&weights[..n / 8]),
    };
    let mut head = Head::new(&weights, &p).unwrap();
    for &rows in widths {
        let x: Vec<_> = (0..k * rows)
            .map(|i| ((i * 31 % 997) as f32 - 498.) / 511.)
            .collect();
        let mut cpu = vec![0.; rows * n];
        let mut acts = Vec::new();
        for (x_chunk, cpu_chunk) in x.chunks(16 * k).zip(cpu.chunks_mut(16 * n)) {
            acts.resize(
                x_chunk.len() / 128,
                Activation128 {
                    q: [0; 128],
                    scale: 0.,
                    sum: 0,
                },
            );
            Activation128::prepare_rows(x_chunk, k, Some(&weights[..k / 8]), &mut acts).unwrap();
            p.project(&acts, cpu_chunk, Backend::Auto).unwrap();
        }
        let prep = |chunk: &[f32], dst: &mut Vec<Activation128>| {
            dst.resize(
                chunk.len() / 128,
                Activation128 {
                    q: [0; 128],
                    scale: 0.,
                    sum: 0,
                },
            );
            Activation128::prepare_rows(chunk, k, Some(&weights[..k / 8]), dst)
        };
        let gpu = project_chunks(&mut head, k, &x, false, prep).unwrap();
        for (i, (&a, &b)) in cpu.iter().zip(&gpu).enumerate() {
            assert!(a.is_finite());
            assert_eq!(
                a.to_bits(),
                b,
                "row width {rows} at {i}: {a} vs {}",
                f32::from_bits(b)
            );
        }
        let top = project_chunks(&mut head, k, &x, true, prep).unwrap();
        for (row, r) in cpu.chunks_exact(n).zip(top.as_chunks::<12>().0.iter()) {
            let mut ids: Vec<_> = (0..n).collect();
            ids.sort_by(|&i, &j| row[j].partial_cmp(&row[i]).unwrap());
            let (a, b) = (ids[0], ids[1]);
            assert_eq!(
                r[..7],
                [
                    a as u32,
                    b as u32,
                    row[a].to_bits(),
                    row[b].to_bits(),
                    (row[a] - row[b]).to_bits(),
                    0,
                    n as u32
                ]
            );
        }
        if rows <= 16 {
            if n == 65536 {
                let mut seconds = 0.;
                let repeated = head.dispatch(&acts, false, Some(&mut seconds)).unwrap();
                assert_eq!(repeated, gpu);
                eprintln!(
                    "linear {code:?} M={rows} us={:.3} GBps={:.3}",
                    seconds * 1e6,
                    weights.len() as f64 / seconds / 1e9
                );
            }
            for mode in 0..3 {
                let reps = if mode == 2 { reps.max(50) } else { reps };
                let start = std::time::Instant::now();
                for _ in 0..reps {
                    if mode == 0 {
                        p.project(&acts, &mut cpu, Backend::Auto).unwrap();
                    } else {
                        std::hint::black_box(head.submit(&acts, mode == 2).unwrap());
                    }
                }
                let us = start.elapsed().as_secs_f64() * 1e6 / reps as f64;
                let gbps = weights.len() as f64 / (us * 1000.);
                eprintln!("{code:?} N={n} M={rows} mode={mode} us={us:.2} head_GBps={gbps:.2}");
            }
        }
    }
}

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq_session() {
    use super::{testkit, Executor};
    let dir = tempfile::tempdir().unwrap();
    testkit::write(dir.path());
    let model = crate::fitq_model::FitqModel::open(dir.path(), false).unwrap();
    let views = model.load().unwrap();
    let mut cpu = testkit::mtp_session(&views).unwrap();
    let mut gpu = testkit::mtp_session(&views).unwrap();
    gpu.enable_metal().unwrap();
    let prompt: Vec<_> = (1..=17).collect();
    for _ in 0..2 {
        assert_eq!(
            cpu.prefill(&mut Executor::Cpu, &prompt).unwrap(),
            gpu.prefill(&mut Executor::Cpu, &prompt).unwrap()
        );
        for token in [3, 5, 11, 23] {
            assert_eq!(
                cpu.verified_step(token).unwrap(),
                gpu.verified_step(token).unwrap()
            );
        }
        for k in [3, 7, 8] {
            assert_eq!(
                cpu.speculative_step_with(&mut Executor::Cpu, 7, k).unwrap(),
                gpu.speculative_step_with(&mut Executor::Cpu, 7, k).unwrap()
            );
        }
        cpu.reset();
        gpu.reset();
    }
}

#[test]
fn rejects_empty_projection() {
    for (k, n) in [(0, 128), (128, 0), (0, 0)] {
        let p = Projection {
            plan: fitq::descriptor::MatrixPlan {
                code: CodeId::Fq6,
                order: TileOrder::InputMajor,
                k,
                n,
                unit: 1.,
            },
            weights: &[],
            scales: &vec![1.; n],
            out_signs: Some(&vec![0; n / 8]),
        };
        assert!(validate(&p).is_err());
    }
}

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq_tail_ties_and_invalid() {
    use fitq::descriptor::MatrixPlan;
    let plan = MatrixPlan {
        code: CodeId::Fq6,
        order: TileOrder::InputMajor,
        k: 512,
        n: 640,
        unit: 1.,
    };
    let weights = memmap2::MmapMut::map_anon(plan.bytes().unwrap()).unwrap();
    let mut signs = [0; 80];
    signs[0] = 1;
    let p = Projection {
        plan,
        weights: &weights,
        scales: &[1.; 640],
        out_signs: Some(&signs),
    };
    let mut acts = [Activation128 {
        q: [0; 128],
        scale: 1.,
        sum: 0,
    }; 4];
    for _ in 0..3 {
        let mut head = Head::new(&weights, &p).unwrap();
        assert!(head.submit(&[], true).is_err());
        let result = head.submit(&acts, true).unwrap();
        assert_eq!(
            result[..7],
            [0, 1, (-0.0f32).to_bits(), 0, (-0.0f32).to_bits(), 0, 640]
        );
        acts[0].scale = f32::NAN;
        assert_ne!(head.submit(&acts, true).unwrap()[5], 0);
        acts[0].scale = 1.;
    }
}

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq_35() {
    for code in [CodeId::Fq3p5, CodeId::T3p5] {
        check_head(code, 2048, 65536, &[1, 4, 8, 16], 5);
    }
}

/// Reusable input-major trunk or output-major expert projection. Bind
/// immutable, page-aligned shard storage once per active matrix.
pub struct MetalProjection<'a> {
    head: Head<'a>,
    signs: Option<&'a [u8]>,
}

impl<'a> MetalProjection<'a> {
    pub fn bind(
        mapping: &'a [u8],
        matrix: &Projection<'_>,
        signs: Option<&'a [u8]>,
    ) -> Result<Self> {
        if signs.is_some_and(|s| s.len() != matrix.plan.k / 8) {
            return Err(invalid());
        }
        Ok(Self {
            head: Head::new(mapping, matrix)?,
            signs,
        })
    }

    /// One through sixteen token-major rows. Quantize after the input FWHT.
    pub fn dense(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let k = self.head.blocks * 128;
        if x.is_empty() || !x.len().is_multiple_of(k) || x.len() / k > 16 {
            return Err(invalid());
        }
        let mut a = vec![
            Activation128 {
                q: [0; 128],
                scale: 0.,
                sum: 0
            };
            x.len() / 128
        ];
        Activation128::prepare_rows(x, k, self.signs, &mut a)?;
        let y: Vec<_> = self
            .head
            .submit(&a, false)?
            .into_iter()
            .map(f32::from_bits)
            .collect();
        if !y.iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        Ok(y)
    }

    /// Dispatch a routed linear projection. Group tokens by expert before
    /// submission. Preserve router order for the FP32 weighted sum.
    pub fn routed(
        experts: &mut [Self],
        routes: &[&[crate::fitq_experts::Route]],
        x: &[f32],
    ) -> Result<Vec<f32>> {
        let rows = routes.len();
        let first = experts.first().ok_or_else(invalid)?;
        let n = first.head.n;
        let k = first.head.blocks * 128;
        if !(1..=16).contains(&rows)
            || x.len() != rows * k
            || experts.len() > 257
            || n > 8192
            || experts
                .iter()
                .any(|e| e.head.n != n || e.head.blocks * 128 != k)
        {
            return Err(invalid());
        }
        let mut buckets = vec![Vec::new(); experts.len()];
        let mut order = Vec::new();
        let count = crate::fitq_experts::scatter_routes(routes, &mut buckets, &mut order)?;
        let mut scratch = vec![0.; count * n];
        for id in order {
            let mut input = Vec::with_capacity(rows * k);
            for &(row, _) in &buckets[id] {
                input.extend_from_slice(&x[row * k..][..k]);
            }
            let result = experts[id].dense(&input)?;
            for (&(_, slot), y) in buckets[id].iter().zip(result.chunks_exact(n)) {
                scratch[slot * n..][..n].copy_from_slice(y);
            }
        }
        let mut out = vec![0.; rows * n];
        let mut src = scratch.chunks_exact(n);
        for (route, y) in routes.iter().zip(out.chunks_exact_mut(n)) {
            for r in *route {
                let v = src.next().ok_or_else(invalid)?;
                if r.weight == 0. {
                    continue;
                }
                for (dst, &a) in y.iter_mut().zip(v) {
                    *dst += r.weight * a;
                }
            }
        }
        if !out.iter().all(|v| v.is_finite()) {
            return Err(invalid());
        }
        Ok(out)
    }
}

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq_routed() {
    use crate::fitq_experts::Route;
    use fitq::descriptor::MatrixPlan;
    let code = CodeId::T3p5;
    let plan = MatrixPlan {
        code,
        order: TileOrder::OutputMajor,
        n: 512,
        k: 512,
        unit: code.spec().unit,
    };
    let mut weights = memmap2::MmapMut::map_anon(plan.bytes().unwrap()).unwrap();
    let (packed, db) = fitq::pack::fq35(
        &std::array::from_fn(|i| 8. * (i as f32 * 0.119).sin()),
        &[1.; 256],
        16,
    )
    .unwrap();
    assert!(db.is_finite());
    for tile in weights.chunks_exact_mut(112) {
        tile.copy_from_slice(&packed);
    }
    let bind = |scale: f32| {
        MetalProjection::bind(
            &weights,
            &Projection {
                plan,
                weights: &weights,
                scales: &[scale; 512],
                out_signs: Some(&[1; 64]),
            },
            Some(&[3; 64]),
        )
        .unwrap()
    };
    let mut experts = [bind(1.), bind(2.)];
    let x: Vec<_> = (0..2048).map(|i| (i as f32).sin()).collect();
    let reference = experts[0].dense(&x).unwrap();
    let a = Route {
        expert: 0,
        weight: 1.,
    };
    let b = Route {
        expert: 1,
        weight: 0.5,
    };
    let y = MetalProjection::routed(&mut experts, &[&[a], &[b], &[b, a], &[a]], &x).unwrap();
    for (i, v) in y.into_iter().enumerate() {
        assert_eq!(v, reference[i] * if i / 512 == 2 { 2. } else { 1. });
    }
    assert!(MetalProjection::routed(&mut experts, &[&[a, a]], &x[..512]).is_err());
}
