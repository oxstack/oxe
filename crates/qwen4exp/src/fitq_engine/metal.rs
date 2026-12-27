//! Strict FITQ projections. Errors propagate to the engine without CPU retry.
use super::{invalid, Weight};
use fitq::{activation::Activation128, cpu::Projection};
#[cfg(test)]
use fitq::{code::CodeId, descriptor::TileOrder};
use std::io::Result;

use fitq::metal::validate;
pub(super) use fitq::metal::Head;

impl<'a> super::FitqQwen4Engine<'a> {
    pub(super) fn bind_metal_layers(&mut self) -> Result<()> {
        use super::{Attention, Linear, Mix};
        use std::sync::{Arc, Mutex};
        fn mix<'b, 'a>(m: &'b mut Mix<'a>) -> impl Iterator<Item = &'b mut Linear<'a>> {
            [&mut m.down, &mut m.up]
                .into_iter()
                .chain(m.inject.iter_mut())
        }
        let mut linears = vec![&mut self.ple.key, &mut self.ple.value];
        linears.extend(mix(&mut self.head));
        let mut matrices: Vec<_> = self.experts.resident_matrices()?.collect();
        let mut layers: Vec<_> = self.layers.iter_mut().collect();
        if let Some(m) = &mut self.mtp {
            layers.push(&mut m.layer);
            linears.extend(mix(&mut m.head));
            linears.extend([&mut m.e, &mut m.h]);
            linears.extend(&mut m.shared);
            matrices.extend(m.experts.resident_matrices()?);
        }
        for l in layers {
            linears.extend(mix(&mut l.attn_mix));
            linears.extend(mix(&mut l.ffn_mix));
            linears.extend([&mut l.router, &mut l.shared_gate]);
            match &mut l.attention {
                Attention::Qsa(q) => linears.extend(q.projections()),
                Attention::Gdn(g) => {
                    linears.extend([&mut g.qkv, &mut g.z, &mut g.alpha, &mut g.beta, &mut g.out])
                }
            }
        }
        matrices.extend(linears.into_iter().filter_map(|l| match &mut l.weight {
            Weight::Packed(m) => Some(m.as_mut()),
            _ => None,
        }));
        // Admission is atomic. No CPU session sees a partially bound layer
        // if any mapping, scale plane or device allocation fails.
        let mut shards = std::collections::BTreeMap::new();
        // At most 1 MiB of scratch per mapping, plus the independent
        // readout and pipeline allocations within the 512 MiB allowance.
        const MAX_SHARDS: usize = 384;
        for m in &matrices {
            let idx = m.desc.shard as usize;
            if shards.len() >= MAX_SHARDS && !shards.contains_key(&idx) {
                return Err(invalid());
            }
            if let std::collections::btree_map::Entry::Vacant(e) = shards.entry(idx) {
                let pages = self.metal_views.metal_mapping(idx).ok_or_else(invalid)?;
                e.insert(Arc::new(Mutex::new(fitq::metal::Shard::new(pages)?)));
            }
            if m.checked()?.is_none() {
                return Err(invalid());
            }
            shards[&idx]
                .lock()
                .map_err(|_| invalid())?
                .check(&m.projection())?;
        }
        for m in matrices {
            m.metal = Some(shards[&(m.desc.shard as usize)].clone());
        }
        Ok(())
    }
}

fn project_chunks(
    head: &mut Head<'_>,
    k: usize,
    x: &[f32],
    greedy: bool,
    mut prepare: impl FnMut(&[f32], &mut Vec<Activation128>) -> Result<()>,
) -> Result<Vec<u32>> {
    if k != head.blocks() * 128 || x.is_empty() || !x.len().is_multiple_of(k) {
        return Err(invalid());
    }
    let rows = x.len() / k;
    let row_words = if greedy { 12 } else { head.n() };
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
    if p.plan.n != head.n() {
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
    if r.len() != 12 || r[5] != 0 || r[0] >= r[6] || r[1] >= r[6] || r[6] as usize != head.n() {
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
                (r[5] == 0 && r[0] < r[6] && r[1] < r[6] && r[6] as usize == head.n())
                    .then_some(r[0])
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
    check_rotation(code, k, n, widths, reps, true)
}

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq_mixed_rotation_and_tail() {
    for code in CodeId::RCO {
        for (n, rotate) in [(384, true), (384, false), (400, false)] {
            check_rotation(
                code,
                384,
                n,
                &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 25],
                0,
                rotate,
            );
        }
    }
}

#[cfg(test)]
fn check_rotation(code: CodeId, k: usize, n: usize, widths: &[usize], reps: usize, rotate: bool) {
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
        out_signs: rotate.then_some(&weights[..n / 8]),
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
        if rows <= 16 && reps > 0 {
            if n == 65536 {
                for trial in 0..8 {
                    let mut seconds = 0.;
                    let begin = std::time::Instant::now();
                    let repeated = head.dispatch(&acts, false, Some(&mut seconds)).unwrap();
                    let wall = begin.elapsed().as_secs_f64() * 1e6 / 18.;
                    assert_eq!(repeated, gpu);
                    if trial >= 3 {
                        eprintln!(
                            "linear {code:?} M={rows} gpu={:.3} wall={wall:.3} GBps={:.3}",
                            seconds * 1e6,
                            weights.len() as f64 / seconds / 1e9
                        );
                    }
                }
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
fn metal_fitq_quad_extremes() {
    use fitq::{cpu::Backend, descriptor::MatrixPlan};
    let code = CodeId::Fq3p5;
    for blocks in [1, 3, 4, 5, 64] {
        let plan = MatrixPlan {
            code,
            order: TileOrder::InputMajor,
            k: 128 * blocks,
            n: 256,
            unit: code.spec().unit,
        };
        let mut weights = memmap2::MmapMut::map_anon(plan.bytes().unwrap()).unwrap();
        for (i, w) in weights.iter_mut().enumerate() {
            *w = (i * 59 + i / 13) as u8;
        }
        let p = Projection {
            plan,
            weights: &weights,
            scales: &[0.75; 256],
            out_signs: Some(&[0x36; 32]),
        };
        let mut head = Head::new(&weights, &p).unwrap();
        // Alternate the expanded quad and ordinary A8 layouts on one binding.
        for rows in [4, 1, 8, 4] {
            let acts: Vec<_> = (0..blocks * rows)
                .map(|r| {
                    let q = std::array::from_fn(|i| match r % 4 {
                        0 => i8::MIN,
                        1 => i8::MAX,
                        2 if i % 2 == 0 => i8::MIN,
                        2 => i8::MAX,
                        _ => 0,
                    });
                    Activation128 {
                        q,
                        scale: 1. / (r + 1) as f32,
                        sum: q.iter().map(|&v| i32::from(v)).sum(),
                    }
                })
                .collect();
            let mut cpu = vec![0.; rows * plan.n];
            p.project(&acts, &mut cpu, Backend::Auto).unwrap();
            let bits = head.submit(&acts, false).unwrap();
            assert!(cpu
                .iter()
                .zip(bits)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b));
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
        for k in [1, 2, 3] {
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
#[ignore = "requires Apple GPU, release timing"]
fn metal_fitq_end_to_end() {
    use super::{testkit, Executor};
    use std::time::Instant;
    let dir = tempfile::tempdir().unwrap();
    testkit::write(dir.path());
    let model = crate::fitq_model::FitqModel::open(dir.path(), false).unwrap();
    let views = model.load().unwrap();
    let prompt: Vec<_> = (1..=25).collect();
    let mut reference = None;
    for metal in [false, true, true, false] {
        let mut engine = testkit::mtp_session(&views).unwrap();
        if metal {
            engine.enable_metal().unwrap();
        }
        let mut peak = fitq::metal::allocated_bytes();
        let mut trials = [Vec::new(), Vec::new(), Vec::new()];
        for i in 0..7 {
            engine.reset();
            let start = Instant::now();
            let logits = engine.prefill(&mut Executor::Cpu, &prompt).unwrap();
            let prefill = start.elapsed();
            let start = Instant::now();
            let rows: Vec<_> = (26..=33).map(|id| engine.step(id).unwrap()).collect();
            let decode = start.elapsed();
            let pos = engine.position();
            let start = Instant::now();
            let ids = engine
                .speculative_step_with(&mut Executor::Cpu, 34, 3)
                .unwrap();
            let verify = start.elapsed();
            engine.rewind_to(&mut Executor::Cpu, pos, &[]).unwrap();
            let replay = engine.step(34).unwrap();
            let result = (logits, rows, ids, replay);
            assert_eq!(reference.get_or_insert_with(|| result.clone()), &result);
            peak = peak.max(fitq::metal::allocated_bytes());
            if i >= 2 {
                for (v, t) in trials.iter_mut().zip([prefill, decode, verify]) {
                    v.push(t.as_micros());
                }
            }
        }
        let times = trials.map(|mut v| {
            v.sort_unstable();
            v[2]
        });
        eprintln!(
            "resident={metal} prefill25_us={} decode8_us={} mtp3_us={} allocated_bytes={peak}",
            times[0], times[1], times[2]
        );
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
fn metal_fitq_irregular_panels() {
    check_head(CodeId::Fq3p5, 2048, 2048, &[2, 3, 5, 6, 7], 1);
}

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq_35() {
    for code in [CodeId::Fq3p5, CodeId::T3p5] {
        check_head(code, 2048, 65536, &[1, 4, 8, 9, 16, 25], 5);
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
        let k = self.head.blocks() * 128;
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
        let n = first.head.n();
        let k = first.head.blocks() * 128;
        if !(1..=16).contains(&rows)
            || x.len() != rows * k
            || experts.len() > 257
            || n > 8192
            || experts
                .iter()
                .any(|e| e.head.n() != n || e.head.blocks() * 128 != k)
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
    for tile in weights.as_chunks_mut::<112>().0 {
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
