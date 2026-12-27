//! Strict FITQ projections. Errors propagate to the engine without CPU retry.
use super::{invalid, Weight};
#[cfg(test)]
use fitq::activation::Activation128;
use fitq::cpu::Projection;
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
        // At most 384 MiB of pooled scratch across all mappings, plus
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

use crate::fitq_model::Matrix;
use fitq::metal::{projection_bytes, FitqMetalBatch};

fn encode<'a>(batch: &mut FitqMetalBatch<'a>, m: &Matrix<'a>, x: &[f32]) -> Result<usize> {
    let shard = m
        .metal
        .as_ref()
        .ok_or_else(invalid)?
        .lock()
        .map_err(|_| invalid())?;
    batch.encode(
        &shard,
        &m.projection(),
        x,
        (!m.signs.is_empty()).then_some(m.signs),
    )
}

// QSA and GDN may mix resident matrices and exact BF16 gates. Overlap
// the latter with the single GPU submission for the packed matrices.
pub(super) fn group(
    exec: &mut super::Executor<'_, '_>,
    x: &[f32],
    layers: [&super::Linear<'_>; 4],
    mut dst: [&mut Vec<f32>; 4],
) -> Result<()> {
    let k = layers[0].k;
    let rows = x.len() / k;
    if !(1..=super::LIMIT).contains(&rows) || x.len() != rows * k || layers.iter().any(|l| l.k != k)
    {
        return Err(invalid());
    }
    for (l, y) in layers.iter().zip(&mut dst) {
        y.resize(rows * l.n, 0.);
    }
    for (i, chunk) in x.chunks(512 * k).enumerate() {
        let mut bytes = 0;
        for l in layers {
            if matches!(l.weight, Weight::Packed(_)) {
                bytes += projection_bytes(k, l.n, chunk.len() / k)?;
            }
        }
        let mut batch = FitqMetalBatch::begin(bytes)?;
        let mut ids = [None; 4];
        for (j, l) in layers.iter().enumerate() {
            if let Weight::Packed(m) = &l.weight {
                ids[j] = Some(encode(&mut batch, m, chunk)?);
            }
        }
        let done = batch.commit(|| {
            if i == 0 {
                for (l, y) in layers.iter().zip(&mut dst) {
                    if !matches!(l.weight, Weight::Packed(_)) {
                        l.run_into(exec, x, y)?;
                    }
                }
            }
            Ok(())
        })?;
        for ((id, l), y) in ids.into_iter().zip(layers).zip(&mut dst) {
            if let Some(id) = id {
                let v = done.output(id)?;
                y[i * 512 * l.n..][..v.len()].copy_from_slice(v);
            }
        }
    }
    Ok(())
}

// Two dependency waves. Preserve the host exp implementation and router
// accumulation order exactly. Bound temporary storage by routed row count.
pub(crate) fn experts(
    rows: &[[Matrix<'_>; 3]],
    order: &[usize],
    buckets: &[Vec<(usize, usize)>],
    x: &[f32],
    contributions: &mut [f32],
    routes: &[&[crate::fitq_experts::Route]],
    out: &mut [f32],
) -> Result<()> {
    let k = rows[0][0].plan.k;
    let n = rows[0][0].plan.n;
    let mut jobs = Vec::new();
    for &e in order {
        for ids in buckets[e].chunks(512) {
            jobs.push((e, ids));
        }
    }
    let mut todo = jobs.as_slice();
    let mut input = Vec::new();
    while !todo.is_empty() {
        let mut count = 0;
        let mut bytes = 0;
        let mut down_bytes = 0;
        let mut end = 0;
        for &(_, ids) in todo {
            if count + ids.len() > 512 {
                break;
            }
            count += ids.len();
            bytes += 2 * projection_bytes(k, n, ids.len())?;
            down_bytes += projection_bytes(n, k, ids.len())?;
            end += 1;
        }
        let (wave, rest) = todo.split_at(end);
        todo = rest;
        let mut batch = FitqMetalBatch::begin(bytes)?;
        for &(e, ids) in wave {
            input.clear();
            for &(token, _) in ids {
                input.extend_from_slice(&x[token * k..][..k]);
            }
            for m in &rows[e][..2] {
                encode(&mut batch, m, &input)?;
            }
        }
        let gates = batch.commit(|| Ok(()))?;
        let mut down = FitqMetalBatch::begin(down_bytes)?;
        for (i, &(e, _)) in wave.iter().enumerate() {
            input.clear();
            input.extend(
                gates
                    .output(2 * i)?
                    .iter()
                    .zip(gates.output(2 * i + 1)?)
                    .map(|(&g, &u)| g / (1. + (-g).exp()) * u),
            );
            encode(&mut down, &rows[e][2], &input)?;
        }
        drop(gates);
        let done = down.commit(|| Ok(()))?;
        for (i, &(_, ids)) in wave.iter().enumerate() {
            for (&(_, slot), v) in ids.iter().zip(done.output(i)?.chunks_exact(k)) {
                contributions[slot * k..][..k].copy_from_slice(v);
            }
        }
    }
    out.fill(0.);
    let mut values = contributions.chunks_exact(k);
    for (dst, route) in out.chunks_exact_mut(k).zip(routes) {
        for r in *route {
            let v = values.next().ok_or_else(invalid)?;
            if r.weight != 0. {
                for (d, &z) in dst.iter_mut().zip(v) {
                    *d += r.weight * z;
                }
            }
        }
    }
    Ok(())
}

fn raw_head(head: &Head<'_>, x: &[f32], signs: Option<&[u8]>, greedy: bool) -> Result<Vec<u32>> {
    let k = head.blocks() * 128;
    if x.is_empty() || !x.len().is_multiple_of(k) || x.len() / k > 2048 {
        return Err(invalid());
    }
    let mut out = Vec::new();
    // The largest vocabulary head fits at least 64 rows in one lease.
    let width = (96usize << 20) / projection_bytes(k, head.n(), 1)?;
    for chunk in x.chunks(width * k) {
        let mut batch = FitqMetalBatch::begin(projection_bytes(k, head.n(), chunk.len() / k)?)?;
        batch.encode_head(head, chunk, signs, greedy)?;
        let done = batch.commit(|| Ok(()))?;
        out.extend(done.output(0)?.iter().map(|x| x.to_bits()));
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
    raw_head(head, x, (!m.signs.is_empty()).then_some(m.signs), greedy)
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
    check_rotation(code, k, n, widths, reps, true, true)
}

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq_mixed_rotation_and_tail() {
    for code in CodeId::RCO.into_iter().chain([CodeId::T3p5]) {
        for (n, rotate) in [(384, true), (384, false), (400, false)] {
            for input_rotate in [true, false] {
                check_rotation(
                    code,
                    384,
                    n,
                    &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 25],
                    0,
                    rotate,
                    input_rotate,
                );
            }
        }
    }
}

#[cfg(test)]
fn check_rotation(
    code: CodeId,
    k: usize,
    n: usize,
    widths: &[usize],
    reps: usize,
    rotate: bool,
    input_rotate: bool,
) {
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
    let signs = input_rotate.then_some(&weights[..k / 8]);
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
            Activation128::prepare_rows(x_chunk, k, signs, &mut acts).unwrap();
            p.project(&acts, cpu_chunk, Backend::Auto).unwrap();
        }
        let gpu = raw_head(&head, &x, signs, false).unwrap();
        for (i, (&a, &b)) in cpu.iter().zip(&gpu).enumerate() {
            assert!(a.is_finite());
            assert_eq!(
                a.to_bits(),
                b,
                "row width {rows} at {i}: {a} vs {}",
                f32::from_bits(b)
            );
        }
        let top = raw_head(&head, &x, signs, true).unwrap();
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
        if reps > 0 {
            if rows > 16 {
                acts.clear();
                for b in 0..k / 128 {
                    for row in x.chunks_exact(k) {
                        acts.push(
                            Activation128::prepare(
                                row[b * 128..][..128].try_into().unwrap(),
                                Some(weights[b * 16..][..16].try_into().unwrap()),
                            )
                            .unwrap(),
                        );
                    }
                }
            }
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
            if rows > 16 {
                continue;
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
fn metal_fitq_wide_panels() {
    check_head(CodeId::Fq4, 256, 128, &[33, 513, 2048], 0);
}

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq_quad_extremes() {
    use fitq::{cpu::Backend, descriptor::MatrixPlan};
    for code in [CodeId::Fq3p5, CodeId::Fq4, CodeId::Fq6] {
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
            let before = fitq::metal::submission_counts();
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
            if metal && i >= 2 {
                let after = fitq::metal::submission_counts();
                eprintln!(
                    "commands={} blocking_waits={} legacy_panels={}",
                    after[0] - before[0],
                    after[1] - before[1],
                    after[2] - before[2]
                );
            }
            engine.rewind_to(&mut Executor::Cpu, pos, &[]).unwrap();
            let replay = engine.step(34).unwrap();
            let bits = |values: Vec<f32>| {
                values
                    .into_iter()
                    .map(|v| {
                        assert!(v.is_finite());
                        v.to_bits()
                    })
                    .collect::<Vec<_>>()
            };
            let result = (
                bits(logits),
                rows.into_iter().map(bits).collect::<Vec<_>>(),
                ids,
                bits(replay),
            );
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
    for code in [CodeId::Fq3p5, CodeId::Fq4, CodeId::Fq6, CodeId::T3p5] {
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

    /// Quantize token-major rows on device after the input FWHT.
    pub fn dense(&mut self, x: &[f32]) -> Result<Vec<f32>> {
        let y: Vec<_> = raw_head(&self.head, x, self.signs, false)?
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
        let mut bytes = 0;
        for &id in &order {
            bytes += projection_bytes(k, n, buckets[id].len())?;
        }
        let mut batch = FitqMetalBatch::begin(bytes)?;
        let mut input = Vec::with_capacity(rows * k);
        for &id in &order {
            input.clear();
            for &(row, _) in &buckets[id] {
                input.extend_from_slice(&x[row * k..][..k]);
            }
            batch.encode_head(&experts[id].head, &input, experts[id].signs, false)?;
        }
        let done = batch.commit(|| Ok(()))?;
        for (index, id) in order.into_iter().enumerate() {
            let result = done.output(index)?;
            if !result.iter().all(|v| v.is_finite()) {
                return Err(invalid());
            }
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

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq_batch_isolation() {
    use fitq::{cpu::Backend, descriptor::MatrixPlan};
    let code = CodeId::Fq6;
    let plan = MatrixPlan {
        code,
        order: TileOrder::InputMajor,
        k: 128,
        n: 128,
        unit: code.spec().unit,
    };
    let mut weights = memmap2::MmapMut::map_anon(plan.bytes().unwrap()).unwrap();
    for (i, b) in weights.iter_mut().enumerate() {
        *b = (i * 13 + i / 31) as u8;
    }
    let p = Projection {
        plan,
        weights: &weights,
        scales: &[1.; 128],
        out_signs: None,
    };
    let head = Head::new(&weights, &p).unwrap();
    let bytes = projection_bytes(128, 128, 1).unwrap();
    assert!(FitqMetalBatch::begin(0).is_err());
    assert!(FitqMetalBatch::begin(usize::MAX).is_err());
    let mut tiny = FitqMetalBatch::begin(16).unwrap();
    assert!(tiny.encode_head(&head, &[0.; 128], None, false).is_err());
    drop(tiny);
    let mut first = FitqMetalBatch::begin(32 * bytes).unwrap();
    let mut second = FitqMetalBatch::begin(bytes).unwrap();
    assert!(first
        .encode_head(&head, &[f32::NAN; 128], None, false)
        .is_err());
    assert!(first
        .encode_head(&head, &[0.; 128], Some(&[]), false)
        .is_err());
    let mut expected = Vec::new();
    for i in 0..32 {
        let x = std::array::from_fn(|j| {
            ((i * 128 + j) as f32).sin() * if i == 0 { 1.0e-12 } else { 1. }
        });
        let sign = [i as u8; 16];
        let signs = (i % 2 == 1).then_some(&sign);
        let a = Activation128::prepare(&x, signs).unwrap();
        let mut y = [0.; 128];
        p.project(&[a], &mut y, Backend::Auto).unwrap();
        expected.push(y.map(f32::to_bits));
        first
            .encode_head(&head, &x, signs.map(|s| s.as_slice()), false)
            .unwrap();
    }
    second.encode_head(&head, &[0.; 128], None, false).unwrap();
    let before = fitq::metal::submission_counts();
    let done = first
        .commit(|| {
            let other = second.commit(|| Ok(()))?;
            assert!(other.output(0)?.iter().all(|&v| v == 0.));
            Ok(())
        })
        .unwrap();
    let after = fitq::metal::submission_counts();
    assert_eq!(after[0] - before[0], 2);
    assert_eq!(after[2] - before[2], 33);
    for (i, want) in expected.iter().enumerate() {
        assert!(done
            .output(i)
            .unwrap()
            .iter()
            .zip(want)
            .all(|(a, &b)| a.to_bits() == b));
    }
    assert!(done.output(32).is_err());
    let mut failed = FitqMetalBatch::begin(bytes).unwrap();
    failed.encode_head(&head, &[1.; 128], None, false).unwrap();
    assert!(failed.commit(|| Err(invalid())).is_err());
}
