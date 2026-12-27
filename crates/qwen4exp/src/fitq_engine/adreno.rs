//! Greedy verification reduces inverse-rotated scores on the device.
//! Full-logit callers use the native CPU inverse on complete output blocks.
use super::*;
use oxe_gpu::fitq2::{CodeId, Mode, Output, OwnedResidentPlan, PackedOutput, Plan, Shape};

pub(super) struct Head {
    plan: OwnedResidentPlan,
    // Two single rows can coexist during sampled verification. Keep burst
    // storage separate so a draft never shrinks the initialized verify slab.
    single: [Vec<f32>; 2],
    burst: Vec<f32>,
    width: usize,
    cpu_cols: usize,
}
impl Head {
    pub(super) fn recycle(&mut self, out: Vec<f32>) {
        if out.len() == self.width {
            if let Some(slot) = self.single.iter_mut().find(|v| v.is_empty()) {
                *slot = out;
            }
        } else if !out.is_empty() && out.len() <= 16 * self.width {
            self.burst = out;
        }
    }
}

pub(super) fn load(m: &Matrix<'_>, split: bool) -> Result<Head> {
    if m.plan.code != fitq::code::CodeId::Fq6
        || m.plan.order != fitq::descriptor::TileOrder::InputMajor
        || m.desc.rot_out != 128
        || m.weights.len() != m.plan.bytes()?
    {
        return Err(invalid());
    }
    let shape = Shape {
        code: CodeId::Fq6,
        m: 64,
        k: m.plan.k,
        n: m.plan.n,
    };
    let cpu_cols = if split {
        shape.n / 2
    } else {
        calibrated_columns(shape.n)?
    };
    let plan = Plan::load_prefix(shape, Mode::Scaled, shape.n - cpu_cols, |offset, dst| {
        for (word, b) in dst.iter_mut().zip(&m.weights.as_chunks::<4>().0[offset..]) {
            *word = u32::from_le_bytes(*b);
        }
        Ok(())
    })
    .map_err(Error::other)?;
    eprintln!("FITQ Vulkan subgroup_size={}", plan.subgroup_size());
    Ok(Head {
        plan: OwnedResidentPlan::new(plan, &m.scales)
            .map_err(Error::other)?
            .with_inverse(m.out_signs.ok_or_else(invalid)?)
            .map_err(Error::other)?,
        single: Default::default(),
        burst: Vec::new(),
        width: m.plan.n,
        cpu_cols,
    })
}
fn pack(record: &mut [u32; 34], block: &fitq::activation::Activation128) {
    record[0] = block.sum as u32;
    record[1] = block.scale.to_bits();
    bytemuck::cast_slice_mut::<u32, i8>(&mut record[2..]).copy_from_slice(&block.q);
}

// Write each A8 block directly into its final coherent Vulkan record.
fn submit<'a>(
    head: &'a mut Head,
    exec: &Executor<'_, '_>,
    m: &Matrix<'_>,
    src: &[f32],
    output: PackedOutput,
) -> Result<oxe_gpu::fitq2::PendingBatch<'a>> {
    let k = m.plan.k;
    if !matches!(m.desc.rot_in, 1 | 128)
        || m.signs.len() != if m.desc.rot_in == 128 { k / 8 } else { 0 }
    {
        return Err(invalid());
    }
    let rows = src.len() / k;
    let signs = m.signs.as_chunks::<16>().0;
    head.plan
        .submit_packed(rows, m.plan.unit, output, |records| {
            crate::fitq_experts::parallel(
                exec.team().filter(|_| rows >= 8),
                records,
                k / 128,
                |off, dst| {
                    for (i, record) in dst.iter_mut().enumerate() {
                        let start = (off + i) * 128;
                        let block = fitq::activation::Activation128::prepare(
                            src[start..][..128].try_into().unwrap(),
                            signs.get(start % k / 128),
                        )?;
                        pack(record, &block);
                    }
                    Ok(())
                },
            )
            .map_err(|e| e.to_string())
        })
        .map_err(Error::other)
}

#[cfg(test)]
pub(super) fn proposal(
    head: &mut Head,
    m: &Matrix<'_>,
    x: &[f32],
    exec: &mut Executor<'_, '_>,
    margin: bool,
) -> Result<(usize, f32)> {
    if margin {
        let (id, gap) = submit(head, exec, m, x, PackedOutput::GreedyMargin)?
            .finish_margin()
            .map_err(Error::other)?;
        return Ok((id as usize, gap));
    }
    let id = run_greedy(head, m, x, exec, |_| Ok(()))?[0].ok_or_else(invalid)?;
    Ok((id as usize, f32::INFINITY))
}

pub(super) fn run_greedy(
    head: &mut Head,
    m: &Matrix<'_>,
    x: &[f32],
    exec: &mut Executor<'_, '_>,
    during: impl FnOnce(&mut Executor<'_, '_>) -> Result<()>,
) -> Result<Vec<Option<u32>>> {
    let rows = x.len() / m.plan.k;
    if !(1..=128).contains(&rows) || !x.len().is_multiple_of(m.plan.k) {
        return Err(invalid());
    }
    if head.cpu_cols != 0 && (6..=16).contains(&rows) {
        return split_greedy(head, m, x, exec, during);
    }
    let mut work = Some(during);
    let mut winners = Vec::with_capacity(rows);
    for src in x.chunks(64 * m.plan.k) {
        let pending = submit(head, exec, m, src, PackedOutput::Greedy)?;
        if let Some(f) = work.take() {
            f(exec)?;
        }
        winners.extend(
            pending
                .finish_greedy()
                .map_err(Error::other)?
                .into_iter()
                .map(|v| v.map(|(_, id)| id)),
        );
    }
    Ok(winners)
}
fn split_greedy(
    head: &mut Head,
    m: &Matrix<'_>,
    x: &[f32],
    exec: &mut Executor<'_, '_>,
    during: impl FnOnce(&mut Executor<'_, '_>) -> Result<()>,
) -> Result<Vec<Option<u32>>> {
    let rows = x.len() / m.plan.k;
    let suffix = head.cpu_cols;
    let prefix = m.plan.n - suffix;
    // Quantize once. CPU tiles are block-major, Vulkan records are row-major.
    let mut a = Vec::new();
    crate::fitq_experts::prepare_team(exec.team(), m, x, &mut a)?;
    let pending = head
        .plan
        .submit_packed(
            rows,
            m.plan.unit,
            PackedOutput::GreedyPrefix(prefix),
            |records| {
                for (r, row) in records.chunks_exact_mut(m.plan.k / 128).enumerate() {
                    for (record, block) in row.iter_mut().zip(a[r..].iter().step_by(rows)) {
                        pack(record, block);
                    }
                }
                Ok(())
            },
        )
        .map_err(Error::other)?;
    // Both jobs use the same pinned team. Run them in order while the GPU
    // works. PendingBatch drains the fence on either error path.
    during(exec)?;
    // At most 64 KiB per worker. Smaller stripes also limit imbalance
    // when a half-vocabulary suffix is divided between six workers.
    const STRIPE: usize = 128 * 8;
    let mut local = vec![None; suffix.div_ceil(STRIPE) * rows];
    parallel(exec.team(), &mut local, rows, |off, dst| {
        let mut scores = vec![0.; STRIPE * rows];
        for (j, slots) in dst.chunks_exact_mut(rows).enumerate() {
            let start = (off / rows + j) * STRIPE;
            let width = STRIPE.min(suffix - start);
            let scores = &mut scores[..rows * width];
            m.tile(prefix + start, &a, rows, scores)?;
            for (slot, row) in slots.iter_mut().zip(scores.chunks_exact(width)) {
                *slot = greedy(row)
                    .ok()
                    .map(|i| (row[i], (prefix + start + i) as u32));
            }
        }
        Ok(())
    })?;
    let mut best = pending.finish_greedy().map_err(Error::other)?;
    for chunk in local.chunks_exact(rows) {
        for (winner, candidate) in best.iter_mut().zip(chunk) {
            // Invalid rows stay invalid. Ties prefer the lower global ID.
            *winner = winner
                .zip(*candidate)
                .map(|(a, b)| if b.0 > a.0 { b } else { a });
        }
    }
    Ok(best.into_iter().map(|v| v.map(|(_, id)| id)).collect())
}
pub(super) fn run(
    head: &mut Head,
    m: &Matrix<'_>,
    x: &[f32],
    exec: &mut Executor<'_, '_>,
    during: impl FnOnce(&mut Executor<'_, '_>) -> Result<()>,
) -> Result<Vec<f32>> {
    let rows = x.len() / m.plan.k;
    if !(1..=128).contains(&rows) || !x.len().is_multiple_of(m.plan.k) {
        return Err(invalid());
    }
    let signs = m.out_signs.ok_or_else(invalid)?;
    if !m.plan.n.is_multiple_of(128) || signs.len() != m.plan.n / 8 {
        return Err(invalid());
    }
    let mut out = if rows == 1 {
        head.single
            .iter_mut()
            .find(|v| !v.is_empty())
            .map(std::mem::take)
            .unwrap_or_default()
    } else if rows <= 16 {
        std::mem::take(&mut head.burst)
    } else {
        Vec::new()
    };
    let len = rows * m.plan.n;
    out.reserve_exact(len.saturating_sub(out.len()));
    out.resize(len, 0.);
    let mut work = Some(during);
    for (src, y) in x.chunks(64 * m.plan.k).zip(out.chunks_mut(64 * m.plan.n)) {
        let pending = submit(head, exec, m, src, PackedOutput::Full)?;
        if let Some(f) = work.take() {
            f(exec)?
        }
        pending.finish(Output::Scaled(y)).map_err(Error::other)?;
    }
    inverse(exec, &mut out, signs, m.plan.n)?;
    Ok(out)
}

fn inverse(exec: &Executor<'_, '_>, out: &mut [f32], signs: &[u8], width: usize) -> Result<()> {
    unsafe extern "C" {
        fn fitq_inverse(x: *mut f32, s: *const u8);
    }
    parallel(exec.team(), out, 2048, |base, part| {
        for (j, block) in part.as_chunks_mut::<128>().0.iter_mut().enumerate() {
            let i = (base + j * 128) % width / 8;
            // SAFETY: one full block and 16 corresponding sign bytes.
            unsafe { fitq_inverse(block.as_mut_ptr(), signs[i..i + 16].as_ptr()) }
        }
        Ok(())
    })
}

#[cfg(all(test, target_os = "linux"))]
#[test]
fn inverse_team_matches_serial() {
    let cpus = sched::online_allowed_cpus();
    if cpus.len() < 2 {
        return;
    }
    let pool = sched::Pool::new(&cpus[..cpus.len().min(8)], std::time::Duration::ZERO).unwrap();
    let team = crate::fitq_experts::CpuTeam::new(&pool).unwrap();
    let width = 248320;
    let signs: Vec<_> = (0..width / 8).map(|i| (i * 73) as u8).collect();
    for rows in [1, 2, 6] {
        let mut a: Vec<_> = (0..rows * width)
            .map(|i| ((i * 19) % 257) as f32 / 127. - 1.)
            .collect();
        let mut b = a.clone();
        inverse(&Executor::Cpu, &mut a, &signs, width).unwrap();
        inverse(&Executor::CpuTeam(&team), &mut b, &signs, width).unwrap();
        assert!(a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits()));
    }
}

// Exercise the scaled Fq6 runner with a resident capacity of 64. Alternate
// cooperative and scalar widths on the very same buffers, including partial
// buckets, the inverse greedy pass and a split CPU suffix.
#[cfg(target_os = "linux")]
#[test]
#[ignore = "live Vulkan FITQ Fq6 device"]
fn native_rotated_head_mixed_widths() {
    let dir = tempfile::tempdir().unwrap();
    testkit::write(dir.path());
    let model = crate::fitq_model::FitqModel::open_preverified(dir.path(), true).unwrap();
    let views = model.load().unwrap();
    let mut m = views.matrix("lm_head.weight").unwrap();
    let (k, n) = (2048, 512);
    m.plan.k = k;
    m.plan.n = n;
    m.desc.k = k as u64;
    m.desc.n = n as u64;
    m.desc.rot_in = 128;
    let pattern = |len| {
        (0..len)
            .map(|i| (i * 71 + i / 113) as u8)
            .collect::<Vec<_>>()
    };
    let weights = pattern(m.plan.bytes().unwrap());
    let signs = pattern(k / 8);
    let inverse = pattern(n / 8);
    let scales: Vec<_> = (0..n).map(|i| (1 + i % 17) as f32 / 71.).collect();
    m.weights = &weights;
    m.scales = std::borrow::Cow::Borrowed(&scales);
    m.signs = &signs;
    m.out_signs = Some(&inverse);
    m.checked = Default::default();
    for split in [false, true] {
        let mut head = load(&m, split).unwrap();
        let mut exec = Executor::Cpu;
        for rows in [8, 1, 4, 3, 7, 8, 9, 16, 4] {
            let x: Vec<_> = (0..rows * k)
                .map(|i| ((i * 73 + i / 97) as i8) as f32 / 127.)
                .collect();
            let mut reference = vec![0.; rows * n];
            exec.dense(&m, &x, &mut reference).unwrap();
            let scores = run(&mut head, &m, &x, &mut exec, |_| Ok(())).unwrap();
            assert_eq!(scores.len(), reference.len());
            assert!(scores
                .iter()
                .zip(&reference)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            head.recycle(scores);
            let ids = run_greedy(&mut head, &m, &x, &mut exec, |_| Ok(())).unwrap();
            assert_eq!(ids.len(), rows);
            for (row, id) in reference.chunks_exact(n).zip(ids) {
                assert_eq!(id, Some(greedy(row).unwrap() as u32));
            }
        }
    }
}

#[test]
#[ignore = "requires a Vulkan FITQ Fq6 device"]
fn native_rotated_head_parity() {
    let dir = tempfile::tempdir().unwrap();
    testkit::write(dir.path());
    let model = crate::fitq_model::FitqModel::open_preverified(dir.path(), true).unwrap();
    let views = model.load().unwrap();
    let mut cpu = testkit::session(&views).unwrap();
    let mut gpu = testkit::session(&views).unwrap();
    gpu.enable_adreno().unwrap();
    for rows in [1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 33, 64, 65, 128] {
        let x: Vec<_> = (0..rows * cpu.s.d)
            .map(|i| ((i * 19) % 257) as f32 / 128. - 1.)
            .collect();
        let target = cpu.logits(&mut Executor::Cpu, &x).unwrap();
        let actual = gpu.logits(&mut Executor::Cpu, &x).unwrap();
        let Weight::Packed(m) = &gpu.output.weight else {
            unreachable!()
        };
        if rows == 1 {
            let i = greedy(&target).unwrap();
            assert_eq!(
                proposal(gpu.gpu.as_mut().unwrap(), m, &x, &mut Executor::Cpu, true).unwrap(),
                (i, svd::margin(&target, i))
            );
        }
        let winners = run_greedy(gpu.gpu.as_mut().unwrap(), m, &x, &mut Executor::Cpu, |_| {
            Ok(())
        })
        .unwrap();
        assert_eq!(
            winners,
            target
                .chunks_exact(m.plan.n)
                .map(|row| Some(greedy(row).unwrap() as u32))
                .collect::<Vec<_>>()
        );
        assert_eq!(target.len(), actual.len());
        assert!(target
            .iter()
            .zip(&actual)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    // Recycled storage must be completely overwritten, including a partial
    // dispatch bucket. Check both draft and K=5 and K=8 verification sizes.
    for rows in [1, 6, 9, 16] {
        let x = vec![0.25; rows * cpu.s.d];
        let mut first = gpu.logits(&mut Executor::Cpu, &x).unwrap();
        let ptr = first.as_ptr();
        first.fill(f32::NAN);
        gpu.recycle_logits(first);
        gpu.recycle_logits(Vec::new());
        let next = gpu.logits(&mut Executor::Cpu, &x).unwrap();
        assert_eq!(ptr, next.as_ptr());
        let reference = cpu.logits(&mut Executor::Cpu, &x).unwrap();
        assert!(next
            .iter()
            .zip(reference)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    for token in [1, 17, 93] {
        let target = cpu.step(token).unwrap();
        let actual = gpu.step(token).unwrap();
        assert_eq!(greedy(&actual).unwrap(), greedy(&target).unwrap());
        assert!(target
            .iter()
            .zip(&actual)
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
}

#[test]
#[ignore = "requires Adreno Vulkan"]
fn native_rotated_head_parity_split() {
    let dir = tempfile::tempdir().unwrap();
    testkit::write(dir.path());
    let model = crate::fitq_model::FitqModel::open_preverified(dir.path(), true).unwrap();
    let views = model.load().unwrap();
    let mut m = views.matrix("lm_head.weight").unwrap();
    // Duplicate a complete rotation on both sides of the split to force ties.
    let weights: Vec<_> = m
        .weights
        .as_chunks::<1536>()
        .0
        .iter()
        .flat_map(|v| v.iter().chain(v))
        .copied()
        .collect();
    let signs = m.out_signs.unwrap().repeat(2);
    m.plan.n *= 2;
    m.weights = &weights;
    m.out_signs = Some(&signs);
    let scales = m.scales.repeat(2);
    let mut boosted = scales.clone();
    for scale in &mut boosted[128..] {
        *scale *= 2.;
    }
    for (boost, values) in [(false, &scales), (true, &boosted)] {
        m.scales = std::borrow::Cow::Borrowed(values);
        m.checked = Default::default();
        let mut head = load(&m, true).unwrap();
        for rows in [1, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16] {
            let x: Vec<_> = (0..m.plan.k * rows)
                .map(|i| (i % 31) as f32 - 15.)
                .collect();
            let mut exec = Executor::Cpu;
            let reference = run(&mut head, &m, &x, &mut exec, |_| Ok(())).unwrap();
            if rows >= 6 {
                let mut bad = x.clone();
                bad[0] = f32::NAN;
                assert!(run_greedy(&mut head, &m, &bad, &mut exec, |_| {
                    panic!("invalid GPU input must not advance MTP")
                })
                .is_err());
                // Failed MTP catch-up must drain the GPU before the next call.
                let err = run_greedy(&mut head, &m, &x, &mut exec, |_| Err(Error::other("prime")));
                assert_eq!(err.unwrap_err().to_string(), "prime");
            }
            let mut calls = 0;
            let ids = run_greedy(&mut head, &m, &x, &mut exec, |_| {
                calls += 1;
                Ok(())
            })
            .unwrap();
            assert_eq!(calls, 1);
            for (id, row) in ids.iter().zip(reference.chunks_exact(m.plan.n)) {
                assert_eq!(*id, Some(greedy(row).unwrap() as u32));
                assert_eq!(id.unwrap() >= 128, boost);
            }
            if rows == 1 {
                let i = greedy(&reference).unwrap();
                let result = proposal(&mut head, &m, &x, &mut exec, true).unwrap();
                assert_eq!(result, (i, svd::margin(&reference, i)));
            }
        }
    }
}

// Explicit --verify-split keeps its original 50% override.
fn calibrated_columns(n: usize) -> Result<usize> {
    let Some(root) = std::env::var_os("XDG_CONFIG_HOME")
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::home_dir().map(|p| p.join(".config")))
    else {
        return Ok(0);
    };
    Ok(plan_columns(
        std::fs::File::open(root.join("oxe/plan.json")),
        n,
    ))
}
use oxe_core::calibrate::plan_columns;
#[test]
fn calibrated_split_is_optional_and_bounded() {
    let json = br#"{"schema":2,"core_team":6,"gpu_cpu_split_pct":25}"#;
    assert_eq!(plan_columns(Ok(&json[..]), 2048), 512);
    let current=br#"{"schema":3,"core_team":6,"accelerator":"adreno","gpu_cpu_split_pct":25,"forecast":{"expected_reuse":4,"saved_ms_per_run":1.5,"pack_ms":3}}"#;
    assert_eq!(plan_columns(Ok(&current[..]), 2048), 512);
    assert_eq!(plan_columns(Ok(&b"{"[..]), 2048), 0);
    let mut oversized = json.to_vec();
    oversized.resize(65537, b' ');
    assert_eq!(plan_columns(Ok(&oversized[..]), 2048), 0);
}
