//! Greedy verification reduces inverse-rotated scores on the device.
//! Full-logit callers use the native CPU inverse on complete output blocks.
use super::*;
use oxe_gpu::fitq2::{CodeId, Mode, Output, OwnedResidentPlan, Plan, Shape};

pub(super) struct Head {
    plan: OwnedResidentPlan,
    // Two single rows can coexist during sampled verification. Keep burst
    // storage separate so a draft never shrinks the initialized verify slab.
    single: [Vec<f32>; 2],
    burst: Vec<f32>,
    width: usize,
}
impl Head {
    pub(super) fn recycle(&mut self, out: Vec<f32>) {
        if out.len() == self.width {
            if let Some(slot) = self.single.iter_mut().find(|v| v.is_empty()) {
                *slot = out;
            }
        } else if out.len() <= 9 * self.width {
            self.burst = out;
        }
    }
}

pub(super) fn load(m: &Matrix<'_>) -> Result<Head> {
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
    let plan = Plan::load(shape, Mode::Scaled, |offset, dst| {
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
    })
}
// Write each A8 block directly into its final coherent Vulkan record.
fn submit<'a>(
    head: &'a mut Head,
    exec: &Executor<'_, '_>,
    m: &Matrix<'_>,
    src: &[f32],
    greedy: bool,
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
        .submit_packed(rows, m.plan.unit, greedy, |records| {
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
                        record[0] = block.sum as u32;
                        record[1] = block.scale.to_bits();
                        bytemuck::cast_slice_mut::<u32, i8>(&mut record[2..])
                            .copy_from_slice(&block.q);
                    }
                    Ok(())
                },
            )
            .map_err(|e| e.to_string())
        })
        .map_err(Error::other)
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
    let mut work = Some(during);
    let mut winners = Vec::with_capacity(rows);
    for src in x.chunks(64 * m.plan.k) {
        let pending = submit(head, exec, m, src, true)?;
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
    } else if rows <= 9 {
        std::mem::take(&mut head.burst)
    } else {
        Vec::new()
    };
    let len = rows * m.plan.n;
    out.reserve_exact(len.saturating_sub(out.len()));
    out.resize(len, 0.);
    let mut work = Some(during);
    for (src, y) in x.chunks(64 * m.plan.k).zip(out.chunks_mut(64 * m.plan.n)) {
        let pending = submit(head, exec, m, src, false)?;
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

#[test]
#[ignore = "requires Adreno with integer dot product and a Vulkan driver"]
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
    for rows in [1, 6, 9] {
        let x = vec![0.25; rows * cpu.s.d];
        let mut first = gpu.logits(&mut Executor::Cpu, &x).unwrap();
        let ptr = first.as_ptr();
        first.fill(f32::NAN);
        gpu.recycle_logits(first);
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
