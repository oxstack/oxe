//! Strict FQ6 output head. Errors propagate to the engine without CPU retry.
use super::{invalid, Weight};
use fitq::{activation::Activation128, code::CodeId, cpu::Projection, descriptor::TileOrder};
use std::io::{Error, Result};

const SOURCE: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n#pragma clang fp contract(off)\n",
    include_str!("../../../metal/src/fitq2.metal"),
    include_str!("../../../metal/src/winner.metal"),
    "\0"
);

unsafe extern "C" {
    fn oxe_fitq_head(
        source: *const u8,
        dims: *const u32,
        w: *const u8,
        bytes: usize,
        offset: usize,
        acts: *const Activation128,
        scales: *const f32,
        signs: *const u8,
        greedy: bool,
        out: *mut u32,
    ) -> bool;
}

fn validate(m: &Projection<'_>) -> Result<()> {
    let p = m.plan;
    if p.code != CodeId::Fq6
        || p.order != TileOrder::InputMajor
        || p.n > 262144
        || p.k > 8192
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

fn submit(
    mapping: &[u8],
    m: &Projection<'_>,
    acts: &[Activation128],
    greedy: bool,
) -> Result<Vec<u32>> {
    let (pages, offset) = region(mapping, m)?;
    let p = m.plan;
    let blocks = p.k / 128;
    let rows = acts.len() / blocks;
    if !(1..=16).contains(&rows) || acts.len() != rows * blocks {
        return Err(invalid());
    }
    let dims = [p.n as u32, blocks as u32, rows as u32, p.unit.to_bits()];
    let mut out = vec![0; rows * if greedy { 12 } else { p.n }];
    // SAFETY: validated FQ6 tile count, A8 block stride, signs and row widths.
    // The synchronous command borrows weights only until completion.
    if !unsafe {
        oxe_fitq_head(
            SOURCE.as_ptr(),
            dims.as_ptr(),
            pages.as_ptr(),
            pages.len(),
            offset,
            acts.as_ptr(),
            m.scales.as_ptr(),
            m.out_signs.unwrap().as_ptr(),
            greedy,
            out.as_mut_ptr(),
        )
    } {
        return Err(Error::other(
            "Metal FITQ dispatch or page-aligned binding failed",
        ));
    }
    Ok(out)
}

fn project(mapping: &[u8], weight: &Weight<'_>, x: &[f32], greedy: bool) -> Result<Vec<u32>> {
    let Weight::Packed(m) = weight else {
        return Err(invalid());
    };
    let p = m.projection();
    validate(&p)?;
    if x.len() > 16 * p.plan.k {
        return Err(invalid());
    }
    let mut acts = Vec::new();
    crate::fitq_experts::prepare_into(m, x, &mut acts)?;
    submit(mapping, &p, &acts, greedy)
}

pub(super) fn proposal(
    mapping: &[u8],
    weight: &Weight<'_>,
    x: &[f32],
    check: bool,
) -> Result<(usize, f32)> {
    let r = project(mapping, weight, x, true)?;
    if r.len() != 12 || r[5] != 0 || r[0] >= r[6] {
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
    mapping: &[u8],
    weight: &Weight<'_>,
    x: &[f32],
    winners: Option<&mut Vec<Option<u32>>>,
) -> Result<Vec<f32>> {
    let out = project(mapping, weight, x, winners.is_some())?;
    if let Some(ids) = winners {
        *ids = out
            .as_chunks::<12>()
            .0
            .iter()
            .map(|r| (r[5] == 0 && r[0] < r[6]).then_some(r[0]))
            .collect();
        Ok(Vec::new())
    } else {
        Ok(out.into_iter().map(f32::from_bits).collect())
    }
}

#[test]
#[ignore = "requires Apple GPU"]
fn metal_fitq() {
    check_head(512, 4096, &[1, 4, 8, 9, 16], 20);
}

#[test]
#[ignore = "requires Apple GPU and 364 MiB of synthetic head weights"]
fn metal_fitq_vocab() {
    check_head(2048, 248320, &[1, 4, 8, 9, 16], 3);
}

#[cfg(test)]
fn check_head(k: usize, n: usize, widths: &[usize], reps: usize) {
    use fitq::{cpu::Backend, descriptor::MatrixPlan};
    let plan = MatrixPlan {
        code: CodeId::Fq6,
        order: TileOrder::InputMajor,
        k,
        n,
        unit: CodeId::Fq6.spec().unit,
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
    for &rows in widths {
        let x: Vec<_> = (0..k * rows)
            .map(|i| ((i * 31 % 997) as f32 - 498.) / 511.)
            .collect();
        let mut acts = vec![
            Activation128 {
                q: [0; 128],
                scale: 0.,
                sum: 0
            };
            x.len() / 128
        ];
        Activation128::prepare_rows(&x, k, None, &mut acts).unwrap();
        let mut cpu = vec![0.; rows * n];
        p.project(&acts, &mut cpu, Backend::Auto).unwrap();
        let gpu = submit(&weights, &p, &acts, false).unwrap();
        for (i, (&a, &b)) in cpu.iter().zip(&gpu).enumerate() {
            assert_eq!(
                a.to_bits(),
                b,
                "row width {rows} at {i}: {a} vs {}",
                f32::from_bits(b)
            );
        }
        let top = submit(&weights, &p, &acts, true).unwrap();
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
        for mode in 0..3 {
            let start = std::time::Instant::now();
            for _ in 0..reps {
                if mode == 0 {
                    p.project(&acts, &mut cpu, Backend::Auto).unwrap();
                } else {
                    std::hint::black_box(submit(&weights, &p, &acts, mode == 2).unwrap());
                }
            }
            eprintln!(
                "N={n} M={rows} mode={mode} us={:.2}",
                start.elapsed().as_secs_f64() * 1e6 / reps as f64
            );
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
