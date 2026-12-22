//! The device produces scaled FP32 in the rotated domain. Use the same native
//! inverse transform as CPU projection, once per complete output block.
use super::*;
use oxe_gpu::fitq2::{CodeId, Input, Mode, Output, Plan, Shape};

pub(super) fn load(m: &Matrix<'_>) -> Result<Plan> {
    if m.plan.code != fitq::code::CodeId::Fq6
        || m.plan.order != fitq::descriptor::TileOrder::InputMajor
        || m.desc.rot_out != 128
        || m.weights.len() != m.plan.bytes()?
    {
        return Err(invalid());
    }
    let shape = Shape {
        code: CodeId::Fq6,
        m: 4,
        k: m.plan.k,
        n: m.plan.n,
    };
    Plan::load(shape, Mode::Scaled, |offset, dst| {
        for (word, b) in dst.iter_mut().zip(&m.weights.as_chunks::<4>().0[offset..]) {
            *word = u32::from_le_bytes(*b);
        }
        Ok(())
    })
    .map_err(Error::other)
}
#[derive(Default)]
struct Staging {
    row: Vec<fitq::activation::Activation128>,
    bytes: Vec<i8>,
    sums: Vec<i32>,
    scales: Vec<f32>,
}
thread_local! {
    static STAGING: std::cell::RefCell<Staging> = Default::default();
}
pub(super) fn run(plan: &mut Plan, m: &Matrix<'_>, x: &[f32]) -> Result<Vec<f32>> {
    // One resident weight allocation. The shader reads token-major
    // activations, while CPU batched preparation is block-major.
    let rows = x.len() / m.plan.k;
    if !(1..=4).contains(&rows) || !x.len().is_multiple_of(m.plan.k) {
        return Err(invalid());
    }
    let signs = m.out_signs.ok_or_else(invalid)?;
    if !m.plan.n.is_multiple_of(128) || signs.len() != m.plan.n / 8 {
        return Err(invalid());
    }
    let mut out = vec![0.; 4 * m.plan.n];
    STAGING.with_borrow_mut(|stage| -> Result<()> {
        let Staging {
            row,
            bytes,
            sums,
            scales,
        } = stage;
        bytes.clear();
        sums.clear();
        scales.clear();
        for src in x.chunks_exact(m.plan.k) {
            crate::fitq_experts::prepare_into(m, src, row)?;
            for block in row.iter() {
                bytes.extend_from_slice(&block.q);
                sums.push(block.sum);
                scales.push(block.scale);
            }
        }
        while bytes.len() < 4 * m.plan.k {
            bytes.extend_from_within(..128);
            sums.push(sums[0]);
            scales.push(scales[0]);
        }
        let input = Input {
            a_i8: bytes,
            sum_a: sums,
            alpha_b: scales,
            s_row: &m.scales,
            unit: m.plan.unit,
        };
        plan.run(&input, Output::Scaled(&mut out))
            .map_err(Error::other)
    })?;
    unsafe extern "C" {
        fn fitq_inverse(x: *mut f32, s: *const u8);
    }
    out.truncate(rows * m.plan.n);
    for (block, s) in out
        .as_chunks_mut::<128>()
        .0
        .iter_mut()
        .zip(signs.as_chunks::<16>().0.iter().cycle())
    {
        // SAFETY: the native ABI consumes one 128-lane block and 16 sign bytes.
        unsafe { fitq_inverse(block.as_mut_ptr(), s.as_ptr()) };
    }
    Ok(out)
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
    for rows in [1, 2, 3, 4, 5, 6] {
        let x: Vec<_> = (0..rows * cpu.s.d)
            .map(|i| ((i * 19) % 257) as f32 / 128. - 1.)
            .collect();
        let target = cpu.logits(&mut Executor::Cpu, &x).unwrap();
        let actual = gpu.logits(&mut Executor::Cpu, &x).unwrap();
        assert_eq!(target.len(), actual.len());
        assert!(target
            .iter()
            .zip(actual)
            .all(|(&a, b)| (a - b).abs() <= 1e-5 * (1. + a.abs())));
    }
    for token in [1, 17, 93] {
        let target = cpu.step(token).unwrap();
        let actual = gpu.step(token).unwrap();
        assert_eq!(greedy(&actual).unwrap(), greedy(&target).unwrap());
        assert!(target
            .iter()
            .zip(actual)
            .all(|(&a, b)| (a - b).abs() <= 1e-5 * (1. + a.abs())));
    }
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
}
