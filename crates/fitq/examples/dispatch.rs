//! Compare complete packed projections on one core. Run with --release.
use fitq::{
    activation::Activation128,
    code::CodeId,
    cpu::{Backend, Projection},
    descriptor::{MatrixPlan, TileOrder},
};
use std::time::Instant;
fn main() -> std::io::Result<()> {
    println!("codec T SDOT_GB/s I8MM_GB/s");
    for &code in CodeId::ALL {
        let k = 2048;
        let n = if code == CodeId::Fq6 { 4096 } else { 512 };
        let plan = MatrixPlan {
            code,
            k,
            n,
            order: if code.name().starts_with('t') && code != CodeId::T1p5 {
                TileOrder::OutputMajor
            } else {
                TileOrder::InputMajor
            },
            unit: 1.,
        };
        let p = Projection {
            plan,
            weights: &vec![85; plan.bytes()?],
            scales: &vec![1.; n],
            out_signs: Some(&vec![37; n / 8]),
        };
        for t in 1..=16 {
            let a = vec![Activation128::prepare(&[0.125; 128], None)?; k / 128 * t];
            let mut y = vec![0.; t * n];
            p.project(&a, &mut y, Backend::Sdot)?;
            let reference = y.clone();
            let mut times = [vec![], vec![]];
            for _ in 0..11 {
                for i in [0, 1, 1, 0] {
                    let be = [Backend::Sdot, Backend::I8mm][i];
                    let v = &mut times[i];
                    let start = Instant::now();
                    p.project(&a, &mut y, be)?;
                    v.push(start.elapsed().as_secs_f64() * 1e6);
                    assert!(reference
                        .iter()
                        .zip(&y)
                        .all(|(a, b)| a.to_bits() == b.to_bits()));
                }
            }
            let [dot, mm] = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            });
            println!(
                "{code:?} {t} {:.4} {:.4}",
                p.weights.len() as f64 / dot / 1000.,
                p.weights.len() as f64 / mm / 1000.
            );
        }
    }
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
    Ok(())
}
