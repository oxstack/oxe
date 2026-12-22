//! Compare complete packed projections on one core. Run with --release.
use fitq::{
    activation::Activation128,
    code::CodeId,
    cpu::{Backend, Projection},
    descriptor::{MatrixPlan, TileOrder},
};
use std::time::Instant;
fn main() -> std::io::Result<()> {
    for code in [CodeId::Fq2p5, CodeId::Fq3p5, CodeId::Fq6] {
        let k = 2048;
        let n = if code == CodeId::Fq6 { 4096 } else { 512 };
        let plan = MatrixPlan {
            code,
            k,
            n,
            order: TileOrder::InputMajor,
            unit: 1.,
        };
        let p = Projection {
            plan,
            weights: &vec![85; plan.bytes()?],
            scales: &vec![1.; n],
            out_signs: Some(&vec![37; n / 8]),
        };
        for t in [4, 5, 8, 16] {
            let a = vec![Activation128::prepare(&[0.125; 128], None)?; k / 128 * t];
            let mut y = vec![0.; t * n];
            p.project(&a, &mut y, Backend::Sdot)?;
            let reference = y.clone();
            let mut times = [vec![], vec![]];
            for _ in 0..21 {
                for (v, be) in times.iter_mut().zip([Backend::Sdot, Backend::I8mm]) {
                    let start = Instant::now();
                    p.project(&a, &mut y, be)?;
                    v.push(start.elapsed().as_secs_f64() * 1e6);
                    assert_eq!(reference, y);
                }
            }
            let [dot, mm] = times.map(|mut v| {
                v.sort_by(f64::total_cmp);
                v[v.len() / 2]
            });
            println!("{code:?} {t} SDOT={dot:.1}us I8MM={mm:.1}us");
        }
    }
    Ok(())
}
