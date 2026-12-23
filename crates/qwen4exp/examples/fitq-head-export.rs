//! Stream the transposed FITQ head for the offline SVD builder.
#[cfg(target_os = "linux")]
fn main() -> std::io::Result<()> {
    use qwen4exp::{
        fitq_experts::{CpuTeam, Executor},
        fitq_model::FitqModel,
    };
    use std::io::{Error, Write};
    let dir = std::env::args_os()
        .nth(1)
        .ok_or_else(|| Error::other("expected model directory"))?;
    let model = FitqModel::open_preverified(std::path::Path::new(&dir), true)?;
    let views = model.load()?;
    let m = views.matrix("lm_head.weight")?;
    let plan = m.projection().plan;
    if (plan.n, plan.k) != (248320, 2048) {
        return Err(Error::other("expected 35B head"));
    }
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(
        &cpus[..cpus.len().min(8)],
        std::time::Duration::from_millis(1),
    )?;
    let team = CpuTeam::new(&pool)?;
    let mut exec = Executor::CpuTeam(&team);
    let mut out = std::io::stdout().lock();
    // Certificate coordinates are the actual dequantized A8 inputs.
    // Probe the linear operator after the input rotation, before A8 rounding
    // can make basis probes differ from a real query.
    let rotated = std::env::args_os().nth(2).is_some_and(|a| a == "--rotated");
    let mut x = vec![0.; 16 * plan.k];
    let mut y = vec![0.; 16 * plan.n];
    // A signed Hadamard transform of a basis vector has constant absolute
    // magnitude within its nonzero block, so A8 introduces no rounding of codes.
    for col in (0..plan.k).step_by(16) {
        x.fill(0.);
        for i in 0..16 {
            x[i * plan.k + col + i] = 1.;
        }
        if rotated {
            let mut a = vec![
                fitq::activation::Activation128 {
                    q: [0; 128],
                    scale: 1.,
                    sum: 0,
                };
                16 * plan.k / 128
            ];
            for i in 0..16 {
                let block = &mut a[col / 128 * 16 + i];
                block.q[(col + i) % 128] = 1;
                block.sum = 1;
            }
            m.projection()
                .project(&a, &mut y, fitq::cpu::Backend::Auto)?;
        } else {
            exec.dense(&m, &x, &mut y)?;
        }
        out.write_all(bytemuck::cast_slice(&y))?;
    }
    Ok(())
}
#[cfg(not(target_os = "linux"))]
fn main() {
    panic!("requires Linux")
}
