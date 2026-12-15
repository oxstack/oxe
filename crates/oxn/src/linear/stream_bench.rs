//! Device-only dense image projection probe. All generated inputs are deterministic.
//! Run with the isolated v73 skeleton and --ignored --nocapture.
use super::Window;
use crate::{linear::WeightRows, Backend};

struct Rows(usize, usize);

fn value(i: usize) -> f32 {
    let mut v = (i as u32).wrapping_mul(0x9e3779b9);
    v = (v ^ (v >> 16)).wrapping_mul(0x85ebca6b);
    ((v >> 16) as i16) as f32 / 32768.
}

impl WeightRows for Rows {
    fn shape(&self) -> (usize, usize) {
        (self.0, self.1)
    }
    fn read_row(&self, r: usize, row: &mut [f32]) -> Result<(), String> {
        for (i, x) in row.iter_mut().enumerate() {
            *x = value(r * self.1 + i);
        }
        Ok(())
    }
}

fn relative_error(x: &[f32], y: &[f32], k: usize, o: usize) -> f32 {
    let mut err = 0.;
    let mut norm = 0.;
    for j in 0..1024 {
        let r = j * 197 % (x.len() / k);
        let c = j * 997 % o;
        let z = (0..k).map(|i| value(c * k + i) * x[r * k + i]).sum::<f32>();
        err += (z - y[r * o + c]).powi(2);
        norm += z * z;
    }
    (err / norm).sqrt()
}

#[test]
#[ignore = "requires v73 with dense W4A8"]
fn ideogram_dense_groups() -> Result<(), String> {
    for group in [128, 0, 64] {
        let mut d = crate::device::Device::open(1)?;
        assert!(d.supports_gemm_w4a8());
        let new_window = |dev: Box<dyn Backend>| {
            if group == 0 {
                Window::new(dev, false, None)
            } else {
                Window::new_w4(dev, group, None)
            }
        };
        let mut device = new_window(Box::new(d))?;
        let mut emu = new_window(Box::new(crate::emu::Emu::with_moe_caps(
            8 << 20,
            1,
            crate::CAPS_ALL,
        )))?;
        for (k, o) in [(4608, 13824), (4608, 12288), (12288, 4608), (4608, 4608)] {
            for m in [512, 1024, 1, 1044] {
                let x: Vec<_> = (0..m * k).map(|i| value(i + 80000000)).collect();

                for _ in 0..if matches!(m, 512 | 1024) { 3 } else { 1 } {
                    let before = device.ctx.stats().gemm_s;
                    let y = device.project("probe", &x, k, o, || Ok(Rows(o, k)), None)?;
                    let ms = (device.ctx.stats().gemm_s - before) * 1000.;
                    assert!(y.iter().all(|v| v.is_finite()));
                    let rel = relative_error(&x, &y, k, o);
                    assert!(rel < if group == 0 { 0.01 } else { 0.09 });
                    if m == 1 {
                        // One real row (32 padded) exercises every group and column.
                        let reference = emu.project("probe", &x, k, o, || Ok(Rows(o, k)), None)?;
                        let diff = y
                            .iter()
                            .zip(&reference)
                            .map(|(a, b)| (a - b).powi(2))
                            .sum::<f32>();
                        let norm = reference.iter().map(|v| v * v).sum::<f32>();
                        let delta = (diff / norm).sqrt();
                        eprintln!(
                            "Emu rel-RMSE {} DSP vs Emu {delta}",
                            relative_error(&x, &reference, k, o)
                        );
                        assert!(delta < 0.02);
                    }
                    eprintln!(
                        "group={group} K={k} O={o} M={m} rel-RMSE={rel} GEMM ms={}",
                        ms
                    );
                }
            }
        }
    }
    Ok(())
}
