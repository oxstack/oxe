//! Explicit :fast DiT projections on a single HMX session.
use crate::{backend::HmxWindow, plan::ImageFormat};
use image_dit::declarative::{
    ir::{Op, Reg},
    FastProjection, Weights,
};
use std::cell::RefCell;

pub struct HmxKernels {
    device: RefCell<HmxWindow>,
    format: ImageFormat,
}

#[derive(Clone, Copy)]
struct Tile {
    row: usize,
    col: usize,
    k: usize,
    o: usize,
}
impl Tile {
    fn key(self, name: &str) -> String {
        format!("dit/{name}/{}/{}", self.row, self.col)
    }
}

// Keep even FP16 tiles within the 256 MiB streaming budget. Preserve the
// attention/MLP boundary of FLUX linear2 so the second panel is contiguous.
fn tiles(format: ImageFormat, k: usize, o: usize) -> Vec<Tile> {
    let align = if format == ImageFormat::Fp16 { 32 } else { 128 };
    if k < 128 || !k.is_multiple_of(align) || !o.is_multiple_of(32) {
        return vec![];
    }
    let mut plan = Vec::new();
    let mut col = 0;
    while col < k {
        let width = if k == 15360 && col == 0 {
            3072
        } else {
            (k - col).min(13824)
        };
        let rows = 13824.min((128 << 20) / width / 32 * 32);
        for row in (0..o).step_by(rows) {
            plan.push(Tile {
                row,
                col,
                k: width,
                o: (o - row).min(rows),
            });
        }
        col += width;
    }
    plan
}

struct Panel<'a> {
    data: &'a [f32],
    stride: usize,
    t: Tile,
}
impl oxn::linear::WeightRows for Panel<'_> {
    fn shape(&self) -> (usize, usize) {
        (self.t.o, self.t.k)
    }
    fn read_row(&self, i: usize, out: &mut [f32]) -> Result<(), String> {
        let start = (self.t.row + i) * self.stride + self.t.col;
        out.copy_from_slice(&self.data[start..][..self.t.k]);
        Ok(())
    }
}

impl HmxKernels {
    /// Call from Runner::with_kernels. Scope the optional cache to this immutable checkpoint.
    pub fn new(
        dev: Box<dyn oxn::Backend>,
        format: ImageFormat,
        cache: Option<oxn::linear::stream::Cache>,
        weights: &Weights,
        ops: &[Op],
    ) -> Result<Self, String> {
        let mut order = Vec::new();
        for op in ops {
            if let Op::Linear(src, _, path) = op {
                if *src == Reg::Time {
                    continue;
                }
                let name = format!("{path}.weight");
                let [o, k] = weights.matrix_shape(&name).ok_or("missing projection")?;
                order.extend(
                    tiles(format, k, o)
                        .into_iter()
                        .map(|t| (t.key(&name), t.k, t.o)),
                );
            }
        }
        Ok(Self {
            device: RefCell::new(HmxWindow::new(dev, format, cache, order)?),
            format,
        })
    }
}

impl FastProjection for HmxKernels {
    fn project(
        &self,
        w: &Weights,
        name: &str,
        x: &[f32],
        k: usize,
        o: usize,
    ) -> Result<Option<Vec<f32>>, String> {
        if w.matrix_shape(name) != Some([o, k]) || !x.len().is_multiple_of(k) {
            return Err("invalid HMX projection dimensions".into());
        }
        let plan = tiles(self.format, k, o);
        if plan.is_empty() {
            return Ok(None);
        }
        let mut dev = self.device.borrow_mut();
        let mut data = None;
        let mut y = Vec::new();
        for t in plan {
            let key = t.key(name);
            dev.hint(&key);
            let packed;
            let input = if t.k == k {
                x
            } else {
                packed = x
                    .chunks_exact(k)
                    .flat_map(|r| r[t.col..][..t.k].iter().copied())
                    .collect::<Vec<_>>();
                &packed
            };
            // Materialize at most once, and never on a complete packed-cache hit.
            let part = dev.window.project(
                &key,
                input,
                t.k,
                t.o,
                || {
                    if data.is_none() {
                        data = Some(w.get(name)?)
                    }
                    Ok(Panel {
                        data: data.as_deref().unwrap(),
                        stride: k,
                        t,
                    })
                },
                None,
            )?;
            if t.k == k && t.o == o {
                return Ok(Some(part));
            }
            if y.is_empty() {
                y.resize(
                    (x.len() / k).checked_mul(o).ok_or("projection too large")?,
                    0.,
                )
            }
            for (dst, src) in y.chunks_exact_mut(o).zip(part.chunks_exact(t.o)) {
                let target = &mut dst[t.row..][..t.o];
                if t.col == 0 {
                    target.copy_from_slice(src)
                } else {
                    for (a, b) in target.iter_mut().zip(src) {
                        *a += b
                    }
                }
            }
        }
        Ok(Some(y))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use image_dit::declarative::{Cpu, ImageKernels};
    fn parity(k: usize, o: usize, format: ImageFormat) {
        let weights = Weights::projection_fixture(k, o);
        let dev = Box::new(oxn::emu::Emu::with_moe_caps(
            8 << 20,
            1,
            oxn::CAP_GEMM_W8A8 | oxn::CAP_GEMM_W4A8,
        ));
        let hmx = HmxKernels::new(
            dev,
            format,
            None,
            &weights,
            &[Op::Linear(Reg::A, Reg::B, "p".into())],
        )
        .unwrap();
        let x = (0..3 * k)
            .map(|i| (((i * 17 + i / k) % 23) as f32 - 11.) / 32.)
            .collect::<Vec<_>>();
        let group = [("p", x.as_slice())];
        let expected = Cpu.linear_group(&weights, &group).unwrap();
        let actual = hmx.linear_group(&weights, &group).unwrap();
        assert_eq!(actual[0].len(), 3 * o);
        let error = actual[0]
            .iter()
            .zip(&expected[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("{format:?} k={k} o={o} max abs {error}");
        assert!(
            error
                < if format == ImageFormat::Fp16 {
                    0.005
                } else {
                    0.025
                }
        );
    }
    #[test]
    fn production_tiles() {
        for f in [ImageFormat::Fp16, ImageFormat::W8A8, ImageFormat::W4A8] {
            let shapes = |k, o| {
                tiles(f, k, o)
                    .into_iter()
                    .map(|t| (t.row, t.col, t.k, t.o))
                    .collect::<Vec<_>>()
            };
            assert_eq!(
                shapes(3072, 21504),
                [(0, 0, 3072, 13824), (13824, 0, 3072, 7680)]
            );
            assert_eq!(
                shapes(3840, 20480),
                [(0, 0, 3840, 13824), (13824, 0, 3840, 6656)]
            );
            assert_eq!(
                shapes(15360, 3072),
                [(0, 0, 3072, 3072), (0, 3072, 12288, 3072)]
            );
            assert!(shapes(64, 3072).is_empty());
        }
    }

    #[test]
    fn split_output() {
        parity(128, 21504, ImageFormat::Fp16)
    }
    #[test]
    fn split_input() {
        parity(15360, 32, ImageFormat::Fp16)
    }
    #[test]
    fn quantized() {
        for f in [ImageFormat::W8A8, ImageFormat::W4A8] {
            parity(256, 64, f)
        }
    }
}
