//! Stream one encoder matrix at a time. The native 8B encoder may have
//! BF16 weights, for which Klein's resident Q8_0 repacker is inapplicable.
use crate::{
    encoder::Linears,
    weights::{Kind, Mat, TeWeights},
};
use oxn::linear::{stream::Window, WeightRows};
use std::sync::Mutex;

pub(super) struct Stream<'w, 'a> {
    pub w: &'w TeWeights<'a>,
    pub device: Option<Mutex<Window>>,
    pub threads: usize,
}
struct Borrowed<'a>(&'a dyn WeightRows);
impl WeightRows for Borrowed<'_> {
    fn shape(&self) -> (usize, usize) {
        self.0.shape()
    }
    fn read_row(&self, i: usize, dst: &mut [f32]) -> Result<(), String> {
        self.0.read_row(i, dst)
    }
}

impl Linears for Stream<'_, '_> {
    fn name(&self) -> String {
        if self.device.is_some() {
            "hmx-stream"
        } else {
            "cpu-stream"
        }
        .into()
    }
    fn project(
        &self,
        layer: usize,
        kinds: &[Kind],
        x: &[f32],
        n: usize,
        outs: &mut [Vec<f32>],
    ) -> Result<(), String> {
        for (&kind, out) in kinds.iter().zip(outs) {
            let m = self.w.layers[layer].mat(kind);
            if let Some(dev) = &self.device {
                let name = format!("blk.{layer}.{}", kind.gguf());
                let mut dev = dev.lock().map_err(|_| "encoder device unavailable")?;
                // Encoder::encode visits Kind::ALL in order, once per layer.
                let next = Kind::ALL.iter().position(|&k| k == kind).unwrap() + 1;
                let next_layer = layer + next / Kind::ALL.len();
                if let Some(l) = self.w.layers.get(next_layer) {
                    let kind = Kind::ALL[next % Kind::ALL.len()];
                    let mat = l.mat(kind);
                    dev.hint_next(
                        &format!("blk.{next_layer}.{}", kind.gguf()),
                        mat.k(),
                        mat.o(),
                    );
                }
                *out = dev.project(&name, x, m.k(), m.o(), || Ok(Borrowed(m)), None)?;
            } else {
                // Only the approximate CpuAuto stream reaches this branch.
                // CpuF32 and the explicit device backend keep their arithmetic.
                #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                if matches!(kind, Kind::Gate | Kind::Up)
                    && std::env::var("OXE_ANE").is_ok_and(|v| v.trim() == "1")
                    && apple::project(m, x, n, out)
                {
                    continue;
                }
                cpu(m, x, n, out, self.threads)?;
            }
        }
        Ok(())
    }
}

fn cpu(m: &Mat, x: &[f32], n: usize, out: &mut Vec<f32>, threads: usize) -> Result<(), String> {
    let (o, k) = m.shape();
    out.resize(n * o, 0.);
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("i8mm")
        && k.is_multiple_of(256)
        && o.is_multiple_of(8)
    {
        use int8_gemm::{gemm, Order, Packed};
        let a = Packed::from_f32(x, n, k, 256);
        let width = o.div_ceil(threads.clamp(1, 16)).next_multiple_of(8);
        return std::thread::scope(|scope| {
            let mut workers = vec![];
            for start in (0..o).step_by(width) {
                let a = &a;
                let cols = width.min(o - start);
                workers.push(scope.spawn(move || -> Result<_, String> {
                    let mut w = Packed::zeroed(cols, k, 256);
                    let mut r = vec![0.; k];
                    for i in 0..cols {
                        m.read_row(start + i, &mut r)?;
                        w.quantize(i, 0, &r);
                    }
                    let mut tile = vec![0.; n.next_multiple_of(8) * cols];
                    gemm(
                        a,
                        &w,
                        0..a.groups(),
                        0..w.groups(),
                        &mut tile,
                        cols,
                        Order::Fma,
                        false,
                    );
                    Ok((start, cols, tile))
                }));
            }
            for worker in workers {
                let (start, cols, tile) =
                    worker.join().map_err(|_| "encoder projection failed")??;
                for (dst, src) in out.chunks_mut(o).zip(tile.chunks(cols)) {
                    dst[start..start + cols].copy_from_slice(src)
                }
            }
            Ok(())
        });
    }
    crate::cpu::gemm_f32(m, x, n, out, threads)
}

#[test]
fn encoder_bf16_projection_handles_partial_token_tiles() {
    let bytes = 0x3e00u16.to_le_bytes().repeat(24 * 256);
    let m = Mat::Bf16 {
        o: 24,
        k: 256,
        bytes: &bytes,
    };
    let mut out = vec![];
    cpu(&m, &vec![0.5; 11 * 256], 11, &mut out, 2).unwrap();
    assert_eq!(out.len(), 11 * 24);
    assert!(out.iter().all(|v| (v - 16.).abs() < 0.001));
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod apple;
