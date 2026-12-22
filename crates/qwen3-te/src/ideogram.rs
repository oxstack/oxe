//! Stream one encoder matrix at a time. The native 8B encoder may have
//! BF16 weights, for which Klein's resident Q8_0 repacker is inapplicable.
use crate::{
    encoder::Linears,
    weights::{Kind, Mat, TeWeights},
};
use oxn::linear::{stream::Window, WeightRows};
use std::sync::Mutex;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod apple;

pub(super) struct Stream<'w, 'a> {
    pub w: &'w TeWeights<'a>,
    pub device: Option<Mutex<Window>>,
    pub threads: usize,
    #[cfg(target_arch = "aarch64")]
    pub pool: Option<sched::DetachedPool>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub file: Option<&'w std::fs::File>,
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
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn fused_ffn(&self, layer: usize, x: &[f32], n: usize) -> Option<Vec<f32>> {
        self.apple(layer, &[Kind::Gate, Kind::Up, Kind::Down], x, n)
    }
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
        // These projections consume the same input. Pack once per call,
        // never across layers, prompts or encoder instances.
        #[cfg(target_arch = "aarch64")]
        let mut packed = None;
        for (&kind, out) in kinds.iter().zip(outs) {
            let m = self.w.layers[layer].mat(kind);
            // Only the approximate CpuAuto stream reaches this branch.
            // CpuF32 and the explicit device backend keep their arithmetic.
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if let Some(y) = self.apple(layer, &[kind], x, n) {
                *out = y;
                continue;
            }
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
                #[cfg(target_arch = "aarch64")]
                if matches!((m.k(), m.o()), (4096, 1024 | 4096 | 12288) | (12288, 4096))
                    && (1..=2048).contains(&n)
                    && std::arch::is_aarch64_feature_detected!("i8mm")
                {
                    if x.len() != n * m.k() {
                        return Err("encoder projection input shape mismatch".into());
                    }
                    if let Some(pool) = &self.pool {
                        let a = packed
                            .get_or_insert_with(|| int8_gemm::Packed::from_f32(x, n, m.k(), 256));
                        project_panels(m, a, out, pool)?;
                        continue;
                    }
                }
                cpu(m, x, n, out, self.threads)?;
            }
        }
        Ok(())
    }
}

#[cfg(target_arch = "aarch64")]
pub(super) fn panel_pool(threads: usize) -> Option<sched::DetachedPool> {
    let mut cpus = sched::placement::cluster_strided_cpus(&sched::online_allowed_cpus());
    cpus.truncate(threads.clamp(1, 16));
    if cpus.is_empty() {
        return None;
    }
    sched::DetachedPool::new(&cpus, std::time::Duration::from_micros(100)).ok()
}

/// Quantize each weight panel once. Workers own disjoint output columns
/// and reuse their tile scratch for the entire projection.
#[cfg(target_arch = "aarch64")]
fn project_panels(
    m: &Mat,
    a: &int8_gemm::Packed,
    out: &mut Vec<f32>,
    pool: &sched::DetachedPool,
) -> Result<(), String> {
    use int8_gemm::{gemm, Order, Packed};
    use sched::Team;
    use std::sync::{
        atomic::{AtomicUsize, Ordering},
        OnceLock,
    };
    const WIDTH: usize = 64;
    let (o, k) = m.shape();
    assert!(o.is_multiple_of(WIDTH));
    out.resize(a.n() * o, 0.);
    struct Output(*mut f32);
    // SAFETY: the allocation is fixed until the synchronous team joins.
    // Only the worker claiming a panel can write those columns.
    unsafe impl Sync for Output {}
    impl Output {
        fn scatter(&self, start: usize, stride: usize, n: usize, tile: &[f32]) {
            for (i, row) in tile.as_chunks::<WIDTH>().0.iter().take(n).enumerate() {
                // SAFETY: start is a multiple of WIDTH below stride, n*stride
                // elements are allocated and the tile is worker-local.
                unsafe {
                    self.0
                        .add(i * stride + start)
                        .copy_from_nonoverlapping(row.as_ptr(), WIDTH);
                }
            }
        }
    }
    let dst = Output(out.as_mut_ptr());
    let next = AtomicUsize::new(0);
    let error = OnceLock::new();
    pool.run_job(&|_| {
        let mut w = Packed::zeroed(WIDTH, k, 256);
        let mut row = vec![0.; k];
        let mut tile = vec![0.; a.n().next_multiple_of(8) * WIDTH];
        loop {
            let start = next.fetch_add(WIDTH, Ordering::Relaxed);
            if start >= o || error.get().is_some() {
                break;
            }
            for i in 0..WIDTH {
                if let Err(e) = m.read_row(start + i, &mut row) {
                    let _ = error.set(e);
                    return;
                }
                w.quantize(i, 0, &row);
            }
            gemm(
                a,
                &w,
                0..a.groups(),
                0..w.groups(),
                &mut tile,
                WIDTH,
                Order::Fma,
                false,
            );
            dst.scatter(start, o, a.n(), &tile);
        }
    });
    error.into_inner().map_or(Ok(()), Err)
}

fn cpu(m: &Mat, x: &[f32], n: usize, out: &mut Vec<f32>, threads: usize) -> Result<(), String> {
    let shape = m.shape();
    let o = shape.0;
    #[cfg(target_arch = "aarch64")]
    let k = shape.1;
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

#[cfg(target_arch = "aarch64")]
#[test]
fn shared_input_panels_match_static_shards() {
    if !std::arch::is_aarch64_feature_detected!("i8mm") {
        return;
    }
    let values = |n| {
        (0..n)
            .map(|i: usize| ((i * 71 + i / 11) % 293) as f32 / 127. - 1.)
            .collect::<Vec<_>>()
    };
    let weights = values(256 * 512);
    let x = values(65 * 512);
    for n in [1, 31, 32, 65] {
        let x = &x[..n * 512];
        let a = int8_gemm::Packed::from_f32(x, n, 512, 256);
        for o in [256, 128] {
            let mat = Mat::F32 {
                o,
                k: 512,
                data: (&weights[..o * 512]).into(),
            };
            let mut expected = vec![];
            cpu(&mat, x, n, &mut expected, 1).unwrap();
            for threads in [1, 3, 8] {
                let mut got = vec![f32::NAN; n * o];
                project_panels(&mat, &a, &mut got, &panel_pool(threads).unwrap()).unwrap();
                assert!(got
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits()));
            }
        }
    }
}
