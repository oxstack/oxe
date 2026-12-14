//! Synthetic block benchmark. Includes weight synthesis and device placement.
use image_dit::ideogram46::{Graph, Weights};
struct Synthetic;
impl Weights for Synthetic {
    fn tensor(&self, _: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        let scale = 1. / (shape[shape.len() - 1] as f32).sqrt();
        Ok(if shape.len() == 1 {
            vec![1.; shape[0]]
        } else {
            (0..shape.iter().product::<usize>())
                .map(|i| (((i as u32).wrapping_mul(2654435761) >> 16) as f32 / 32768. - 1.) * scale)
                .collect()
        })
    }
}
fn main() -> Result<(), String> {
    for mode in std::env::args().skip(1) {
        for rows in [1024, 4096] {
            let n = 128
                + match mode.as_str() {
                    "fast" => rows * 3 / 4,
                    "turbo" => rows / 2,
                    _ => rows,
                };
            let start = std::time::Instant::now();
            let graph = Graph::native(8);
            let x = match mode.as_str() {
                "asm" | "fast" | "turbo" => graph
                    .accelerated(mode == "turbo")
                    .benchmark_block(&Synthetic, n)?,
                "cpu" => graph.benchmark_block(&Synthetic, n)?,
                #[cfg(feature = "device")]
                "fp16" | "w4" | "w8" => {
                    use image_npu::{hybrid::IdeogramHmx, plan::ImageFormat};
                    let dev = IdeogramHmx::new(
                        &Synthetic,
                        &|| Ok(Box::new(oxn::device::Device::open(1)?)),
                        if mode == "w4" {
                            ImageFormat::W4A8
                        } else if mode == "w8" {
                            ImageFormat::W8A8
                        } else {
                            ImageFormat::Fp16
                        },
                    );
                    graph.benchmark_block(&dev, n)?
                }
                _ => return Err("expected cpu, asm, fast, turbo, fp16, w4 or w8".into()),
            };
            let sec = start.elapsed().as_secs_f64();
            assert!(x.iter().all(|a| a.is_finite()));
            println!("{mode} L={n} {sec:.4}s sample={:?}", &x[..3]);
        }
    }
    Ok(())
}
