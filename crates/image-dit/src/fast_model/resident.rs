//! Fixed 1024-square Klein 4B schedule. Only time conditioning runs on CPU.
use super::*;
pub use oxe_gpu::image::metal::allocated_bytes;
use oxe_gpu::image::metal::KleinGraph;

const H: usize = 3072;

pub struct ResidentKlein<'a> {
    graph: KleinGraph,
    pool: &'a Workers,
    time_in: Mat,
    time_out: Mat,
    modulation: [Mat; 4],
}
impl<'a> ResidentKlein<'a> {
    pub fn from_source(src: &dyn WeightSource, pool: &'a Workers) -> Result<Self, String> {
        Self::for_mode(src, pool, "strict")
    }
    pub fn for_mode(src: &dyn WeightSource, pool: &'a Workers, mode: &str) -> Result<Self, String> {
        let nd = count_blocks(src, "double_blocks", "img_attn.qkv.weight");
        let ns = count_blocks(src, "single_blocks", "linear1.weight");
        if !(1..=5).contains(&nd) || !(1..=20).contains(&ns) {
            return Err("unsupported Klein depth".into());
        }
        let mut graph = KleinGraph::for_mode(nd as u32, ns as u32, mode)?;
        let mat = |name: &str, rows: usize, k: usize| -> Result<Mat, String> {
            let m = Mat::load(src, name)?;
            if m.rows != rows || m.k != k || m.w.len() != rows * k {
                return Err(format!("invalid {name}"));
            }
            Ok(m)
        };
        for (name, r, k) in [
            ("txt_in.weight", H, 7680),
            ("img_in.weight", H, 128),
            ("final_layer.linear.weight", 128, H),
        ] {
            graph.load(&mat(name, r, k)?.w)?;
        }
        let load =
            |graph: &mut KleinGraph, name: String, rows: usize, k: usize| -> Result<(), String> {
                let (bytes, r, c) = src.q8(&name)?;
                if (r, c) != (rows, k) || bytes.len() != rows * k / 32 * 34 {
                    return Err(format!("invalid {name}"));
                }
                graph.load(&crate::weights::dequant_q8_0(bytes, r, c))
            };
        let scales = |graph: &mut KleinGraph, prefix: &str| -> Result<(), String> {
            let mut v = mat(&format!("{prefix}.query_norm.scale"), 1, 128)?.w;
            v.extend(mat(&format!("{prefix}.key_norm.scale"), 1, 128)?.w);
            graph.load(&v)
        };
        for i in 0..nd {
            for s in ["txt", "img"] {
                let p = format!("double_blocks.{i}.{s}");
                load(&mut graph, format!("{p}_attn.qkv.weight"), 3 * H, H)?;
                scales(&mut graph, &format!("{p}_attn.norm"))?;
                load(&mut graph, format!("{p}_attn.proj.weight"), H, H)?;
                load(&mut graph, format!("{p}_mlp.0.weight"), 6 * H, H)?;
                load(&mut graph, format!("{p}_mlp.2.weight"), H, 3 * H)?;
            }
        }
        for i in 0..ns {
            let p = format!("single_blocks.{i}");
            load(&mut graph, format!("{p}.linear1.weight"), 9 * H, H)?;
            scales(&mut graph, &format!("{p}.norm"))?;
            load(&mut graph, format!("{p}.linear2.weight"), H, 4 * H)?;
        }
        Ok(Self {
            graph,
            pool,
            time_in: mat("time_in.in_layer.weight", H, 256)?,
            time_out: mat("time_in.out_layer.weight", H, H)?,
            modulation: [
                mat("double_stream_modulation_txt.lin.weight", 6 * H, H)?,
                mat("double_stream_modulation_img.lin.weight", 6 * H, H)?,
                mat("single_stream_modulation.lin.weight", 3 * H, H)?,
                mat("final_layer.adaLN_modulation.1.weight", 2 * H, H)?,
            ],
        })
    }

    pub fn step(&mut self, input: &ModelInput) -> Result<Vec<f32>, String> {
        if (input.n_txt, input.n_img) != (512, 4096) {
            return Err("unsupported Klein token schedule".into());
        }
        let emb = timestep_embedding(input.timestep, 256, 10000., 1000.);
        let mut v = self.time_in.apply(self.pool, &emb);
        v.iter_mut().for_each(|x| *x = silu_exact(*x));
        let mut v = self.time_out.apply(self.pool, &v);
        v.iter_mut().for_each(|x| *x = silu_exact(*x));
        let mods: Vec<_> = self
            .modulation
            .iter()
            .flat_map(|m| m.apply(self.pool, &v))
            .collect();
        self.graph.step(&input.txt, &input.img, &input.pe, &mods)
    }
}
