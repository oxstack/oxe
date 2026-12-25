//! Staged Ideogram 4.6 sampling and patch layouts.
use image_dit::ideogram46::{Cache, Graph, Quantized, Weights};
use image_vae::SafeTensors;
use std::path::Path;

pub fn schedule(width: usize, height: usize, steps: usize) -> Result<Vec<f32>, String> {
    if !(1..=64).contains(&steps) || width == 0 || height == 0 {
        return Err("invalid schedule".into());
    }
    let mu = 1.25 + 0.25 * (width as f64 * height as f64 / 262144.).ln();
    let sigmoid = |v: f64| 1. / (1. + (-v).exp());
    let step = 1. / steps as f32;
    Ok((0..=steps)
        .rev()
        .map(|i| {
            let u = if i < steps.div_ceil(2) {
                i as f32 * step
            } else {
                (-((steps - i) as f32)).mul_add(step, 1.)
            };
            let (mut lo, mut hi) = (-10., 10.);
            for _ in 0..60 {
                let m = (lo + hi) * 0.5;
                if 0.5 * libm::erfc(-m * std::f64::consts::FRAC_1_SQRT_2) < u as f64 {
                    lo = m
                } else {
                    hi = m
                }
            }
            (1. - sigmoid(mu + 2.25 * lo)).clamp(sigmoid(-9.), sigmoid(7.5)) as f32
        })
        .collect())
}
pub struct Shards(
    Vec<SafeTensors>,
    Option<gguf::Gguf>,
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))] image_dit::ideogram46::ImageWeights,
);
impl Shards {
    fn new(shards: Vec<SafeTensors>, file: Option<gguf::Gguf>) -> Self {
        Self(
            shards,
            file,
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            Default::default(),
        )
    }
    pub fn open(path: &Path) -> Result<Self, String> {
        if path.is_file() {
            if path.extension().is_some_and(|ext| ext == "gguf") {
                return Ok(Self::new(
                    vec![],
                    Some(gguf::Gguf::open(path).map_err(|e| e.to_string())?),
                ));
            }
            return Ok(Self::new(vec![SafeTensors::streamed(path)?], None));
        }
        let mut shards = vec![];
        for entry in std::fs::read_dir(path).map_err(|e| e.to_string())? {
            let p = entry.map_err(|e| e.to_string())?.path();
            if p.extension().is_some_and(|e| e == "safetensors") {
                if shards.len() >= 32 {
                    return Err("too many shards".into());
                }
                shards.push(SafeTensors::streamed(&p)?)
            }
        }
        Ok(Self::new(shards, None))
    }

    fn quantized(&self, key: &str, k: usize, o: usize) -> Option<Quantized<'_>> {
        let file = self.1.as_ref()?;
        let t = file.header.tensor(key)?;
        if t.shape != [k as u64, o as u64] {
            return None;
        }
        match t.ty {
            gguf::GgmlType::Q8_0 if k.is_multiple_of(32) => {
                Some(Quantized::Q8(file.tensor_data(t)))
            }
            gguf::GgmlType::Q4_K if k.is_multiple_of(256) => {
                Some(Quantized::Q4K(file.tensor_data(t)))
            }
            _ => None,
        }
    }
}
impl Weights for Shards {
    fn bf16_rows(&self, key: &str, shape: &[usize]) -> Result<Option<Vec<u8>>, String> {
        for shard in &self.0 {
            if let Some(bytes) = shard.streamed_bf16(key, shape)? {
                return Ok(Some(bytes));
            }
        }
        if let Some(base) = key.strip_suffix(".attention.o.weight") {
            return self.bf16_rows(&format!("{base}.attention.to_out.0.weight"), shape);
        }
        if let Some(base) = key.strip_suffix(".attention.qkv.weight") {
            if shape != [13824, 4608] {
                return Ok(None);
            }
            let mut bytes = Vec::with_capacity(13824 * 4608 * 2);
            for part in ["q", "k", "v"] {
                let Some(rows) =
                    self.bf16_rows(&format!("{base}.attention.to_{part}.weight"), &[4608, 4608])?
                else {
                    return Ok(None);
                };
                bytes.extend_from_slice(&rows);
            }
            return Ok(Some(bytes));
        }
        Ok(None)
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    fn fused_ffn(&self, layer: usize, x: &[f32]) -> Result<Option<Vec<f32>>, String> {
        Ok(self.2.ffn(self, layer, x))
    }
    fn project_packed(&self, key: &str, x: &[f32], k: usize, o: usize) -> Option<Vec<f32>> {
        let file = self.1.as_ref()?;
        let t = file.header.tensor(key)?;
        let rows = self.quantized(key, k, o)?;
        let result = image_dit::ideogram46::project_quantized(x, rows, k, o);
        file.release_range(t, 0, t.bytes() as usize);
        result
    }
    fn tensor(&self, key: &str, shape: &[usize]) -> Result<Vec<f32>, String> {
        if let Some(file) = &self.1 {
            if let Some(t) = file.header.tensor(key) {
                if !t
                    .shape
                    .iter()
                    .copied()
                    .eq(shape.iter().rev().map(|&x| x as u64))
                {
                    return Err(format!("bad shape for {key}"));
                }
                let data = file.tensor_data(t);
                use gguf::GgmlType as Ty;
                let result = match t.ty {
                    Ty::F32 => data
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|&v| f32::from_le_bytes(v))
                        .collect(),
                    Ty::F16 => data
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&v| int8_gemm::f16_to_f32(u16::from_le_bytes(v)))
                        .collect(),
                    Ty::BF16 => data
                        .as_chunks::<2>()
                        .0
                        .iter()
                        .map(|&v| f32::from_bits(u32::from(u16::from_le_bytes(v)) << 16))
                        .collect(),
                    _ => match shape {
                        &[o, k] => match self.quantized(key, k, o) {
                            Some(Quantized::Q8(b)) => image_dit::weights::dequant_q8_0(b, o, k),
                            Some(Quantized::Q4K(b)) => dequant_q4(b),
                            None => return Err(format!("unsupported matrix {key}")),
                        },
                        _ => return Err(format!("unsupported tensor {key}")),
                    },
                };
                file.release_range(t, 0, t.bytes() as usize);
                return Ok(result);
            }
        }
        if let Some(s) = self.0.iter().find(|s| s.info(key).is_some()) {
            if s.info(key).unwrap().shape != shape {
                return Err(format!("bad shape for {key}"));
            }
            return Ok(s.tensor_f32(key)?.1);
        }
        if let Some(base) = key.strip_suffix(".attention.qkv.weight") {
            let mut qkv = Vec::new();
            for p in ["q", "k", "v"] {
                qkv.extend(self.tensor(&format!("{base}.attention.to_{p}.weight"), &[4608, 4608])?)
            }
            return Ok(qkv);
        }
        if let Some(base) = key.strip_suffix(".attention.o.weight") {
            return self.tensor(&format!("{base}.attention.to_out.0.weight"), shape);
        }
        Err(format!("missing {key}"))
    }
}
// GGML Q4_K CPU fallback. Each pair of 32-value groups shares a byte
// per position. Groups 4..7 store their upper scale bits in groups 0..3.
fn dequant_q4(src: &[u8]) -> Vec<f32> {
    let mut dst = Vec::with_capacity(src.len() / 144 * 256);
    for b in src.as_chunks::<144>().0 {
        let d = int8_gemm::f16_to_f32(u16::from_le_bytes([b[0], b[1]]));
        let min = int8_gemm::f16_to_f32(u16::from_le_bytes([b[2], b[3]]));
        for g in 0..8 {
            let j = g % 4;
            let (sc, mn) = if g < 4 {
                (b[4 + j] & 63, b[8 + j] & 63)
            } else {
                (
                    (b[12 + j] & 15) | ((b[4 + j] >> 6) << 4),
                    (b[12 + j] >> 4) | ((b[8 + j] >> 6) << 4),
                )
            };
            for &q in &b[16 + g / 2 * 32..][..32] {
                dst.push(
                    d * f32::from(sc) * f32::from((q >> (4 * (g % 2))) & 15) - min * f32::from(mn),
                );
            }
        }
    }
    dst
}

pub type Positive<'a> = dyn FnMut(&[f32]) -> Result<Vec<f32>, String> + 'a;

/// The local graph stays on the caller thread. Only the negative RPC is parallel.
pub trait Guidance: Send + Sync {
    fn combine(
        &self,
        step: u32,
        latent: &[f32],
        positive: &mut Positive<'_>,
    ) -> Result<Vec<f32>, String>;
}

pub struct Sampling<'a> {
    pub graph: Graph,
    pub weights: &'a dyn Weights,
    pub grid: (usize, usize),
    pub steps: usize,
    pub threshold: f32,
}
impl Sampling<'_> {
    pub fn run(
        &self,
        text: Vec<f32>,
        refs: &[f32],
        grids: &[(usize, usize)],
        seed: u64,
    ) -> Result<(Vec<f32>, Cache), String> {
        self.run_observed(text, refs, grids, seed, (None, None), |_, _| {})
    }
    pub(crate) fn run_observed(
        &self,
        text: Vec<f32>,
        refs: &[f32],
        grids: &[(usize, usize)],
        seed: u64,
        (mut roi, guidance): (Option<&mut crate::roi::Regions>, Option<&dyn Guidance>),
        mut observe: impl FnMut(usize, &[f32]),
    ) -> Result<(Vec<f32>, Cache), String> {
        let (h, w) = self.grid;
        let graph = if self.threshold >= 0.03 {
            self.graph.accelerated(self.threshold > 0.05)
        } else {
            self.graph
        };
        let mut ctx = self
            .graph
            .prepare(self.weights, text, refs, grids, self.grid)?;
        let mut z = crate::noise::gaussian(seed, h * w * 128);
        let early_ras = self.threshold > 0.05
            && (3..=6).contains(&self.steps)
            && self.grid == (32, 32)
            && refs.is_empty()
            && std::env::var("OXE_IDEOGRAM_EARLY_RAS").as_deref() == Ok("1");
        let short_schedule = self.threshold > 0.05
            && (4..=6).contains(&self.steps)
            && self.grid == (32, 32)
            && refs.is_empty();
        let mut state = if short_schedule {
            Cache::with_linear_predictor()
        } else {
            Cache::default()
        };
        let threshold = if short_schedule { 0.13 } else { self.threshold };
        if let Some(r) = roi.as_ref().filter(|r| r.explicit) {
            graph.restrict_outputs(&mut ctx, &r.active)?;
            let rows: Vec<_> = r
                .active
                .iter()
                .enumerate()
                .filter_map(|(i, &active)| active.then_some(i))
                .collect();
            let mut packed = Vec::with_capacity(rows.len() * 128);
            for &i in &rows {
                packed.extend_from_slice(&z[i * 128..][..128]);
            }
            for (step, t) in schedule(w * 16, h * 16, self.steps)?.windows(2).enumerate() {
                state.pruned += r.active.len() - rows.len();
                if !rows.is_empty() {
                    let v = graph.velocity(self.weights, &ctx, &packed, t[0], None)?;
                    if v.len() != packed.len() {
                        return Err("edit velocity shape".into());
                    }
                    for (a, b) in packed.iter_mut().zip(v) {
                        *a += b * (t[1] - t[0]);
                        if !a.is_finite() {
                            return Err("non-finite edit latent".into());
                        }
                    }
                    for (&i, row) in rows.iter().zip(packed.as_chunks::<128>().0) {
                        z[i * 128..][..128].copy_from_slice(row);
                    }
                }
                observe(step + 1, &z);
            }
            return Ok((z, state));
        }
        for (i, t) in schedule(w * 16, h * 16, self.steps)?.windows(2).enumerate() {
            let is_refresh = roi.is_some() && i == self.steps / 2;
            let margin = 2;
            let limit = if !is_refresh && i >= margin && i + margin < self.steps {
                threshold
            } else {
                0.
            };
            if let Some(r) = roi.as_ref() {
                state.edit_regions(if is_refresh { &[] } else { &r.active });
            }
            let cache = (self.threshold > 0.).then_some((&mut state, limit));
            let v = if let Some(cfg) = guidance {
                cfg.combine(i as u32, &z, &mut |x| {
                    graph.velocity(self.weights, &ctx, x, t[0], None)
                })?
            } else {
                graph.velocity(self.weights, &ctx, &z, t[0], cache)?
            };
            if v.len() != z.len() {
                return Err("invalid velocity shape".into());
            }
            if let Some(r) = roi.as_mut() {
                r.select(&v)?;
            } else if early_ras {
                if self.steps == 3 {
                    state.select_top_regions(&v, 416);
                } else {
                    state.select_regions(&v, 256);
                }
            } else if self.threshold >= 0.03 && i + 1 >= self.steps / 2 {
                state.select_regions(
                    &v,
                    if self.threshold > 0.05 {
                        (h * w).div_ceil(2)
                    } else {
                        (h * w * 3).div_ceil(4)
                    },
                );
            }
            for (j, (a, b)) in z.iter_mut().zip(v).enumerate() {
                if roi.as_ref().is_some_and(|r| !r.active[j / 128]) {
                    continue;
                }
                *a += b * (t[1] - t[0]);
            }
            if !z.iter().all(|x| x.is_finite()) {
                return Err("non-finite latent".into());
            }
            observe(i + 1, &z);
        }
        Ok((z, state))
    }
}

#[derive(serde::Deserialize)]
pub struct Stats {
    pub shift: Vec<f32>,
    pub scale: Vec<f32>,
}
impl Stats {
    pub fn valid(&self) -> bool {
        self.shift.len() == 128
            && self.scale.len() == 128
            && self.scale.iter().all(|&s| s > 0. && s.is_finite())
            && self.shift.iter().all(|s| s.is_finite())
    }
    pub(crate) fn pack(&self, mean: &[f32], h: usize, w: usize, out: &mut Vec<f32>) {
        for y in 0..h {
            for x in 0..w {
                for dy in 0..4 {
                    for dx in 0..4 {
                        let p = ((y * 4 + dy) * w * 4 + x * 4 + dx) * 32;
                        for c in 0..32 {
                            let a = ((dy % 2) * 2 + dx % 2) * 32 + c;
                            out.push((mean[p + c] - self.shift[a]) / self.scale[a])
                        }
                    }
                }
            }
        }
    }
    pub(crate) fn unpack(&self, z: &[f32]) -> Vec<f32> {
        let n = z.len() / 128;
        let mut out = vec![0.; z.len()];
        for (i, row) in z.chunks(128).enumerate() {
            for (a, v) in row.iter().enumerate() {
                out[(a % 32 * 4 + a / 32) * n + i] = v * self.scale[a] + self.shift[a];
            }
        }
        out
    }
}
#[test]
fn increasing_time() {
    let s = schedule(512, 512, 12).unwrap();
    // Pinned scheduler.py, float32 view as i32, reversed into integration order.
    assert_eq!(
        s.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        [
            956392315, 1011768709, 1023469611, 1030886163, 1036569576, 1041960780, 1046743937,
            1050759282, 1054623920, 1058080361, 1060595281, 1063096668, 1065343942
        ]
    );
    assert_eq!(s.len(), 13);
    assert!(s.windows(2).all(|p| p[0] < p[1]));
    assert_eq!(s[0], 0.00012339458);
    assert_eq!(s[12], 0.9994472);
    assert_eq!(s[6], 0.22270013);
}

#[test]
fn speca_refresh_and_strict_isolation() {
    use image_dit::ideogram46::{miniature, Fixture};
    let sample = |threshold| {
        Sampling {
            graph: miniature(1),
            weights: &Fixture,
            grid: (2, 3),
            steps: 12,
            threshold,
        }
        .run(vec![0.2; 104], &[0.1; 512], &[(1, 1)], 7)
        .unwrap()
    };
    let (reference, strict) = sample(0.);
    assert_eq!(strict.skips, 0);
    let (exact, rejected) = sample(f32::MIN_POSITIVE);
    assert_eq!(reference, exact);
    assert!(rejected.rejected > 0);
    let (predicted, hit) = sample(100.);
    assert!(hit.skips > 0 && hit.frozen > 0);
    assert_ne!(reference, predicted);
    assert_eq!(predicted, sample(100.).0);
    assert_eq!(reference, sample(0.).0);
}

#[test]
fn reference_pack_and_output_unpatch() {
    let stats = Stats {
        shift: (0..128).map(|i| i as f32).collect(),
        scale: vec![2.; 128],
    };
    let mean: Vec<_> = (0..512).map(|i| i as f32).collect();
    let mut refs = vec![];
    stats.pack(&mean, 1, 1, &mut refs);
    assert_eq!(refs.len(), 512);
    assert_eq!(refs[32], 0.);
    assert_eq!(refs[64], 32.);
    assert_eq!(refs[128], 32.);
    let z = stats.unpack(&[1.; 128]);
    assert_eq!(&z[..5], &[2., 34., 66., 98., 3.]);
}

#[test]
fn packed_q4_high_scale_bits_and_minima() {
    let mut block = [0u8; 144];
    block[..4].copy_from_slice(&[0, 0x3c, 0, 0x38]);
    block[4..16].copy_from_slice(&[65, 130, 195, 4, 69, 134, 199, 8, 0x95, 0xa6, 0xb7, 0xc8]);
    block[16..].fill(0x32);
    let values = dequant_q4(&block);
    for (group, expected) in values
        .as_chunks::<32>()
        .0
        .iter()
        .zip([-0.5, 3., 2.5, 8., 29.5, 93., 80.5, 18.])
    {
        assert!(group.iter().all(|&v| v == expected));
    }
}
