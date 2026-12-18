//! Translate Megatron stage names and GGML block names into one checked plan.
//! Shapes below are always in file row-major order (GGML dimensions reversed).
use super::{
    cache::{Expert, Source, Span},
    descriptor::{Block, Descriptor, Ffn, Mixer},
    q8, Batch, Result, Row, Shape, NANO,
};
use half::{bf16, f16};
use rayon::prelude::*;
use serde_json::Value;
use std::{
    collections::{BTreeMap, HashMap},
    fs::File,
    io::Read,
    path::Path,
};

pub const KV_BYTES: u64 = 9 * (256 * 2 + 128) * 2 + 512;
pub const RESERVE: u64 = 3 << 30;
pub fn is_directory(path: &Path) -> bool {
    path.join("params.json").is_file() && path.join("tekken.json").is_file()
}
fn json(path: &Path, max: u64) -> Result<Vec<u8>> {
    let mut buf = Vec::new();
    File::open(path)
        .and_then(|f| f.take(max + 1).read_to_end(&mut buf))
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if buf.len() as u64 > max {
        return Err("oversize metadata".into());
    }
    Ok(buf)
}
#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Float,
    Bfloat,
    Half,
    Fp8,
    Byte,
    Mx,
}
struct Tensor {
    span: Span,
    kind: Kind,
    shape: Vec<usize>,
}
fn identify(hash: &mut blake3::Hasher, path: &Path, file: &File) -> Result<()> {
    use std::os::unix::fs::MetadataExt;
    let path = path.canonicalize().map_err(|e| e.to_string())?;
    let meta = file.metadata().map_err(|e| e.to_string())?;
    hash.update(path.as_os_str().as_encoded_bytes());
    hash.update(&meta.len().to_le_bytes());
    hash.update(&meta.mtime().to_le_bytes());
    hash.update(&meta.mtime_nsec().to_le_bytes());
    Ok(())
}
pub(crate) struct Files {
    fingerprint: [u8; 32],
    st: bool,
    map: HashMap<String, Tensor>,
}
impl Files {
    pub(crate) fn open(path: &Path) -> Result<(Self, Descriptor)> {
        let mut hash = blake3::Hasher::new();
        if path.is_dir() {
            let desc = Descriptor::from_params(&json(&path.join("params.json"), 1 << 20)?)?;
            let index: Value = serde_json::from_slice(&json(
                &path.join("consolidated.safetensors.index.json"),
                12 << 20,
            )?)
            .map_err(|e| e.to_string())?;
            let names = index["weight_map"]
                .as_object()
                .ok_or("missing weight map")?;
            let mut map = HashMap::new();
            for i in 1..=4 {
                let name = format!("consolidated-{i:05}-of-00004.safetensors");
                let src = Source::open(&path.join(&name))?;
                identify(&mut hash, &path.join(&name), &src.file)?;
                let mut file = &src.file;
                let mut len = [0; 8];
                file.read_exact(&mut len).map_err(|e| e.to_string())?;
                let n = u64::from_le_bytes(len);
                if n > 8 << 20 {
                    return Err("oversize safetensors header".into());
                }
                let mut buf = vec![0; n as usize];
                file.read_exact(&mut buf).map_err(|e| e.to_string())?;
                hash.update(&buf);
                let h: Value = serde_json::from_slice(&buf).map_err(|e| e.to_string())?;
                for (k, v) in h.as_object().ok_or("invalid shard")? {
                    if k == "__metadata__" {
                        continue;
                    }
                    if names.get(k).and_then(Value::as_str) != Some(&name[..]) {
                        return Err(format!("bad index entry {k}"));
                    }
                    let num = |x: &Value| {
                        x.as_u64()
                            .and_then(|x| usize::try_from(x).ok())
                            .ok_or("bad tensor extent")
                    };
                    let shape = v["shape"]
                        .as_array()
                        .filter(|a| a.len() <= 8)
                        .ok_or("bad shape")?
                        .iter()
                        .map(num)
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    let start = num(&v["data_offsets"][0])?;
                    let end = num(&v["data_offsets"][1])?;
                    let kind = match v["dtype"].as_str() {
                        Some("BF16") => Kind::Bfloat,
                        Some("F32") => Kind::Float,
                        Some("F16") => Kind::Half,
                        Some("F8_E4M3" | "F8_E4M3FN") => Kind::Fp8,
                        Some("U8" | "F8_E8M0") => Kind::Byte,
                        _ => return Err(format!("unsupported dtype {k}")),
                    };
                    let span = Span::new(
                        &src,
                        (8 + n).checked_add(start as u64).ok_or("offset overflow")?,
                        end.checked_sub(start).ok_or("bad range")?,
                    )?;
                    if map
                        .insert(k.clone(), Tensor { span, kind, shape })
                        .is_some()
                    {
                        return Err("duplicate tensor".into());
                    }
                }
            }
            if map.len() != names.len() {
                return Err("incomplete shards".into());
            }
            Ok((
                Self {
                    fingerprint: *hash.finalize().as_bytes(),
                    st: true,
                    map,
                },
                desc,
            ))
        } else {
            let g = gguf::Gguf::open(path).map_err(|e| e.to_string())?;
            let desc = Descriptor::from_gguf(&g.header)?;
            let source = Source::open(path)?;
            identify(&mut hash, path, &source.file)?;
            if std::env::var_os("OXE_NEMO_PACK_CACHE").is_some() {
                let len = g.header.data_offset;
                let got = std::io::copy(&mut (&source.file).take(len), &mut hash)
                    .map_err(|e| e.to_string())?;
                if got != len {
                    return Err("short GGUF header".into());
                }
            }
            let mut map = HashMap::new();
            for t in &g.header.tensors {
                let kind = match t.ty.0 {
                    0 => Kind::Float,
                    1 => Kind::Half,
                    30 => Kind::Bfloat,
                    39 => Kind::Mx,
                    _ => return Err(format!("unsupported type {}", t.name)),
                };
                let shape = t
                    .shape
                    .iter()
                    .rev()
                    .map(|&x| usize::try_from(x).map_err(|_| "bad shape"))
                    .collect::<std::result::Result<_, _>>()?;
                let span = Span::new(
                    &source,
                    g.header
                        .data_offset
                        .checked_add(t.offset)
                        .ok_or("offset overflow")?,
                    usize::try_from(t.checked_bytes().ok_or("size overflow")?)
                        .map_err(|_| "size overflow")?,
                )?;
                if map
                    .insert(t.name.clone(), Tensor { span, kind, shape })
                    .is_some()
                {
                    return Err("duplicate tensor".into());
                }
            }
            Ok((
                Self {
                    fingerprint: *hash.finalize().as_bytes(),
                    st: false,
                    map,
                },
                desc,
            ))
        }
    }
    fn get(&self, k: &str, shape: &[usize]) -> Result<&Tensor> {
        let t = self.map.get(k).ok_or_else(|| format!("missing {k}"))?;
        let n = shape.iter().product::<usize>();
        let bytes = match t.kind {
            Kind::Float => 4 * n,
            Kind::Bfloat | Kind::Half => 2 * n,
            Kind::Mx => n / 32 * 17,
            _ => n,
        };
        if t.shape != shape || t.span.len != bytes {
            return Err(format!("invalid shape or length for {k}"));
        }
        Ok(t)
    }
    fn experts(&self, p: &str, b: usize, s: Shape) -> Result<Vec<Expert>> {
        let matrix = |id, up| -> Result<_> {
            let (proj, gg, r, c) = if up {
                ("w1", "up", s.hidden, s.latent)
            } else {
                ("w2", "down", s.latent, s.hidden)
            };
            if self.st {
                let k = format!("{p}experts.{id}.{proj}.weight");
                let a = self.get(&k, &[r, c / 2])?;
                let scale = self.get(&format!("{k}_scale"), &[r, c / 32])?;
                if a.kind != Kind::Byte || scale.kind != Kind::Byte {
                    return Err(format!("invalid packed {k}"));
                }
                Ok((a.span.clone(), Some(scale.span.clone())))
            } else {
                let t = self.get(&format!("blk.{b}.ffn_{gg}_exps.weight"), &[s.experts, r, c])?;
                if t.kind != Kind::Mx {
                    return Err("expected MXFP4".into());
                }
                let len = r * c / 32 * 17;
                Ok((t.span.part(id * len, len), None))
            }
        };
        (0..s.experts)
            .map(|id| Ok(Expert([matrix(id, true)?, matrix(id, false)?])))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DenseQuantMode {
    Bf16,
    Q8,
    Mixed4,
    Mixed4Agg,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExpertInputQuant {
    Fp32,
    Q8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Backend {
    pub dense: DenseQuantMode,
    pub expert_input: ExpertInputQuant,
}
impl Backend {
    pub(crate) fn from_env() -> Result<Self> {
        Self::from_lookup(|key| std::env::var(key))
    }
    fn from_lookup(
        var: impl Fn(&str) -> std::result::Result<String, std::env::VarError>,
    ) -> Result<Self> {
        use std::env::VarError::NotPresent;
        let dense = match var("OXE_NEMO_DENSE_QUANT").as_deref() {
            Ok("bf16") | Err(NotPresent) => DenseQuantMode::Bf16,
            Ok("q8_0") => DenseQuantMode::Q8,
            Ok("mixed4") => DenseQuantMode::Mixed4,
            Ok("mixed4_agg") => DenseQuantMode::Mixed4Agg,
            _ => return Err("expected OXE_NEMO_DENSE_QUANT=bf16|q8_0|mixed4|mixed4_agg".into()),
        };
        let expert_input = match var("OXE_NEMO_EXPERT_INPUT_QUANT").as_deref() {
            Ok("fp32") | Err(NotPresent) => ExpertInputQuant::Fp32,
            Ok("q8_0") => ExpertInputQuant::Q8,
            _ => return Err("expected OXE_NEMO_EXPERT_INPUT_QUANT=fp32|q8_0".into()),
        };
        Ok(Self {
            dense,
            expert_input,
        })
    }
    pub fn identity(self) -> String {
        let dense = match self.dense {
            DenseQuantMode::Bf16 => "bf16",
            DenseQuantMode::Q8 => "q8_0",
            DenseQuantMode::Mixed4 => "mixed4",
            DenseQuantMode::Mixed4Agg => "mixed4_agg",
        };
        let expert = match self.expert_input {
            ExpertInputQuant::Fp32 => "fp32",
            ExpertInputQuant::Q8 => "q8_0",
        };
        format!(
            "dense={dense} rotation_seed={:016x} expert_input={expert}",
            crate::rotation::SEED
        )
    }
}
pub fn backend_id() -> Result<String> {
    Ok(Backend::from_env()?.identity())
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MatrixPolicy {
    Native,
    PeakQ8,
    Q8,
    Rotated,
}
impl DenseQuantMode {
    fn policy(self, key: &str, mixer: Mixer, kind: Kind, cols: usize) -> MatrixPolicy {
        use MatrixPolicy::*;
        if !cols.is_multiple_of(32)
            || matches!(
                key,
                "token_embd" | "ffn_gate_inp" | "ssm_alpha" | "ssm_beta"
            )
        {
            return Native;
        }
        match self {
            Self::Bf16 => Native,
            Self::Q8 => {
                if kind == Kind::Bfloat {
                    PeakQ8
                } else {
                    Native
                }
            }
            Self::Mixed4 | Self::Mixed4Agg => match key {
                "ffn_up" | "ffn_down" | "ffn_up_shexp" | "ffn_down_shexp" => Rotated,
                "attn_output" | "attn_gate" | "attn_q" if mixer == Mixer::Gdp => Rotated,
                "attn_k" if mixer == Mixer::Gdp => Q8,
                "attn_v" if mixer != Mixer::Gdp => Native,
                "attn_v" | "ffn_latent_down" | "ffn_latent_up" | "output" => {
                    if self == Self::Mixed4Agg {
                        Rotated
                    } else {
                        Q8
                    }
                }
                _ => Native,
            },
        }
    }
}

// Each worker holds at most 32 source rows plus one FP32 row. Split at
// head boundaries so rank-major destinations read contiguous source tiles.
fn repack<T: Send>(
    t: &Tensor,
    scale: Option<&Tensor>,
    rank_heads: Option<usize>,
    m: &Matrix,
    dst: &mut [T],
    stride: usize,
    encode: impl Fn(&mut [f32], &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    let group = rank_heads.map_or(m.rows, |h| m.rows / (3 * h));
    let tile = 1usize << group.trailing_zeros().min(5);
    let read = |tensor: &Tensor, start: usize, n: usize| {
        let size = tensor.span.len / m.rows;
        tensor.span.part(start * size, n * size).read(false)
    };
    dst.par_chunks_mut(tile * stride)
        .enumerate()
        .try_for_each_init(
            || vec![0.; m.cols],
            |row, (i, out)| {
                let start = i * tile;
                let source = if let Some(h) = rank_heads {
                    let j = start / group;
                    ((j % h) * 3 + j / h) * group + start % group
                } else {
                    start
                };
                let n = out.len() / stride;
                let src = Matrix {
                    kind: t.kind,
                    cols: m.cols,
                    rows: n,
                    disk: None,
                    packed: Default::default(),
                    mixed_q8: vec![],
                    data: read(t, source, n)?,
                    scales: scale
                        .map(|q| read(q, source, n))
                        .transpose()?
                        .unwrap_or_default(),
                };
                for (j, block) in out.chunks_exact_mut(stride).enumerate() {
                    src.row(j, row);
                    encode(row, block)?;
                }
                Ok(())
            },
        )
}

pub(crate) struct Matrix {
    disk: Option<Span>,
    packed: q8::Packed,
    mixed_q8: Vec<q8::Block>,
    kind: Kind,
    data: Vec<u8>,
    scales: Vec<u8>,
    cols: usize,
    rows: usize,
}
impl Matrix {
    fn row(&self, i: usize, out: &mut [f32]) {
        let start = i * self.cols;
        match self.kind {
            Kind::Fp8 => {
                for (j, x) in out.iter_mut().enumerate() {
                    *x = crate::fp8_e4m3::dequant(
                        self.data[start + j],
                        self.scales[(start + j) / 32],
                    )
                }
            }
            Kind::Float => {
                for (x, b) in out
                    .iter_mut()
                    .zip(self.data[start * 4..].as_chunks::<4>().0)
                {
                    *x = f32::from_le_bytes(*b)
                }
            }
            Kind::Bfloat => {
                for (x, b) in out
                    .iter_mut()
                    .zip(self.data[start * 2..].as_chunks::<2>().0)
                {
                    *x = bf16::from_le_bytes(*b).to_f32()
                }
            }
            Kind::Half => {
                for (x, b) in out
                    .iter_mut()
                    .zip(self.data[start * 2..].as_chunks::<2>().0)
                {
                    *x = f16::from_le_bytes(*b).to_f32()
                }
            }
            _ => unreachable!(),
        }
    }
    pub fn embed(&self, id: u32) -> Result<Row> {
        if id as usize >= self.rows {
            return Err("invalid embedding id".into());
        }
        if let Some(span) = &self.disk {
            let len = self.cols * 2;
            let data = span.part(id as usize * len, len).read(false)?;
            return Ok(data
                .as_chunks::<2>()
                .0
                .iter()
                .map(|b| bf16::from_le_bytes(*b).to_f32())
                .collect());
        }
        let mut row = vec![0.; self.cols];
        self.row(id as usize, &mut row);
        Ok(row)
    }
    // One expansion per weight row for all lanes. The reduction order is
    // independent of batch width, worker count and scheduling.
    pub fn apply(&self, x: &Batch) -> Batch {
        self.prefix(x, self.rows)
    }
    pub fn rotated(&self) -> bool {
        self.kind == Kind::Mx
    }
    pub fn prefix(&self, x: &Batch, rows: usize) -> Batch {
        self.project_rows(&q8::Shared::new(x), rows, None)
    }
    pub fn shared(&self, x: &q8::Shared<'_>) -> Batch {
        self.project(x, None)
    }
    pub fn project(&self, input: &q8::Shared<'_>, shared: Option<&crate::mxfp4::Rotated>) -> Batch {
        self.project_rows(input, self.rows, shared)
    }
    fn project_rows(
        &self,
        input: &q8::Shared<'_>,
        rows: usize,
        shared: Option<&crate::mxfp4::Rotated>,
    ) -> Batch {
        let x = input.rows;
        let rows = rows.min(self.rows);
        if !self.packed.codes.is_empty() {
            return input.apply(&self.packed, rows);
        }
        if !self.mixed_q8.is_empty() {
            return input.apply(self.mixed_q8.as_slice(), rows);
        }
        if self.rotated() {
            let stride = self.cols / 32 * 17;
            let local;
            let inputs = if let Some(inputs) = shared {
                inputs
            } else {
                local = crate::mxfp4::Rotated::new(x);
                &local
            };
            return inputs.apply(&self.data[..rows * stride], stride);
        }
        let mut out = vec![0.; rows * x.len()];
        // GDP alpha and beta already run inside the Q/K/V projection
        // scope. Keep these small projections on their current worker.
        out.par_chunks_mut(x.len())
            .with_min_len(if rows <= 72 { rows.max(1) } else { 16 })
            .enumerate()
            .for_each_init(
                || vec![0.; self.cols],
                |w, (i, y)| {
                    self.row(i, w);
                    for (dst, v) in y.iter_mut().zip(x) {
                        let mut a = [0.; 8];
                        for (l, r) in w.as_chunks::<8>().0.iter().zip(v.as_chunks::<8>().0) {
                            for j in 0..8 {
                                a[j] += l[j] * r[j]
                            }
                        }
                        *dst = a.iter().sum();
                    }
                },
            );
        (0..x.len())
            .map(|i| out[i..].iter().step_by(x.len()).copied().collect())
            .collect()
    }
}

#[derive(Default)]
pub(crate) struct Weights {
    pub m: HashMap<String, Matrix>,
    pub v: HashMap<String, Row>,
    pub experts: Vec<Expert>,
}
pub(crate) struct Plan {
    pub fingerprint: [u8; 32],
    pub blocks: Vec<(Block, Weights)>,
    pub root: Weights,
    pub bytes: u64,
    pub backend: Backend,
}

#[cfg(test)]
impl Plan {
    pub fn resident_bytes(&self) -> u64 {
        self.blocks
            .iter()
            .map(|(_, w)| w)
            .chain([&self.root])
            .map(|w| {
                let matrices =
                    w.m.values()
                        .map(|m| {
                            m.data.len()
                                + m.scales.len()
                                + m.packed.codes.len() * 32
                                + m.packed.peaks.len() * 2
                                + std::mem::size_of_val(m.mixed_q8.as_slice())
                        })
                        .sum::<usize>();
                let vectors = w.v.values().map(|v| v.len() * 4).sum::<usize>();
                (matrices + vectors) as u64
            })
            .sum()
    }
}
#[derive(Clone, Copy)]
enum Transform {
    Plain,
    Read,
    Write,
    Mix,
    A,
    Rank,
}
use Transform::*;
impl Files {
    pub(crate) fn plan(
        &self,
        desc: &Descriptor,
        s: Shape,
        load: bool,
        backend: Backend,
    ) -> Result<Plan> {
        let mut plan = Plan {
            fingerprint: self.fingerprint,
            blocks: vec![],
            root: Weights::default(),
            bytes: 0,
            backend,
        };
        let d = s.d;
        for (b, &block) in desc
            .trunk
            .iter()
            .chain([&desc.mtp])
            .enumerate()
            .chain([(41, &desc.mtp)])
        {
            let draft = b == 40;
            let root = b == 41;
            let stage = b + desc.trunk[..b.min(40)]
                .iter()
                .filter(|l| l.ffn != Ffn::None)
                .count();
            let p = if root {
                String::new()
            } else if draft {
                "mtp_layers.0.".into()
            } else {
                format!("layers.{stage}.")
            };
            let mut w = Weights::default();
            let mut add = |key: &str, raw: &str, r: usize, c: usize, op: Transform| -> Result<()> {
                let gg = format!(
                    "{}{}{}",
                    if root {
                        String::new()
                    } else {
                        format!("blk.{b}.")
                    },
                    key,
                    if key.ends_with(".bias") {
                        ""
                    } else {
                        ".weight"
                    }
                );
                let raw = if block.ffn == Ffn::Dense && raw.starts_with("ffn") {
                    format!("layers.{}.{raw}", stage + 1)
                } else if raw.starts_with("mtp_") {
                    raw.to_owned()
                } else {
                    format!("{p}{raw}")
                };
                let name = if self.st { &raw } else { &gg };
                let shape = if matches!(op, Mix) && !self.st {
                    vec![3, 3]
                } else if r == 0 {
                    vec![c]
                } else {
                    vec![r, c]
                };
                let t = self.get(name, &shape)?;
                if matches!(t.kind, Kind::Mx | Kind::Byte) {
                    return Err(format!("invalid dense {name}"));
                }
                let scale = if t.kind == Kind::Fp8 {
                    if r == 0 || !c.is_multiple_of(32) {
                        return Err("bad FP8 tensor".into());
                    }
                    let q = self.get(&raw.replace(".weight", ".qscale_weight"), &[r, c / 32])?;
                    if q.kind != Kind::Byte {
                        return Err("expected UE8M0".into());
                    }
                    Some(q)
                } else {
                    None
                };
                let vector = r == 0 || key.contains("conv");
                let policy = if vector {
                    MatrixPolicy::Native
                } else {
                    backend.dense.policy(key, block.mixer, t.kind, c)
                };
                let disk = key == "token_embd" && t.kind == Kind::Bfloat;
                let blocks = r.checked_mul(c / 32).ok_or("block count overflow")?;
                let bytes = match policy {
                    MatrixPolicy::Rotated => blocks.checked_mul(17),
                    MatrixPolicy::PeakQ8 => blocks.checked_mul(34),
                    MatrixPolicy::Q8 => blocks.checked_mul(std::mem::size_of::<q8::Block>()),
                    MatrixPolicy::Native if disk => Some(0),
                    MatrixPolicy::Native if vector || key == "ffn_gate_inp" => {
                        r.max(1).checked_mul(c).and_then(|n| n.checked_mul(4))
                    }
                    MatrixPolicy::Native => t.span.len.checked_add(scale.map_or(0, |q| q.span.len)),
                }
                .ok_or("matrix size overflow")?;
                plan.bytes = plan
                    .bytes
                    .checked_add(bytes as u64)
                    .ok_or("plan size overflow")?;
                if !load {
                    return Ok(());
                }
                let mut m = Matrix {
                    kind: t.kind,
                    packed: Default::default(),
                    mixed_q8: vec![],
                    disk: disk.then(|| t.span.clone()),
                    data: if disk || matches!(policy, MatrixPolicy::Rotated | MatrixPolicy::Q8) {
                        vec![]
                    } else {
                        t.span.read(false)?
                    },
                    scales: if let Some(q) = scale.filter(|_| policy == MatrixPolicy::Native) {
                        q.span.read(false)?
                    } else {
                        vec![]
                    },
                    cols: c,
                    rows: r,
                };
                let rank = (self.st && matches!(op, Rank)).then_some(s.heads);
                if policy == MatrixPolicy::Rotated {
                    let mut data = vec![0; bytes];
                    repack(t, scale, rank, &m, &mut data, c / 32 * 17, |row, dst| {
                        crate::rotation::rotate(row);
                        crate::mxfp4::pack_row(row, dst)
                    })?;
                    m.kind = Kind::Mx;
                    m.data = data;
                } else if policy == MatrixPolicy::Q8 {
                    let mut packed = vec![
                        q8::Block {
                            scale: 0.,
                            values: [0; 32]
                        };
                        blocks
                    ];
                    repack(t, scale, rank, &m, &mut packed, c / 32, q8::pack_row)?;
                    m.mixed_q8 = packed;
                } else if rank.is_some() {
                    for data in [&mut m.data, &mut m.scales] {
                        if data.is_empty() {
                            continue;
                        }
                        let n = data.len() / (3 * s.heads);
                        let old = data.clone();
                        for (i, row) in data.chunks_exact_mut(n).enumerate() {
                            let j = (i % s.heads) * 3 + i / s.heads;
                            row.copy_from_slice(&old[j * n..][..n]);
                        }
                    }
                }
                if vector {
                    let mut v = vec![0.; shape.iter().product()];
                    for (i, row) in v.chunks_mut(c).enumerate() {
                        m.row(i, row)
                    }
                    if self.st {
                        for x in &mut v {
                            *x = match op {
                                Read => 1. / (1. + (-*x).exp()),
                                Write => 2. / (1. + (-*x).exp()),
                                Mix => 1. - 0.1 / (1. + x.exp()),
                                A => -x.exp(),
                                _ => *x,
                            }
                        }
                    } else if matches!(op, Mix) {
                        if v.iter().enumerate().any(|(i, &x)| i % 4 != 0 && x != 0.) {
                            return Err("non-diagonal retention".into());
                        }
                        v = vec![v[0], v[4], v[8]];
                    }
                    w.v.insert(key.into(), v);
                } else {
                    if key == "ffn_gate_inp" && m.kind != Kind::Float {
                        let mut data = Vec::with_capacity(r * c * 4);
                        let mut row = vec![0.; c];
                        for i in 0..r {
                            m.row(i, &mut row);
                            data.extend(row.iter().flat_map(|v| v.to_le_bytes()));
                        }
                        m.data = data;
                        m.scales = vec![];
                        m.kind = Kind::Float;
                    }
                    if policy == MatrixPolicy::PeakQ8 {
                        m.packed = q8::pack(&m.data)?;
                        m.data = vec![];
                    }
                    w.m.insert(key.into(), m);
                }
                Ok(())
            };
            if root {
                add("token_embd", "tok_embeddings.weight", s.vocab, d, Plain)?;
                add("output", "output.weight", s.vocab, d, Plain)?;
                add("output_norm", "norm.weight", 0, d, Plain)?;
                add(
                    "hc_head_read",
                    "wide_residual_readout.read_logit",
                    0,
                    3,
                    Read,
                )?;
                plan.root = w;
                break;
            }
            if draft {
                add("nextn.eh_proj", "mtp_linear.weight", d, 2 * d, Plain)?;
                add("nextn.enorm", "mtp_norm_e.weight", 0, d, Plain)?;
                add("nextn.hnorm", "mtp_norm_h.weight", 0, d, Plain)?;
                add("nextn.shared_head_norm", "mtp_norm.weight", 0, d, Plain)?;
            } else {
                for (k, a) in [("attn", "attention"), ("ffn", "ffn")] {
                    if k == "ffn" && block.ffn == Ffn::None {
                        continue;
                    }
                    for (suffix, src, op) in [
                        ("read", "reader.read_logit", Read),
                        ("write", "writer.write_logit", Write),
                        ("mix", "writer.discount.retention_logit", Mix),
                    ] {
                        add(
                            &format!("hc_{k}_{suffix}"),
                            &format!("{a}_connection.{src}"),
                            0,
                            3,
                            op,
                        )?;
                    }
                }
            }
            add("attn_norm", "attention_norm.weight", 0, d, Plain)?;
            let h = s.heads;
            let k = h * s.dk;
            let v = h * s.dv;
            if block.mixer == Mixer::Gdp {
                for (key, src, r, c, op) in [
                    ("attn_q", "wq.weight", k, d, Plain),
                    ("attn_k", "wk.weight", 3 * k, d, Rank),
                    ("attn_v", "wv.weight", 3 * v, d, Rank),
                    ("attn_output", "wo.weight", d, v, Plain),
                    ("attn_gate", "wo_gate.weight", v, d, Plain),
                    ("ssm_alpha", "w_decay.weight", h, d, Plain),
                    ("ssm_beta", "w_beta.weight", 3 * h, d, Rank),
                    ("ssm_a", "decay.A_log", 0, h, A),
                    ("ssm_dt.bias", "decay.dt_bias", 0, h, Plain),
                    ("ssm_norm", "o_norm.weight", 0, v, Plain),
                ] {
                    add(key, &format!("attention.{src}"), r, c, op)?;
                }
                if self.st {
                    for (a, r, op) in [("q", k, Plain), ("k", 3 * k, Rank), ("v", 3 * v, Rank)] {
                        add(
                            &format!("{a}_conv"),
                            &format!("attention.{a}_conv1d.weight"),
                            r,
                            4,
                            op,
                        )?;
                    }
                } else {
                    add("ssm_conv1d", "", 4 * k + 3 * v, 4, Plain)?
                }
            } else {
                for (key, src, r, c) in [
                    ("attn_q", "wq.weight", s.att * s.q, d),
                    ("attn_k", "wk.weight", s.att, d),
                    ("attn_v", "wv.weight", s.att, d),
                    ("attn_output", "wo.weight", d, s.att * s.q),
                    ("indexer.proj", "indexer.weights_proj.weight", s.ih, d),
                    ("indexer.attn_q_b", "indexer.wq_b.weight", s.ih * s.idx, d),
                    ("indexer.attn_k", "indexer.wk.weight", s.idx, d),
                    ("indexer.k_norm", "indexer.k_norm.weight", 0, s.idx),
                    ("indexer.k_norm.bias", "indexer.k_norm.bias", 0, s.idx),
                    ("indexer.q_norm", "indexer.q_input_norm.weight", 0, d),
                    ("indexer.q_norm.bias", "indexer.q_input_norm.bias", 0, d),
                ] {
                    add(key, &format!("attention.{src}"), r, c, Plain)?;
                }
            }
            if block.ffn != Ffn::None {
                add("ffn_norm", "ffn_norm.weight", 0, d, Plain)?
            }
            match block.ffn {
                Ffn::Dense => {
                    add("ffn_up", "ffn.ffn.w1.weight", s.dense, d, Plain)?;
                    add("ffn_down", "ffn.ffn.w2.weight", d, s.dense, Plain)?
                }
                Ffn::Moe => {
                    if !draft {
                        add("hc_moe_read", "shortcut_moe_reader.read_logit", 0, 3, Read)?
                    }
                    for (key, src, r, c) in [
                        ("ffn_pre_exp_norm", "shortcut_moe_pre_norm.weight", 0, d),
                        ("ffn_gate_inp", "gate.weight", s.experts, d),
                        ("exp_probs_b.bias", "router_biases", 0, s.experts),
                        (
                            "ffn_latent_down",
                            "routed_expert_down_proj.weight",
                            s.latent,
                            d,
                        ),
                        ("ffn_latent_up", "routed_expert_up_proj.weight", d, s.latent),
                        ("ffn_routed_norm", "routed_expert_norm.weight", 0, s.latent),
                        ("ffn_up_shexp", "shared_experts.w1.weight", s.hidden, d),
                        ("ffn_down_shexp", "shared_experts.w2.weight", d, s.hidden),
                    ] {
                        add(key, src, r, c, Plain)?;
                    }
                    w.experts = self.experts(&p, b, s)?;
                }
                Ffn::None => {}
            }
            if load && self.st && block.mixer == Mixer::Gdp {
                let conv = ["q_conv", "k_conv", "v_conv"]
                    .into_iter()
                    .flat_map(|k| w.v.remove(k).unwrap())
                    .collect();
                w.v.insert("ssm_conv1d".into(), conv);
            }
            plan.blocks.push((block, w));
        }
        Ok(plan)
    }
}
pub fn inspect(path: &Path) -> Result<u64> {
    inspect_with_backend(path, NANO, Backend::from_env()?)
}
/// Inspect with the complete environment forwarded to an env_clear child.
pub fn inspect_with_env(path: &Path, environment: &BTreeMap<String, String>) -> Result<u64> {
    inspect_child(path, NANO, environment)
}

pub(crate) fn inspect_child(
    path: &Path,
    shape: Shape,
    environment: &BTreeMap<String, String>,
) -> Result<u64> {
    let backend = Backend::from_lookup(|key| {
        environment
            .get(key)
            .cloned()
            .ok_or(std::env::VarError::NotPresent)
    })?;
    inspect_with_backend(path, shape, backend)
}

fn inspect_with_backend(path: &Path, shape: Shape, backend: Backend) -> Result<u64> {
    let (files, desc) = Files::open(path)?;
    Ok(files.plan(&desc, shape, false, backend)?.bytes)
}
pub(crate) const CHUNK: usize = 8192;
pub(crate) fn initial(ctx: usize, grow: bool) -> usize {
    if grow {
        ctx.min(CHUNK)
    } else {
        ctx
    }
}
pub(crate) fn slots(bytes: u64, positions: usize, avail: u64) -> usize {
    (avail.saturating_sub(bytes + positions as u64 * KV_BYTES + RESERVE)
        / Descriptor::expert_bytes(1).unwrap() as u64)
        .min(29 * 512) as usize
}
pub(crate) fn load(
    path: &Path,
    ctx: usize,
    avail: u64,
    grow: bool,
    backend: Backend,
) -> Result<(Plan, usize)> {
    if !(1..=1048576).contains(&ctx) {
        return Err("invalid context".into());
    }
    let (files, desc) = Files::open(path)?;
    let bytes = files.plan(&desc, NANO, false, backend)?.bytes;
    let slots = slots(bytes, initial(ctx, grow), avail);
    if slots < 80 {
        return Err("insufficient memory for Nano and context".into());
    }
    Ok((files.plan(&desc, NANO, true, backend)?, slots))
}

#[cfg(test)]
pub(crate) fn bench_matrix(rows: usize, cols: usize) -> Matrix {
    let mut seed = 1234567u32;
    let packed = (0..rows * cols / 32)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            std::array::from_fn(|j| seed.rotate_left(j as u32) as i8)
        })
        .collect();
    let packed = q8::Packed {
        codes: packed,
        peaks: vec![0x3c50; rows * cols / 32],
    };
    Matrix {
        disk: None,
        packed,
        mixed_q8: vec![],
        kind: Kind::Bfloat,
        data: vec![],
        scales: vec![],
        rows,
        cols,
    }
}
#[cfg(test)]
pub(crate) fn bench_decay(rows: usize, cols: usize) -> Matrix {
    Matrix {
        disk: None,
        packed: Default::default(),
        mixed_q8: vec![],
        kind: Kind::Bfloat,
        data: vec![0x3a; rows * cols * 2],
        scales: vec![],
        rows,
        cols,
    }
}

#[test]
fn mixed_policy() {
    use MatrixPolicy::*;
    for mode in [DenseQuantMode::Mixed4, DenseQuantMode::Mixed4Agg] {
        let protected = if mode == DenseQuantMode::Mixed4 {
            Q8
        } else {
            Rotated
        };
        let policy = |key, mixer| mode.policy(key, mixer, Kind::Bfloat, 3072);
        for key in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "indexer.attn_q_b",
            "indexer.attn_k",
            "indexer.proj",
        ] {
            assert_eq!(policy(key, Mixer::Dsa), Native);
        }
        for key in ["token_embd", "ffn_gate_inp", "ssm_alpha", "ssm_beta"] {
            assert_eq!(policy(key, Mixer::Gdp), Native);
        }
        for key in [
            "attn_q",
            "attn_output",
            "attn_gate",
            "ffn_up",
            "ffn_down",
            "ffn_up_shexp",
            "ffn_down_shexp",
        ] {
            assert_eq!(policy(key, Mixer::Gdp), Rotated);
        }
        for key in ["attn_v", "ffn_latent_down", "ffn_latent_up", "output"] {
            assert_eq!(policy(key, Mixer::Gdp), protected);
        }
        assert_eq!(policy("attn_k", Mixer::Gdp), Q8);
        assert_eq!(
            mode.policy("attn_output", Mixer::Gdp, Kind::Bfloat, 8),
            Native
        );
    }
}

#[test]
#[ignore = "release microbenchmark, synthetic warm weights"]
fn bench_hadamard_dense() {
    use std::{hint::black_box, time::Instant};
    fn measure<T>(name: &str, count: usize, mut f: impl FnMut() -> T) {
        for _ in 0..10 {
            black_box(f());
        }
        let mut times = [0.; 11];
        for t in &mut times {
            let start = Instant::now();
            for _ in 0..count {
                black_box(f());
            }
            *t = start.elapsed().as_secs_f64() * 1e6 / count as f64;
        }
        times.sort_by(f64::total_cmp);
        println!("{name} median {:.3} us", times[5]);
    }
    let d = 3072;
    let x = vec![(0..d).map(|i| (i as f32).sin()).collect::<Row>()];
    let mut scratch = x[0].clone();
    measure("signed FWHT 24x128", 2000, || {
        crate::rotation::rotate(black_box(&mut scratch))
    });
    for rows in [d, 32768] {
        let q = bench_matrix(rows, d);
        let mut mx = Matrix {
            disk: None,
            packed: Default::default(),
            mixed_q8: vec![],
            kind: Kind::Mx,
            data: vec![0; rows * d / 32 * 17],
            scales: vec![],
            rows,
            cols: d,
        };
        for ((blocks, peaks), dst) in q
            .packed
            .codes
            .chunks_exact(d / 32)
            .zip(q.packed.peaks.chunks_exact(d / 32))
            .zip(mx.data.chunks_exact_mut(d / 32 * 17))
        {
            for (v, (codes, &peak)) in scratch
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(blocks.iter().zip(peaks))
            {
                for (a, z) in v.iter_mut().zip(*codes) {
                    *a =
                        bf16::from_f32(z as f32 * (bf16::from_bits(peak).to_f32() / 127.)).to_f32();
                }
            }
            crate::rotation::rotate(&mut scratch);
            crate::mxfp4::pack_row(&scratch, dst).unwrap();
        }
        for n in [1, 8] {
            rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap()
                .install(|| {
                    println!("{rows}x3072 batch=1 threads={n}");
                    let count = if rows == d { 30 } else { 5 };
                    measure("Q8_0", count, || q.apply(black_box(&x)));
                    measure("rotated MXFP4", count, || mx.apply(black_box(&x)));
                });
        }
    }
}
