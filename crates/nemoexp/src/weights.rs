//! Translate Megatron stage names and GGML block names into one checked plan.
//! Shapes below are always in file row-major order (GGML dimensions reversed).
mod batch;
pub(crate) mod thin;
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
pub use thin::write_thin_bundle;

// Nine DSA layers including MTP. Preserve the separate 512-byte allowance.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u32)]
pub enum KvMode {
    #[default]
    F16 = 0,
    Fp8 = 1,
    Tq4 = 2,
}
pub fn kv_fp8() -> bool {
    std::env::var("OXE_NEMO_KV_FP8").is_ok_and(|v| v.trim() == "1")
}
pub fn kv_tq4() -> bool {
    crate::tq4::enabled()
}
pub fn kv_mode() -> KvMode {
    if kv_tq4() {
        KvMode::Tq4
    } else if kv_fp8() {
        KvMode::Fp8
    } else {
        KvMode::F16
    }
}
pub fn kv_budget_mode(mode: KvMode) -> u64 {
    match mode {
        KvMode::F16 => KV_BYTES,
        KvMode::Fp8 => 9 * (256 * 2 + 192 + 3 * 4) + 512,
        // 340 B/tok/layer TQ4 payload (4*34 K + 4*34 V + 2*34 index).
        // Nano DSA selects top-2048 via the sparse index so no Quest metadata
        // is allocated on Kv rows.
        KvMode::Tq4 => 9 * (2 * 4 * 34 + 2 * 34) + 512,
    }
}
pub fn kv_budget(fp8: bool) -> u64 {
    kv_budget_mode(if fp8 { KvMode::Fp8 } else { KvMode::F16 })
}
pub const KV_BYTES: u64 = 9 * (256 * 2 + 128) * 2 + 512;
pub const RESERVE: u64 = 3 << 30;
pub fn is_directory(path: &Path) -> bool {
    path.join("params.json").is_file() && path.join("tekken.json").is_file()
}
pub(crate) fn json(path: &Path, max: u64) -> Result<Vec<u8>> {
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
    dtype: &'static str,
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
pub(crate) fn sparse_w2_revision(dense: DenseQuantMode, s: Shape) -> bool {
    !matches!(dense, DenseQuantMode::Bf16 | DenseQuantMode::Q8)
        && s.d.is_multiple_of(128)
        && (s.dense > 0 || s.hidden > 0)
}

pub(crate) struct Files {
    pub(crate) latin: Option<std::sync::Arc<tokenizer::latin::CompactVocab>>,
    mtp_q4: bool,
    fingerprint: [u8; 32],
    st: bool,
    thin: bool,
    map: HashMap<String, Tensor>,
}
fn read_shard(
    src: &std::sync::Arc<Source>,
    hash: &mut blake3::Hasher,
    index: Option<(&serde_json::Map<String, Value>, &str)>,
    map: &mut HashMap<String, Tensor>,
) -> Result<()> {
    let mut file = &src.file;
    let mut len = [0; 8];
    file.read_exact(&mut len).map_err(|e| e.to_string())?;
    let n = u64::from_le_bytes(len);
    if n > 8 << 20 {
        return Err("oversize safetensors header".into());
    }
    let mut buf = vec![0; n as usize];
    file.read_exact(&mut buf).map_err(|e| e.to_string())?;
    // Preserve the legacy four-shard fingerprint. Thin checksums cover
    // the entire file, including the boundary between header and data.
    if index.is_none() {
        hash.update(&len);
    }
    hash.update(&buf);
    let h: Value = serde_json::from_slice(&buf).map_err(|e| e.to_string())?;
    for (k, v) in h.as_object().ok_or("invalid shard")? {
        if k == "__metadata__" {
            continue;
        }
        if let Some((names, name)) = index {
            if names.get(k).and_then(Value::as_str) != Some(name) {
                return Err(format!("bad index entry {k}"));
            }
        } else if thin::routed(k) {
            return Err("routed tensor in thin bundle".into());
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
        let (kind, dtype) = match v["dtype"].as_str() {
            Some("BF16") => (Kind::Bfloat, "BF16"),
            Some("F32") => (Kind::Float, "F32"),
            Some("F16") => (Kind::Half, "F16"),
            Some("F8_E4M3") => (Kind::Fp8, "F8_E4M3"),
            Some("F8_E4M3FN") => (Kind::Fp8, "F8_E4M3FN"),
            Some("U8") => (Kind::Byte, "U8"),
            Some("F8_E8M0") => (Kind::Byte, "F8_E8M0"),
            _ => return Err(format!("unsupported dtype {k}")),
        };
        let span = Span::new(
            src,
            (8 + n).checked_add(start as u64).ok_or("offset overflow")?,
            end.checked_sub(start).ok_or("bad range")?,
        )?;
        if map
            .insert(
                k.clone(),
                Tensor {
                    dtype,
                    span,
                    kind,
                    shape,
                },
            )
            .is_some()
        {
            return Err("duplicate tensor".into());
        }
    }
    Ok(())
}
impl Files {
    pub(crate) fn stq_source(path: &Path) -> Result<Plan> {
        let (files, desc) = Self::open(path)?;
        files.build_plan(&desc, NANO, false, DenseQuantMode::Q8, None, None)
    }
    pub(crate) fn open(path: &Path) -> Result<(Self, Descriptor)> {
        Self::open_with_mtp(path, std::env::var("OXE_NEMO_MTP_Q4").as_deref() == Ok("1"))
    }
    pub(crate) fn open_with_mtp(path: &Path, mtp_q4: bool) -> Result<(Self, Descriptor)> {
        let mut hash = blake3::Hasher::new();
        if path.is_dir() {
            if thin::present(path)? {
                return Err("thin bundle lacks MXFP4 routed shards; open with packed :fast weights via Engine::open_stq or restore the full checkpoint".into());
            }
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
                read_shard(&src, &mut hash, Some((names, &name)), &mut map)?;
            }
            if map.len() != names.len() {
                return Err("incomplete shards".into());
            }
            Ok((
                Self {
                    mtp_q4,
                    latin: None,
                    fingerprint: *hash.finalize().as_bytes(),
                    st: true,
                    thin: false,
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
                    .insert(
                        t.name.clone(),
                        Tensor {
                            dtype: "",
                            span,
                            kind,
                            shape,
                        },
                    )
                    .is_some()
                {
                    return Err("duplicate tensor".into());
                }
            }
            Ok((
                Self {
                    mtp_q4,
                    latin: None,
                    fingerprint: *hash.finalize().as_bytes(),
                    st: false,
                    thin: false,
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
    Q4Had,
    Q4HadAgg,
    Q4HadHead,
    Q45Had,
    Q45HadV,
    Q4HadK,
    AllQ4HeadQ5,
    KlArbitrage,
}

impl DenseQuantMode {
    pub fn name(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8_0",
            Self::Q4Had => "q4_had",
            Self::Q4HadAgg => "q4_had_agg",
            Self::Q4HadHead => "q4_had_head",
            Self::Q45Had => "q45_had",
            Self::Q45HadV => "q45_had_v",
            Self::Q4HadK => "q4_had_k",
            Self::AllQ4HeadQ5 => "all_q4_head_q5",
            Self::KlArbitrage => "kl_arbitrage",
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum MatrixPolicy {
    Native,
    PeakQ8,
    Rotated,
    Q5Had,
}
impl DenseQuantMode {
    // Shortcut MoE shares its mixer's checkpoint stage. Dense FFNs
    // instead occupy the next stage. Use the same mapping for both formats.
    fn preserve(self, key: &str, mixer: Mixer, stage: usize, draft: bool, root: bool) -> bool {
        !draft
            && !root
            && self == Self::KlArbitrage
            && match key {
                "attn_output" => mixer == Mixer::Gdp,
                "ffn_down_shexp" => true,
                "ffn_up_shexp" => matches!(stage, 9 | 45 | 64 | 66),
                "ffn_up" | "ffn_down" => stage == 70,
                _ => false,
            }
    }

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
        let protected = if kind == Kind::Bfloat { PeakQ8 } else { Native };
        match self {
            Self::Bf16 => Native,
            Self::Q8 => protected,
            Self::AllQ4HeadQ5 | Self::KlArbitrage => {
                if key == "output" {
                    Q5Had
                } else {
                    Rotated
                }
            }
            Self::Q4Had
            | Self::Q4HadAgg
            | Self::Q45Had
            | Self::Q45HadV
            | Self::Q4HadK
            | Self::Q4HadHead => match key {
                "ffn_up" | "ffn_down" | "ffn_up_shexp" | "ffn_down_shexp" => Rotated,
                "attn_output" | "attn_gate" | "attn_q" if mixer == Mixer::Gdp => Rotated,
                "attn_k"
                    if mixer == Mixer::Gdp
                        && matches!(self, Self::Q4HadK | Self::Q45Had | Self::Q45HadV) =>
                {
                    Rotated
                }
                "output" if matches!(self, Self::Q45Had | Self::Q45HadV) => Q5Had,
                "output" if self == Self::Q4HadHead => Rotated,
                "attn_v"
                    if mixer == Mixer::Gdp && matches!(self, Self::Q4HadAgg | Self::Q45HadV) =>
                {
                    Rotated
                }
                "ffn_latent_down" | "ffn_latent_up" | "output" if self == Self::Q4HadAgg => Rotated,
                _ => protected,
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
                    #[cfg(target_os = "macos")]
                    registration: Default::default(),
                    kind: t.kind,
                    cols: m.cols,
                    rows: n,
                    disk: None,
                    packed: Default::default(),
                    q5_planes: None,
                    q4_sparse: None,
                    policy: MatrixPolicy::Native,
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

fn beats(score: f32, i: usize, threshold: f32, proposed: usize) -> bool {
    score > threshold || (score == threshold && i < proposed)
}

pub(crate) struct Matrix {
    // Drop Metal registration before the backing weight vectors.
    #[cfg(target_os = "macos")]
    pub(crate) registration: crate::metal::Registration,
    pub(crate) policy: MatrixPolicy,
    disk: Option<Span>,
    pub(crate) packed: q8::Packed,
    pub(crate) q5_planes: Option<crate::q5_planes::Q5Planes>,
    pub(crate) q4_sparse: Option<crate::q4_sparse::Q4SparseCols>,
    kind: Kind,
    pub(crate) data: Vec<u8>,
    scales: Vec<u8>,
    pub(crate) cols: usize,
    pub(crate) rows: usize,
}
/// Single-lane workspace retained across all proposals in a session.
pub(crate) struct SubsetScratch {
    rotated: Row,
    blocks: Vec<q8::Block>,
    pub scores: Row,
}
impl SubsetScratch {
    pub fn new(cols: usize, rows: usize) -> Self {
        Self {
            rotated: vec![0.; cols],
            blocks: Vec::with_capacity(cols / 32),
            scores: vec![0.; rows],
        }
    }
}

impl Matrix {
    pub fn supports_subset(&self) -> bool {
        if self.q4_sparse.is_some() {
            return false;
        }
        matches!(self.policy, MatrixPolicy::Rotated | MatrixPolicy::Q5Had)
            || !self.packed.codes.is_empty()
    }

    /// Groups index complete four-row tiles in the original packed matrix.
    pub fn project_subset(&self, x: &[f32], groups: &[usize], scratch: &mut SubsetScratch) {
        assert_eq!(x.len(), self.cols);
        assert_eq!(groups.len(), scratch.scores.len() / 4);
        let x = if matches!(self.policy, MatrixPolicy::Rotated | MatrixPolicy::Q5Had) {
            scratch.rotated.copy_from_slice(x);
            crate::rotation::rotate(&mut scratch.rotated);
            &scratch.rotated[..]
        } else {
            assert!(!self.packed.codes.is_empty());
            x
        };
        scratch.blocks.clear();
        scratch
            .blocks
            .extend(x.as_chunks::<32>().0.iter().map(q8::Block::quant));
        let input = [scratch.blocks.as_slice()];
        let out = scratch.scores.as_chunks_mut::<1>().0;
        let project = |i: usize, dst: &mut [[f32; 1]]| {
            let group = groups[i];
            assert!(group < self.rows / 4);
            let offset = 4 * group;
            match self.policy {
                MatrixPolicy::Q5Had => {
                    if let Some(planes) = &self.q5_planes {
                        planes.tile_exact(input, offset, dst)
                    } else {
                        crate::q4::Inputs(input).tile::<true>(&self.data, offset, dst, &[])
                    }
                }
                MatrixPolicy::Rotated => {
                    crate::q4::Inputs(input).tile::<false>(&self.data, offset, dst, &[])
                }
                _ => q8::QuantizedBatch(input).tile(&self.packed, offset, dst),
            }
        };
        // Tiny shortlists fit on one worker and need no scheduler allocation.
        if groups.len() <= 8 {
            for (i, dst) in out.chunks_mut(4).enumerate() {
                project(i, dst);
            }
        } else {
            crate::dispatch::chunks(out, 4, 4, project);
        }
    }
}
// A single lane writes directly into its returned row. Wider kernels
// share one interleaved scratch and reuse the deinterleaved rows.
#[derive(Default)]
pub(crate) struct Buffers {
    scratch: Row,
    rows: Batch,
}
impl Buffers {
    pub fn recycle(&mut self, row: Row) {
        if self.rows.len() < crate::MAX_VERIFY_ROWS && row.capacity() > 0 {
            self.rows.push(row);
        }
    }
    pub fn output(&mut self, width: usize, rows: usize) -> Row {
        let mut out = if width == 1 {
            self.rows.pop().unwrap_or_default()
        } else {
            std::mem::take(&mut self.scratch)
        };
        if (9..=crate::MAX_VERIFY_ROWS).contains(&width) {
            // Keep growing full-vocabulary scratch within the admitted width.
            out.reserve_exact((rows * width).saturating_sub(out.len()));
        }
        out.resize(rows * width, 0.);
        out
    }
    pub fn finish(&mut self, flat: Row, width: usize) -> Batch {
        self.finish_prefix(flat, width, width)
    }
    fn finish_prefix(&mut self, flat: Row, width: usize, keep: usize) -> Batch {
        if width == 1 {
            return vec![flat];
        }
        // Process a vocabulary tile while its interleaved scores are hot.
        // A constant stride lets LLVM use deinterleaving loads for short
        // bursts. Only materialize the surviving prefix, including rejection.
        fn unpack<const W: usize>(flat: &[f32], rows: &mut [Row]) {
            for tile in flat.as_chunks::<W>().0.chunks(1024) {
                for (i, row) in rows.iter_mut().enumerate() {
                    row.extend(tile.iter().map(|scores| scores[i]));
                }
            }
        }
        let mut rows: Batch = (0..keep)
            .map(|_| {
                let mut row = self.rows.pop().unwrap_or_default();
                row.clear();
                row.reserve_exact(flat.len() / width);
                row
            })
            .collect();
        match width {
            2 => unpack::<2>(&flat, &mut rows),
            3 => unpack::<3>(&flat, &mut rows),
            4 => unpack::<4>(&flat, &mut rows),
            5 => unpack::<5>(&flat, &mut rows),
            6 => unpack::<6>(&flat, &mut rows),
            7 => unpack::<7>(&flat, &mut rows),
            8 => unpack::<8>(&flat, &mut rows),
            9 if keep > 1 => unpack::<9>(&flat, &mut rows),
            10 if keep > 1 => unpack::<10>(&flat, &mut rows),
            11 if keep > 1 => unpack::<11>(&flat, &mut rows),
            12 if keep > 1 => unpack::<12>(&flat, &mut rows),
            13 if keep > 1 => unpack::<13>(&flat, &mut rows),
            14 if keep > 1 => unpack::<14>(&flat, &mut rows),
            15 if keep > 1 => unpack::<15>(&flat, &mut rows),
            16 if keep > 1 => unpack::<16>(&flat, &mut rows),
            24 if keep > 1 => unpack::<24>(&flat, &mut rows),
            32 if keep > 1 => unpack::<32>(&flat, &mut rows),
            64 if keep > 1 => unpack::<64>(&flat, &mut rows),
            104 if keep > 1 => unpack::<104>(&flat, &mut rows),
            128 if keep > 1 => unpack::<128>(&flat, &mut rows),
            _ => {
                for (i, row) in rows.iter_mut().enumerate() {
                    row.extend(flat[i..].iter().step_by(width).copied());
                }
            }
        }
        if width <= crate::MAX_VERIFY_ROWS {
            self.scratch = flat;
        }
        rows
    }
}

#[test]
fn verify_rows_preserve_bits_across_tile_boundaries() {
    let mut buffers = Buffers::default();
    for width in 2..=crate::MAX_VERIFY_ROWS {
        let value = |i: usize| f32::from_bits((i as u32).wrapping_mul(0x9e37_79b9));
        for keep in [1, width / 2, width] {
            let mut flat = buffers.output(width, 2051);
            for (i, v) in flat.iter_mut().enumerate() {
                *v = value(i);
            }
            let rows = buffers.finish_prefix(flat, width, keep);
            assert_eq!(rows.len(), keep);
            for (lane, row) in rows.into_iter().enumerate() {
                assert_eq!(row.len(), 2051);
                for (id, score) in row.iter().enumerate() {
                    assert_eq!(score.to_bits(), value(id * width + lane).to_bits());
                }
                buffers.recycle(row);
            }
        }
    }
}

// Keep the eight independent sums of the original BF16 dot. In particular,
// neither fused multiply-add nor a pairwise horizontal sum is equivalent.
fn router_row(weights: &[u8], rows: &[Row], dst: &mut [f32]) {
    let mut offset = 0;
    for block in rows.as_chunks::<4>().0 {
        dst[offset..offset + 4].copy_from_slice(&router_block(weights, block));
        offset += 4;
    }
    for (y, x) in dst[offset..].iter_mut().zip(&rows[offset..]) {
        *y = router_block(weights, std::array::from_ref(x))[0];
    }
}

#[cfg(any(test, not(all(target_arch = "aarch64", target_endian = "little"))))]
fn router_portable<const N: usize>(weights: &[u8], rows: &[Row; N]) -> [f32; N] {
    let mut sums = [[0.; 8]; N];
    for (i, bytes) in weights.as_chunks::<16>().0.iter().enumerate() {
        let w: [f32; 8] = std::array::from_fn(|j| {
            let bits = u16::from_le_bytes([bytes[2 * j], bytes[2 * j + 1]]);
            f32::from_bits(u32::from(bits) << 16)
        });
        for r in 0..N {
            let x = &rows[r].as_chunks::<8>().0[i];
            for j in 0..8 {
                sums[r][j] += w[j] * x[j];
            }
        }
    }
    sums.map(|a| a.iter().sum())
}

#[cfg(not(all(target_arch = "aarch64", target_endian = "little")))]
use router_portable as router_block;

#[cfg(all(target_arch = "aarch64", target_endian = "little"))]
fn router_block<const N: usize>(weights: &[u8], rows: &[Row; N]) -> [f32; N] {
    use std::arch::aarch64::*;
    let chunks = weights.as_chunks::<16>().0;
    assert!(rows.iter().all(|x| x.len() / 8 >= chunks.len()));
    // SAFETY: AArch64 NEON, complete 16-byte weight chunks (unaligned
    // loads allowed), eight checked inputs per row and eight output lanes.
    unsafe {
        let mut lo = [vdupq_n_f32(0.); N];
        let mut hi = lo;
        for (i, bytes) in chunks.iter().enumerate() {
            let w = vreinterpretq_u16_u8(vld1q_u8(bytes.as_ptr()));
            let a = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_low_u16(w))));
            let b = vreinterpretq_f32_u32(vshlq_n_u32::<16>(vmovl_u16(vget_high_u16(w))));
            for r in 0..N {
                let x = rows[r].as_ptr().add(i * 8);
                lo[r] = vaddq_f32(lo[r], vmulq_f32(a, vld1q_f32(x)));
                hi[r] = vaddq_f32(hi[r], vmulq_f32(b, vld1q_f32(x.add(4))));
            }
        }
        std::array::from_fn(|r| {
            let mut lanes = [0.; 8];
            vst1q_f32(lanes.as_mut_ptr(), lo[r]);
            vst1q_f32(lanes.as_mut_ptr().add(4), hi[r]);
            lanes.iter().sum()
        })
    }
}

// Expert-only peers must agree on the policy even without a local HMX runtime.
#[derive(Clone, Copy, Default)]
pub(crate) struct HmxPolicy {
    pub wide: bool,
    pub two_pass: bool,
}
impl HmxPolicy {
    pub fn configured() -> Self {
        let wide = std::env::var("OXE_NEMO_HMX_WIDE_KBLK").as_deref() == Ok("1");
        Self {
            wide,
            two_pass: wide && std::env::var("OXE_NEMO_HMX_2PASS").as_deref() == Ok("1"),
        }
    }
    pub fn fingerprint(self, tile: usize) -> blake3::Hash {
        let mut hash = blake3::Hasher::new();
        hash.update(b"hmx-w8a8:fwht64:min64:setb-latent:v4");
        hash.update(&tile.to_le_bytes());
        hash.update(&[self.wide as u8, self.two_pass as u8]);
        hash.finalize()
    }
}

#[cfg(test)]
mod router_tests {
    use super::*;
    fn original(row: &[u8], rows: &[Row], dst: &mut [f32]) {
        for (y, v) in dst.iter_mut().zip(rows) {
            let mut a = [0.; 8];
            for (l, r) in row.as_chunks::<16>().0.iter().zip(v.as_chunks::<8>().0) {
                for j in 0..8 {
                    let w = u16::from_le_bytes([l[j * 2], l[j * 2 + 1]]);
                    a[j] += f32::from_bits(u32::from(w) << 16) * r[j];
                }
            }
            *y = a.iter().sum();
        }
    }
    fn data() -> (Vec<u8>, Batch) {
        let mut state = 37u32;
        let mut sample = || {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            state as i32 as f32 / 1e9
        };
        let w = (0..NANO.d)
            .flat_map(|_| bf16::from_f32(sample()).to_le_bytes())
            .collect();
        let x = (0..512)
            .map(|_| (0..NANO.d).map(|_| sample()).collect())
            .collect();
        (w, x)
    }
    #[test]
    fn router_exact() {
        let (w, x) = data();
        for n in [1, 2, 4, 7, 8, 16, 64, 512] {
            let mut expected = vec![0.; n];
            original(&w, &x[..n], &mut expected);
            let mut actual = vec![0.; n];
            router_row(&w, &x[..n], &mut actual);
            for i in 0..n {
                assert_eq!(actual[i].to_bits(), expected[i].to_bits());
                assert_eq!(
                    router_portable(&w, std::array::from_ref(&x[i]))[0].to_bits(),
                    expected[i].to_bits()
                );
            }
            for (block, y) in x[..n]
                .as_chunks::<4>()
                .0
                .iter()
                .zip(expected.as_chunks::<4>().0)
            {
                assert_eq!(
                    router_portable(&w, block).map(f32::to_bits),
                    y.map(f32::to_bits)
                );
            }
        }
    }
    #[test]
    #[ignore = "release microbenchmark"]
    fn router_bench() {
        use std::{hint::black_box, time::Instant};
        let (w, x) = data();
        for n in [1, 8, 64, 512] {
            let mut dst = vec![0.; n];
            let mut time = |f: fn(&[u8], &[Row], &mut [f32])| {
                let start = Instant::now();
                for _ in 0..8192 / n {
                    f(black_box(&w), black_box(&x[..n]), black_box(&mut dst));
                }
                start.elapsed().as_secs_f64() * 1e9 / 8192.
            };
            let mut old = [0.; 9];
            let mut new = old;
            for i in 0..9 {
                old[i] = time(original);
                new[i] = time(router_row);
            }
            old.sort_by(f64::total_cmp);
            new.sort_by(f64::total_cmp);
            eprintln!(
                "B={n} {:.1} -> {:.1} ns/dot {:.2}x",
                old[4],
                new[4],
                old[4] / new[4]
            );
        }
    }
}

impl Matrix {
    pub(crate) fn row(&self, i: usize, out: &mut [f32]) {
        let start = i * self.cols;
        match self.kind {
            Kind::Fp8 => {
                if start.is_multiple_of(32) && !out.is_empty() && out.len().is_multiple_of(32) {
                    let n = out.len();
                    crate::fp8_e4m3::expand(
                        &self.data[start..][..n],
                        &self.scales[start / 32..][..n / 32],
                        out,
                    );
                    return;
                }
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
    pub fn prefix(&self, x: &Batch, rows: usize) -> Batch {
        self.project(&q8::Shared::new(x), rows, &mut Buffers::default())
    }
    pub fn shared_buffered(&self, x: &q8::Shared<'_>, buffers: &mut Buffers) -> Batch {
        self.project(x, self.rows, buffers)
    }
    pub fn shared(&self, x: &q8::Shared<'_>) -> Batch {
        self.project(x, self.rows, &mut Buffers::default())
    }
    pub fn router_flat(&self, input: &q8::Shared<'_>, flat: &mut Row) {
        let width = input.rows.len();
        flat.resize(self.rows * width, 0.);
        if self.kind != Kind::Bfloat {
            for (lane, row) in self.shared(input).into_iter().enumerate() {
                for (dst, v) in flat[lane..].iter_mut().step_by(width).zip(row) {
                    *dst = v;
                }
            }
            return;
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            any(target_os = "linux", target_os = "macos")
        ))]
        let router_asm_eligible = width == 1
            && self.rows > 0
            && self.rows.is_multiple_of(4)
            && self.cols > 0
            && self.cols.is_multiple_of(8);
        #[cfg(nemo_router_asm)]
        if router_asm_eligible {
            unsafe extern "C" {
                fn nemo_router4(w: *const u8, x: *const f32, y: *mut f32, chunks: usize);
            }
            let x = &input.rows[0];
            let bytes = self.cols.checked_mul(8).unwrap();
            assert!(x.len() >= self.cols && self.data.len() / bytes >= self.rows / 4);
            crate::dispatch::chunks(flat, 4, 4, |i, dst| {
                // SAFETY: four complete BF16 rows per group, eight elements
                // per chunk, one checked input and four disjoint outputs.
                unsafe {
                    nemo_router4(
                        self.data[i * bytes..].as_ptr(),
                        x.as_ptr(),
                        dst.as_mut_ptr(),
                        self.cols / 8,
                    );
                }
            });
            return;
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            any(target_os = "linux", target_os = "macos"),
            not(nemo_router_asm)
        ))]
        if router_asm_eligible {
            sched::forbid_fallback("Nano BF16 router_flat ASM fallback");
        }
        // Visit all lanes while each BF16 row is hot. Keep the FP32
        // horizontal reduction inside router_row in its original order.
        crate::dispatch::chunks(flat, width, 16, |i, dst| {
            let stride = self.cols * 2;
            router_row(&self.data[i * stride..][..stride], input.rows, dst);
        });
    }
    // Only greedy verification can discard a suffix. Keep the rejecting
    // lane itself: its entire row is needed for the next target token.
    pub(crate) fn verify(
        &self,
        input: &q8::Shared<'_>,
        draft: &[u32],
        buffers: &mut Buffers,
    ) -> Batch {
        use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
        let width = input.rows.len();
        assert_eq!(width, draft.len() + 1);
        let k = self.cols / 32;
        let blocks = match self.policy {
            MatrixPolicy::Rotated | MatrixPolicy::Q5Had => Some(input.rotated()),
            _ if !self.packed.codes.is_empty() => Some(input.blocks()),
            _ => None,
        };
        // Interleaved dotprod kernels consume four aligned vocabulary rows.
        // Use the same tile (including its scalar tail) for the lookup.
        let tile = |row: usize, start: usize, n: usize, scratch: &mut Row| {
            let len = (self.rows - row).min(4);
            let mut out = [[0.; 8]; 4];
            if let Some(x) = blocks {
                macro_rules! run {
                    ($b:literal) => {{
                        let lanes: [_; $b] = std::array::from_fn(|i| &x[(start + i) * k..][..k]);
                        let mut dst = [[0.; $b]; 4];
                        let target = &mut dst[..len];
                        match self.policy {
                            MatrixPolicy::Rotated => {
                                crate::q4::Inputs(lanes).tile::<false>(&self.data, row, target, &[])
                            }
                            MatrixPolicy::Q5Had => {
                                if let Some(planes) = &self.q5_planes {
                                    planes.tile_exact(lanes, row, target)
                                } else {
                                    crate::q4::Inputs(lanes).tile::<true>(
                                        &self.data,
                                        row,
                                        target,
                                        &[],
                                    )
                                }
                            }
                            _ => q8::QuantizedBatch(lanes).tile(&self.packed, row, target),
                        }
                        for (values, src) in out.iter_mut().zip(dst) {
                            values[..n].copy_from_slice(&src);
                        }
                    }};
                }
                match n {
                    1 => run!(1),
                    2 => run!(2),
                    3 => run!(3),
                    4 => run!(4),
                    5 => run!(5),
                    6 => run!(6),
                    7 => run!(7),
                    8 => run!(8),
                    _ => unreachable!(),
                }
            } else {
                scratch.resize(self.cols, 0.);
                for (i, values) in out[..len].iter_mut().enumerate() {
                    self.batch_row(row + i, scratch, &input.rows[start..start + n], values);
                }
            }
            out
        };
        let mut scratch = Row::new();
        let thresholds: Vec<_> = draft
            .iter()
            .enumerate()
            .map(|(lane, &id)| {
                let i = id as usize;
                assert!(i < self.rows);
                tile(i / 4 * 4, lane, 1, &mut scratch)[i % 4][0]
            })
            .collect();
        let live = AtomicUsize::new(width);
        let mut flat = buffers.output(width, self.rows);
        // A stale bound only computes extra lanes. The parallel join publishes
        // every score in the surviving prefix before deinterleaving.
        let per = self.rows.div_ceil(4 * crate::dispatch::workers()).max(1);
        crate::dispatch::chunks(&mut flat, 4 * width * per, 1, |part, panel| {
            let scratch = &mut Row::new();
            for (i, chunk) in panel.chunks_mut(4 * width).enumerate() {
                let group = part * per + i;
                let row = 4 * group;
                let mut start = 0;
                while start < width {
                    let mut bound = live.load(Relaxed);
                    let n = bound.saturating_sub(start).min(8);
                    if n == 0 {
                        break;
                    }
                    let scores = tile(row, start, n, scratch);
                    for (i, (dst, values)) in chunk.chunks_mut(width).zip(scores).enumerate() {
                        dst[start..start + n].copy_from_slice(&values[..n]);
                        for (j, &score) in values[..n].iter().enumerate() {
                            let lane = start + j;
                            if lane + 1 < bound
                                && beats(score, row + i, thresholds[lane], draft[lane] as usize)
                            {
                                bound = live.fetch_min(lane + 1, Relaxed).min(lane + 1);
                                break;
                            }
                        }
                    }
                    start += n;
                }
            }
        });
        buffers.finish_prefix(flat, width, live.into_inner())
    }

    #[cfg(nemo_block_asm)]
    pub(crate) fn native_projection(&self, i: usize, k: usize, x: &[Row], y: &mut [f32]) -> bool {
        unsafe extern "C" {
            fn nemo_native_bf16(w: *const u8, x: *const f32, groups: usize) -> f32;
            fn nemo_native_f16(w: *const u8, x: *const f32, groups: usize) -> f32;
            fn nemo_native_bf16_four(
                w: *const u8,
                x: *const *const f32,
                groups: usize,
                y: *mut f32,
            );
            fn nemo_native_f16_four(w: *const u8, x: *const *const f32, groups: usize, y: *mut f32);
        }
        // A draft screen can consume only a prefix, but row and scale
        // offsets always use the complete stored width.
        if k > self.cols {
            return false;
        }
        if self.kind == Kind::Fp8
            && x.len() == 1
            && !y.is_empty()
            && k > 0
            && k.is_multiple_of(32)
            && k == self.cols
            && x[0].len() == k
        {
            let start = i.checked_mul(k).expect("FP8 row offset");
            let value = crate::fp8_e4m3::dot::<true>(
                &self.data[start..][..k],
                &self.scales[start / 32..][..k / 32],
                &x[0],
            );
            if value.is_nan() {
                return false;
            }
            y[0] = value;
            return true;
        }
        if !matches!(self.kind, Kind::Bfloat | Kind::Half)
            || x.is_empty()
            || y.len() < x.len()
            || k == 0
            || !k.is_multiple_of(16)
            || x.iter().any(|v| v.len() != self.cols)
        {
            return false;
        }
        let stride = self.cols.checked_mul(2).expect("16-bit row size");
        let row = &self.data[i.checked_mul(stride).expect("16-bit row offset")..][..stride];
        let out = &mut y[..x.len()];
        let tail = x.len() / 4 * 4;
        if tail < x.len() {
            let dot = if self.kind == Kind::Half {
                nemo_native_f16
            } else {
                nemo_native_bf16
            };
            // SAFETY: each group reads 16 weights and 16 activation floats.
            for (dst, lane) in out[tail..].iter_mut().zip(&x[tail..]) {
                *dst = unsafe { dot(row.as_ptr(), lane.as_ptr(), k / 16) };
            }
        }
        if tail > 0 {
            let dot = if self.kind == Kind::Half {
                nemo_native_f16_four
            } else {
                nemo_native_bf16_four
            };
            for (lanes, dst) in x.as_chunks::<4>().0.iter().zip(out.as_chunks_mut::<4>().0) {
                let ptrs = lanes.each_ref().map(|v| v.as_ptr());
                // SAFETY: four complete activation rows, eight weights and
                // activations per group, four disjoint output floats.
                unsafe { dot(row.as_ptr(), ptrs.as_ptr(), k / 8, dst.as_mut_ptr()) }
            }
        }
        // Use the original widening and evaluation for NaN payloads.
        !out.iter().any(|v| v.is_nan())
    }
    pub(crate) fn native_row(&self, i: usize, w: &mut [f32], x: &[Row], y: &mut [f32]) {
        #[cfg(nemo_block_asm)]
        if w.len() == self.cols && self.native_projection(i, self.cols, x, y) {
            return;
        }
        sched::forbid_fallback("Nano scalar native projection");
        self.row(i, w);
        for (dst, v) in y.iter_mut().zip(x) {
            *dst = Self::native_dot(w, v);
        }
    }
    pub(crate) fn native_dot(w: &[f32], v: &[f32]) -> f32 {
        let mut a = [0.; 8];
        for (l, r) in w.as_chunks::<8>().0.iter().zip(v.as_chunks::<8>().0) {
            for j in 0..8 {
                a[j] += l[j] * r[j]
            }
        }
        a.iter().sum()
    }
    #[cfg(target_os = "macos")]
    pub(crate) fn native_metal_kind(&self) -> Option<u32> {
        if self.policy != MatrixPolicy::Native
            || !self.packed.codes.is_empty()
            || self.q4_sparse.is_some()
            || self.registration.sparse_w2()
        {
            return None;
        }
        match self.kind {
            Kind::Half => Some(0),
            Kind::Bfloat => Some(1),
            _ => None,
        }
    }
    #[cfg(target_os = "macos")]
    pub(crate) fn sparse_w2(&self, h: &Batch) -> Option<Batch> {
        use crate::metal::{self, Dense};
        if h.len() != 1
            || self.rows != crate::NANO.d
            || self.policy != MatrixPolicy::Native
            || !self.packed.codes.is_empty()
            || !metal::enabled()
            || !self.registration.sparse_w2()
        {
            return None;
        }
        let w = match self.kind {
            Kind::Half => Dense::F16(&self.data),
            Kind::Bfloat => Dense::Bf16(&self.data),
            _ => return None,
        };
        metal::project(
            &self.registration,
            w,
            &q8::Shared::new(h),
            self.cols,
            self.rows,
            true,
        )
        .map(|v| v.0)
    }

    pub(crate) fn project_metal(&self, input: &q8::Shared<'_>, rows: usize) -> Option<Batch> {
        let rows = rows.min(self.rows);
        #[cfg(target_os = "macos")]
        {
            if rows >= 4096 && input.rows.len() <= 32 && crate::metal::enabled() {
                use crate::metal::Dense;
                let w = match self.policy {
                    MatrixPolicy::Rotated if self.q4_sparse.is_none() => {
                        Some(Dense::Q4(&self.data))
                    }
                    MatrixPolicy::Q5Had => None,
                    _ if !self.packed.codes.is_empty() => Some(Dense::Q8(&self.packed)),
                    _ if self.kind == Kind::Half => Some(Dense::F16(&self.data)),
                    _ if self.kind == Kind::Bfloat => Some(Dense::Bf16(&self.data)),
                    _ => None,
                };
                if let Some((out, _)) = w.and_then(|w| {
                    crate::metal::dense(&self.registration, w, input, self.cols, rows)
                }) {
                    return Some(out);
                }
            }
            None
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = (input, rows);
            None
        }
    }

    pub fn project(&self, input: &q8::Shared<'_>, rows: usize, buffers: &mut Buffers) -> Batch {
        let rows = rows.min(self.rows);
        if let Some(out) = self.project_metal(input, rows) {
            return out;
        }
        self.project_cpu(input, rows, buffers)
    }

    /// Exact `0-ULP` argmax for single-token greedy decode (uses `Q5Planes` `4+1` screen
    /// when available on CPU; falls back to full `project` + `winner_row` otherwise).
    pub(crate) fn argmax(
        &self,
        input: &q8::Shared<'_>,
        rows: usize,
        buffers: &mut Buffers,
    ) -> Result<(u32, f32)> {
        let rows = rows.min(self.rows);
        if input.rows.len() == 1 {
            if let Some(planes) = &self.q5_planes {
                let ((id, score), _) = planes.argmax_m1(input.rotated(), rows, 64);
                if !score.is_finite() {
                    return Err("nonfinite Nano logits".into());
                }
                return Ok((id, score));
            }
        }
        let mut y = self.project(input, rows, buffers);
        let row = y.pop().unwrap_or_default();
        if !crate::engine::finite_row(&row) {
            return Err("nonfinite Nano logits".into());
        }
        let id = crate::engine::winner_row(&row);
        let score = row.get(id as usize).copied().unwrap_or(0.0);
        buffers.recycle(row);
        Ok((id, score))
    }

    pub(crate) fn project_cpu(
        &self,
        input: &q8::Shared<'_>,
        rows: usize,
        buffers: &mut Buffers,
    ) -> Batch {
        let x = input.rows;
        if let Some(sparse) = &self.q4_sparse {
            let mut out = sparse.apply(x);
            if rows < self.rows {
                for r in &mut out {
                    r.truncate(rows);
                }
            }
            return out;
        }
        if self.policy == MatrixPolicy::Q5Had {
            if let Some(planes) = &self.q5_planes {
                return planes.project_exact(input.rotated(), rows, buffers);
            }
            return crate::q4::project::<true>(input, &self.data, rows, buffers);
        }
        if self.policy == MatrixPolicy::Rotated {
            return crate::q4::project::<false>(input, &self.data, rows, buffers);
        }
        if !self.packed.codes.is_empty() {
            return input.project(&self.packed, rows, buffers);
        }
        let mut out = buffers.output(x.len(), rows);
        #[cfg(nemo_batch_asm)]
        if self.half_rows(x, &mut out) {
            return buffers.finish(out, 1);
        }
        #[cfg(all(
            target_arch = "aarch64",
            target_endian = "little",
            any(target_os = "linux", target_os = "macos")
        ))]
        if self.half_rows_eligible(x, &out) {
            sched::forbid_fallback("Nano F16 half_rows ASM fallback");
        }
        let per = if rows <= 72 {
            rows.max(1)
        } else {
            rows.div_ceil(crate::dispatch::workers()).max(16)
        };
        crate::dispatch::chunks(&mut out, per * x.len(), 1, |p, chunk| {
            let mut w = vec![0.; self.cols];
            for (i, y) in chunk.chunks_mut(x.len()).enumerate() {
                self.batch_row(p * per + i, &mut w, x, y);
            }
        });
        buffers.finish(out, x.len())
    }
}

#[derive(Default)]
pub(crate) struct Weights {
    pub m: HashMap<String, Matrix>,
    pub v: HashMap<String, Row>,
    pub experts: Vec<Expert>,
    // Packed-only blocks retain their routing geometry without MXFP4 spans.
    packed_only: usize,
}
impl Weights {
    pub(crate) fn expert_count(&self) -> usize {
        self.packed_only + self.experts.len()
    }
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Accelerator {
    Device,
    Emu,
    #[cfg(all(test, feature = "npu-prefill"))]
    EmuCaps(u32),
}

impl Accelerator {
    pub(crate) fn fleet_id(self) -> u8 {
        u8::from(!matches!(self, Self::Device))
    }
}
fn accelerator(value: Option<&str>) -> Result<Option<Accelerator>> {
    accelerator_with_probe(value, || {
        cfg!(all(feature = "npu-device", target_os = "linux"))
            && Path::new("/dev/fastrpc-cdsp").exists()
    })
}

fn accelerator_with_probe(
    value: Option<&str>,
    probe: impl FnOnce() -> bool,
) -> Result<Option<Accelerator>> {
    match value.unwrap_or("off").trim().to_ascii_lowercase().as_str() {
        "0" | "false" | "off" => Ok(None),
        "1" | "true" | "on" => Ok(Some(Accelerator::Device)),
        "auto" => Ok(probe().then_some(Accelerator::Device)),
        "emu" => Ok(Some(Accelerator::Emu)),
        _ => Err("invalid OXE_NEMO_HMX_PREFILL".into()),
    }
}
#[test]
fn hmx_flag_values() {
    for v in [None, Some("0"), Some("off"), Some("false")] {
        assert!(accelerator(v).unwrap().is_none());
    }
    for v in ["1", "true", "on"] {
        assert!(matches!(
            accelerator(Some(v)),
            Ok(Some(Accelerator::Device))
        ));
    }
    assert!(matches!(
        accelerator(Some("emu")),
        Ok(Some(Accelerator::Emu))
    ));
    assert!(accelerator_with_probe(Some("auto"), || false)
        .unwrap()
        .is_none());
    assert!(matches!(
        accelerator_with_probe(Some(" Auto "), || true),
        Ok(Some(Accelerator::Device))
    ));
    assert!(accelerator(Some("invalid")).is_err());
}

pub(crate) fn configured() -> Result<Option<Accelerator>> {
    accelerator(std::env::var("OXE_NEMO_HMX_PREFILL").ok().as_deref())
}
#[cfg(feature = "npu-prefill")]
type HmxPlan = (
    Accelerator,
    Option<crate::hmx::experts::Config>,
    crate::hmx::mxfp4_hmx::Mode,
);
#[cfg(not(feature = "npu-prefill"))]
type HmxPlan = Accelerator;

fn hmx_plan(
    mode: Option<Accelerator>,
    get: impl Fn(&str) -> Option<String>,
) -> Result<Option<HmxPlan>> {
    #[cfg(feature = "npu-prefill")]
    {
        mode.map(|m| {
            Ok((
                m,
                crate::hmx::experts::Config::read(&get)?,
                crate::hmx::mxfp4_hmx::Mode::read(get)?,
            ))
        })
        .transpose()
    }
    #[cfg(not(feature = "npu-prefill"))]
    {
        let _ = get;
        Ok(mode)
    }
}

fn configured_plan() -> Result<Option<HmxPlan>> {
    hmx_plan(
        accelerator(std::env::var("OXE_NEMO_HMX_PREFILL").ok().as_deref())?,
        |k| std::env::var(k).ok(),
    )
}

pub(crate) struct Plan {
    pub latin: Option<std::sync::Arc<tokenizer::latin::CompactVocab>>,
    pub accelerator: Option<Accelerator>,
    pub hmx_policy: blake3::Hash,
    pub mixer_tile: usize,
    #[cfg(feature = "npu-prefill")]
    pub hmx: Option<crate::hmx::Slot>,
    pub fleet: bool,
    // Routed expert packs are independent of dense quantization, unlike snapshots.
    pub checkpoint_fingerprint: [u8; 32],
    pub fingerprint: [u8; 32],
    pub blocks: Vec<(Block, Weights)>,
    pub root: Weights,
    pub eagle3: Option<crate::eagle3::Eagle3Graft<'static>>,
    pub bytes: u64,
    pub dense: DenseQuantMode,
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
    #[cfg(any(test, feature = "testkit"))]
    pub(crate) fn plan(
        &self,
        desc: &Descriptor,
        s: Shape,
        load: bool,
        dense: DenseQuantMode,
    ) -> Result<Plan> {
        self.plan_with(desc, s, load, dense, None)
    }
    #[cfg(any(test, feature = "testkit"))]
    pub(crate) fn plan_with(
        &self,
        desc: &Descriptor,
        s: Shape,
        load: bool,
        dense: DenseQuantMode,
        accelerator: Option<Accelerator>,
    ) -> Result<Plan> {
        self.build_plan(
            desc,
            s,
            load,
            dense,
            hmx_plan(accelerator, |k| std::env::var(k).ok())?,
            None,
        )
    }
    pub(crate) fn partition(
        &self,
        desc: &Descriptor,
        s: Shape,
        load: bool,
        dense: DenseQuantMode,
        layers: std::ops::Range<usize>,
        accelerator: Option<Accelerator>,
    ) -> Result<Plan> {
        self.build_plan(
            desc,
            s,
            load,
            dense,
            hmx_plan(accelerator, |_| None)?,
            Some((layers, None)),
        )
    }
    pub(crate) fn bookends(
        &self,
        desc: &Descriptor,
        s: Shape,
        load: bool,
        dense: DenseQuantMode,
        gap: std::ops::Range<usize>,
    ) -> Result<Plan> {
        self.build_plan(desc, s, load, dense, None, Some((0..41, Some(gap))))
    }
    fn build_plan(
        &self,
        desc: &Descriptor,
        s: Shape,
        load: bool,
        dense: DenseQuantMode,
        accelerator: Option<HmxPlan>,
        fleet_layers: Option<(std::ops::Range<usize>, Option<std::ops::Range<usize>>)>,
    ) -> Result<Plan> {
        // A fleet partition must remain usable after the checkpoint goes
        // offline. Charge its embedding table during admission as well.
        let fleet = fleet_layers.is_some();
        let (layers, gap) = fleet_layers.unwrap_or((0..41, None));
        let mixer_tile = crate::graph::mixer_tile(accelerator.is_some());
        let mut hash = blake3::Hasher::new();
        hash.update(b"Nano plan v1");
        hash.update(&self.fingerprint);
        #[cfg(target_os = "macos")]
        if crate::metal::enabled() {
            hash.update(b"nano-metal-fp32-wy8-v2");
            if crate::metal::experimental() {
                hash.update(b":recurrent-compact-v2");
            }
            hash.update(&[crate::metal::compressed() as u8]);
        }
        hash.update(dense.name().as_bytes());
        if sparse_w2_revision(dense, s) {
            hash.update(b":w2-col-q4-v1");
        }
        let policy = HmxPolicy::configured();
        let hmx_policy = policy.fingerprint(mixer_tile);
        #[cfg(feature = "npu-prefill")]
        let (accelerator, expert_config, mxfp4) = accelerator.map_or(
            (None, None, crate::hmx::mxfp4_hmx::Mode::Off),
            |(mode, config, mx)| (Some(mode), config, mx),
        );
        if let Some(mode) = accelerator {
            hash.update(hmx_policy.as_bytes());
            if fleet {
                hash.update(&[mode.fleet_id(), layers.start as u8, layers.end as u8]);
            }
        }
        let active = accelerator.filter(|_| !layers.is_empty());
        if self.mtp_q4 {
            hash.update(b":mtp-q4");
        }
        #[cfg(not(feature = "npu-prefill"))]
        if active.is_some() {
            return Err("Nano HMX requires npu-prefill".into());
        }
        #[cfg(feature = "npu-prefill")]
        let mut placements = Vec::new();
        #[cfg(feature = "npu-prefill")]
        let mut selected = HashMap::new();
        #[cfg(feature = "npu-prefill")]
        let mut runtime = None;
        #[cfg(feature = "npu-prefill")]
        let expert_config = if fleet { None } else { expert_config };
        #[cfg(feature = "npu-prefill")]
        let mxfp4_mode = if fleet || self.thin || active.is_none() {
            crate::hmx::mxfp4_hmx::Mode::Off
        } else {
            mxfp4
        };
        #[cfg(feature = "npu-prefill")]
        if let Some(mode) = active {
            placements = crate::hmx::matrices(desc, s);
            placements.retain(|(b, ..)| layers.contains(b));
            if let Some(c) = expert_config {
                c.hash(&mut hash);
                if mxfp4_mode.pools() > 0 {
                    hash.update(b":hot-int8-cold-mxfp4-v1");
                }
            }
            mxfp4_mode.hash(&mut hash);
            if load {
                let rt = match mode {
                    #[cfg(test)]
                    Accelerator::EmuCaps(caps) => {
                        crate::hmx::HmxRuntime::open_with_caps(true, policy, &placements, caps)?
                    }
                    _ if mxfp4_mode.pools() > 0 => crate::hmx::HmxRuntime::open_sessions(
                        matches!(mode, Accelerator::Emu),
                        policy,
                        &placements,
                        0,
                        1 + mxfp4_mode.pools(),
                    )?,
                    _ => crate::hmx::HmxRuntime::open(
                        matches!(mode, Accelerator::Emu),
                        policy,
                        &placements,
                    )?,
                };
                if expert_config.is_some() && !rt.fused {
                    if mxfp4_mode.pools() > 0 {
                        return Err("Nano hybrid experts require fused W8A8 support".into());
                    }
                    eprintln!("nemoexp: fused W8A8 unavailable, disabling INT8 expert offload");
                    hash.update(b":cpu-expert-fallback");
                }
                if mxfp4_mode.pools() > 0 && !rt.mxfp4_moe {
                    return Err("Nano expert slabs require DSP MXFP4 support".into());
                }
                if mxfp4_mode.enabled() && !rt.mxfp4_moe {
                    eprintln!("nemoexp: insufficient VTCM or missing MXFP4 support, disabling FP16 expert offload");
                    hash.update(b":cpu-mxfp4-fallback");
                }
                if rt.dsa {
                    hash.update(b":dsa25-f16-v1");
                }
                match rt.gdp_hvx {
                    crate::hmx::gdp::Mode::Off => {}
                    crate::hmx::gdp::Mode::Auto => {
                        hash.update(b":gdp28-hvx-qf32-auto-all-v2");
                    }
                    crate::hmx::gdp::Mode::Prefill => {
                        hash.update(b":gdp28-hvx-qf32-prefill-v1");
                    }
                    crate::hmx::gdp::Mode::On => {
                        hash.update(b":gdp28-hvx-qf32-v1");
                    }
                }
                runtime = Some(rt);
                for &(b, name, _, _) in &placements {
                    selected.entry(b).or_insert_with(Vec::new).push(name);
                }
            }
        }
        if let Some(map) = &self.latin {
            hash.update(b":compact-latin-v1");
            hash.update(bytemuck::cast_slice(map.ids()));
        }
        let mut plan = Plan {
            latin: self.latin.clone(),
            hmx_policy,
            accelerator,
            mixer_tile,
            #[cfg(feature = "npu-prefill")]
            hmx: None,
            fleet,
            checkpoint_fingerprint: self.fingerprint,
            fingerprint: *hash.finalize().as_bytes(),
            blocks: vec![],
            root: Weights::default(),
            eagle3: None,
            bytes: 0,
            dense,
        };
        let d = s.d;
        for (b, &block) in desc
            .trunk
            .iter()
            .chain([&desc.mtp])
            .enumerate()
            .chain([(41, &desc.mtp)])
        {
            if b < 41
                && ((!layers.contains(&b) && !layers.is_empty())
                    || gap.as_ref().is_some_and(|r| r.contains(&b)))
            {
                plan.blocks.push((block, Weights::default()));
                continue;
            }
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
                // Empty range denotes an expert-only worker. The first
                // stage needs the embedding but never the vocabulary head.
                if layers.is_empty()
                    || (key == "token_embd" && layers.start != 0)
                    || (root && layers.end <= 40 && key != "token_embd")
                {
                    return Ok(());
                }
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
                // Keep scaled FP8 native. Its row kernel expands to the same
                // FP32 values and uses the original eight-lane reduction.
                let expand_router = key == "ffn_gate_inp" && t.kind == Kind::Half;
                let policy = if vector || dense.preserve(key, block.mixer, stage, draft, root) {
                    MatrixPolicy::Native
                } else if draft
                    && self.mtp_q4
                    && c.is_multiple_of(32)
                    && matches!(
                        key,
                        "nextn.eh_proj"
                            | "attn_q"
                            | "attn_k"
                            | "attn_v"
                            | "attn_output"
                            | "ffn_latent_down"
                            | "ffn_latent_up"
                    )
                {
                    MatrixPolicy::Rotated
                } else {
                    dense.policy(key, block.mixer, t.kind, c)
                };
                let disk = !fleet && key == "token_embd" && t.kind == Kind::Bfloat;
                let blocks = r.checked_mul(c / 32).ok_or("block count overflow")?;
                let bytes = match policy {
                    MatrixPolicy::Rotated => blocks.checked_mul(crate::q4::BYTES),
                    MatrixPolicy::Q5Had => blocks.checked_mul(crate::q5::BYTES),
                    MatrixPolicy::PeakQ8 => blocks.checked_mul(34),
                    MatrixPolicy::Native if disk => Some(0),
                    MatrixPolicy::Native if vector || expand_router => {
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
                    #[cfg(target_os = "macos")]
                    registration: Default::default(),
                    kind: t.kind,
                    packed: Default::default(),
                    q5_planes: None,
                    q4_sparse: None,
                    policy,
                    disk: disk.then(|| t.span.clone()),
                    data: if disk || matches!(policy, MatrixPolicy::Rotated | MatrixPolicy::Q5Had) {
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

                #[cfg(feature = "npu-prefill")]
                if let (Some(rt), Some(&name)) = (
                    &mut runtime,
                    selected
                        .get(&b)
                        .and_then(|names| names.iter().find(|&&n| n == key)),
                ) {
                    // Pack before rank permutation and before CPU quantization
                    // consumes the source. Rotated modes normally stream it.
                    if m.data.is_empty() {
                        m.data = t.span.read(false)?;
                    }
                    if let Some(q) = scale.filter(|_| m.scales.is_empty()) {
                        m.scales = q.span.read(false)?;
                    }
                    rt.add(b, name, &m, rank)?;
                    if policy == MatrixPolicy::Rotated {
                        m.data = vec![];
                        m.scales = vec![];
                    }
                }
                let sparse_w2 = policy == MatrixPolicy::Rotated
                    && matches!(key, "ffn_down" | "ffn_down_shexp")
                    && r.is_multiple_of(128)
                    && c > 0;
                if policy == MatrixPolicy::Q5Had {
                    let stride = c / 32 * crate::q5::BYTES;
                    let mut data = vec![0; bytes];
                    repack(t, scale, rank, &m, &mut data, stride, crate::q5::pack_row)?;
                    m.data = data;
                } else if sparse_w2 {
                    let stride = crate::q4_sparse::Q4SparseCols::col_stride(r);
                    let mut raw_bytes = t.span.read(false)?;
                    let raw_scales = scale
                        .map(|q| q.span.read(false))
                        .transpose()?
                        .unwrap_or_default();
                    let src = Matrix {
                        #[cfg(target_os = "macos")]
                        registration: Default::default(),
                        kind: t.kind,
                        cols: c,
                        rows: r,
                        disk: None,
                        packed: Default::default(),
                        q5_planes: None,
                        q4_sparse: None,
                        policy: MatrixPolicy::Native,
                        data: std::mem::take(&mut raw_bytes),
                        scales: raw_scales,
                    };
                    let mut col_data = vec![0u8; c * stride];
                    col_data
                        .par_chunks_exact_mut(stride)
                        .enumerate()
                        .try_for_each_init(
                            || vec![0.0f32; r],
                            |col, (ci, dst)| {
                                for (ri, slot) in col.iter_mut().enumerate().take(r) {
                                    let base = ri * c + ci;
                                    *slot = match src.kind {
                                        Kind::Bfloat => bf16::from_le_bytes([
                                            src.data[base * 2],
                                            src.data[base * 2 + 1],
                                        ])
                                        .to_f32(),
                                        Kind::Half => f16::from_le_bytes([
                                            src.data[base * 2],
                                            src.data[base * 2 + 1],
                                        ])
                                        .to_f32(),
                                        Kind::Float => f32::from_le_bytes(
                                            src.data[base * 4..][..4].try_into().unwrap(),
                                        ),
                                        Kind::Fp8 => crate::fp8_e4m3::dequant(
                                            src.data[base],
                                            src.scales[base / 32],
                                        ),
                                        _ => unreachable!(),
                                    };
                                }
                                crate::q4_sparse::Q4SparseCols::pack_column(col, dst)
                            },
                        )?;
                    m.q4_sparse = Some(crate::q4_sparse::Q4SparseCols {
                        rows: r,
                        cols: c,
                        data: col_data,
                    });
                } else if policy == MatrixPolicy::Rotated {
                    let stride = c / 32 * crate::q4::BYTES;
                    let mut data = vec![0; bytes];
                    repack(t, scale, rank, &m, &mut data, stride, crate::q4::pack_row)?;
                    m.data = data;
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
                if let Some(map) = self.latin.as_ref().filter(|_| key == "output") {
                    if m.rows != map.vocab() {
                        return Err("output vocabulary mismatch".into());
                    }
                    map.compact(&mut m.data)?;
                    if !m.scales.is_empty() {
                        map.compact(&mut m.scales)?;
                    }
                    m.rows = map.ids().len().next_multiple_of(4);
                }
                match policy {
                    MatrixPolicy::Rotated if m.q4_sparse.is_none() => {
                        crate::q4::interleave(&mut m.data, c)
                    }
                    MatrixPolicy::Q5Had => {
                        crate::q5::interleave(&mut m.data, c);
                        if key == "output" && m.rows.is_multiple_of(4) && c.is_multiple_of(32) {
                            m.q5_planes = Some(crate::q5_planes::Q5Planes::from_interleaved_q5(
                                &m.data, m.rows, c,
                            ));
                            m.data = vec![];
                        }
                    }
                    _ => {}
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
                    if expand_router {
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
                        m.packed = q8::pack(&m.data, m.cols)?;
                        m.data = vec![];
                    }
                    // Validate immutable, native W2 data before any Metal
                    // dispatch can omit a product with a zero activation.
                    #[cfg(target_os = "macos")]
                    if matches!(key, "ffn_down" | "ffn_down_shexp")
                        && policy == MatrixPolicy::Native
                        && matches!(m.kind, Kind::Half | Kind::Bfloat)
                        && std::env::var("OXE_NEMO_METAL_SPARSE_W2").as_deref() == Ok("1")
                    {
                        m.registration.prepare_w2(&m.data, m.kind == Kind::Bfloat);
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
                    if self.thin {
                        w.packed_only = s.experts;
                    } else {
                        w.experts = self.experts(&p, b, s)?;
                    }
                }
                Ffn::None => {}
            }
            if load && !layers.is_empty() && self.st && block.mixer == Mixer::Gdp {
                let conv = ["q_conv", "k_conv", "v_conv"]
                    .into_iter()
                    .flat_map(|k| w.v.remove(k).unwrap())
                    .collect();
                w.v.insert("ssm_conv1d".into(), conv);
            }
            plan.blocks.push((block, w));
        }
        #[cfg(feature = "npu-prefill")]
        {
            let hmx_bytes = if placements.is_empty() {
                0
            } else {
                crate::hmx::planned(&placements, policy.wide) as u64
            };
            if expert_config.is_some() {
                plan.bytes = plan
                    .bytes
                    .checked_add(crate::hmx::experts::planned(s)? as u64)
                    .ok_or("HMX expert budget overflow")?;
            }
            if mxfp4_mode.pools() > 0 && expert_config.is_some() {
                plan.bytes = plan
                    .bytes
                    .checked_add(crate::hmx::experts::hot_bytes(s)? as u64)
                    .ok_or("hot expert budget overflow")?;
            }
            if mxfp4_mode.enabled() {
                plan.bytes = plan
                    .bytes
                    .checked_add(crate::hmx::mxfp4_hmx::planned(s, mxfp4_mode)? as u64)
                    .ok_or("MXFP4 HMX expert budget overflow")?;
            }
            plan.bytes = plan
                .bytes
                .checked_add(hmx_bytes)
                .ok_or("HMX plan overflow")?;
            if let Some(rt) = runtime {
                rt.check(&placements)?;
                // Only a loaded plan can resolve weight- and VTCM-dependent fallbacks.
                rt.hash_readouts(&mut hash, &placements);
                plan.fingerprint = *hash.finalize().as_bytes();
                plan.hmx =
                    Some(crate::hmx::Slot::new(rt, expert_config, s)?.with_mxfp4(mxfp4_mode, s)?);
            }
        }
        // Dense matrices now own their bytes. Expert and embedding spans can
        // keep the checkpoint open for the lifetime of the engine.
        #[cfg(target_os = "linux")]
        if load {
            crate::cache::discard_shards(self.map.values().map(|t| &t.span));
        }
        Ok(plan)
    }
}
fn dense_mode(value: Option<&str>) -> Result<DenseQuantMode> {
    match value {
        Some("bf16") | None => Ok(DenseQuantMode::Bf16),
        Some("q8_0") => Ok(DenseQuantMode::Q8),
        Some("q4_had") => Ok(DenseQuantMode::Q4Had),
        Some("q4_had_agg") => Ok(DenseQuantMode::Q4HadAgg),
        Some("q4_had_head") => Ok(DenseQuantMode::Q4HadHead),
        Some("q45_had") => Ok(DenseQuantMode::Q45Had),
        Some("q45_had_v") => Ok(DenseQuantMode::Q45HadV),
        Some("q4_had_k") => Ok(DenseQuantMode::Q4HadK),
        Some("kl_arbitrage") => Ok(DenseQuantMode::KlArbitrage),
        Some("all_q4_head_q5") => Ok(DenseQuantMode::AllQ4HeadQ5),
        _ => Err("expected OXE_NEMO_DENSE_QUANT=bf16|q8_0|q4_had|q4_had_agg|q4_had_k|q45_had|q45_had_v|q4_had_head|all_q4_head_q5|kl_arbitrage".into()),
    }
}

pub(crate) fn compact() -> Result<DenseQuantMode> {
    let value = std::env::var_os("OXE_NEMO_DENSE_QUANT");
    dense_mode(value.as_deref().map(|v| v.to_str().unwrap_or_default()))
}

// Bounded OXVD file + decoded payload + standalone DMA mapping and shortlist.
// Reserve before sizing the expert cache, including during router admission.
fn draft_budget(eagle3: bool, requested: bool, online: bool) -> u64 {
    if cfg!(feature = "npu-prefill") && requested && !eagle3 {
        (24 + if online { 192 } else { 0 }) << 20
    } else {
        0
    }
}
#[test]
fn eagle3_replaces_vtcm_draft_budget() {
    assert_eq!(draft_budget(true, true, true), 0);
    assert_eq!(
        draft_budget(false, true, true),
        if cfg!(feature = "npu-prefill") {
            216 << 20
        } else {
            0
        }
    );
}
fn configured_draft_budget(eagle3: bool) -> u64 {
    draft_budget(
        eagle3,
        std::env::var_os("OXE_NEMO_VTCM_DRAFTER").is_some(),
        matches!(
            std::env::var("OXE_NEMO_ONLINE_DISTILL").as_deref(),
            Ok("1" | "auto")
        ),
    )
}
fn inspect_mode(path: &Path, mode: DenseQuantMode, hmx: Option<HmxPlan>) -> Result<u64> {
    let (files, desc) = Files::open(path)?;
    Ok(files.build_plan(&desc, NANO, false, mode, hmx, None)?.bytes)
}

pub fn inspect(path: &Path) -> Result<u64> {
    let eagle3 = std::env::var_os("OXE_NEMO_EAGLE3").is_some();
    Ok(inspect_mode(path, compact()?, configured_plan()?)?
        + configured_draft_budget(eagle3)
        + eagle3_bytes(eagle3))
}

fn eagle3_bytes(enabled: bool) -> u64 {
    // The stock block 40 and all nine DSA KV layers are still admitted.
    u64::from(enabled) * crate::eagle3::Eagle3Graft::PAYLOAD as u64
}

/// Estimate resident bytes using only the environment passed to the server child.
pub fn inspect_with_env(path: &Path, environment: &BTreeMap<String, String>) -> Result<u64> {
    let mode = dense_mode(environment.get("OXE_NEMO_DENSE_QUANT").map(String::as_str))?;
    let mtp_q4 = environment.get("OXE_NEMO_MTP_Q4").is_some_and(|v| v == "1");
    let (files, desc) = Files::open_with_mtp(path, mtp_q4)?;
    let hmx = hmx_plan(
        accelerator(environment.get("OXE_NEMO_HMX_PREFILL").map(String::as_str))?,
        |k| environment.get(k).cloned(),
    )?;
    Ok(files.build_plan(&desc, NANO, false, mode, hmx, None)?.bytes
        + eagle3_bytes(environment.contains_key("OXE_NEMO_EAGLE3"))
        + draft_budget(
            environment.contains_key("OXE_NEMO_EAGLE3"),
            environment.contains_key("OXE_NEMO_VTCM_DRAFTER"),
            environment
                .get("OXE_NEMO_ONLINE_DISTILL")
                .is_some_and(|v| matches!(v.as_str(), "1" | "auto")),
        ))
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
    let remaining = avail
        .min(crate::slru_pool::ENGINE_BYTES)
        .saturating_sub(bytes)
        .saturating_sub((positions as u64).saturating_mul(kv_budget_mode(kv_mode())))
        .saturating_sub(RESERVE);
    crate::slru_pool::capacity(remaining, Descriptor::expert_bytes(1).unwrap() as u64)
}
pub(crate) fn prefill_scratch(batch: usize, fleet_or_hmx: bool, mixer_tile: usize) -> u64 {
    // One shared cache lock serializes forwards. Reserve wide scratch before
    // sizing LFU, so no live hotset has to be shrunk for a prompt. Include
    // concurrent projections, staged routes, reader conversion and GEMM panels.
    if batch > 8 {
        // The first tile includes streams and routed activations in
        // the existing 384 KiB/row budget. Each additional row needs
        // streams (36 KiB), ten outputs (30 KiB), shared
        // FFN 12 KiB, latents, quantized inputs, masks and worst-case
        // single-expert values and indices. Projections and GDP are tile-local.
        // One decoded 4096 x 64 FP32 W2 tile per pool worker.
        // Wide MoE keeps one pre-mixer FP32 shortcut (48 MiB at 4096)
        // plus row metadata and allocator overhead until the last block.
        let shortcut = if batch > mixer_tile || fleet_or_hmx {
            batch as u64 * (NANO.d as u64 * 4 + 128)
        } else {
            0
        };
        let threads = rayon::current_num_threads() as u64;
        let tile = batch.min(mixer_tile);
        ((tile as u64 * 384 + (batch - tile) as u64 * 116) << 10)
            + shortcut
            + (threads << 20)
            + (crate::cache::STREAM_SLOTS as u64 * Descriptor::expert_bytes(1).unwrap() as u64)
            + (96 << 20)
    } else {
        0
    }
}
pub(crate) fn load(
    path: &Path,
    ctx: usize,
    avail: u64,
    grow: bool,
    latin: Option<tokenizer::latin::CompactVocab>,
    packed: bool,
) -> Result<(Plan, usize)> {
    if !(1..=1048576).contains(&ctx) {
        return Err("invalid context".into());
    }
    let (mut files, desc) = if packed {
        Files::open_dense_only(path)?
    } else {
        Files::open(path)?
    };
    files.latin = latin.map(std::sync::Arc::new);
    let compact = compact()?;
    let hmx = configured_plan()?;
    let estimate = files.build_plan(&desc, NANO, false, compact, hmx, None)?;
    let scratch = prefill_scratch(
        crate::prefill_batch().min(ctx),
        hmx.is_some(),
        estimate.mixer_tile,
    );
    let overlay = std::env::var_os("OXE_NEMO_EAGLE3");
    // A wide trunk retains three taps and the projected rows until the
    // stock teacher pass has consumed them.
    let tap_scratch = if overlay.is_some() {
        4 * NANO.d as u64
            * 4
            * crate::prefill_batch()
                .max(crate::MAX_VERIFY_ROWS + 1)
                .min(ctx) as u64
    } else {
        0
    };
    let extra = eagle3_bytes(overlay.is_some());
    let slots = slots(
        estimate.bytes + scratch + tap_scratch + configured_draft_budget(overlay.is_some()) + extra,
        initial(ctx, grow),
        avail,
    );
    if slots < 80 {
        return Err("insufficient memory for Nano and context".into());
    }
    let eagle3 = overlay
        .as_deref()
        .map(|path| crate::eagle3::Eagle3Graft::open(Path::new(path)))
        .transpose()?;
    let mut plan = files.build_plan(&desc, NANO, true, compact, hmx, None)?;
    if let Some(overlay) = &eagle3 {
        let mut hash = blake3::Hasher::new();
        hash.update(&plan.fingerprint);
        hash.update(b":eagle3-3tap-v1:");
        hash.update(overlay.fingerprint().as_bytes());
        plan.fingerprint = *hash.finalize().as_bytes();
        plan.bytes += extra;
    }
    plan.eagle3 = eagle3;
    Ok((plan, slots))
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
    }
    .interleave(cols);
    Matrix {
        #[cfg(target_os = "macos")]
        registration: Default::default(),
        policy: MatrixPolicy::Native,
        disk: None,
        packed,
        q5_planes: None,
        q4_sparse: None,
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
        #[cfg(target_os = "macos")]
        registration: Default::default(),
        policy: MatrixPolicy::Native,
        disk: None,
        packed: Default::default(),
        q5_planes: None,
        q4_sparse: None,
        kind: Kind::Bfloat,
        data: vec![0x3a; rows * cols * 2],
        scales: vec![],
        rows,
        cols,
    }
}

#[test]
fn bf16_router_matches_expanded_fp32_bits() {
    let mut m = bench_decay(17, 3072);
    for (i, w) in m.data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        w.copy_from_slice(&bf16::from_f32(((i * 131 % 311) as f32 - 155.) / 17.).to_le_bytes());
    }
    let x: Batch = (0..4)
        .map(|i| {
            (0..3072)
                .map(|j| ((i + j * 31) % 157) as f32 / 19. - 4.)
                .collect()
        })
        .collect();
    let mut flat = Vec::new();
    m.router_flat(&q8::Shared::new(&x), &mut flat);
    let got = Buffers::default().finish(flat, x.len());
    m.rows = 16;
    let mut decode = Vec::new();
    m.router_flat(&q8::Shared::new(&x[..1]), &mut decode);
    assert_eq!(decode.len(), 16);
    for (i, value) in decode.iter().enumerate() {
        assert_eq!(value.to_bits(), got[0][i].to_bits());
    }
    m.rows = 17;
    m.data = m
        .data
        .as_chunks::<2>()
        .0
        .iter()
        .flat_map(|w| bf16::from_le_bytes(*w).to_f32().to_le_bytes())
        .collect();
    m.kind = Kind::Float;
    let bits = |rows: Batch| {
        rows.into_iter()
            .flatten()
            .map(f32::to_bits)
            .collect::<Vec<_>>()
    };
    assert_eq!(bits(got), bits(m.apply(&x)));
}

#[test]
fn kl_arbitrage_trunk() {
    let mode = dense_mode(Some("kl_arbitrage")).unwrap();
    assert_eq!(mode.name(), "kl_arbitrage");
    assert_eq!(
        mode.policy("output", Mixer::Gdp, Kind::Bfloat, 3072),
        MatrixPolicy::Q5Had
    );
    assert!(!mode.preserve("attn_output", Mixer::Gdp, 0, true, false));
    assert!(!mode.preserve("attn_output", Mixer::Gdp, 0, false, true));
    let mut stage = 0;
    let (mut wo, mut w2) = (0, 0);
    let mut w1 = vec![];
    for (b, block) in Descriptor::nano().trunk.iter().enumerate() {
        let keep = |key| mode.preserve(key, block.mixer, stage, false, false);
        if b == 39 {
            assert_eq!(stage + 1, 71);
            assert_eq!(block.ffn, Ffn::Dense);
            assert!(keep("ffn_up") && keep("ffn_down"));
        }
        wo += usize::from(keep("attn_output"));
        if block.ffn == Ffn::Moe {
            w2 += usize::from(keep("ffn_down_shexp"));
            if keep("ffn_up_shexp") {
                w1.push(b);
            } else {
                assert_eq!(
                    mode.policy("ffn_up_shexp", block.mixer, Kind::Bfloat, 3072),
                    MatrixPolicy::Rotated
                );
            }
        } else if block.ffn == Ffn::Dense {
            for key in ["ffn_up", "ffn_down"] {
                assert_eq!(keep(key), stage + 1 == 71);
            }
        }
        stage += 1 + usize::from(block.ffn != Ffn::None);
    }
    assert_eq!((wo, w2), (32, 28));
    assert_eq!(w1, [5, 25, 36, 37]);
}

#[test]
fn q4_policy() {
    use DenseQuantMode::*;
    use MatrixPolicy::*;
    for mode in [Q4Had, Q4HadAgg, Q4HadK, Q4HadHead, Q45Had, Q45HadV] {
        assert_eq!(dense_mode(Some(mode.name())).unwrap(), mode);
        let protected = if mode != Q4HadAgg { PeakQ8 } else { Rotated };
        let policy = |key, mixer| mode.policy(key, mixer, Kind::Bfloat, 3072);
        for key in [
            "attn_q",
            "attn_k",
            "attn_v",
            "attn_output",
            "attn_q_a",
            "attn_kv_a",
            "indexer.attn_q_b",
            "indexer.attn_k",
            "indexer.proj",
        ] {
            assert_eq!(policy(key, Mixer::Dsa), PeakQ8, "{mode:?} {key}");
            assert_eq!(mode.policy(key, Mixer::Dsa, Kind::Half, 3072), Native);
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
        assert_eq!(
            policy("attn_v", Mixer::Gdp),
            if mode == Q45HadV { Rotated } else { protected }
        );
        for key in ["ffn_latent_down", "ffn_latent_up"] {
            assert_eq!(policy(key, Mixer::Gdp), protected);
        }
        assert_eq!(
            policy("attn_k", Mixer::Gdp),
            if matches!(mode, Q4HadK | Q45Had | Q45HadV) {
                Rotated
            } else {
                PeakQ8
            }
        );
        assert_eq!(
            policy("output", Mixer::Gdp),
            match mode {
                Q4HadHead | Q4HadAgg => Rotated,
                Q45Had | Q45HadV => Q5Had,
                _ => PeakQ8,
            }
        );
        assert_eq!(
            mode.policy("attn_output", Mixer::Gdp, Kind::Bfloat, 8),
            Native
        );
    }
    assert_eq!(dense_mode(Some("all_q4_head_q5")).unwrap(), AllQ4HeadQ5);
    assert_eq!(
        AllQ4HeadQ5.policy("output", Mixer::Gdp, Kind::Bfloat, 3072),
        Q5Had
    );
    for key in [
        "attn_q",
        "attn_k",
        "attn_v",
        "ffn_latent_down",
        "ffn_up_shexp",
    ] {
        assert_eq!(
            AllQ4HeadQ5.policy(key, Mixer::Dsa, Kind::Bfloat, 3072),
            Rotated
        );
        assert_eq!(
            AllQ4HeadQ5.policy(key, Mixer::Gdp, Kind::Bfloat, 3072),
            Rotated
        );
    }
    for key in ["token_embd", "ffn_gate_inp", "ssm_alpha", "ssm_beta"] {
        assert_eq!(
            AllQ4HeadQ5.policy(key, Mixer::Gdp, Kind::Bfloat, 3072),
            Native
        );
    }
}

#[test]
fn q5_policy() {
    use DenseQuantMode::*;
    for mixer in [Mixer::Gdp, Mixer::Dsa] {
        for kind in [Kind::Bfloat, Kind::Half, Kind::Float] {
            assert_eq!(
                Q45Had.policy("output", mixer, kind, 3072),
                MatrixPolicy::Q5Had
            );
            assert_eq!(
                Q45Had.policy("output", mixer, kind, 31),
                MatrixPolicy::Native
            );
            for key in [
                "attn_k",
                "attn_q",
                "attn_v",
                "ffn_latent_up",
                "ffn_down",
                "indexer.attn_k",
            ] {
                assert_eq!(
                    Q45Had.policy(key, mixer, kind, 3072),
                    Q4HadK.policy(key, mixer, kind, 3072)
                );
            }
        }
    }
}

#[cfg(all(test, feature = "npu-prefill"))]
impl Matrix {
    pub(crate) fn set_test_weights(&mut self, w: &[f32]) {
        self.data = w
            .iter()
            .flat_map(|&v| bf16::from_f32(v).to_le_bytes())
            .collect();
    }
}

#[test]
#[ignore = "native 553 MB synthetic Q5 head benchmark"]
fn bench_adaptive_head() {
    use std::{hint::black_box, time::Instant};
    let (rows, cols) = (262144, 3072);
    let mut head = bench_decay(0, cols);
    head.rows = rows;
    head.policy = MatrixPolicy::Q5Had;
    head.data.resize(rows * cols / 32 * crate::q5::BYTES, 0);
    // Synthetic interleaved tiles with finite FP16 scales.
    for (i, tile) in head
        .data
        .as_chunks_mut::<{ 4 * crate::q5::BYTES }>()
        .0
        .iter_mut()
        .enumerate()
    {
        tile[..8].copy_from_slice(&[0, 32, 0, 32, 0, 32, 0, 32]);
        tile[8..].fill((i.wrapping_mul(131) >> 5) as u8);
    }
    let x = vec![(0..cols).map(|i| (i % 113) as f32 / 113. - 0.5).collect()];
    let mut groups: Vec<_> = (0..1024).collect();
    groups.extend((0..1024).map(|i| 1024 + 63 * i));
    let mut scratch = SubsetScratch::new(cols, 8192);
    let mut buffers = Buffers::default();
    let mut samples = [Vec::new(), Vec::new()];
    for i in 0..111 {
        for j in [i % 2, 1 - i % 2] {
            let start = Instant::now();
            if j == 0 {
                let row = head
                    .project(&q8::Shared::new(&x), 32768, &mut buffers)
                    .pop()
                    .unwrap();
                buffers.recycle(black_box(row));
            } else {
                head.project_subset(&x[0], &groups, &mut scratch);
                black_box(&scratch.scores);
            }
            let ms = start.elapsed().as_secs_f64() * 1000.;
            if i >= 10 {
                samples[j].push(ms);
            }
        }
    }
    let [fixed, adaptive] = samples.map(|mut v| {
        v.sort_by(f64::total_cmp);
        v[50]
    });
    println!(
        "threads={} dotprod={} median fixed={fixed:.6} ms adaptive={adaptive:.6} ms speedup={:.4}x",
        rayon::current_num_threads(),
        q8::use_dotprod(),
        fixed / adaptive
    );
}
#[cfg(test)]
pub(crate) fn assert_mtp_policies(default: &Plan, compact: &Plan) {
    let policies = |plan: &Plan| {
        plan.blocks
            .iter()
            .map(|(_, w)| w)
            .chain([&plan.root])
            .enumerate()
            .flat_map(|(b, w)| w.m.iter().map(move |(key, m)| ((b, key.clone()), m.policy)))
            .collect::<BTreeMap<_, _>>()
    };
    let mut expected = policies(default);
    // The miniature output projection has only 16 columns.
    for key in [
        "nextn.eh_proj",
        "attn_q",
        "attn_k",
        "attn_v",
        "ffn_latent_down",
        "ffn_latent_up",
    ] {
        assert_eq!(
            expected.insert((40, key.into()), MatrixPolicy::Rotated),
            Some(MatrixPolicy::PeakQ8)
        );
    }
    assert_eq!(policies(compact), expected);
}

#[test]
fn threshold_comparison() {
    assert!(!beats(f32::NAN, 0, -1., 1));
    assert!(!beats(1., 0, f32::NAN, 1));
    assert!(beats(-1., 3, -2., 0));
    assert!(beats(-0., 0, 0., 1));
    assert!(!beats(0., 1, -0., 0));
    assert!(!beats(-1., 1, -1., 1));
}

#[test]
fn native16_projection_bits() {
    let mut seed = 73u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for k in [8, 16, 32, 512, 3072] {
        let mut m = bench_decay(4, k);
        for kind in [Kind::Bfloat, Kind::Half] {
            m.kind = kind;
            for (i, b) in m.data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let u = match i / k {
                    0 => (next() as u16 & 0x83ff) | 0x3800,
                    1 => [0, 1, 0x8000, 0x8001, 0x7bff, 0x400, 0x80, 0x3c00][i % 8],
                    2 => next() as u16,
                    _ => 0x7fff,
                };
                *b = u.to_le_bytes();
            }
            let x: Batch = (0..8)
                .map(|_| (0..k).map(|_| next() as i32 as f32 * 1e-9).collect())
                .collect();
            let mut w = vec![0.; k];
            for r in 0..4 {
                m.row(r, &mut w);
                let want: Vec<_> = x
                    .iter()
                    .map(|v| Matrix::native_dot(&w, v).to_bits())
                    .collect();
                for n in [1, 3, 4, 8] {
                    let mut y = [-1.; 9];
                    m.native_row(r, &mut w, &x[..n], &mut y);
                    assert_eq!(y.map(f32::to_bits)[..n], want[..n]);
                    assert_eq!(y[n], -1.);
                }
            }
        }
    }
}

#[test]
fn native_fp8_projection_bits() {
    let mut seed = 921u32;
    let mut next = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed
    };
    for k in [32, 96, 512, 3072] {
        let mut m = bench_decay(4, k);
        m.kind = Kind::Fp8;
        m.data = (0..4 * k)
            .map(|j| {
                let code = (next() >> 24) as u8;
                if j < 2 * k && code & 127 == 127 {
                    code - 1
                } else {
                    code
                }
            })
            .collect();
        m.scales = (0..4 * k / 32)
            .map(|i| {
                if i < 2 * k / 32 {
                    119 + (next() % 16) as u8
                } else {
                    next() as u8
                }
            })
            .collect();
        let x: Batch = (0..8)
            .map(|_| (0..k).map(|_| next() as i32 as f32 * 1e-9).collect())
            .collect();
        let mut scratch = vec![0.; k];
        for r in 0..4 {
            let w: Row = (r * k..(r + 1) * k)
                .map(|j| crate::fp8_e4m3::dequant(m.data[j], m.scales[j / 32]))
                .collect();
            for n in [1, 4, 8] {
                let mut y = vec![0.; n];
                m.native_row(r, &mut scratch, &x[..n], &mut y);
                for (got, v) in y.iter().zip(&x) {
                    assert_eq!(got.to_bits(), Matrix::native_dot(&w, v).to_bits());
                }
            }
        }
    }
}

#[test]
fn compact_router_bits_across_verify_widths() {
    for kind in [Kind::Bfloat, Kind::Fp8] {
        let mut m = bench_decay(16, 3072);
        m.kind = kind;
        let n = m.rows * m.cols;
        if kind == Kind::Fp8 {
            m.data = (0..n)
                .map(|j| ((j * 37) % 127) as u8 | ((j % 2) as u8) << 7)
                .collect();
            m.scales = (0..n / 32).map(|j| 119 + (j % 16) as u8).collect();
        } else {
            m.data = (0..n)
                .flat_map(|j| bf16::from_f32(((j * 37) % 311) as f32 / 31. - 5.).to_le_bytes())
                .collect();
        }
        let mut expanded = bench_decay(m.rows, m.cols);
        expanded.kind = Kind::Float;
        expanded.data.clear();
        let mut row = vec![0.; m.cols];
        for i in 0..m.rows {
            m.row(i, &mut row);
            expanded
                .data
                .extend(row.iter().flat_map(|v| v.to_le_bytes()));
        }
        assert!(m.data.len() + m.scales.len() <= expanded.data.len() / 2);
        let x: Batch = (0..24)
            .map(|i| {
                (0..m.cols)
                    .map(|j| ((j * 19 + i) % 73) as f32 / 7. - 4.)
                    .collect()
            })
            .collect();
        for width in [1, 3, 4, 8, 16, 24] {
            let input = q8::Shared::new(&x[..width]);
            let project = |matrix: &Matrix| {
                let mut flat = vec![];
                matrix.router_flat(&input, &mut flat);
                flat.into_iter().map(f32::to_bits).collect::<Vec<_>>()
            };
            assert_eq!(project(&m), project(&expanded));
        }
    }
}

#[test]
fn sparse_w2_revision_versions_plan_fingerprint() {
    let mut s = NANO;
    s.d = 3072;
    assert!(sparse_w2_revision(DenseQuantMode::Q4Had, s));
    assert!(sparse_w2_revision(DenseQuantMode::Q45HadV, s));
    assert!(sparse_w2_revision(DenseQuantMode::AllQ4HeadQ5, s));
    assert!(!sparse_w2_revision(DenseQuantMode::Bf16, s));
    assert!(!sparse_w2_revision(DenseQuantMode::Q8, s));
    s.d = 32;
    assert!(!sparse_w2_revision(DenseQuantMode::Q4Had, s));
}

#[test]
fn shape_guards_skip_forbid_fallback() {
    // BF16 router_flat with width == 1 and ineligible shapes (rows % 4 != 0, cols == 0, cols % 8 != 0)
    // must not trigger OXE_FORBID_FALLBACK=1.
    let mut r3 = bench_decay(3, 8);
    r3.kind = Kind::Bfloat;
    for (i, b) in r3.data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        *b = bf16::from_f32((i as f32 - 12.) * 0.25).to_le_bytes();
    }
    let x8 = vec![(0..8).map(|j| (j as f32 + 1.) * 0.5).collect::<Row>()];
    let mut flat = Vec::new();
    r3.router_flat(&q8::Shared::new(&x8), &mut flat);
    assert_eq!(flat.len(), 3);
    let mut row = vec![0.; 8];
    for (i, &got) in flat.iter().enumerate() {
        r3.row(i, &mut row);
        assert_eq!(got.to_bits(), Matrix::native_dot(&row, &x8[0]).to_bits());
    }

    let mut r_empty_cols = bench_decay(4, 0);
    r_empty_cols.kind = Kind::Bfloat;
    let x0 = vec![Vec::new()];
    r_empty_cols.router_flat(&q8::Shared::new(&x0), &mut flat);
    assert_eq!(flat, vec![0.; 4]);

    let mut r_unaligned_cols = bench_decay(4, 4);
    r_unaligned_cols.kind = Kind::Bfloat;
    let x4 = vec![vec![1.; 4]];
    r_unaligned_cols.router_flat(&q8::Shared::new(&x4), &mut flat);
    assert_eq!(flat.len(), 4);

    // F16 half_rows with ineligible output shapes (out.len() % 4 != 0, out.is_empty())
    // must not trigger OXE_FORBID_FALLBACK=1 (rows = 3, cols = 32 uses native_projection ASM).
    let mut h3 = bench_decay(3, 32);
    h3.kind = Kind::Half;
    for (i, b) in h3.data.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        *b = f16::from_f32(((i % 19) as f32 - 9.) * 0.125).to_le_bytes();
    }
    let x32 = vec![(0..32).map(|j| (j as f32 - 16.) * 0.25).collect::<Row>()];
    let got = h3.apply(&x32);
    assert_eq!(got.len(), 1);
    assert_eq!(got[0].len(), 3);
    let mut w32 = vec![0.; 32];
    for (r, &v) in got[0].iter().enumerate() {
        h3.row(r, &mut w32);
        assert_eq!(v.to_bits(), Matrix::native_dot(&w32, &x32[0]).to_bits());
    }
    let empty_out = h3.prefix(&x32, 0);
    assert_eq!(empty_out.len(), 1);
    assert!(empty_out[0].is_empty());
}
