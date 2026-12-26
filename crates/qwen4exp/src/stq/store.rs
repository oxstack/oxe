use super::*;
use crate::oxq2h_store::{self, Oxq2hExpertStore};
use crate::stream::{FgExpertCall, FG_EXP_BATCH, FG_EXP_FETCH};
use gguf::qwen4::Weights;
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::{self, Write},
    os::unix::fs::FileExt,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex, OnceLock,
    },
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Format {
    V1 = 1,
    V2 = 2,
}

struct Checksum {
    sha: Sha256,
    blake: Option<Box<blake3::Hasher>>,
}
impl Checksum {
    fn new(format: Format) -> Self {
        Self {
            sha: Sha256::new(),
            blake: (format == Format::V2).then(|| Box::new(blake3::Hasher::new())),
        }
    }
    fn update(&mut self, data: &[u8]) {
        if let Some(h) = &mut self.blake {
            h.update(data);
        } else {
            self.sha.update(data);
        }
    }
    fn finalize(self) -> [u8; 32] {
        match self.blake {
            Some(h) => *h.finalize().as_bytes(),
            None => self.sha.finalize().into(),
        }
    }
}
const HEADER: usize = 48;
const COUNT: usize = LAYERS * EXPERTS;

enum Plan {
    Fixed(Rate),
    Mixed,
    Indexed(Vec<(Rate, usize)>),
}
impl Plan {
    // Offsets include the one-byte-per-expert index. A sentinel ends the last record.
    fn indexed(rates: &[Rate]) -> Result<Self, String> {
        // Bound all following offsets, including the final sentinel.
        file_bound(rates.len(), Rate::ThreeAndHalf, true)?;
        let mut offset = rates.len();
        let mut rows = Vec::with_capacity(rates.len() + 1);
        for &rate in rates {
            rows.push((rate, offset));
            offset += record_bytes(rate);
        }
        rows.push((Rate::Two, offset));
        Ok(Self::Indexed(rows))
    }
    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "2.0" => Ok(Self::Fixed(Rate::Two)),
            "2.25" => Ok(Self::Mixed),
            "2.5" => Ok(Self::Fixed(Rate::TwoAndHalf)),
            "3.0" => Ok(Self::Fixed(Rate::Three)),
            "3.5" => Ok(Self::Fixed(Rate::ThreeAndHalf)),
            _ => Err("expected 2.0, 2.25, 2.5, 3.0 or 3.5".into()),
        }
    }
    // Legacy plans use fixed-size pairs. Indexed offsets include the rate table.
    fn index(&self, key: usize) -> (Rate, usize) {
        let (a, b) = match self {
            Self::Indexed(rows) => return rows[key],
            Self::Fixed(r) => (*r, *r),
            Self::Mixed => (Rate::Two, Rate::TwoAndHalf),
        };
        let offset = (key / 2 * (a.tile() + b.tile()) + key % 2 * a.tile()) * (3 * MATRIX / 512);
        (if key.is_multiple_of(2) { a } else { b }, offset)
    }
    fn prefix(&self, format: Format, id: [u8; 32]) -> Vec<u8> {
        let mut bytes = self.header(format, id).to_vec();
        if let Self::Indexed(rows) = self {
            bytes.extend(rows[..rows.len() - 1].iter().map(|r| r.0 as u8));
        }
        bytes
    }
    fn header(&self, format: Format, id: [u8; 32]) -> [u8; HEADER] {
        let mut h = [0; HEADER];
        h[..8].copy_from_slice(match format {
            Format::V1 => b"OXQSTQ1\0",
            Format::V2 => b"OXQSTQ2\0",
        });
        h[8] = format as u8;
        h[9] = match self {
            Self::Indexed(_) => 10,
            Self::Fixed(r) => *r as u8,
            Self::Mixed => 9,
        };
        h[16..].copy_from_slice(&id);
        h
    }
}

pub(super) fn record_bytes(rate: Rate) -> usize {
    rate.tile() * (3 * MATRIX / 512)
}
pub(super) const OVERHEAD: usize = HEADER + 32;

pub(super) fn file_bound(count: usize, rate: Rate, indexed: bool) -> Result<usize, String> {
    count
        .checked_mul(record_bytes(rate) + usize::from(indexed))
        .and_then(|size| size.checked_add(OVERHEAD))
        .filter(|&size| count > 0 && count <= COUNT && size <= isize::MAX as usize)
        .ok_or_else(|| "invalid STQ record count or size".into())
}

pub(super) fn indexed_bytes(rates: &[Rate]) -> Result<usize, String> {
    Ok(OVERHEAD + Plan::indexed(rates)?.index(rates.len()).1)
}

pub(crate) fn checkpoint(weights: &Weights) -> Result<[u8; 32], String> {
    fingerprint(weights.files.iter().map(|f| f.file())).map_err(err)
}

pub(crate) fn fingerprint<'a>(files: impl Iterator<Item = &'a File>) -> io::Result<[u8; 32]> {
    let mut hash = Sha256::new();
    for dim in [LAYERS, EXPERTS, N_EMBD, FF_EXP] {
        hash.update((dim as u64).to_le_bytes());
    }
    let mut buf = vec![0; 1 << 20];
    for f in files {
        let len = f.metadata()?.len();
        hash.update(len.to_le_bytes());
        let mut pos = 0;
        while pos < len {
            let n = (len - pos).min(buf.len() as u64) as usize;
            f.read_exact_at(&mut buf[..n], pos)?;
            hash.update(&buf[..n]);
            pos += n as u64;
        }
    }
    Ok(hash.finalize().into())
}

pub(crate) fn expand(ty: u32, data: &[u8], out: &mut [f32]) -> Result<(), String> {
    let stride = match ty {
        12 => 144,
        13 => 176,
        14 => 210,
        23 => 136,
        _ => return Err(format!("unsupported expert GGML type {ty}")),
    };
    if data.len() != out.len() / 256 * stride {
        return Err("bad expert length".into());
    }
    for (b, y) in data.chunks_exact(stride).zip(out.as_chunks_mut::<256>().0) {
        let scale = |i: usize| f16::from_le_bytes([b[i], b[i + 1]]).to_f32();
        for (i, v) in y.iter_mut().enumerate() {
            let j = i / 32;
            *v = match ty {
                23 => {
                    let hi = u16::from_le_bytes([b[2], b[3]]);
                    let s =
                        ((b[4 + j / 2] >> (4 * (j % 2))) & 15) | (((hi >> (2 * j)) as u8 & 3) << 4);
                    let q = (b[8 + 16 * j + i % 16] >> (4 * ((i / 16) % 2))) & 15;
                    scale(0) * (s as f32 - 32.) * crate::ffi::KVALUES_IQ4NL[q as usize] as f32
                }
                14 => {
                    let t = (i / 32) % 4;
                    let low = b[i / 128 * 64 + t % 2 * 32 + i % 32] >> (4 * (t / 2));
                    let high = b[128 + i / 128 * 32 + i % 32] >> (2 * t);
                    let q = (low & 15) | ((high & 3) << 4);
                    scale(208) * (b[192 + i / 16] as i8 as f32) * (q as f32 - 32.)
                }
                _ => {
                    let s = &b[4..16];
                    let (d, min) = if j < 4 {
                        (s[j] & 63, s[4 + j] & 63)
                    } else {
                        (
                            (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4),
                            (s[j + 4] >> 4) | ((s[j] >> 6) << 4),
                        )
                    };
                    let q = (b[stride - 128 + j / 2 * 32 + i % 32] >> (4 * (j % 2))) & 15;
                    let q = if ty == 13 {
                        q | (((b[16 + i % 32] >> j) & 1) << 4)
                    } else {
                        q
                    };
                    scale(0) * d as f32 * q as f32 - scale(2) * min as f32
                }
            }
        }
    }
    Ok(())
}

/// Stream one expert matrix at a time. Publish atomically without overwriting a GGUF.
pub fn pack(model: &Path, output: &Path, rate: &str) -> Result<(), String> {
    pack_format(model, output, rate, Format::V1)
}

pub fn pack_format(model: &Path, output: &Path, rate: &str, format: Format) -> Result<(), String> {
    let plan = Plan::parse(rate)?;
    if rate == "3.5" && format != Format::V2 {
        return Err("3.5 bpw requires oxqstq2".into());
    }
    let weights = Weights::open(model)?;
    write_pack_identified(&weights, output, format, plan, checkpoint(&weights)?)
}

pub fn pack_profile(
    model: &Path,
    output: &Path,
    path: &Path,
    target: Option<f64>,
) -> Result<(), String> {
    let weights = Weights::open(model)?;
    let id = checkpoint(&weights)?;
    let rates = super::profile_rates(path, id, target)?;
    write_pack_identified(&weights, output, Format::V2, Plan::indexed(&rates)?, id)
}

type Matrix<'a> = Option<&'a (usize, gguf::TensorInfo)>;

fn layer_matrices(weights: &Weights, layer: usize) -> [Matrix<'_>; 3] {
    ["gate", "up", "down"].map(|part| {
        let name = format!("blk.{layer}.ffn_{part}_exps.weight");
        weights.tensors.iter().find(|(_, t)| t.name == name)
    })
}

fn load_rows(
    weights: &Weights,
    entry: Matrix<'_>,
    i: usize,
    expert: usize,
    first: usize,
    values: &mut [f32],
) -> Result<(), String> {
    let (shard, t) = entry.ok_or("missing routed matrix")?;
    let cols = if i == 2 { FF_EXP } else { N_EMBD };
    let rows = MATRIX / cols;
    if t.shape != [cols as u64, rows as u64, EXPERTS as u64]
        || expert >= EXPERTS
        || !values.len().is_multiple_of(cols)
        || first > rows
        || values.len() / cols > rows - first
    {
        return Err("invalid routed shape".into());
    }
    let data = weights.files[*shard].tensor_data(t);
    if !data.len().is_multiple_of(EXPERTS * rows) {
        return Err("invalid routed length".into());
    }
    let stride = data.len() / (EXPERTS * rows);
    let start = (expert * rows + first) * stride;
    expand(
        t.ty.0,
        &data[start..][..values.len() / cols * stride],
        values,
    )
}

/// Calibrate the four rates on 1/128 of every routed matrix, then stream
/// the chosen records. Sample complete rows so rotations and scales match.
pub fn pack_calibrated(model: &Path, output: &Path, target: f64) -> Result<(), String> {
    let limit = calibration::limit(COUNT, target)?;
    let weights = Weights::open(model)?;
    let id = checkpoint(&weights)?;
    let mut scores = Vec::with_capacity(COUNT);
    let [mut gate, mut up, mut down] = std::array::from_fn(|_| vec![0.; MATRIX / 128]);
    let mut energy = vec![0.; FF_EXP];
    for layer in 0..LAYERS {
        let matrices = layer_matrices(&weights, layer);
        for expert in 0..EXPERTS {
            let group = (layer * 37 + expert * 17) % 128;
            let first = group * (FF_EXP / 128);
            load_rows(&weights, matrices[0], 0, expert, first, &mut gate)?;
            load_rows(&weights, matrices[1], 1, expert, first, &mut up)?;
            load_rows(
                &weights,
                matrices[2],
                2,
                expert,
                group * (N_EMBD / 128),
                &mut down,
            )?;
            let importance = if fisher::enabled() {
                energy.fill(0.);
                for row in down.as_chunks::<FF_EXP>().0 {
                    fisher::accumulate(&mut energy, row);
                }
                fisher::normalize(&mut energy)?;
                Some(&energy[first..][..FF_EXP / 128])
            } else {
                None
            };
            scores.push(calibration::probe(&gate, &up, &down, importance)?);
        }
    }
    let (rates, bytes) = calibration::allocate(&scores, limit)?;
    if indexed_bytes(&rates)? != bytes || bytes > limit {
        return Err("STQ calibration exceeded file budget".into());
    }
    let [a, b, c, d] = Rate::ALL.map(|rate| rates.iter().filter(|&&r| r == rate).count());
    eprintln!("OXQSTQ2 2.0={a} 2.5={b} 3.0={c} 3.5={d} total_bytes={bytes} limit={limit}");
    write_pack_identified(&weights, output, Format::V2, Plan::indexed(&rates)?, id)
}

fn write_pack_identified(
    weights: &Weights,
    output: &Path,
    format: Format,
    plan: Plan,
    id: [u8; 32],
) -> Result<(), String> {
    let mut tmp =
        tempfile::NamedTempFile::new_in(output.parent().unwrap_or(Path::new("."))).map_err(err)?;
    let mut hash = Checksum::new(format);
    let mut write = |data: &[u8]| {
        hash.update(data);
        tmp.write_all(data).map_err(err)
    };
    write(&plan.prefix(format, id))?;
    let use_fisher = format == Format::V2 && fisher::enabled();
    let mut importance = Vec::new();
    let mut values = vec![0.; MATRIX];
    let mut gate = if format == Format::V2 {
        vec![0.; MATRIX]
    } else {
        Vec::new()
    };
    for layer in 0..LAYERS {
        let matrices = layer_matrices(weights, layer);
        for expert in 0..EXPERTS {
            let rate = plan.index(layer * EXPERTS + expert).0;
            // Reuse the expansion buffer for a down prepass, keeping record
            // order and peak matrix storage unchanged.
            let load = |i: usize, values: &mut [f32]| {
                load_rows(weights, matrices[i], i, expert, 0, values)
            };
            if use_fisher {
                load(2, &mut values)?;
                importance.clear();
                importance.resize(FF_EXP, 0.);
                for row in values.as_chunks::<FF_EXP>().0 {
                    fisher::accumulate(&mut importance, row);
                }
                fisher::normalize(&mut importance)?;
            }
            for i in 0..3 {
                load(i, &mut values)?;
                let cols = if i == 2 { FF_EXP } else { N_EMBD };
                match (format, i) {
                    (Format::V2, 0) => std::mem::swap(&mut gate, &mut values),
                    (Format::V2, 1) => write(&pack_weighted(
                        format,
                        rate,
                        &mut gate,
                        cols,
                        Some(&mut values),
                        use_fisher.then_some(importance.as_slice()),
                    )?)?,
                    _ => write(&pack_matrix(format, rate, &mut values, cols, None)?)?,
                }
            }
        }
        eprintln!("packed layer {}/{LAYERS}", layer + 1);
    }
    tmp.write_all(&hash.finalize()).map_err(err)?;
    if tmp.as_file().metadata().map_err(err)?.len() != (OVERHEAD + plan.index(COUNT).1) as u64 {
        return Err("STQ size disagrees with rate plan".into());
    }
    tmp.as_file().sync_all().map_err(err)?;
    tmp.persist_noclobber(output).map_err(|e| e.to_string())?;
    Ok(())
}
fn err(e: io::Error) -> String {
    e.to_string()
}

fn validate(data: &[u8], id: [u8; 32], count: usize) -> Result<(Plan, Format), String> {
    file_bound(count, Rate::ThreeAndHalf, true)?;
    let h = data.get(..HEADER).ok_or("short STQ header")?;
    let plan = match h[9] {
        4 => Plan::Fixed(Rate::Two),
        5 => Plan::Fixed(Rate::TwoAndHalf),
        6 => Plan::Fixed(Rate::Three),
        7 if h[8] == 2 => Plan::Fixed(Rate::ThreeAndHalf),
        9 => Plan::Mixed,
        10 if h[8] == 2 => {
            let rates = data
                .get(HEADER..HEADER + count)
                .ok_or("short STQ index")?
                .iter()
                .map(|b| match b {
                    4 => Ok(Rate::Two),
                    5 => Ok(Rate::TwoAndHalf),
                    6 => Ok(Rate::Three),
                    7 => Ok(Rate::ThreeAndHalf),
                    _ => Err("invalid STQ index"),
                })
                .collect::<Result<Vec<_>, _>>()?;
            Plan::indexed(&rates)?
        }
        _ => return Err("unknown STQ rate".into()),
    };
    let format = match h[8] {
        1 => Format::V1,
        2 => Format::V2,
        _ => return Err("unknown STQ version".into()),
    };
    if h != plan.header(format, id) {
        return Err("STQ magic, version or model fingerprint mismatch".into());
    }
    let end = HEADER + plan.index(count).1;
    if data.len() != end + 32 {
        return Err("incorrect STQ length".into());
    }
    let mut hash = Checksum::new(format);
    hash.update(&data[..HEADER + plan.index(0).1]);
    // V1 accepts +0 only among signed zeros. V2 requires finite nonzero scales.
    for key in 0..count {
        let (rate, start) = plan.index(key);
        let record = &data[HEADER + start..HEADER + plan.index(key + 1).1];
        hash.update(record);
        for tile in record.chunks_exact(rate.tile()) {
            if tile[..8].as_chunks::<2>().0.iter().any(|&b| match format {
                Format::V1 => b[1] >= 0x7c,
                Format::V2 => !(1..0x7c00).contains(&(u16::from_le_bytes(b) & 0x7fff)),
            }) {
                return Err("invalid STQ scale".into());
            }
        }
    }
    if hash.finalize()[..] != data[end..] {
        return Err("STQ checksum mismatch".into());
    }
    Ok((plan, format))
}

#[derive(Default)]
enum Discovery {
    #[default]
    Auto,
    On,
    Off,
    Explicit(PathBuf),
}

impl Discovery {
    fn from_env() -> Self {
        Self::read(|key| std::env::var_os(key))
    }

    fn read(lookup: impl Fn(&str) -> Option<std::ffi::OsString>) -> Self {
        let mode = lookup("OXE_QWEN4_STQ").unwrap_or_default();
        let mode = mode.to_string_lossy();
        if mode.trim().eq_ignore_ascii_case("off") {
            Self::Off
        } else if let Some(path) = override_path(lookup) {
            Self::Explicit(path)
        } else if mode.trim().eq_ignore_ascii_case("on") {
            Self::On
        } else {
            Self::Auto
        }
    }

    fn allowed(&self, fully_resident: bool) -> bool {
        match self {
            Self::Off => false,
            Self::Auto => !fully_resident,
            Self::On | Self::Explicit(_) => true,
        }
    }

    fn explicit(&self) -> Option<&Path> {
        match self {
            Self::Explicit(path) => Some(path),
            _ => None,
        }
    }
}

fn override_path(lookup: impl Fn(&str) -> Option<std::ffi::OsString>) -> Option<PathBuf> {
    ["OXE_QWEN4_STQ_PATH", "OXE_QWEN4_STQ_SIDECAR"]
        .into_iter()
        .find_map(|key| lookup(key).filter(|s| !s.is_empty()))
        .map(PathBuf::from)
}

pub(super) fn discover(model: &Path) -> Result<Option<PathBuf>, String> {
    for extension in ["oxqstq", "oxstq"] {
        let path = model.with_extension(extension);
        match path.metadata() {
            Ok(meta) if meta.is_file() => return Ok(Some(path)),
            Ok(_) => continue,
            Err(e) if e.kind() == io::ErrorKind::NotFound => continue,
            Err(e) => return Err(format!("{}: {e}", path.display())),
        }
    }
    Ok(None)
}

/// Called only for fast requests when the unified expert graph is unavailable.
pub fn check_mapped_fallback(model: &Path) -> Result<(), String> {
    if oxq2h_store::discover(model, std::env::var_os("OXE_QWEN4_OXQ2H").as_deref())?.is_some() {
        return Err("Qwen4 OXQ2H requires the unified expert callback".into());
    }
    check_mapped(model, Discovery::from_env())
}

fn check_mapped(model: &Path, discovery: Discovery) -> Result<(), String> {
    if discovery.allowed(false) && (discovery.explicit().is_some() || discover(model)?.is_some()) {
        return Err(
            "Qwen4 STQ requires the unified expert callback, which failed admission".into(),
        );
    }
    Ok(())
}

struct Bank {
    // Advise the exact inode we validated and mapped, even after a pack rename.
    #[cfg(target_os = "linux")]
    file: File,
    data: memmap2::Mmap,
    plan: Plan,
    format: Format,
    scratch: Vec<Mutex<Scratch>>,
}
#[derive(Default)]
pub(crate) struct Sidecar {
    discovery: Discovery,
    #[cfg(test)]
    fixture_count: Option<usize>,
    files: Option<io::Result<Vec<File>>>,
    model: PathBuf,
    bank: OnceLock<Bank>,
    ox_path: Option<PathBuf>,
    pub(crate) stream_r4: bool,
    ox: OnceLock<Oxq2hExpertStore>,
    #[cfg(test)]
    ox_shape: Option<oxq2h_store::Shape>,
    active: AtomicBool,
}
impl Bank {
    fn release_pages(&self) -> Result<(), String> {
        // SAFETY: the engine has quiesced all graph workers. No record slices
        // survive dispatch and the immutable file remains mapped for reuse.
        unsafe {
            self.data
                .unchecked_advise(memmap2::UncheckedAdvice::DontNeed)
        }
        .map_err(|e| format!("discard STQ mapping pages: {e}"))
    }
}

impl Sidecar {
    #[cfg(test)]
    pub(crate) fn test_pack(
        model: &Path,
        lookup: impl Fn(&str) -> Option<std::ffi::OsString>,
    ) -> Self {
        let id = fingerprint(std::iter::empty()).unwrap();
        let mut bytes = Plan::Mixed.header(Format::V2, id).to_vec();
        bytes.resize(HEADER + Plan::Mixed.index(2).1, 0x10);
        bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
        let path = override_path(&lookup).unwrap_or_else(|| model.with_extension("oxqstq"));
        std::fs::write(path, bytes).unwrap();
        Self {
            discovery: Discovery::read(lookup),
            model: model.to_owned(),
            files: Some(Ok(Vec::new())),
            fixture_count: Some(2),
            ..Self::default()
        }
    }

    #[cfg(test)]
    pub(crate) fn ox_fixture(model: &Path, shape: oxq2h_store::Shape, setting: &str) -> Self {
        Self {
            model: model.into(),
            files: Some(Ok(vec![File::open(model).unwrap()])),
            ox_path: oxq2h_store::discover(model, Some(setting.as_ref())).unwrap(),
            ox_shape: Some(shape),
            discovery: Discovery::Off,
            ..Self::default()
        }
    }
    #[cfg(test)]
    pub(crate) fn test_bank(reclaim: impl FnOnce() -> Result<(), String>) -> Self {
        let mut file = tempfile::NamedTempFile::new().unwrap();
        let id = fingerprint(std::iter::empty()).unwrap();
        let plan = Plan::Mixed;
        // A two-record OXQSTQ1 mixed-rate fixture, independent of packer defaults.
        let mut bytes = vec![0; HEADER + plan.index(2).1];
        bytes[..10].copy_from_slice(b"OXQSTQ1\0\x01\x09");
        bytes[16..HEADER].copy_from_slice(&id);
        bytes.extend_from_slice(&Sha256::digest(&bytes));
        file.write_all(&bytes).unwrap();
        let side = Self {
            discovery: Discovery::On,
            files: Some(Ok(Vec::new())),
            ..Self::default()
        };
        side.load(file.path(), 1, 2, reclaim).unwrap();
        side
    }

    #[cfg(all(test, target_os = "linux"))]
    pub(crate) fn test_mapping(&self) -> &[u8] {
        &self.bank.get().unwrap().data
    }

    pub(crate) fn loaded(&self) -> bool {
        self.bank.get().is_some() || self.ox.get().is_some()
    }

    pub(crate) fn new(weights: &Weights, path: &Path) -> Result<Self, String> {
        let ox_path = oxq2h_store::discover(path, std::env::var_os("OXE_QWEN4_OXQ2H").as_deref())?;
        let stream_r4 = ox_path.is_some()
            && !std::env::var("OXE_QWEN4_OXQ2H_SKIP_R4").is_ok_and(|v| v.trim() == "0");
        Ok(Self {
            discovery: Discovery::from_env(),
            ox_path,
            stream_r4,
            files: Some(weights.files.iter().map(|f| f.file().try_clone()).collect()),
            model: path.to_owned(),
            ..Self::default()
        })
    }
    pub(crate) fn ox_configured(&self) -> bool {
        self.ox_path.is_some()
    }
    pub(crate) fn allowed(&self, fully_resident: bool) -> bool {
        self.ox.get().is_some() || self.discovery.allowed(fully_resident)
    }

    pub(crate) fn prepare(
        &self,
        fast: bool,
        fully_resident: bool,
        threads: usize,
        reclaim: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        if !fast || self.loaded() {
            return Ok(());
        }
        if let Some(path) = &self.ox_path {
            let files = self
                .files
                .as_ref()
                .ok_or("missing model")?
                .as_ref()
                .map_err(|e| e.to_string())?;
            let shape = oxq2h_store::MODEL;
            #[cfg(test)]
            let shape = self.ox_shape.unwrap_or(shape);
            let store = Oxq2hExpertStore::open(path, shape, files, threads, reclaim)
                .map_err(|e| format!("Qwen4 OXQ2H: {e}"))?;
            let _ = self.ox.set(store);
            eprintln!("qwen4: validated OXQ2H for :fast");
            return Ok(());
        }
        if !self.allowed(fully_resident) {
            return Ok(());
        }
        let count = COUNT;
        #[cfg(test)]
        let count = self.fixture_count.unwrap_or(count);
        self.resolve_with_reclaim(self.discovery.explicit(), threads, count, reclaim)
    }
    #[cfg(test)]
    fn resolve(&self, explicit: Option<&Path>, threads: usize, count: usize) -> Result<(), String> {
        self.resolve_with_reclaim(explicit, threads, count, || Ok(()))
    }

    fn resolve_with_reclaim(
        &self,
        explicit: Option<&Path>,
        threads: usize,
        count: usize,
        reclaim: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        let path = match explicit {
            Some(path) => path.to_owned(),
            None => match discover(&self.model)? {
                Some(path) => path,
                None => return Ok(()),
            },
        };
        self.load(&path, threads, count, reclaim)
            .map_err(|e| format!("{}: {e}", path.display()))
    }
    fn load(
        &self,
        path: &Path,
        threads: usize,
        count: usize,
        reclaim: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        if usize::BITS < 64 {
            return Err("STQ requires 64-bit addressing".into());
        }
        if !path.metadata().map_err(err)?.is_file() {
            return Err("expected regular STQ file".into());
        }
        let file = File::open(path).map_err(err)?;
        let meta = file.metadata().map_err(err)?;
        let size = meta.len();
        if !meta.is_file()
            || size > isize::MAX as u64
            || size < file_bound(count, Rate::Two, false)? as u64
            || size > file_bound(count, Rate::ThreeAndHalf, true)? as u64
        {
            return Err("invalid STQ file size".into());
        }
        // SAFETY: same immutable, read-only model contract as GGUF. The packer
        // publishes by rename and never edits an existing file in place.
        let data = unsafe { memmap2::Mmap::map(&file) }.map_err(err)?;
        // Validation touches every record. Release strict pages before the
        // first fault, after discovery and cheap file checks have succeeded.
        reclaim()?;
        let files = self
            .files
            .as_ref()
            .ok_or("missing model")?
            .as_ref()
            .map_err(|e| e.to_string())?;
        let (plan, format) = validate(&data, fingerprint(files.iter()).map_err(err)?, count)?;
        eprintln!(
            "qwen4-stq: validated {} ({} bytes) for :fast decode",
            path.display(),
            size
        );
        let scratch = (0..threads.clamp(1, 64))
            .map(|_| {
                let m = Mutex::new(Scratch::new());
                // Touch once at load time so platforms with lazy mutex init
                // (e.g. macOS os_unfair_lock) never allocate on first dispatch.
                drop(m.lock());
                m
            })
            .collect();
        let bank = Bank {
            #[cfg(target_os = "linux")]
            file,
            data,
            plan,
            format,
            scratch,
        };
        // A strict copy probe may run between preparation and activation.
        // Leave clean pages in the OS cache, without retaining process RSS.
        bank.release_pages()?;
        let _ = self.bank.set(bank);
        Ok(())
    }
    pub(crate) fn enable(&self, on: bool) {
        if let Some(store) = self.ox.get() {
            if self.active.swap(on, Ordering::AcqRel) && !on {
                if let Err(e) = store.release_pages() {
                    eprintln!("qwen4 OXQ2H: {e}");
                }
            }
            return;
        }
        let Some(bank) = self.bank.get() else { return };
        if self.active.swap(on, Ordering::AcqRel) && !on {
            if let Err(e) = bank.release_pages() {
                eprintln!("qwen4-stq: {e}");
            }
        }
    }
    pub(crate) fn active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }
    // SAFETY: unified graph callback. Each token has TOP_K contiguous IDs,
    // one input and TOP_K disjoint output vectors with graph-provided strides.
    pub(crate) unsafe fn dispatch(&self, c: &FgExpertCall) -> bool {
        if !self.active()
            || c.n_tokens <= 0
            || (c.n_tokens as usize > MAX_BATCH && self.ox.get().is_none())
            || c.il as usize >= LAYERS
        {
            return false;
        }
        if c.kind == FG_EXP_FETCH {
            return self.ox.get().is_some() || !c.router.is_null();
        }
        if c.kind != FG_EXP_BATCH || c.ith < 0 || c.ith >= c.nth {
            return false;
        }
        let ith = c.ith as usize;
        if let Some(store) = self.ox.get() {
            let shape = store.shape;
            if c.il as usize >= shape.layers {
                return false;
            }
            let mut work = store.scratch[ith % store.scratch.len()]
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            // Prefill has no graph width cap. Keep router scratch bounded
            // and use the same per-expert panel code as decode and verify.
            for base in (0..c.n_tokens as usize).step_by(MAX_BATCH) {
                let chunk = FgExpertCall {
                    n_tokens: (c.n_tokens - base as i32).min(MAX_BATCH as i32),
                    ids: c.ids.byte_add(base * c.ids_nb1),
                    src: c.src.byte_add(base * c.src_nb2),
                    dst: c.dst.byte_add(base * c.dst_nb2),
                    ..*c
                };
                let c = &chunk;
                self.dispatch_rows(c, shape, |key, slots| {
                    for panel in slots.chunks(8) {
                        let input = &mut work.input;
                        input.clear();
                        input.reserve(panel.len() * shape.k);
                        for &slot in panel {
                            let x = c.src.byte_add(slot / TOP_K * c.src_nb2);
                            input.extend_from_slice(std::slice::from_raw_parts(x, shape.k));
                        }
                        let output = store.forward(key, &mut work);
                        scatter(c, panel, output, shape.k);
                    }
                });
            }
            return true;
        }
        let Some(bank) = self.bank.get() else {
            return false;
        };
        let mut work = bank.scratch[ith % bank.scratch.len()]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        self.dispatch_rows(c, oxq2h_store::MODEL, |key, slots| {
            let (rate, start) = bank.plan.index(key);
            let w = &bank.data[HEADER + start..HEADER + bank.plan.index(key + 1).1];
            for (a, &slot) in slots.iter().enumerate() {
                let x = c.src.byte_add(slot / TOP_K * c.src_nb2);
                work.rows[a * N_EMBD..][..N_EMBD]
                    .copy_from_slice(std::slice::from_raw_parts(x, N_EMBD));
            }
            work.expert(bank.format, rate, w, slots.len());
            scatter(c, slots, &work.rows, N_EMBD);
        })
    }

    // Same callback contract as dispatch. Shape is fixed by the engine.
    unsafe fn dispatch_rows(
        &self,
        c: &FgExpertCall,
        shape: oxq2h_store::Shape,
        mut run: impl FnMut(usize, &[usize]),
    ) -> bool {
        let ith = c.ith as usize;
        // Each distinct expert belongs to one worker. Preserve token order
        // when gathering shared verify rows, then scatter into router slots.
        const END: u16 = u16::MAX;
        const {
            assert!(MAX_BATCH * TOP_K < END as usize);
            assert!(EXPERTS <= END as usize);
        }
        let mut head = [END; EXPERTS];
        let mut next = [END; MAX_BATCH * TOP_K];
        let mut owned = [0u16; EXPERTS];
        let mut count = 0;
        let mut group = 0;
        let pairs = c.n_tokens as usize * TOP_K;
        for p in (0..pairs).rev() {
            let e = *c.ids.byte_add(p / TOP_K * c.ids_nb1).add(p % TOP_K) as usize;
            if e >= shape.experts {
                if ith == 0 {
                    c.dst
                        .byte_add(p / TOP_K * c.dst_nb2 + p % TOP_K * c.dst_nb1)
                        .write_bytes(0, shape.k);
                }
                continue;
            }
            if head[e] == END {
                if group % c.nth as usize == ith {
                    owned[count] = e as u16;
                    count += 1;
                }
                group += 1;
            }
            next[p] = std::mem::replace(&mut head[e], p as u16);
        }
        for &expert in &owned[..count] {
            let e = expert as usize;
            let key = c.il as usize * shape.experts + e;
            let mut slots = [0; MAX_BATCH];
            let mut p = head[e];
            // A router normally selects distinct IDs per token. Bound
            // scratch even for a malformed row with repeated IDs.
            while p != END {
                let mut n = 0;
                while p != END && n < MAX_BATCH {
                    slots[n] = p as usize;
                    n += 1;
                    p = next[p as usize];
                }
                #[cfg(test)]
                PASSES.set(PASSES.get() + 1);
                run(key, &slots[..n]);
            }
        }
        true
    }
}

// SAFETY: slots belong exclusively to this worker, as assigned by dispatch_rows.
unsafe fn scatter(c: &FgExpertCall, slots: &[usize], rows: &[f32], k: usize) {
    for (&slot, row) in slots.iter().zip(rows.chunks_exact(k)) {
        let y = c
            .dst
            .byte_add(slot / TOP_K * c.dst_nb2 + slot % TOP_K * c.dst_nb1);
        y.copy_from_nonoverlapping(row.as_ptr(), k);
    }
}

#[cfg(test)]
thread_local! {static PASSES:std::cell::Cell<usize>=const{std::cell::Cell::new(0)};}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mapped_fallback_requires_callback_only_for_selected_packs() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.gguf");
        assert!(check_mapped(&model, Discovery::Auto).is_ok());
        assert!(
            check_mapped(&model, Discovery::Explicit(dir.path().join("custom.oxstq"))).is_err()
        );
        std::fs::write(model.with_extension("oxstq"), b"fixture").unwrap();
        assert!(check_mapped(&model, Discovery::Off).is_ok());
        assert!(check_mapped(&model, Discovery::Auto).is_err());
        assert!(check_mapped(&model, Discovery::On).is_err());
    }

    #[test]
    fn first_nonempty_override_wins() {
        for (primary, expected) in [("custom.oxqstq", "custom.oxqstq"), ("", "legacy.oxstq")] {
            let selected = override_path(|key| match key {
                "OXE_QWEN4_STQ_PATH" => Some(primary.into()),
                "OXE_QWEN4_STQ_SIDECAR" => Some("legacy.oxstq".into()),
                _ => None,
            });
            assert_eq!(selected.as_deref(), Some(Path::new(expected)));
        }
        assert_eq!(override_path(|_| None), None);
    }

    #[test]
    fn mode_switch_and_checked_sibling() {
        for format in [Format::V1, Format::V2] {
            for ext in ["oxqstq", "oxstq"] {
                check_sidecar(format, ext);
            }
        }
    }

    fn check_sidecar(format: Format, ext: &str) {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.gguf");
        std::fs::write(&model, b"fixture").unwrap();
        let file = File::open(&model).unwrap();
        let id = fingerprint([&file].into_iter()).unwrap();
        let side = Sidecar {
            files: Some(Ok(vec![file])),
            model: model.clone(),
            ..Default::default()
        };
        side.resolve_with_reclaim(None, 1, 2, || unreachable!())
            .unwrap();
        assert!(side
            .resolve(Some(&model.with_extension(ext)), 1, 2)
            .is_err());
        std::fs::write(model.with_extension(ext), b"bad").unwrap();
        side.prepare(false, false, 1, || unreachable!()).unwrap();
        assert!(side.resolve(None, 1, 2).is_err());
        assert!(side.bank.get().is_none());
        let plan = Plan::Mixed;
        let mut bytes = plan.header(format, id).to_vec();
        bytes.resize(HEADER + plan.index(2).1, 0);
        for key in 0..2 {
            let (rate, start) = plan.index(key);
            for tile in
                bytes[HEADER + start..HEADER + plan.index(key + 1).1].chunks_exact_mut(rate.tile())
            {
                let high = if format == Format::V2 { 144 } else { 16 };
                tile[..8].copy_from_slice(&[0, 16, 1, 16, 2, high, 3, high]);
                for (i, v) in tile[8..].iter_mut().enumerate() {
                    *v = (i * 71 + key) as u8;
                }
            }
        }
        let end = bytes.len();
        let digest = |data: &[u8]| -> [u8; 32] {
            match format {
                Format::V1 => Sha256::digest(data).into(),
                Format::V2 => *blake3::hash(data).as_bytes(),
            }
        };
        bytes.extend_from_slice(&digest(&bytes));
        for bits in [0x7c00u16, 0xfc00, 0x7e01, 0xfe01, 0x8000, 0, 0xbc00] {
            let mut bad = bytes.clone();
            bad[HEADER..HEADER + 2].copy_from_slice(&bits.to_le_bytes());
            let checksum = digest(&bad[..end]);
            bad[end..].copy_from_slice(&checksum);
            assert_eq!(
                validate(&bad, id, 2).is_ok(),
                matches!((format, bits), (Format::V1, 0) | (Format::V2, 0xbc00))
            );
        }
        for pos in [0, 8, 9, 10, 16, HEADER + 11, bytes.len() - 1] {
            bytes[pos] ^= 1;
            assert!(validate(&bytes, id, 2).is_err());
            bytes[pos] ^= 1;
        }
        assert!(validate(&bytes, [0; 32], 2).is_err());
        assert!(validate(&bytes[..bytes.len() - 1], id, 2).is_err());
        std::fs::write(model.with_extension(ext), bytes).unwrap();
        side.resolve(None, 2, 2).unwrap();
        let x = vec![1f32; N_EMBD];
        let mut y = vec![123f32; TOP_K * N_EMBD];
        let ids = [1, 0, -1, -1, -1, -1, -1, -1];
        let call = FgExpertCall {
            kind: FG_EXP_BATCH,
            il: 0,
            ith: 0,
            nth: 1,
            n_tokens: 1,
            ids: ids.as_ptr(),
            ids_nb1: TOP_K * 4,
            src: x.as_ptr(),
            src_nb1: N_EMBD * 4,
            src_nb2: N_EMBD * 4,
            dst: y.as_mut_ptr(),
            dst_nb1: N_EMBD * 4,
            dst_nb2: TOP_K * N_EMBD * 4,
            router: std::ptr::null(),
        };
        for fast in [false, true, false] {
            y.fill(123.);
            side.enable(fast);
            let before = crate::stq::tests::ALLOCS.get();
            // SAFETY: the fixture supplies a complete input and eight disjoint output slots.
            assert_eq!(unsafe { side.dispatch(&call) }, fast);
            assert_eq!(crate::stq::tests::ALLOCS.get(), before);
            if fast {
                assert!(y[..2 * N_EMBD].iter().all(|v| v.is_finite() && *v != 123.));
                assert!(y[2 * N_EMBD..].iter().all(|v| *v == 0.));
            } else {
                assert!(y.iter().all(|v| v.to_bits() == 123f32.to_bits()));
            }
        }
        side.enable(true);
        check_wide(&side, format, 2);
    }

    #[test]
    fn legacy_rates_and_calibrated_file() {
        // Build legacy headers independently of Plan so a wire renumbering
        // cannot silently change both writer and reader in lockstep.
        let id = [19; 32];
        for version in [1, 2] {
            for (code, len) in [(4, 835584), (5, 1032192), (6, 1228800)] {
                let mut data = vec![0; HEADER + len];
                data[..8].copy_from_slice(if version == 1 {
                    b"OXQSTQ1\0"
                } else {
                    b"OXQSTQ2\0"
                });
                data[8] = version;
                data[9] = code;
                data[16..HEADER].copy_from_slice(&id);
                data[HEADER..].fill(0x10);
                if version == 1 {
                    data.extend_from_slice(&Sha256::digest(&data));
                } else {
                    data.extend_from_slice(blake3::hash(&data).as_bytes());
                }
                let (plan, _) = validate(&data, id, 1).unwrap();
                assert_eq!(plan.index(0).0 as u8, code);
                assert_eq!(plan.index(1).1, len);
            }
        }
        let mut seed = 88u32;
        let samples = [0.01, 0.125, 0.25, 0.5].map(|scale| {
            let [g, u, d]: [Vec<_>; 3] = std::array::from_fn(|_| {
                (0..MATRIX / 128)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        scale * (seed as i32 as f32 / 2147483648.)
                    })
                    .collect()
            });
            (g, u, d)
        });
        let scores = samples
            .iter()
            .map(|(g, u, d)| calibration::probe(g, u, d, None).unwrap())
            .collect::<Vec<_>>();
        let limit = calibration::limit(samples.len(), 3.5).unwrap();
        let (rates, used) = calibration::allocate(&scores, limit).unwrap();
        assert!(
            rates.contains(&Rate::ThreeAndHalf) && !rates.iter().all(|r| *r == Rate::ThreeAndHalf)
        );
        let mut data = Plan::indexed(&rates).unwrap().prefix(Format::V2, id);
        for ((mut g, mut u, mut d), &rate) in samples.into_iter().zip(&rates) {
            let pair = pack_matrix(Format::V2, rate, &mut g, N_EMBD, Some(&mut u)).unwrap();
            let down = pack_matrix(Format::V2, rate, &mut d, FF_EXP, None).unwrap();
            data.extend(pair.repeat(128));
            data.extend(down.repeat(128));
        }
        data.extend_from_slice(blake3::hash(&data).as_bytes());
        assert_eq!(used, data.len());
        assert!(used <= limit && limit - used < 196608);
        let (parsed, _) = validate(&data, id, rates.len()).unwrap();
        for (key, &rate) in rates.iter().enumerate() {
            assert_eq!(parsed.index(key).0, rate);
        }
    }

    #[test]
    fn indexed_pack_roundtrip() {
        let file = tempfile::tempfile().unwrap();
        let id = fingerprint([&file].into_iter()).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let side = Sidecar {
            files: Some(Ok(vec![file])),
            model: dir.path().join("mixed.gguf"),
            ..Default::default()
        };
        let rates = [Rate::Three, Rate::ThreeAndHalf, Rate::Two, Rate::TwoAndHalf];
        let plan = Plan::indexed(&rates).unwrap();
        let mut bytes = plan.prefix(Format::V2, id);
        assert_eq!(&bytes[HEADER..], &[6, 7, 4, 5]);
        // Pack a four-row group per projection, repeating it to full geometry.
        for rate in rates {
            let values = |n| {
                (0..n)
                    .map(|i| ((i * 31 % 79) as f32 - 39.) / 1024.)
                    .collect::<Vec<_>>()
            };
            let pair = pack_matrix(
                Format::V2,
                rate,
                &mut values(2 * N_EMBD),
                N_EMBD,
                Some(&mut values(2 * N_EMBD)),
            )
            .unwrap();
            let down =
                pack_matrix(Format::V2, rate, &mut values(4 * FF_EXP), FF_EXP, None).unwrap();
            bytes.extend(pair.repeat(FF_EXP / 2));
            bytes.extend(down.repeat(N_EMBD / 4));
        }
        bytes.extend_from_slice(blake3::hash(&bytes).as_bytes());
        assert_eq!(
            bytes.len(),
            budget(&mut rates.clone(), vec![], None).unwrap()
        );
        for pos in [HEADER, HEADER + 4 + 10, bytes.len() - 1] {
            bytes[pos] ^= 1;
            assert!(validate(&bytes, id, 4).is_err());
            bytes[pos] ^= 1;
        }
        assert!(validate(&bytes, id, usize::MAX).is_err());
        let (rate, offset) = plan.index(1);
        assert_eq!(rate, Rate::ThreeAndHalf);
        let mut fixed = Plan::parse("3.5").unwrap().prefix(Format::V2, id);
        fixed.extend_from_slice(&bytes[HEADER + offset..HEADER + plan.index(2).1]);
        fixed.extend_from_slice(blake3::hash(&fixed).as_bytes());
        assert_eq!(fixed.len(), OVERHEAD + 1_425_408);
        assert!(validate(&fixed, id, 1).is_ok());
        fixed[8] = 1;
        assert!(validate(&fixed, id, 1).is_err());
        std::fs::write(side.model.with_extension("oxstq"), bytes).unwrap();
        side.resolve(None, 2, 4).unwrap();
        side.enable(true);
        check_wide(&side, Format::V2, 4);
    }

    fn check_wide(side: &Sidecar, format: Format, count: usize) {
        let third = if count >= 3 { 2 } else { -1 };
        let fourth = if count == 4 { 3 } else { -1 };
        use crate::stq::tests::ALLOCS;
        let x: Vec<f32> = (0..MAX_BATCH * N_EMBD)
            .map(|i| ((i * 37 % 257) as f32 - 128.) / 128.)
            .collect();
        let ids: Vec<i32> = (0..MAX_BATCH)
            .flat_map(|i| {
                if i % 2 == 0 {
                    [1, 0, third, fourth, -1, -1, -1, -1]
                } else {
                    [-1, 0, third, 1, fourth, -1, -1, -1]
                }
            })
            .collect();
        const STRIDE: usize = TOP_K * N_EMBD;
        let run = |start: usize, n: usize, nth: i32, dst: &mut [f32]| {
            assert!(start + n <= MAX_BATCH && dst.len() >= n * STRIDE);
            PASSES.set(0);
            for ith in 0..nth {
                let call = FgExpertCall {
                    kind: FG_EXP_BATCH,
                    il: 0,
                    ith,
                    nth,
                    n_tokens: n as i32,
                    ids: ids[start * TOP_K..].as_ptr(),
                    ids_nb1: TOP_K * 4,
                    src: x[start * N_EMBD..].as_ptr(),
                    src_nb1: N_EMBD * 4,
                    src_nb2: N_EMBD * 4,
                    dst: dst.as_mut_ptr(),
                    dst_nb1: N_EMBD * 4,
                    dst_nb2: STRIDE * 4,
                    router: std::ptr::null(),
                };
                let before = ALLOCS.get();
                // SAFETY: each input has eight IDs and eight disjoint, complete output rows.
                assert!(unsafe { side.dispatch(&call) });
                assert_eq!(ALLOCS.get(), before);
            }
            PASSES.get()
        };
        let mut expected = vec![f32::NAN; MAX_BATCH * STRIDE];
        for (i, row) in expected.as_chunks_mut::<STRIDE>().0.iter_mut().enumerate() {
            assert_eq!(run(i, 1, 1, row), count);
        }
        assert!(expected.iter().all(|v| v.is_finite()));
        assert!(expected.iter().any(|v| *v != 0.));
        for n in [1, 4, 15, 16, 24, 25, 64] {
            let mut actual = vec![f32::NAN; n * STRIDE];
            let passes = run(0, n, 2, &mut actual);
            assert_eq!(passes, count);
            assert!(actual
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            println!(
                "{format:?} B={n}: {} single passes, {passes} grouped",
                count * n
            );
        }
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn k_sources_match_ggml() {
        use kernels_sys::QType::*;
        for (ty, q, n) in [(12, Q4K, 144), (13, Q5K, 176), (14, Q6K, 210)] {
            let mut b: Vec<u8> = (0..n).map(|i| (i * 79) as u8).collect();
            b[..4].copy_from_slice(&[0, 12, 0, 16]);
            b[n - 2..].copy_from_slice(&[0, 15]);
            let mut y = [0.; 256];
            let mut expected = y;
            expand(ty, &b, &mut y).unwrap();
            kernels_sys::dequantize_row(q, &b, &mut expected);
            assert_eq!(y, expected);
        }
    }
}
