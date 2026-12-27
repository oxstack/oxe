//! Text-only FITQ metadata and immutable checkpoint views. Files must remain
//! immutable for the lifetime of the model, including direct I/O readers.
use crate::fitq_admission::ActiveWeights;
use fitq::{
    container_v1::Container,
    container_v2::Folder,
    cpu::Projection,
    descriptor::{ExpertProjDesc, MatrixPlan},
};
use memmap2::Mmap;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    fs::File,
    io::{Error, Read, Result},
    ops::Range,
    path::{Path, PathBuf},
};

pub(crate) fn invalid() -> Error {
    Error::other("invalid or unsupported Qwen4 FITQ checkpoint")
}
fn number(v: &Value) -> Result<usize> {
    v.as_u64()
        .and_then(|v| v.try_into().ok())
        .ok_or_else(invalid)
}
fn text(v: &Value) -> Result<&str> {
    v.as_str().ok_or_else(invalid)
}
fn json(path: &Path) -> Result<Value> {
    let f = File::open(path)?;
    if f.metadata()?.len() > 4 << 20 {
        return Err(invalid());
    }
    Ok(serde_json::from_reader(f)?)
}
fn safetensors(file: &mut File) -> Result<(usize, Value)> {
    let mut size = [0; 8];
    file.read_exact(&mut size)?;
    let size = usize::try_from(u64::from_le_bytes(size)).map_err(|_| invalid())?;
    if size > 32 << 20 || size as u64 + 8 > file.metadata()?.len() {
        return Err(invalid());
    }
    let mut bytes = vec![0; size];
    file.read_exact(&mut bytes)?;
    Ok((size + 8, serde_json::from_slice(&bytes)?))
}
fn bounds(v: &Value, base: usize, size: usize) -> Result<Range<usize>> {
    let a = &v["data_offsets"];
    let start = base.checked_add(number(&a[0])?).ok_or_else(invalid)?;
    let end = base.checked_add(number(&a[1])?).ok_or_else(invalid)?;
    if a.as_array().is_none_or(|a| a.len() != 2) || end > size || end <= start {
        return Err(invalid());
    }
    Ok(start..end)
}
/// Per-expert L2 only. Never part of the network forward calculation.
pub fn reply_prior(path: &Path) -> Result<Vec<f64>> {
    let mut file = File::open(path)?;
    let (base, h) = safetensors(&mut file)?;
    let mut matches = h
        .as_object()
        .ok_or_else(invalid)?
        .values()
        .filter(|v| v["dtype"] == "F32" && v["shape"] == serde_json::json!([40, 256, 512]));
    let len = usize::try_from(file.metadata()?.len()).map_err(|_| invalid())?;
    let mut ranges = Vec::with_capacity(40);
    if let Some(v) = matches.next() {
        let range = bounds(v, base, len)?;
        if matches.next().is_some()
            || range.len() != 40 * 256 * 512 * 4
            || h.get("model.layers.0.mlp.experts.reply_ref.down_input_mean")
                .is_some()
        {
            return Err(invalid());
        }
        ranges.push(range);
    } else {
        // Published sidecars interleave F32 means and I32 counts per layer.
        // Only the means enter the cache priority, always in layer order.
        for layer in 0..40 {
            let key = format!("model.layers.{layer}.mlp.experts.reply_ref");
            let means = &h[format!("{key}.down_input_mean")];
            let rows = &h[format!("{key}.rows")];
            let range = bounds(means, base, len)?;
            if means["dtype"] != "F32"
                || means["shape"] != serde_json::json!([256, 512])
                || range.len() != 256 * 512 * 4
                || rows["dtype"] != "I32"
                || rows["shape"] != serde_json::json!([256])
                || bounds(rows, base, len)?.len() != 256 * 4
            {
                return Err(invalid());
            }
            ranges.push(range);
        }
    }
    use std::io::{Seek, SeekFrom};
    let mut buf = [0; 2048];
    let mut norms = Vec::with_capacity(40 * 256);
    for range in ranges {
        file.seek(SeekFrom::Start(range.start as u64))?;
        for _ in 0..range.len() / buf.len() {
            file.read_exact(&mut buf)?;
            let mut norm = 0.;
            for x in buf.as_chunks::<4>().0 {
                let x = f64::from(f32::from_le_bytes(*x));
                norm += x * x
            }
            if !norm.is_finite() {
                return Err(invalid());
            }
            norms.push(norm.sqrt())
        }
    }
    Ok(norms)
}
enum Source {
    V1(Container),
    V2(Folder),
}
pub struct FitqModel {
    source: Source,
    dir: PathBuf,
    frozen: Option<(PathBuf, u64)>,
    external: bool,
    preverified: bool,
    pub(crate) config: Value,
}
fn skip(name: &str, r: &Value, external: bool) -> bool {
    name.starts_with("model.visual.")
        || r["role"] == "vision"
        || external && (r["layer"] == 40 || name.starts_with("mtp.") || name.starts_with("L40."))
}
impl FitqModel {
    /// FITQ 2 opens manifest only. The frozen v1 API checks all payloads on open.
    pub fn open(path: &Path, external: bool) -> Result<Self> {
        Self::open_inner(path, external, false)
    }
    /// Only for immutable FITQ2 folders whose payloads have already been verified.
    pub fn open_preverified(path: &Path, skip_mtp: bool) -> Result<Self> {
        if !path.is_dir() {
            return Err(invalid());
        }
        Self::open_inner(path, skip_mtp, true)
    }
    fn open_inner(path: &Path, external: bool, fast: bool) -> Result<Self> {
        let mut frozen = None;
        let (dir, source) = if path.is_dir() {
            let folder = if fast {
                // Expert streams interleave scales with hundreds of KiB of
                // weights. Eager scale checks would fault every expert on SSD.
                // Resolve those ranges without touching payloads in load().
                let groups = ["core"];
                Folder::open_with_options(
                    path,
                    fitq::container_v2::OpenOptions {
                        groups: Some(&groups),
                        preverified: true,
                    },
                )?
            } else {
                Folder::open(path)?
            };
            if folder.a8_block_size() != Some(128) {
                return Err(invalid());
            }
            (path.to_owned(), Source::V2(folder))
        } else {
            // Container::open validates the entire frozen file. Refuse mixed
            // files before that call, rather than paging an excluded payload.
            let mut file = File::open(path)?;
            let mut prefix = [0; 16];
            file.read_exact(&mut prefix)?;
            let len = u64::from_le_bytes(prefix[8..].try_into().unwrap());
            if &prefix[..8] != b"FITQ\x01\0\0\0"
                || len > 64 << 20
                || len + 16 > file.metadata()?.len()
            {
                return Err(invalid());
            }
            let header: Value = serde_json::from_reader(file.take(len))?;
            for (name, r) in header["tensors"].as_object().ok_or_else(invalid)? {
                if skip(name, r, external)
                    || matches!(r["kind"].as_str(), Some("packedrow" | "int8row"))
                    || ["rot_in", "rot_out"]
                        .iter()
                        .any(|key| r.get(key).is_some_and(|v| v != 1 && v != 128))
                {
                    return Err(invalid());
                }
            }
            drop(header);
            frozen = Some((path.to_owned(), len + 16));
            (
                path.parent()
                    .filter(|p| !p.as_os_str().is_empty())
                    .unwrap_or(Path::new("."))
                    .to_owned(),
                Source::V1(Container::open(path)?),
            )
        };
        let config = json(&dir.join("config.json"))?;
        let c = &config["text_config"];
        if config["model_type"] != "qwen4_moe" || !c.is_object() {
            return Err(invalid());
        }
        Ok(Self {
            dir,
            frozen,
            source,
            config,
            external,
            preverified: fast,
        })
    }
    /// Attach only after checking the external descriptor against the signed target identity.
    pub fn with_dflash2(path: &Path, descriptor: &Value) -> Result<Self> {
        let model = Self::open(path, true)?;
        crate::fitq_draft::validate_dflash2(&model, descriptor)?;
        Ok(model)
    }
    /// Optional sidecar. It never modifies the weights or the graph.
    pub fn reply_prior(&self) -> Result<Option<Vec<f64>>> {
        let mut path = None;
        for entry in std::fs::read_dir(&self.dir)? {
            let entry = entry?;
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if name.starts_with("reply-ref-") && name.ends_with(".safetensors") {
                if path.is_some() || !entry.file_type()?.is_file() {
                    return Err(invalid());
                }
                path = Some(entry.path());
            }
        }
        path.as_deref().map(reply_prior).transpose()
    }
    pub fn config(&self) -> &Value {
        &self.config
    }
    pub fn manifest(&self) -> &Value {
        match &self.source {
            Source::V1(c) => c.header(),
            Source::V2(f) => f.manifest(),
        }
    }
    pub fn plan(&self, name: &str) -> Option<MatrixPlan> {
        match &self.source {
            Source::V1(c) => c.plan(name),
            Source::V2(f) => f.plan(name),
        }
    }
    pub fn active_weights(&self) -> Result<ActiveWeights> {
        let mut w = ActiveWeights::default();
        for (name, r) in self.manifest()["tensors"].as_object().ok_or_else(invalid)? {
            if skip(name, r, self.external) || r["role"] == "table" {
                continue;
            }
            let mut add = |v: usize| -> Result<()> {
                w.fixed = w.fixed.checked_add(v as u64).ok_or_else(invalid)?;
                Ok(())
            };
            if let Some(p) = self.plan(name) {
                let bytes = p.bytes()?;
                if (r["role"] == "expert" || r["role"] == "experts")
                    && r["layer"] != 40
                    && !name.starts_with("mtp.")
                {
                    w.experts = w.experts.checked_add(bytes as u64).ok_or_else(invalid)?
                } else {
                    add(bytes)?
                }
                add(p
                    .n
                    .checked_mul(if matches!(self.source, Source::V1(_)) {
                        2
                    } else {
                        4
                    })
                    .ok_or_else(invalid)?)?;
                if r["rot_out"] != 1 {
                    add(p.n.div_ceil(32) * 4)?
                }
            } else {
                add(exact_size(r)?)?
            }
        }
        Ok(w)
    }
    /// Resolve absolute part offsets without hashing unrelated vision or PLE data.
    /// Active records are authenticated individually against the signed manifest.
    pub fn load(&self) -> Result<Views<'_>> {
        let mut views = Views {
            model: self,
            maps: BTreeMap::new(),
            parts: BTreeMap::new(),
            tables: Vec::new(),
            fp8: None,
        };
        let Source::V2(folder) = &self.source else {
            let (path, base) = self.frozen.as_ref().ok_or_else(invalid)?;
            for (name, r) in self.manifest()["tensors"].as_object().ok_or_else(invalid)? {
                if r["role"] != "table" {
                    continue;
                }
                let index = views.table_index(name, r)?;
                let offset = base
                    .checked_add(r["parts"]["data"][0].as_u64().ok_or_else(invalid)?)
                    .ok_or_else(invalid)?;
                views
                    .tables
                    .push((index, path.clone(), offset, number(&r["shape"][0])? as u64));
            }
            views.check_tables()?;
            return Ok(views);
        };
        let root = folder.manifest();
        let mut grouped: BTreeMap<usize, Vec<_>> = BTreeMap::new();
        for (name, r) in root["tensors"].as_object().ok_or_else(invalid)? {
            if !skip(name, r, self.external) {
                if r["role"] == "table" {
                    views.table_index(name, r)?;
                } else if folder.mapped(number(&r["shard"])?).is_some() {
                    continue;
                }
                grouped
                    .entry(number(&r["shard"])?)
                    .or_default()
                    .push((name, r));
            }
        }
        for (i, records) in grouped {
            let sh = &root["meta"]["shards"][i];
            let path = self.dir.join(text(&sh["file"])?);
            if path.symlink_metadata()?.is_symlink() {
                return Err(invalid());
            }
            let mut file = File::open(&path)?;
            let size = number(&sh["bytes"])?;
            if !file.metadata()?.is_file() || file.metadata()?.len() != size as u64 {
                return Err(invalid());
            }
            let (base, h) = safetensors(&mut file)?;
            if base != number(&sh["data_offset"])?
                || h["__metadata__"]["manifest"] != "fitq_manifest.json"
                || h["__metadata__"]["format"] != "fitq"
                || h["__metadata__"]["tile_order"] != "input_major"
                || h["__metadata__"]["version"] != root["meta"]["snapshot"]
            {
                return Err(invalid());
            }
            if records.iter().any(|(_, r)| r["role"] != "table") {
                // SAFETY: immutable checkpoint, read-only mapping. No populate or WILLNEED.
                let map = unsafe { Mmap::map(&file)? };
                #[cfg(target_os = "linux")]
                {
                    if sh["group"] != "experts" && sh["group"] != "expert" {
                        map.advise(memmap2::Advice::Random)?;
                    }
                }
                views.maps.insert(i, map);
            }
            // Validate the entire directory before touching any payload. An
            // overlapping text range must not alias a skipped vision tensor.
            let mut ranges = Vec::new();
            for (key, value) in h.as_object().ok_or_else(invalid)? {
                if key != "__metadata__" {
                    ranges.push(bounds(value, base, size)?);
                }
            }
            ranges.sort_by_key(|r| r.start);
            let mut cursor = base;
            for range in ranges {
                if range.start != cursor {
                    return Err(invalid());
                }
                cursor = range.end;
            }
            if cursor != size {
                return Err(invalid());
            }
            for (name, r) in records {
                let mut digest = Sha256::new();
                let mut parts = BTreeMap::new();
                for (key, st) in r["parts"]
                    .as_object()
                    .ok_or_else(invalid)?
                    .iter()
                    .collect::<BTreeMap<_, _>>()
                {
                    let v = &h[text(st)?];
                    let range = bounds(v, base, size)?;

                    let (dtype, dims, len) = match (key.as_str(), folder.plan(name)) {
                        ("data", None) => (text(&r["dtype"])?, r["shape"].clone(), exact_size(r)?),
                        ("bits", None) => (
                            "U32",
                            serde_json::json!([number(&r["n"])?.div_ceil(32)]),
                            exact_size(r)?,
                        ),
                        ("s_row", Some(p)) => (
                            "F32",
                            serde_json::json!([p.n]),
                            p.n.checked_mul(4).ok_or_else(invalid)?,
                        ),
                        ("out_signs", Some(p)) => (
                            "U32",
                            serde_json::json!([p.n.div_ceil(32)]),
                            p.n.div_ceil(32) * 4,
                        ),
                        ("streams", Some(p)) => (
                            "U32",
                            serde_json::json!([p.k / 16, p.n / 16, p.code.spec().tile_bytes / 4]),
                            p.bytes()?,
                        ),
                        ("u8", Some(p)) => ("U8", r["shape"].clone(), p.bytes()?),
                        _ => return Err(invalid()),
                    };
                    if v["dtype"] != dtype
                        || v["shape"] != dims
                        || range.len() != len
                        || len >= 256 && range.start % 256 != 0
                    {
                        return Err(invalid());
                    }
                    if r["role"] == "table" {
                        let index = views.table_index(name, r)?;
                        views.tables.push((
                            index,
                            path.clone(),
                            range.start as u64,
                            number(&r["shape"][0])? as u64,
                        ));
                        continue;
                    }
                    let data = &views.maps[&i][range.clone()];
                    if !self.preverified {
                        digest.update(data);
                    }
                    if !self.preverified
                        && key == "s_row"
                        && !data.as_chunks::<4>().0.iter().all(|b| {
                            let f = f32::from_le_bytes(*b);
                            f.is_normal() && f > 0.
                        })
                    {
                        return Err(invalid());
                    }
                    parts.insert(key.as_str(), range);
                }
                if r["role"] != "table" {
                    if !self.preverified
                        && format!("{:x}", digest.finalize()) != root["meta"]["tensor_sha256"][name]
                    {
                        return Err(invalid());
                    }
                    views.parts.insert(name.as_str(), (i, parts));
                }
            }
        }
        views.check_tables()?;
        Ok(views)
    }
}
impl Views<'_> {
    fn table_index(&mut self, name: &str, r: &Value) -> Result<usize> {
        let fp8 = r["dtype"] == "F8_E4M3";
        if r["kind"] != "exact"
            || (!fp8 && r["dtype"] != "BF16")
            || self.fp8.replace(fp8).is_some_and(|v| v != fp8)
            || r["shape"] != serde_json::json!([number(&r["shape"][0])?, 128])
        {
            return Err(Error::other("FITQ PLE requires F8_E4M3 or BF16 [rows,128]"));
        }
        name.rsplit_once("shard_")
            .and_then(|(_, s)| s.strip_suffix(".weight"))
            .and_then(|s| s.parse::<usize>().ok())
            .ok_or_else(invalid)
    }
}
fn exact_size(r: &Value) -> Result<usize> {
    if r["kind"] == "signs" {
        return Ok(number(&r["n"])?.div_ceil(32) * 4);
    }
    let width: usize = match text(&r["dtype"])? {
        "F8_E4M3" => 1,
        "BF16" | "F16" => 2,
        "F32" | "I32" => 4,
        "I64" => 8,
        _ => return Err(invalid()),
    };
    r["shape"]
        .as_array()
        .ok_or_else(invalid)?
        .iter()
        .try_fold(width, |n, v| n.checked_mul(number(v)?).ok_or_else(invalid))
}
type Parts<'a> = BTreeMap<&'a str, (usize, BTreeMap<&'a str, Range<usize>>)>;
pub struct Views<'a> {
    pub(crate) model: &'a FitqModel,
    maps: BTreeMap<usize, Mmap>,
    parts: Parts<'a>,
    pub(crate) fp8: Option<bool>,
    tables: Vec<(usize, PathBuf, u64, u64)>,
}
impl Views<'_> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) fn metal_mapping(&self, i: usize) -> Option<&[u8]> {
        let Source::V2(f) = &self.model.source else {
            return None;
        };
        if let Some(sh) = f.mapped(i) {
            return Some(sh.mapped_bytes());
        }
        self.maps.get(&i).map(|m| &m[..])
    }
    // Reclaim the file-backed source after interleaving BF16 panels.
    #[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "macos")))]
    pub(crate) fn release_pages(&self, name: &str) -> Result<()> {
        if matches!(self.model.source, Source::V2(_)) {
            let data = self.part(name, "data")?;
            // SAFETY: sysconf has no pointer arguments.
            let page = usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) })
                .map_err(|_| invalid())?;
            if page == 0 {
                return Err(invalid());
            }
            let skip = (page - data.as_ptr().addr() % page) % page;
            let len = data.len().saturating_sub(skip) / page * page;
            // SAFETY: V2 parts are immutable read-only file mappings. Only
            // full pages in this slice are discarded. Refaults see identical bytes.
            if len > 0
                && unsafe {
                    libc::madvise(
                        data[skip..].as_ptr().cast_mut().cast(),
                        len,
                        libc::MADV_DONTNEED,
                    )
                } != 0
            {
                return Err(std::io::Error::last_os_error());
            }
        }
        Ok(())
    }
    fn check_tables(&mut self) -> Result<()> {
        self.tables.sort_by_key(|t| t.0);
        if self.tables.len() > 128 || self.tables.iter().enumerate().any(|(i, t)| i != t.0) {
            return Err(invalid());
        }
        Ok(())
    }
    #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
    pub(crate) fn shard_count(&self) -> Result<usize> {
        if self.model.frozen.is_some() {
            Ok(1)
        } else {
            self.model.manifest()["meta"]["shards"]
                .as_array()
                .map(Vec::len)
                .ok_or_else(invalid)
        }
    }
    pub fn part(&self, name: &str, key: &str) -> Result<&[u8]> {
        if skip(
            name,
            &self.model.manifest()["tensors"][name],
            self.model.external,
        ) {
            return Err(invalid());
        }
        match &self.model.source {
            Source::V1(c) => c.part(name, key).ok_or_else(invalid),
            Source::V2(f) => {
                if let Some(sh) = f.shard_for(name).and_then(|i| f.mapped(i)) {
                    return sh.part(name, key).ok_or_else(invalid);
                }
                let (i, m) = self.parts.get(name).ok_or_else(invalid)?;
                Ok(&self.maps[i][m.get(key).ok_or_else(invalid)?.clone()])
            }
        }
    }
    #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
    pub fn ple(&self, budget: usize) -> Result<crate::fitq_ple::FitqPle> {
        crate::fitq_ple::FitqPle::open_rows(
            &self
                .tables
                .iter()
                .map(|(_, p, b, n)| (p.as_path(), *b, *n))
                .collect::<Vec<_>>(),
            budget,
            self.fp8.ok_or_else(invalid)?,
        )
    }
    pub fn descriptor(&self, name: &str) -> Result<ExpertProjDesc> {
        let r = &self.model.manifest()["tensors"][name];
        if skip(name, r, self.model.external) {
            return Err(invalid());
        }
        if let Source::V1(c) = &self.model.source {
            return c.descriptor(name);
        }
        if let Source::V2(f) = &self.model.source {
            if let Some(sh) = f.shard_for(name).and_then(|i| f.mapped(i)) {
                return sh.descriptor(name).copied().ok_or_else(invalid);
            }
        }
        let p = self.model.plan(name).ok_or_else(invalid)?;
        let (i, m) = self.parts.get(name).ok_or_else(invalid)?;
        let offset = |key: &str| m.get(key).map(|r| r.start as u64).ok_or_else(invalid);
        Ok(ExpertProjDesc {
            weights: offset(if r["kind"] == "plain8" {
                "u8"
            } else {
                "streams"
            })?,
            scales: offset("s_row")?,
            out_signs: if r["rot_out"] == 1 {
                0
            } else {
                offset("out_signs")?
            },
            n: p.n as u64,
            k: p.k as u64,
            code: p.code,
            order: p.order,
            unit: p.unit,
            rot_in: number(&r["rot_in"])?.try_into().map_err(|_| invalid())?,
            rot_out: number(&r["rot_out"])?.try_into().map_err(|_| invalid())?,
            shard: (*i).try_into().map_err(|_| invalid())?,
        })
    }
    pub fn matrix(&self, name: &str) -> Result<Matrix<'_>> {
        let desc = self.descriptor(name)?;
        let plan = self.model.plan(name).ok_or_else(invalid)?;
        if !matches!(desc.rot_in, 1 | 128)
            || !matches!(desc.rot_out, 1 | 128)
            || plan.k % 128 != 0
            || plan.k > 8192
            || plan.n > 248320
        {
            return Err(invalid());
        }
        let r = &self.model.manifest()["tensors"][name];
        let signs = if desc.rot_in == 1 {
            &[][..]
        } else {
            self.part(text(&r["sign_in"])?, "bits")?
        };
        let raw = self.part(name, "s_row")?;
        let scales = match self.model.source {
            Source::V1(_) => std::borrow::Cow::Owned(
                raw.as_chunks::<2>()
                    .0
                    .iter()
                    .map(|b| half::f16::from_le_bytes(*b).to_f32())
                    .collect(),
            ),
            Source::V2(_) if cfg!(target_endian = "little") => {
                std::borrow::Cow::Borrowed(bytemuck::try_cast_slice(raw).map_err(|_| invalid())?)
            }
            Source::V2(_) => return Err(invalid()),
        };
        Ok(Matrix {
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            metal: None,
            checked: Default::default(),
            desc,
            plan,
            scales,
            signs,
            weights: self.part(
                name,
                if r["kind"] == "plain8" {
                    "u8"
                } else {
                    "streams"
                },
            )?,
            out_signs: if desc.rot_out == 1 {
                None
            } else {
                Some(self.part(name, "out_signs")?)
            },
        })
    }
    #[cfg(any(target_os = "linux", all(target_os = "macos", target_arch = "aarch64")))]
    pub(crate) fn path(&self, shard: u32) -> Result<PathBuf> {
        if let Some((p, _)) = &self.model.frozen {
            return Ok(p.clone());
        }
        Ok(self.model.dir.join(text(
            &self.model.manifest()["meta"]["shards"][shard as usize]["file"],
        )?))
    }
}
pub struct Matrix<'a> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(crate) metal: Option<std::sync::Arc<std::sync::Mutex<fitq::metal::Shard<'a>>>>,
    pub(crate) checked: std::sync::OnceLock<Option<fitq::cpu::ValidatedScales<'a>>>,
    pub(crate) desc: ExpertProjDesc,
    pub(crate) plan: MatrixPlan,
    pub(crate) scales: std::borrow::Cow<'a, [f32]>,
    pub(crate) signs: &'a [u8],
    pub(crate) weights: &'a [u8],
    pub(crate) out_signs: Option<&'a [u8]>,
}
impl Matrix<'_> {
    pub(crate) fn on_metal(&self) -> bool {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            self.metal.is_some()
        }
        #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
        {
            false
        }
    }

    pub(crate) fn checked(&self) -> Result<Option<&fitq::cpu::ValidatedScales<'_>>> {
        if self.plan.order != fitq::descriptor::TileOrder::InputMajor {
            return Ok(None);
        }
        let std::borrow::Cow::Borrowed(scales) = self.scales else {
            return Err(invalid());
        };
        // A split projection can reach its first touch concurrently.
        // Cache rejection too, so no worker can use invalid scales.
        self.checked
            .get_or_init(|| fitq::cpu::ValidatedScales::positive(scales).ok())
            .as_ref()
            .map(Some)
            .ok_or_else(invalid)
    }

    pub fn projection(&self) -> Projection<'_> {
        Projection {
            plan: self.plan,
            weights: self.weights,
            scales: self
                .checked
                .get()
                .and_then(Option::as_ref)
                .map_or(self.scales.as_ref(), |v| v.values()),
            out_signs: self.out_signs,
        }
    }
}

#[test]
fn resident_rco_views_and_admission() -> std::io::Result<()> {
    check_resident_rco(3.5)?;
    check_resident_rco(3.49)
}

#[cfg(test)]
fn check_resident_rco(bpw: f64) -> std::io::Result<()> {
    use crate::fitq_admission::{FitqAdmissionEstimate, FitqExpertResidency};
    use fitq::{code::CodeId, pack::Writer, rco::Budget};
    let tmp = tempfile::tempdir()?;
    let out = tmp.path().join("pack");
    std::fs::write(
        tmp.path().join("config.json"),
        br#"{"model_type":"qwen4_moe","text_config":{}}"#,
    )?;
    let mut writer = Writer::new(&out)?;
    writer.checkpoint(&tmp.path().join("model.safetensors"), None)?;
    let budget = Budget::Resident(bpw);
    let names = [
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.up_proj.weight",
        "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
        "lm_head.weight",
    ];
    writer.start_budget(budget)?;
    for pass in 0..2 {
        for (i, name) in names.iter().enumerate() {
            writer.tensor_rows(name, 128, 128, None, |r, x| {
                for (j, v) in x.iter_mut().enumerate() {
                    *v = (((r * 199 + j * 103 + r * j) % 251) as f32 - 125.)
                        * [0.0001, 0.001, 0.01, 0.002, 0.002, 0.002][i];
                }
                Ok(())
            })?;
        }
        if pass == 0 {
            writer.solve_rco(budget)?;
        }
    }
    writer.finish()?;
    let model = FitqModel::open(&out, false)?;
    let views = model.load()?;
    let audit = &model.manifest()["meta"]["rco"];
    let active = model.active_weights()?;
    let admission =
        FitqAdmissionEstimate::new(active, FitqExpertResidency::Resident, 2048, 1 << 20, true)?;
    assert_eq!(audit["payload_bytes"], admission.resident);
    let metadata = 3 * (128 * 4 + 16) + 16;
    let expert_bytes = active.experts + metadata;
    assert_eq!(audit["budgeted_bytes"], expert_bytes);
    assert!(expert_bytes <= audit["limit_bytes"].as_u64().unwrap());
    // The 3.5 preset guarantees Fq3p5, plus scales and signs. An
    // explicit rate still caps the entire routed payload.
    let limit = if bpw == 3.5 {
        3 * 128 * 128 * 7 / 16 + metadata
    } else {
        3 * 128 * 128 * 349 / 800
    };
    assert_eq!(audit["limit_bytes"], limit);
    for name in names {
        assert_eq!(audit["tensors"][name]["output_rotation"], true);
        assert_eq!(views.descriptor(name)?.rot_out, 128);
    }
    for name in &names[3..] {
        assert_eq!(views.matrix(name)?.plan.code, CodeId::Fq6);
    }
    let row = [
        views.matrix(names[0])?,
        views.matrix(names[1])?,
        views.matrix(names[2])?,
    ];
    if bpw == 3.5 {
        assert!(row.iter().all(|m| m.plan.code == CodeId::Fq3p5));
    } else {
        assert!(row[0].plan.code.spec().tile_bytes < row[2].plan.code.spec().tile_bytes);
    }
    #[cfg(feature = "npu-prefill")]
    crate::fitq_npu_prefill::expert(&row, &[0; 128 * 64], &[1.; 64])?;
    Ok(())
}
