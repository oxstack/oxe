// SPDX-License-Identifier: MIT
//! Manifest-only or explicit group-selective open of immutable checkpoints.
use crate::{check, descriptor::MatrixPlan, invalid, validate::*, Result};
use memmap2::Mmap;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
    path::{Path, PathBuf},
};
struct Record {
    shard: usize,
    layout: Layout,
}
/// Policy for eager mapping. Defaults to all groups with full integrity checks.
#[derive(Clone, Copy, Default)]
pub struct OpenOptions<'a> {
    /// Exact manifest group names. `None` selects every shard.
    pub groups: Option<&'a [&'a str]>,
    /// Only for immutable files already verified externally. Skips both shard
    /// and tensor body hashes, not manifest, layout or payload validation.
    pub preverified: bool,
}

pub struct Folder {
    mapped: BTreeMap<usize, Shard>,
    dir: PathBuf,
    root: Value,
    records: BTreeMap<String, Record>,
    a8: Option<usize>,
}
pub struct Shard {
    descriptors: BTreeMap<String, crate::descriptor::ExpertProjDesc>,
    a8: Option<usize>,
    map: Mmap,
    parts: BTreeMap<String, BTreeMap<String, Range<usize>>>,
}
impl Shard {
    /// Backing bytes for page-aligned device views of validated parts.
    #[cfg(target_os = "macos")]
    pub fn mapped_bytes(&self) -> &[u8] {
        &self.map
    }

    pub fn part(&self, name: &str, key: &str) -> Option<&[u8]> {
        self.map.get(self.parts.get(name)?.get(key)?.clone())
    }
}
fn optional(path: &Path) -> Result<Option<Value>> {
    match map(path) {
        Ok(data) => parse(&data).map(Some),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(e) => Err(e),
    }
}
impl Folder {
    pub fn open(dir: impl AsRef<Path>) -> Result<Self> {
        let dir = dir.as_ref().to_owned();
        let root = header(&map(&dir.join("fitq_manifest.json"))?, true)?;
        let meta = &root["meta"];
        check(matches!(string(&meta["snapshot"])?, "2.0" | "2.0-dev"))?;
        let a8 = match meta.get("a8_block_size") {
            None => Some(128),
            Some(Value::Null) => None,
            Some(v) => {
                check(num(v)? == 128)?;
                Some(128)
            }
        };
        if let Some(features) = meta.get("required_features") {
            check(features.as_array().is_some_and(|a| a.is_empty()))?;
        }
        let shards = meta["shards"].as_array().ok_or_else(invalid)?;
        let mut files = BTreeSet::new();
        for sh in shards {
            let file = string(&sh["file"])?;
            filename(file)?;
            check(file.ends_with(".safetensors") && files.insert(file))?;
            hash(&sh["sha256"])?;
            let size = num(&sh["bytes"])?;
            let off = num(&sh["data_offset"])?;
            check(off >= 8 && off < size && off.is_multiple_of(256) && size.is_multiple_of(16384))?;
        }
        let mut records = BTreeMap::new();
        let mut weights = BTreeMap::new();
        let mut total = 0usize;
        for (name, r) in obj(&root["tensors"])? {
            let layout = layout(&root, r, true)?;
            let shard = num(&r["shard"])?;
            let sh = shards.get(shard).ok_or_else(invalid)?;
            for (key, (dt, dims)) in &layout.parts {
                let st = string(&r["parts"][key])?;
                check(
                    !st.starts_with("__fitq_")
                        && st != "__metadata__"
                        && weights.insert(st, string(&sh["file"])?).is_none(),
                )?;
                total = total.checked_add(bytes(dt, dims)?).ok_or_else(invalid)?;
            }
            records.insert(name.to_owned(), Record { layout, shard });
        }
        if let Some(index) = optional(&dir.join("model.safetensors.index.json"))? {
            let m = obj(&index["weight_map"])?;
            check(
                m.len() == weights.len()
                    && weights
                        .iter()
                        .all(|(key, file)| m.get(*key).and_then(Value::as_str) == Some(*file)),
            )?;
            if let Some(size) = index["metadata"].get("total_size") {
                check(num(size)? == total)?;
            }
        }
        if let Some(side) = optional(&dir.join("cuteafd.json"))? {
            obj(&side)?;
            let config = side.get("quantization_config").unwrap_or(&side);
            obj(config)?;
            for (key, expected) in [
                ("weights_sha256", &meta["weights_sha256"]),
                ("tile_order", &root["tile_order"]),
                ("signature", &meta["signature"]),
                ("shards", &meta["shards"]),
                ("tensors", &root["tensors"]),
            ] {
                if let Some(v) = config.get(key) {
                    check(v == expected)?;
                }
            }
            if let Some(v) = config.get("a8_block_size") {
                check(match a8 {
                    Some(n) => num(v)? == n,
                    None => v.is_null(),
                })?;
            }
            if let Some(v) = config.get("version") {
                check(v == &meta["snapshot"] || v == &root["version"])?;
            }
            if let Some(v) = config.get("manifest") {
                check(v == "fitq_manifest.json")?;
            }
            if let Some(v) = config.get("quant_method") {
                check(v == "fitq")?;
            }
        }
        Ok(Self {
            mapped: BTreeMap::new(),
            dir,
            root,
            records,
            a8,
        })
    }
    /// Validate the manifest and all file sizes, mapping only selected groups.
    /// Skipped shards are stat-only: their headers and payloads are not read
    /// or validated until an explicit `load`. Keep all files immutable.
    pub fn open_with_options(dir: impl AsRef<Path>, opts: OpenOptions<'_>) -> Result<Self> {
        let mut folder = Self::open(dir)?;
        let shards = folder.root["meta"]["shards"]
            .as_array()
            .ok_or_else(invalid)?;
        for (index, sh) in shards.iter().enumerate() {
            let path = folder.dir.join(string(&sh["file"])?);
            let info = path.symlink_metadata()?;
            check(info.is_file() && info.len() == num(&sh["bytes"])? as u64)?;
            if let Some(groups) = opts.groups {
                if !groups.contains(&string(&sh["group"])?) {
                    continue;
                }
            }
            let shard = folder.load_inner(index, !opts.preverified)?;
            folder.mapped.insert(index, shard);
        }
        Ok(folder)
    }
    /// Borrow an eagerly mapped shard without further I/O.
    pub fn mapped(&self, index: usize) -> Option<&Shard> {
        self.mapped.get(&index)
    }
    pub fn manifest(&self) -> &Value {
        &self.root
    }
    pub fn a8_block_size(&self) -> Option<usize> {
        self.a8
    }
    pub fn plan(&self, name: &str) -> Option<MatrixPlan> {
        self.records.get(name)?.layout.plan
    }
    /// Validated payload size, excluding alignment gaps and shared sign tables.
    pub fn tensor_bytes(&self, name: &str) -> Result<usize> {
        self.records
            .get(name)
            .ok_or_else(invalid)?
            .layout
            .parts
            .values()
            .try_fold(0usize, |total, (dt, dims)| {
                total.checked_add(bytes(dt, dims)?).ok_or_else(invalid)
            })
    }
    pub fn shard_for(&self, name: &str) -> Option<usize> {
        Some(self.records.get(name)?.shard)
    }
    /// Validate the selected shard and return borrowed views into its immutable mapping.
    pub fn load(&self, index: usize) -> Result<Shard> {
        self.load_inner(index, true)
    }
    fn load_inner(&self, index: usize, verify: bool) -> Result<Shard> {
        let meta = &self.root["meta"];
        let sh = meta["shards"].get(index).ok_or_else(invalid)?;
        let path = self.dir.join(string(&sh["file"])?);
        let map = map(&path)?;
        check(map.len() == num(&sh["bytes"])?)?;
        // Shard and tensor certificates cover different byte sequences. Overlap
        // them on the same mapping and join before exposing any borrowed views.
        let (parts, descriptors) = std::thread::scope(|scope| -> Result<_> {
            let shard = if verify {
                std::thread::Builder::new()
                    .spawn_scoped(scope, || sha(&map))
                    .ok()
            } else {
                None
            };
            let base = num(&sh["data_offset"])?;
            check(u64::from_le_bytes(map[..8].try_into().unwrap()) == (base - 8) as u64)?;
            let h = parse(&map[8..base])?;
            let info = &h["__metadata__"];
            check(
                info["format"] == "fitq"
                    && info["tile_order"] == "input_major"
                    && info["manifest"] == "fitq_manifest.json"
                    && info["version"] == meta["snapshot"],
            )?;
            let mut ranges = BTreeMap::new();
            let mut offsets = Vec::new();
            for (name, v) in obj(&h)? {
                if name == "__metadata__" {
                    continue;
                }
                let d = shape(&v["shape"])?;
                let dt = string(&v["dtype"])?;
                let o = &v["data_offsets"];
                check(o.as_array().is_some_and(|a| a.len() == 2))?;
                let start = base.checked_add(num(&o[0])?).ok_or_else(invalid)?;
                let end = base.checked_add(num(&o[1])?).ok_or_else(invalid)?;
                check(end <= map.len() && end.checked_sub(start) == Some(bytes(dt, &d)?))?;
                offsets.push((start, end));
                if name.starts_with("__fitq_pad_") || name == "__fitq_shard_pad" {
                    check(dt == "U8" && d.len() == 1 && map[start..end].iter().all(|&b| b == 0))?;
                } else {
                    ranges.insert(name.as_str(), (dt, d, start..end));
                }
            }
            offsets.sort_unstable();
            let mut pos = base;
            for (start, end) in offsets {
                check(pos == start)?;
                pos = end;
            }
            check(pos == map.len())?;
            let mut parts = BTreeMap::new();
            let mut descriptors = BTreeMap::new();
            for (name, rec) in &self.records {
                if rec.shard != index {
                    continue;
                }
                let r = &self.root["tensors"][name];
                let mut digest = Sha256::new();
                let mut local = BTreeMap::new();
                for (key, (dtype, dims)) in &rec.layout.parts {
                    let st = string(&r["parts"][key])?;
                    let (dt, d, range) = ranges.remove(st).ok_or_else(invalid)?;
                    check(dt == dtype && d == *dims)?;
                    if range.len() >= 256
                        || matches!(key.as_str(), "streams" | "u8" | "s_row" | "scale")
                    {
                        check(range.start.is_multiple_of(256))?;
                    }
                    let data = &map[range.clone()];
                    payload(r, key, data, true)?;
                    if verify {
                        digest.update(data);
                    }
                    local.insert(key.clone(), range);
                }
                if verify {
                    check(format!("{:x}", digest.finalize()) == meta["tensor_sha256"][name])?;
                }
                if let Some(plan) = rec.layout.plan {
                    descriptors.insert(
                        name.clone(),
                        crate::descriptor::ExpertProjDesc::from_record(plan, r, index, &local)?,
                    );
                }
                parts.insert(name.clone(), local);
            }
            check(ranges.is_empty() && !parts.is_empty())?;
            if verify {
                let digest = match shard {
                    Some(job) => job.join().map_err(|_| invalid())?,
                    None => sha(&map),
                };
                check(digest == hash(&sh["sha256"])?)?;
            }
            Ok((parts, descriptors))
        })?;
        Ok(Shard {
            map,
            parts,
            descriptors,
            a8: self.a8,
        })
    }
}
impl Shard {
    pub fn descriptor(&self, name: &str) -> Option<&crate::descriptor::ExpertProjDesc> {
        self.descriptors.get(name)
    }
    /// Borrow both weights and FP32 scales; only A8-128 has a native entry point.
    pub fn projection(&self, name: &str) -> Result<crate::cpu::Projection<'_>> {
        check(self.a8 == Some(128) && cfg!(target_endian = "little"))?;
        let desc = self.descriptor(name).ok_or_else(invalid)?;
        let data = self.part(name, "s_row").ok_or_else(invalid)?;
        // SAFETY: all f32 bit patterns are valid. No mutable alias; alignment,
        // element count, byte order and finite normal values are checked.
        let (prefix, scales, suffix) = unsafe { data.align_to::<f32>() };
        check(prefix.is_empty() && suffix.is_empty() && scales.len() as u64 == desc.n)?;
        desc.projection(&self.map, scales)
    }
}
