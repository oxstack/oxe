//! Verified immutable mappings. Direct reads replace only compressed expert
//! payloads: scales, rotations and mixed-shard boundary pages stay budgeted.
use super::*;
use fitq::{
    container_v1::Container,
    container_v2::{Folder, Shard},
    cpu::Projection,
};
use serde_json::Value;
use std::{
    collections::{HashMap, VecDeque},
    fs::File,
    io::{Error, ErrorKind},
};

enum Mapping {
    Frozen(Container),
    Folder(Folder, HashMap<usize, Shard>),
}
pub(super) struct Store {
    map: Mapping,
    files: HashMap<usize, File>,
    pub bytes: u64,
    pub cold: u64,
    pub descriptors: Vec<ExpertProjDesc>,
    names: Vec<String>,
    groups: Vec<usize>,
    signs: Vec<String>,
}
fn direct(path: &Path) -> Result<File> {
    #[cfg(target_os = "linux")]
    {
        use std::os::unix::fs::OpenOptionsExt;
        File::options()
            .read(true)
            .custom_flags(libc::O_DIRECT | libc::O_NOFOLLOW)
            .open(path)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        Err(Error::from(ErrorKind::Unsupported))
    }
}
impl Store {
    pub fn open(path: &Path, mode: NemoFitqResidency) -> Result<Self> {
        #[cfg(target_arch = "aarch64")]
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return Err(invalid());
        }
        if !cfg!(all(target_arch = "aarch64", target_endian = "little")) {
            return Err(invalid());
        }
        let mut files = HashMap::new();
        let mut bytes = 0u64;
        let mut register = |i, p: &Path| -> Result<()> {
            bytes = bytes.checked_add(p.metadata()?.len()).ok_or_else(invalid)?;
            if mode != NemoFitqResidency::Resident {
                files.insert(i, direct(p)?);
            }
            Ok(())
        };
        let map = if path.is_dir() {
            let f = Folder::open(path)?;
            if f.a8_block_size() != Some(128) {
                return Err(invalid());
            }
            let mut shards = HashMap::new();
            let root = f.manifest();
            for (name, r) in root["tensors"].as_object().ok_or_else(invalid)? {
                if r["role"] == "vision"
                    || name.starts_with("vision_")
                    || name.starts_with("vision.")
                {
                    continue;
                }
                let i = f.shard_for(name).ok_or_else(invalid)?;
                if let std::collections::hash_map::Entry::Vacant(entry) = shards.entry(i) {
                    entry.insert(f.load(i)?);
                    register(
                        i,
                        &path.join(
                            root["meta"]["shards"][i]["file"]
                                .as_str()
                                .ok_or_else(invalid)?,
                        ),
                    )?;
                }
            }
            Mapping::Folder(f, shards)
        } else {
            register(0, path)?;
            Mapping::Frozen(Container::open(path)?)
        };
        Ok(Self {
            map,
            files,
            bytes,
            cold: 0,
            descriptors: vec![],
            names: vec![],
            groups: vec![],
            signs: vec![String::new()],
        })
    }
    pub fn root(&self) -> &Value {
        match &self.map {
            Mapping::Frozen(c) => c.header(),
            Mapping::Folder(f, _) => f.manifest(),
        }
    }
    pub fn part(&self, name: &str, key: &str) -> Result<&[u8]> {
        match &self.map {
            Mapping::Frozen(c) => c.part(name, key),
            Mapping::Folder(f, s) => f
                .shard_for(name)
                .and_then(|i| s.get(&i))
                .and_then(|s| s.part(name, key)),
        }
        .ok_or_else(invalid)
    }
    pub fn bind(&mut self, name: String, expert: bool) -> Result<usize> {
        let d = match &self.map {
            Mapping::Frozen(c) => c.descriptor(&name)?,
            Mapping::Folder(f, s) => *f
                .shard_for(&name)
                .and_then(|i| s.get(&i))
                .and_then(|s| s.descriptor(&name))
                .ok_or_else(invalid)?,
        };
        if !matches!(d.rot_in, 1 | 128) || !matches!(d.rot_out, 1 | 128) || !d.k.is_multiple_of(128)
        {
            return Err(invalid());
        }
        let sign = self.root()["tensors"][&name]["sign_in"]
            .as_str()
            .unwrap_or("")
            .to_owned();
        if !sign.is_empty() {
            self.part(&sign, "bits")?;
        }
        let group = self
            .signs
            .iter()
            .position(|s| s == &sign)
            .unwrap_or_else(|| {
                self.signs.push(sign);
                self.signs.len() - 1
            });
        if expert {
            let size = self
                .part(
                    &name,
                    if d.code == fitq::code::CodeId::Plain8 {
                        "u8"
                    } else {
                        "streams"
                    },
                )?
                .len() as u64;
            self.cold +=
                ((d.weights + size) & !4095).saturating_sub(d.weights.next_multiple_of(4096));
        }
        self.names.push(name);
        self.groups.push(group);
        self.descriptors.push(d);
        Ok(self.names.len() - 1)
    }
    pub fn projection<'a>(&'a self, id: usize, scales: &'a mut Row) -> Result<Projection<'a>> {
        let d = self.descriptors[id];
        let name = &self.names[id];
        match &self.map {
            Mapping::Frozen(c) => {
                scales.resize(d.n as usize, 0.);
                c.projection(name, scales)
            }
            Mapping::Folder(_, s) => s[&(d.shard as usize)].projection(name),
        }
    }
    #[cfg(all(test, target_arch = "aarch64", target_os = "linux"))]
    pub fn verify_cold(&self, first: usize, count: usize) -> Result<()> {
        let mut arena = Arena::new(1 << 15);
        for id in first..first + count {
            let mut scratch = vec![];
            let p = self.projection(id, &mut scratch)?;
            let d = self.descriptors[id];
            let file = &self.files[&(d.shard as usize)];
            let data = arena.get(id, file, d.weights, p.weights.len())?;
            assert!(p.weights == data);
            assert!(arena.used <= arena.limit);
        }
        assert_eq!(arena.reads, count as u64);
        Ok(())
    }
    pub fn group(&self, id: usize) -> usize {
        self.groups[id]
    }
    pub fn signs(&self, id: usize) -> Result<&[u8]> {
        let g = self.groups[id];
        if g == 0 {
            Ok(&[])
        } else {
            self.part(&self.signs[g], "bits")
        }
    }
    pub fn apply(
        &self,
        id: usize,
        x: &[f32],
        cache: &mut ActivationCache,
        arena: Option<&mut Arena>,
    ) -> Result<Row> {
        let d = self.descriptors[id];
        let mut scales = vec![];
        let mut p = self.projection(id, &mut scales)?;
        if let Some(a) = arena.filter(|_| !self.files.is_empty()) {
            p.weights = a.get(
                id,
                &self.files[&(d.shard as usize)],
                d.weights,
                p.weights.len(),
            )?;
        }
        let key = ActivationKey {
            activation_id: 0,
            dim: p.plan.k,
            sign_group_id: self.groups[id] as u64,
            rot: d.rot_in as usize,
            block_size: 128,
        };
        if !x.len().is_multiple_of(key.dim) {
            return Err(invalid());
        }
        let blocks = cache.prepare(key, x, self.signs(id)?)?;
        let mut out = vec![0.; p.plan.n * (x.len() / key.dim)];
        p.project(blocks, &mut out, fitq::cpu::Backend::Auto)?;
        finite(out)
    }
}

// One extra staging buffer, even with a zero-byte cache. Aligned subslices
// avoid unsafe allocation and permit the final partial page in frozen files.
#[derive(Default)]
pub(super) struct Arena {
    limit: usize,
    used: usize,
    fifo: VecDeque<usize>,
    hot: HashMap<usize, Vec<u8>>,
    scratch: Vec<u8>,
    pub reads: u64,
}
impl Arena {
    pub fn new(limit: usize) -> Self {
        Self {
            limit,
            ..Self::default()
        }
    }
    fn get(&mut self, id: usize, file: &File, offset: u64, len: usize) -> Result<&[u8]> {
        if self.hot.contains_key(&id) {
            return Ok(&self.hot[&id]);
        }
        let skip = (offset % 4096) as usize;
        let n = (len + skip).next_multiple_of(4096);
        self.scratch.resize(n + 4095, 0);
        let pad = self.scratch.as_ptr().align_offset(4096);
        let buf = &mut self.scratch[pad..pad + n];
        use std::os::unix::fs::FileExt;
        if file.read_at(buf, offset - skip as u64)? < skip + len {
            return Err(Error::from(ErrorKind::UnexpectedEof));
        }
        self.reads += 1;
        let data = &buf[skip..skip + len];
        if len > self.limit {
            return Ok(data);
        }
        while self.used > self.limit - len {
            let old = self.fifo.pop_front().ok_or_else(invalid)?;
            self.used -= self.hot.remove(&old).ok_or_else(invalid)?.len();
        }
        self.used += len;
        self.fifo.push_back(id);
        self.hot.insert(id, data.to_vec());
        Ok(&self.hot[&id])
    }
}
