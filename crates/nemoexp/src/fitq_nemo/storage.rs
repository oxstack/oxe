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
    pub team: parallel::Team,
    map: Mapping,
    files: HashMap<usize, File>,
    streamed: Option<std::path::PathBuf>,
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
            .custom_flags(libc::O_DIRECT | libc::O_NOFOLLOW | libc::O_NONBLOCK)
            .open(path)
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = path;
        Err(Error::from(ErrorKind::Unsupported))
    }
}
impl Store {
    pub fn open(
        path: &Path,
        mode: NemoFitqResidency,
        admit: impl Fn(u64, u64) -> Result<NemoFitqBudget>,
    ) -> Result<Self> {
        #[cfg(target_arch = "aarch64")]
        if !std::arch::is_aarch64_feature_detected!("dotprod") {
            return Err(invalid());
        }
        if !cfg!(all(target_arch = "aarch64", target_endian = "little")) {
            return Err(invalid());
        }
        let streamed = (mode != NemoFitqResidency::Resident).then(|| path.to_owned());
        let mut bytes = 0u64;
        // Credit at most the full routed payload before offsets are validated.
        // This lower bound cannot reject a feasible streamed configuration.
        let expert_key = |root: &Value| -> Result<String> {
            Ok(format!(
                ".{}.",
                root["meta"]["names"]["experts"]
                    .as_str()
                    .ok_or_else(invalid)?
            ))
        };
        let map = if path.is_dir() {
            let f = Folder::open(path)?;
            if f.a8_block_size() != Some(128) {
                return Err(invalid());
            }
            let mut selected = std::collections::BTreeSet::new();
            let root = f.manifest();
            let key = expert_key(root)?;
            let mut cold = 0u64;
            for (name, r) in root["tensors"].as_object().ok_or_else(invalid)? {
                if r["role"] == "vision"
                    || name.starts_with("vision_")
                    || name.starts_with("vision.")
                {
                    continue;
                }
                let i = f.shard_for(name).ok_or_else(invalid)?;
                if selected.insert(i) {
                    bytes = bytes
                        .checked_add(
                            root["meta"]["shards"][i]["bytes"]
                                .as_u64()
                                .ok_or_else(invalid)?,
                        )
                        .ok_or_else(invalid)?;
                }
                if streamed.is_some() && name.contains(&key) {
                    if let Some(plan) = f.plan(name) {
                        cold = cold.checked_add(plan.bytes()? as u64).ok_or_else(invalid)?;
                    }
                }
            }
            admit(bytes, cold)?;
            let mut shards = HashMap::new();
            for i in selected {
                shards.insert(i, f.load(i)?);
            }
            Mapping::Folder(f, shards)
        } else {
            Mapping::Frozen(Container::open_with_admission(path, |root, len| {
                bytes = len;
                let mut cold = 0u64;
                if streamed.is_some() {
                    let key = expert_key(root)?;
                    for (name, r) in root["tensors"].as_object().ok_or_else(invalid)? {
                        if name.contains(&key) {
                            for part in ["streams", "u8"] {
                                if let Some(size) = r["parts"][part][1].as_u64() {
                                    cold = cold.checked_add(size).ok_or_else(invalid)?;
                                }
                            }
                        }
                    }
                }
                admit(bytes, cold)?;
                Ok(())
            })?)
        };
        Ok(Self {
            team: parallel::Team::new()?,
            map,
            files: HashMap::new(),
            streamed,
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
        if (d.rot_in == 128) == sign.is_empty() {
            return Err(invalid());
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
            if let Some(path) = &self.streamed {
                let i = d.shard as usize;
                if let std::collections::hash_map::Entry::Vacant(entry) = self.files.entry(i) {
                    let file = match &self.map {
                        Mapping::Frozen(_) => direct(path)?,
                        Mapping::Folder(f, _) => direct(
                            &path.join(
                                f.manifest()["meta"]["shards"][i]["file"]
                                    .as_str()
                                    .ok_or_else(invalid)?,
                            ),
                        )?,
                    };
                    entry.insert(file);
                }
            }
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
    pub fn resident(&self) -> bool {
        self.streamed.is_none()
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

    // Direct reads serialize access to the bounded arena. Each projection
    // parallelizes columns while its weight slice is pinned by the borrow.
    pub fn streamed_row(
        &self,
        first: usize,
        r: &parallel::Routes,
        arena: &mut Arena,
    ) -> Result<Row> {
        let mut workspace = self.team.scratch.lock().unwrap();
        let parallel::Scratch {
            groups,
            blocks,
            scales,
            columns,
            up,
            output,
            ..
        } = &mut *workspace;
        let mut keys = [None; 10];
        let mut sum = vec![0.; r.z.len()];
        for (i, (&expert, &weight)) in r.ids.iter().zip(&r.weights).enumerate() {
            if weight == 0. {
                continue;
            }
            let id = first + 2 * expert;
            let key = Some(self.group(id));
            let index = if let Some(existing) = keys[..i].iter().position(|&k| k == key) {
                existing
            } else {
                parallel::prepare(
                    &mut groups[i],
                    std::slice::from_ref(&r.z),
                    r.z.len(),
                    self.signs(id)?,
                )?;
                keys[i] = key;
                i
            };
            let mut run =
                |id: usize, a: &[fitq::activation::Activation128], dst: &mut Row| -> Result<()> {
                    let d = self.descriptors[id];
                    let mut p = self.projection(id, scales)?;
                    p.weights = arena.get(
                        id,
                        &self.files[&(d.shard as usize)],
                        d.weights,
                        p.weights.len(),
                    )?;
                    self.team.project(&p, a, dst, columns)?;
                    if !dst.iter().all(|x| x.is_finite()) {
                        return Err(invalid());
                    }
                    Ok(())
                };
            run(id, &groups[index], up)?;
            for x in &mut *up {
                *x = crate::mxfp4::squared_relu(*x);
            }
            parallel::prepare(
                blocks,
                std::slice::from_ref(up),
                up.len(),
                self.signs(id + 1)?,
            )?;
            run(id + 1, blocks, output)?;
            for (dst, &v) in sum.iter_mut().zip(output.iter()) {
                *dst += weight * v;
            }
        }
        finite(sum)
    }
}

// One extra staging buffer, even with a zero-byte cache. Aligned subslices
// avoid unsafe allocation and permit the final partial page in frozen files.
#[derive(Default)]
pub(super) struct Arena {
    pub monitor: fitq::counters::ExpertMonitor,
    firsts: Vec<usize>,
    limit: usize,
    used: usize,
    fifo: VecDeque<usize>,
    hot: HashMap<usize, Vec<u8>>,
    scratch: Vec<u8>,
    pub reads: u64,
}
impl Arena {
    pub fn track_experts(&mut self, total: usize, firsts: Vec<usize>, resident: bool) {
        let ready = if resident { total } else { 0 };
        self.monitor =
            fitq::counters::ExpertMonitor::new(total, std::iter::repeat_n(ready, firsts.len()));
        self.firsts = firsts;
    }
    // Each expert binds consecutive up/down projections. A FIFO insertion
    // or eviction changes residency only if the other half is cached.
    fn update_pair(&self, id: usize, inserted: bool) {
        use std::sync::atomic::Ordering::Relaxed;
        let Some(layer) = self
            .firsts
            .partition_point(|&first| first <= id)
            .checked_sub(1)
        else {
            return;
        };
        let first = self.firsts[layer];
        let offset = id - first;
        if offset / 2 < self.monitor.total && self.hot.contains_key(&(first + (offset ^ 1))) {
            if inserted {
                self.monitor.ready[layer].fetch_add(1, Relaxed);
            } else {
                self.monitor.ready[layer].fetch_sub(1, Relaxed);
            }
        }
    }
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
        let needed = len.checked_add(skip).ok_or_else(invalid)?;
        let n = needed.checked_next_multiple_of(4096).ok_or_else(invalid)?;
        let capacity = n.checked_add(4095).ok_or_else(invalid)?;
        self.scratch
            .try_reserve(capacity.saturating_sub(self.scratch.len()))
            .map_err(|_| Error::from(ErrorKind::OutOfMemory))?;
        self.scratch.resize(capacity, 0);
        let pad = self.scratch.as_ptr().align_offset(4096);
        let buf = &mut self.scratch[pad..pad + n];
        use std::os::unix::fs::FileExt;
        let mut read = 0;
        while read < needed {
            let pos = (offset - skip as u64)
                .checked_add(read as u64)
                .ok_or_else(invalid)?;
            match file.read_at(&mut buf[read..], pos) {
                Ok(0) => return Err(Error::from(ErrorKind::UnexpectedEof)),
                Ok(n) => read += n,
                Err(e) if e.kind() == ErrorKind::Interrupted => continue,
                Err(e) => return Err(e),
            }
        }
        self.reads += 1;
        if len > self.limit {
            return Ok(&self.scratch[pad + skip..pad + needed]);
        }
        while self.used > self.limit - len {
            let old = self.fifo.pop_front().ok_or_else(invalid)?;
            self.used -= self.hot.remove(&old).ok_or_else(invalid)?.len();
            self.update_pair(old, false);
        }
        self.used += len;
        self.fifo.push_back(id);
        self.hot
            .insert(id, self.scratch[pad + skip..pad + needed].to_vec());
        self.update_pair(id, true);
        Ok(&self.hot[&id])
    }
}

#[test]
fn streamed_monitor_counts_complete_pairs_through_eviction() {
    use std::sync::atomic::Ordering::Relaxed;
    let file = tempfile::tempfile().unwrap();
    file.set_len(4096).unwrap();
    let mut arena = Arena::new(16);
    arena.track_experts(2, vec![3, 9], false);
    let monitor = arena.monitor.clone();
    for (id, counts) in [
        (3, [0, 0]),
        (4, [1, 0]),
        (4, [1, 0]),
        (10, [0, 0]),
        (9, [0, 1]),
    ] {
        arena.get(id, &file, 0, 8).unwrap();
        assert_eq!(
            monitor
                .ready
                .iter()
                .map(|n| n.load(Relaxed))
                .collect::<Vec<_>>(),
            counts
        );
    }
}

#[test]
fn arena_bounds_and_partial_page() {
    use std::io::Write;
    let mut file = tempfile::tempfile().unwrap();
    file.write_all(&[7; 4097]).unwrap();
    let mut arena = Arena::new(0);
    assert!(arena.get(0, &file, 1, usize::MAX).is_err());
    assert!(arena.get(0, &file, 0, usize::MAX - 1).is_err());
    assert_eq!(arena.get(0, &file, 1, 4096).unwrap(), &[7; 4096]);
    assert_eq!(
        arena.get(0, &file, 1, 4097).unwrap_err().kind(),
        ErrorKind::UnexpectedEof
    );
}
