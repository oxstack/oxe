//! CPU checkpoints. All dimensions come from the validated plan, never the reader.
//! The segmented store wraps its KV blocks in its own checksums.
use super::*;
use crate::{descriptor::Mixer, graph::Kv};
use half::{f16, slice::HalfFloatSliceExt};
use std::io::{self, Read, Write};

use std::fs::{self, File};
use std::path::PathBuf;
use std::time::SystemTime;

const MAGIC: &[u8; 11] = b"NEMOSTATE01";
const VERSION: u32 = 1;
const KV_LAYOUT: u32 = 1;
const MTP: usize = 40;

fn io_error(e: io::Error) -> String {
    format!("Nano state: {e}")
}

struct Checked<T> {
    stream: T,
    crc: crc32fast::Hasher,
}
impl<T: Write> Write for Checked<T> {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let n = self.stream.write(buf)?;
        self.crc.update(&buf[..n]);
        Ok(n)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.stream.flush()
    }
}
impl<T: Read> Read for Checked<T> {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.stream.read(buf)?;
        self.crc.update(&buf[..n]);
        Ok(n)
    }
}

pub(super) fn gdp_lengths(s: Shape) -> (usize, usize) {
    (s.heads * s.dk * s.dv, 3 * s.heads * (4 * s.dk + 3 * s.dv))
}

impl NemoSession {
    pub fn kv_fp8_enabled(&self) -> bool {
        self.graph.shared.kv_mode == weights::KvMode::Fp8
    }
    pub fn kv_tq4_enabled(&self) -> bool {
        self.graph.shared.kv_mode == weights::KvMode::Tq4
    }
    pub fn state_id(&self) -> String {
        #[cfg(target_os = "macos")]
        let backend = if crate::metal::experimental() {
            "metal-fp32-recurrent-v2"
        } else if crate::metal::enabled() {
            "metal-fp32-wy8"
        } else {
            "cpu"
        };
        #[cfg(not(target_os = "macos"))]
        let backend = "cpu";
        format!(
            "nano-{backend}-v{VERSION} kv={} mtp={} {} {}",
            match self.graph.shared.kv_mode {
                weights::KvMode::Tq4 => "kv_tq4-v1",
                weights::KvMode::Fp8 => "kv_fp8-q8-index-v2",
                weights::KvMode::F16 => "f16-index-v1",
            },
            self.graph.shared.mtp_enabled,
            std::env::consts::ARCH,
            blake3::Hash::from(self.graph.shared.plan.fingerprint)
        )
    }

    fn layers(&self, mixer: Mixer) -> impl Iterator<Item = usize> + '_ {
        self.graph
            .shared
            .plan
            .blocks
            .iter()
            .enumerate()
            .filter(move |(i, (b, _))| {
                b.mixer == mixer && (*i != MTP || self.graph.shared.mtp_enabled)
            })
            .map(|(i, _)| i)
    }

    pub fn kv_row_bytes(&self) -> usize {
        let s = self.graph.s;
        let kv = &self.graph.kv[0];
        self.layers(Mixer::Dsa).count() * 2 * (2 * kv.words(s.att) + kv.index_words(s.idx))
    }

    // A single canonical header also validates the exact checkpoint position,
    // hidden width, GDP lengths, KV strides and MTP configuration on read.
    fn header(&self, n: usize, full: bool) -> Vec<u8> {
        let s = self.graph.s;
        let (state, conv) = gdp_lengths(s);
        let mut h = MAGIC.to_vec();
        h.extend(VERSION.to_le_bytes());
        h.extend(self.graph.shared.plan.fingerprint);
        h.extend((KV_LAYOUT + self.graph.shared.kv_mode as u32).to_le_bytes());
        h.extend([
            u8::from(full),
            u8::from(self.graph.shared.mtp_enabled),
            u8::from(cfg!(target_endian = "little")),
        ]);
        for v in [
            n,
            s.d,
            s.vocab,
            state,
            conv,
            s.att,
            s.idx,
            self.layers(Mixer::Gdp).count(),
            self.layers(Mixer::Dsa).count(),
        ] {
            h.extend((v as u64).to_le_bytes());
        }
        h
    }

    pub fn state_size(&self) -> usize {
        self.state_size_at(self.tokens.len())
    }

    fn state_size_at(&self, n: usize) -> usize {
        let (state, conv) = gdp_lengths(self.graph.s);
        self.header(n, true).len()
            + 1
            + 4
            + n * (4 + self.kv_row_bytes())
            + if n == 0 {
                0
            } else {
                4 * self.graph.s.d * (1 + usize::from(self.graph.shared.plan.eagle3.is_some()))
                    + self.layers(Mixer::Gdp).count() * (1 + 4 * (state + conv))
            }
    }

    pub fn save_state(&self, w: &mut dyn Write) -> Result<()> {
        self.write_checkpoint(None, true, w)
    }

    pub fn save_live_snapshot(&self, w: &mut dyn Write) -> Result<()> {
        self.write_checkpoint(None, false, w)
    }

    pub fn save_snapshot(&self, snap: &Snapshot, w: &mut dyn Write) -> Result<()> {
        if snap.kv_mode != self.graph.shared.kv_mode
            || snap.fingerprint != self.graph.shared.plan.fingerprint
            || !self.tokens.starts_with(&snap.tokens)
        {
            return Err("Nano snapshot does not match live prefix".into());
        }
        self.write_checkpoint(Some(snap), false, w)
    }

    fn write_checkpoint(
        &self,
        snap: Option<&Snapshot>,
        full: bool,
        stream: &mut dyn Write,
    ) -> Result<()> {
        let (tokens, last, last_mtp, bank, depth) = match snap {
            Some(s) => (&s.tokens, &s.last, &s.last_mtp, &s.gdp, s.depth),
            None => (
                &self.tokens,
                &self.last,
                &self.last_mtp,
                &self.bank,
                self.depth,
            ),
        };
        let n = tokens.len();
        let mut w = Checked {
            stream,
            crc: crc32fast::Hasher::new(),
        };
        w.write_all(&self.header(n, full)).map_err(io_error)?;
        // Zero is a transient probe cooldown. Use the 1..=7
        // checkpoint format and probe one row on cold restore.
        w.write_all(&[depth.max(1) as u8]).map_err(io_error)?;
        w.write_all(bytemuck::cast_slice(tokens))
            .map_err(io_error)?;
        w.write_all(bytemuck::cast_slice(last)).map_err(io_error)?;
        w.write_all(bytemuck::cast_slice(last_mtp))
            .map_err(io_error)?;
        if n > 0 {
            for i in self.layers(Mixer::Gdp) {
                let g = &bank[i];
                w.write_all(&[g.oldest as u8]).map_err(io_error)?;
                w.write_all(bytemuck::cast_slice(&g.state))
                    .map_err(io_error)?;
                w.write_all(bytemuck::cast_slice(&g.conv))
                    .map_err(io_error)?;
            }
        }
        if full {
            self.save_rows(0, n, &mut w)?;
        }
        w.stream
            .write_all(&w.crc.finalize().to_le_bytes())
            .map_err(io_error)
    }

    // MTP's first row predicts from hidden[0] and token[1]. A zero slot at
    // position zero keeps every segment the same number of bytes per token.
    pub fn save_rows(&self, a: usize, b: usize, w: &mut dyn Write) -> Result<()> {
        if a > b || b > self.tokens.len() {
            return Err("invalid Nano KV range".into());
        }
        let s = self.graph.s;
        for i in self.layers(Mixer::Dsa) {
            let kv = &self.graph.kv[i];
            let lag = usize::from(i == MTP);
            if lag == 1 && a == 0 && b > 0 {
                w.write_all(&vec![0; 2 * (2 * kv.words(s.att) + kv.index_words(s.idx))])
                    .map_err(io_error)?;
            }
            for (index, stride) in [(false, 2 * kv.words(s.att)), (true, kv.index_words(s.idx))] {
                let (head, tail) = kv.parts(index, stride);
                let lo = a.saturating_sub(lag) * stride;
                let hi = b.saturating_sub(lag) * stride;
                let rest = tail
                    .get(lo.saturating_sub(head.len())..hi.saturating_sub(head.len()))
                    .ok_or("incomplete Nano KV")?;
                for part in [&head[lo.min(head.len())..hi.min(head.len())], rest] {
                    if !part.is_empty() {
                        w.write_all(bytemuck::cast_slice(part.reinterpret_cast()))
                            .map_err(io_error)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// Segmented restores follow the server protocol. Load consecutive blocks,
    /// then commit exactly one recurrent checkpoint. Reset on any block error.
    pub fn load_rows(&mut self, a: usize, b: usize, r: &mut dyn Read) -> Result<()> {
        if a > b || b > self.ctx {
            return Err("invalid Nano KV range".into());
        }
        let shared = self.shared();
        if self.cohort {
            self.detach(&mut *shared.lock()?)?;
        }
        if b > self.reserved {
            let mut arena = shared.lock()?;
            self.ensure(&mut arena, b - self.tokens.len())?;
        }
        read_rows(&shared, &mut self.graph.kv, a, b, r)
    }

    /// RAM points reuse the current KV and preserve transient draft cooldown.
    pub fn restore_ram_point(&mut self, r: &mut dyn Read, n: usize, cooldown: bool) -> Result<()> {
        let prefix = self
            .tokens
            .get(..n)
            .ok_or("missing Nano RAM prefix")?
            .to_vec();
        self.read_checkpoint(r, n, false, Some(&prefix))?;
        if cooldown {
            self.depth = 0;
        }
        Ok(())
    }
    pub fn load_snapshot(&mut self, r: &mut dyn Read, n: usize) -> Result<()> {
        self.read_checkpoint(r, n, false, None)
    }

    pub fn load_state(&mut self, r: &mut dyn Read, n: usize) -> Result<()> {
        self.read_checkpoint(r, n, true, None)
    }

    fn read_checkpoint(
        &mut self,
        stream: &mut dyn Read,
        n: usize,
        full: bool,
        expected_tokens: Option<&[u32]>,
    ) -> Result<()> {
        if n > self.ctx {
            return Err("Nano checkpoint exceeds context".into());
        }
        let mut r = Checked {
            stream,
            crc: crc32fast::Hasher::new(),
        };
        let expected = self.header(n, full);
        let mut header = vec![0; expected.len()];
        r.read_exact(&mut header).map_err(io_error)?;
        if header != expected {
            return Err("Nano checkpoint identity, layout or position mismatch".into());
        }
        let mut byte = [0];
        r.read_exact(&mut byte).map_err(io_error)?;
        let depth = usize::from(byte[0]);
        if !(1..=7).contains(&depth) {
            return Err("invalid Nano draft depth".into());
        }
        let s = self.graph.s;
        let (state, conv) = gdp_lengths(s);
        let mut tokens = vec![0u32; n];
        r.read_exact(bytemuck::cast_slice_mut(&mut tokens))
            .map_err(io_error)?;
        if expected_tokens.is_some_and(|t| t != tokens) {
            return Err("Nano checkpoint prefix changed".into());
        }
        if tokens.iter().any(|&t| t as usize >= s.vocab) {
            return Err("invalid Nano checkpoint token".into());
        }
        let mut last = vec![0f32; if n == 0 { 0 } else { s.d }];
        r.read_exact(bytemuck::cast_slice_mut(&mut last))
            .map_err(io_error)?;
        let mut last_mtp = vec![
            0.;
            if self.graph.shared.plan.eagle3.is_some() {
                last.len()
            } else {
                0
            }
        ];
        r.read_exact(bytemuck::cast_slice_mut(&mut last_mtp))
            .map_err(io_error)?;
        let mut bank = vec![Gdp::default(); MTP];
        if n > 0 {
            for i in self.layers(Mixer::Gdp) {
                r.read_exact(&mut byte).map_err(io_error)?;
                let g = &mut bank[i];
                g.oldest = usize::from(byte[0]);
                if g.oldest != n % 3 {
                    return Err("invalid Nano convolution ring".into());
                }
                g.state.resize(state, 0.);
                g.conv.resize(conv, 0.);
                r.read_exact(bytemuck::cast_slice_mut(&mut g.state))
                    .map_err(io_error)?;
                r.read_exact(bytemuck::cast_slice_mut(&mut g.conv))
                    .map_err(io_error)?;
            }
        }
        let shared = self.shared();
        if full {
            if self.tokens.is_empty() {
                // No live prefix to preserve. Reuse the already charged KV.
                let reserved = self.reserved;
                let result = self.load_rows(0, n, &mut r).and_then(|_| finish(r));
                if result.is_err() {
                    self.truncate(0);
                    if self.reserved > reserved {
                        for kv in &mut self.graph.kv {
                            kv.rows.shrink_to(reserved * 2 * kv.words(s.att));
                            kv.index.shrink_to(reserved * kv.index_words(s.idx));
                        }
                        let growth = (self.reserved - reserved) as u64
                            * weights::kv_budget_mode(shared.kv_mode);
                        shared.lock()?.release(growth, shared.available);
                        self.reserved = reserved;
                    }
                }
                result?;
            } else {
                // Keep the live bank and rollback window intact until EOF and CRC.
                let next = n
                    .next_multiple_of(CHUNK)
                    .min(self.ctx)
                    .max(weights::initial(self.ctx, shared.grow));
                let bytes = next as u64 * weights::kv_budget_mode(shared.kv_mode);
                let mut arena = shared.lock()?;
                arena.charge(bytes, shared.available)?;
                let mut staged: Vec<Kv> = (0..self.graph.kv.len())
                    .map(|_| Kv::new(shared.kv_mode))
                    .collect();
                let result = (|| {
                    for i in self.layers(Mixer::Dsa) {
                        staged[i].reserve(s, next)?;
                    }
                    read_rows(&shared, &mut staged, 0, n, &mut r)?;
                    finish(r)
                })();
                if let Err(e) = result {
                    drop(staged);
                    arena.release(bytes, shared.available);
                    return Err(e);
                }
                let release = self.private_bytes();
                self.graph.kv = staged;
                self.cohort = false;
                arena.release(release, shared.available);
                self.reserved = next;
            }
        } else {
            finish(r)?;
            for i in self.layers(Mixer::Dsa) {
                let len = n.saturating_sub(usize::from(i == MTP));
                let kv = &self.graph.kv[i];
                if kv.len(s) < len
                    || kv.index.len() < len.saturating_sub(kv.shared) * kv.index_words(s.idx)
                {
                    return Err("missing Nano checkpoint KV".into());
                }
            }
            for (i, kv) in self.graph.kv.iter_mut().enumerate() {
                kv.truncate(s, n.saturating_sub(usize::from(i == MTP)));
            }
        }
        #[cfg(feature = "npu-prefill")]
        if let Some(d) = &shared.drafter {
            d.truncate(shared.hmx.as_ref(), &self.draft_id, 0);
        }
        self.bank = bank;
        self.tokens = tokens;
        if let Some(list) = &mut self.adaptive {
            list.reset(&self.tokens);
        }
        self.last = last;
        self.last_mtp = last_mtp;
        self.depth = depth.min(self.graph.shared.mtp_max);
        self.control = Default::default();
        self.window = None;
        Ok(())
    }
}

fn finish(r: Checked<&mut dyn Read>) -> Result<()> {
    let mut sum = [0; 4];
    r.stream.read_exact(&mut sum).map_err(io_error)?;
    if sum != r.crc.finalize().to_le_bytes() || r.stream.read(&mut [0]).map_err(io_error)? != 0 {
        return Err("Nano checkpoint checksum or length mismatch".into());
    }
    Ok(())
}

fn read_rows(
    shared: &NemoShared,
    kv: &mut [Kv],
    a: usize,
    b: usize,
    r: &mut dyn Read,
) -> Result<()> {
    let s = shared.shape;
    for (i, (k, (block, _))) in kv.iter_mut().zip(&shared.plan.blocks).enumerate() {
        if block.mixer != Mixer::Dsa || (i == MTP && !shared.mtp_enabled) {
            continue;
        }
        let stride = 2 * k.words(s.att);
        let idx = k.index_words(s.idx);
        let lag = usize::from(i == MTP);
        if lag == 1 && a == 0 && b > 0 {
            let mut pad = vec![0; 2 * (stride + idx)];
            r.read_exact(&mut pad).map_err(io_error)?;
            if pad.iter().any(|&v| v != 0) {
                return Err("invalid Nano MTP padding".into());
            }
        }
        for (data, stride) in [(&mut k.rows, stride), (&mut k.index, idx)] {
            let start = a.saturating_sub(lag) * stride;
            if data.len() < start {
                return Err("gap in Nano KV blocks".into());
            }
            data.resize(b.saturating_sub(lag) * stride, f16::ZERO);
            r.read_exact(bytemuck::cast_slice_mut(
                data[start..].reinterpret_cast_mut(),
            ))
            .map_err(io_error)?;
        }
    }
    Ok(())
}

// Through the three flags preceding the first u64 in header().
const POSITION: usize = MAGIC.len() + 4 + 32 + 4 + 3;
const MAX_FILES: usize = 1024;
const INDEX_WORDS: usize = 4 << 20;

struct Entry {
    path: PathBuf,
    tokens: Vec<u32>,
}

/// Lazy index for one CPU execution identity. Only files created by this
/// store participate in eviction. Imported full checkpoints are read-only.
pub struct PrefixStore {
    dir: PathBuf,
    budget: u64,
    stride: usize,
    min: usize,
    index: Vec<Entry>,
    generation: Option<(String, SystemTime)>,
}

impl PrefixStore {
    pub fn from_env() -> Option<Self> {
        let dir = std::env::var_os("OXE_NEMO_STATE_DIR").filter(|s| !s.is_empty())?;
        let mb = std::env::var("OXE_NEMO_STATE_CACHE_MAX_MB")
            .map_or(Some(2048u64), |s| s.parse().ok())?;
        let stride = std::env::var("OXE_NEMO_STATE_CHECKPOINT_STRIDE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        Some(Self::new(dir.into(), mb.checked_mul(1 << 20)?, stride, 256))
    }

    pub fn new(dir: PathBuf, budget: u64, stride: usize, min: usize) -> Self {
        Self {
            dir,
            budget,
            stride,
            min: min.max(1),
            index: vec![],
            generation: None,
        }
    }

    fn enabled(&self, e: &Engine) -> bool {
        // HMX changes arithmetic at MIN_ROWS and v1 doesn't encode the
        // submission schedule or distinguish emulation from hardware.
        #[cfg(feature = "npu-prefill")]
        if e.graph.shared.hmx.is_some() {
            return false;
        }
        self.budget > 0 && e.ctx >= self.min
    }

    pub fn chunk_len(&self, e: &Engine, remaining: usize) -> usize {
        if self.stride == 0 || !self.enabled(e) {
            remaining
        } else {
            remaining.min(self.stride - e.tokens.len() % self.stride)
        }
    }

    fn name(e: &Engine, tokens: &[u32]) -> String {
        // state_id also binds the architecture, absent from the raw v1 header.
        let mut hash = blake3::Hasher::new();
        hash.update(e.state_id().as_bytes());
        hash.update(bytemuck::cast_slice(tokens));
        format!("{}.nemostate", hash.finalize())
    }

    fn inspect(path: PathBuf, e: &Engine, limit: usize) -> Option<Entry> {
        let mut file = File::open(&path).ok()?;
        let mut header = e.header(0, true);
        file.read_exact(&mut header).ok()?;
        let n = usize::try_from(u64::from_le_bytes(
            header[POSITION..POSITION + 8].try_into().ok()?,
        ))
        .ok()?;
        if n == 0
            || n > limit.min(e.ctx)
            || header != e.header(n, true)
            || file.metadata().ok()?.len() != e.state_size_at(n) as u64
        {
            return None;
        }
        let mut depth = [0];
        file.read_exact(&mut depth).ok()?;
        if !(1..=7).contains(&(depth[0] as usize)) {
            return None;
        }
        let mut tokens = vec![0u32; n];
        file.read_exact(bytemuck::cast_slice_mut(&mut tokens))
            .ok()?;
        if managed(&path) && path.file_name()?.to_str()? != Self::name(e, &tokens) {
            return None;
        }
        Some(Entry { path, tokens })
    }

    fn refresh(&mut self, e: &Engine) -> io::Result<()> {
        let key = (e.state_id(), fs::metadata(&self.dir)?.modified()?);
        if self.generation.as_ref() == Some(&key) {
            return Ok(());
        }
        self.generation = None;
        self.index.clear();
        let mut left = INDEX_WORDS;
        for item in fs::read_dir(&self.dir)? {
            let item = item?;
            if !item.file_type()?.is_file() || item.file_name().to_string_lossy().starts_with('.') {
                continue;
            }
            if let Some(entry) = Self::inspect(item.path(), e, left) {
                left -= entry.tokens.len();
                self.index.push(entry);
                if self.index.len() == MAX_FILES {
                    break;
                }
            }
        }
        self.generation = Some(key);
        Ok(())
    }

    fn find_longest_prefix(&self, prompt: &[u32], past: usize) -> Option<usize> {
        self.index
            .iter()
            .enumerate()
            .filter(|(_, x)| {
                x.tokens.len() >= self.min && x.tokens.len() > past && prompt.starts_with(&x.tokens)
            })
            .max_by_key(|(_, x)| x.tokens.len())
            .map(|(i, _)| i)
    }

    /// Recheck both identity and tokens on the opened file before committing
    /// anything. A bad CRC falls back to the next shorter candidate.
    pub fn restore(
        &mut self,
        e: &mut Engine,
        prompt: &[u32],
        past: usize,
    ) -> Result<Option<(usize, Option<Row>)>> {
        if !self.enabled(e)
            || prompt.len() > e.ctx
            || prompt.len() < self.min
            || self.refresh(e).is_err()
        {
            return Ok(None);
        }
        while let Some(i) = self.find_longest_prefix(prompt, past) {
            let entry = &self.index[i];
            let n = entry.tokens.len();
            if let Ok(file) = File::open(&entry.path) {
                if e.read_checkpoint(&mut io::BufReader::new(&file), n, true, Some(&entry.tokens))
                    .is_ok()
                {
                    if managed(&entry.path) {
                        let _ = file.set_modified(SystemTime::now());
                    }
                    let logits = if n == prompt.len() {
                        let shared = e.shared();
                        let last = [e.last.clone()];
                        Some(shared.pool.install(|| e.head(&last, false))?.pop().unwrap())
                    } else {
                        None
                    };
                    return Ok(Some((n, logits)));
                }
            }
            self.index.swap_remove(i);
        }
        Ok(None)
    }

    pub fn checkpoint(&mut self, e: &Engine, final_prompt: bool) -> Result<()> {
        let n = e.tokens.len();
        if !self.enabled(e)
            || n < self.min
            || (!final_prompt && (self.stride == 0 || !n.is_multiple_of(self.stride)))
            || e.state_size() as u64 > self.budget
        {
            return Ok(());
        }
        fs::create_dir_all(&self.dir).map_err(io_error)?;
        let dst = self.dir.join(Self::name(e, &e.tokens));
        let lock = File::options()
            .create(true)
            .append(true)
            .open(self.dir.join(".prefix.lock"))
            .map_err(io_error)?;
        lock.lock().map_err(io_error)?;
        self.make_room(&dst, e.state_size() as u64)
            .map_err(io_error)?;
        let mut tmp = tempfile::Builder::new()
            .prefix(".oxe-nemostate-")
            .suffix(".tmp")
            .tempfile_in(&self.dir)
            .map_err(io_error)?;
        let mut writer = io::BufWriter::new(tmp.as_file_mut());
        e.save_state(&mut writer)?;
        writer.flush().map_err(io_error)?;
        drop(writer);
        tmp.as_file().sync_all().map_err(io_error)?;
        tmp.persist(dst).map_err(|e| io_error(e.error))?;
        self.generation = None;
        Ok(())
    }

    fn make_room(&self, dst: &Path, size: u64) -> io::Result<()> {
        let mut files = vec![];
        let mut total = size;
        for item in fs::read_dir(&self.dir)? {
            let item = item?;
            if !item.file_type()?.is_file() {
                continue;
            }
            let path = item.path();
            if item
                .file_name()
                .to_string_lossy()
                .starts_with(".oxe-nemostate-")
                && path.extension().is_some_and(|ext| ext == "tmp")
            {
                fs::remove_file(path)?;
                continue;
            }
            if !managed(&path) || path == dst {
                continue;
            }
            let meta = item.metadata()?;
            total = total.saturating_add(meta.len());
            files.push((meta.modified()?, path, meta.len()));
            if files.len() > MAX_FILES {
                return Err(io::Error::other("too many Nano checkpoints"));
            }
        }
        files.sort_unstable();
        let mut count = files.len();
        for (_, path, len) in files {
            if total <= self.budget && count < MAX_FILES {
                break;
            }
            fs::remove_file(path)?;
            total -= len;
            count -= 1;
        }
        Ok(())
    }
}

fn managed(path: &Path) -> bool {
    path.extension().is_some_and(|x| x == "nemostate")
        && path
            .file_stem()
            .and_then(|x| x.to_str())
            .is_some_and(|s| s.len() == 64 && s.bytes().all(|b| b.is_ascii_hexdigit()))
}

#[test]
fn longest_complete_boundary() {
    let mut store = PrefixStore::new(PathBuf::new(), 1 << 30, 1024, 256);
    let mut prompt = vec![1; 4096];
    for n in [2048, 3072, 1024, 128] {
        store.index.push(Entry {
            path: PathBuf::new(),
            tokens: prompt[..n].to_vec(),
        });
    }
    // Worst-case misses compare every word through the last position.
    for _ in 0..28 {
        let mut tokens = prompt.clone();
        tokens[4095] = 2;
        store.index.push(Entry {
            path: PathBuf::new(),
            tokens,
        });
    }
    let start = std::time::Instant::now();
    for _ in 0..1000 {
        assert_eq!(
            store.find_longest_prefix(std::hint::black_box(&prompt), 0),
            Some(1)
        );
    }
    eprintln!("32-entry warm 4K lookup mean {:?}", start.elapsed() / 1000);
    prompt[2200] = 2;
    assert_eq!(store.find_longest_prefix(&prompt, 0), Some(0));
    assert_eq!(store.find_longest_prefix(&prompt, 2048), None);
    assert_eq!(store.find_longest_prefix(&prompt[..2047], 0), Some(2));
    assert_eq!(store.find_longest_prefix(&prompt[..255], 0), None);
}
