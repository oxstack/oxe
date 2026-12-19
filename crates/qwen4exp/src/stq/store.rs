use super::*;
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

const MAGIC: &[u8; 8] = b"OXQSTQ1\0";
const HEADER: usize = 48;
const COUNT: usize = LAYERS * EXPERTS;

#[derive(Clone, Copy)]
enum Plan {
    Fixed(Rate),
    Mixed,
}
impl Plan {
    fn parse(name: &str) -> Result<Self, String> {
        match name {
            "2.0" => Ok(Self::Fixed(Rate::Two)),
            "2.25" => Ok(Self::Mixed),
            "2.5" => Ok(Self::Fixed(Rate::TwoAndHalf)),
            "3.0" => Ok(Self::Fixed(Rate::Three)),
            _ => Err("expected 2.0, 2.25, 2.5 or 3.0".into()),
        }
    }
    // Even and odd expert IDs form a fixed-size pair, including in mixed files.
    fn index(self, key: usize) -> (Rate, usize) {
        let (a, b) = match self {
            Self::Fixed(r) => (r, r),
            Self::Mixed => (Rate::Two, Rate::TwoAndHalf),
        };
        let offset = (key / 2 * (a.tile() + b.tile()) + key % 2 * a.tile()) * (3 * MATRIX / 512);
        (if key.is_multiple_of(2) { a } else { b }, offset)
    }
    fn header(self, id: [u8; 32]) -> [u8; HEADER] {
        let mut h = [0; HEADER];
        h[..8].copy_from_slice(MAGIC);
        h[8] = 1;
        h[9] = match self {
            Self::Fixed(r) => r as u8,
            Self::Mixed => 9,
        };
        h[16..].copy_from_slice(&id);
        h
    }
}

fn fingerprint<'a>(files: impl Iterator<Item = &'a File>) -> io::Result<[u8; 32]> {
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
    let plan = Plan::parse(rate)?;
    let weights = Weights::open(model)?;
    let id = fingerprint(weights.files.iter().map(|f| f.file())).map_err(err)?;
    let mut tmp =
        tempfile::NamedTempFile::new_in(output.parent().unwrap_or(Path::new("."))).map_err(err)?;
    let mut hash = Sha256::new();
    let mut write = |data: &[u8]| {
        hash.update(data);
        tmp.write_all(data).map_err(err)
    };
    write(&plan.header(id))?;
    let mut values = vec![0.; MATRIX];
    for layer in 0..LAYERS {
        let matrices = ["gate", "up", "down"].map(|part| {
            let name = format!("blk.{layer}.ffn_{part}_exps.weight");
            weights.tensors.iter().find(|(_, t)| t.name == name)
        });
        for expert in 0..EXPERTS {
            let rate = plan.index(layer * EXPERTS + expert).0;
            for (i, entry) in matrices.iter().enumerate() {
                let (shard, t) = entry.ok_or("missing routed matrix")?;
                let cols = if i == 2 { FF_EXP } else { N_EMBD };
                if t.shape != [cols as u64, (MATRIX / cols) as u64, EXPERTS as u64] {
                    return Err("invalid routed shape".into());
                }
                let data = weights.files[*shard].tensor_data(t);
                let stride = data.len() / EXPERTS;
                expand(t.ty.0, &data[expert * stride..][..stride], &mut values)?;
                write(&pack_matrix(rate, &mut values, cols)?)?;
            }
        }
        eprintln!("packed layer {}/{LAYERS}", layer + 1);
    }
    tmp.write_all(&hash.finalize()).map_err(err)?;
    tmp.as_file().sync_all().map_err(err)?;
    tmp.persist_noclobber(output).map_err(|e| e.to_string())?;
    Ok(())
}
fn err(e: io::Error) -> String {
    e.to_string()
}

fn validate(data: &[u8], id: [u8; 32], count: usize) -> Result<Plan, String> {
    let h = data.get(..HEADER).ok_or("short STQ header")?;
    let plan = match h[9] {
        4 => Plan::Fixed(Rate::Two),
        5 => Plan::Fixed(Rate::TwoAndHalf),
        6 => Plan::Fixed(Rate::Three),
        9 => Plan::Mixed,
        _ => return Err("unknown STQ rate".into()),
    };
    if h != plan.header(id) {
        return Err("STQ magic, version or model fingerprint mismatch".into());
    }
    let end = HEADER + plan.index(count).1;
    if data.len() != end + 32 {
        return Err("incorrect STQ length".into());
    }
    let mut hash = Sha256::new();
    hash.update(h);
    // Reject nonfinite or negative scales even in a checksummed file.
    for key in 0..count {
        let (rate, start) = plan.index(key);
        let record = &data[HEADER + start..HEADER + plan.index(key + 1).1];
        hash.update(record);
        for tile in record.chunks_exact(rate.tile()) {
            if [1, 3, 5, 7].iter().any(|&i| tile[i] >= 0x7c) {
                return Err("invalid STQ scale".into());
            }
        }
    }
    if hash.finalize()[..] != data[end..] {
        return Err("STQ checksum mismatch".into());
    }
    Ok(plan)
}

fn explicit_path() -> Option<PathBuf> {
    std::env::var_os("OXE_QWEN4_STQ_SIDECAR")
        .filter(|s| !s.is_empty())
        .map(PathBuf::from)
}

/// Called only for fast requests when the unified expert graph is unavailable.
pub fn check_mapped_fallback(model: &Path) -> Result<(), String> {
    if explicit_path().is_some() || model.with_extension("oxstq").try_exists().map_err(err)? {
        return Err(
            "Qwen4 STQ requires the unified expert callback, which failed admission".into(),
        );
    }
    Ok(())
}

struct Bank {
    data: memmap2::Mmap,
    plan: Plan,
    scratch: Vec<Mutex<Scratch>>,
}
#[derive(Default)]
pub(crate) struct Sidecar {
    files: Option<io::Result<Vec<File>>>,
    sibling: PathBuf,
    bank: OnceLock<Bank>,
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
        self.bank.get().is_some()
    }

    pub(crate) fn new(weights: &Weights, path: &Path) -> Self {
        Self {
            files: Some(weights.files.iter().map(|f| f.file().try_clone()).collect()),
            sibling: path.with_extension("oxstq"),
            ..Self::default()
        }
    }
    pub(crate) fn prepare(
        &self,
        fast: bool,
        threads: usize,
        reclaim: impl FnOnce() -> Result<(), String>,
    ) -> Result<(), String> {
        if !fast || self.bank.get().is_some() {
            return Ok(());
        }
        let explicit = explicit_path();
        self.resolve_with_reclaim(explicit.as_deref(), threads, COUNT, reclaim)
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
        let path = explicit.unwrap_or(&self.sibling);
        if explicit.is_none() && !path.try_exists().map_err(err)? {
            return Ok(());
        }
        self.load(path, threads, count, reclaim)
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
            || !["2.0", "2.25", "2.5", "3.0"]
                .iter()
                .any(|r| size == (HEADER + Plan::parse(r).unwrap().index(count).1 + 32) as u64)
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
        let plan = validate(&data, fingerprint(files.iter()).map_err(err)?, count)?;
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
            data,
            plan,
            scratch,
        };
        // A strict copy probe may run between preparation and activation.
        // Leave clean pages in the OS cache, without retaining process RSS.
        bank.release_pages()?;
        let _ = self.bank.set(bank);
        Ok(())
    }
    pub(crate) fn enable(&self, on: bool) {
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
        if !self.active() || !(1..=25).contains(&c.n_tokens) || c.il as usize >= LAYERS {
            return false;
        }
        if c.kind == FG_EXP_FETCH {
            return !c.router.is_null();
        }
        if c.kind != FG_EXP_BATCH {
            return false;
        }
        let Some(bank) = self.bank.get() else {
            return false;
        };
        let ith = c.ith as usize;
        let mut work = bank.scratch[ith % bank.scratch.len()]
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        // Each distinct expert belongs to one worker. Preserve token order
        // when gathering shared verify rows, then scatter into router slots.
        let mut seen = [false; EXPERTS];
        let mut group = 0;
        let pairs = c.n_tokens as usize * TOP_K;
        let id = |p: usize| *c.ids.byte_add(p / TOP_K * c.ids_nb1).add(p % TOP_K) as usize;
        for p in 0..pairs {
            let e = id(p);
            if e >= EXPERTS {
                if ith == 0 {
                    c.dst
                        .byte_add(p / TOP_K * c.dst_nb2 + p % TOP_K * c.dst_nb1)
                        .write_bytes(0, N_EMBD);
                }
                continue;
            }
            if std::mem::replace(&mut seen[e], true) {
                continue;
            }
            group += 1;
            if (group - 1) % c.nth as usize != ith {
                continue;
            }
            let key = c.il as usize * EXPERTS + e;
            let (rate, start) = bank.plan.index(key);
            let w = &bank.data[HEADER + start..HEADER + bank.plan.index(key + 1).1];
            let mut slots = [0; 8];
            let mut n = 0;
            for q in p..=pairs {
                if q < pairs {
                    if id(q) != e {
                        continue;
                    }
                    slots[n] = q;
                    n += 1;
                    if n < 8 {
                        continue;
                    }
                }
                let mut left = &slots[..n];
                while !left.is_empty() {
                    let m = match left.len() {
                        8 => 8,
                        4.. => 4,
                        _ => 1,
                    };
                    for (a, &slot) in left[..m].iter().enumerate() {
                        let x = c.src.byte_add(slot / TOP_K * c.src_nb2);
                        work.rows[a * N_EMBD..][..N_EMBD]
                            .copy_from_slice(std::slice::from_raw_parts(x, N_EMBD));
                    }
                    work.expert(rate, w, m);
                    for (a, &slot) in left[..m].iter().enumerate() {
                        let y = c
                            .dst
                            .byte_add(slot / TOP_K * c.dst_nb2 + slot % TOP_K * c.dst_nb1);
                        y.copy_from_nonoverlapping(work.rows.as_ptr().add(a * N_EMBD), N_EMBD);
                    }
                    left = &left[m..];
                }
                n = 0;
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mode_switch_and_checked_sibling() {
        let dir = tempfile::tempdir().unwrap();
        let model = dir.path().join("model.gguf");
        std::fs::write(&model, b"fixture").unwrap();
        let file = File::open(&model).unwrap();
        let id = fingerprint([&file].into_iter()).unwrap();
        let side = Sidecar {
            files: Some(Ok(vec![file])),
            sibling: model.with_extension("oxstq"),
            ..Default::default()
        };
        side.resolve_with_reclaim(None, 1, 2, || unreachable!())
            .unwrap();
        assert!(side.resolve(Some(&side.sibling), 1, 2).is_err());
        std::fs::write(&side.sibling, b"bad").unwrap();
        side.prepare(false, 1, || unreachable!()).unwrap();
        assert!(side.resolve(None, 1, 2).is_err());
        assert!(side.bank.get().is_none());
        let plan = Plan::Mixed;
        let mut bytes = plan.header(id).to_vec();
        bytes.resize(HEADER + plan.index(2).1, 0);
        for key in 0..2 {
            let (rate, start) = plan.index(key);
            for tile in
                bytes[HEADER + start..HEADER + plan.index(key + 1).1].chunks_exact_mut(rate.tile())
            {
                tile[..8].copy_from_slice(&[0, 16, 0, 16, 0, 16, 0, 16]);
            }
        }
        bytes.extend_from_slice(&Sha256::digest(&bytes));
        for pos in [0, 8, 9, 16, HEADER + 11, bytes.len() - 1] {
            bytes[pos] ^= 1;
            assert!(validate(&bytes, id, 2).is_err());
            bytes[pos] ^= 1;
        }
        assert!(validate(&bytes, [0; 32], 2).is_err());
        assert!(validate(&bytes[..bytes.len() - 1], id, 2).is_err());
        std::fs::write(&side.sibling, bytes).unwrap();
        side.resolve(None, 1, 2).unwrap();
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
