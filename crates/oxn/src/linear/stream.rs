//! Synchronous single-session image projections. Linear handles never escape the
//! window, so the same weight mappings can be overwritten after each run.
use super::{pack_w8a8_rows_blob, DenseWFmt, NpuConfig, NpuCtx, WeightRows};
use sha2::{Digest, Sha256};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

// Fit the 1024 output patches and text prefix in a single projection,
// including the widest (13824-column) FP16 output.
const IO_BYTES: usize = 32 << 20;

/// A private, disposable cache for immutable local model files.
pub struct Cache(PathBuf);

impl Cache {
    #[cfg(unix)]
    pub fn open(model: &Path, variant: &str) -> Option<Self> {
        use std::os::unix::fs::MetadataExt;
        let root = std::env::var_os("OXE_IDEOGRAM_CACHE").filter(|p| !p.is_empty())?;
        let mut files = vec![];
        if model.is_dir() {
            for entry in model.read_dir().ok()? {
                let file = entry.ok()?.path();
                if file.extension().is_some_and(|e| e == "safetensors") {
                    if files.len() >= 32 {
                        return None;
                    }
                    files.push(file);
                }
            }
            files.sort();
        } else {
            files.push(model.to_owned());
        }
        let mut id = Sha256::new();
        id.update(b"oxe-dense-w8a8-k128-v1");
        id.update(variant);
        for path in files {
            let m = path.metadata().ok()?;
            id.update(Sha256::digest(path.as_os_str().as_encoded_bytes()));
            for v in [
                m.dev(),
                m.ino(),
                m.len(),
                m.ctime() as u64,
                m.ctime_nsec() as u64,
                m.mtime() as u64,
                m.mtime_nsec() as u64,
            ] {
                id.update(v.to_le_bytes());
            }
        }
        let dir = PathBuf::from(root).join(format!("{:x}", id.finalize()));
        std::fs::create_dir_all(&dir).ok()?;
        Some(Self(dir))
    }

    #[cfg(not(unix))]
    pub fn open(_: &Path, _: &str) -> Option<Self> {
        None
    }

    fn record(
        &self,
        key: &str,
        shape: (usize, usize),
        tile: (usize, usize, usize),
        bytes: usize,
    ) -> PathBuf {
        let (o, k) = shape;
        let (kc, c, ot) = tile;
        self.0.join(format!(
            "{:x}-{o}-{k}-{kc}-{c}-{ot}-{bytes}",
            Sha256::digest(key)
        ))
    }

    fn load(path: &Path, dst: &mut [u8]) -> std::io::Result<bool> {
        let mut file = std::fs::File::open(path)?;
        if file.metadata()?.len() != dst.len() as u64 + 32 {
            return Ok(false);
        }
        let mut check = [0; 32];
        file.read_exact(&mut check)?;
        file.read_exact(dst)?;
        Ok(check == Self::digest(path, dst))
    }
    // Hash disjoint ranges in parallel. Fixed partitioning makes the file
    // portable across different worker counts and CPU affinity masks.
    fn digest(path: &Path, data: &[u8]) -> [u8; 32] {
        let mut hash = Sha256::new().chain_update(path.as_os_str().as_encoded_bytes());
        let chunk = data.len().div_ceil(8).max(1 << 20);
        std::thread::scope(|scope| {
            let jobs: Vec<_> = data
                .chunks(chunk)
                .map(|block| scope.spawn(move || Sha256::digest(block)))
                .collect();
            for job in jobs {
                hash.update(job.join().expect("weight checksum"));
            }
        });
        hash.finalize().into()
    }
    fn save(path: &Path, data: &[u8]) -> std::io::Result<()> {
        let mut tmp = tempfile::NamedTempFile::new_in(path.parent().unwrap())?;
        tmp.write_all(&Self::digest(path, data))?;
        tmp.write_all(data)?;
        tmp.persist(path)?;
        Ok(())
    }
}

struct Pending {
    file: PathBuf,
    worker: std::thread::JoinHandle<Option<Vec<u8>>>,
}

pub struct Window {
    next: Option<(PathBuf, usize)>,
    pending: Option<Pending>,
    ctx: NpuCtx,
    cache: Option<Cache>,
    fp16: bool,
    w4: Option<u32>,
    threads: usize,
}

impl Drop for Window {
    fn drop(&mut self) {
        if let Some(job) = self.pending.take() {
            let _ = job.worker.join();
        }
    }
}

impl Window {
    pub fn new(
        dev: Box<dyn crate::Backend>,
        fp16: bool,
        cache: Option<Cache>,
    ) -> Result<Self, String> {
        if dev.sessions() != 1 {
            return Err("one image session required".into());
        }
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get().min(16));
        let cfg = NpuConfig {
            budget_bytes: 256 << 20,
            kc_max: 0,
            ycol: true,
            pack_threads: threads,
            cpu_rows_pct: 0,
            weights: crate::wfmt::WFmt::Fp16,
            max_blob_bytes: 128 << 20,
            audit: false,
            act_bytes: IO_BYTES,
            out_bytes: IO_BYTES,
        };
        let ctx = NpuCtx::new(dev, cfg)?;
        if !fp16 && !ctx.supports_w8a8() {
            return Err("dense W8A8 unavailable".into());
        }
        Ok(Self {
            next: None,
            pending: None,
            ctx,
            cache,
            fp16,
            w4: None,
            threads,
        })
    }

    /// Negotiate packed dense weights before allocating any records.
    pub fn new_w4(
        mut dev: Box<dyn crate::Backend>,
        group: u32,
        mut cache: Option<Cache>,
    ) -> Result<Self, String> {
        if !matches!(group, 64 | 128) {
            return Err("unsupported W4 group".into());
        }
        let native = dev.supports_gemm_w4a8();
        if let Some(c) = &mut cache {
            c.0.push(if native {
                format!("dense-w4-v1-g{group}")
            } else {
                "fallback-w8".to_owned()
            });
            if std::fs::create_dir_all(&c.0).is_err() {
                cache = None;
            }
        }
        let mut w = Self::new(dev, false, cache)?;
        w.w4 = native.then_some(group);
        Ok(w)
    }

    /// Cap staging and packing parallelism. Zero retains the host default.
    pub fn limit_workers(&mut self, pack: usize, io: usize) {
        if pack > 0 {
            self.ctx.cfg.pack_threads = self.ctx.cfg.pack_threads.min(pack)
        }
        if io > 0 {
            self.threads = self.threads.min(io)
        }
    }

    /// Stage at most one validated host record during the following publish.
    /// A change in execution order (e.g. a Taylor skip) discards that record.
    pub fn hint_next(&mut self, key: &str, k: usize, o: usize) {
        self.next = None;
        if self.fp16
            || !(128..=13824).contains(&k)
            || !(32..=13824).contains(&o)
            || !k.is_multiple_of(128)
            || !o.is_multiple_of(32)
        {
            return;
        }
        if let Some(cache) = &self.cache {
            let bytes = self.w4.map_or_else(
                || crate::w8a8_weight_bytes(o as u32, k as u32, 128),
                |k_blk| DenseWFmt::W4A8 { k_blk }.strip_bytes(k) * (o / 32),
            );
            if bytes <= 128 << 20 {
                self.next = Some((cache.record(key, (o, k), (k, 0, 0), bytes), bytes));
            }
        }
    }

    fn prefetch(&mut self) {
        if let Some((file, len)) = self.next.take() {
            if self.cache.is_none() || !file.is_file() {
                return;
            }
            let src = file.clone();
            let worker = std::thread::Builder::new().spawn(move || {
                let mut data = vec![0; len];
                Cache::load(&src, &mut data).ok()?.then_some(data)
            });
            if let Ok(worker) = worker {
                self.pending = Some(Pending { file, worker });
            }
        }
    }

    pub fn project<R: WeightRows>(
        &mut self,
        key: &str,
        x: &[f32],
        k: usize,
        o: usize,
        read: impl FnOnce() -> Result<R, String>,
        cancel: Option<&AtomicBool>,
    ) -> Result<Vec<f32>, String> {
        if !(32..=13824).contains(&k)
            || !(32..=13824).contains(&o)
            || !k.is_multiple_of(if self.fp16 { 32 } else { 128 })
            || !o.is_multiple_of(32)
            || !x.len().is_multiple_of(k)
            || x.len() / k > 2048 + 20480 + 65536
        {
            return Err("invalid image linear".into());
        }
        let check = || {
            if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
                Err("image job cancelled".to_string())
            } else {
                Ok(())
            }
        };
        check()?;
        // No outstanding commands, exported pointers or retained linears.
        let s = &mut self.ctx.sess[0];
        for b in &mut s.weights {
            b.used = 0;
        }
        s.weight_bytes = 0;
        let read = || -> Result<R, String> {
            let rows = read()?;
            if rows.shape() != (o, k) {
                return Err("invalid image weights".into());
            }
            Ok(rows)
        };
        let lin = if self.fp16 {
            self.ctx
                .add_linear_rows_w8_on_session(key, &read()?, None)?
        } else {
            let mut read = Some(read);
            let mut rows = None;
            let fmt = if let Some(k_blk) = self.w4 {
                DenseWFmt::W4A8 { k_blk }
            } else {
                DenseWFmt::W8A8 {
                    k_blk: 128,
                    fwht64: false,
                    two_pass: false,
                }
            };
            self.ctx.place_linear_fmt(
                key,
                o,
                k,
                fmt,
                None,
                1,
                |dst, kc, c, ot, threads, cpus| {
                    let file = self
                        .cache
                        .as_ref()
                        .map(|cache| cache.record(key, (o, k), (kc, c, ot), dst.len()));
                    if let Some(job) = self.pending.take() {
                        let data = job.worker.join().ok().flatten();
                        if let Some(data) = data
                            .filter(|d| file.as_ref() == Some(&job.file) && d.len() == dst.len())
                        {
                            dst.copy_from_slice(&data);
                            return Ok(0);
                        }
                    }
                    if file
                        .as_ref()
                        .is_some_and(|p| Cache::load(p, dst).unwrap_or(false))
                    {
                        return Ok(0);
                    }
                    if let Some(load) = read.take() {
                        rows = Some(load()?);
                    }
                    let workers = pack_w8a8_rows_blob(
                        dst,
                        rows.as_ref().unwrap(),
                        k,
                        kc,
                        self.w4.unwrap_or(128) as usize,
                        self.w4.is_some(),
                        false,
                        c,
                        ot,
                        threads,
                        cpus,
                    )?;
                    if let Some(file) = file {
                        if let Err(e) = Cache::save(&file, dst) {
                            eprintln!("Disabling packed weight cache after write failure ({e})");
                            self.cache = None;
                        }
                    }
                    Ok(workers)
                },
            )?
        }
        .ok_or_else(|| format!("HMX placement failed for {key}"))?;
        self.prefetch();
        let mut y = vec![0.; x.len() / k * o];
        // Balance the final panel to avoid re-streaming a matrix for a few rows.
        let n = x.len() / k;
        let capacity = (IO_BYTES / (2 * k.max(o)) / 32 * 32).min(1152);
        let panel = n
            .div_ceil(n.div_ceil(capacity).max(1))
            .max(1)
            .next_multiple_of(32);
        for (a, b) in x.chunks(panel * k).zip(y.chunks_mut(panel * o)) {
            check()?;
            let count = a.len() / k;
            let act = self.ctx.act(0, 0, count, k, lin.kc)?;
            let group = count.div_ceil(self.threads).next_multiple_of(32).max(128);
            let valid = std::thread::scope(|scope| {
                let mut handles = vec![];
                for (j, block) in a.chunks(group * k).enumerate() {
                    let act = &act;
                    handles.push(scope.spawn(move || {
                        for (i, r) in block.chunks(32 * k).enumerate() {
                            let row = j * group + i * 32;
                            if r.len() == 32 * k {
                                // SAFETY: groups start on disjoint tile boundaries, and
                                // all 32 full-width rows are in the checked activation.
                                if !unsafe { act.put_tile_rows_checked(row / 32, 0, k, r) } {
                                    return false;
                                }
                            } else {
                                for (t, tail) in r.chunks_exact(k).enumerate() {
                                    // SAFETY: disjoint tail rows, exclusively staged before run.
                                    if !unsafe { act.put_checked(row + t, 0, tail) } {
                                        return false;
                                    }
                                }
                            }
                        }
                        true
                    }));
                }
                handles.into_iter().all(|h| h.join().unwrap_or(false))
            });
            if !valid {
                return Err("invalid activation".into());
            }
            let out = self.ctx.run(&lin, &act)?;
            let valid = std::thread::scope(|scope| {
                let mut handles = vec![];
                for (j, block) in b.chunks_mut(group * o).enumerate() {
                    let out = &out;
                    handles.push(scope.spawn(move || {
                        for (i, r) in block.chunks_mut(32 * o).enumerate() {
                            let row = j * group + i * 32;
                            // SAFETY: completed run, whole tiles within count, disjoint output slices.
                            if r.len() == 32 * o {
                                if !unsafe { out.tile_rows_checked(row / 32, 0, o, r) } {
                                    return false;
                                }
                            } else {
                                for (t, tail) in r.chunks_exact_mut(o).enumerate() {
                                    // SAFETY: exact remaining rows of the same completed run.
                                    if !unsafe { out.row_checked(row + t, 0, tail) } {
                                        return false;
                                    }
                                }
                            }
                        }
                        true
                    }));
                }
                handles.into_iter().all(|h| h.join().unwrap_or(false))
            });
            if !valid {
                return Err("invalid HMX output".into());
            }
        }
        Ok(y)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    struct Constant(f32);
    impl WeightRows for Constant {
        fn shape(&self) -> (usize, usize) {
            (32, 128)
        }
        fn read_row(&self, _: usize, row: &mut [f32]) -> Result<(), String> {
            row.fill(self.0);
            Ok(())
        }
    }
    #[test]
    fn dense_w4_signed_groups_and_legacy_fallback() {
        struct Pattern;
        impl WeightRows for Pattern {
            fn shape(&self) -> (usize, usize) {
                (64, 256)
            }
            fn read_row(&self, n: usize, row: &mut [f32]) -> Result<(), String> {
                for (k, x) in row.iter_mut().enumerate() {
                    *x = (((k * 7 + n * 5) % 15) as f32 - 7.) * if k < 128 { 0.25 } else { 0.5 };
                }
                Ok(())
            }
        }
        let dir = tempfile::tempdir().unwrap();
        for (group, native) in [(64, true), (128, true), (128, false)] {
            let caps = crate::CAP_GEMM_W8A8 | if native { crate::CAP_GEMM_W4A8 } else { 0 };
            let dev = Box::new(crate::emu::Emu::with_moe_caps(8 << 20, 1, caps));
            let mut w = Window::new_w4(dev, group, Some(Cache(dir.path().to_owned()))).unwrap();
            assert_eq!(w.w4, native.then_some(group));
            let mut x = vec![0.; 33 * 256];
            for t in 0..33 {
                x[t * 256 + (t * 83) % 256] = 1.;
            }
            let y = w
                .project("pattern", &x, 256, 64, || Ok(Pattern), None)
                .unwrap();
            let mut row = [0.; 256];
            for n in 0..64 {
                Pattern.read_row(n, &mut row).unwrap();
                for t in 0..33 {
                    let expected = row[(t * 83) % 256];
                    if native {
                        let scale = if (t * 83) % 256 < 128 { 0.25 } else { 0.5 };
                        let shift = if group == 64 { 1 } else { 2 };
                        let dot = 127 * (expected / scale) as i32;
                        let rounded = ((dot >> shift) << shift) as f32 * (scale / 127.);
                        assert_eq!(
                            y[t * 64 + n],
                            crate::tiles::half_to_f32(crate::tiles::f32_to_half(rounded))
                        );
                    } else {
                        assert!((y[t * 64 + n] - expected).abs() < 0.016);
                    }
                }
            }
            let bytes = if native {
                256 / group * crate::w4a8_kblk_col_bytes(group) as u32
            } else {
                8704
            };
            assert_eq!(w.ctx.sess[0].weight_bytes, bytes as usize * 2);
        }
    }
    #[test]
    fn reuse_validates_cache_and_replaces_stale_cma() {
        let dir = tempfile::tempdir().unwrap();
        let open = || {
            Window::new(
                Box::new(crate::emu::Emu::with_moe_caps(
                    8 << 20,
                    1,
                    crate::CAP_GEMM_W8A8,
                )),
                false,
                Some(Cache(dir.path().to_owned())),
            )
            .unwrap()
        };
        let x = vec![1.; 33 * 128];
        let mut w = open();
        let first = w
            .project("one", &x, 128, 32, || Ok(Constant(0.125)), None)
            .unwrap();
        let slot = w.ctx.sess[0].weights[0].buf.slot;
        let path = dir
            .path()
            .read_dir()
            .unwrap()
            .next()
            .unwrap()
            .unwrap()
            .path();
        let second = w
            .project("two", &x, 128, 32, || Ok(Constant(-0.125)), None)
            .unwrap();
        assert_eq!(w.ctx.sess[0].weights.len(), 1);
        assert_eq!(w.ctx.sess[0].weights[0].buf.slot, slot);
        assert!(first.iter().zip(second).all(|(&a, b)| a > 15. && b < -15.));
        let hit = |w: &mut Window| {
            w.project::<Constant>(
                "one",
                &x,
                128,
                32,
                || panic!("unnecessary tensor read"),
                None,
            )
            .unwrap()
        };
        w.hint_next("one", 128, 32);
        assert_eq!(first, hit(&mut w));
        assert!(w.pending.is_some());
        assert_eq!(first, hit(&mut w));
        assert!(w.pending.is_none());
        drop(w);
        let mut w = open();
        assert_eq!(first, hit(&mut w));
        let mut bytes = std::fs::read(&path).unwrap();
        bytes[40] ^= 1;
        for invalid in [&bytes[..], &bytes[..32]] {
            std::fs::write(&path, invalid).unwrap();
            assert_eq!(
                first,
                w.project("one", &x, 128, 32, || Ok(Constant(0.125)), None)
                    .unwrap()
            );
            assert_eq!(first, hit(&mut w));
        }
        let mut bad = x;
        bad[0] = f32::NAN;
        assert!(w
            .project("one", &bad, 128, 32, || Ok(Constant(0.125)), None)
            .is_err());
    }
}

#[cfg(all(test, feature = "device"))]
#[path = "stream_bench.rs"]
mod stream_bench;
