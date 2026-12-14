//! Resident INT8 joint-SVD bases and expert-specific cores. All sizes in the
//! format are derived from the fixed Qwen4 geometry and a validated rank.
use crate::qwen4_experts::{EXPERTS, FF_EXP, LAYERS, N_EMBD};
use sha2::{Digest, Sha256};
use std::{
    fs::File,
    io::Read,
    path::Path,
    sync::atomic::{AtomicU8, Ordering::Relaxed},
};

const LIMIT: usize = 128 << 20;
const KEYS: usize = EXPERTS * LAYERS;
const INDEX_BYTES: usize = KEYS * std::mem::size_of::<Record>();
const MAX_ERROR: f32 = 0.20;
const HEADER: usize = 52;

#[derive(Clone, Copy, Default)]
struct Record {
    basis: usize,
    core: usize,
    error: f32,
    threshold: f32,
}

pub(crate) struct Bank {
    data: Vec<u8>,
    records: Vec<Record>,
    rank: usize,
    mode: AtomicU8,
}

fn word(data: &[u8], i: usize) -> usize {
    u32::from_le_bytes(data[i..i + 4].try_into().unwrap()) as usize
}
fn float(data: &[u8], i: usize) -> f32 {
    f32::from_bits(word(data, i) as u32)
}

impl Bank {
    pub(crate) fn open(
        model: &Path,
        weights: &gguf::qwen4::Weights,
        budget: u64,
        full: u64,
    ) -> Option<Self> {
        let policy = std::env::var("OXE_LOWRANK_COLD_EXPERTS").unwrap_or_default();
        match policy.as_str() {
            "on" => {}
            "auto" if budget < full => {}
            _ => return None,
        }
        let mut id = Sha256::new();
        for shard in &weights.files {
            let m = shard.file().metadata().ok()?;
            id.update(m.len().to_le_bytes());
            id.update(
                m.modified()
                    .ok()?
                    .duration_since(std::time::UNIX_EPOCH)
                    .ok()?
                    .as_nanos()
                    .to_le_bytes(),
            );
        }
        let path = model.with_extension("experts-lr.bin");
        // The exact cache enforces both a 2 GiB and a 32-slot floor.
        // A fully affordable model should never become streamed by opting in.
        let floor = if budget >= full {
            full
        } else {
            (2 << 30).max(full / EXPERTS as u64 * 32)
        };
        let bank = Self::read(
            &path,
            budget.saturating_sub(floor),
            Some(id.finalize().into()),
        );
        if bank.is_none() && (policy == "on" || path.exists()) {
            eprintln!(
                "[lowrank] unavailable, invalid, stale or over budget: {}. Using exact experts.",
                path.display()
            );
        }
        bank.filter(|b| {
            b.records
                .iter()
                .any(|r| r.core != 0 && r.error <= MAX_ERROR)
        })
    }

    fn read(path: &Path, budget: u64, identity: Option<[u8; 32]>) -> Option<Self> {
        let mut file = File::open(path).ok()?;
        let meta = file.metadata().ok()?;
        let n = usize::try_from(meta.len()).ok()?;
        if !meta.is_file()
            || !(HEADER + 32..LIMIT - INDEX_BYTES - 4096).contains(&n)
            || (n + INDEX_BYTES + 4096) as u64 > budget
        {
            return None;
        }
        let mut data = Vec::new();
        data.try_reserve_exact(n).ok()?;
        data.resize(n, 0);
        file.read_exact(&mut data).ok()?;
        Self::parse(data, identity)
    }

    fn parse(data: Vec<u8>, identity: Option<[u8; 32]>) -> Option<Self> {
        let n = data.len();
        if !(HEADER + 32..LIMIT - INDEX_BYTES - 4096).contains(&n)
            || &data[..8] != b"OXELR001"
            || identity.is_some_and(|id| id != data[8..40])
            || Sha256::digest(&data[..n - 32])[..] != data[n - 32..]
        {
            return None;
        }
        let r = word(&data, 40);
        let groups = word(&data, 44);
        let count = word(&data, 48);
        if !matches!(r, 16 | 32) || !(1..=KEYS).contains(&count) || !(1..=count).contains(&groups) {
            return None;
        }
        let base = HEADER + 16 * count;
        let stride = 3 * ((N_EMBD + FF_EXP) * r + 8);
        let cores = base + groups * stride;
        let step = 3 * (r * r + 4);
        if cores + count * step + 32 != n {
            return None;
        }
        let mut records = vec![Record::default(); KEYS];
        for i in 0..count {
            let h = HEADER + 16 * i;
            let key = word(&data, h);
            let group = word(&data, h + 4);
            let error = float(&data, h + 8);
            let threshold = float(&data, h + 12);
            if group >= groups
                || records.get(key)?.core != 0
                || !error.is_finite()
                || error < 0.0
                || !(0.0..=0.125).contains(&threshold)
            {
                return None;
            }
            records[key] = Record {
                basis: base + group * stride,
                core: cores + i * step,
                error,
                threshold,
            };
        }
        let mut pos = base;
        for _ in 0..groups {
            for dim in [N_EMBD, FF_EXP, N_EMBD, FF_EXP, FF_EXP, N_EMBD] {
                validate_scale(&data, pos)?;
                pos += 4 + dim * r;
            }
        }
        for _ in 0..count * 3 {
            validate_scale(&data, pos)?;
            pos += 4 + r * r;
        }
        Some(Self {
            data,
            records,
            rank: r,
            mode: AtomicU8::new(0),
        })
    }

    pub(crate) fn bytes(&self) -> u64 {
        (self.data.capacity() + INDEX_BYTES + 4096) as u64
    }

    pub(crate) fn set_mode(&self, turbo: Option<bool>) {
        self.mode.store(
            match turbo {
                None => 0,
                Some(false) => 1,
                Some(true) => 2,
            },
            Relaxed,
        );
    }

    pub(crate) fn allows(&self, l: usize, e: usize, w: f32) -> bool {
        let mode = self.mode.load(Relaxed);
        if mode == 0 || l >= LAYERS || e >= EXPERTS || !(w > 0.0 && w <= 1.0) {
            return false;
        }
        let rec = self.records[l * EXPERTS + e];
        rec.core != 0 && rec.error <= MAX_ERROR && (mode == 2 || w < rec.threshold)
    }

    pub(crate) fn evaluate(&self, key: usize, x: &[f32], out: &mut [f32]) {
        self.run(key, x, out, false)
    }

    fn run(&self, key: usize, x: &[f32], out: &mut [f32], scalar: bool) {
        let rec = self.records[key];
        let r = self.rank;
        let mut b = rec.basis;
        let mut c = rec.core;
        let mut project = |input: &[f32], output: &mut [f32]| {
            let mut a = [0.0; 32];
            let mut z = [0.0; 32];
            mv(&self.data, &mut b, input, &mut a[..r], scalar);
            mv(&self.data, &mut c, &a[..r], &mut z[..r], scalar);
            mv(&self.data, &mut b, &z[..r], output, scalar);
        };
        let mut gate = [0.0; FF_EXP];
        let mut up = [0.0; FF_EXP];
        project(x, &mut gate);
        project(x, &mut up);
        for (g, u) in gate.iter_mut().zip(up) {
            *g = (*g / (1.0 + (-*g).exp())) * u;
        }
        project(&gate, out);
    }
}

fn validate_scale(data: &[u8], pos: usize) -> Option<()> {
    let s = float(data, pos);
    (s > 0.0 && s <= 1.0).then_some(())
}

#[expect(clippy::manual_is_multiple_of)]
fn mv(data: &[u8], pos: &mut usize, x: &[f32], out: &mut [f32], scalar: bool) {
    let scale = float(data, *pos);
    *pos += 4;
    let len = out.len() * x.len();
    let packed = &data[*pos..*pos + len];
    *pos += len;
    assert!(!x.is_empty() && !out.is_empty() && out.len() % 16 == 0);
    #[cfg(qsa_asm)]
    if !scalar {
        unsafe extern "C" {
            fn oxe_lr_mv(
                p: *const u8,
                x: *const f32,
                y: *mut f32,
                rows: usize,
                cols: usize,
                scale: f32,
            );
        }
        // SAFETY: contiguous disjoint slices, positive dimensions, full
        // 16-row panels. The slice above bounds every packed load.
        unsafe {
            oxe_lr_mv(
                packed.as_ptr(),
                x.as_ptr(),
                out.as_mut_ptr(),
                out.len(),
                x.len(),
                scale,
            );
        }
        return;
    }
    let _ = scalar;
    for (i, y) in out.iter_mut().enumerate() {
        let mut sum = 0.0f32;
        for (j, &v) in x.iter().enumerate() {
            sum = (packed[(i / 16 * x.len() + j) * 16 + i % 16] as i8 as f32).mul_add(v, sum);
        }
        *y = sum * scale;
    }
}

/// Run the offline quality board against the same packed bytes and evaluator
/// used for decode. This deliberately refuses a scalar-only build.
pub fn qualify(path: &Path) -> Result<serde_json::Value, String> {
    use std::{hint::black_box, time::Instant};
    if !cfg!(qsa_asm) {
        return Err("requires Linux ARM64 assembly".into());
    }
    let bank = Bank::read(path, LIMIT as u64, None).ok_or("invalid sidecar")?;
    let keys: Vec<_> = bank
        .records
        .iter()
        .enumerate()
        .filter_map(|(i, r)| (r.core != 0).then_some(i))
        .collect();
    let mut x = vec![0.0; N_EMBD];
    let mut y = x.clone();
    let mut reference = x.clone();
    let mut seed = 42u32;
    for &key in &keys {
        for v in &mut x {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            *v = seed as i32 as f32 / 2147483648.0;
        }
        bank.run(key, &x, &mut reference, true);
        bank.evaluate(key, &x, &mut y);
        if y.iter()
            .zip(&reference)
            .any(|(a, b)| !a.is_finite() || a.to_bits() != b.to_bits())
        {
            return Err(format!("FP32 parity failed for key {key}"));
        }
    }
    let mut samples = Vec::with_capacity(1000);
    for i in 0..1000 {
        let key = keys[i % keys.len()];
        let start = Instant::now();
        bank.evaluate(key, black_box(&x), black_box(&mut y));
        samples.push(start.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(f64::total_cmp);
    Ok(
        serde_json::json!({"rank":bank.rank,"bytes_reserved":bank.bytes(),"experts":keys.len(),
        "certified":keys.iter().filter(|&&k|bank.records[k].error<=MAX_ERROR).count(),
        "max_ulp":0,"samples":samples.len(),"p50_us":samples[500],"p95_us":samples[950]}),
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn fixture(r: usize) -> Vec<u8> {
        let mut data = b"OXELR001".to_vec();
        data.extend([7u8; 32]);
        for v in [r, 1, 3] {
            data.extend((v as u32).to_le_bytes());
        }
        for (e, error) in [(0u32, 0.05f32), (20, 0.05), (21, 0.21)] {
            data.extend(e.to_le_bytes());
            data.extend(0u32.to_le_bytes());
            data.extend(error.to_le_bytes());
            data.extend(0.10f32.to_le_bytes());
        }
        for d in [N_EMBD, FF_EXP, N_EMBD, FF_EXP, FF_EXP, N_EMBD]
            .into_iter()
            .chain([r; 9])
        {
            data.extend(0.001f32.to_le_bytes());
            data.extend((0..d * r).map(|i| (i * 73 + i / 13) as u8));
        }
        data.extend(Sha256::digest(&data));
        data
    }

    pub(crate) fn bank() -> Bank {
        Bank::parse(fixture(16), Some([7; 32])).unwrap()
    }

    #[test]
    fn strict_fast_turbo_strict() {
        let b = bank();
        assert!(!b.allows(0, 20, 0.01));
        b.set_mode(Some(false));
        assert!(b.allows(0, 20, 0.09));
        assert!(!b.allows(0, 20, 0.10));
        b.set_mode(Some(true));
        assert!(b.allows(0, 20, 1.0));
        for w in [0.0, -0.01, 1.1, f32::NAN, f32::INFINITY] {
            assert!(!b.allows(0, 20, w));
        }
        assert!(!b.allows(0, 21, 0.01));
        assert!(!b.allows(1, 20, 0.01));
        b.set_mode(None);
        assert!(!b.allows(0, 20, 0.01));
    }

    #[test]
    fn malformed_certificates_and_stale_files_fail_closed() {
        let data = fixture(16);
        assert!(Bank::parse(data.clone(), Some([8; 32])).is_none());
        assert!(Bank::parse(data[..data.len() - 1].to_vec(), None).is_none());
        let mut bad = data.clone();
        bad[HEADER + 8] ^= 1;
        assert!(Bank::parse(bad, None).is_none());
        for (i, val) in [
            (40, 17u32),
            (44, u32::MAX),
            (48, u32::MAX),
            (HEADER, KEYS as u32),
            (HEADER + 4, 1),
            (HEADER + 8, f32::NAN.to_bits()),
            (HEADER + 12, 1f32.to_bits()),
            (HEADER + 16, 0),
            (HEADER + 48, f32::INFINITY.to_bits()),
        ] {
            let mut bad = data[..data.len() - 32].to_vec();
            bad[i..i + 4].copy_from_slice(&val.to_le_bytes());
            bad.extend(Sha256::digest(&bad));
            assert!(Bank::parse(bad, None).is_none(), "offset {i}");
        }
    }

    #[test]
    fn full_geometry_both_ranks_bitwise() {
        for r in [16, 32] {
            let b = Bank::parse(fixture(r), None).unwrap();
            let x: Vec<_> = (0..N_EMBD).map(|i| (i as f32).sin()).collect();
            let mut y = vec![0.0; N_EMBD];
            let mut reference = y.clone();
            b.run(20, &x, &mut reference, true);
            b.evaluate(20, &x, &mut y);
            assert!(y.iter().any(|&v| v != 0.0));
            assert!(y
                .iter()
                .zip(reference)
                .all(|(a, b)| a.is_finite() && a.to_bits() == b.to_bits()));
            let bytes = 84 + 40 * (7680 * r + 24) + 6800 * (28 + 3 * r * r) + INDEX_BYTES + 4096;
            assert!(bytes < LIMIT);
        }
    }
}
