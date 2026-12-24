//! Layer-major MiniCPM5 expert archive. Record fingerprints bind both the
//! checkpoint and the slot so swapping two valid records fails validation.
use oxq2h::{Coding, Expert, Profile, Rank, Weights};
use sha2::{Digest, Sha256};
use std::{io::Write, path::Path};
const MAGIC: &[u8; 8] = b"OXQ5H01\0";
const D: usize = 2048;
const F: usize = 512;
const E: usize = 160;
type Result<T> = std::result::Result<T, String>;
fn fingerprint(sha: &str, i: usize) -> [u8; 32] {
    Sha256::new()
        .chain_update(sha)
        .chain_update((i as u64).to_le_bytes())
        .finalize()
        .into()
}

fn matrix(g: &gguf::Gguf, l: usize, e: usize, name: &str) -> Result<Vec<f32>> {
    let t = g
        .header
        .tensor(&format!("blk.{l}.ffn_{name}_exps.weight"))
        .ok_or("missing expert tensor")?;
    let (k, n) = if name == "down" { (F, D) } else { (D, F) };
    if t.shape != [k as u64, n as u64, E as u64] {
        return Err("unexpected expert dimensions".into());
    }
    let ty = crate::desc::qtype(t.ty).ok_or("unsupported expert type")?;
    let rb = ty.row_bytes(k);
    let mut a = vec![0.; k * n];
    let bytes = g
        .tensor_data(t)
        .get(e * n * rb..(e + 1) * n * rb)
        .ok_or("short expert tensor")?;
    for (row, out) in bytes.chunks_exact(rb).zip(a.chunks_exact_mut(k)) {
        kernels_sys::dequantize_row(ty, row, out);
    }
    if name != "down" {
        return Ok(a);
    }
    let mut b = vec![0.; k * n];
    for j in 0..n {
        for i in 0..k {
            b[i * n + j] = a[j * k + i];
        }
    }
    Ok(b)
}

pub fn pack(
    model: &Path,
    output: &Path,
    profile: Profile,
    coding: Coding,
    threads: usize,
    layers: usize,
) -> Result<()> {
    pack_with_diagonal(model, output, profile, coding, threads, layers, None)
}

// Exact zero on the calibrated Hessian diagonal means the intermediate
// neuron was inactive throughout calibration. Never infer deadness from a
// small positive value. Keep original dimensions in the archive.
fn prune_dead(down: &mut [f32], diagonal: &[f32]) -> Result<()> {
    if diagonal.len() != F
        || down.len() != F * D
        || diagonal.iter().any(|&x| !x.is_finite() || x < 0.)
        || diagonal.iter().all(|&x| x == 0.)
    {
        return Err("invalid Hessian diagonal".into());
    }
    for (row, &h) in down.as_chunks_mut::<D>().0.iter_mut().zip(diagonal) {
        if h == 0. {
            row.fill(0.)
        }
    }
    Ok(())
}

pub fn pack_with_diagonal(
    model: &Path,
    output: &Path,
    profile: Profile,
    coding: Coding,
    threads: usize,
    layers: usize,
    diagonal: Option<&[f32]>,
) -> Result<()> {
    if !(1..=32).contains(&threads) || !(1..=27).contains(&layers) {
        return Err("expected threads 1..32 and layers 1..27".into());
    }
    if diagonal.is_some_and(|v| v.len() != layers * E * F) {
        return Err("Hessian dimensions".into());
    }
    let g = gguf::Gguf::open(model).map_err(|e| e.to_string())?;
    if g.header.architecture() != Some("minicpm5_moe") {
        return Err("expected MiniCPM5 MoE".into());
    }
    let sha = crate::weights::model_sha256_opt(model, &crate::weights::cache_dir(None)?, false)?;
    let mut file = std::fs::File::create_new(output).map_err(|e| e.to_string())?;
    file.write_all(MAGIC).map_err(|e| e.to_string())?;
    for l in 1..=layers {
        let start = std::time::Instant::now();
        let encode = |e: usize| -> Result<Vec<u8>> {
            let gate = matrix(&g, l, e, "gate")?;
            let up = matrix(&g, l, e, "up")?;
            let mut down = matrix(&g, l, e, "down")?;
            if let Some(h) = diagonal {
                let offset = ((l - 1) * E + e) * F;
                prune_dead(&mut down, &h[offset..offset + F])?;
            }
            Weights {
                k: D,
                up: &up,
                gate: Some(&gate),
                down: &down,
            }
            .pack_coded(
                profile,
                Rank::Product,
                fingerprint(&sha, (l - 1) * E + e),
                coding,
                |_, _, _, _| None,
            )
            .map_err(String::from)
        };
        for first in (0..E).step_by(threads) {
            std::thread::scope(|scope| -> Result<()> {
                let tasks = (first..E.min(first + threads))
                    .map(|e| scope.spawn(move || encode(e)))
                    .collect::<Vec<_>>();
                for task in tasks {
                    let bytes = task.join().map_err(|_| "worker failed")??;
                    file.write_all(&(bytes.len() as u32).to_le_bytes())
                        .and_then(|_| file.write_all(&bytes))
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            })?;
        }
        eprintln!("layer {l}: {:.3}s", start.elapsed().as_secs_f64());
    }
    Ok(())
}

type Records<'a> = Vec<Expert<'a>>;
self_cell::self_cell! {
    pub(super) struct Store {
        owner: memmap2::Mmap,
        #[covariant]
        dependent: Records,
    }
}
impl Store {
    pub(super) fn open(path: &Path, sha: &str) -> Result<Self> {
        let file = std::fs::File::open(path).map_err(|e| e.to_string())?;
        let meta = file.metadata().map_err(|e| e.to_string())?;
        if !meta.is_file() {
            return Err("expert store must be a regular file".into());
        }
        if meta.len() > 6u64 << 30 {
            return Err("oversized expert store".into());
        }
        // Decode to anonymous storage on the sidecar filesystem, never a
        // multi-GiB heap allocation. Verify before exposing the mapping.
        let file = if path.extension().is_some_and(|x| x == "oxq2z") {
            let parent = path
                .parent()
                .filter(|p| !p.as_os_str().is_empty())
                .unwrap_or(Path::new("."));
            let mut dst = tempfile::tempfile_in(parent).map_err(|e| e.to_string())?;
            oxez::trellis::unpack(file, &mut dst, 6u64 << 30).map_err(|e| e.to_string())?;
            dst
        } else {
            file
        };
        // SAFETY: the archive is immutable for its lifetime, like the GGUF.
        // Packer uses create_new so it never truncates a mapped archive.
        let map = unsafe { memmap2::Mmap::map(&file) }.map_err(|e| e.to_string())?;
        #[cfg(unix)]
        map.advise(memmap2::Advice::Sequential)
            .map_err(|e| e.to_string())?;
        let store = Self::try_new(map, |map| parse(map, sha))?;
        #[cfg(unix)]
        store
            .borrow_owner()
            .advise(memmap2::Advice::Random)
            .map_err(|e| e.to_string())?;
        Ok(store)
    }
    pub(super) fn expert(&self, l: usize, e: usize) -> &Expert<'_> {
        &self.borrow_dependent()[(l - 1) * E + e]
    }
}
fn parse<'a>(map: &'a [u8], sha: &str) -> Result<Records<'a>> {
    let mut bytes = map.strip_prefix(MAGIC).ok_or("invalid MiniCPM5 archive")?;
    let mut records = Vec::<Expert>::with_capacity(E * 27);
    for i in 0..E * 27 {
        let (size, rest) = bytes.split_first_chunk::<4>().ok_or("short size")?;
        let (record, tail) = rest
            .split_at_checked(u32::from_le_bytes(*size) as usize)
            .ok_or("short record")?;
        let expert = Expert::open(record, fingerprint(sha, i))?;
        if expert.shape() != (D, F)
            || !expert.is_swiglu()
            || expert.coding() == Coding::Legacy
            || records
                .first()
                .is_some_and(|x| x.profile() != expert.profile() || x.coding() != expert.coding())
        {
            return Err("incompatible expert".into());
        }
        records.push(expert);
        bytes = tail;
    }
    if !bytes.is_empty() {
        return Err("trailing data".into());
    }
    Ok(records)
}

#[test]
fn archive_rejects_damage_and_slot_swaps() {
    let data = [1.; 16];
    let tag = fingerprint("a", 0);
    let mut record = Weights {
        k: 16,
        up: &data,
        gate: Some(&data),
        down: &data,
    }
    .pack(Profile::Cpm31, Rank::Sum, tag)
    .unwrap();
    assert!(Expert::open(&record, tag).is_ok());
    assert!(Expert::open(&record, fingerprint("a", 1)).is_err());
    assert!(Expert::open(&record, fingerprint("b", 0)).is_err());
    record[60] ^= 1;
    assert!(Expert::open(&record, tag).is_err());
    assert!(parse(MAGIC, "a").is_err());
    assert!(parse(&[0; 20], "a").is_err());
}

#[test]
fn zero_curvature_prunes_only_dead_rows() {
    let mut rows = vec![1.; F * D];
    let mut diagonal = [f32::MIN_POSITIVE; F];
    diagonal[1] = 0.;
    prune_dead(&mut rows, &diagonal).unwrap();
    assert!(rows[D..2 * D].iter().all(|&x| x == 0.));
    assert_eq!(rows.iter().filter(|&&x| x != 0.).count(), (F - 1) * D);
    diagonal[0] = f32::NAN;
    assert!(prune_dead(&mut rows, &diagonal).is_err());
}

#[test]
fn trellis_expert_survives_entropy_archive() {
    let data: Vec<f32> = (0..16 * 96).map(|i| (i % 17) as f32 - 8.).collect();
    let tag = fingerprint("test", 1);
    let record = Weights {
        k: 16,
        up: &data,
        gate: Some(&data),
        down: &data,
    }
    .pack_coded(
        Profile::Cpm15,
        Rank::Product,
        tag,
        Coding::Trellis,
        |_, _, _, _| None,
    )
    .unwrap();
    let digest: [u8; 32] = Sha256::digest(&record).into();
    let mut compressed = Vec::new();
    assert_eq!(
        oxez::trellis::pack(&record[..], &mut compressed).unwrap(),
        digest
    );
    let mut restored = Vec::new();
    assert_eq!(
        oxez::trellis::unpack(&compressed[..], &mut restored, record.len() as u64).unwrap(),
        digest
    );
    assert_eq!(record, restored);
    let expert = Expert::open(&restored, tag).unwrap();
    assert_eq!(expert.shape(), (16, 96));
    assert_eq!(expert.coding(), Coding::Trellis);
}
