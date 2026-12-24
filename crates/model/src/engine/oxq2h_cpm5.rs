//! Layer-major MiniCPM5 expert archive. Record fingerprints bind both the
//! checkpoint and the slot so swapping two valid records fails validation.
use oxq2h::{Coding, Expert, Profile, Rank, Weights};
use sha2::{Digest, Sha256};
use std::{
    io::{Seek, Write},
    path::Path,
};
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

fn matrix<const EMBED: usize, const FF: usize, const EXPERTS: usize>(
    g: &gguf::Gguf,
    l: usize,
    e: usize,
    name: &str,
) -> Result<Vec<f32>> {
    let t = g
        .header
        .tensor(&format!("blk.{l}.ffn_{name}_exps.weight"))
        .ok_or("missing expert tensor")?;
    let (k, n) = if name == "down" {
        (FF, EMBED)
    } else {
        (EMBED, FF)
    };
    if t.shape != [k as u64, n as u64, EXPERTS as u64] {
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
    pack_inner(
        model, output, profile, coding, threads, layers, diagonal, None,
    )
}
pub fn pack_calibrated(model: &Path, output: &Path, threads: usize, h: &Path) -> Result<()> {
    pack_inner(
        model,
        output,
        Profile::Cpm25,
        Coding::Trellis,
        threads,
        27,
        None,
        Some(h),
    )
}
#[allow(clippy::too_many_arguments)]
fn pack_inner(
    model: &Path,
    output: &Path,
    profile: Profile,
    coding: Coding,
    threads: usize,
    layers: usize,
    diagonal: Option<&[f32]>,
    h: Option<&Path>,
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
    let moments = h.map(|p| read_moments(p, &sha)).transpose()?;
    let mut file = std::fs::File::create_new(output).map_err(|e| e.to_string())?;
    file.write_all(if h.is_some() { b"OXQ5H02\0" } else { MAGIC })
        .map_err(|e| e.to_string())?;
    for l in 1..=layers {
        let start = std::time::Instant::now();
        let at = file.stream_position().map_err(|e| e.to_string())?;
        let size = moments.as_ref().map_or(0, |m| m[l - 1].samples.len());
        let mut native = vec![0.; size];
        let mut candidate = vec![0.; size];
        let encode = |e: usize| -> Result<(Vec<u8>, Option<oxq2h::Quality>)> {
            let gate = matrix::<D, F, E>(&g, l, e, "gate")?;
            let up = matrix::<D, F, E>(&g, l, e, "up")?;
            let mut down = matrix::<D, F, E>(&g, l, e, "down")?;
            if let Some(h) = diagonal {
                let offset = ((l - 1) * E + e) * F;
                prune_dead(&mut down, &h[offset..offset + F])?;
            }
            let weights = Weights {
                k: D,
                up: &up,
                gate: Some(&gate),
                down: &down,
            };
            if let Some(layers) = &moments {
                let layer = &layers[l - 1];
                let tag = fingerprint(&sha, (l - 1) * E + e);
                for profile in [Profile::Cpm25, Profile::Cpm31] {
                    let (bytes, q) =
                        weights.calibrated(profile, tag, &layer.diag, &layer.samples)?;
                    eprintln!(
                        "layer={l} expert={e} {profile:?} SQNR={:?} KL={}",
                        q.sqnr, q.kl
                    );
                    if q.accepts(8., 0.01) {
                        return Ok((bytes, Some(q)));
                    }
                    if profile == Profile::Cpm31 {
                        return Ok((tag.to_vec(), Some(q)));
                    }
                }
                unreachable!()
            }
            weights
                .pack_coded(
                    profile,
                    Rank::Product,
                    fingerprint(&sha, (l - 1) * E + e),
                    coding,
                    |_, _, _, _| None,
                )
                .map(|b| (b, None))
                .map_err(String::from)
        };
        for first in (0..E).step_by(threads) {
            std::thread::scope(|scope| -> Result<()> {
                let tasks = (first..E.min(first + threads))
                    .map(|e| scope.spawn(move || encode(e)))
                    .collect::<Vec<_>>();
                for (index, task) in tasks.into_iter().enumerate() {
                    let (bytes, q) = task.join().map_err(|_| "worker failed")??;
                    if let (Some(q), Some(layers)) = (q, &moments) {
                        let routes = &layers[l - 1].routes;
                        let y = if bytes.len() == 32 {
                            &q.reference
                        } else {
                            &q.candidate
                        };
                        for (t, route) in routes.as_chunks::<E>().0.iter().enumerate() {
                            let weight = route[first + index];
                            if weight == 0. {
                                continue;
                            }
                            for j in t * D..(t + 1) * D {
                                native[j] += weight * q.reference[j];
                                candidate[j] += weight * y[j];
                            }
                        }
                    }
                    file.write_all(&(bytes.len() as u32).to_le_bytes())
                        .and_then(|_| file.write_all(&bytes))
                        .map_err(|e| e.to_string())?;
                }
                Ok(())
            })?;
        }
        if size != 0 {
            let kl = oxq2h::layer_kl(&native, &candidate, D)?;
            eprintln!("layer={l} routed KL={kl}");
            if kl > 0.01 {
                file.set_len(at)
                    .and_then(|_| file.seek(std::io::SeekFrom::Start(at)))
                    .map_err(|e| e.to_string())?;
                for e in 0..E {
                    file.write_all(&32u32.to_le_bytes())
                        .and_then(|_| file.write_all(&fingerprint(&sha, (l - 1) * E + e)))
                        .map_err(|e| e.to_string())?;
                }
            }
        }
        eprintln!("layer {l}: {:.3}s", start.elapsed().as_secs_f64());
    }
    Ok(())
}

type Records<'a> = Vec<Option<Expert<'a>>>;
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
    pub(super) fn expert(&self, l: usize, e: usize) -> Option<&Expert<'_>> {
        self.borrow_dependent()[(l - 1) * E + e].as_ref()
    }
}
fn parse<'a>(map: &'a [u8], sha: &str) -> Result<Records<'a>> {
    let mixed = map.starts_with(b"OXQ5H02\0");
    let mut bytes = map
        .strip_prefix(if mixed { b"OXQ5H02\0" } else { MAGIC })
        .ok_or("invalid MiniCPM5 archive")?;
    let mut records = Vec::<Option<Expert>>::with_capacity(E * 27);
    for i in 0..E * 27 {
        let (size, rest) = bytes.split_first_chunk::<4>().ok_or("short size")?;
        let (record, tail) = rest
            .split_at_checked(u32::from_le_bytes(*size) as usize)
            .ok_or("short record")?;
        if mixed && record == fingerprint(sha, i) {
            records.push(None);
            bytes = tail;
            continue;
        }
        let expert = Expert::open(record, fingerprint(sha, i))?;
        if expert.shape() != (D, F)
            || !expert.is_swiglu()
            || expert.coding() == Coding::Legacy
            || (mixed
                && (expert.coding() != Coding::Trellis
                    || !matches!(expert.profile(), Profile::Cpm25 | Profile::Cpm31)))
            || !mixed
                && records.first().and_then(Option::as_ref).is_some_and(|x| {
                    x.profile() != expert.profile() || x.coding() != expert.coding()
                })
        {
            return Err("incompatible expert".into());
        }
        records.push(Some(expert));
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

const OXH: &[u8; 4] = b"OXH1";
#[derive(Default)]
pub(super) struct Moments {
    sum: Vec<f64>,
    samples: Vec<f32>,
    routes: Vec<f32>,
    count: u64,
}
impl Moments {
    pub(super) fn observe(&mut self, ts: &super::ThreadState, width: usize) {
        let x = &ts.xn[..width];
        self.sum.resize(width, 0.);
        for (a, &v) in self.sum.iter_mut().zip(x) {
            *a += f64::from(v).powi(2)
        }
        if self.count < 8 {
            self.samples.extend_from_slice(x);
            let mut route = [0.; E];
            for (&id, &w) in ts.ids[..ts.k_eff].iter().zip(&ts.w) {
                route[id as usize] = w
            }
            self.routes.extend_from_slice(&route);
        }
        self.count += 1;
    }
}
impl super::Engine<'_> {
    pub fn start_moments(&mut self) -> Result<()> {
        if !self.cpm_shape() {
            return Err("expected MiniCPM5 MoE dimensions".into());
        }
        self.set_moe_fused(true);
        self.moments = Some(std::sync::Mutex::new(
            (0..27).map(|_| Moments::default()).collect(),
        ));
        Ok(())
    }
    pub fn save_moments(&self, path: &Path) -> Result<()> {
        let mut bytes = OXH.to_vec();
        let sha = &self.ws.info.model_sha256;
        if sha.len() != 64 {
            return Err("missing model digest".into());
        }
        bytes.extend_from_slice(sha.as_bytes());
        for layer in self
            .moments
            .as_ref()
            .ok_or("capture disabled")?
            .lock()
            .unwrap()
            .iter()
        {
            if layer.count == 0 {
                return Err("no routed CPU activations for layer".into());
            }
            let diag: Vec<f32> = layer
                .sum
                .iter()
                .map(|x| (x / layer.count as f64) as f32)
                .collect();
            if diag.iter().any(|v| !v.is_finite() || *v < 0.) || diag.iter().all(|&v| v == 0.) {
                return Err("invalid calibration Hessian".into());
            }
            bytes.extend_from_slice(&(layer.samples.len() as u32).to_le_bytes());
            for x in diag
                .into_iter()
                .chain(layer.samples.iter().copied())
                .chain(layer.routes.iter().copied())
            {
                if !x.is_finite() {
                    return Err("invalid calibration sample".into());
                }
                bytes.extend_from_slice(&x.to_le_bytes())
            }
        }
        write_atomic_new(path, &bytes)
    }
}
fn write_atomic_new(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::io::Write;
    let dir = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let pid = std::process::id();
    let base = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("oxe-tmp");
    let mut tmp = None;
    for attempt in 0..64u32 {
        let candidate = dir.join(format!(".{base}.tmp.{pid}.{attempt}"));
        match std::fs::File::create_new(&candidate) {
            Ok(f) => {
                tmp = Some((candidate, f));
                break;
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(e.to_string()),
        }
    }
    let (tmp_path, mut file) = tmp.ok_or_else(|| "unable to create temporary file".to_string())?;
    let res = file
        .write_all(bytes)
        .and_then(|()| file.sync_all())
        .and_then(|()| std::fs::hard_link(&tmp_path, path));
    let _ = std::fs::remove_file(&tmp_path);
    res.map_err(|e| e.to_string())
}
struct Layer {
    diag: Vec<f32>,
    samples: Vec<f32>,
    routes: Vec<f32>,
}
fn read_moments(path: &Path, sha: &str) -> Result<Vec<Layer>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path).map_err(|e| e.to_string())?;
    let mut header = [0; 68];
    f.read_exact(&mut header).map_err(|e| e.to_string())?;
    if &header[..4] != OXH || &header[4..] != sha.as_bytes() {
        return Err("OXH identity".into());
    }
    let mut result = Vec::new();
    for _ in 0..27 {
        let mut len = [0; 4];
        f.read_exact(&mut len).map_err(|e| e.to_string())?;
        let n = u32::from_le_bytes(len) as usize;
        if !(D..=8 * D).contains(&n) || !n.is_multiple_of(D) {
            return Err("OXH shape".into());
        }
        let mut data = vec![0; 4 * (D + n + n / D * E)];
        f.read_exact(&mut data).map_err(|e| e.to_string())?;
        let mut h: Vec<_> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&x| f32::from_le_bytes(x))
            .collect();
        if h.iter().any(|v| !v.is_finite())
            || h[..D].iter().any(|&v| v < 0.)
            || h[..D].iter().all(|&v| v == 0.)
        {
            return Err("OXH value".into());
        }
        let routes = h.split_off(D + n);
        if routes
            .as_chunks::<E>()
            .0
            .iter()
            .any(|r| r.iter().any(|&v| v < 0.) || r.iter().all(|&v| v == 0.))
        {
            return Err("invalid OXH routes".into());
        }
        let samples = h.split_off(D);
        result.push(Layer {
            diag: h,
            samples,
            routes,
        });
    }
    if f.read(&mut [0]).map_err(|e| e.to_string())? != 0 {
        return Err("trailing OXH data".into());
    }
    Ok(result)
}

#[test]
fn native_fallback_is_bound_to_layer_and_model() {
    let mut data = b"OXQ5H02\0".to_vec();
    for i in 0..27 * E {
        data.extend_from_slice(&32u32.to_le_bytes());
        data.extend_from_slice(&fingerprint("a", i));
    }
    assert!(parse(&data, "a").unwrap().iter().all(Option::is_none));
    assert!(parse(&data, "b").is_err());
    data[12] ^= 1;
    assert!(parse(&data, "a").is_err());
}

#[test]
#[cfg_attr(not(target_arch = "aarch64"), ignore = "requires ARM kernels")]
fn wave7_mini_calibration() -> std::result::Result<(), Box<dyn std::error::Error>> {
    use crate::weights::{Backing, LoadOptions, Verify};
    let dir = tempfile::tempdir()?;
    let path = dir.path().join("tiny.gguf");
    crate::testkit::mini_minicpm5_mixed_model(&path);
    let loaded = crate::load::open(
        &path,
        1,
        256,
        &LoadOptions {
            backing: Backing::Anon,
            verify: Verify::None,
            ..Default::default()
        },
    )?;
    let pool = sched::Pool::new(&[0], std::time::Duration::from_micros(50))?;
    let mut eng = super::Engine::new(
        &loaded.plan,
        &loaded.ws,
        super::EngineConfig {
            n_ctx: 256,
            logits: true,
            trace: false,
            profile: false,
        },
    )?;
    eng.set_moe_fused(true);
    eng.moments = Some(std::sync::Mutex::new(vec![
        Moments::default(),
        Moments::default(),
    ]));
    for token in [2, 7, 12, 9] {
        eng.step(&pool, token);
    }
    let layers = eng.moments.take().unwrap().into_inner().unwrap();
    assert!(layers.iter().all(|v| v.count == 4));
    let m = &layers[0];
    let diag: Vec<_> = m.sum.iter().map(|a| (a / 4.) as f32).collect();
    assert!(diag.iter().any(|&v| v > 0.));
    let e = m.routes[..8].iter().position(|&v| v > 0.).unwrap();
    let g = gguf::Gguf::open(&path)?;
    let load = |name| matrix::<256, 256, 8>(&g, 1, e, name);
    let (gate, up, down) = (load("gate")?, load("up")?, load("down")?);
    let w = Weights {
        k: 256,
        gate: Some(&gate),
        up: &up,
        down: &down,
    };
    let (bytes, q) = w.calibrated(Profile::Cpm25, [0; 32], &diag, &m.samples)?;
    let expert = Expert::open(&bytes, [0; 32])?;
    assert_eq!(expert.forward_fp32(&m.samples)?, q.candidate);
    assert!(q.kl.is_finite());
    eprintln!(
        "mini expert SQNR {:?} KL {} accepted {}",
        q.sqnr,
        q.kl,
        q.accepts(8., 0.01)
    );
    Ok(())
}

/// Diagonal of the empirical second moment in FITQ input coordinates.
/// Rotating the original diagonal alone would erase within-block anisotropy.
pub fn fitq_curvature(path: &Path, sha: &str) -> Result<Vec<Vec<f32>>> {
    read_moments(path, sha)?
        .into_iter()
        .map(|layer| {
            let mut diagonal = vec![0f64; D];
            for sample in layer.samples.as_chunks::<D>().0 {
                let mut rotated: Vec<_> = sample.iter().map(|&x| x as f64).collect();
                fitq::rotation::hadamard(&mut rotated, 128).map_err(|e| e.to_string())?;
                for (sum, x) in diagonal.iter_mut().zip(rotated) {
                    *sum += x * x
                }
            }
            let count = (layer.samples.len() / D) as f64;
            Ok(diagonal.into_iter().map(|v| (v / count) as f32).collect())
        })
        .collect()
}
