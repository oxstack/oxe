// SPDX-License-Identifier: MIT
//! CPU pool calibration. Profiles can only select prefixes of the legal
//! default teams supplied by the placement policy.
// Match the single-row witness on Apple Silicon. The ordinary dense
// four-row kernel can accumulate Q4_K minima in a different order.
#[cfg(target_os = "macos")]
use kernels_sys::gemm_mmid_raw as calibration_gemm;
#[cfg(not(target_os = "macos"))]
use kernels_sys::gemm_raw as calibration_gemm;
use kernels_sys::{gemv, quantize_act, repack, QType};
use sha2::{Digest, Sha256};
use std::{
    fs,
    io::{self, Read, Write},
    path::Path,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const ROW: usize = 8 * 144;
const K: usize = 2048;
fn rotation(llc: usize) -> Option<usize> {
    let n = llc
        .checked_mul(4)?
        .checked_add(1)?
        .div_ceil(ROW * 8)
        .checked_mul(ROW * 8)?;
    (llc > 0 && n <= 512 << 20).then_some(n)
}
#[cfg(target_os = "macos")]
fn apple_property(key: &str) -> Option<String> {
    let out = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", key])
        .output()
        .ok()?;
    let value = std::str::from_utf8(&out.stdout).ok()?.trim();
    (out.status.success() && !value.is_empty()).then(|| value.to_owned())
}

#[cfg(target_os = "macos")]
fn llc(_: usize) -> Option<usize> {
    // Use the largest reported cluster cache. Avoid one subprocess per CPU.
    static SIZE: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    *SIZE.get_or_init(|| {
        [
            "hw.perflevel0.l2cachesize",
            "hw.perflevel1.l2cachesize",
            "hw.l3cachesize",
        ]
        .into_iter()
        .filter_map(|key| apple_property(key)?.parse().ok())
        .max()
    })
}

#[cfg(not(target_os = "macos"))]
fn llc(cpu: usize) -> Option<usize> {
    (0..16)
        .filter_map(|i| {
            let s = fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{cpu}/cache/index{i}/size"
            ))
            .ok()?;
            let s = s.trim();
            let (size, m) = if let Some(s) = s.strip_suffix('K') {
                (s, 1024)
            } else {
                (s.strip_suffix('M')?, 1 << 20)
            };
            size.parse::<usize>().ok()?.checked_mul(m)
        })
        .max()
}
fn exact(a: &[f32], b: &[f32]) -> bool {
    !a.is_empty()
        && a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.is_finite() && x.to_bits() == y.to_bits())
}
// Only the 3.5-bit overlay changes the representation of Q4_K here.
// Require both directional agreement and >= 15 dB signal-to-error power.
fn overlay_quality(a: &[f32], b: &[f32]) -> bool {
    if a.is_empty() || a.len() != b.len() {
        return false;
    }
    let (mut signal, mut power, mut dot, mut noise) = (0f64, 0f64, 0f64, 0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        signal += x * x;
        power += y * y;
        dot += x * y;
        noise += (x - y) * (x - y);
    }
    signal.is_finite()
        && power.is_finite()
        && signal > 0.
        && power > 0.
        && dot >= 0.985 * (signal * power).sqrt()
        && noise * 10f64.powf(1.5) <= signal
}
#[test]
fn lossy_overlay_checks_direction_and_magnitude() {
    let y = [1., -2., 3.];
    assert!(overlay_quality(&y, &[1.1, -2., 2.9]));
    assert!(!exact(&y, &[1.1, -2., 2.9]));
    for bad in [[0.; 3], [f32::NAN; 3], [2., -4., 6.], [-1., 2., -3.]] {
        assert!(!overlay_quality(&y, &bad));
    }
}
fn choices(n: usize) -> [usize; 3] {
    [n, (n * 3 / 4).max(1), n.div_ceil(2)]
}
fn cached(
    dir: &Path,
    key: &str,
    teams: [usize; 2],
    run: impl FnOnce() -> Result<[usize; 4]>,
) -> Result<[usize; 4]> {
    let path = dir.join(key);
    let record = |a, b, cap, forge| {
        let payload = format!("{key} {a} {b} {cap} {forge}");
        format!("{payload} {:x}\n", Sha256::digest(payload.as_bytes()))
    };
    if fs::symlink_metadata(&path).is_ok_and(|m| m.is_file() && m.len() <= 256) {
        let mut buf = String::new();
        if fs::File::open(&path)?
            .take(257)
            .read_to_string(&mut buf)
            .is_ok()
        {
            for a in choices(teams[0]) {
                for b in choices(teams[1]) {
                    for cap in [4, 8, 16] {
                        for forge in [0, 1] {
                            if buf == record(a, b, cap, forge) {
                                return Ok([a, b, cap, forge]);
                            }
                        }
                    }
                }
            }
        }
    }
    let [a, b, cap, forge] = run()?;
    fs::create_dir_all(dir)?;
    let mut temp = tempfile::NamedTempFile::new_in(dir)?;
    temp.write_all(record(a, b, cap, forge).as_bytes())?;
    temp.as_file().sync_all()?;
    temp.persist(path)?;
    fs::File::open(dir)?.sync_all()?;
    Ok([a, b, cap, forge])
}
fn measure(weights: &[u8], team: &[usize], width: usize) -> Result<usize> {
    if let Some(n) = measure_team(weights, team, width, false)? {
        return Ok(n);
    }
    // GEMM can accumulate in a different order from single-row GEMV.
    // Calibrate placement only, using an independently verified four-lane
    // projection if no GEMM team matches. Never install a different kernel.
    if width == 4 {
        eprintln!("tune: no exact GEMM team, testing four-lane GEMV for prefill placement");
        if let Some(n) = measure_team(weights, team, width, true)? {
            return Ok(n);
        }
    }
    Err(format!("no exact team for width {width}").into())
}

fn measure_team(
    weights: &[u8],
    team: &[usize],
    width: usize,
    lanes: bool,
) -> Result<Option<usize>> {
    if !matches!(width, 1 | 4) || weights.is_empty() || !weights.len().is_multiple_of(8 * ROW) {
        return Err("invalid calibration panel".into());
    }
    let ty = QType::Q4K;
    let rows = weights.len() / ROW;
    let acts: Vec<_> = (0..width)
        .map(|lane| {
            let mut a = vec![0; ty.act().bytes(K)];
            let x: Vec<_> = (0..K)
                .map(|i| ((i * 17 + lane * 13) % 127) as f32 - 63.)
                .collect();
            quantize_act(ty.act(), &x, &mut a);
            a
        })
        .collect();
    let mut gold = vec![0.; width * rows];
    for (a, y) in acts.iter().zip(gold.chunks_exact_mut(rows)) {
        gemv(ty, K, y, weights, a);
    }
    let mut interleaved = vec![0; 4 * acts[0].len()];
    if width == 4 && !lanes {
        let inputs = std::array::from_fn(|i| acts[i].as_ptr());
        // SAFETY: quantized four complete rows and reserved their combined extent.
        unsafe {
            kernels_sys::interleave_rows4_raw(ty.act(), &inputs, interleaved.as_mut_ptr(), K);
        }
    }
    let mut winner = None;
    let mut out = vec![0.; gold.len()];
    for threads in choices(team.len()) {
        let mut times = [0u128; 3];
        let chunk = (rows / 8).div_ceil(threads) * 8;
        for (turn, time) in times.iter_mut().enumerate() {
            let start = Instant::now();
            {
                let inter = &interleaved;
                let inputs = &acts;
                std::thread::scope(|scope| -> io::Result<()> {
                    let mut jobs = Vec::new();
                    for (i, y) in out.chunks_mut(chunk * width).enumerate() {
                        let cpu = team[(i + turn) % threads];
                        let w = &weights[i * chunk * ROW..];
                        jobs.push(std::thread::Builder::new().spawn_scoped(scope, move || {
                            sched::pin_current_thread(cpu)?;
                            if width == 1 {
                                gemv(ty, K, y, w, &inputs[0]);
                            } else if lanes {
                                let n = y.len() / 4;
                                let mut rows = y.chunks_exact_mut(n);
                                let outputs: [_; 4] =
                                    std::array::from_fn(|_| rows.next().unwrap().as_mut_ptr());
                                let acts: [_; 4] = std::array::from_fn(|i| inputs[i].as_ptr());
                                // SAFETY: four disjoint n-element destinations, four full
                                // Q8_K rows and n complete repacked rows in groups of eight.
                                if !unsafe {
                                    kernels_sys::gemv_lanes_raw(
                                        ty,
                                        K,
                                        &outputs,
                                        w.as_ptr(),
                                        &acts,
                                        n,
                                    )
                                } {
                                    y.fill(f32::NAN);
                                }
                            } else {
                                let n = y.len() / 4;
                                // SAFETY: chunks are disjoint four-row slabs, n is a
                                // multiple of eight, and w has at least n full Q4_K rows.
                                // Use the routed GEMM reduction order required by the GEMV witness.
                                unsafe {
                                    calibration_gemm(
                                        ty,
                                        K,
                                        y.as_mut_ptr(),
                                        n,
                                        w.as_ptr(),
                                        inter.as_ptr(),
                                        4,
                                        n,
                                    );
                                }
                            }
                            Ok::<_, io::Error>(())
                        })?);
                    }
                    for job in jobs {
                        job.join()
                            .map_err(|_| io::Error::other("calibration worker failed"))??;
                    }
                    Ok(())
                })?;
            }
            *time = start.elapsed().as_nanos();
            if !out.chunks(chunk * width).enumerate().all(|(i, slab)| {
                let n = slab.len() / width;
                slab.chunks_exact(n)
                    .enumerate()
                    .all(|(lane, part)| exact(&gold[lane * rows + i * chunk..][..n], part))
            }) {
                *time = u128::MAX;
                break;
            }
        }
        if !times.contains(&u128::MAX) {
            times.sort_unstable();
            winner = Some(winner.map_or((times[1], threads), |old| {
                std::cmp::min(old, (times[1], threads))
            }));
        }
    }
    Ok(winner.map(|(_, threads)| threads))
}
// Rotate complete 256-row slabs. Every candidate visits every slab,
// including the last partial panel. A full sweep separates any two visits.
fn projection_trials(w: &[u8]) -> Result<(usize, usize)> {
    let ty = QType::Q4K;
    let acts: Vec<_> = (0..16)
        .map(|l| {
            let x: Vec<_> = (0..K)
                .map(|i| ((i * 13 + l * 37) % 127) as f32 - 63.)
                .collect();
            let mut a = vec![0; ty.act().bytes(K)];
            quantize_act(ty.act(), &x, &mut a);
            a
        })
        .collect();
    let inputs: Vec<_> = acts.iter().map(|x| x.as_ptr()).collect();
    let mut out = vec![0.; 256 * 16];
    if w.is_empty() || w.len() > 512 << 20 || !w.len().is_multiple_of(8 * ROW) {
        return Err("invalid calibration panel".into());
    }
    let mut gold = vec![0.; w.len() / ROW * 16];
    let trial = kernels_sys::forge::q4_trial();
    let mut cost = [0u128; 5];
    let mut valid = [true, true, true, true, trial.is_some()];
    for (panel, reference) in w.chunks(256 * ROW).zip(gold.chunks_mut(256 * 16)) {
        let n = panel.len() / ROW;
        for (a, y) in acts.iter().zip(reference.chunks_exact_mut(n)) {
            gemv(ty, K, y, panel, a);
        }
    }
    for (i, width) in [4, 8, 16, 1, 1].into_iter().enumerate() {
        if !valid[i] {
            continue;
        }
        for (panel, reference) in w.chunks(256 * ROW).zip(gold.chunks(256 * 16)) {
            let n = panel.len() / ROW;
            out[..width * n].fill(f32::NAN);
            let mut destinations = out.chunks_exact_mut(n);
            let outputs: [_; 16] =
                std::array::from_fn(|_| destinations.next().unwrap().as_mut_ptr());
            let start = Instant::now();
            // SAFETY: n complete Q4_K rows, one full Q8_K input per lane
            // and width distinct, writable n-element slices.
            valid[i] = match i {
                3 => {
                    gemv(ty, K, &mut out[..n], panel, &acts[0]);
                    true
                }
                4 => {
                    if let Some(leaf) = trial {
                        unsafe { leaf(out.as_mut_ptr(), panel.as_ptr(), inputs[0], n as i32) };
                        true
                    } else {
                        false
                    }
                }
                _ => unsafe {
                    kernels_sys::gemv_lanes_raw(
                        ty,
                        K,
                        &outputs[..width],
                        panel.as_ptr(),
                        &inputs[..width],
                        n,
                    )
                },
            };
            cost[i] += start.elapsed().as_nanos();
            valid[i] &= exact(&reference[..n * width], &out[..n * width]);
            if !valid[i] {
                break;
            }
        }
    }
    let cap = [4usize, 8, 16]
        .into_iter()
        .enumerate()
        .filter(|(i, _)| valid[*i])
        .min_by_key(|(i, width)| cost[*i] * 16 / (*width as u128))
        .ok_or("no exact verify width")?
        .1;
    Ok((cap, usize::from(valid[4] && valid[3] && cost[4] < cost[3])))
}
fn headroom(bytes: usize) -> Result<()> {
    #[cfg(target_os = "macos")]
    let available = usize::try_from(sched::available_memory()? / 1024)?;
    #[cfg(not(target_os = "macos"))]
    let available = fs::read_to_string("/proc/meminfo")?
        .lines()
        .find_map(|line| {
            line.strip_prefix("MemAvailable:")?
                .split_whitespace()
                .next()?
                .parse::<usize>()
                .ok()
        })
        .unwrap_or(0);
    if available < (bytes * 2 + (512 << 20)) / 1024 {
        return Err("insufficient tuning headroom".into());
    }
    Ok(())
}
pub fn pools(path: &Path, decode: &[usize], prefill: &[usize]) -> Result<[usize; 4]> {
    if !cfg!(all(target_arch = "aarch64", target_os = "linux")) {
        return Err("CPU kernel tuning requires Linux ARM64".into());
    }
    if decode.is_empty() || prefill.is_empty() || decode.len().max(prefill.len()) > 128 {
        return Err("invalid tuning teams".into());
    }
    let cache = std::env::var_os("XDG_CACHE_HOME")
        .map(std::path::PathBuf::from)
        .filter(|p| p.is_absolute())
        .or_else(|| std::env::var_os("HOME").map(|h| Path::new(&h).join(".cache")))
        .ok_or("missing cache root")?
        .join("oxe/tune");
    let max_llc = decode
        .iter()
        .chain(prefill)
        .map(|&cpu| llc(cpu))
        .collect::<Option<Vec<_>>>()
        .and_then(|v| v.into_iter().max())
        .or_else(|| {
            // Some Snapdragon X1 Linux kernels omit sysfs cache size files.
            // Use a conservative rotation budget covering all clusters on known X1 SoCs.
            let dt = fs::read("/sys/firmware/devicetree/base/compatible").ok()?;
            x1_fallback_llc(&dt)
        })
        .ok_or("unknown LLC")?;
    let bytes = rotation(max_llc).ok_or("rotation exceeds tuning budget")?;
    let model = gguf::Gguf::open(path)?;
    let mut hash = Sha256::new();
    // This key selects CPU team sizes only. Bound startup I/O even for
    // unusual GGUF alignments and keep content validation independent.
    let meta = model.file().metadata()?;
    let modified = meta.modified()?.duration_since(std::time::UNIX_EPOCH)?;
    hash.update(b"team-header-v2");
    hash.update(meta.len().to_le_bytes());
    hash.update(modified.as_nanos().to_le_bytes());
    let limit = model.header.data_offset.min(1 << 20);
    io::copy(&mut model.file().take(limit), &mut hash)?;
    let digest = hash.finalize_reset();
    hash.update(digest);
    hash.update([
        kernels_sys::forge::q4_trial().is_some() as u8,
        kernels_sys::forge::enabled() as u8,
        kernels_sys::forge::multi_enabled() as u8,
    ]);
    // Hash device identifiers only. No paths or free-form hardware data
    // are persisted in a profile.
    #[cfg(target_os = "linux")]
    if let Ok(entries) = fs::read_dir("/sys/class/drm") {
        let mut devices: Vec<_> = entries.flatten().map(|e| e.path()).collect();
        devices.sort();
        for dev in devices {
            for name in ["vendor", "device", "revision"] {
                if let Ok(id) = fs::read(dev.join("device").join(name)) {
                    hash.update(id);
                }
            }
        }
    }
    hash.update(format!(
        "v3 {} {} cpu-only {decode:?} {prefill:?} {max_llc}",
        env!("CARGO_PKG_VERSION"),
        std::env::consts::ARCH
    ));
    #[cfg(target_os = "macos")]
    {
        hash.update(b"darwin-cluster-v2");
        hash.update(apple_property("machdep.cpu.brand_string").ok_or("unknown CPU")?);
        hash.update(apple_property("kern.osrelease").ok_or("unknown OS")?);
    }
    #[cfg(not(target_os = "macos"))]
    for line in fs::read_to_string("/proc/cpuinfo")?.lines() {
        if matches!(
            line.split(':').next().unwrap_or("").trim(),
            "model name" | "flags" | "Features" | "CPU part" | "CPU implementer" | "CPU revision"
        ) {
            hash.update(line);
        }
    }
    for t in &model.header.tensors {
        hash.update(t.ty.0.to_le_bytes());
    }
    let key = format!("{:x}", hash.finalize());
    cached(&cache, &key, [decode.len(), prefill.len()], || {
        headroom(bytes)?;
        let mut w = Vec::new();
        w.try_reserve_exact(bytes)?;
        for t in &model.header.tensors {
            if t.ty != gguf::GgmlType::Q4_K || t.shape.first() != Some(&2048) {
                continue;
            }
            let data = model.tensor_data(t);
            let size = (bytes - w.len()).min(data.len()) / (ROW * 8) * (ROW * 8);
            if size == 0 {
                continue;
            }
            let off = w.len();
            w.resize(off + size, 0);
            repack(QType::Q4K, data, &mut w[off..], size / ROW, K);
            if w.len() == bytes {
                break;
            }
        }
        if w.len() != bytes {
            return Err("insufficient 2048-column Q4_K panels for LLC rotation".into());
        }
        let (cap, forge) = projection_trials(&w)?;
        Ok([
            measure(&w, decode, 1)?,
            measure(&w, prefill, 4)?,
            cap,
            forge,
        ])
    })
}
#[test]
fn tune_cache_and_witness() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let get = |key, hit: bool| {
        cached(dir.path(), key, [8, 4], || {
            assert!(!hit);
            Ok([6, 2, 8, 0])
        })
    };
    assert_eq!(get("a", false)?, [6, 2, 8, 0]);
    get("a", true)?;
    get("b", false)?;
    fs::write(dir.path().join("a"), "corrupt")?;
    get("a", false)?;
    assert!(!exact(&[1.], &[f32::from_bits(1f32.to_bits() + 1)]));
    assert!(rotation(8 << 20).unwrap() > 32 << 20);
    assert!(rotation(usize::MAX).is_none());
    Ok(())
}

#[test]
#[cfg(target_arch = "aarch64")]
fn tune_verify_panels() {
    let mut raw = crate::testkit::rng_bytes(264 * ROW, 7);
    crate::testkit::fix_scales(QType::Q4K, &mut raw);
    let mut w = vec![0; raw.len()];
    repack(QType::Q4K, &raw, &mut w, 264, K);
    assert!(matches!(projection_trials(&w).unwrap().0, 4 | 8 | 16));
    #[cfg(target_os = "macos")]
    {
        let team = sched::online_allowed_cpus();
        let team = &team[..team.len().min(2)];
        for width in [1, 4] {
            assert!(choices(team.len()).contains(&measure(&w, team, width).unwrap()));
        }
    }
}
pub fn install_forge(on: bool) {
    kernels_sys::forge::use_tuned_q4(on)
}

/// Probe only dense, GGUF-bound overlays with enough distinct mapped
/// weights for a cold pass. Strict prefill and decode never use overlays.
pub fn overlay_eligible(path: &Path, folder: &fitq::container_v2::Folder) -> Result<bool> {
    #[cfg(target_arch = "aarch64")]
    if !std::arch::is_aarch64_feature_detected!("dotprod") {
        return Ok(false);
    }
    if !cfg!(all(target_os = "linux", target_arch = "aarch64")) {
        return Ok(false);
    }
    let cpu = sched::online_allowed_cpus();
    let Some(bytes) = cpu
        .iter()
        .map(|&c| llc(c))
        .collect::<Option<Vec<_>>>()
        .and_then(|v| v.into_iter().max())
        .or_else(|| {
            // Some X Elite kernels omit all cache indices. Use a conservative
            // rotation budget covering all clusters, only on a known SoC.
            let dt = fs::read("/sys/firmware/devicetree/base/compatible").ok()?;
            crate::weights::is_x1_elite(&dt).then_some(48 << 20)
        })
        .and_then(rotation)
    else {
        return Ok(false);
    };
    let g = gguf::Gguf::open(path)?;
    let x: Vec<_> = (0..K).map(|i| ((i * 13) % 127) as f32 - 63.).collect();
    let mut a = vec![0; QType::Q4K.act().bytes(K)];
    quantize_act(QType::Q4K.act(), &x, &mut a);
    let mut visited = 0usize;
    let mut panels = Vec::new();
    let mut total = 0usize;
    let mut baseline = std::time::Duration::ZERO;
    let mut candidate = baseline;
    for t in &g.header.tensors {
        if !t.name.ends_with(".ffn_up.weight") {
            continue;
        }
        let Some(plan) = folder.plan(&t.name) else {
            continue;
        };
        let n = plan.n;
        if plan.k != K
            || n == 0
            || n > 32768
            || !n.is_multiple_of(16)
            || t.shape != [K as u64, n as u64]
            || t.ty != gguf::GgmlType::Q4_K
        {
            return Ok(false);
        }
        let projection = folder
            .shard_for(&t.name)
            .and_then(|i| folder.mapped(i))
            .ok_or("missing overlay shard")?
            .projection(&t.name)?;
        visited = visited.saturating_add(projection.weights.len());
        total = total.saturating_add(ROW * n);
        if total > 512 << 20 {
            return Ok(false);
        }
        panels.push((t, projection));
    }
    if visited < bytes || total < bytes {
        return Ok(false);
    }
    headroom(total)?;
    let mut arena = Vec::new();
    arena.try_reserve_exact(total)?;
    for (t, p) in &panels {
        let start = arena.len();
        arena.resize(start + ROW * p.plan.n, 0);
        repack(
            QType::Q4K,
            g.tensor_data(t),
            &mut arena[start..],
            p.plan.n,
            K,
        );
    }
    let mut offset = 0;
    for (_, projection) in panels {
        let n = projection.plan.n;
        let mut scratch = fitq::activation::DenseScratch::new(K, n)?;
        let w = &arena[offset..offset + ROW * n];
        offset += ROW * n;
        let mut y = vec![0.; n];
        let start = Instant::now();
        gemv(QType::Q4K, K, &mut y, w, &a);
        baseline += start.elapsed();
        let start = Instant::now();
        let got = scratch.project(&projection, 0, n, std::iter::once(x.as_slice()))?;
        candidate += start.elapsed();
        let accepted = if projection.plan.code == fitq::code::CodeId::Fq3p5 {
            overlay_quality(&y, got)
        } else {
            exact(&y, got)
        };
        if !accepted {
            return Ok(false);
        }
    }
    Ok(candidate < baseline)
}

fn x1_fallback_llc(compatible: &[u8]) -> Option<usize> {
    if crate::weights::is_x1_elite(compatible)
        || compatible.split(|&b| b == 0).any(|s| s == b"qcom,x1p64100")
    {
        Some(48 << 20)
    } else if compatible.split(|&b| b == 0).any(|s| s == b"qcom,x1p42100") {
        Some(32 << 20)
    } else {
        None
    }
}

#[cfg(test)]
mod x1_llc_tests {
    use super::x1_fallback_llc;

    #[test]
    fn x1_fallback_llc_covers_elite_and_plus() {
        assert_eq!(
            x1_fallback_llc(b"vendor,board\0qcom,x1e80100\0"),
            Some(48 << 20)
        );
        assert_eq!(
            x1_fallback_llc(b"vendor,board\0qcom,x1p64100\0"),
            Some(48 << 20)
        );
        assert_eq!(
            x1_fallback_llc(b"vendor,board\0qcom,x1p42100\0"),
            Some(32 << 20)
        );
        assert_eq!(x1_fallback_llc(b"vendor,other\0"), None);
    }
}
