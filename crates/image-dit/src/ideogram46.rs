//! Compact, single-sample Ideogram 4.6 forward. Padding never enters the graph.
#[inline]
fn dot(x: &[f32], w: &[f32]) -> f32 {
    int8_gemm::strict::dots([x], w)[0]
}
type Result<T> = std::result::Result<T, String>;
/// Upper bounds on simultaneously mapped storage, in bytes (VAE, DiT).
pub fn vulkan_scratch(strict: bool) -> (u64, u64) {
    if !oxe_gpu::image::enabled() {
        return (0, 0);
    }
    (
        80 << 20,
        if strict && !oxe_gpu::image::explicit() {
            0
        } else {
            320 << 20
        },
    )
}
pub use oxe_gpu::image::{evict as evict_gpu, project_quantized, Quantized};
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod apple;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use apple::ImageWeights;

pub trait Weights {
    /// Return an exhausted projection buffer to the current request.
    fn recycle(&self, _output: Vec<f32>) {}
    /// Optional output-major BF16 rows for direct accelerator packing.
    fn bf16_rows(&self, _name: &str, _shape: &[usize]) -> Result<Option<Vec<u8>>> {
        Ok(None)
    }
    fn cancellation(&self) -> Option<&std::sync::atomic::AtomicBool> {
        None
    }
    fn attention_projection(&self, _key: &str, _qkv: &[f32]) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
    fn fused_ffn(&self, _layer: usize, _x: &[f32]) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
    /// Optional native GGML block rows, also readable through tensor on fallback.
    fn project_packed(&self, _key: &str, _x: &[f32], _k: usize, _o: usize) -> Option<Vec<f32>> {
        None
    }
    fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>>;
    /// Optional device backend for block linears, in [tokens, channels] order.
    fn project(&self, _name: &str, _x: &[f32], _k: usize, _o: usize) -> Result<Option<Vec<f32>>> {
        Ok(None)
    }
}
#[derive(Clone, Copy)]
pub struct Graph {
    d: usize,
    heads: usize,
    ff: usize,
    layers: usize,
    cond: usize,
    ada: usize,
    threads: usize,
    margin: Option<f32>,
    vulkan: bool,
}
pub struct Context {
    prefix: Vec<f32>,
    rope: Vec<(f32, f32)>,
    outputs: usize,
    d: usize,
}
fn silu(x: f32) -> f32 {
    x / (1. + (-x).exp())
}
// Sixteen independent lanes lower to four NEON FMLA chains on AArch64.
// Keep the reference reduction and unfused value update for strict graphs.
#[inline]
fn score(q: &[f32], k: &[f32], fast: bool) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if fast && q.len() == 256 && k.len() == 256 {
        let mut acc = [0f32; 16];
        for (a, b) in q.as_chunks::<16>().0.iter().zip(k.as_chunks::<16>().0) {
            for i in 0..16 {
                acc[i] = a[i].mul_add(b[i], acc[i]);
            }
        }
        for i in 0..8 {
            acc[i] += acc[i + 8]
        }
        for i in 0..4 {
            acc[i] += acc[i + 4]
        }
        return (acc[0] + acc[1]) + (acc[2] + acc[3]);
    }
    let _ = fast;
    dot(q, k)
}

#[inline]
fn add_value(out: &mut [f32], v: &[f32], p: f32, fast: bool) {
    if cfg!(target_arch = "aarch64") && fast {
        for (y, &x) in out.iter_mut().zip(v) {
            *y = p.mul_add(x, *y)
        }
    } else {
        for (y, &x) in out.iter_mut().zip(v) {
            *y += p * x
        }
    }
}

// Four queries share each key and each 16-channel value panel. Fixed-size
// arrays let LLVM SLP lower mul_add to NEON FMLA without pointer casts.
// Keep score's 16 independent chains and the original value update order.
#[cfg(target_arch = "aarch64")]
fn shared_scores(q: [&[f32; 256]; 4], keys: &[f32], scores: &mut [ScoreRow; 4]) {
    for (j, k) in keys.as_chunks::<256>().0.iter().enumerate() {
        let mut acc = [[0f32; 16]; 4];
        for t in (0..256).step_by(16) {
            for r in 0..4 {
                for c in 0..16 {
                    acc[r][c] = q[r][t + c].mul_add(k[t + c], acc[r][c]);
                }
            }
        }
        for (s, mut a) in scores.iter_mut().zip(acc) {
            for i in 0..8 {
                a[i] += a[i + 8];
            }
            for i in 0..4 {
                a[i] += a[i + 4];
            }
            s[j] = ((a[0] + a[1]) + (a[2] + a[3])) * (1. / 16.);
        }
    }
}

#[cfg(target_arch = "aarch64")]
fn shared_values(rows: &mut [f32], d: usize, off: usize, values: &[f32], p: &[ScoreRow; 4]) {
    for t in (off..off + 256).step_by(16) {
        let mut acc = [[0f32; 16]; 4];
        for (a, row) in acc.iter_mut().zip(rows.chunks_exact(d)) {
            a.copy_from_slice(&row[t..t + 16]);
        }
        for (j, v) in values.as_chunks::<256>().0.iter().enumerate() {
            let x = &v[t - off..][..16];
            for r in 0..4 {
                for c in 0..16 {
                    acc[r][c] = p[r][j].mul_add(x[c], acc[r][c]);
                }
            }
        }
        for (a, row) in acc.iter().zip(rows.chunks_exact_mut(d)) {
            row[t..t + 16].copy_from_slice(a);
        }
    }
}

fn norm(x: &mut [f32], w: &[f32], eps: f32) {
    for row in x.chunks_mut(w.len()) {
        let r = (dot(row, row) / row.len() as f32 + eps).sqrt().recip();
        for (v, s) in row.iter_mut().zip(w) {
            *v = *v * r * s
        }
    }
}

fn modulated_norm(src: &[f32], dst: &mut [f32], gain: &[f32], scale: &[f32]) {
    let r = (dot(src, src) / src.len() as f32 + 1e-5).sqrt().recip();
    for j in 0..src.len() {
        dst[j] = src[j] * r * gain[j] * (1. + scale[j]);
    }
}

#[test]
fn scratch_modulation_matches_in_place_bits() {
    let src: Vec<_> = (0..4608).map(|i| (i as f32).sin()).collect();
    let gain: Vec<_> = src.iter().map(|x| 1. + x * 0.25).collect();
    let mut dst = vec![f32::NAN; src.len()];
    for scale in [&src, &gain] {
        let mut expected = src.clone();
        norm(&mut expected, &gain, 1e-5);
        for (v, s) in expected.iter_mut().zip(scale) {
            *v *= 1. + s;
        }
        modulated_norm(&src, &mut dst, &gain, scale);
        assert!(dst
            .iter()
            .zip(expected)
            .all(|(x, y)| x.to_bits() == y.to_bits()));
    }
}

fn cancelled(flag: Option<&std::sync::atomic::AtomicBool>) -> bool {
    flag.is_some_and(|c| c.load(std::sync::atomic::Ordering::Relaxed))
}
fn parallel(y: &mut [f32], width: usize, threads: usize, f: impl Fn(usize, &mut [f32]) + Sync) {
    use sched::Team;

    thread_local! {
        static TEAM: std::cell::RefCell<Option<(usize,sched::DetachedPool)>> = const {std::cell::RefCell::new(None)};
    }
    let n = y.len().div_ceil(width);
    if n <= 1 || threads == 1 {
        for (i, r) in y.chunks_mut(width).enumerate() {
            f(i, r)
        }
        return;
    }
    TEAM.with_borrow_mut(|slot| {
        if slot
            .as_ref()
            .is_none_or(|(requested, _)| *requested != threads)
        {
            let mut cpus = sched::placement::cluster_strided_cpus(&sched::online_allowed_cpus());
            if cpus.len() > 1 {
                cpus.retain(|&c| c != 0);
            }
            cpus.truncate(threads);
            *slot = (!cpus.is_empty())
                .then(|| sched::DetachedPool::new(&cpus, std::time::Duration::ZERO).ok())
                .flatten()
                .map(|pool| (threads, pool));
        }
        let Some((_, pool)) = slot else {
            for (i, r) in y.chunks_mut(width).enumerate() {
                f(i, r)
            }
            return;
        };
        let chunk = n.div_ceil(pool.nthreads());
        oxn::linear::stream::image_bands(Some(pool), y, chunk * width, |i, part| {
            for (j, r) in part.chunks_mut(width).enumerate() {
                f(i * chunk + j, r)
            }
            true
        });
    })
}

const TILE: usize = 64;
type ScoreRow = [f32; TILE];

/// Packed [Q|K|V] rows. A worker holds one query panel's running
/// maxima and denominators and just one row of scores, even at 4K.
#[cfg(test)]
fn online(qkv: &[f32], d: usize, hd: usize, threads: usize, margin: Option<f32>) -> Vec<f32> {
    online_rows(qkv, qkv.len() / (3 * d), d, hd, threads, margin, None)
}

fn softmax_exp(scores: &mut [f32], top: f32, fast: bool) {
    if !fast {
        for x in scores {
            *x = (*x - top).exp();
        }
        return;
    }
    // Independent lanes allow NEON vectorization without reassociating the sum.
    for x in scores {
        *x = crate::fast::exp_fast(*x - top);
    }
}

fn head_major(
    qkv: &[f32],
    queries: usize,
    d: usize,
    hd: usize,
    threads: usize,
    finish_key: impl Fn(usize, &mut [f32]) + Sync,
) -> Vec<f32> {
    let n = qkv.len() / (3 * d);
    // Device projections still receive native row-major QKV.
    // Large grids retain the strided path instead of duplicating gigabytes.
    let mut packed = Vec::new();
    let span = n * hd;
    let elements = 2 * n * d;
    if queries >= 8
        && elements <= (64 << 20) / size_of::<f32>()
        && packed.try_reserve_exact(elements).is_ok()
    {
        packed.resize(elements, 0.);
        parallel(&mut packed, 2 * span, threads, |head, kv| {
            let (keys, values) = kv.split_at_mut(span);
            let off = head * hd;
            for (i, ((k, v), r)) in keys
                .chunks_exact_mut(hd)
                .zip(values.chunks_exact_mut(hd))
                .zip(qkv.chunks_exact(3 * d))
                .enumerate()
            {
                k.copy_from_slice(&r[d + off..][..hd]);
                finish_key(i, k);
                v.copy_from_slice(&r[2 * d + off..][..hd]);
            }
        });
    }
    packed
}
#[cfg(test)]
fn online_rows(
    qkv: &[f32],
    queries: usize,
    d: usize,
    hd: usize,
    threads: usize,
    margin: Option<f32>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Vec<f32> {
    let kv = head_major(qkv, queries, d, hd, threads, |_, _| {});
    attention_rows(qkv, &kv, queries, hd, threads, margin, cancel, d)
}
#[allow(clippy::too_many_arguments)]
fn attention_rows(
    qkv: &[f32],
    packed: &[f32],
    queries: usize,
    hd: usize,
    threads: usize,
    margin: Option<f32>,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    d: usize,
) -> Vec<f32> {
    let n = qkv.len() / (3 * d);
    let mut att = vec![0.; queries * d];
    let scale = (hd as f32).sqrt().recip();
    let heads = d / hd;
    let span = n * hd;
    let fast_exp = margin.is_some() && std::env::var("OXE_IDEOGRAM_FAST_EXP").as_deref() == Ok("1");
    let bounds = margin.map(|_| {
        let mut bounds = vec![0f32; n.div_ceil(TILE) * heads];
        for (i, row) in qkv.chunks_exact(3 * d).enumerate() {
            for (a, k) in row[d..2 * d].chunks_exact(hd).enumerate() {
                let b = &mut bounds[i / TILE * heads + a];
                *b = b.max(dot(k, k).sqrt());
            }
        }
        bounds
    });
    // Balance the query panels independently of the key tiles. With 1024
    // patches plus a short prefix, fixed 64-row panels use only nine of
    // twelve workers. Keep key boundaries and the reduction order fixed.
    let query_tile = if margin.is_some() {
        let per_worker = queries.div_ceil(threads.max(1)).max(1);
        per_worker.div_ceil(per_worker.div_ceil(TILE))
    } else {
        TILE
    };
    parallel(&mut att, d * query_tile, threads, |panel, dst| {
        let mut scores: ScoreRow = [0f32; TILE];
        // Avoid accumulating tens of thousands of V contributions in one f32
        // chain. Long grids fold each tile into an f64 panel.
        let mut panel_sum = if n > 8192 {
            vec![0f64; TILE * hd]
        } else {
            vec![]
        };
        for a in 0..heads {
            panel_sum.fill(0.);
            let off = a * hd;
            let mut maxima = [f32::NEG_INFINITY; TILE];
            let mut sums = [0f64; TILE];
            let mut norms = [0f32; TILE];
            for (b, kv) in qkv.chunks(3 * d * TILE).enumerate() {
                if cancelled(cancel) {
                    return;
                }
                let len = kv.len() / (3 * d);
                let (keys, values, stride, offset, value_offset) = if packed.is_empty() {
                    (kv, kv, 3 * d, d + off, 2 * d + off)
                } else {
                    let base = a * 2 * span + b * TILE * hd;
                    (
                        &packed[base..][..len * hd],
                        &packed[base + span..][..len * hd],
                        hd,
                        0,
                        0,
                    )
                };

                #[cfg(target_arch = "aarch64")]
                let mut shared = 0;
                #[cfg(not(target_arch = "aarch64"))]
                let shared = 0;
                #[cfg(target_arch = "aarch64")]
                if let (Some(bounds), Some(gap)) = (&bounds, margin) {
                    // On any asymmetric skip let the ordinary loop handle
                    // the remainder, including partial groups and long grids.
                    while stride == hd && hd == 256 && n <= 8192 && shared + 4 <= dst.len() / d {
                        let q: [&[f32; 256]; 4] = std::array::from_fn(|r| {
                            let start = (panel * query_tile + shared + r) * 3 * d + off;
                            qkv[start..start + 256].try_into().unwrap()
                        });
                        if (0..4).any(|r| {
                            let i = shared + r;
                            if b == 0 {
                                norms[i] = dot(q[r], q[r]).sqrt() * scale;
                            }
                            norms[i] * bounds[b * heads + a] < maxima[i] - gap
                        }) {
                            break;
                        }
                        let mut p = [[0.; TILE]; 4];
                        shared_scores(q, &keys[..len * hd], &mut p);
                        let rows = &mut dst[shared * d..(shared + 4) * d];
                        for (r, row) in rows.chunks_exact_mut(d).enumerate() {
                            let i = shared + r;
                            let old = maxima[i];
                            let top = p[r][..len].iter().copied().fold(old, f32::max);
                            if top != old {
                                let factor = (old - top).exp();
                                sums[i] *= factor as f64;
                                for v in &mut row[off..off + hd] {
                                    *v *= factor;
                                }
                                maxima[i] = top;
                            }
                            softmax_exp(&mut p[r][..len], top, fast_exp);
                            for s in &p[r][..len] {
                                sums[i] += *s as f64;
                            }
                        }
                        shared_values(rows, d, off, &values[..len * hd], &p);
                        shared += 4;
                    }
                }
                for (i, row) in dst.chunks_exact_mut(d).enumerate().skip(shared) {
                    let q = &qkv[(panel * query_tile + i) * 3 * d + off..][..hd];
                    let old = maxima[i];
                    if let (Some(bounds), Some(gap)) = (&bounds, margin) {
                        if b == 0 {
                            norms[i] = dot(q, q).sqrt() * scale
                        }
                        // Cauchy-Schwarz bounds every scaled logit in this key tile.
                        if norms[i] * bounds[b * heads + a] < old - gap {
                            continue;
                        }
                    }
                    let mut top = old;
                    let batch = if margin.is_none() { len / 4 * 4 } else { 0 };
                    for (dst, src) in scores[..batch]
                        .as_chunks_mut::<4>()
                        .0
                        .iter_mut()
                        .zip(keys.chunks_exact(4 * stride))
                    {
                        let group = std::array::from_fn(|j| &src[j * stride + offset..][..hd]);
                        *dst = int8_gemm::strict::dots(group, q).map(|v| v * scale);
                    }
                    for (s, r) in scores[batch..len]
                        .iter_mut()
                        .zip(keys[batch * stride..].chunks_exact(stride))
                    {
                        *s = score(q, &r[offset..][..hd], margin.is_some()) * scale;
                    }
                    for &v in &scores[..len] {
                        top = top.max(v)
                    }
                    let out = &mut row[off..][..hd];
                    if !panel_sum.is_empty() {
                        out.fill(0.)
                    }
                    if top != old {
                        let factor = (old - top).exp();
                        sums[i] *= factor as f64;
                        if panel_sum.is_empty() {
                            for v in &mut *out {
                                *v *= factor
                            }
                        } else {
                            for v in &mut panel_sum[i * hd..][..hd] {
                                *v *= factor as f64
                            }
                        }
                        maxima[i] = top;
                    }
                    softmax_exp(&mut scores[..len], top, fast_exp);
                    for (&p, r) in scores[..len].iter().zip(values.chunks_exact(stride)) {
                        sums[i] += p as f64;
                        add_value(out, &r[value_offset..][..hd], p, margin.is_some());
                    }
                    if !panel_sum.is_empty() {
                        for (acc, &v) in panel_sum[i * hd..][..hd].iter_mut().zip(out.iter()) {
                            *acc += v as f64
                        }
                    }
                }
            }
            for (i, (row, sum)) in dst.chunks_exact_mut(d).zip(sums).enumerate() {
                if !panel_sum.is_empty() {
                    for (v, &acc) in row[off..][..hd].iter_mut().zip(&panel_sum[i * hd..]) {
                        *v = (acc / sum) as f32
                    }
                    continue;
                }
                let inv = sum.recip() as f32;
                for v in &mut row[off..][..hd] {
                    *v *= inv
                }
            }
        }
    });
    att
}

fn projection_panels(
    y: &mut [f32],
    width: usize,
    threads: usize,
    cancel: Option<&std::sync::atomic::AtomicBool>,
    project: impl Fn(usize, &mut [f32]) + Sync,
) -> Result<()> {
    parallel(y, width, threads, |i, panel| {
        if !cancelled(cancel) {
            project(i, panel);
        }
    });
    if cancelled(cancel) {
        return Err("image job cancelled".into());
    }
    Ok(())
}

#[test]
fn cancellation_during_projection_discards_partial_panels() {
    use std::sync::atomic::{AtomicBool, Ordering};
    let cancel = AtomicBool::new(false);
    let mut y = [0.; 128];
    let result = projection_panels(&mut y, 64, 1, Some(&cancel), |i, panel| {
        assert_eq!(i, 0);
        panel.fill(1.);
        cancel.store(true, Ordering::Relaxed);
    });
    assert_eq!(result.unwrap_err(), "image job cancelled");
    assert_eq!(y[..64], [1.; 64]);
    assert_eq!(y[64..], [0.; 64]);
}

/// Quantize disjoint output rows into one allocation. A worker claims a
/// new panel as soon as it finishes, even on mixed performance/efficiency cores.
#[cfg(all(target_arch = "aarch64", target_os = "macos"))]
fn pack_wide(
    mat: &[f32],
    k: usize,
    o: usize,
    threads: usize,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<int8_gemm::Packed> {
    use std::sync::atomic::{AtomicUsize, Ordering};
    const PANEL: usize = 64;
    if k.checked_mul(o) != Some(mat.len()) || k == 0 || !k.is_multiple_of(256) {
        return Err("bad projection weight shape".into());
    }
    if cancelled(cancel) {
        return Err("image job cancelled".into());
    }
    let packed = int8_gemm::Packed::zeroed(o, k, 256);
    let next = AtomicUsize::new(0);
    let pack = || {
        while !cancelled(cancel) {
            let start = next.fetch_add(PANEL, Ordering::Relaxed);
            if start >= o {
                break;
            }
            for row in start..(start + PANEL).min(o) {
                // SAFETY: each claim owns distinct eight-row groups, including
                // their scales. No packed slice is borrowed before the synchronous team joins.
                unsafe { packed.quantize_unsync(row, 0, &mat[row * k..][..k]) };
            }
        }
    };
    let mut jobs = [0.; 12];
    let count = threads.clamp(1, 12).min(o.div_ceil(PANEL));
    parallel(&mut jobs[..count], 1, threads, |_, _| pack());
    if next.load(Ordering::Relaxed) < o || cancelled(cancel) {
        return Err("image job cancelled".into());
    }
    Ok(packed)
}

#[cfg(all(test, target_arch = "aarch64", target_os = "macos"))]
#[test]
fn packed_panels_match_serial_and_cancel_cleanly() {
    use std::sync::atomic::AtomicBool;
    let (k, o) = (512, 264);
    let mat: Vec<_> = (0..k * o)
        .map(|i| ((i * 31 + i / 13) % 277) as f32 / 71. - 1.9)
        .collect();
    let reference = int8_gemm::Packed::from_f32(&mat, o, k, 256);
    for threads in [1, 3, 12] {
        let got = pack_wide(&mat, k, o, threads, None).unwrap();
        assert_eq!(got.data(), reference.data());
        assert!(got
            .scales()
            .iter()
            .zip(reference.scales())
            .all(|(a, b)| a.to_bits() == b.to_bits()));
    }
    assert!(pack_wide(&mat[1..], k, o, 3, None).is_err());
    assert!(pack_wide(&mat, k, o, 3, Some(&AtomicBool::new(true))).is_err());
}

#[cfg(target_arch = "aarch64")]
fn wide(
    x: &[f32],
    mat: &[f32],
    k: usize,
    o: usize,
    threads: usize,
    cancel: Option<&std::sync::atomic::AtomicBool>,
) -> Result<Vec<f32>> {
    use int8_gemm::{gemm, Order, Packed};
    let n = x.len() / k;
    #[cfg(target_os = "macos")]
    let w = if threads > 1
        && (256..=1024).contains(&n)
        && matches!((k, o), (4608, 12288 | 13824) | (12288, 4608))
    {
        pack_wide(mat, k, o, threads, cancel)?
    } else {
        Packed::from_f32(mat, o, k, 256)
    };
    #[cfg(not(target_os = "macos"))]
    let w = Packed::from_f32(mat, o, k, 256);
    let mut y = vec![0.; n.next_multiple_of(8) * o];
    // One streaming owner avoids queueing workers for the same engine.
    // Retain bounded activation tiles.
    #[cfg(target_os = "macos")]
    let threads = if int8_gemm::sme_forced() && o.is_multiple_of(32) && n >= 32 {
        1
    } else {
        threads
    };
    projection_panels(&mut y, 64 * o, threads, cancel, |i, panel| {
        let count = (n - i * 64).min(64);
        let a = Packed::from_f32(&x[i * 64 * k..][..count * k], count, k, 256);
        gemm(
            &a,
            &w,
            0..a.groups(),
            0..w.groups(),
            panel,
            o,
            Order::Fma,
            false,
        );
    })?;
    y.truncate(n * o);
    Ok(y)
}
/// Relative probe displacement. Accumulate in f64 so a finite f32
/// activation cannot overflow the norm. Zero energy fails closed.
pub(crate) fn relative_l2(old: &[f32], new: &[f32]) -> f64 {
    if old.len() != new.len() {
        return f64::INFINITY;
    }
    let (mut energy, mut diff) = (0., 0.);
    for (&a, &b) in old.iter().zip(new) {
        let a = f64::from(a);
        let d = f64::from(b) - a;
        energy += a * a;
        diff += d * d;
    }
    (diff / energy).sqrt()
}

/// Three full evaluations, on actual scheduler times. Predictions never enter history.
#[derive(Default)]
pub struct Cache {
    probe: Vec<f32>,
    history: std::collections::VecDeque<(f32, Vec<f32>)>,
    refresh: bool,
    short_schedule: bool,
    active: Vec<bool>,
    pub skips: usize,
    pub rejected: usize,
    pub frozen: usize,
    pub pruned: usize,
    energy: Vec<f32>,
    pub last_relative_l1: f32,
}
impl Cache {
    /// Preserve conditioning and original rotary positions through the RAS compact pass.
    pub fn edit_regions(&mut self, mask: &[bool]) {
        self.active.clear();
        self.active.extend_from_slice(mask);
    }

    pub fn with_linear_predictor() -> Self {
        Self {
            short_schedule: true,
            ..Self::default()
        }
    }

    /// Rank only this evaluation when the schedule requires a hard cap.
    pub fn select_top_regions(&mut self, velocity: &[f32], keep: usize) {
        self.energy.clear();
        self.select_regions(velocity, keep);
    }

    /// RAS mask applies only to output rows. The prefix is always active.
    pub fn select_regions(&mut self, velocity: &[f32], keep: usize) {
        let mut rank: Vec<_> = velocity
            .as_chunks::<128>()
            .0
            .iter()
            .enumerate()
            .map(|(i, row)| (i, dot(row, row)))
            .collect();
        let previous = std::mem::replace(&mut self.energy, rank.iter().map(|r| r.1).collect());
        rank.sort_by(|a, b| b.1.total_cmp(&a.1));
        self.active = vec![false; rank.len()];
        for (position, (i, e)) in rank.into_iter().enumerate() {
            // Keep changing regions even when they fall below the energy cutoff.
            self.active[i] = position < keep
                || previous
                    .get(i)
                    .is_some_and(|p| (e - p).abs() > 0.15 * e.max(*p))
        }
    }
    fn record(&mut self, t: f32, x: &[f32]) {
        if self
            .history
            .back()
            .is_some_and(|(last, v)| *last >= t || v.len() != x.len())
        {
            self.history.clear()
        }
        if self.history.len() == 3 {
            self.history.pop_front();
        }
        self.history
            .push_back((t, x.iter().zip(&self.probe).map(|(a, b)| a - b).collect()));
    }
    fn forecast(&self, t: f32) -> Option<Vec<f32>> {
        if self.history.len() != 3 {
            return None;
        }
        let (a, u) = &self.history[0];
        let (b, v) = &self.history[1];
        let (c, w) = &self.history[2];
        let dt = t - c;
        if dt <= 0. || dt > 3. * (c - b) {
            return None;
        }
        // Divided differences on non-uniform knots. The quadratic coefficient
        // is half the second derivative. Evaluate the first derivative at c.
        let pred: Vec<_> = u
            .iter()
            .zip(v)
            .zip(w)
            .map(|((&x, &y), &z)| {
                let slope = (z - y) / (c - b);
                let half_accel = (slope - (y - x) / (b - a)) / (c - a);
                z + dt * (slope + (c - b) * half_accel) + dt * dt * half_accel
            })
            .collect();
        pred.iter().all(|v| v.is_finite()).then_some(pred)
    }
    // On short schedules a third evaluation would leave just one possible
    // skip. Bound extrapolation to one observed interval on the nonuniform grid.
    fn linear_forecast(&self, t: f32) -> Option<Vec<f32>> {
        let mut knots = self.history.iter().rev();
        let (b, y) = knots.next()?;
        let (a, x) = knots.next()?;
        let ratio = (t - b) / (b - a);
        if !(ratio > 0. && ratio <= 3.) {
            return None;
        }
        let pred: Vec<_> = x
            .iter()
            .zip(y)
            .map(|(&u, &v)| v + ratio.min(1.) * (v - u))
            .collect();
        pred.iter().all(|v| v.is_finite()).then_some(pred)
    }

    fn verify(&mut self, x: &mut [f32], t: f32, limit: f32, ctx: &Context) -> bool {
        if self.probe.len() == x.len() && !self.refresh && limit > 0. {
            let stable = relative_l2(&self.probe, x) < f64::from(limit);
            let pred = if !stable {
                self.rejected += 1;
                None
            } else if self.short_schedule || self.history.len() == 2 {
                self.linear_forecast(t)
            } else {
                self.forecast(t)
            };
            if let Some(pred) = pred {
                let delta: f32 = x.iter().zip(&self.probe).map(|(a, b)| (a - b).abs()).sum();
                let base: f32 = self.probe.iter().map(|a| a.abs()).sum();
                self.last_relative_l1 = delta / base;
                if self.last_relative_l1.is_finite() && self.last_relative_l1 < limit {
                    for (i, row) in x.chunks_mut(ctx.d).enumerate() {
                        let frozen = i
                            .checked_sub(ctx.prefix.len() / ctx.d)
                            .and_then(|j| self.active.get(j))
                            == Some(&false);
                        let offset = i * ctx.d;
                        if frozen {
                            self.frozen += 1;
                            for (j, v) in row.iter_mut().enumerate() {
                                *v = self.probe[offset + j]
                                    + self.history.back().unwrap().1[offset + j]
                            }
                        } else {
                            for (v, r) in row.iter_mut().zip(&pred[offset..]) {
                                *v += r
                            }
                        }
                    }
                    self.skips += 1;
                    self.refresh = true;
                    return true;
                }
                self.rejected += 1;
            }
        }
        self.refresh = false;
        // Keep the previous probe for frozen patches so their last residual
        // still reconstructs the last evaluated trunk output.
        if self.probe.len() == x.len()
            && self.history.back().is_some_and(|(_, v)| v.len() == x.len())
            && self.active.len() == ctx.outputs
        {
            for (i, (dst, src)) in self
                .probe
                .chunks_mut(ctx.d)
                .zip(x.chunks(ctx.d))
                .enumerate()
            {
                if i.checked_sub(ctx.prefix.len() / ctx.d)
                    .is_none_or(|j| self.active[j])
                {
                    dst.copy_from_slice(src)
                }
            }
        } else {
            self.probe = x.to_vec()
        }
        false
    }
}
impl Graph {
    pub fn native(threads: usize) -> Self {
        Self {
            d: 4608,
            heads: 18,
            ff: 12288,
            layers: 34,
            cond: 53248,
            ada: 512,
            vulkan: oxe_gpu::image::explicit(),
            margin: None,
            threads: threads.clamp(1, 16),
        }
    }
    /// Explicitly enable approximate CPU block GEMMs and bounded tile pruning.
    pub fn accelerated(mut self, turbo: bool) -> Self {
        self.vulkan = oxe_gpu::image::enabled();
        self.margin = Some(if turbo { 8. } else { 10. });
        self
    }
    fn linear(
        &self,
        w: &dyn Weights,
        name: &str,
        x: &[f32],
        k: usize,
        o: usize,
        bias: bool,
    ) -> Result<Vec<f32>> {
        if x.is_empty() {
            return Ok(vec![]);
        }
        let key = format!("{name}.weight");
        if let Some(y) = if bias {
            None
        } else {
            w.project(&key, x, k, o)?
        } {
            if y.len() != x.len() / k * o {
                return Err("backend shape mismatch".into());
            }
            return Ok(y);
        }
        let use_gpu = self.vulkan && !bias && x.len() / k >= 256;
        if use_gpu {
            if let Some(y) = w.project_packed(&key, x, k, o) {
                if y.len() != x.len() / k * o {
                    return Err("packed backend shape mismatch".into());
                }
                return Ok(y);
            }
        }
        let mat = w.tensor(&key, &[o, k])?;
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        if use_gpu && self.margin.is_some() {
            if let Some(y) = oxe_gpu::image::metal::project(x, &mat, k, o) {
                return Ok(y);
            }
        }
        if use_gpu {
            if let Some(y) = oxe_gpu::image::project(x, &mat, k, o) {
                return Ok(y);
            }
        }
        #[cfg(target_arch = "aarch64")]
        if self.margin.is_some()
            && !bias
            && k.is_multiple_of(256)
            && o.is_multiple_of(8)
            && std::arch::is_aarch64_feature_detected!("i8mm")
        {
            return wide(x, &mat, k, o, self.threads, w.cancellation());
        }
        let b = if bias {
            w.tensor(&format!("{name}.bias"), &[o])?
        } else {
            vec![0.; o]
        };
        if mat.len() != k * o || b.len() != o || !x.len().is_multiple_of(k) {
            return Err("invalid projection shape".into());
        }
        let mut y = vec![0.; x.len() / k * o];
        let cancel = w.cancellation();
        if x.len() == k {
            // Time embeddings and modulation have one row. Divide columns
            // so these projections can also use the whole persistent team.
            let width = o.div_ceil(self.threads).next_multiple_of(8);
            projection_panels(&mut y, width, self.threads, cancel, |i, out| {
                let col = i * width;
                int8_gemm::strict::project(
                    x,
                    &mat[col * k..][..out.len() * k],
                    &b[col..][..out.len()],
                    out,
                )
            })?;
        } else {
            let rows = (x.len() / k).div_ceil(self.threads).clamp(1, 16);
            projection_panels(&mut y, o * rows, self.threads, cancel, |i, panel| {
                int8_gemm::strict::project(
                    &x[i * rows * k..][..panel.len() / o * k],
                    &mat,
                    &b,
                    panel,
                );
            })?;
        }
        Ok(y)
    }
    fn indicate(&self, w: &dyn Weights, x: &mut [f32], out: bool, reference: bool) -> Result<()> {
        for (key, flag) in [
            ("embed_image_indicator.weight", out),
            ("reference_latent_indicator.weight", reference),
        ] {
            let table = w.tensor(key, &[2, self.d])?;
            for (i, v) in x.iter_mut().enumerate() {
                *v += table[usize::from(flag) * self.d + i % self.d]
            }
        }
        Ok(())
    }
    /// Grids are (height,width) in packed token units. References precede output.
    pub fn prepare(
        &self,
        w: &dyn Weights,
        mut text: Vec<f32>,
        refs: &[f32],
        grids: &[(usize, usize)],
        output: (usize, usize),
    ) -> Result<Context> {
        let t = text.len() / self.cond;
        if !(1..=2048).contains(&t) || text.len() != t * self.cond || grids.len() > 16 {
            return Err("invalid conditioning".into());
        }
        let mut pos: Vec<_> = (0..t).map(|i| [i; 3]).collect();
        let mut base = t;
        for (i, &(h, width)) in grids.iter().chain([&output]).enumerate() {
            if !(1..=256).contains(&h)
                || !(1..=256).contains(&width)
                || (i < grids.len()
                    && (h > 128 || width > 128 || pos.len() - t + h * width > 20480))
            {
                return Err("packed row limit".into());
            }
            if i == grids.len() {
                base = 65536
            }
            for y in 0..h {
                for x in 0..width {
                    pos.push([base, base + y, base + x])
                }
            }
            base += 1 + h.max(width);
        }
        let outputs = output.0 * output.1;
        if refs.len() != (pos.len() - t - outputs) * 512 {
            return Err("reference shape".into());
        }
        let half = self.d / self.heads / 2;
        let mut rope = Vec::with_capacity(pos.len() * half);
        for p in pos {
            for j in 0..half {
                let axis = if j < 60 { j % 3 } else { 0 };
                rope.push(
                    (p[axis] as f32 * 5_000_000f32.powf(j as f32 / half as f32).recip()).sin_cos(),
                );
            }
        }
        norm(
            &mut text,
            &w.tensor("llm_cond_norm.weight", &[self.cond])?,
            1e-6,
        );
        let mut prefix = self.linear(w, "llm_cond_proj", &text, self.cond, self.d, true)?;
        drop(text);
        self.indicate(w, &mut prefix, false, false)?;
        let mut r = self.linear(w, "ref_latent_proj", refs, 512, self.d, true)?;
        self.indicate(w, &mut r, false, true)?;
        prefix.extend(r);
        Ok(Context {
            prefix,
            rope,
            outputs,
            d: self.d,
        })
    }
    fn attention(&self, w: &dyn Weights, key: &str, h: &[f32], ctx: &Context) -> Result<Vec<f32>> {
        let d = self.d;
        let hd = d / self.heads;
        let half = hd / 2;

        let mut qkv = self.linear(w, &format!("{key}.qkv"), h, d, 3 * d, false)?;
        let start = std::time::Instant::now();
        let n = qkv.len() / (3 * d);
        let mut packed = Vec::new();
        for (a, s) in ["q", "k"].iter().enumerate() {
            let gain = w.tensor(&format!("{key}.norm_{s}.weight"), &[hd])?;
            let finish = |i: usize, v: &mut [f32]| {
                norm(v, &gain, 1e-5);
                for head in v.chunks_mut(hd) {
                    for j in 0..half {
                        let (sin, cos) = ctx.rope[i * half + j];
                        let (x, y) = (head[j], head[j + half]);
                        head[j] = x * cos - y * sin;
                        head[j + half] = y * cos + x * sin;
                    }
                }
            };
            // Strict CPU K normalization and RoPE write the final head-major
            // layout directly. Retain native K only for device or large grids.
            if a == 1 && self.margin.is_none() {
                packed = head_major(&qkv, n, d, hd, self.threads, finish);
                if !packed.is_empty() {
                    continue;
                }
            }
            parallel(&mut qkv, 3 * d, self.threads, |i, row| {
                finish(i, &mut row[a * d..][..d])
            });
        }
        let norm = start.elapsed();
        let start = std::time::Instant::now();
        if self.margin.is_some() && d == 4608 && hd == 256 {
            if let Some(projected) = w.attention_projection(&format!("{key}.o.weight"), &qkv)? {
                if projected.len() != h.len() {
                    return Err("invalid attention projection".into());
                }
                if std::env::var("OXE_IMAGE_PROFILE").as_deref() == Ok("1") {
                    eprintln!(
                        "image norm_rope_us={} attention_proj_us={}",
                        norm.as_micros(),
                        start.elapsed().as_micros()
                    );
                }
                w.recycle(qkv);
                return Ok(projected);
            }
        }
        if self.margin.is_some() {
            packed = head_major(&qkv, n, d, hd, self.threads, |_, _| {});
        }
        let att = attention_rows(
            &qkv,
            &packed,
            n,
            hd,
            self.threads,
            self.margin,
            w.cancellation(),
            d,
        );
        drop(packed);
        if std::env::var("OXE_IMAGE_PROFILE").as_deref() == Ok("1") {
            eprintln!(
                "image norm_rope_us={} attention_us={}",
                norm.as_micros(),
                start.elapsed().as_micros()
            );
        }
        w.recycle(qkv);
        self.linear(w, &format!("{key}.o"), &att, d, d, false)
    }
    /// One production layer with synthetic prefix positions, for device benchmarks.
    pub fn benchmark_block(&self, w: &dyn Weights, n: usize) -> Result<Vec<f32>> {
        if !(1..=4224).contains(&n) {
            return Err("benchmark row limit".into());
        }
        let ctx = Context {
            prefix: vec![],
            rope: (0..n * self.d / self.heads / 2)
                .map(|i| (i as f32 * 0.001).sin_cos())
                .collect(),
            outputs: n,
            d: self.d,
        };
        let mut x: Vec<_> = (0..n * self.d)
            .map(|i| ((i * 31 % 509) as f32 - 254.) / 256.)
            .collect();
        let mut scratch = vec![0.; x.len()];
        self.block(w, &ctx, &mut x, &vec![0.25; self.ada], 0, &mut scratch)?;
        Ok(x)
    }
    fn block(
        &self,
        w: &dyn Weights,
        ctx: &Context,
        x: &mut [f32],
        c: &[f32],
        l: usize,
        scratch: &mut [f32],
    ) -> Result<()> {
        let d = self.d;
        let key = format!("layers.{l}");
        let m = self.linear(
            w,
            &format!("{key}.adaln_modulation"),
            c,
            self.ada,
            4 * d,
            true,
        )?;
        for (a, branch) in ["attention", "ffn"].iter().enumerate() {
            let h = &mut scratch[..x.len()];
            let gain = w.tensor(&format!("{key}.{branch}_norm1.weight"), &[d])?;
            let scale = &m[2 * a * d..][..d];
            parallel(h, d, self.threads, |i, row| {
                modulated_norm(&x[i * d..][..d], row, &gain, scale);
            });
            let mut y = if a == 0 {
                self.attention(w, &format!("{key}.attention"), h, ctx)?
            } else {
                let fused = if self.margin.is_some() && (d, self.ff) == (4608, 12288) {
                    w.fused_ffn(l, h)?
                } else {
                    None
                };
                if let Some(y) = fused {
                    if y.len() != h.len() {
                        return Err("SwiGLU shape mismatch".into());
                    }
                    y
                } else {
                    let mut g =
                        self.linear(w, &format!("{key}.feed_forward.w1"), h, d, self.ff, false)?;
                    let u =
                        self.linear(w, &format!("{key}.feed_forward.w3"), h, d, self.ff, false)?;
                    parallel(&mut g, self.ff, self.threads, |i, row| {
                        for (v, &b) in row.iter_mut().zip(&u[i * self.ff..]) {
                            *v = silu(*v) * b
                        }
                    });
                    w.recycle(u);
                    let down =
                        self.linear(w, &format!("{key}.feed_forward.w2"), &g, self.ff, d, false)?;
                    w.recycle(g);
                    down
                }
            };
            let gain = w.tensor(&format!("{key}.{branch}_norm2.weight"), &[d])?;
            parallel(&mut y, d, self.threads, |_, row| norm(row, &gain, 1e-5));
            let gate: Vec<_> = m[(2 * a + 1) * d..][..d].iter().map(|s| s.tanh()).collect();
            parallel(x, d, self.threads, |i, row| {
                for ((v, &s), &b) in row.iter_mut().zip(&gate).zip(&y[i * d..]) {
                    *v += s * b
                }
            });
            w.recycle(y);
        }
        Ok(())
    }
    /// Restrict the output grid before even the first projection. Keep text,
    /// references and the original spatial phases. The context is job-local.
    pub fn restrict_outputs(&self, ctx: &mut Context, active: &[bool]) -> Result<()> {
        let stride = self.d / self.heads / 2;
        let prefix = ctx.prefix.len() / self.d;
        if ctx.d != self.d
            || active.len() != ctx.outputs
            || ctx.rope.len() != (prefix + ctx.outputs) * stride
        {
            return Err("invalid edit grid".into());
        }
        let mut kept = prefix;
        for (i, &live) in active.iter().enumerate() {
            if live {
                let at = (prefix + i) * stride;
                ctx.rope.copy_within(at..at + stride, kept * stride);
                kept += 1;
            }
        }
        ctx.rope.truncate(kept * stride);
        ctx.outputs = kept - prefix;
        Ok(())
    }
    pub fn velocity(
        &self,
        w: &dyn Weights,
        ctx: &Context,
        z: &[f32],
        time: f32,
        mut cache: Option<(&mut Cache, f32)>,
    ) -> Result<Vec<f32>> {
        let d = self.d;
        if ctx.d != d || z.len() != ctx.outputs * 128 {
            return Err("latent shape".into());
        }
        let mut x = Vec::with_capacity(ctx.prefix.len() + d * ctx.outputs);
        x.extend_from_slice(&ctx.prefix);
        let mut tokens = self.linear(w, "input_proj", z, 128, d, true)?;
        self.indicate(w, &mut tokens, true, false)?;
        x.extend(tokens);
        let mut emb = vec![0.; d];
        for i in 0..d / 2 {
            (emb[i], emb[i + d / 2]) =
                (1e4 * time * (-(i as f32) * (1e4f32.ln() / (d / 2 - 1) as f32)).exp()).sin_cos()
        }
        let mut e = self.linear(w, "t_embedding.mlp_in", &emb, d, d, true)?;
        e.iter_mut().for_each(|v| *v = silu(*v));
        let e = self.linear(w, "t_embedding.mlp_out", &e, d, d, true)?;
        let mut c = self.linear(w, "adaln_proj", &e, d, self.ada, true)?;
        c.iter_mut().for_each(|v| *v = silu(*v));
        let mut scratch = vec![0.; x.len()];
        self.block(w, ctx, &mut x, &c, 0, &mut scratch)?;
        let reused = cache
            .as_mut()
            .is_some_and(|(state, limit)| state.verify(&mut x, time, *limit, ctx));
        if !reused {
            let prefix = ctx.prefix.len() / d;
            let mask = cache.as_ref().and_then(|(state, _)| {
                let m = &state.active;
                (m.len() == ctx.outputs
                    && m.contains(&false)
                    && state
                        .history
                        .back()
                        .is_some_and(|(_, r)| r.len() == x.len()))
                .then_some(m)
            });
            if let Some(mask) = mask {
                // Compact once after the full probe. Keep original rotary positions
                // and all conditioning rows. Scatter in reverse so x can be reused.
                let half = d / self.heads / 2;
                let mut rope = ctx.rope[..prefix * half].to_vec();
                let mut kept = prefix;
                for (j, &active) in mask.iter().enumerate() {
                    if active {
                        let i = prefix + j;
                        x.copy_within(i * d..(i + 1) * d, kept * d);
                        rope.extend_from_slice(&ctx.rope[i * half..][..half]);
                        kept += 1;
                    }
                }
                let compact = Context {
                    rope,
                    d,
                    prefix: vec![],
                    outputs: kept - prefix,
                };
                for l in 1..self.layers {
                    self.block(w, &compact, &mut x[..kept * d], &c, l, &mut scratch)?
                }
                let state = &cache.as_ref().unwrap().0;
                let residual = &state.history.back().unwrap().1;
                let pruned = x.len() / d - kept;
                for (j, &active) in mask.iter().enumerate().rev() {
                    let at = (prefix + j) * d;
                    if active {
                        kept -= 1;
                        x.copy_within(kept * d..(kept + 1) * d, at)
                    } else {
                        for i in at..at + d {
                            x[i] = state.probe[i] + residual[i]
                        }
                    }
                }
                cache.as_mut().unwrap().0.pruned += pruned;
            } else {
                for l in 1..self.layers {
                    self.block(w, ctx, &mut x, &c, l, &mut scratch)?
                }
            }
            if let Some((state, _)) = cache {
                state.record(time, &x)
            }
        }
        c.iter_mut().for_each(|v| *v = silu(*v));
        let scale = self.linear(w, "final_layer.adaln_modulation", &c, self.ada, d, true)?;
        let out = &mut x[ctx.prefix.len()..];
        for row in out.chunks_mut(d) {
            let mean = row.iter().sum::<f32>() / d as f32;
            row.iter_mut().for_each(|v| *v -= mean);
            let inv = (dot(row, row) / d as f32 + 1e-6).sqrt().recip();
            for (v, s) in row.iter_mut().zip(&scale) {
                *v = *v * inv * (1. + s)
            }
        }
        self.linear(w, "final_layer.linear", out, d, 128, true)
    }
}

/// Test graph with the same 128/512 patch widths and 13 taps of width 4.
pub fn miniature(threads: usize) -> Graph {
    Graph {
        d: 16,
        heads: 2,
        ff: 32,
        layers: 2,
        cond: 52,
        ada: 8,
        vulkan: false,
        margin: None,
        threads: threads.clamp(1, 4),
    }
}
pub struct Fixture;
impl Weights for Fixture {
    fn tensor(&self, key: &str, shape: &[usize]) -> Result<Vec<f32>> {
        let seed = key
            .bytes()
            .fold(1u32, |a, b| a.wrapping_mul(31).wrapping_add(b.into()));
        Ok((0..shape.iter().product::<usize>())
            .map(|i| {
                if key.contains("norm") {
                    1.
                } else {
                    ((seed.wrapping_add(i as u32).wrapping_mul(2654435761) >> 24) as f32 - 128.)
                        / 1024.
                }
            })
            .collect())
    }
}
#[test]
fn strict_projection_parity() {
    let g = Graph {
        d: 64,
        heads: 2,
        ff: 128,
        ..miniature(1)
    };
    let fast = Graph { threads: 2, ..g };
    let text = vec![0.13; 3 * 52];
    let refs = vec![-0.4; 3 * 512];
    let prepare = |graph: Graph| {
        graph
            .prepare(&Fixture, text.clone(), &refs, &[(1, 2), (1, 1)], (2, 2))
            .unwrap()
    };
    let cached = prepare(fast);
    let mut z = vec![0.5; 512];
    for i in 0..12 {
        let t = i as f32 / 12.;
        let a = g.velocity(&Fixture, &prepare(g), &z, t, None).unwrap();
        if i == 0 {
            let oracle: Vec<f32> =
                serde_json::from_str(include_str!("../tests/fixtures/ideogram46.json")).unwrap();
            assert_eq!(oracle.len(), a.len());
            let max = a
                .iter()
                .zip(oracle)
                .map(|(v, r)| (v - r).abs())
                .fold(0f32, f32::max);
            eprintln!("pinned PyTorch max abs error {max:e}");
            assert!(max < 1e-5);
        }
        let b = fast.velocity(&Fixture, &cached, &z, t, None).unwrap();
        for ((v, x), y) in z.iter_mut().zip(a).zip(b) {
            assert!(x.is_finite());
            assert_eq!(x.to_bits(), y.to_bits());
            *v += x / 12.
        }
    }
    assert!(g
        .prepare(&Fixture, text, &refs, &[], (usize::MAX, 1))
        .is_err())
}

#[test]
fn linear_prediction_caps_extrapolation_and_forces_refresh() {
    let mut state = Cache::with_linear_predictor();
    state.probe = vec![1.; 2];
    state.record(0., &[1.; 2]);
    assert!(state.linear_forecast(0.1).is_none());
    state.record(0.125, &[1.25; 2]);
    assert_eq!(state.linear_forecast(0.375).unwrap(), [0.5; 2]);
    assert!(state.linear_forecast(0.625).is_none());
    assert!(state.linear_forecast(0.125).is_none());
    let ctx = Context {
        prefix: vec![],
        d: 1,
        outputs: 2,
        rope: vec![],
    };
    state.active = vec![true, false];
    let mut x = [1.; 2];
    assert!(state.verify(&mut x, 0.375, 0.13, &ctx));
    assert_eq!(x, [1.5, 1.25]);
    assert_eq!(state.history.len(), 2);
    assert!(!state.verify(&mut [1.; 2], 0.4, 0.13, &ctx));
    assert!(!state.verify(&mut [2.; 2], 0.45, 0.13, &ctx));
    assert_eq!((state.skips, state.rejected, state.frozen), (1, 1, 1));
}

#[test]
fn forecast_verify_and_region_refresh() {
    let mut state = Cache {
        probe: vec![1.; 4],
        ..Default::default()
    };
    for t in [0., 0.125, 0.375] {
        state.record(t, &[1. + t * t; 4]);
    }
    assert_eq!(state.forecast(0.5).unwrap(), vec![0.25; 4]);
    let mut v = vec![0.; 256];
    v[128] = 1.;
    state.select_regions(&v, 1);
    let ctx = Context {
        prefix: vec![1.; 2],
        d: 1,
        outputs: 2,
        rope: vec![],
    };
    let mut x = [1.; 4];
    assert!(state.verify(&mut x, 0.5, 0.01, &ctx));
    assert_eq!(x, [1.25, 1.25, 1.140625, 1.25]);
    assert!(!state.verify(&mut [1.; 4], 0.625, 0.01, &ctx));
    state.record(0.625, &[1.390625; 4]);
    assert!(!state.verify(&mut [9.; 4], 0.75, 0.01, &ctx));
    assert_eq!((state.skips, state.rejected, state.frozen), (1, 1, 1));
}

#[test]
fn gathered_heads_match_one_query_walk_with_tail() {
    let (n, d, hd) = (73, 512, 256);
    let qkv: Vec<_> = (0..3 * n * d)
        .map(|i| ((i * 19 % 67) as f32 - 33.) / 32.)
        .collect();
    let full = online_rows(&qkv, 8, d, hd, 1, Some(15.), None);
    let direct = online_rows(&qkv, 7, d, hd, 1, Some(15.), None);
    assert_eq!(&full[..7 * d], direct);
}

#[test]
fn online_matches_dense_across_panels() {
    assert_eq!(std::mem::size_of::<ScoreRow>(), 64 * 4);
    let (n, d, hd) = (137, 32, 16);
    let qkv: Vec<_> = (0..3 * n * d)
        .map(|i| ((i * 179 % 4093) as f32 - 2046.) / 2048.)
        .collect();
    let got = online(&qkv, d, hd, 3, None);
    assert_eq!(got.len(), n * d);
    for (i, dst) in got.chunks_exact(d).enumerate() {
        for a in (0..d).step_by(hd) {
            let q = &qkv[i * 3 * d + a..][..hd];
            let scores: Vec<_> = qkv
                .chunks_exact(3 * d)
                .map(|r| (dot(q, &r[d + a..][..hd]) as f64 / (hd as f64).sqrt()).exp())
                .collect();
            let sum = scores.iter().sum::<f64>();
            for j in a..a + hd {
                let want = scores
                    .iter()
                    .zip(qkv.chunks_exact(3 * d))
                    .map(|(s, r)| s * r[2 * d + j] as f64)
                    .sum::<f64>()
                    / sum;
                assert!((dst[j] as f64 - want).abs() < 1e-6);
            }
        }
    }
}

#[test]
fn only_relaxed_attention_skips_low_bound_tiles() {
    let mut qkv = vec![];
    for i in 0..128 {
        qkv.extend(if i < 64 { [1., 12., 0.] } else { [1., 0., 1.] })
    }
    let dense = online(&qkv, 1, 1, 1, None);
    assert!(dense.iter().all(|&x| x > 0.));
    assert_eq!(online(&qkv, 1, 1, 1, Some(10.)), vec![0.; 128]);
}

#[test]
fn non_skipped_trunk_compacts_only_outputs() {
    #[derive(Default)]
    struct Trace(std::cell::RefCell<Vec<usize>>);
    impl Weights for Trace {
        fn tensor(&self, name: &str, shape: &[usize]) -> Result<Vec<f32>> {
            Fixture.tensor(name, shape)
        }
        fn project(&self, _: &str, x: &[f32], k: usize, _: usize) -> Result<Option<Vec<f32>>> {
            self.0.borrow_mut().push(x.len() / k);
            Ok(None)
        }
    }
    let w = Trace::default();
    let g = miniature(1).accelerated(true);
    let ctx = g
        .prepare(&w, vec![0.; 104], &[0.; 512], &[(1, 1)], (2, 2))
        .unwrap();
    let mut cache = Cache::default();
    g.velocity(&w, &ctx, &[0.1; 512], 0., Some((&mut cache, 0.)))
        .unwrap();
    w.0.borrow_mut().clear();
    let mut v = [0.; 512];
    v[128] = 2.;
    v[384] = 1.;
    cache.select_regions(&v, 2);
    let y = g
        .velocity(&w, &ctx, &[0.2; 512], 0.25, Some((&mut cache, 0.)))
        .unwrap();
    assert_eq!(y.len(), 512);
    assert_eq!((cache.skips, cache.pruned), (0, 2));
    assert_eq!(*w.0.borrow(), [7, 7, 7, 7, 7, 5, 5, 5, 5, 5]);
}

#[test]
fn packed_4k_reference_budget() {
    let g = miniature(1);
    let grids = [(128, 128), (64, 64)];
    let ctx = g
        .prepare(
            &Fixture,
            vec![0.; 52],
            &vec![0.; 20480 * 512],
            &grids,
            (256, 256),
        )
        .unwrap();
    assert_eq!(ctx.outputs, 65536);
    assert_eq!(ctx.rope.len(), (1 + 20480 + 65536) * 4);
    assert!(g
        .prepare(
            &Fixture,
            vec![0.; 52],
            &[],
            &[(128, 128), (65, 64)],
            (256, 256)
        )
        .is_err());
}

#[test]
fn full_4k_key_walk_has_fixed_score_scratch() {
    // A 65536-square score matrix would consume 16 GiB. Walk the entire
    // key sequence for just the first query, including the wide accumulator.
    let qkv = [1., 0., 0.75].repeat(65536);
    assert_eq!(online_rows(&qkv, 1, 1, 1, 1, None, None), [0.75]);
}

#[test]
#[ignore = "production dimensions, run with OXE_IMAGE_VULKAN=on"]
fn vulkan_block_parity() {
    struct Synthetic;
    impl Weights for Synthetic {
        fn tensor(&self, _: &str, shape: &[usize]) -> Result<Vec<f32>> {
            let scale = 1. / (shape[shape.len() - 1] as f32).sqrt();
            Ok(if shape.len() == 1 {
                vec![1.; shape[0]]
            } else {
                (0..shape.iter().product::<usize>())
                    .map(|i| {
                        (((i as u32).wrapping_mul(2654435761) >> 16) as f32 / 32768. - 1.) * scale
                    })
                    .collect()
            })
        }
    }

    let gpu = Graph::native(8);
    assert!(gpu.vulkan);
    let cpu = Graph {
        vulkan: false,
        ..gpu
    };
    for n in [1152, 4224] {
        let run = |graph: Graph| {
            let start = std::time::Instant::now();
            let y = graph.benchmark_block(&Synthetic, n).unwrap();
            eprintln!(
                "L={n} vulkan={} {} s",
                graph.vulkan,
                start.elapsed().as_secs_f64()
            );
            y
        };
        let a = run(cpu);
        let b = run(gpu);
        let mut max = 0f32;
        let mut err = 0.;
        let mut norm = 0.;
        for (x, y) in a.into_iter().zip(b) {
            assert!(x.is_finite() && y.is_finite());
            max = max.max((x - y).abs());
            err += f64::from(x - y).powi(2);
            norm += f64::from(x).powi(2);
        }
        let rel = (err / norm).sqrt();
        eprintln!("L={n} relative L2={rel} max={max}");
        assert!(rel > 0. && rel < 0.05);
    }
}

#[test]
fn wide_projection_fallback() {
    // All products are exactly representable on both paths. Exercise an
    // incomplete final tile without needing a Vulkan loader in CI.
    struct Ones;
    impl Weights for Ones {
        fn tensor(&self, _: &str, shape: &[usize]) -> Result<Vec<f32>> {
            Ok(vec![1.; shape.iter().product()])
        }
    }
    let graph = Graph {
        vulkan: true,
        ..miniature(1)
    };
    let x = vec![0.25; 257 * 32];
    let out = graph.linear(&Ones, "proj", &x, 32, 32, false).unwrap();
    assert_eq!(out, vec![8.; 257 * 32]);
}

#[cfg(all(test, target_arch = "aarch64", target_os = "macos"))]
#[test]
#[ignore = "timing probe for the Apple SME dispatch, run with OXE_METAL=off and auto"]
fn apple_wide() {
    use int8_gemm::{gemm, Order, Packed};
    let (m, k, n) = (1024, 2048, 1024);
    let data = |size| {
        (0..size)
            .map(|i: usize| ((i * 97 + i / 67) % 271) as f32 / 71. - 1.8)
            .collect::<Vec<_>>()
    };
    let x = data(m * k);
    let w = data(n * k);
    let a = Packed::from_f32(&x, m, k, 256);
    let b = Packed::from_f32(&w, n, k, 256);
    let mut reference = vec![0.; m * n];
    // One token group forces SMMLA independently of the selected backend.
    for t in 0..a.groups() {
        gemm(
            &a,
            &b,
            t..t + 1,
            0..b.groups(),
            &mut reference[t * 8 * n..],
            n,
            Order::Fma,
            false,
        );
    }
    for threads in [1, 8, 12] {
        let mut times = vec![];
        for _ in 0..7 {
            let start = std::time::Instant::now();
            let actual = wide(&x, &w, k, n, threads, None).unwrap();
            times.push(start.elapsed());
            assert!(reference
                .iter()
                .zip(actual)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
        times.sort();
        eprintln!("{threads} workers median {:?}", times[3]);
    }
}

#[test]
fn production_head_width_fused_attention_tracks_strict() {
    let qkv: Vec<_> = (0..(3 * 256 * 67))
        .map(|i| ((i as f32) * 0.123).sin())
        .collect();
    let strict = online_rows(&qkv, 67, 256, 256, 1, None, None);
    let fast = online_rows(&qkv, 67, 256, 256, 2, Some(10.), None);
    assert_eq!(fast, online_rows(&qkv, 67, 256, 256, 3, Some(10.), None));
    assert!(strict.iter().zip(fast).all(|(&a, b)| (a - b).abs() < 1e-5));
}

#[cfg(target_arch = "aarch64")]
#[test]
fn shared_query_panels_match_single_rows() {
    // One worker with seven queries forces the original strided loop.
    // Compare against a longer panel, including an unpaired tail.
    for n in [65, 1044, 8191, 8192, 8193] {
        let mut qkv: Vec<_> = (0..3 * 256 * n)
            .map(|i| {
                let h = (i as u32).wrapping_mul(2654435761);
                ((h ^ (h >> 13)) as i32 as f32) / 2147483648.
            })
            .collect();
        // One high score causes only this query to skip the tail.
        qkv[5 * 768..][..256].fill(1.);
        qkv[256..512].fill(8.);
        let run = |m| online_rows(&qkv, m, 256, 256, 1, Some(10.), None);
        let got = run(11);
        assert!(got
            .iter()
            .zip(run(7))
            .all(|(a, b)| a.to_bits() == b.to_bits()));
        let reference = online_rows(&qkv, 11, 256, 256, 1, None, None);
        let mut max = 0f32;
        let mut err = 0f64;
        let mut norm = 0f64;
        for (a, b) in reference.iter().zip(got) {
            assert!(b.is_finite());
            max = max.max((a - b).abs());
            err += f64::from(a - b).powi(2);
            norm += f64::from(*a).powi(2);
        }
        let rel = (err / norm).sqrt();
        eprintln!("N={n} max_abs_err={max:e} rel_rmse={rel:e}");
        assert!(max < 1e-5 && rel < 1e-5);
    }
}

#[test]
fn capped_regions_do_not_reactivate_changed_patches() {
    let mut state = Cache::default();
    state.select_regions(&[1.; 4 * 128], 2);
    let mut v = [2.; 4 * 128];
    v[2 * 128..].fill(3.);
    state.select_top_regions(&v, 2);
    assert_eq!(state.active, [false, false, true, true]);
    state.select_regions(&[1.; 4 * 128], 2);
    assert!(state.active.iter().all(|x| *x));
}

#[test]
fn photon_biased_projections_and_head_epilogue_are_bit_exact() {
    let start = std::time::Instant::now();
    let graph = miniature(3);
    for (n, k, o) in [(1, 256, 31), (7, 53, 17), (13, 512, 64), (16, 128, 64)] {
        let x = Fixture.tensor("x", &[n, k]).unwrap();
        let weights = Fixture.tensor("p.weight", &[o, k]).unwrap();
        let bias = Fixture.tensor("p.bias", &[o]).unwrap();
        let got = graph.linear(&Fixture, "p", &x, k, o, true).unwrap();
        for (row, y) in x.chunks_exact(k).zip(got.chunks_exact(o)) {
            for (j, w) in weights.chunks_exact(k).enumerate() {
                assert_eq!(
                    y[j].to_bits(),
                    (crate::reference::dot(row, w) + bias[j]).to_bits()
                )
            }
        }
    }
    let (d, hd, n) = (64, 16, 69);
    let mut qkv = Fixture.tensor("qkv", &[n, 3 * d]).unwrap();
    let gain = Fixture.tensor("g", &[hd]).unwrap();
    let packed = head_major(&qkv, n, d, hd, 3, |_, k| norm(k, &gain, 1e-5));
    let got = attention_rows(&qkv, &packed, n, hd, 3, None, None, d);
    for r in qkv.chunks_exact_mut(3 * d) {
        norm(&mut r[d..2 * d], &gain, 1e-5)
    }
    let expected = attention_rows(&qkv, &[], n, hd, 1, None, None, d);
    assert!(got
        .iter()
        .zip(expected)
        .all(|(x, y)| x.to_bits() == y.to_bits()));
    eprintln!("PHOTON synthetic parity {:?}", start.elapsed());
}
