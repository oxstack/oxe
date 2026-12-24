//! Experimental greedy CPU head. Portable tests can also run with
//! `rustc --edition 2024 -O --test crates/model/src/cert_head_v2.rs`.
//!
//! With y=U'x, z=x-Uy and r=w-Up (p includes BF16 rounding),
//! w'x = p'y + (Hr)'Hz + (U'r)'y. Dropping the last term would be
//! unsound even with a perfectly orthogonal U. We measure its coefficient
//! directly. H is block diagonal with normalized 64-point butterflies.
//! The coded residual replaces Hr, so only its error multiplies ||z||.
//!
//! Bound arithmetic uses f64. At d<=4096 a reduction costs gamma_4096
//! < 5e-13 in absolute-product units. With 64 unit columns even bounding
//! ||U|| by 8, the projection, subtraction, six butterfly levels and
//! subsequent reductions cost < 1e-6 ||w|| ||x|| (including upward
//! padding of stored f32 norms). The larger 1e-3 allowance also covers
//! the target FP32 reduction (gamma_8192 < 0.00049), scale products,
//! integer conversions and activation reconstruction. For affine blocks
//! use || |scale*q|+|min| ||, before cancellation. Inputs are bounded
//! against overflow. The absolute floor covers flushed FP32 intermediates.
use std::ops::Range;
const K: usize = 64;
const EMPTY: (f32, u32) = (f32::NEG_INFINITY, u32::MAX);
type Pair = [(f32, u32); 2];

#[derive(Clone)]
struct Row {
    p: [u16; K],
    error: f32,
    leak: f32,
    envelope: f32,
    scale: f32,
    coded_norm: f32,
}

pub(crate) struct CertHeadV2 {
    u: Vec<f32>,
    rows: Vec<Row>,
    codes: Vec<u8>,
    d: usize,
}
pub(crate) struct Query {
    y: [f64; K],
    hz: Vec<f64>,
    rem: f64,
    norm: f64,
    yn: f64,
}

fn dot(a: &[f32], b: &[f32]) -> f64 {
    let mut s = [0.; 8];
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0.iter()) {
        for j in 0..8 {
            s[j] += a[j] as f64 * b[j] as f64;
        }
    }
    s.iter().sum()
}
fn norm(a: &[f64]) -> f64 {
    a.iter().map(|v| v * v).sum::<f64>().sqrt()
}
fn wht(a: &mut [f64]) {
    for h in [1, 2, 4, 8, 16, 32] {
        for chunk in a.chunks_exact_mut(2 * h) {
            let (l, r) = chunk.split_at_mut(h);
            for (x, y) in l.iter_mut().zip(r) {
                (*x, *y) = (*x + *y, *x - *y);
            }
        }
    }
    for x in a {
        *x *= 0.125;
    }
}
fn project(u: &[f32], x: &[f32]) -> [f64; K] {
    std::array::from_fn(|j| dot(&u[j * x.len()..][..x.len()], x))
}
fn subtract(u: &[f32], p: &[f64; K], x: &[f32]) -> Vec<f64> {
    let mut r: Vec<_> = x.iter().map(|&a| a as f64).collect();
    for (col, a) in u.chunks_exact(x.len()).zip(p) {
        for (v, b) in r.iter_mut().zip(col) {
            *v -= a * (*b as f64);
        }
    }
    r
}
fn expand(v: u16) -> f64 {
    f32::from_bits((v as u32) << 16) as f64
}
fn up(x: f64) -> f32 {
    (x as f32).next_up()
}

// One pass sparse randomized range finder on W'. Each vocabulary row
// contributes to one signed sketch column. Reorthogonalize twice, using
// coordinate vectors to complete a rank-deficient sketch.
fn basis(n: usize, d: usize, read: &impl Fn(usize, &mut [f32]) -> f64) -> Option<Vec<f32>> {
    let mut sketch = vec![0f32; 2 * K * d];
    let mut x = vec![0.; d];
    let mut seed = 0x762d_913b_a502_6b39u64;
    for i in 0..n {
        if !(0.0..=1e12).contains(&read(i, &mut x)) {
            return None;
        }
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        let j = (seed as usize % (2 * K)) * d;
        let sign = if seed >> 63 == 0 { 1. } else { -1. };
        for (v, a) in sketch[j..j + d].iter_mut().zip(&x) {
            *v += sign * a;
        }
    }
    // One block power iteration on the sketched covariance S'S,
    // followed by QR. No second read of W for subspace iteration.
    let mut u = vec![0.; K * d];
    for column in u.chunks_exact_mut(d) {
        for a in &mut x {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            *a = if seed >> 63 == 0 { 1. } else { -1. };
        }
        for row in sketch.chunks_exact(d) {
            let alpha = dot(row, &x) as f32;
            for (v, b) in column.iter_mut().zip(row) {
                *v += alpha * b;
            }
        }
    }
    let mut axis = 0;
    for j in 0..K {
        let (prev, rest) = u.split_at_mut(j * d);
        let v = &mut rest[..d];
        loop {
            for _ in 0..2 {
                for col in prev.chunks_exact(d) {
                    let a = dot(col, v) as f32;
                    for (b, c) in v.iter_mut().zip(col) {
                        *b -= a * c;
                    }
                }
            }
            let len = dot(v, v).sqrt();
            if len > 1e-10 {
                for b in v.iter_mut() {
                    *b /= len as f32;
                }
                if dot(v, v) < 1.001 && prev.chunks_exact(d).all(|c| dot(c, v).abs() < 1e-5) {
                    break;
                }
            }
            v.fill(0.);
            *v.get_mut(axis)? = 1.;
            axis += 1;
        }
    }
    Some(u)
}

fn encode(u: &[f32], gram: &[[f64; K]], w: &[f32], envelope: f64, bytes: &mut [u8]) -> Row {
    let y = project(u, w);
    let p = y.map(|v| (((v as f32).to_bits() + 0x8000) >> 16) as u16);
    let decoded = p.map(expand);
    let mut r = subtract(u, &decoded, w);
    // U'r = U'w - (U'U)p. The small Gram matrix avoids another
    // d-by-64 reduction per row and preserves the orthogonality defect.
    let leak = gram
        .iter()
        .zip(y)
        .map(|(row, y)| {
            let s = row.iter().zip(&decoded).map(|(a, b)| a * b).sum::<f64>();
            (y - s).powi(2)
        })
        .sum::<f64>()
        .sqrt();
    wht(&mut r);
    // Gaussian four-level initialization, followed by a least-squares update.
    let mut scale = 0.49 * norm(&r) / (w.len() as f64).sqrt();
    let (mut xy, mut yy) = (0., 0.);
    for &a in &r {
        let y = if a.abs() > 2. * scale { 3. } else { 1. };
        xy += a.abs() * y;
        yy += y * y;
    }
    scale = (xy / yy) as f32 as f64;
    let (mut err, mut sq) = (0., 0.);
    for (byte, chunk) in bytes.iter_mut().zip(r.as_chunks::<4>().0.iter()) {
        for (j, &a) in chunk.iter().enumerate() {
            let outer = a.abs() > 2. * scale;
            let code = if a < 0. {
                1 - u8::from(outer)
            } else {
                2 + u8::from(outer)
            };
            *byte |= code << (2 * j);
            let q = scale * (2. * code as f64 - 3.);
            err += (a - q).powi(2);
            sq += q * q;
        }
    }
    Row {
        p,
        error: up(err.sqrt()),
        leak: up(leak),
        envelope: up(envelope),
        scale: scale as f32,
        coded_norm: up(sq.sqrt()),
    }
}

impl CertHeadV2 {
    // read writes one row and returns the norm before affine cancellation.
    pub(crate) fn build(
        n: usize,
        d: usize,
        read: impl Fn(usize, &mut [f32]) -> f64 + Sync,
    ) -> Option<Self> {
        if !(K..=4096).contains(&d)
            || !d.is_multiple_of(K)
            || !(16..=300_000).contains(&n)
            || n * (size_of::<Row>() + d / 4) > 256 << 20
        {
            return None;
        }
        let u = basis(n, d, &read)?;
        let gram: Vec<_> = u.chunks_exact(d).map(|col| project(&u, col)).collect();
        let mut codes = vec![0; n * d / 4];
        let mut rows = Vec::with_capacity(n);
        let chunk = n.div_ceil(8);
        std::thread::scope(|s| {
            let mut jobs = Vec::new();
            for (i, part) in codes.chunks_mut(chunk * d / 4).enumerate() {
                let (u, gram, read) = (&u, &gram, &read);
                jobs.push(s.spawn(move || {
                    let mut w = vec![0.; d];
                    part.chunks_exact_mut(d / 4)
                        .enumerate()
                        .map(|(j, b)| {
                            let env = read(i * chunk + j, &mut w);
                            encode(u, gram, &w, env, b)
                        })
                        .collect::<Vec<_>>()
                }));
            }
            for job in jobs {
                rows.extend(job.join().unwrap());
            }
        });
        Some(Self { u, rows, codes, d })
    }

    pub(crate) fn query(&self, x: &[f32]) -> Option<Query> {
        if x.len() != self.d {
            return None;
        }
        let len = dot(x, x).sqrt();
        if !(1e-12..=1e12).contains(&len) {
            return None;
        }
        let y = project(&self.u, x);
        let yn = norm(&y);
        // Cheap rejection before reconstructing z. Rejecting early is
        // always safe, even for a slightly nonorthogonal basis.
        if yn < 0.96 * len {
            return None;
        }
        let mut hz = subtract(&self.u, &y, x);
        let rem = norm(&hz);
        if rem > 0.25 * len {
            return None;
        }
        wht(&mut hz);
        Some(Query {
            y,
            hz,
            rem,
            norm: len,
            yn,
        })
    }

    fn screen(&self, q: &Query, range: Range<usize>) -> (Vec<f64>, [usize; 16]) {
        let mut seeds = [usize::MAX; 16];
        let mut top = [f64::NEG_INFINITY; 16];
        let mut upper = Vec::with_capacity(range.len());
        for i in range {
            let row = &self.rows[i];
            let mut sums = [0.; 8];
            for (a, b) in row
                .p
                .as_chunks::<8>()
                .0
                .iter()
                .zip(q.y.as_chunks::<8>().0.iter())
            {
                for j in 0..8 {
                    sums[j] += expand(a[j]) * b[j];
                }
            }
            let low = sums.iter().sum::<f64>();
            let slack = row.error as f64 * q.rem
                + row.leak as f64 * q.yn
                + 0.001 * row.envelope as f64 * q.norm
                + 1e-15;
            // Lazy proxy. If even Cauchy cannot enter the proxy top 16,
            // retain its conservative bound without fetching the codes.
            let coarse = low + row.coded_norm as f64 * q.rem * 1.000001 + 1e-15;
            if coarse < top[15] {
                upper.push(coarse + slack);
                continue;
            }
            let bytes = &self.codes[i * self.d / 4..][..self.d / 4];
            let mut s = 0.;
            for (&b, x) in bytes.iter().zip(q.hz.as_chunks::<4>().0.iter()) {
                for (j, v) in x.iter().enumerate() {
                    s += v * (2. * ((b >> (2 * j)) & 3) as f64 - 3.);
                }
            }
            let proxy = low + s * row.scale as f64;
            upper.push(proxy + slack);
            if proxy > top[15] {
                let mut t = 15;
                while t > 0 && proxy > top[t - 1] {
                    top[t] = top[t - 1];
                    seeds[t] = seeds[t - 1];
                    t -= 1;
                }
                top[t] = proxy;
                seeds[t] = i;
            }
        }
        (upper, seeds)
    }

    // One worker's partition. Exact calls operate on native row groups.
    // Each group is visited at most once and shared across all lanes.
    pub(crate) fn refine(
        &self,
        range: Range<usize>,
        group: usize,
        queries: &[Query],
        candidates: &[usize],
        mut exact: impl FnMut(usize, &mut [[f32; 8]]),
    ) -> (Vec<Pair>, usize) {
        let mut used = vec![false; range.len() / group];
        let mut best = vec![[EMPTY; 2]; queries.len()];
        let mut count = 0;
        let mut tile = vec![[0.; 8]; queries.len()];
        let mut visit = |g: usize, best: &mut [Pair]| {
            count += group;
            let i = range.start + g * group;
            exact(i, &mut tile);
            for (scores, pair) in tile.iter().zip(best.iter_mut()) {
                for (j, &score) in scores[..group].iter().enumerate() {
                    let item = (score, (i + j) as u32);
                    let beats = |a: (f32, u32)| score > a.0 || (score == a.0 && item.1 < a.1);
                    if beats(pair[0]) {
                        pair[1] = pair[0];
                        pair[0] = item;
                    } else if beats(pair[1]) {
                        pair[1] = item;
                    }
                }
            }
        };
        let mut bounds = Vec::new();
        for q in queries {
            let (upper, seeds) = self.screen(q, range.clone());
            bounds.push(upper);
            for i in seeds.into_iter().chain(candidates.iter().copied()) {
                if range.contains(&i) {
                    used[(i - range.start) / group] = true;
                }
            }
        }
        for (g, &seed) in used.iter().enumerate() {
            if seed {
                visit(g, &mut best);
            }
        }
        // The winner cut alone would silently corrupt the runner-up.
        // Equality survives, including a lower ID than any seed.
        for (g, &seed) in used.iter().enumerate() {
            if !seed
                && bounds
                    .iter()
                    .zip(&best)
                    .any(|(b, p)| b[g * group..][..group].iter().any(|&u| u >= p[1].0 as f64))
            {
                visit(g, &mut best);
            }
        }
        (best, count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn random(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
        (*seed >> 32) as i32 as f32 / 2147483648.
    }
    fn sample(seed: &mut u64, d: usize, noise: f32) -> Vec<f32> {
        (0..d)
            .map(|j| random(seed) * if j < K { 1. } else { noise })
            .collect()
    }
    fn fixture(n: usize, d: usize, noise: f32) -> Vec<f32> {
        let mut seed = 862;
        let mut w = Vec::with_capacity(n * d);
        for _ in 0..n {
            w.extend(sample(&mut seed, d, noise));
        }
        w
    }
    fn build(w: &[f32], d: usize) -> CertHeadV2 {
        CertHeadV2::build(w.len() / d, d, |i, x| {
            x.copy_from_slice(&w[i * d..][..d]);
            dot(x, x).sqrt()
        })
        .unwrap()
    }
    fn score(w: &[f32], x: &[f32], i: usize) -> f32 {
        let mut s = [0f32; 8];
        for (a, b) in w[i * x.len()..][..x.len()]
            .as_chunks::<8>()
            .0
            .iter()
            .zip(x.as_chunks::<8>().0.iter())
        {
            for j in 0..8 {
                s[j] += a[j] * b[j];
            }
        }
        s.iter().sum()
    }
    fn dense(w: &[f32], x: &[f32]) -> Pair {
        let mut p = [EMPTY; 2];
        for i in 0..w.len() / x.len() {
            let v = score(w, x, i);
            if v > p[0].0 {
                p[1] = p[0];
                p[0] = (v, i as u32);
            } else if v > p[1].0 {
                p[1] = (v, i as u32);
            }
        }
        p
    }
    fn bits(p: Pair) -> [(u32, u32); 2] {
        p.map(|(v, i)| (v.to_bits(), i))
    }
    #[test]
    fn cert_head_v2_soundness() {
        let (n, d) = (256, 128);
        let mut w = fixture(n, d, 0.035);
        w.copy_within(0..d, (n - 1) * d);
        w.copy_within(0..d, (n - 2) * d);
        w[(n - 2) * d] = w[0].next_up();
        let h = build(&w, d);
        let mut seed = 103;
        let mut screened = 0;
        for batch in 0..80 {
            let mut xs = Vec::new();
            let mut qs = Vec::new();
            for lane in 0..16 {
                let mut x = sample(&mut seed, d, if batch % 10 == 0 { 1. } else { 0.08 });
                if lane == 0 {
                    x.copy_from_slice(&w[..d]);
                }
                if lane == 1 {
                    x.fill(0.);
                    x[batch % 64] = 1.;
                }
                if let Some(q) = h.query(&x) {
                    let (upper, _) = h.screen(&q, 0..n);
                    for (i, u) in upper.iter().enumerate() {
                        assert!(score(&w, &x, i) as f64 <= *u);
                    }
                    xs.push(x);
                    qs.push(q);
                }
            }
            let (pairs, _) = h.refine(0..n, 8, &qs, &[17, 17, n - 1, n], |i, tile| {
                for (x, out) in xs.iter().zip(tile) {
                    for (j, v) in out.iter_mut().enumerate() {
                        *v = score(&w, x, i + j);
                    }
                }
            });
            for (p, x) in pairs.into_iter().zip(xs) {
                assert_eq!(bits(p), bits(dense(&w, &x)));
                screened += 1;
            }
        }
        assert!(screened >= 1000, "{screened}");
        eprintln!("screened {screened}/1280");
        assert!(h.query(&sample(&mut seed, d, 1.)).is_none());
        for v in [0., f32::NAN, f32::INFINITY, f32::MAX] {
            assert!(h.query(&vec![v; d]).is_none());
        }
    }
    #[test]
    fn cert_head_v2_bf16_collisions_outside_seeds() {
        // All 18 projections round to one. With z=0 the quantizer
        // contributes nothing, so only the projection correction can
        // recover the exact winners beyond the first sixteen IDs.
        let mut w = vec![0.; 128 * K];
        for row in w.as_chunks_mut::<K>().0.iter_mut().take(16) {
            row[0] = 1.;
        }
        w[64 * K] = 1.001;
        w[123 * K] = 1.002;
        let h = build(&w, K);
        let mut x = [0.; K];
        x[0] = 1.;
        let q = h.query(&x).unwrap();
        let (_, seeds) = h.screen(&q, 0..128);
        assert!(!seeds.contains(&64) && !seeds.contains(&123));
        let mut visited = Vec::new();
        let (best, _) = h.refine(0..128, 1, &[q], &[98, 98], |i, out| {
            visited.push(i);
            out[0][0] = score(&w, &x, i);
        });
        assert_eq!(visited.iter().filter(|&&i| i == 98).count(), 1);
        assert_eq!(bits(best[0]), bits(dense(&w, &x)));
    }

    #[test]
    fn cert_head_v2_ties_and_survival() {
        let (n, d) = (2048, 128);
        let mut w = vec![0.; n * d];
        for i in [31, 1024, 2000] {
            w[i * d] = 1.;
        }
        let mut x = vec![0.; d];
        x[0] = 1.;
        for a in [1., 1f32.next_up()] {
            w[2000 * d] = a;
            let h = build(&w, d);
            let (best, count) = h.refine(0..n, 1, &[h.query(&x).unwrap()], &[2000], |i, out| {
                out[0][0] = score(&w, &x, i)
            });
            assert_eq!(bits(best[0]), bits(dense(&w, &x)));
            assert!(count * 100 <= n);
        }
    }

    #[test]
    #[ignore = "full-size synthetic FP32 benchmark"]
    fn cert_head_v2_bench() {
        let d = 2048;
        for n in [130560, 248320] {
            let w = fixture(n, d, 0.002);
            let start = Instant::now();
            let h = build(&w, d);
            let build = start.elapsed();
            let mut seed = 82;
            let mut dense_us = 0;
            let mut cert_us = 0;
            let mut rows = 0;
            for _ in 0..8 {
                let x = sample(&mut seed, d, 0.004);
                let t = Instant::now();
                let p = dense(&w, &x);
                dense_us += t.elapsed().as_micros();
                let t = Instant::now();
                let (b, c) = h.refine(0..n, 8, &[h.query(&x).unwrap()], &[], |i, out| {
                    for (j, v) in out[0].iter_mut().enumerate() {
                        *v = score(&w, &x, i + j);
                    }
                });
                cert_us += t.elapsed().as_micros();
                rows += c;
                assert_eq!(bits(p), bits(b[0]));
            }
            let x = sample(&mut seed, d, 1.);
            let t = Instant::now();
            for _ in 0..128 {
                assert!(h.query(std::hint::black_box(&x)).is_none());
            }
            let guard = t.elapsed().as_nanos() / 128;
            eprintln!("{n} build={build:?} bytes={} rows={rows}/{} dense_us={dense_us}/8 cert_us={cert_us}/8 guard_ns={guard}",h.u.capacity()*4+h.rows.capacity()*size_of::<Row>()+h.codes.capacity(),8*n);
        }
    }
}
