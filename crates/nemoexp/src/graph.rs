mod dsa;
use super::{
    cache::Cache,
    descriptor::{Ffn, Mixer},
    mxfp4,
    weights::{Buffers, Plan, Weights},
    Batch, Result, Row, Shape,
};
use crate::engine::overlap::{Controller, Schedule};
use crate::stats::Stats;
use half::f16;
use rayon::prelude::*;
use std::time::Instant;

fn dot(x: &[f32], y: &[f32]) -> f32 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn sig(x: f32) -> f32 {
    1. / (1. + (-x).exp())
}
pub(crate) fn norm(x: &mut [f32], w: &[f32], bias: Option<&Row>) {
    if bias.is_some() {
        let mean = x.iter().sum::<f32>() / x.len() as f32;
        for a in &mut *x {
            *a -= mean
        }
    }
    let eps = if bias.is_some() { 1e-6 } else { 1e-5 };
    let r = (dot(x, x) / x.len() as f32 + eps).sqrt().recip();
    for (i, a) in x.iter_mut().enumerate() {
        *a = *a * r * w[i] + bias.map_or(0., |b| b[i])
    }
}
pub(crate) fn normalized(mut x: Batch, w: &Row) -> Batch {
    crate::dispatch::normalize(&mut x, |row| norm(row, w, None));
    x
}
pub(crate) fn add(x: &mut Batch, y: Batch) {
    for (a, b) in x.iter_mut().flatten().zip(y.into_iter().flatten()) {
        *a += b
    }
}
fn softmax(x: &mut [f32]) {
    let max = x.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut sum = 0.;
    for v in &mut *x {
        *v = (*v - max).exp();
        sum += *v
    }
    for v in x {
        *v /= sum
    }
}
pub(crate) type Streams = Vec<[Row; 3]>;
pub(crate) fn read(streams: &[[Row; 3]], a: &Row, r: Option<&Row>) -> (Batch, Batch) {
    let mut x = vec![];
    let mut short = vec![];
    for rows in streams {
        let mut u = vec![0.; rows[0].len()];
        let mut v = if r.is_some() { u.clone() } else { vec![] };
        for i in 0..3 {
            for (j, &val) in rows[i].iter().enumerate() {
                u[j] += a[i] * val;
                if let Some(r) = r {
                    v[j] += r[i] * val
                }
            }
        }
        x.push(u);
        if r.is_some() {
            short.push(v)
        }
    }
    (x, short)
}
// Read the same three pre-mixer streams once. Each lane of the paired
// sum of squares follows the scalar dot product in channel order.
#[cfg(nemo_asm)]
fn shortcut_norm(
    streams: &[[Row; 3]],
    a: &[f32],
    r: &[f32],
    attn: &[f32],
    routed: &[f32],
) -> (Batch, Batch) {
    unsafe extern "C" {
        fn nemo_hc_read(ptrs: *const *const f32, n: usize, eps: f32);
    }
    assert!(a.len() >= 3 && r.len() >= 3);
    streams
        .iter()
        .map(|[x, y, z]| {
            let n = x.len();
            assert!(n > 0 && n.is_multiple_of(4));
            let mut u = vec![0.; n];
            let mut v = vec![0.; n];
            let ptrs = [
                x.as_ptr(),
                y[..n].as_ptr(),
                z[..n].as_ptr(),
                a.as_ptr(),
                r.as_ptr(),
                u.as_mut_ptr().cast_const(),
                v.as_mut_ptr().cast_const(),
                attn[..n].as_ptr(),
                routed[..n].as_ptr(),
            ];
            // SAFETY: n spans complete NEON vectors in all five inputs and
            // both disjoint outputs. The two coefficient triples are checked above.
            unsafe { nemo_hc_read(ptrs.as_ptr(), n, 1e-5) };
            (u, v)
        })
        .unzip()
}

pub(crate) fn write(
    streams: &mut [[Row; 3]],
    x: impl IntoIterator<Item = impl AsRef<[f32]>>,
    m: &Row,
    w: &Row,
) {
    for (rows, v) in streams.iter_mut().zip(x) {
        let v = v.as_ref();
        #[cfg(nemo_asm)]
        if v.len() == crate::NANO.d && rows.iter().all(|r| r.len() == crate::NANO.d) {
            unsafe extern "C" {
                fn nemo_hc_write(
                    a: *mut f32,
                    b: *mut f32,
                    c: *mut f32,
                    x: *const f32,
                    m: *const f32,
                    w: *const f32,
                    n: usize,
                );
            }
            let [a, b, c] = rows;
            const {
                assert!(crate::NANO.d > 0 && crate::NANO.d.is_multiple_of(4));
            }
            // SAFETY: equal full-width rows, disjoint mutable streams,
            // and two checked triples of read-only coefficients.
            unsafe {
                nemo_hc_write(
                    a.as_mut_ptr(),
                    b.as_mut_ptr(),
                    c.as_mut_ptr(),
                    v.as_ptr(),
                    m[..3].as_ptr(),
                    w[..3].as_ptr(),
                    crate::NANO.d,
                )
            };
            continue;
        }
        for i in 0..3 {
            for (a, b) in rows[i].iter_mut().zip(v) {
                *a = m[i] * *a + w[i] * b
            }
        }
    }
}

#[derive(Default, Clone)]
pub(crate) struct Gdp {
    pub(crate) conv: Row,
    pub(crate) oldest: usize,
    pub(crate) state: Row,
}
#[cfg(test)]
impl PartialEq for Gdp {
    fn eq(&self, other: &Self) -> bool {
        let words = |v: &Row| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        let history = |g: &Gdp| {
            let mut data = words(&g.conv);
            data.rotate_left(g.oldest * (g.conv.len() / 3));
            data
        };
        history(self) == history(other) && words(&self.state) == words(&other.state)
    }
}
pub(crate) struct Delta {
    raw: Row,
    decay: Row,
    beta: Row,
}
// Each lane is an independent original [dv][dk] row. Accumulate dk in
// increasing order, including the negative-zero identity of f32::sum.
#[cfg(test)]
fn project(state: &[f32], key: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "aarch64")]
    if out.len() == 64 && std::arch::is_aarch64_feature_detected!("dotprod") {
        use std::arch::aarch64::*;
        // SAFETY: dotprod implies NEON. Each row and output has 16 complete vectors.
        unsafe {
            let mut sums = [vdupq_n_f32(-0.); 16];
            for (row, &k) in state.as_chunks::<64>().0.iter().zip(key) {
                for (sum, x) in sums.iter_mut().zip(row.as_chunks::<4>().0) {
                    *sum = vaddq_f32(*sum, vmulq_n_f32(vld1q_f32(x.as_ptr()), k));
                }
            }
            for (o, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(sums) {
                vst1q_f32(o.as_mut_ptr(), v)
            }
        }
        return;
    }
    out.fill(-0.);
    for (row, k) in state.chunks_exact(out.len()).zip(key) {
        for (dst, x) in out.iter_mut().zip(row) {
            *dst += x * k
        }
    }
}
#[cfg(test)]
fn reflect(state: &mut [f32], key: &[f32], diff: &[f32]) {
    #[cfg(target_arch = "aarch64")]
    if diff.len() == 64 && std::arch::is_aarch64_feature_detected!("dotprod") {
        use std::arch::aarch64::*;
        // SAFETY: dotprod implies NEON. Fixed four-lane chunks cover both buffers.
        unsafe {
            let d = diff.as_chunks::<64>().0[0].as_chunks::<4>().0;
            let values: [_; 16] = std::array::from_fn(|i| vld1q_f32(d[i].as_ptr()));
            for (row, &k) in state.as_chunks_mut::<64>().0.iter_mut().zip(key) {
                for (x, v) in row.as_chunks_mut::<4>().0.iter_mut().zip(values) {
                    vst1q_f32(
                        x.as_mut_ptr(),
                        vaddq_f32(vld1q_f32(x.as_ptr()), vmulq_n_f32(v, k)),
                    );
                }
            }
        }
        return;
    }
    for (row, k) in state.chunks_exact_mut(diff.len()).zip(key) {
        for (x, d) in row.iter_mut().zip(diff) {
            *x += d * k
        }
    }
}
#[derive(Default)]
pub(crate) struct GdpScratch {
    buffers: [Buffers; 6],
    raw: Row,
    mixed: Row,
    gate: Row,
    heads: Row,
    committed: Vec<Delta>,
}

fn conv_row(input: [&[f32]; 4], kernel: &[f32], out: &mut [f32]) {
    #[cfg(nemo_graph_asm)]
    if matches!(out.len(), 64 | 128) {
        neon::conv(input, kernel, out);
        for v in out {
            *v *= sig(*v);
        }
        return;
    }
    conv_reference(input, kernel, out);
}

fn conv_reference(input: [&[f32]; 4], kernel: &[f32], out: &mut [f32]) {
    let [a, b, c, d] = input;
    #[cfg(not(target_arch = "aarch64"))]
    let start = 0;
    #[cfg(target_arch = "aarch64")]
    let mut start = 0;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        assert!(input.iter().all(|r| r.len() >= out.len()) && kernel.len() / 4 >= out.len());
        for block in out.as_chunks_mut::<16>().0 {
            // SAFETY: each group reads four channels and 16 interleaved
            // coefficients within this checked block. No horizontal reductions.
            unsafe {
                for j in (0..16).step_by(4) {
                    let i = start + j;
                    let k = vld4q_f32(kernel.as_ptr().add(4 * i));
                    let mut v = vmulq_f32(vld1q_f32(a.as_ptr().add(i)), k.0);
                    v = vaddq_f32(v, vmulq_f32(vld1q_f32(b.as_ptr().add(i)), k.1));
                    v = vaddq_f32(v, vmulq_f32(vld1q_f32(c.as_ptr().add(i)), k.2));
                    v = vaddq_f32(v, vmulq_f32(vld1q_f32(d.as_ptr().add(i)), k.3));
                    vst1q_f32(block.as_mut_ptr().add(j), v);
                }
            }
            for v in block {
                *v *= sig(*v);
            }
            start += 16;
        }
    }
    for (i, dst) in out.iter_mut().enumerate().skip(start) {
        let k = &kernel[4 * i..];
        let v = a[i] * k[0] + b[i] * k[1] + c[i] * k[2] + d[i] * k[3];
        *dst = v * sig(v);
    }
}

// Update a state row before using it in the next ordered projection.
// No other row depends on it until the projection is complete.
fn decay_project(state: &mut [f32], decay: f32, key: &[f32], out: &mut [f32]) {
    // Fixed width lets LLVM keep the 16 independent vectors in registers.
    if out.len() == 64 {
        let mut sums = [-0.; 64];
        for (row, &k) in state.as_chunks_mut::<64>().0.iter_mut().zip(key) {
            for j in 0..64 {
                row[j] *= decay;
                sums[j] += row[j] * k;
            }
        }
        out.copy_from_slice(&sums);
        return;
    }
    out.fill(-0.);
    for (row, &k) in state.chunks_exact_mut(out.len()).zip(key) {
        for (x, y) in row.iter_mut().zip(&mut *out) {
            *x *= decay;
            *y += *x * k;
        }
    }
}

fn reflect_project(state: &mut [f32], key: &[f32], diff: &[f32], next: &[f32], out: &mut [f32]) {
    if out.len() == 64 {
        let diff = &diff.as_chunks::<64>().0[0];
        #[cfg(nemo_graph_asm)]
        {
            unsafe extern "C" {
                fn nemo_reflect64(
                    state: *mut f32,
                    key: *const f32,
                    diff: *const f32,
                    next: *const f32,
                    out: *mut f32,
                    rows: usize,
                );
            }
            let rows = (state.len() / 64).min(key.len()).min(next.len());
            if rows != 0 {
                // SAFETY: rows counts complete, disjoint state rows and available
                // key pairs. Both diff and out span exactly 64 floats.
                unsafe {
                    nemo_reflect64(
                        state.as_mut_ptr(),
                        key.as_ptr(),
                        diff.as_ptr(),
                        next.as_ptr(),
                        out.as_mut_ptr(),
                        rows,
                    );
                }
                return;
            }
        }
        let mut sums = [-0.; 64];
        for ((row, &k), &q) in state.as_chunks_mut::<64>().0.iter_mut().zip(key).zip(next) {
            for j in 0..64 {
                row[j] += diff[j] * k;
                sums[j] += row[j] * q;
            }
        }
        out.copy_from_slice(&sums);
        return;
    }
    out.fill(-0.);
    for ((row, &k), &q) in state.chunks_exact_mut(out.len()).zip(key).zip(next) {
        for ((x, y), &d) in row.iter_mut().zip(&mut *out).zip(diff) {
            *x += d * k;
            *y += *x * q;
        }
    }
}

#[test]
fn reflect_project_order_and_bounds() {
    let mut seed = 39u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) * 1e-9
    };
    for (rows, nk, nq) in [
        (0, 2, 2),
        (1, 1, 1),
        (17, 12, 17),
        (64, 64, 31),
        (128, 128, 128),
    ] {
        let mut state: Vec<_> = (0..rows * 64 + 3).map(|_| sample()).collect();
        let key: Vec<_> = (0..nk).map(|_| sample()).collect();
        let next: Vec<_> = (0..nq).map(|_| sample()).collect();
        let mut diff: [f32; 64] = std::array::from_fn(|_| sample());
        diff[..5].copy_from_slice(&[-0., 0., f32::from_bits(1), -f32::MIN_POSITIVE, 1.]);
        let mut expected = state.clone();
        for _ in 0..3 {
            let mut out = [0.; 64];
            reflect_project(&mut state, &key, &diff, &next, &mut out);
            for j in 0..64 {
                let mut sum = -0.0f32;
                for i in 0..rows.min(nk).min(nq) {
                    let x = &mut expected[i * 64 + j];
                    *x += diff[j] * key[i];
                    sum += *x * next[i];
                }
                assert_eq!(sum.to_bits(), out[j].to_bits());
            }
            assert!(expected
                .iter()
                .zip(&state)
                .all(|(a, b)| a.to_bits() == b.to_bits()));
        }
    }
}

#[cfg(test)]
mod decode_tests;

// The first speculative row has a distinct immutable source. Overwrite
// stale scratch directly, retaining the same two rounded multiplies.
fn decay_from(src: &[f32], state: &mut [f32], decay: f32, key: &[f32], out: &mut [f32]) {
    if out.len() == 64 {
        let mut sums = [-0.; 64];
        for ((row, old), &k) in state
            .as_chunks_mut::<64>()
            .0
            .iter_mut()
            .zip(src.as_chunks::<64>().0)
            .zip(key)
        {
            for j in 0..64 {
                row[j] = old[j] * decay;
                sums[j] += row[j] * k;
            }
        }
        out.copy_from_slice(&sums);
        return;
    }
    out.fill(-0.);
    for ((row, old), &k) in state
        .chunks_exact_mut(out.len())
        .zip(src.chunks_exact(out.len()))
        .zip(key)
    {
        for ((x, &v), y) in row.iter_mut().zip(old).zip(&mut *out) {
            *x = v * decay;
            *y += *x * k;
        }
    }
}

fn normalize_keys(keys: &mut [[f32; crate::NANO.dk]; 4], dk: usize) {
    // Independent lanes for K0, K1, K2 and Q, never a horizontal reduction.
    let mut sums = [-0.; 4];
    #[allow(clippy::needless_range_loop)] // One column across all four rows.
    for j in 0..dk {
        for i in 0..4 {
            sums[i] += keys[i][j] * keys[i][j];
        }
    }
    for (key, sum) in keys.iter_mut().zip(sums) {
        let r = (sum + 1e-6).sqrt().recip();
        for v in &mut key[..dk] {
            *v *= r;
        }
    }
}

pub(crate) fn append_deltas(
    w: &Weights,
    journal: &mut Vec<Delta>,
    [mut raw, k, v, alpha, beta]: [Batch; 5],
    k_buf: &mut Buffers,
    v_buf: &mut Buffers,
) {
    // Q owns the contiguous journal row. Its capacity survives recycling.
    for ((r, key), value) in raw.iter_mut().zip(k).zip(v) {
        r.reserve_exact(key.len() + value.len());
        r.extend_from_slice(&key);
        r.extend_from_slice(&value);
        k_buf.recycle(key);
        v_buf.recycle(value);
    }
    let bias = &w.v["ssm_dt.bias"];
    let decay_scale = &w.v["ssm_a"];

    for ((raw, mut decay), mut beta) in raw.into_iter().zip(alpha).zip(beta) {
        for (i, v) in decay.iter_mut().enumerate() {
            let t = *v + bias[i];
            *v = ((t.max(0.) + (-t.abs()).exp().ln_1p()) * decay_scale[i]).exp()
        }
        for v in &mut beta {
            *v = sig(*v)
        }
        let delta = Delta { raw, decay, beta };
        journal.push(delta);
    }
}

pub(crate) fn scatter_heads(heads: &[f32], s: Shape, rows: &mut [Row]) {
    for (h, head) in heads.chunks_exact(s.dv * rows.len()).enumerate() {
        for (dst, src) in rows.iter_mut().zip(head.chunks_exact(s.dv)) {
            dst[h * s.dv..][..s.dv].copy_from_slice(src);
        }
    }
}

mod gdp_wy;
#[cfg(test)]
pub(crate) mod mixer_tests;
#[cfg(target_arch = "aarch64")]
mod neon;

fn normalized_keys(s: Shape, qk: &[f32], h: usize) -> [[f32; crate::NANO.dk]; 4] {
    let src = [1, 2, 3, 0].map(|i| &qk[(i * s.heads + h) * s.dk..][..s.dk]);
    #[cfg(target_arch = "aarch64")]
    let sums = neon::squares(src);
    #[cfg(not(target_arch = "aarch64"))]
    let sums = src.map(|x| dot(x, x));
    let mut keys = [[0.; crate::NANO.dk]; 4];
    for ((key, x), sum) in keys.iter_mut().zip(src).zip(sums) {
        let r = (sum + 1e-6).sqrt().recip();
        for (y, &v) in key.iter_mut().zip(x) {
            *y = v * r;
        }
    }
    keys
}
// Worker indices follow the dedicated pool's CPU list. Broadcast dispatches
// exactly once per worker, unlike a parallel iterator with work stealing.
// Each mutex hands off disjoint slices to one worker, with no shared writes.
fn static_heads<const N: usize>(
    state: &mut [f32],
    heads: &mut [f32],
    count: usize,
    mut stripes: [&mut [f32]; N],
    mut seed: Option<&mut [f32]>,
    run: impl Fn(usize, &mut [f32], &mut [f32], [&mut [f32]; N], Option<&mut [f32]>) + Sync,
) {
    let workers = crate::dispatch::workers().min(count);
    let size = state.len() / count;
    let width = heads.len() / count;
    let strides = stripes.each_ref().map(|stripe| stripe.len() / count);
    let mut remaining = (state, heads);
    let mut ranges = Vec::with_capacity(workers);
    for i in 0..workers {
        let first = i * count / workers;
        let len = (i + 1) * count / workers - first;
        let (states, rest) = remaining.0.split_at_mut(len * size);
        let (outputs, tail) = remaining.1.split_at_mut(len * width);
        let mut widths = strides.into_iter();
        let parts = stripes.each_mut().map(|stripe| {
            let stride = widths.next().unwrap();
            stripe
                .split_off_mut(..len * stride)
                .unwrap()
                .chunks_exact_mut(stride)
        });
        let seeds = seed.as_mut().map(|v| {
            v.split_off_mut(..len * size)
                .unwrap()
                .chunks_exact_mut(size)
        });
        ranges.push(std::sync::Mutex::new(Some((
            first, states, outputs, parts, seeds,
        ))));
        remaining = (rest, tail);
    }
    crate::dispatch::broadcast(|worker| {
        if let Some(range) = ranges.get(worker) {
            let (first, states, outputs, mut parts, mut seeds) =
                range.lock().unwrap().take().unwrap();
            for (i, (state, output)) in states
                .chunks_exact_mut(size)
                .zip(outputs.chunks_exact_mut(width))
                .enumerate()
            {
                run(
                    first + i,
                    state,
                    output,
                    parts.each_mut().map(|part| part.next().unwrap()),
                    seeds.as_mut().and_then(Iterator::next),
                );
            }
        }
    });
}

pub(crate) fn scan(
    s: Shape,
    state: &mut [f32],
    heads: &mut [f32],
    mixed: &[f32],
    alpha: &Batch,
    beta: &Batch,
) {
    let n = s.heads * (4 * s.dk + 3 * s.dv);
    static_heads(state, heads, s.heads, [], None, |h, state, output, _, _| {
        for (t, (row, out)) in mixed
            .chunks_exact(n)
            .zip(output.chunks_exact_mut(s.dv))
            .enumerate()
        {
            let (qk, val) = row.split_at(4 * s.heads * s.dk);
            let keys = normalized_keys(s, qk, h);
            decay_project(state, alpha[t][h], &keys[0], out);
            let mut diff = [0.; crate::NANO.dv];
            for i in 0..3 {
                let j = i * s.heads + h;
                for ((d, &p), v) in diff.iter_mut().zip(out.iter()).zip(&val[j * s.dv..]) {
                    *d = (v - p) * beta[t][j];
                }
                reflect_project(state, &keys[i], &diff, &keys[i + 1], out);
            }
            for x in out {
                *x /= (s.dk as f32).sqrt();
            }
        }
    });
}
/// One independent recurrence per contiguous chain. KV is append-only until commit.
pub(crate) struct Peer<'a> {
    pub rows: usize,
    pub bank: &'a [Gdp],
    pub scratch: &'a mut [Gdp],
    pub kv: &'a mut [Kv],
}

enum Scan<'a, 'p> {
    Commit,
    Verify(&'a Gdp, &'a mut Vec<Delta>, Option<&'a mut Gdp>),
    Sessions(
        &'a Gdp,
        usize,
        &'a mut [Peer<'p>],
        Option<&'a mut Vec<Delta>>,
    ),
}

impl Gdp {
    #[cfg(feature = "npu-prefill")]
    fn run_hmx(
        &mut self,
        w: &Weights,
        s: Shape,
        x: &Batch,
        scratch: &mut GdpScratch,
        layer: crate::hmx::Layer<'_>,
        stats: &mut Stats,
    ) -> Result<()> {
        let start = Instant::now();
        let rows = x.len();
        let width = s.heads * s.dv;
        scratch
            .raw
            .resize(rows * s.heads * (4 * s.dk + 3 * s.dv), 0.);
        scratch.gate.resize(rows * width, 0.);
        let [_, _, _, _, a_buf, b_buf] = &mut scratch.buffers;
        let (result, (mut alpha, mut beta)) = crate::dispatch::join(
            || layer.gdp(x, &mut scratch.raw, &mut scratch.gate, stats),
            || {
                let input = crate::q8::Shared::new(x);
                (
                    w.m["ssm_alpha"].shared_buffered(&input, a_buf),
                    w.m["ssm_beta"].shared_buffered(&input, b_buf),
                )
            },
        );
        result?;
        stats.gdp_proj_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        let bias = &w.v["ssm_dt.bias"];
        let decay_scale = &w.v["ssm_a"];
        scratch
            .gate
            .par_chunks_mut(width)
            .zip(alpha.par_iter_mut())
            .zip(beta.par_iter_mut())
            .for_each(|((g, a), b)| {
                for v in g {
                    *v *= sig(*v)
                }
                for (j, y) in a.iter_mut().enumerate() {
                    let t = *y + bias[j];
                    *y = ((t.max(0.) + (-t.abs()).exp().ln_1p()) * decay_scale[j]).exp();
                }
                for y in b {
                    *y = sig(*y)
                }
            });
        stats.gdp_glue_ns += start.elapsed().as_nanos();
        self.flat_scan(
            w,
            s,
            scratch,
            &alpha,
            &beta,
            layer.for_gdp(s, rows, true),
            stats,
        )?;
        let start = Instant::now();
        let scales = &w.v["ssm_norm"];
        scratch
            .gate
            .par_chunks_mut(width)
            .enumerate()
            .for_each(|(t, g)| {
                for (h, o) in g.chunks_mut(s.dv).enumerate() {
                    let src = &scratch.heads[(h * rows + t) * s.dv..];
                    for (a, &v) in o.iter_mut().zip(src) {
                        *a *= v;
                    }
                    norm(o, &scales[h * s.dv..], None);
                }
            });
        stats.gdp_glue_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        // The convolution already committed the last three rows. Reuse raw
        // for the final projection until the stream write consumes it.
        layer.output(&scratch.gate, width, &mut scratch.raw[..rows * s.d], stats)?;
        stats.gdp_proj_ns += start.elapsed().as_nanos();
        Ok(())
    }
    #[allow(clippy::too_many_arguments)]
    fn flat_scan(
        &mut self,
        w: &Weights,
        s: Shape,
        buf: &mut GdpScratch,
        alpha: &Batch,
        beta: &Batch,
        #[cfg(feature = "npu-prefill")] gdp_hvx: Option<crate::hmx::Layer<'_>>,
        stats: &mut Stats,
    ) -> Result<()> {
        let start = Instant::now();
        let rows = alpha.len();
        let n = s.heads * (4 * s.dk + 3 * s.dv);
        self.conv.resize(3 * n, 0.);
        self.state.resize(s.heads * s.dk * s.dv, 0.);
        let kernel = &w.v["ssm_conv1d"];
        let history = |i: usize| {
            if i < 3 {
                &self.conv[(self.oldest + i) % 3 * n..][..n]
            } else {
                &buf.raw[(i - 3) * n..][..n]
            }
        };
        buf.mixed.resize(rows * n, 0.);
        buf.mixed
            .par_chunks_mut(n)
            .enumerate()
            .for_each(|(t, row)| {
                conv_row([t, t + 1, t + 2, t + 3].map(history), kernel, row);
            });
        self.oldest = (self.oldest + rows) % 3;
        for (i, row) in buf.raw.rchunks_exact(n).take(3).enumerate() {
            let slot = (self.oldest + 2 - i) % 3;
            self.conv[slot * n..][..n].copy_from_slice(row);
        }
        stats.gdp_conv_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        buf.heads.resize(s.heads * s.dv * rows, 0.);
        #[cfg(feature = "npu-prefill")]
        if let Some(layer) = gdp_hvx {
            let a_refs: Vec<&[f32]> = alpha.iter().map(Vec::as_slice).collect();
            let b_refs: Vec<&[f32]> = beta.iter().map(Vec::as_slice).collect();
            layer.gdp_scan(
                s,
                rows,
                &buf.mixed,
                &a_refs,
                &b_refs,
                None,
                &mut self.state,
                &mut buf.heads,
                false,
                stats,
            )?;
            return Ok(());
        }
        #[cfg(target_os = "macos")]
        if (s.heads, s.dk, s.dv) == (24, 128, 64)
            && match rows {
                1..=256 if crate::metal::experimental() => crate::metal::gdp_scan(
                    &mut self.state,
                    &mut buf.heads,
                    &buf.mixed,
                    alpha,
                    beta,
                    true,
                    None,
                    None,
                ),
                1024 | 4096 => {
                    crate::metal::gdp_wy(&mut self.state, &mut buf.heads, &buf.mixed, alpha, beta)
                }
                _ => false,
            }
        {
            stats.gdp_scan_ns += start.elapsed().as_nanos();
            return Ok(());
        }
        // Keep speculative verify widths (<= MAX_VERIFY_ROWS) bit-exact with `scan()`;
        // accelerate real Nano prefill chunks via bare-metal ARM64 NEON Chunkwise WY.
        if s.dk == crate::NANO.dk
            && s.dv == crate::NANO.dv
            && (alpha.len() > crate::MAX_VERIFY_ROWS || (stats.prefilling && alpha.len() > 24))
        {
            gdp_wy::scan_wy::<8, 24>(s, &mut self.state, &mut buf.heads, &buf.mixed, alpha, beta);
        } else {
            scan(s, &mut self.state, &mut buf.heads, &buf.mixed, alpha, beta);
        }
        stats.gdp_scan_ns += start.elapsed().as_nanos();
        Ok(())
    }

    #[cfg(feature = "npu-prefill")]
    #[allow(clippy::too_many_arguments)]
    fn decode_hvx(
        &mut self,
        w: &Weights,
        s: Shape,
        deltas: &[Delta],
        source: Option<(&Gdp, Option<&mut Gdp>)>,
        gate: Option<&[Row]>,
        heads: &mut Row,
        layer: crate::hmx::Layer<'_>,
        stats: &mut Stats,
    ) -> Result<()> {
        if deltas.is_empty() {
            return Ok(());
        }
        let n = deltas[0].raw.len();
        let (base, mut prefix) = match source {
            Some((g, p)) => (Some(g), p),
            None => (None, None),
        };
        // Mirror CPU decode(): clear stale scratch before filtering an empty base.
        if base.is_some_and(|g| g.state.is_empty()) {
            self.conv.clear();
            self.oldest = 0;
            self.state.clear();
        }
        let base = base.filter(|g| !g.state.is_empty());
        self.conv.resize(3 * n, 0.);
        self.state.resize(s.heads * s.dk * s.dv, 0.);
        let kernel = &w.v["ssm_conv1d"];
        let mut oldest = if let Some(g) = base {
            self.conv.clone_from(&g.conv);
            g.oldest
        } else {
            self.oldest
        };
        let rows = deltas.len();
        let head_stride = s.heads * s.dv;
        heads.resize(head_stride * rows, 0.);
        let mut mixed = vec![0f32; n];
        let mut row_heads = if rows > 1 {
            vec![0f32; head_stride]
        } else {
            Vec::new()
        };
        // Step one token per HVX call so plain decode, multi-token verify,
        // prefix1 capture, and rejected-prefix replay execute identical ops.
        for (t, delta) in deltas.iter().enumerate() {
            let input = [
                &self.conv[oldest * n..][..n],
                &self.conv[((oldest + 1) % 3) * n..][..n],
                &self.conv[((oldest + 2) % 3) * n..][..n],
                &delta.raw[..n],
            ];
            conv_row(input, kernel, &mut mixed);
            self.conv[oldest * n..][..n].copy_from_slice(&delta.raw[..n]);
            oldest = (oldest + 1) % 3;
            self.oldest = oldest;
            let state_in = if t == 0 {
                base.map(|g| g.state.as_slice())
            } else {
                None
            };
            let out_buf: &mut [f32] = if rows == 1 { heads } else { &mut row_heads };
            layer.gdp_scan(
                s,
                1,
                &mixed,
                &[delta.decay.as_slice()],
                &[delta.beta.as_slice()],
                state_in,
                &mut self.state,
                out_buf,
                false,
                stats,
            )?;
            if rows > 1 {
                for h in 0..s.heads {
                    heads[(h * rows + t) * s.dv..][..s.dv]
                        .copy_from_slice(&row_heads[h * s.dv..][..s.dv]);
                }
            }
            if t == 0 {
                if let Some(p) = prefix.take() {
                    p.conv.clone_from(&self.conv);
                    p.oldest = self.oldest;
                    p.state.clone_from(&self.state);
                }
            }
        }
        if let Some(gate) = gate {
            let scales = &w.v["ssm_norm"];
            for h in 0..s.heads {
                for (t, g_row) in gate.iter().enumerate().take(rows) {
                    let out = &mut heads[(h * rows + t) * s.dv..][..s.dv];
                    for (x, &g) in out.iter_mut().zip(&g_row[h * s.dv..]) {
                        *x *= g * sig(g);
                    }
                    norm(out, &scales[h * s.dv..], None);
                }
            }
        }
        Ok(())
    }

    #[cfg(test)]
    fn step_batch(&mut self, w: &Weights, s: Shape, deltas: &[Delta], base: Option<&Gdp>) -> Batch {
        let mut heads = Row::new();
        self.decode(w, s, deltas, base.map(|g| (g, None)), None, &mut heads);
        let mut rows = vec![vec![0.; s.heads * s.dv]; deltas.len()];
        scatter_heads(&heads, s, &mut rows);
        rows
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_head(
        s: Shape,
        deltas: &[Delta],
        base: Option<&Gdp>,
        oldest: usize,
        kernel: &[f32],
        gate: Option<&[Row]>,
        scales: Option<&Row>,
        h: usize,
        state: &mut [f32],
        output: &mut [f32],
        history: [&mut [f32]; 21],
        mut seed: Option<&mut [f32]>,
    ) {
        let size = s.dk * s.dv;
        let n = deltas[0].raw.len();
        // A single head's working set, independent of batch length.
        let mut keys = [[0.; crate::NANO.dk]; 4];
        let mut diff = [0.; crate::NANO.dv];
        for (t, (delta, out)) in deltas.iter().zip(output.chunks_exact_mut(s.dv)).enumerate() {
            let mix = |stripe: usize, offset: usize, dst: &mut [f32]| {
                let input = [t, t + 1, t + 2, t + 3].map(|i| {
                    if i < 3 {
                        let slot = (oldest + i) % 3;
                        match base {
                            Some(g) => &g.conv[slot * n + offset..],
                            None => &history[slot * 7 + stripe][..],
                        }
                    } else {
                        &deltas[i - 3].raw[offset..]
                    }
                });
                conv_row(input, &kernel[4 * offset..], dst);
            };
            for (key, index) in keys.iter_mut().zip([1, 2, 3, 0]) {
                mix(index, (index * s.heads + h) * s.dk, &mut key[..s.dk]);
            }
            normalize_keys(&mut keys, s.dk);
            if let Some(g) = base.filter(|_| t == 0) {
                decay_from(
                    &g.state[h * size..][..size],
                    state,
                    delta.decay[h],
                    &keys[0],
                    out,
                );
            } else {
                decay_project(state, delta.decay[h], &keys[0], out);
            }
            for i in 0..3 {
                let j = i * s.heads + h;
                mix(4 + i, 4 * s.heads * s.dk + j * s.dv, &mut diff[..s.dv]);
                for (d, &p) in diff.iter_mut().zip(out.iter()) {
                    *d = (*d - p) * delta.beta[j];
                }
                reflect_project(state, &keys[i], &diff, &keys[i + 1], out);
            }
            if let Some(dst) = seed.take() {
                dst.copy_from_slice(state);
            }
            for x in &mut *out {
                *x /= (s.dk as f32).sqrt();
            }
            if let (Some(gate), Some(scales)) = (gate, scales) {
                for (x, &g) in out.iter_mut().zip(&gate[t][h * s.dv..]) {
                    *x *= g * sig(g);
                }
                norm(out, &scales[h * s.dv..], None);
            }
        }
        // Commit the last three inputs, including surviving snapshot
        // slots when replaying a short prefix into a dirty scratch bank.
        for (i, dst) in history.into_iter().enumerate() {
            let slot = i / 7;
            let stripe = i % 7;
            let offset = if stripe < 4 {
                (stripe * s.heads + h) * s.dk
            } else {
                4 * s.heads * s.dk + ((stripe - 4) * s.heads + h) * s.dv
            };
            let age = (oldest + deltas.len() + 2 - slot) % 3;
            let src = if age < deltas.len() {
                &deltas[deltas.len() - 1 - age].raw[offset..]
            } else if let Some(g) = base {
                &g.conv[slot * n + offset..]
            } else {
                continue;
            };
            dst.copy_from_slice(&src[..dst.len()]);
        }
    }

    pub(crate) fn decode(
        &mut self,
        w: &Weights,
        s: Shape,
        deltas: &[Delta],
        source: Option<(&Gdp, Option<&mut Gdp>)>,
        gate: Option<&[Row]>,
        heads: &mut Row,
    ) {
        if deltas.is_empty() {
            return;
        }
        let n = deltas[0].raw.len();
        let (base, prefix) = match source {
            Some((g, p)) => (Some(g), p),
            None => (None, None),
        };
        if base.is_some_and(|g| g.state.is_empty()) {
            self.conv.clear();
            self.oldest = 0;
            self.state.clear()
        }
        let base = base.filter(|g| !g.state.is_empty());
        self.conv.resize(3 * n, 0.);
        self.state.resize(s.heads * s.dk * s.dv, 0.);
        let kernel = &w.v["ssm_conv1d"];

        let oldest = base.map_or(self.oldest, |g| g.oldest);
        // Three physical ring slots, each with four key and three value
        // stripes. Hand each worker the same heads in all 21 stripes.
        let seed = prefix.map(|p| {
            let conv = base.map_or(&self.conv, |g| &g.conv);
            p.conv.clone_from(conv);
            p.conv[oldest * n..][..n].copy_from_slice(&deltas[0].raw);
            p.oldest = (oldest + 1) % 3;
            p.state.resize(s.heads * s.dk * s.dv, 0.);
            p.state.as_mut_slice()
        });
        #[cfg(target_os = "macos")]
        let mut seed = seed;
        #[cfg(target_os = "macos")]
        if (s.heads, s.dk, s.dv, n) == (24, 128, 64, 16896)
            && deltas.len() <= 256
            && crate::metal::experimental()
        {
            let rows = deltas.len();
            if let Some(g) = base {
                self.state.copy_from_slice(&g.state);
                self.conv.copy_from_slice(&g.conv);
            }
            // Stage convolution without advancing the ring until GPU success.
            let history = |i: usize| {
                if i < 3 {
                    &self.conv[(oldest + i) % 3 * n..][..n]
                } else {
                    &deltas[i - 3].raw[..]
                }
            };
            let mut mixed = vec![0.; n * rows];
            for (t, row) in mixed.chunks_exact_mut(n).enumerate() {
                conv_row([t, t + 1, t + 2, t + 3].map(history), kernel, row);
            }
            heads.resize(rows * 24 * 64, 0.);
            if crate::metal::gdp_rows(
                &mut self.state,
                heads,
                &mixed,
                deltas.iter().map(|d| (&d.decay, &d.beta)),
                true,
                seed.as_deref_mut(),
                None,
            ) {
                self.oldest = (oldest + rows) % 3;
                for (i, delta) in deltas.iter().rev().take(3).enumerate() {
                    let slot = (self.oldest + 2 - i) % 3;
                    self.conv[slot * n..][..n].copy_from_slice(&delta.raw);
                }
                if let Some(gate) = gate {
                    let scales = &w.v["ssm_norm"];
                    for (h, output) in heads.chunks_exact_mut(rows * s.dv).enumerate() {
                        for (out, row) in output.chunks_exact_mut(s.dv).zip(gate) {
                            for (x, &g) in out.iter_mut().zip(&row[h * s.dv..]) {
                                *x *= g * sig(g);
                            }
                            norm(out, &scales[h * s.dv..], None);
                        }
                    }
                }
                return;
            }
        }
        let mut history = self.conv.as_mut_slice();
        let stripes: [_; 21] = std::array::from_fn(|i| {
            let channels = if i % 7 < 4 { s.dk } else { s.dv };
            history.split_off_mut(..s.heads * channels).unwrap()
        });
        let scales = gate.map(|_| &w.v["ssm_norm"]);
        heads.resize(s.heads * s.dv * deltas.len(), 0.);
        static_heads(
            &mut self.state,
            heads,
            s.heads,
            stripes,
            seed,
            |h, state, output, history, seed| {
                Self::decode_head(
                    s, deltas, base, oldest, kernel, gate, scales, h, state, output, history, seed,
                );
            },
        );
        self.oldest = (oldest + deltas.len()) % 3;
    }
    #[allow(clippy::too_many_arguments)]
    fn run(
        &mut self,
        w: &Weights,
        s: Shape,
        x: &Batch,
        scratch: &mut GdpScratch,
        scan_mode: Scan<'_, '_>,
        #[cfg(feature = "npu-prefill")] gdp_hvx: Option<crate::hmx::Layer<'_>>,
        stats: &mut Stats,
    ) -> Result<Batch> {
        let start = Instant::now();
        let input = crate::q8::Shared::new(x);
        let [q_buf, k_buf, v_buf, g_buf, a_buf, b_buf] = &mut scratch.buffers;
        let mm = |k: &str, buf: &mut Buffers| {
            let m = &w.m[k];
            m.shared_buffered(&input, buf)
        };
        let ((raw, k), ((v, gate), (alpha, beta))) = crate::dispatch::join(
            || crate::dispatch::join(|| mm("attn_q", q_buf), || mm("attn_k", k_buf)),
            || {
                crate::dispatch::join(
                    || crate::dispatch::join(|| mm("attn_v", v_buf), || mm("attn_gate", g_buf)),
                    || (mm("ssm_alpha", a_buf), mm("ssm_beta", b_buf)),
                )
            },
        );
        stats.gdp_proj_ns += start.elapsed().as_nanos();
        let glue = Instant::now();
        if matches!(scan_mode, Scan::Commit) && x.len() > 8 {
            let rows = x.len();
            let n = s.heads * (4 * s.dk + 3 * s.dv);
            let width = s.heads * s.dv;
            scratch.raw.resize(rows * n, 0.);
            scratch.gate.resize(rows * width, 0.);
            let mut alpha = alpha;
            let mut beta = beta;
            let bias = &w.v["ssm_dt.bias"];
            let decay_scale = &w.v["ssm_a"];
            scratch
                .raw
                .par_chunks_mut(n)
                .zip(scratch.gate.par_chunks_mut(width))
                .zip(alpha.par_iter_mut())
                .zip(beta.par_iter_mut())
                .enumerate()
                .for_each(|(i, (((dst, g), a), b))| {
                    let (q, kv) = dst.split_at_mut(raw[i].len());
                    let (key, value) = kv.split_at_mut(k[i].len());
                    q.copy_from_slice(&raw[i]);
                    key.copy_from_slice(&k[i]);
                    value.copy_from_slice(&v[i]);
                    for (dst, &x) in g.iter_mut().zip(&gate[i]) {
                        *dst = x * sig(x);
                    }
                    for (j, y) in a.iter_mut().enumerate() {
                        let t = *y + bias[j];
                        *y = ((t.max(0.) + (-t.abs()).exp().ln_1p()) * decay_scale[j]).exp();
                    }
                    for y in b {
                        *y = sig(*y);
                    }
                });
            drop((raw, k, v, gate));
            stats.gdp_glue_ns += glue.elapsed().as_nanos();
            self.flat_scan(
                w,
                s,
                scratch,
                &alpha,
                &beta,
                #[cfg(feature = "npu-prefill")]
                gdp_hvx,
                stats,
            )?;
            let start = Instant::now();
            let scales = &w.v["ssm_norm"];
            let y: Batch = scratch
                .gate
                .par_chunks_exact(width)
                .enumerate()
                .map(|(t, g)| {
                    let mut y = vec![0.; width];
                    for (h, o) in y.chunks_mut(s.dv).enumerate() {
                        let src = &scratch.heads[(h * rows + t) * s.dv..];
                        for ((a, &v), &gate) in o.iter_mut().zip(src).zip(&g[h * s.dv..]) {
                            *a = v * gate;
                        }
                        norm(o, &scales[h * s.dv..], None);
                    }
                    y
                })
                .collect();
            stats.gdp_glue_ns += start.elapsed().as_nanos();
            let start = Instant::now();
            let result = w.m["attn_output"].apply(&y);
            stats.gdp_proj_ns += start.elapsed().as_nanos();
            return Ok(result);
        }
        let retain = matches!(scan_mode, Scan::Sessions(_, _, _, Some(_)));
        let (base, journal, independent) = match scan_mode {
            Scan::Verify(base, journal, prefix) => (Some((base, prefix)), journal, None),
            Scan::Commit => (None, &mut scratch.committed, None),
            Scan::Sessions(base, b, peers, log) => (
                None,
                log.unwrap_or(&mut scratch.committed),
                Some((base, b, peers)),
            ),
        };
        let start = journal.len();
        append_deltas(w, journal, [raw, k, v, alpha, beta], k_buf, v_buf);
        stats.gdp_glue_ns += glue.elapsed().as_nanos();
        let scan = Instant::now();
        let committed = base.is_none();
        let mut y = gate;
        if let Some((first, b, peers)) = independent {
            let first_len = y.len() - peers.iter().map(|p| p.rows).sum::<usize>();
            let sessions = peers.len() + 1;
            let states = std::iter::once((self, first, first_len)).chain(
                peers
                    .iter_mut()
                    .map(|p| (&mut p.scratch[b], &p.bank[b], p.rows)),
            );
            // Flatten independent (session, head) pairs into one launch. The
            // recurrence still visits a session's deltas in causal order.
            let width = s.heads * s.dv;
            scratch.heads.resize(y.len() * width, 0.);
            let mut outputs = scratch.heads.as_mut_slice();
            let mut tasks = Vec::with_capacity(sessions * s.heads);
            let mut offset = 0;
            for (state, source, len) in states {
                let delta = &journal[start + offset..start + offset + len];
                let row = &y[offset..offset + len];
                let heads = outputs.split_off_mut(..len * width).unwrap();
                offset += len;
                #[cfg(feature = "npu-prefill")]
                if let Some(layer) = gdp_hvx {
                    state.decode_hvx(
                        w,
                        s,
                        delta,
                        Some((source, None)),
                        Some(row),
                        &mut scratch.mixed,
                        layer,
                        stats,
                    )?;
                    heads.copy_from_slice(&scratch.mixed);
                    continue;
                }
                #[cfg(target_os = "macos")]
                if crate::metal::experimental() {
                    state.decode(
                        w,
                        s,
                        delta,
                        Some((source, None)),
                        Some(row),
                        &mut scratch.mixed,
                    );
                    heads.copy_from_slice(&scratch.mixed);
                    continue;
                }
                let base = (!source.state.is_empty()).then_some(source);
                if base.is_none() {
                    state.conv.clear();
                    state.state.clear();
                }
                let oldest = base.map_or(0, |g| g.oldest);
                state.oldest = (oldest + len) % 3;
                state.conv.resize(3 * delta[0].raw.len(), 0.);
                let size = s.dk * s.dv;
                state.state.resize(s.heads * size, 0.);
                let mut history = state.conv.as_mut_slice();
                let mut stripes: [_; 21] = std::array::from_fn(|i| {
                    let channels = if i % 7 < 4 { s.dk } else { s.dv };
                    history
                        .split_off_mut(..s.heads * channels)
                        .unwrap()
                        .chunks_exact_mut(channels)
                });
                for (h, (dst, out)) in state
                    .state
                    .chunks_exact_mut(size)
                    .zip(heads.chunks_exact_mut(len * s.dv))
                    .enumerate()
                {
                    let parts = stripes.each_mut().map(|p| p.next().unwrap());
                    tasks.push((delta, base, oldest, row, h, dst, out, parts));
                }
            }
            let kernel = &w.v["ssm_conv1d"];
            let scales = &w.v["ssm_norm"];
            crate::dispatch::chunks(&mut tasks, 1, 1, |_, task| {
                let (delta, base, oldest, row, h, dst, out, parts) = &mut task[0];
                Self::decode_head(
                    s,
                    delta,
                    *base,
                    *oldest,
                    kernel,
                    Some(row),
                    Some(scales),
                    *h,
                    dst,
                    out,
                    parts.each_mut().map(|p| &mut **p),
                    None,
                );
            });
            drop(tasks);
            let mut offset = 0;
            for len in std::iter::once(first_len).chain(peers.iter().map(|p| p.rows)) {
                let end = offset + len;
                scatter_heads(
                    &scratch.heads[offset * width..end * width],
                    s,
                    &mut y[offset..end],
                );
                offset = end;
            }
        } else {
            #[cfg(feature = "npu-prefill")]
            if let Some(layer) = gdp_hvx {
                self.decode_hvx(
                    w,
                    s,
                    &journal[start..],
                    base,
                    Some(&y),
                    &mut scratch.heads,
                    layer,
                    stats,
                )?;
            } else {
                self.decode(w, s, &journal[start..], base, Some(&y), &mut scratch.heads);
            }
            #[cfg(not(feature = "npu-prefill"))]
            self.decode(w, s, &journal[start..], base, Some(&y), &mut scratch.heads);
            scatter_heads(&scratch.heads, s, &mut y);
        }
        stats.gdp_scan_ns += scan.elapsed().as_nanos();
        let glue = Instant::now();
        // Prefill commits immediately. Speculative rows stay owned by
        // the journal until replay and any server rewind have finished.
        if committed && !retain {
            for d in journal.drain(start..) {
                q_buf.recycle(d.raw);
                a_buf.recycle(d.decay);
                b_buf.recycle(d.beta);
            }
        }
        stats.gdp_glue_ns += glue.elapsed().as_nanos();
        let start = Instant::now();
        let result = w.m["attn_output"].apply(&y);
        stats.gdp_proj_ns += start.elapsed().as_nanos();
        for row in y {
            g_buf.recycle(row);
        }
        Ok(result)
    }
}
pub(crate) type Journal = Vec<Vec<Delta>>;
#[allow(clippy::too_many_arguments)]
pub(crate) fn replay(
    plan: &Plan,
    s: Shape,
    gdp: &mut [Gdp],
    base: &[Gdp],
    journal: &Journal,
    scratch: &mut GdpScratch,
    rows: std::ops::Range<usize>,
    #[cfg(feature = "npu-prefill")] hmx: Option<&crate::hmx::Slot>,
    #[cfg(feature = "npu-prefill")] stats: &mut Stats,
) -> Result<()> {
    for (b, (((state, (_, w)), deltas), old)) in gdp
        .iter_mut()
        .zip(&plan.blocks)
        .zip(journal)
        .zip(base)
        .enumerate()
    {
        if deltas.is_empty() {
            continue;
        }
        #[cfg(not(feature = "npu-prefill"))]
        let _ = b;
        #[cfg(feature = "npu-prefill")]
        // Keep replay on the exact same decode/verification recurrence backend.
        if let Some(layer) =
            hmx.and_then(|rt| crate::hmx::Layer(rt, b).for_gdp(s, deltas.len(), false))
        {
            state.decode_hvx(
                w,
                s,
                &deltas[rows.clone()],
                Some((old, None)),
                None,
                &mut scratch.heads,
                layer,
                stats,
            )?;
            continue;
        }
        state.decode(
            w,
            s,
            &deltas[rows.clone()],
            Some((old, None)),
            None,
            &mut scratch.heads,
        );
    }
    Ok(())
}

pub(crate) struct SharedPrefixKv {
    pub rows: Box<[f16]>,
    pub index: Box<[f16]>,
}

#[derive(Default)]
pub(crate) struct Kv {
    pub prefix: Option<std::sync::Arc<SharedPrefixKv>>,
    pub shared: usize,
    pub(crate) mode: crate::KvMode,
    pub(crate) rows: Vec<f16>,
    pub(crate) index: Vec<f16>,
}
#[cfg(test)]
impl PartialEq for Kv {
    fn eq(&self, other: &Self) -> bool {
        let bits = |v: &Vec<f16>| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        self.mode == other.mode
            && bits(&self.rows) == bits(&other.rows)
            && bits(&self.index) == bits(&other.index)
    }
}

// Four independent keys, each accumulated in ascending channel order with
// the same signed-zero identity as f32::sum. No horizontal reassociation.
fn ordered_scores(head: &[f32], selected: &[f32], stride: usize) -> Row {
    let scale = (head.len() as f32).sqrt();
    let mut scores = Vec::with_capacity(selected.len() / stride);
    let mut groups = selected.chunks_exact(4 * stride);
    for group in &mut groups {
        let mut sums = [-0.0f32; 4];
        for (i, &q) in head.iter().enumerate() {
            for (j, v) in sums.iter_mut().enumerate() {
                *v += q * group[j * stride + i];
            }
        }
        scores.extend(sums.map(|v| v / scale));
    }
    scores.extend(
        groups
            .remainder()
            .chunks_exact(stride)
            .map(|key| dot(head, key) / scale),
    );
    scores
}

const LANES: usize = 16;
pub(crate) const STAGE_BYTES: usize = 64 << 20;

// Within a block each channel occupies one contiguous vector of keys.
// Zero padding of the last block never participates in selection or softmax.
#[cfg(test)]
fn stage_keys(src: &[f16], stride: usize, width: usize) -> Row {
    let mut keys = vec![0.; (src.len() / stride).next_multiple_of(LANES) * width];
    append_keys(&mut keys, src, stride, width, 0);
    keys
}

fn widen(src: &[f16], dst: &mut [f32]) {
    #[cfg(nemo_graph_asm)]
    if matches!(dst.len(), 256 | 512) && src.len() == dst.len() {
        return neon::widen(src, dst);
    }
    for (a, b) in dst.iter_mut().zip(src) {
        *a = b.to_f32();
    }
}

fn append_keys(keys: &mut [f32], src: &[f16], stride: usize, width: usize, old: usize) {
    let base = old / LANES * LANES;
    // The staging slab can already cover later appends. Dispatch only
    // tiles with source rows, including the last partially populated tile.
    let end = (src.len() / stride).next_multiple_of(LANES) * width;
    crate::dispatch::chunks(
        &mut keys[base * width..end],
        width * LANES,
        1,
        |tile, dst| {
            let src = &src[(base + tile * LANES) * stride..];
            let block = &src[..src.len().min(stride * LANES)];
            let skip = if tile == 0 { old - base } else { 0 };
            #[cfg(nemo_graph_asm)]
            if skip == 0 && block.len() == stride * LANES && matches!(width, 128 | 256) {
                return neon::stage(block, dst, stride, width);
            }
            for (i, row) in block.chunks_exact(stride).enumerate().skip(skip) {
                for (c, &v) in row[..width].iter().enumerate() {
                    dst[c * LANES + i] = v.to_f32();
                }
            }
        },
    );
}

// Owned by one layer of one forward. Never persisted in Kv or snapshots.
#[derive(Default)]
struct DsaStage {
    positions: usize,
    keys: Row,
    values: Row,
    index: Row,
}
impl DsaStage {
    fn fits(end: usize, width: usize) -> bool {
        end.next_multiple_of(LANES) <= STAGE_BYTES / (width * size_of::<f32>())
    }
}

// Keys stay in selection order. Only independent output channels share a vector.
#[inline]
fn add_value(out: &mut [f32], weight: f32, value: &[f32]) {
    #[cfg(not(target_arch = "aarch64"))]
    let start = 0;
    #[cfg(target_arch = "aarch64")]
    let mut start = 0;
    #[cfg(target_arch = "aarch64")]
    {
        use core::arch::aarch64::*;
        for (dst, src) in out
            .as_chunks_mut::<16>()
            .0
            .iter_mut()
            .zip(value.as_chunks::<16>().0)
        {
            // SAFETY: both arrays have 16 elements, and dst is exclusive.
            unsafe {
                let w = vdupq_n_f32(weight);
                for j in (0..16).step_by(4) {
                    let ptr = dst.as_mut_ptr().add(j);
                    let prod = vmulq_f32(w, vld1q_f32(src.as_ptr().add(j)));
                    vst1q_f32(ptr, vaddq_f32(vld1q_f32(ptr), prod));
                }
            }
            start += 16;
        }
    }
    for (dst, &v) in out[start..].iter_mut().zip(&value[start..]) {
        *dst += weight * v;
    }
}

#[cfg(target_arch = "aarch64")]
#[inline]
fn score_tile(head: &[f32], tile: &[f32]) -> [f32; LANES] {
    use core::arch::aarch64::*;
    let mut sums = [0.; LANES];
    // SAFETY: each channel and the destination contain exactly four vectors.
    unsafe {
        let mut acc = [vdupq_n_f32(-0.); 4];
        for (&q, channel) in head.iter().zip(tile.as_chunks::<16>().0) {
            let q = vdupq_n_f32(q);
            for (j, sum) in acc.iter_mut().enumerate() {
                let k = vld1q_f32(channel.as_ptr().add(4 * j));
                *sum = vaddq_f32(*sum, vmulq_f32(q, k));
            }
        }
        for (j, v) in acc.into_iter().enumerate() {
            vst1q_f32(sums.as_mut_ptr().add(4 * j), v);
        }
    }
    sums
}

fn ordered_scores_wide(head: &[f32], keys: &[f32], n: usize) -> Row {
    let mut scores = Vec::with_capacity(n.next_multiple_of(LANES));
    for tile in keys
        .chunks_exact(head.len() * LANES)
        .take(n.div_ceil(LANES))
    {
        #[cfg(target_arch = "aarch64")]
        let sums = score_tile(head, tile);
        #[cfg(not(target_arch = "aarch64"))]
        let sums = {
            let mut sums = [-0.0f32; LANES];
            for (&q, channel) in head.iter().zip(tile.as_chunks::<LANES>().0) {
                for (sum, &k) in sums.iter_mut().zip(channel) {
                    *sum += q * k;
                }
            }
            sums
        };
        scores.extend(sums);
    }
    scores.truncate(n);
    scores
}

fn index_scores(s: Shape, q: &[f32], proj: &[f32], keys: &[f32], n: usize) -> Row {
    #[cfg(nemo_graph_asm)]
    if s.idx == 128 && s.ih == 4 && q.len() == 512 && proj.len() == 4 {
        return neon::index(q, proj, keys, n);
    }
    let mut scores = vec![-0.; n];
    for (head, &p) in q.chunks_exact(s.idx).zip(proj) {
        let scale = p / ((s.idx * s.ih) as f32).sqrt();
        for (dst, v) in scores.iter_mut().zip(ordered_scores_wide(head, keys, n)) {
            *dst += v.max(0.) * scale;
        }
    }
    scores
}

fn top_ids(mut ranked: Vec<(f32, usize)>, top: usize) -> Vec<usize> {
    ranked.select_nth_unstable_by(top, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
    // IDs are a permutation of 0..ranked.len(). Emit only the winners,
    // in the same ascending order used by softmax and the value reduction.
    let mut local = [0u64; 64];
    let mut large;
    let words = ranked.len().div_ceil(64);
    let bits = if words <= local.len() {
        &mut local[..words]
    } else {
        large = vec![0u64; words];
        &mut large[..]
    };
    for &(_, i) in &ranked[..top] {
        bits[i / 64] |= 1 << (i % 64);
    }
    let mut ids = Vec::with_capacity(top);
    for (i, mut word) in bits.iter().copied().enumerate() {
        while word != 0 {
            ids.push(i * 64 + word.trailing_zeros() as usize);
            word &= word - 1;
        }
    }
    ids
}

fn attend(s: Shape, row: &mut [f32], keys: &[f32], values: &[f32], ids: &[usize], n: usize) {
    #[cfg(target_arch = "aarch64")]
    if s.att == 256 && row.len() == 16 * 256 && s.top == 2048 {
        // The M2 gather cost outweighs skipping a few rejected keys.
        // At 80% occupancy the selected set fills 128 complete tiles.
        neon::attention(row, keys, values, ids, n, n >= 2560);
        return;
    }
    independent(s, row, keys, values, ids, n);
}

fn independent(s: Shape, row: &mut [f32], keys: &[f32], values: &[f32], ids: &[usize], n: usize) {
    // The query rows are already distributed by wide(). Keep the inner
    // heads local so worker zero never re-enters its own spin pool.
    row.chunks_mut(s.att).for_each(|head| {
        let mut scores = ordered_scores_wide(head, keys, n);
        // Ascending ids ensure compaction cannot overwrite a later score.
        for (j, &i) in ids.iter().enumerate() {
            scores[j] = scores[i] / (s.att as f32).sqrt();
        }
        scores.truncate(ids.len());
        softmax(&mut scores);
        head.fill(0.);
        for (&i, p) in ids.iter().zip(scores) {
            add_value(head, p, &values[i * s.att..][..s.att]);
        }
    });
}

// Packed rows use the same 16-bit backing words as the legacy checkpoint
// path. Each head starts with a native f32 scale followed by signed bytes.
fn pack_head(dst: &mut Vec<f16>, head: &[f32]) {
    let scale = head.iter().fold(0f32, |a, b| a.max(b.abs())) / 127.;
    let bits = scale.to_bits();
    dst.extend([
        f16::from_bits(bits as u16),
        f16::from_bits((bits >> 16) as u16),
    ]);
    let quant = |x: f32| {
        if scale == 0. {
            0
        } else {
            (x / scale).round() as i8 as u8
        }
    };
    dst.extend(
        head.as_chunks::<2>()
            .0
            .iter()
            .map(|v| f16::from_bits(u16::from_le_bytes([quant(v[0]), quant(v[1])]))),
    );
}
fn unpack_head(src: &[f16], dst: &mut [f32]) {
    use half::slice::HalfFloatSliceExt;
    let scale = f32::from_bits(u32::from(src[0].to_bits()) | (u32::from(src[1].to_bits()) << 16));
    let bytes: &[i8] = bytemuck::cast_slice(src[2..].reinterpret_cast());
    for (d, &x) in dst.iter_mut().zip(bytes) {
        *d = x as f32 * scale;
    }
}
// Top-k selection is discontinuous. Use more precision for the sparse
// index than for the K/V heads, packing four signed 12-bit lanes per 48 bits.
fn pack_index(dst: &mut Vec<f16>, head: &[f32]) {
    let scale = head.iter().map(|v| v.abs()).fold(0., f32::max) / 2047.;
    let bits = scale.to_bits();
    dst.extend([
        f16::from_bits(bits as u16),
        f16::from_bits((bits >> 16) as u16),
    ]);
    for &group in head.as_chunks::<4>().0 {
        let [a, b, c, d] = group.map(|x| {
            let x = f16::from_f32(x).to_f32();
            let q = if scale == 0. {
                0
            } else {
                (x / scale).round().clamp(-2047., 2047.) as i16
            };
            q as u16 & 4095
        });
        dst.extend([a | (d << 12), b | ((d >> 4) << 12), c | ((d >> 8) << 12)].map(f16::from_bits));
    }
}
fn unpack_index(src: &[f16], dst: &mut [f32]) {
    let scale = f32::from_bits(u32::from(src[0].to_bits()) | (u32::from(src[1].to_bits()) << 16));
    for (out, &group) in dst
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(src[2..].as_chunks::<3>().0)
    {
        let [a, b, c] = group.map(f16::to_bits);
        let d = (a >> 12) | ((b >> 12) << 4) | ((c >> 12) << 8);
        *out = [a, b, c, d].map(|q| ((q << 4) as i16 >> 4) as f32 * scale);
    }
}
impl Kv {
    pub fn len(&self, s: Shape) -> usize {
        self.shared + self.rows.len() / (2 * self.words(s.att))
    }
    pub fn parts(&self, index: bool, stride: usize) -> (&[f16], &[f16]) {
        let head = self.prefix.as_ref().map_or(&[][..], |p| {
            let data = if index { &p.index } else { &p.rows };
            &data[..self.shared * stride]
        });
        (head, if index { &self.index } else { &self.rows })
    }

    pub fn credit(&self) -> u64 {
        self.prefix.as_ref().map_or(0, |p| {
            if std::sync::Arc::strong_count(p) > 1 {
                ((p.rows.len() + p.index.len()) * 2) as u64
            } else {
                0
            }
        })
    }
    pub(crate) fn index_words(&self, width: usize) -> usize {
        match self.mode {
            crate::KvMode::F16 => width,
            crate::KvMode::Fp8 => width * 3 / 4 + 2,
            crate::KvMode::Tq4 => crate::tq4::words_for_dim(width),
        }
    }
    pub(crate) fn new(mode: crate::KvMode) -> Self {
        Self {
            mode,
            ..Self::default()
        }
    }
    pub(crate) fn words(&self, width: usize) -> usize {
        match self.mode {
            crate::KvMode::F16 => width,
            crate::KvMode::Fp8 => width / 2 + 2,
            crate::KvMode::Tq4 => crate::tq4::words_for_dim(width),
        }
    }
    fn stage_keys(&self, keys: &mut [f32], src: &[f16], stride: usize, width: usize, old: usize) {
        if self.mode == crate::KvMode::F16 {
            return append_keys(keys, src, stride, width, old);
        }
        let base = old / LANES * LANES;
        let end = (src.len() / stride).next_multiple_of(LANES) * width;
        let keys = &mut keys[base * width..end];
        let tiles = keys.len().div_ceil(width * LANES);
        let per = tiles.div_ceil(crate::dispatch::workers()).max(1);
        crate::dispatch::chunks(keys, per * width * LANES, 1, |part, chunk| {
            let tmp = &mut vec![0.; width];
            for (j, dst) in chunk.chunks_mut(width * LANES).enumerate() {
                let tile = part * per + j;
                let src = &src[(base + tile * LANES) * stride..];
                let block = &src[..src.len().min(stride * LANES)];
                for (i, row) in block.chunks_exact(stride).enumerate().skip(if tile == 0 {
                    old - base
                } else {
                    0
                }) {
                    match self.mode {
                        crate::KvMode::Fp8 => {
                            if stride == self.index_words(width) {
                                unpack_index(row, tmp)
                            } else {
                                unpack_head(&row[..self.words(width)], tmp);
                            }
                        }
                        crate::KvMode::Tq4 => {
                            crate::tq4::unpack_vec_words(&row[..self.words(width)], tmp);
                        }
                        crate::KvMode::F16 => unreachable!(),
                    }
                    for (c, &v) in tmp.iter().enumerate() {
                        dst[c * LANES + i] = v;
                    }
                }
            }
        });
    }

    fn wide(
        &self,
        s: Shape,
        q: &mut Batch,
        (iq, proj): (&Batch, &Batch),
        stats: &mut Stats,
        stage: &mut DsaStage,
        #[cfg(feature = "npu-prefill")] hmx: Option<crate::hmx::Layer<'_>>,
    ) -> Result<()> {
        let stride = 2 * s.att;
        let stored = 2 * self.words(s.att);
        let index_words = self.index_words(s.idx);
        let end = self.rows.len() / stored;
        #[cfg(feature = "npu-prefill")]
        if let Some(layer) = hmx
            .filter(|_| self.mode == crate::KvMode::F16)
            .and_then(|l| l.for_dsa(s, end, q.len()))
        {
            return layer.dsa(self, q, iq, proj, stats);
        }
        let first = end - q.len() + 1;
        // Retain the converted prefix across mixer tiles. Near the cap
        // select indices and stage K/V in disjoint phases instead.
        let start = Instant::now();
        let retain = DsaStage::fits(end, stride + s.idx);
        if !retain {
            *stage = DsaStage::default();
        }
        let old = stage.positions;
        let padded = end.next_multiple_of(LANES);
        if end > s.top {
            let from = if stage.index.is_empty() { 0 } else { old };
            stage
                .index
                .reserve_exact(padded * s.idx - stage.index.len());
            stage.index.resize(padded * s.idx, 0.);
            self.stage_keys(&mut stage.index, &self.index, index_words, s.idx, from);
        }
        stats.dsa_convert_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        let mut ids = vec![Vec::new(); q.len()];
        crate::dispatch::chunks(&mut ids, 1, 1, |t, out| {
            let n = first + t;
            out[0] = if n <= s.top {
                (0..n).collect()
            } else {
                let scores = index_scores(s, &iq[t], &proj[t], &stage.index, n);
                dsa::select(&scores, s.top)
            };
        });
        if !retain {
            stage.index = vec![];
        }
        stats.dsa_index_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        let DsaStage { keys, values, .. } = stage;
        keys.reserve_exact(padded * s.att - keys.len());
        keys.resize(padded * s.att, 0.);
        self.stage_keys(keys, &self.rows, stored, s.att, old);
        values.reserve_exact(end * s.att - values.len());
        values.resize(end * s.att, 0.);
        crate::dispatch::chunks(&mut values[old * s.att..], s.att, 1, |i, dst| {
            let row = &self.rows[(i + old) * stored..][..stored];
            match self.mode {
                crate::KvMode::Fp8 => unpack_head(&row[stored / 2..], dst),
                crate::KvMode::Tq4 => crate::tq4::unpack_vec_words(&row[stored / 2..], dst),
                crate::KvMode::F16 => widen(&row[s.att..], dst),
            }
        });
        stage.positions = end;
        stats.dsa_convert_ns += start.elapsed().as_nanos();
        let start = Instant::now();
        crate::dispatch::chunks(q, 1, 1, |t, rows| {
            let row = &mut rows[0];
            let ids = &ids[t];
            let n = first + t;
            attend(s, row, keys, values, ids, n);
        });
        stats.dsa_score_ns += start.elapsed().as_nanos();
        Ok(())
    }
    #[cfg(test)]
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty() && self.index.is_empty()
    }
    pub fn reserve(&mut self, s: Shape, n: usize) -> Result<()> {
        let n = n.saturating_sub(self.shared);
        self.rows
            .try_reserve_exact((n * self.words(s.att) * 2).saturating_sub(self.rows.len()))
            .map_err(|e| e.to_string())?;
        self.index
            .try_reserve_exact((n * self.index_words(s.idx)).saturating_sub(self.index.len()))
            .map_err(|e| e.to_string())
    }

    pub fn truncate(&mut self, s: Shape, n: usize) {
        self.shared = self.shared.min(n);
        let n = n - self.shared;
        self.rows.truncate(n * 2 * self.words(s.att));
        self.index.truncate(n * self.index_words(s.idx));
    }
    fn append(&mut self, w: &Weights, input: &crate::q8::Shared<'_>) {
        let mut idx = w.m["indexer.attn_k"].shared(input);
        for k in &mut idx {
            norm(k, &w.v["indexer.k_norm"], Some(&w.v["indexer.k_norm.bias"]))
        }
        for ((k, v), i) in w.m["attn_k"]
            .shared(input)
            .into_iter()
            .zip(w.m["attn_v"].shared(input))
            .zip(idx)
        {
            match self.mode {
                crate::KvMode::Tq4 => {
                    crate::tq4::pack_vec_words(&mut self.rows, &k);
                    crate::tq4::pack_vec_words(&mut self.rows, &v);
                    crate::tq4::pack_vec_words(&mut self.index, &i);
                }
                crate::KvMode::Fp8 => {
                    pack_head(&mut self.rows, &k);
                    pack_head(&mut self.rows, &v);
                    pack_index(&mut self.index, &i);
                }
                crate::KvMode::F16 => {
                    self.rows.extend(k.into_iter().chain(v).map(f16::from_f32));
                    self.index.extend(i.into_iter().map(f16::from_f32));
                }
            }
        }
    }
    fn run(
        &mut self,
        w: &Weights,
        s: Shape,
        x: &Batch,
        stats: &mut Stats,
        stage: &mut DsaStage,
    ) -> Batch {
        self.run_rows(
            w,
            s,
            x,
            stats,
            stage,
            &mut dsa::Scratch::default(),
            &mut [],
            #[cfg(feature = "npu-prefill")]
            None,
        )
        .expect("CPU DSA is infallible")
    }

    fn append_rows(
        &mut self,
        w: &Weights,
        s: Shape,
        input: &crate::q8::Shared<'_>,
        others: &mut [(&mut Kv, usize)],
    ) {
        if others.is_empty() {
            self.append(w, input);
            return;
        }
        let mut packed = Kv::new(self.mode);
        packed.append(w, input);
        let width = 2 * packed.words(s.att);
        let index = packed.index_words(s.idx);
        let first = packed.rows.len() / width - others.iter().map(|p| p.1).sum::<usize>();
        let mut offset = 0;
        for (dst, len) in
            std::iter::once((self, first)).chain(others.iter_mut().map(|(kv, n)| (&mut **kv, *n)))
        {
            dst.rows
                .extend_from_slice(&packed.rows[offset * width..(offset + len) * width]);
            dst.index
                .extend_from_slice(&packed.index[offset * index..(offset + len) * index]);
            offset += len;
        }
    }
    pub fn distribute<'a>(&self, s: Shape, dest: impl Iterator<Item = &'a mut Kv>) {
        for ((dst, row), idx) in dest
            .zip(self.rows.chunks_exact(2 * self.words(s.att)))
            .zip(self.index.chunks_exact(self.index_words(s.idx)))
        {
            dst.rows.extend_from_slice(row);
            dst.index.extend_from_slice(idx);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn run_rows(
        &mut self,
        w: &Weights,
        s: Shape,
        x: &Batch,
        stats: &mut Stats,
        stage: &mut DsaStage,
        scratch: &mut dsa::Scratch,
        others: &mut [(&mut Kv, usize)],
        #[cfg(feature = "npu-prefill")] hmx: Option<crate::hmx::Layer<'_>>,
    ) -> Result<Batch> {
        let input = crate::q8::Shared::new(x);
        self.append_rows(w, s, &input, others);
        let stride = 2 * s.att;
        let end = self.len(s);
        let mut q = w.m["attn_q"].shared(&input);
        let mut iq = vec![];
        let mut proj = vec![];
        let start = Instant::now();
        if end > s.top || others.iter().any(|(kv, _)| kv.len(s) > s.top) {
            let mut nq = x.clone();
            for a in &mut nq {
                norm(a, &w.v["indexer.q_norm"], Some(&w.v["indexer.q_norm.bias"]))
            }
            iq = w.m["indexer.attn_q_b"].apply(&nq);
            proj = w.m["indexer.proj"].shared(&input);
        }
        stats.dsa_index_ns += start.elapsed().as_nanos();
        if others.is_empty()
            && self.prefix.is_none()
            && (x.len() > 8 || stage.positions != 0)
            && DsaStage::fits(end, stride.max(s.idx))
        {
            self.wide(
                s,
                &mut q,
                (&iq, &proj),
                stats,
                stage,
                #[cfg(feature = "npu-prefill")]
                hmx,
            )?;
            return Ok(w.m["attn_output"].apply(&q));
        }
        if stage.positions != 0 {
            *stage = DsaStage::default();
        }
        #[cfg(target_os = "macos")]
        let candidate = others
            .is_empty()
            .then(|| crate::metal::dsa::shadow(self, s, &q, &iq, &proj))
            .flatten();
        self.decode_with_scratch(s, &mut q, &iq, &proj, stats, others, scratch);
        #[cfg(target_os = "macos")]
        if let Some(output) = candidate {
            crate::metal::dsa::verify(output, &mut q);
        }
        Ok(w.m["attn_output"].apply(&q))
    }
    pub(crate) fn decode_attention(
        &self,
        s: Shape,
        q: &mut Batch,
        iq: &Batch,
        proj: &Batch,
        stats: &mut Stats,
        others: &[(&mut Kv, usize)],
    ) {
        self.decode_with_scratch(s, q, iq, proj, stats, others, &mut dsa::Scratch::default());
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_with_scratch(
        &self,
        s: Shape,
        q: &mut Batch,
        iq: &Batch,
        proj: &Batch,
        stats: &mut Stats,
        others: &[(&mut Kv, usize)],
        scratch: &mut dsa::Scratch,
    ) {
        let count = q.len();
        let stride = 2 * s.att;
        let stored = 2 * self.words(s.att);
        let index_words = self.index_words(s.idx);
        let mut boundary = count - others.iter().map(|p| p.1).sum::<usize>();
        let mut src = self;
        let mut next = others.iter();
        let mut pending = 0..0;
        for (t, row) in q.iter_mut().enumerate() {
            if t == boundary {
                let (kv, len) = next.next().expect("validated session lengths");
                src = kv;
                boundary += len;
            }
            let n = src.len(s) - (boundary - t - 1);
            if src.mode == crate::KvMode::Tq4 {
                src.decode_attention_tq4::<false>(s, row, iq.get(t), proj.get(t), n, stats);
                continue;
            }
            let (head, tail) = src.parts(false, stored);
            let kv = |i: usize| {
                if i < src.shared {
                    &head[i * stored..][..stored]
                } else {
                    &tail[(i - src.shared) * stored..][..stored]
                }
            };
            let (index_head, index_tail) = src.parts(true, index_words);
            let index_tail = &index_tail[..(n - src.shared) * index_words];
            let start = Instant::now();
            let ids = if n <= s.top {
                scratch.all.clear();
                scratch.all.extend(0..n);
                &scratch.all[..]
            } else if let Some(lane) = pending.next() {
                scratch.index.ids(lane)
            } else if s.idx == 128 && s.ih == 4 {
                // Never rank a peer's query against this session's KV.
                let stop = boundary.min(t + 8);
                scratch
                    .index
                    .batch(src, &iq[t..stop], &proj[t..stop], n, s.top);
                pending = 1..stop - t;
                scratch.index.ids(0)
            } else {
                let reference = || {
                    let mut scores = vec![0.; n];
                    let per = n.div_ceil(crate::dispatch::workers()).max(128);
                    crate::dispatch::chunks(&mut scores, per, 1, |part, out| {
                        let key = &mut vec![0.; s.idx];
                        for (j, score) in out.iter_mut().enumerate() {
                            let i = part * per + j;
                            let half = if i < src.shared {
                                &index_head[i * index_words..][..index_words]
                            } else {
                                &index_tail[(i - src.shared) * index_words..][..index_words]
                            };
                            if src.mode == crate::KvMode::Fp8 {
                                unpack_index(half, key)
                            } else {
                                widen(half, key);
                            }
                            *score = iq[t]
                                .chunks(s.idx)
                                .zip(&proj[t])
                                .map(|(q, p)| {
                                    dot(q, key).max(0.) * (p / ((s.idx * s.ih) as f32).sqrt())
                                })
                                .sum();
                        }
                    });
                    scores
                };
                let scores = reference();
                scratch.all = dsa::select(&scores, s.top);
                &scratch.all[..]
            };
            stats.dsa_index_ns += start.elapsed().as_nanos();
            let start = Instant::now();
            let selected = &mut scratch.selected;
            selected.resize(ids.len() * stride, 0.);
            crate::dispatch::chunks(selected, stride, 1, |j, dst| {
                let i = ids[j];
                if src.mode == crate::KvMode::Fp8 {
                    let row = kv(i);
                    unpack_head(&row[..stored / 2], &mut dst[..s.att]);
                    unpack_head(&row[stored / 2..], &mut dst[s.att..]);
                } else {
                    widen(kv(i), dst);
                }
            });
            stats.dsa_convert_ns += start.elapsed().as_nanos();
            let start = Instant::now();
            if s.att == 256 && row.len() == 16 * 256 {
                scratch.attention.attention(row, selected);
                stats.dsa_score_ns += start.elapsed().as_nanos();
                continue;
            }
            crate::dispatch::chunks(row, s.att, 1, |_, head| {
                let mut scores: Row = if count > 8 {
                    ordered_scores(head, selected, stride)
                } else {
                    selected
                        .chunks_exact(stride)
                        .map(|key| dot(head, key) / (s.att as f32).sqrt())
                        .collect()
                };
                softmax(&mut scores);
                head.fill(0.);
                #[cfg(nemo_graph_asm)]
                if head.len() == 256 && stride == 512 && scores.len() >= 8 {
                    return neon::decode_pv(head, selected, &scores);
                }
                for (pair, p) in selected.chunks_exact(stride).zip(scores) {
                    add_value(head, p, &pair[s.att..]);
                }
            });
            stats.dsa_score_ns += start.elapsed().as_nanos();
        }
    }

    pub(crate) fn decode_attention_tq4<const OUTER_PARALLEL: bool>(
        &self,
        s: Shape,
        row: &mut [f32],
        iq: Option<&Row>,
        proj: Option<&Row>,
        n: usize,
        stats: &mut Stats,
    ) {
        // FITQ prefill distributes causal rows over a pinned team. Avoid
        // waking an additional Rayon team inside every such worker.
        fn chunks<const OUTER: bool, T: Send>(
            v: &mut [T],
            width: usize,
            f: impl Fn((usize, &mut [T])) + Sync + Send,
        ) {
            if OUTER {
                v.chunks_mut(width).enumerate().for_each(f)
            } else {
                crate::dispatch::chunks(v, width, 1, |i, dst| f((i, dst)))
            }
        }
        let stored = 2 * self.words(s.att);
        let row_stride = stored * 2;
        let k_bytes = self.words(s.att) * 2;
        let n_blocks = crate::tq4::blocks_for_dim(s.att);
        let shared = self.shared.min(n);
        let start = Instant::now();
        let ids = if n > s.top {
            let iq = iq.expect("TQ4 indexer query");
            let proj = proj.expect("TQ4 indexer proj");
            let idx_words = self.index_words(s.idx);
            let idx_stride = idx_words * 2;
            let idx_blocks = crate::tq4::blocks_for_dim(s.idx);
            let idx_rot_dim = idx_blocks * crate::tq4::BLOCK_DIM;
            let (idx_head, idx_tail) = self.parts(true, idx_words);
            let idx_head_raw = crate::tq4::words_as_bytes(&idx_head[..shared * idx_words]);
            let idx_tail_raw = crate::tq4::words_as_bytes(&idx_tail[..(n - shared) * idx_words]);
            let mut iq_rot = vec![0.0f32; s.ih * idx_rot_dim];
            for (src, dst) in iq
                .chunks_exact(s.idx)
                .zip(iq_rot.chunks_exact_mut(idx_rot_dim))
            {
                crate::tq4::rotate_query(src, dst);
            }
            let norm_scale = 1.0 / ((s.idx * s.ih) as f32).sqrt();
            let mut ranked = vec![(0.0f32, 0usize); n];
            chunks::<OUTER_PARALLEL, _>(&mut ranked, 256, |(chunk_idx, out)| {
                let base = chunk_idx * 256;
                let len = out.len();
                let head_len = shared.saturating_sub(base).min(len);
                let tail_len = len - head_len;
                let tail_base = base.saturating_sub(shared);
                let mut dots = [0.0f32; 256];
                let mut acc = [0.0f32; 256];
                for (h, q_rot) in iq_rot.chunks_exact(idx_rot_dim).enumerate() {
                    let p_scale = proj[h] * norm_scale;
                    if head_len > 0 {
                        crate::tq4::qk_dots(
                            q_rot,
                            &idx_head_raw[base * idx_stride..],
                            head_len,
                            idx_blocks,
                            idx_stride,
                            &mut dots[..head_len],
                        );
                        for j in 0..head_len {
                            acc[j] += dots[j].max(0.0) * p_scale;
                        }
                    }
                    if tail_len > 0 {
                        crate::tq4::qk_dots(
                            q_rot,
                            &idx_tail_raw[tail_base * idx_stride..],
                            tail_len,
                            idx_blocks,
                            idx_stride,
                            &mut dots[..tail_len],
                        );
                        for j in 0..tail_len {
                            acc[head_len + j] += dots[j].max(0.0) * p_scale;
                        }
                    }
                }
                for (j, slot) in out.iter_mut().enumerate() {
                    *slot = (acc[j], base + j);
                }
            });
            top_ids(ranked, s.top)
        } else {
            (0..n).collect()
        };
        stats.dsa_index_ns += start.elapsed().as_nanos();

        let start = Instant::now();
        let (rows_head, rows_tail) = self.parts(false, stored);
        let rows_head_raw = crate::tq4::words_as_bytes(&rows_head[..shared * stored]);
        let rows_tail_raw = crate::tq4::words_as_bytes(&rows_tail[..(n - shared) * stored]);
        let gathered: Vec<u8>;
        let kv_bytes: &[u8] = if n <= s.top && shared == 0 {
            rows_tail_raw
        } else {
            let mut buf = vec![0u8; ids.len() * row_stride];
            chunks::<OUTER_PARALLEL, _>(&mut buf, row_stride, |(j, dst)| {
                let i = ids[j];
                let src_row = if i < shared {
                    &rows_head_raw[i * row_stride..][..row_stride]
                } else {
                    &rows_tail_raw[(i - shared) * row_stride..][..row_stride]
                };
                dst.copy_from_slice(src_row);
            });
            gathered = buf;
            &gathered
        };
        stats.dsa_convert_ns += start.elapsed().as_nanos();

        let start = Instant::now();
        let masks: Vec<u64> = (0..n_blocks)
            .map(|b| crate::tq4::sign_mask(b as u64))
            .collect();
        let att_scale = 1.0 / (s.att as f32).sqrt();
        let n_sel = ids.len();
        let rot_dim = n_blocks * crate::tq4::BLOCK_DIM;
        chunks::<OUTER_PARALLEL, _>(row, s.att, |(_, head)| {
            let mut q_rot = vec![0.0f32; rot_dim];
            crate::tq4::rotate_query(head, &mut q_rot);
            let mut scores = vec![0.0f32; n_sel];
            crate::tq4::qk_dots(&q_rot, kv_bytes, n_sel, n_blocks, row_stride, &mut scores);
            for v in &mut scores {
                *v *= att_scale;
            }
            softmax(&mut scores);
            if rot_dim == s.att {
                crate::tq4::pv_accum(
                    &scores,
                    &kv_bytes[k_bytes..],
                    n_sel,
                    n_blocks,
                    row_stride,
                    &masks,
                    head,
                );
            } else {
                let mut out_pad = vec![0.0f32; rot_dim];
                crate::tq4::pv_accum(
                    &scores,
                    &kv_bytes[k_bytes..],
                    n_sel,
                    n_blocks,
                    row_stride,
                    &masks,
                    &mut out_pad,
                );
                head.copy_from_slice(&out_pad[..s.att]);
            }
        });
        stats.dsa_score_ns += start.elapsed().as_nanos();
    }

    /// Full-context TQ4 attention for a single head using 2-stage Quest page-bounds
    /// pruning with an evaluated-max cutoff when `n >= 8192` tokens.
    #[cfg(test)]
    fn tq4_quest_head(
        &self,
        s: Shape,
        quest: &crate::tq4::QuestIndex,
        q: &[f32],
        n: usize,
        margin: f32,
    ) -> (Vec<f32>, usize, usize) {
        let stored = 2 * self.words(s.att);
        let row_stride = stored * 2;
        let k_bytes = self.words(s.att) * 2;
        let n_blocks = crate::tq4::blocks_for_dim(s.att);
        let masks: Vec<u64> = (0..n_blocks)
            .map(|b| crate::tq4::sign_mask(b as u64))
            .collect();
        let att_scale = 1.0 / (s.att as f32).sqrt();
        let mut q_rot = vec![0.0f32; n_blocks * crate::tq4::BLOCK_DIM];
        crate::tq4::rotate_query(q, &mut q_rot);
        let all_raw = crate::tq4::words_as_bytes(&self.rows[..n * stored]);
        let n_pages = n.div_ceil(crate::tq4::PAGE_TOKENS);
        let kept = quest.prune_softmax_pages(&q_rot, n, att_scale, margin, |p, out| {
            let start = p * crate::tq4::PAGE_TOKENS;
            crate::tq4::qk_dots(
                &q_rot,
                &all_raw[start * row_stride..],
                out.len(),
                n_blocks,
                row_stride,
                out,
            );
            for v in out.iter_mut() {
                *v *= att_scale;
            }
        });
        let kept_pages = kept.len();
        let mut scores = Vec::with_capacity(kept_pages * crate::tq4::PAGE_TOKENS);
        let mut out = vec![0.0f32; n_blocks * crate::tq4::BLOCK_DIM];
        if kept_pages == n_pages {
            for (p, page_scores) in &kept {
                let len = (n - p * crate::tq4::PAGE_TOKENS).min(crate::tq4::PAGE_TOKENS);
                scores.extend_from_slice(&page_scores[..len]);
            }
            softmax(&mut scores);
            crate::tq4::pv_accum(
                &scores,
                &all_raw[k_bytes..],
                n,
                n_blocks,
                row_stride,
                &masks,
                &mut out,
            );
            out.truncate(s.att);
            return (out, n_pages, n_pages);
        }
        // Gather surviving pages into contiguous L2 scratch, reusing evaluated scores.
        let page_bytes = crate::tq4::PAGE_TOKENS * row_stride;
        let mut buf = Vec::with_capacity(kept_pages * page_bytes);
        for (p, page_scores) in &kept {
            let start = p * crate::tq4::PAGE_TOKENS;
            let len = (n - start).min(crate::tq4::PAGE_TOKENS);
            let off = start * row_stride;
            buf.extend_from_slice(&all_raw[off..off + len * row_stride]);
            scores.extend_from_slice(&page_scores[..len]);
        }
        let kept_tokens = scores.len();
        softmax(&mut scores);
        crate::tq4::pv_accum(
            &scores,
            &buf[k_bytes..],
            kept_tokens,
            n_blocks,
            row_stride,
            &masks,
            &mut out,
        );
        out.truncate(s.att);
        (out, kept_pages, n_pages)
    }
}

fn ffn(w: &Weights, x: &Batch, shared: bool, stats: &mut Stats) -> Batch {
    let (up, down) = if shared {
        ("ffn_up_shexp", "ffn_down_shexp")
    } else {
        ("ffn_up", "ffn_down")
    };
    let mut h = w.m[up].apply(x);
    activate(&mut h, shared, stats);
    #[cfg(target_os = "macos")]
    if let Some(out) = w.m[down].sparse_w2(&h) {
        return out;
    }
    w.m[down].apply(&h)
}
fn activate(h: &mut Batch, shared: bool, stats: &mut Stats) {
    let activate_row = |row: &mut [f32]| {
        for a in row {
            *a = mxfp4::squared_relu(*a);
        }
    };
    if let [row] = h.as_mut_slice() {
        crate::dispatch::chunks(row, 512, 1, |_, dst| activate_row(dst));
    } else {
        crate::dispatch::chunks(h, 1, 1, |_, rows| activate_row(&mut rows[0]));
    }
    if stats.detail {
        let counts = if shared {
            &mut stats.shared_ffn
        } else {
            &mut stats.dense_ffn
        };
        for row in h.iter() {
            counts[0] += row.iter().filter(|&&v| v == 0.).count() as u64;
            counts[1] += row.len() as u64;
        }
    }
}
pub(crate) const MAX_PREFILL_BATCH: usize = 4096;
pub(crate) fn mixer_tile(hmx: bool) -> usize {
    if hmx && std::env::var("OXE_NEMO_MIXER_TILE").as_deref() != Ok("512") {
        1024
    } else {
        512
    }
}
use std::sync::atomic::{AtomicBool, Ordering};
pub(crate) fn check_cancel(cancel: Option<&AtomicBool>) -> Result<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Relaxed)) {
        return Err("[cancelled] Nano prefill".into());
    }
    Ok(())
}

fn route(
    w: &Weights,
    input: &crate::q8::Shared<'_>,
    cache: &Cache,
    b: usize,
    resident_only: bool,
) -> Result<(Vec<usize>, Row)> {
    route_into(
        w,
        input,
        cache,
        b,
        resident_only,
        Default::default(),
        &mut Default::default(),
        None,
    )
}

#[allow(clippy::too_many_arguments)]
fn route_into(
    w: &Weights,
    input: &crate::q8::Shared<'_>,
    cache: &Cache,
    b: usize,
    resident_only: bool,
    (mut ids, mut weights): (Vec<usize>, Row),
    (flat, rank): &mut (Row, Vec<usize>),
    _latent: Option<&mut Option<Batch>>,
) -> Result<(Vec<usize>, Row)> {
    let bias = &w.v["exp_probs_b.bias"];
    let width = input.rows.len();
    ids.clear();
    weights.clear();
    w.m["ffn_gate_inp"].router_flat(input, flat);
    kernels_sys::router::sigmoid_in_place(flat);
    #[cfg(target_os = "macos")]
    let selected = _latent.and_then(|slot| {
        // At one, four and eight lanes the CPU latent projection wins.
        if !(5..=7).contains(&width) || !crate::metal::experimental() {
            return None;
        }
        let (down, ids) =
            crate::metal::stage::route_down(&w.m["ffn_latent_down"], input.rows, flat, bias, 10)?;
        *slot = Some(down);
        Some(ids)
    });
    #[cfg(not(target_os = "macos"))]
    let selected: Option<Vec<u32>> = None;
    for lane in 0..width {
        let p = |i: usize| flat[i * width + lane];
        rank.clear();
        if let Some(ref winners) = selected {
            rank.extend(winners[lane * 10..][..10].iter().map(|&i| i as usize));
        } else {
            rank.extend(
                kernels_sys::router::biased_top10(flat, bias, width, lane)
                    .ok_or("nonfinite router")?,
            );
        }
        if resident_only {
            rank.retain(|&id| cache.resident(b, id));
        }
        let sum = rank.iter().map(|&i| p(i)).sum::<f32>();
        if resident_only && sum == 0. {
            continue;
        }
        if sum == 0. {
            return Err("zero router mass".into());
        }
        weights.extend(rank.iter().map(|&i| p(i) / sum * 3.16));
        ids.extend_from_slice(rank);
    }

    Ok((ids, weights))
}

fn merge_mixer(stats: &mut Stats, timing: &Stats) {
    stats.hmx_dsa += timing.hmx_dsa;
    stats.hmx_dsa_dsp_us += timing.hmx_dsa_dsp_us;
    stats.hmx_gdp_dsp_us += timing.hmx_gdp_dsp_us;
    stats.hmx_dsp_ns += timing.hmx_dsp_ns;
    stats.hmx_marshal_ns += timing.hmx_marshal_ns;
    stats.shared_ffn_ns += timing.shared_ffn_ns;
    if stats.detail {
        for (dst, n) in stats.shared_ffn.iter_mut().zip(timing.shared_ffn) {
            *dst += n;
        }
    }
    stats.gdp += timing.gdp;
    stats.dsa += timing.dsa;
    stats.gdp_proj_ns += timing.gdp_proj_ns;
    stats.gdp_conv_ns += timing.gdp_conv_ns;
    stats.gdp_scan_ns += timing.gdp_scan_ns;
    stats.gdp_glue_ns += timing.gdp_glue_ns;
    stats.dsa_convert_ns += timing.dsa_convert_ns;
    stats.dsa_score_ns += timing.dsa_score_ns;
    stats.dsa_index_ns += timing.dsa_index_ns;
}

#[test]
fn merge_mixer_accumulates_hmx_dsa() {
    let timing = Stats {
        hmx_dsa: std::time::Duration::from_millis(350),
        hmx_dsa_dsp_us: 345_706,
        ..Stats::default()
    };
    let mut total = Stats::default();
    for _ in 0..2 {
        merge_mixer(&mut total, &timing);
    }
    assert_eq!(total.hmx_dsa, timing.hmx_dsa * 2);
    assert_eq!(total.hmx_dsa_dsp_us, 691_412);
    assert!(total
        .to_string()
        .contains("hmx_dsa_ms=700.000000 hmx_dsa_dsp_ms=691.412"));
}

#[derive(Default)]
pub(crate) struct Routes {
    pub ids: Vec<usize>,
    pub weights: Row,
    pub latent: Batch,
}

#[allow(clippy::too_many_arguments)]
fn stream_routes(
    w: &Weights,
    b: usize,
    cache: &mut Cache,
    routes: Routes,
    ahead: crate::route_prefetch::Queue,
    compact: bool,
    stats: &mut Stats,
    cancel: Option<&AtomicBool>,
    #[cfg(feature = "npu-prefill")] hmx: Option<crate::hmx::Layer<'_>>,
) -> Result<Batch> {
    if cache.stq.is_some() || (stats.fast_stq && !stats.prefilling) {
        check_cancel(cancel)?;
        return cache.stq_sum(
            b,
            &routes.ids,
            &routes.weights,
            &routes.latent,
            false,
            stats,
            cancel,
        );
    }
    stream_outputs_impl(
        w,
        b,
        cache,
        &routes,
        &mxfp4::Input::batch(&routes.latent, compact),
        stats,
        cancel,
        #[cfg(feature = "npu-prefill")]
        hmx,
        0..cache.shape().experts,
        ahead,
        true,
    )
}

// Keep a slot for every original rank, including the other peer's ranks.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_outputs(
    w: &Weights,
    b: usize,
    cache: &mut Cache,
    routes: &Routes,
    x: &[mxfp4::Input<'_>],
    stats: &mut Stats,
    cancel: Option<&AtomicBool>,
    #[cfg(feature = "npu-prefill")] hmx: Option<crate::hmx::Layer<'_>>,
    owned: std::ops::Range<usize>,
) -> Result<Batch> {
    stream_outputs_impl(
        w,
        b,
        cache,
        routes,
        x,
        stats,
        cancel,
        #[cfg(feature = "npu-prefill")]
        hmx,
        owned,
        Default::default(),
        false,
    )
}

#[allow(clippy::too_many_arguments)]
fn stream_outputs_impl(
    w: &Weights,
    b: usize,
    cache: &mut Cache,
    routes: &Routes,
    x: &[mxfp4::Input<'_>],
    stats: &mut Stats,
    cancel: Option<&AtomicBool>,
    #[cfg(feature = "npu-prefill")] hmx: Option<crate::hmx::Layer<'_>>,
    owned: std::ops::Range<usize>,
    ahead: crate::route_prefetch::Queue,
    reduce: bool,
) -> Result<Batch> {
    let Routes { ids, weights, .. } = routes;
    let s = cache.shape();
    // The largest prefill has 4096 tokens and ten routes per token.
    const {
        assert!(MAX_PREFILL_BATCH * 10 <= u16::MAX as usize);
    }
    let small = ids.len() <= 320;
    let mut order = if small {
        std::mem::take(&mut cache.decode.order)
    } else {
        Vec::new()
    };
    order.resize(ids.len(), 0);
    let mut ends = [0u16; 513];
    mxfp4::stream_order(ids, owned, &mut order, (&mut ends[1..]).try_into().unwrap());
    let bin = |id: usize| &order[ends[id] as usize..ends[id + 1] as usize];
    if let Some(trace) = &mut stats.trace {
        for id in (0..s.experts).filter(|&id| !bin(id).is_empty()) {
            let bin = bin(id);
            trace.push((
                b as u8,
                id as u16,
                bin.len() as u32,
                bin.iter().map(|&i| weights[i]).sum(),
                cache.resident(b, id),
            ));
        }
    }
    #[cfg(feature = "npu-prefill")]
    let latent = &routes.latent;
    #[cfg(feature = "npu-prefill")]
    let mut cpu_ends = ends;
    #[cfg(not(feature = "npu-prefill"))]
    let cpu_ends = &ends;
    #[cfg(feature = "npu-prefill")]
    enum ExpertOffload<'a> {
        W8a8(&'a crate::hmx::experts::Experts, Vec<(usize, Vec<usize>)>),
        Mxfp4(
            &'a crate::hmx::mxfp4_hmx::Mxfp4Experts,
            Vec<(usize, Vec<usize>)>,
        ),
    }
    #[cfg(feature = "npu-prefill")]
    let offload = hmx.and_then(|layer| {
        if let Some(mxfp4) = layer.0.mxfp4_experts.as_ref() {
            if latent.len() >= mxfp4.mode.min_rows() {
                let selected = mxfp4.select(b, cache, &ends[..=s.experts]);
                if !selected.is_empty() {
                    let jobs: Vec<_> = selected
                        .into_iter()
                        .map(|id| {
                            let routes = bin(id).to_vec();
                            cpu_ends[id + 1] = ends[id];
                            stats.routes += routes.len() as u64;
                            if cache.resident(b, id) || mxfp4.pinned(b, id) {
                                stats.hits += routes.len() as u64;
                            } else {
                                stats.distinct_cold_experts += 1;
                                stats.prefill_misses += 1;
                                stats.misses += 1;
                            }
                            (id, routes)
                        })
                        .collect();
                    let mut removed = 0;
                    for i in 1..=s.experts {
                        removed += ends[i] - cpu_ends[i];
                        cpu_ends[i] = ends[i] - removed;
                    }
                    return Some((layer, ExpertOffload::Mxfp4(mxfp4, jobs)));
                }
            }
        }
        if latent.len() < crate::hmx::MIN_ROWS {
            return None;
        }
        let experts = layer.0.experts.as_ref()?;
        let selected = experts.config.select(&ends[..=s.experts]);
        if selected.is_empty() {
            return None;
        }
        let jobs: Vec<_> = selected
            .into_iter()
            .map(|id| {
                let routes = bin(id).to_vec();
                cpu_ends[id + 1] = ends[id];
                stats.routes += routes.len() as u64;
                if cache.resident(b, id) {
                    stats.hits += routes.len() as u64;
                } else {
                    stats.distinct_cold_experts += 1;
                    stats.prefill_misses += 1;
                    stats.misses += 1;
                }
                (id, routes)
            })
            .collect();
        // Rebuild CPU counts without moving the route indices used by bin().
        let mut removed = 0;
        for i in 1..=s.experts {
            removed += ends[i] - cpu_ends[i];
            cpu_ends[i] = ends[i] - removed;
        }
        Some((layer, ExpertOffload::W8a8(experts, jobs)))
    });
    // Only compact CPU routes are eligible. Do not contend with a fused sweep.
    #[cfg(feature = "npu-prefill")]
    let cert = hmx.filter(|_| {
        offload.is_none()
            && latent.len() >= 64
            && std::env::var("OXE_HMX_CERT_INT").as_deref() == Ok("on")
    });
    let results_by_route = std::sync::Mutex::new((
        vec![vec![]; ids.len()],
        Stats::default(),
        mxfp4::Wide::default(),
    ));
    stats.activations += (usize::from(cpu_ends[s.experts]) * s.hidden) as u64;
    let cache_ref = &*cache;
    let cpu = || -> Result<()> {
        cache_ref.stream(
            b,
            &w.experts,
            &cpu_ends[..=s.experts],
            stats,
            cancel,
            ahead,
            |id, up, down| {
                let jobs: Vec<_> = bin(id)
                    .chunks(mxfp4::GROUP)
                    .map(|group| mxfp4::Expert {
                        up,
                        down,
                        inputs: group.iter().map(|&i| &x[i / 10]).collect(),
                    })
                    .collect();
                // Only single-group jobs overlap. Never hold a lock across Rayon work.
                let mut wide = if jobs.len() > 1 {
                    std::mem::take(&mut results_by_route.lock().unwrap().2)
                } else {
                    mxfp4::Wide::default()
                };
                let mut timing = Stats::default();
                let (results, zeros) = mxfp4::evaluate_inner(
                    &mut wide,
                    &jobs,
                    s,
                    &mut timing,
                    #[cfg(feature = "npu-prefill")]
                    cert,
                );
                let mut collected = results_by_route.lock().unwrap();
                let (outputs, total, workspace) = &mut *collected;
                if jobs.len() > 1 {
                    *workspace = wide;
                }
                total.expert_decode_ns += timing.expert_decode_ns;
                total.expert_act_ns += timing.expert_act_ns;
                for (&i, row) in bin(id).iter().zip(results.into_iter().flatten()) {
                    outputs[i] = row;
                }
                zeros
            },
        )
    };
    #[cfg(feature = "npu-prefill")]
    let mut accumulated = None;
    #[cfg(not(feature = "npu-prefill"))]
    let accumulated: Option<Batch> = None;
    #[cfg(feature = "npu-prefill")]
    if let Some((layer, kind)) = offload {
        let jobs = match kind {
            ExpertOffload::W8a8(experts, jobs) => {
                let sweep = crate::hmx::experts::Sweep {
                    layer,
                    cache: cache_ref,
                    weights: &w.experts,
                    latent,
                    cancel,
                };
                // Start the reader pipeline even with a single CPU compute worker.
                let count = jobs.iter().map(|(_, r)| r.len()).sum();
                let mut rows = vec![vec![0.; s.latent]; count];
                let mut result = None;
                cache_ref.io.readers.in_place_scope(|scope| {
                    scope.spawn(|_| {
                        let start = Instant::now();
                        result = Some(
                            sweep
                                .run(experts, &jobs, &mut rows)
                                .map(|_| start.elapsed()),
                        );
                    });
                    cpu()
                })?;
                let elapsed = result.expect("reader scope joined")?;
                stats.hmx_experts += jobs.len() as u64;
                stats.hmx_expert += elapsed;
                for (&route, row) in jobs.iter().flat_map(|(_, r)| r).zip(rows) {
                    results_by_route.lock().unwrap().0[route] = row;
                }
                jobs
            }
            ExpertOffload::Mxfp4(mxfp4, jobs) => {
                // Both selectors sort by descending route count, then ID.
                // The INT8 selection is a prefix because its threshold is
                // at least 64 rows and slab dispatch starts at 16.
                let hot = layer.0.experts.as_ref().filter(|_| mxfp4.mode.pools() > 0);
                let split = hot.map_or(0, |e| e.config.select(&ends[..=s.experts]).len());
                debug_assert_eq!(
                    hot.map_or_else(Vec::new, |e| e.config.select(&ends[..=s.experts])),
                    jobs.iter().take(split).map(|j| j.0).collect::<Vec<_>>()
                );
                let (hot_jobs, cold_jobs) = jobs.split_at(split);
                let hot_rows = hot_jobs.iter().map(|(_, r)| r.len()).sum();
                let sweep = crate::hmx::mxfp4_hmx::Mxfp4Sweep {
                    layer,
                    weights: &w.experts,
                    cache: cache_ref,
                    latent,
                    cancel,
                };
                // Only the local combiner may consume a per-token sum. A
                // remote exchange always needs the original rank slots.
                let accum = reduce
                    && !cold_jobs.is_empty()
                    && matches!(mxfp4.mode, crate::hmx::mxfp4_hmx::Mode::Accum(_));
                let count = if accum {
                    hot_rows + latent.len()
                } else {
                    jobs.iter().map(|(_, r)| r.len()).sum()
                };
                let mut rows = vec![vec![0.; s.latent]; count];
                let mut result = None;
                rayon::in_place_scope(|scope| {
                    scope.spawn(|_| {
                        let start = Instant::now();
                        let (a, b) = rows.split_at_mut(hot_rows);
                        let (int8, fp16) = crate::dispatch::join(
                            || match hot {
                                Some(experts) if !hot_jobs.is_empty() => {
                                    crate::hmx::experts::Sweep {
                                        layer,
                                        cache: cache_ref,
                                        weights: &w.experts,
                                        latent,
                                        cancel,
                                    }
                                    .run(experts, hot_jobs, a)
                                }
                                _ => Ok(()),
                            },
                            || sweep.run(mxfp4, cold_jobs, b, accum.then_some(weights.as_slice())),
                        );
                        result = Some(int8.and(fp16).map(|_| start.elapsed()));
                    });
                    cpu()
                })?;
                let elapsed = result.expect("mxfp4 scope joined")?;
                stats.hmx_experts += jobs.len() as u64;
                stats.hmx_expert += elapsed;
                if accum {
                    accumulated = Some(rows.split_off(hot_rows));
                }
                for (&route, row) in jobs.iter().flat_map(|(_, r)| r).zip(rows) {
                    results_by_route.lock().unwrap().0[route] = row;
                }
                jobs
            }
        };
        let _ = jobs;
    } else {
        cpu()?;
    }
    #[cfg(not(feature = "npu-prefill"))]
    cpu()?;
    if small {
        cache.decode.order = order;
    }
    let (outputs, timing, _) = results_by_route.into_inner().unwrap();
    stats.expert_decode_ns += timing.expert_decode_ns;
    stats.expert_act_ns += timing.expert_act_ns;
    if let Some(mut sum) = accumulated {
        // Offloaded ranks have empty rows. Only the CPU and INT8 remainder
        // needs combining, in original rank order after the FP16 contribution.
        for (i, (row, &p)) in outputs.into_iter().zip(weights).enumerate() {
            if row.is_empty() || p == 0. {
                continue;
            }
            for (a, v) in sum[i / 10].iter_mut().zip(row) {
                *a += v * p;
            }
        }
        Ok(sum)
    } else if reduce {
        Ok(weighted_routed_sum(outputs, weights))
    } else {
        Ok(outputs)
    }
}

// Count each cold key once, including keys shared with the anchor.
// Continue scanning after the first veto to account for the omitted union.
fn gate_prefix(
    ids: &[usize],
    budget: usize,
    resident: impl Fn(usize) -> bool,
    stats: &mut Stats,
) -> usize {
    let mut seen = [false; crate::NANO.experts];
    let rows = ids.len() / 10;
    let mut keep = rows;
    stats.miss_gate_checks += 1;
    for (lane, group) in ids.as_chunks::<10>().0.iter().enumerate() {
        let cold = group
            .iter()
            .filter(|&&id| !std::mem::replace(&mut seen[id], true) && !resident(id))
            .count();
        if lane > 0 && cold > budget {
            keep = keep.min(lane);
        }
        if lane >= keep {
            stats.miss_gate_cold_reads_saved += cold as u64;
        }
    }
    if keep < rows {
        stats.miss_gate_truncations += 1;
        stats.miss_gate_lanes_dropped += (rows - keep) as u64;
    }
    keep
}

fn resident_draft(
    ids: &mut Vec<usize>,
    weights: &mut Row,
    k: usize,
    resident: impl Fn(usize) -> bool,
    stats: &mut Stats,
) {
    let mut kept = 0;
    for i in 0..ids.len() {
        if !resident(ids[i]) {
            stats.mtp_draft_cold_skipped += 1;
        } else if kept < k && weights[i] > 0. {
            ids[kept] = ids[i];
            weights[kept] = weights[i];
            kept += 1;
        }
    }
    ids.truncate(kept);
    weights.truncate(kept);
    stats.mtp_draft_resident_hits += kept as u64;
    if !stats.draft_raw && kept > 0 {
        let mass = weights.iter().sum::<f32>();
        for w in weights {
            *w = *w / mass * 3.16;
        }
    }
}

// Cache residency is per expert. Snapshot it before any reads are
// submitted, then split a single stable scatter without probing the cache
// a second time for every rank.
fn partition_routes(ids: &[usize], order: &mut Vec<usize>) -> (Vec<usize>, Vec<usize>) {
    let mut resident = [0u64; 8];
    for &rank in order.iter() {
        let id = ids[rank];
        resident[id / 64] |= 1 << (id % 64);
    }
    let mut hot = Vec::with_capacity(resident.iter().map(|m| m.count_ones() as usize).sum());
    let mut cold = Vec::with_capacity(ids.len() - order.len());
    order.resize(ids.len(), 0);
    mxfp4::scatter(ids, |_| true, order);
    order.retain(|&i| {
        let id = ids[i];
        if resident[id / 64] & (1 << (id % 64)) == 0 {
            cold.push(i);
            false
        } else {
            if hot.last() != Some(&id) {
                hot.push(id);
            }
            true
        }
    });
    (hot, cold)
}

#[test]
fn partition_preserves_rank_order() {
    for width in 9..=crate::MAX_VERIFY_ROWS {
        let ids: Vec<_> = (0..10 * width).map(|i| (i * 53 + 511) % 512).collect();
        for divisor in [1, 2, 17, 513] {
            let (mut order, mut cold): (Vec<_>, Vec<_>) =
                (0..ids.len()).partition(|&i| (ids[i] + 1) % divisor == 0);
            let mut expected = order.clone();
            expected.sort_by_key(|&i| ids[i]);
            cold.sort_by_key(|&i| ids[i]);
            let mut distinct: Vec<_> = expected.iter().map(|&i| ids[i]).collect();
            distinct.dedup();
            assert_eq!(partition_routes(&ids, &mut order), (distinct, cold));
            assert_eq!(order, expected);
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn moe(
    schedule: Schedule,
    w: &Weights,
    b: usize,
    blocks: &[(crate::descriptor::Block, Weights)],
    cache: &mut Cache,
    remote: &mut Option<crate::mesh_fleet::Remote>,
    r: Batch,
    mut gated: Option<(Vec<usize>, Row)>,
    compact: bool,
    stats: &mut Stats,
    cancel: Option<&AtomicBool>,
    mixer: impl FnOnce(&mut Stats) -> Result<Batch> + Send,
) -> Result<Batch> {
    // Block 40 is proposal-only. Teacher forcing ends at KV append.
    let [trunk, mtp] = cache.limits();
    let streaming = remote.as_ref().is_some_and(|peer| peer.streams(b));
    let stq = cache.stq.is_some() || (stats.fast_stq && !stats.prefilling);
    let rendezvous = stats.rendezvous && b < 40 && !stq;
    let reuse_routes = r.len() <= 8 || (stq && r.len() <= crate::MAX_VERIFY_ROWS + 1);
    if stq && remote.is_some() {
        return Err("STQ requires local experts".into());
    }
    let limit = stats.draft_resident.filter(|_| b == 40 && remote.is_none());
    let legacy = b == 40 && mtp == 0 && !streaming && !stq && limit.is_none();
    let resident_only = legacy || limit.is_some();
    // A tiny partition may need multiple reads for one route. Keep trunk
    // chunks on token boundaries so grouped kernels see the correct inputs.
    let chunk = if resident_only || (streaming && b == 40) {
        10
    } else if b == 40 {
        mtp
    } else {
        trunk / 10 * 10
    };
    if b == 40 {
        assert_eq!(r.len(), 1);
    }
    let input = crate::q8::Shared::new(&r);
    #[cfg(target_os = "macos")]
    let mut mixer_slot = Some(mixer);
    // Borrow the whole resident route before submit can promote cold
    // records or evict hot slots. On misses, drain reads before borrowing
    // any image. submit pins at most eight rows at a time.
    #[cfg(target_os = "macos")]
    if (!compact || crate::metal::experimental())
        && !stq
        && remote.is_none()
        && r.len() <= 32
        && cache.sigma == 0.
        && crate::metal::enabled()
    {
        check_cancel(cancel)?;
        let mut projected = None;
        let (ids, weights) = route_into(
            w,
            &input,
            cache,
            b,
            resident_only,
            Default::default(),
            &mut Default::default(),
            Some(&mut projected),
        )?;
        if !ids.is_empty() && chunk >= 10 {
            let trace = if stats.prefilling && stats.trace.is_some() {
                Some(
                    ids.iter()
                        .zip(&weights)
                        .map(|(&id, &weight)| {
                            (b as u8, id as u16, 1, weight, cache.resident(b, id))
                        })
                        .collect::<Vec<_>>(),
                )
            } else {
                None
            };
            let mut latent = projected.unwrap_or_else(|| w.m["ffn_latent_down"].shared(&input));
            // Metal consumes floats. Expand the same Q8 codes and scales used
            // by wide verify, CPU fallback and remote experts before dispatch.
            if compact {
                expand_compact_inputs(&mut latent);
            }
            let start = Instant::now();
            let mut shared_result = None;
            let mut shared_time = std::time::Duration::ZERO;
            let mut hidden = None;
            let spectral = stats.metal_spectral && !stats.prefilling && r.len() == 1 && b < 40;
            let sum = if cache.metal_ready(b, &ids) {
                static ASYNC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let enabled = *ASYNC
                    .get_or_init(|| std::env::var("OXE_NEMO_METAL_ASYNC").as_deref() == Ok("on"));
                // The mixer mutates recurrent state. Once consumed, even
                // a failed Metal join must never fall through to replay.
                let projection = if !enabled
                    && crate::metal::experimental()
                    && matches!(r.len(), 1 | 4..=8)
                    && w.m["ffn_up_shexp"].rows >= 4096
                    && w.m["ffn_up_shexp"].native_metal_kind().is_some()
                {
                    let x = mixer_slot.take().unwrap()(stats)?;
                    match crate::metal::stage::Projection::new(&w.m["ffn_up_shexp"], &x) {
                        Some(proj) => Some(proj),
                        None => {
                            shared_result = Some(Ok(ffn(w, &x, true, stats)));
                            None
                        }
                    }
                } else {
                    None
                };
                let mut work = |stats: &mut Stats| {
                    let begin = Instant::now();
                    shared_result =
                        Some(mixer_slot.take().unwrap()(stats).map(|x| ffn(w, &x, true, stats)));
                    shared_time = begin.elapsed();
                };
                cache.metal_experts(
                    spectral,
                    b,
                    (&ids, &weights),
                    &latent,
                    Some(stats),
                    enabled.then_some(&mut work),
                    projection.as_ref().map(|p| (p, hidden.insert(Vec::new()))),
                )
            } else {
                let size = chunk.min(80);
                let mut result = Vec::with_capacity(r.len());
                for (i, group) in ids.chunks(size).enumerate() {
                    check_cancel(cancel)?;
                    if let Some(pending) = cache.submit(b, &w.experts, group, stats)? {
                        cache.finish_each(pending, stats, |_, _, _| {})?;
                    }
                    let offset = i * size;
                    let rows = &latent[offset / 10..(offset + group.len()).div_ceil(10)];
                    let Some(y) = cache.metal_experts(
                        spectral,
                        b,
                        (group, &weights[offset..][..group.len()]),
                        rows,
                        None,
                        None,
                        None,
                    ) else {
                        break;
                    };
                    result.extend(y);
                }
                (result.len() == r.len()).then_some(result)
            };
            // The recurrent mixer mutates state. Never replay it on a failed join.
            let shared = shared_result.transpose()?;
            if (shared.is_some() || hidden.is_some()) && sum.is_none() {
                return Err("Metal experts failed after mixer execution".into());
            }
            if let Some(sum) = sum {
                if let (Some(dst), Some(entries)) = (&mut stats.trace, trace) {
                    dst.extend(entries);
                }
                stats.expert += start.elapsed().saturating_sub(shared_time);
                stats.activations += (ids.len() * cache.shape().hidden) as u64;
                if let Some(total) = &mut stats.verify_union {
                    *total += ids
                        .iter()
                        .copied()
                        .collect::<std::collections::HashSet<_>>()
                        .len() as u64;
                }
                let routed = normalized(sum, &w.v["ffn_routed_norm"]);
                let mut shared = if let Some(mut h) = hidden {
                    if !h.iter().flatten().all(|v| v.is_finite()) {
                        return Err("nonfinite Metal shared projection".into());
                    }
                    activate(&mut h, true, stats);
                    let down = &w.m["ffn_down_shexp"];
                    if r.len() >= 4 {
                        if let Some(y) =
                            crate::metal::stage::merge(down, &h, &w.m["ffn_latent_up"], &routed)
                        {
                            return Ok(y);
                        }
                    }
                    down.sparse_w2(&h).unwrap_or_else(|| down.apply(&h))
                } else {
                    match shared {
                        Some(y) => y,
                        None => ffn(w, &mixer_slot.take().unwrap()(stats)?, true, stats),
                    }
                };
                add(&mut shared, w.m["ffn_latent_up"].apply(&routed));
                return Ok(shared);
            }
        }
    }
    #[cfg(target_os = "macos")]
    let mixer = mixer_slot.unwrap();
    if let Some(peer) = remote.as_mut().filter(|_| !streaming) {
        let (routes, latent) = crate::dispatch::join(
            || route(w, &input, cache, b, false),
            || w.m["ffn_latent_down"].shared(&input),
        );
        let (ids, weights) = routes?;
        let inputs = mxfp4::Input::batch(&latent, compact);
        let (mut shared, sum) = peer.evaluate(b, &ids, &weights, &latent, &inputs, |first| {
            let shared = ffn(
                w,
                &mixer(stats).expect("CPU fleet mixer is infallible"),
                true,
                stats,
            );
            let rows = if first == 0 {
                vec![]
            } else {
                fleet_routed(cache, b, &ids, &inputs, stats, 0..first)
            };
            (shared, rows)
        })?;
        add(
            &mut shared,
            w.m["ffn_latent_up"].apply(&normalized(sum, &w.v["ffn_routed_norm"])),
        );
        return Ok(shared);
    }
    let mut timing = Stats {
        detail: stats.detail,
        ..Default::default()
    };
    // At eight rows the union can still span all 80 ranks. Use the
    // grouped loader once and preserve the original FP32 reduction order.
    let wide = !stats.prefilling
        && ((r.len() == 8 && b < 40) || (9..=crate::MAX_VERIFY_ROWS).contains(&r.len()));
    type PendingRoutes = (
        Vec<usize>,
        Vec<f32>,
        Option<crate::cache::Pending>,
        Option<Box<crate::route_prefetch::Queue>>,
    );
    let mut route = |cache: &mut Cache, stats: &mut Stats| -> Result<PendingRoutes> {
        let start = Instant::now();
        let (mut ids, mut weights) = if let Some(routes) = gated.take() {
            routes
        } else if reuse_routes {
            let mut router = std::mem::take(&mut cache.decode.router);
            let routes = std::mem::take(&mut cache.decode.routes);
            let result = route_into(w, &input, cache, b, legacy, routes, &mut router, None);
            cache.decode.router = router;
            result?
        } else {
            route(w, &input, cache, b, legacy)?
        };
        if stats.union_budget != 0
            && !stats.prefilling
            && stats.verify_union.is_some()
            && !streaming
            && ids.len() == r.len() * 10
        {
            stats.pruned |= kernels_sys::adaptive::prune::<512, 10>(
                &mut ids,
                &mut weights,
                b,
                stats.union_budget,
                |id| stq && cache.stq_resident(stats.fast_stq, b, id),
            );
        }
        if let Some(k) = limit {
            let fast = stats.fast_stq;
            resident_draft(
                &mut ids,
                &mut weights,
                k,
                |id| {
                    if stq {
                        cache.stq_draft_resident(fast, id)
                    } else {
                        cache.resident(b, id)
                    }
                },
                stats,
            );
        }
        if b < 40 {
            stats.router_ns += start.elapsed().as_nanos();
        }
        if let Some(total) = &mut stats.verify_union {
            // One bit per expert in this layer, before cache chunking.
            let mut seen = [0u64; crate::NANO.experts / 64];
            for &id in &ids {
                seen[id / 64] |= 1 << (id % 64);
            }
            *total += seen
                .iter()
                .map(|word| u64::from(word.count_ones()))
                .sum::<u64>();
        }
        let pending = if rendezvous {
            // Pin the first union chunk while the mixer runs. Keep rank order separately for the final FP32 fold.
            let mut keys = [0; 80];
            keys[..ids.len()].copy_from_slice(&ids);
            let keys = &mut keys[..ids.len()];
            keys.sort_unstable();
            let mut n = 0;
            for i in 0..keys.len() {
                if n == 0 || keys[i] != keys[n - 1] {
                    keys[n] = keys[i];
                    n += 1;
                }
            }
            let reused = (ids.len() - n) as u64;
            let s = cache.shape();
            stats.rendezvous_batches += 1;
            stats.rendezvous_tokens += r.len() as u64;
            stats.rendezvous_unique_experts += n as u64;
            stats.rendezvous_expert_reuses += reused;
            stats.rendezvous_weight_bytes_saved +=
                reused * (2 * s.hidden * s.latent / 32 * 17) as u64;
            cache.submit(b, &w.experts, &keys[..n.min(trunk)], stats)?
        } else if stq || resident_only || wide || r.len() > 8 {
            None
        } else {
            cache.submit(b, &w.experts, &ids[..chunk.min(ids.len())], stats)?
        };
        if b < 40 && !stats.prefilling && !streaming {
            cache.oracle_after_route(b, &ids, blocks, stats);
        }
        // Short wide prompts fit one mixer tile. The <=8-token path
        // already launches its demand reads in submit above.
        let ahead = if cache.route_prefetch
            && stats.prefilling
            && r.len() > 8
            && !streaming
            && !stq
            && !rendezvous
        {
            let mut q = Box::<crate::route_prefetch::Queue>::default();
            cache.route_ahead(b, &w.experts, &ids, &mut q)?;
            Some(q)
        } else {
            None
        };
        Ok((ids, weights, pending, ahead))
    };
    let latent_down = || {
        let start = Instant::now();
        (
            w.m["ffn_latent_down"].shared(&input),
            start.elapsed().as_nanos(),
        )
    };
    let mix_shared = || {
        let x = mixer(&mut timing);
        let start = Instant::now();
        (
            x.map(|x| ffn(w, &x, true, &mut timing)),
            start.elapsed().as_nanos(),
        )
    };

    // Group repeated ranks by expert. Reserve only distinct slots and pin
    // every resident input until its output has been materialized.
    let submit_wide =
        |cache: &mut Cache, ids: &[usize], ranks: &[usize], hot: &[usize], stats: &mut Stats| {
            let capacity = (trunk - hot.len()).min(80);
            let mut keys = [0; 80];
            let mut n = 0;
            let mut len = 0;
            for group in ranks.chunk_by(|&i, &j| ids[i] == ids[j]).take(capacity) {
                keys[n] = ids[group[0]];
                n += 1;
                len += group.len();
            }
            if n == 0 {
                return Ok::<_, String>((0, None));
            }
            let pending = cache.submit_protected(b, &w.experts, &keys[..n], hot, stats)?;
            // Duplicate ranks consume no additional slot or read.
            for group in ranks[..len].chunk_by(|&i, &j| ids[i] == ids[j]) {
                cache.repeat_route(b, ids[group[0]], group.len() - 1, stats);
            }
            Ok((len, pending))
        };
    let prepare_wide =
        |cache: &mut Cache, ids: &[usize], latent: &Batch, stats: &mut Stats| -> Result<Batch> {
            let mut outputs = decode_rows(ids.len());
            let mut order = cache.resident_ranks(b, ids, stats);
            let (hot, cold) = partition_routes(ids, &mut order);
            let (mut first, mut pending) = submit_wide(cache, ids, &cold, &hot, stats)?;
            let x = expert_inputs(latent, compact, stats);
            if !order.is_empty() {
                let start = Instant::now();
                stats.activations += (order.len() * cache.shape().hidden) as u64;
                evaluate_order(cache, b, ids, &x, stats, &order, &mut outputs);
                stats.expert += start.elapsed();
            }
            if !cold.is_empty() {
                let mut remaining = cold.as_slice();
                while !remaining.is_empty() {
                    // A fully pinned partition must finish its hot work first.
                    if first == 0 {
                        (first, pending) = submit_wide(cache, ids, remaining, &[], stats)?;
                    }
                    let (group, rest) = remaining.split_at(first);
                    first = 0;
                    remaining = rest;
                    let mut run = |cache: &Cache, ranks: &[usize], stats: &mut Stats| {
                        stats.activations += (ranks.len() * cache.shape().hidden) as u64;
                        let start = Instant::now();
                        evaluate_order(cache, b, ids, &x, stats, ranks, &mut outputs);
                        stats.expert += start.elapsed();
                    };
                    // Synchronous zip/oracle promotions have no CQE.
                    for ranks in group.chunk_by(|&i, &j| ids[i] == ids[j]) {
                        if cache.resident(b, ids[ranks[0]]) {
                            run(cache, ranks, stats);
                        }
                    }
                    if let Some(reads) = pending.take() {
                        cache.finish_each(reads, stats, |cache, id, stats| {
                            let start = group.partition_point(|&i| ids[i] < id);
                            let end = group.partition_point(|&i| ids[i] <= id);
                            run(cache, &group[start..end], stats);
                        })?;
                    }
                }
            }
            Ok(outputs)
        };
    let evaluate = |cache: &mut Cache,
                    stats: &mut Stats,
                    routes: Result<PendingRoutes>,
                    latent: Batch|
     -> Result<Option<Batch>> {
        let (ids, weights, pending, ahead) = routes?;
        // With no resident mass the shared expert alone supplies the draft.
        if ids.is_empty() {
            cache.decode.routes = (ids, weights);
            return Ok(None);
        }
        let sum = if stq {
            let sum = cache.stq_sum(b, &ids, &weights, &latent, reuse_routes, stats, cancel);
            if reuse_routes {
                cache.decode.routes = (ids, weights);
            }
            sum?
        } else if rendezvous {
            let x = expert_inputs(&latent, compact, stats);
            let mut order = [0; 80];
            let n = mxfp4::scatter(&ids, |_| true, &mut order);
            let mut outputs = decode_rows(n);
            if let Some(reads) = pending {
                cache.finish_each(reads, stats, |_, _, _| {})?;
            }
            let start = Instant::now();
            stats.activations += (n * cache.shape().hidden) as u64;
            let mut ranks = &order[..n];
            let mut first = true;
            while !ranks.is_empty() {
                let mut keys = [0; 80];
                let mut len = 0;
                let mut count = 0;
                for group in ranks.chunk_by(|&i, &j| ids[i] == ids[j]).take(trunk) {
                    keys[count] = ids[group[0]];
                    count += 1;
                    len += group.len();
                }
                if let Some(reads) = if first {
                    None
                } else {
                    cache.submit(b, &w.experts, &keys[..count], stats)?
                } {
                    cache.finish_each(reads, stats, |_, _, _| {})?;
                }
                evaluate_order(cache, b, &ids, &x, stats, &ranks[..len], &mut outputs);
                ranks = &ranks[len..];
                first = false;
            }
            stats.expert += start.elapsed();
            cache.decode.routes = (ids, weights);
            reduce_decode_rows(outputs, &cache.decode.routes.1)
        } else if wide {
            let outputs = prepare_wide(cache, &ids, &latent, stats)?;
            reduce_decode_rows(outputs, &weights)
        } else if r.len() > 8 {
            stream_routes(
                w,
                b,
                cache,
                Routes {
                    ids,
                    weights,
                    latent,
                },
                ahead.map(|q| *q).unwrap_or_default(),
                compact,
                stats,
                None,
                #[cfg(feature = "npu-prefill")]
                None,
            )?
        } else {
            // Short prefill tails bypass stream_outputs and its grouped trace.
            if stats.prefilling {
                if let Some(trace) = &mut stats.trace {
                    for (&id, &weight) in ids.iter().zip(&weights) {
                        trace.push((b as u8, id as u16, 1, weight, cache.resident(b, id)));
                    }
                }
            }
            cache.decode.reset_sum(r.len());
            let mut pending = pending;
            for (index, group) in ids.chunks(chunk).enumerate() {
                let offset = index * chunk;
                if index > 0 {
                    pending = cache.submit(b, &w.experts, group, stats)?;
                }
                let rows = &latent[offset / 10..(offset + group.len()).div_ceil(10)];
                let cold = pending.as_ref().map_or(0, |p| p.cold);
                evaluate_routes(cache, b, group, rows, compact, stats, !cold, 0);
                if let Some(reads) = pending.take() {
                    drain_routes(cache, b, group, rows, compact, stats, reads)?;
                }
                for i in 0..group.len() {
                    let route = offset + i;
                    if weights[route] != 0. {
                        cache.decode.accumulate(route / 10, i, weights[route]);
                    }
                }
            }
            cache.decode.routes = (ids, weights);
            std::mem::take(&mut cache.decode.sum)
        };
        let sum = normalized(sum, &w.v["ffn_routed_norm"]);
        let start = Instant::now();
        let up = w.m["ffn_latent_up"].apply(&sum);
        if reuse_routes {
            cache.decode.sum = sum;
        }
        if b < 40 {
            stats.latent_proj_ns += start.elapsed().as_nanos();
        }
        Ok(Some(up))
    };

    // Both projections read the pre-mixer shortcut. Only the routed side
    // owns the cache. Join the mixer even if routing or expert reads fail.
    // Split at the routing join. With overlap the mixer starts alongside
    // prep, otherwise it finishes inside prep before evaluation starts.
    let start = Instant::now();
    // Nano routes the independent hc_moe_read shortcut. Its exact top ten
    // are known before the mixer, so move the one demand submission ahead
    // of attention without speculative admission or a second router pass.
    let single = b < 40 && r.len() == 1 && !stats.prefilling && !streaming;
    let early = single && cache.early_route(stq, stats.attn_hit_streak);
    let before = stats.decode_misses;
    let before_stq = stats.stq_misses;
    let mut submitted = 0;
    let ready_routes = if early {
        let routes = route(cache, stats)?;
        submitted = if stq {
            cache.advise_stq(b, &routes.0)
        } else {
            stats.decode_misses - before
        };
        stats.attn_prefetch_layers += 1;
        stats.attn_prefetch_submitted += submitted;
        Some(routes)
    } else {
        None
    };
    // Even on mixer failure keep Pending on the normal evaluate
    // path, which drains all completions (including errors) before reuse.
    let route = |cache: &mut Cache, stats: &mut Stats| match ready_routes {
        Some(routes) => Ok(routes),
        None => route(cache, stats),
    };
    let ((up, down_ns, ready), (shared, shared_ns)) = if schedule.overlap {
        // Keep consuming completions alongside the mixer. Only this branch
        // owns the cache, and the join still drains it on mixer errors.
        let shortcut = || {
            let (routes, (latent, ns)) = crate::dispatch::join(|| route(cache, stats), latent_down);
            let ready = Instant::now();
            (evaluate(cache, stats, routes, latent), ns, ready)
        };
        crate::dispatch::join(shortcut, mix_shared)
    } else {
        let mix = || crate::dispatch::join(latent_down, mix_shared);
        // Launch hybrid misses before the mixer takes the pool.
        let (routes, ((latent, ns), shared)) = if streaming || early {
            (route(cache, stats), mix())
        } else {
            crate::dispatch::join(|| route(cache, stats), mix)
        };
        let ready = Instant::now();
        ((evaluate(cache, stats, routes, latent), ns, ready), shared)
    };
    // Propagate mixer errors only after evaluate has returned the reader.
    let mut shared = shared?;
    let prep = ready.duration_since(start).as_nanos();
    let body = ready.elapsed().as_nanos();
    if up.is_ok() {
        if single {
            stats.attn_prefetch_hits += submitted;
            stats.attn_hit_streak = if stats.decode_misses == before {
                stats.attn_hit_streak.saturating_add(1)
            } else {
                0
            };
            if stq {
                stats.oracle_hit_streak = if stats.stq_misses == before_stq {
                    stats.oracle_hit_streak.saturating_add(1)
                } else {
                    0
                };
            }
        }
        schedule.observe(prep + body);
    }
    if b < 40 {
        stats.moe_prep_wall_ns += prep;
        stats.moe_body_wall_ns += body;
        stats.shared_ffn_ns += shared_ns;
        stats.latent_proj_ns += down_ns;
    }
    merge_mixer(stats, &timing);
    if let Some(up) = up? {
        add(&mut shared, up);
    }
    Ok(shared)
}

// Accumulate in router rank order on either peer. Never reduce per core.
pub(crate) fn weighted_routed_sum(outputs: Batch, weights: &[f32]) -> Batch {
    reduce_rows(&outputs, weights)
}

fn reduce_rows(outputs: &Batch, weights: &[f32]) -> Batch {
    assert_eq!(outputs.len(), weights.len());
    let mut sum = vec![vec![0.; outputs[0].len()]; weights.len().div_ceil(10)];
    for (i, (y, &p)) in outputs.iter().zip(weights).enumerate() {
        if p == 0. {
            continue;
        }
        for (a, v) in sum[i / 10].iter_mut().zip(y) {
            *a += v * p
        }
    }
    sum
}

pub(crate) fn fleet_routed(
    cache: &Cache,
    b: usize,
    ids: &[usize],
    x: &[mxfp4::Input<'_>],
    stats: &mut Stats,
    owned: std::ops::Range<usize>,
) -> Batch {
    stats.activations += (ids.len() * cache.shape().hidden) as u64;
    let mut outputs = vec![vec![]; ids.len()];
    let mut local = [0; 320];
    let mut large;
    let order = if ids.len() <= local.len() {
        let n = mxfp4::scatter(ids, |i| owned.contains(&ids[i]), &mut local);
        &local[..n]
    } else {
        large = (0..ids.len())
            .filter(|&i| owned.contains(&ids[i]))
            .collect::<Vec<_>>();
        large.sort_unstable_by_key(|&i| ids[i]);
        &large[..]
    };
    if order.is_empty() {
        return outputs;
    }
    let groups: Vec<_> = order
        .chunk_by(|&i, &j| ids[i] == ids[j])
        .flat_map(|g| g.chunks(mxfp4::GROUP))
        .collect();
    let jobs: Vec<_> = groups
        .iter()
        .map(|g| {
            let (up, down) = cache.weights(b, ids[g[0]]);
            let inputs = g.iter().map(|&i| &x[i / 10]).collect();
            mxfp4::Expert { up, down, inputs }
        })
        .collect();
    let (results, zeros) = mxfp4::evaluate(&mut Default::default(), &jobs, cache.shape(), stats);
    stats.zeros += zeros as u64;
    for (group, rows) in groups.into_iter().zip(results) {
        for (&i, row) in group.iter().zip(rows) {
            outputs[i] = row
        }
    }
    outputs
}
thread_local! {
    static DECODE_ROWS: std::cell::RefCell<Batch> = const { std::cell::RefCell::new(Vec::new()) };
}

fn decode_rows(n: usize) -> Batch {
    let mut rows = DECODE_ROWS.take();
    rows.resize_with(n, Vec::new);
    rows
}

fn reduce_decode_rows(mut outputs: Batch, weights: &[f32]) -> Batch {
    let sum = reduce_rows(&outputs, weights);
    if outputs.len() <= 160 {
        for row in &mut outputs {
            row.clear();
        }
        DECODE_ROWS.set(outputs);
    }
    sum
}

fn evaluate_order(
    cache: &Cache,
    b: usize,
    ids: &[usize],
    x: &[mxfp4::Input<'_>],
    stats: &mut Stats,
    order: &[usize],
    outputs: &mut Batch,
) {
    if order.is_empty() {
        return;
    }
    // The decode router contributes at most ten routes for each of 16 tokens.
    let mut grouped = [0usize; 160];
    let order = if mxfp4::sigma::enabled(cache.sigma, b, x.len(), stats) {
        let sorted = &mut grouped[..order.len()];
        sorted.copy_from_slice(order);
        let n = mxfp4::sigma::partition(sorted, ids);
        let (single, shared) = sorted.split_at(n);
        if !single.is_empty() {
            let s = cache.shape();
            let mut rem = [0.; 16];
            for (v, input) in rem.iter_mut().zip(x) {
                *v = mxfp4::sigma::tail(input);
            }
            type SigmaRow = (Vec<f32>, mxfp4::sigma::Counts, usize);
            thread_local! {
                static ACTIVATIONS: std::cell::RefCell<Vec<f32>> = const { std::cell::RefCell::new(Vec::new()) };
                static RESULTS: std::cell::RefCell<Vec<SigmaRow>> = const { std::cell::RefCell::new(Vec::new()) };
            }
            RESULTS.with_borrow_mut(|results| {
                if results.len() < n {
                    results.resize_with(n, Default::default);
                }
                for (slot, &rank) in results.iter_mut().zip(single) {
                    std::mem::swap(&mut slot.0, &mut outputs[rank]);
                    slot.0.resize(s.latent, 0.);
                }
                crate::dispatch::chunks(&mut results[..n], 1, 1, |i, out| {
                    let rank = single[i];
                    let id = ids[rank];
                    let t = rank / 10;
                    let (up, down) = cache.weights(b, id);
                    let (y, counts, zeros) = &mut out[0];
                    ACTIVATIONS.with_borrow_mut(|a| {
                        a.resize(s.hidden, 0.);
                        *counts = mxfp4::sigma::run(
                            up,
                            cache.tail_norms(b, id),
                            &x[t],
                            rem[t],
                            cache.sigma,
                            a,
                        );
                        let (scales, codes) = down.split_at(s.hidden * s.latent / 32);
                        *zeros =
                            mxfp4::apply_strips::<true>(s.hidden, s.latent, scales, codes, a, y)
                                .unwrap();
                    });
                });
                for (&rank, (y, counts, zeros)) in single.iter().zip(results) {
                    std::mem::swap(&mut outputs[rank], y);
                    counts.record(stats, s.hidden);
                    stats.zeros += *zeros as u64;
                }
            });
        }
        if shared.is_empty() {
            return;
        }
        shared
    } else {
        order
    };
    let groups: Vec<_> = order
        .chunk_by(|&i, &j| ids[i] == ids[j])
        .flat_map(|g| g.chunks(mxfp4::GROUP))
        .collect();
    let jobs: Vec<_> = groups
        .iter()
        .map(|g| {
            let (up, down) = cache.weights(b, ids[g[0]]);
            let inputs = g.iter().map(|&i| &x[i / 10]).collect();
            mxfp4::Expert { up, down, inputs }
        })
        .collect();
    let (results, zeros) = mxfp4::evaluate(&mut Default::default(), &jobs, cache.shape(), stats);
    stats.zeros += zeros as u64;
    for (group, rows) in groups.into_iter().zip(results) {
        for (&i, row) in group.iter().zip(rows) {
            outputs[i] = row
        }
    }
}

#[cfg(target_os = "macos")]
fn expand_compact_inputs(latent: &mut [Row]) {
    for row in latent {
        for block in row.as_chunks_mut::<32>().0 {
            let q = crate::q8::Block::quant(block);
            *block = q.values.map(|v| f32::from(v) * q.scale);
        }
    }
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn compact_metal_inputs_match_fallback() {
    let mut latent: Batch = (0..33)
        .map(|i| (0..768).map(|j| ((i * 768 + j) as f32).sin()).collect())
        .collect();
    let fallback: Vec<_> = expert_inputs(&latent, true, &mut Stats::default())
        .iter()
        .map(|x| x.to_wire().unwrap())
        .collect();
    expand_compact_inputs(&mut latent);
    for (row, q) in latent.iter().zip(fallback) {
        for (j, &x) in row.iter().enumerate() {
            assert_eq!(
                x.to_bits(),
                (f32::from(q.values[j]) * q.scales[j / 32]).to_bits()
            );
        }
    }
}

fn expert_inputs<'a>(latent: &'a [Row], compact: bool, stats: &mut Stats) -> Vec<mxfp4::Input<'a>> {
    let start = Instant::now();
    let x: Vec<_> = latent
        .iter()
        .map(|v| mxfp4::Input::new(v, compact))
        .collect();
    stats.expert += start.elapsed();
    x
}

#[cfg(test)]
pub(crate) fn routed(
    cache: &mut Cache,
    b: usize,
    ids: &[usize],
    latent: &[Row],
    compact: bool,
    stats: &mut Stats,
    pending: Option<crate::cache::Pending>,
) -> Result<Batch> {
    let cold = pending.as_ref().map_or(0, |p| p.cold);
    evaluate_routes(cache, b, ids, latent, compact, stats, !cold, 0);
    if let Some(reads) = pending {
        drain_routes(cache, b, ids, latent, compact, stats, reads)?;
    }
    Ok((0..ids.len())
        .map(|i| cache.decode.row(i).to_vec())
        .collect())
}

fn drain_routes(
    cache: &mut Cache,
    b: usize,
    ids: &[usize],
    latent: &[Row],
    compact: bool,
    stats: &mut Stats,
    reads: crate::cache::Pending,
) -> Result<()> {
    let cold = reads.cold;
    let mut base = ids.len() - cold.count_ones() as usize;
    cache.finish_each(reads, stats, |cache, id, stats| {
        let mut mask = 0u128;
        for (rank, &key) in ids.iter().enumerate() {
            if key == id {
                mask |= 1 << rank;
            }
        }
        mask &= cold;
        evaluate_routes(cache, b, ids, latent, compact, stats, mask, base);
        base += mask.count_ones() as usize;
    })
}

// The arena lock gives this pass exclusive ownership of the workspace.
// Borrow the weights only for the duration of the synchronous dispatch.
#[allow(clippy::too_many_arguments)]
fn evaluate_routes(
    cache: &mut Cache,
    b: usize,
    ids: &[usize],
    latent: &[Row],
    compact: bool,
    stats: &mut Stats,
    mask: u128,
    base: usize,
) {
    let mut scratch = std::mem::take(&mut cache.decode);
    scratch.run(cache, b, ids, latent, compact, mask, base, stats);
    cache.decode = scratch;
}

pub(crate) struct Graph {
    pub prefix1: Option<Vec<Gdp>>,
    pub overlap: Controller,
    pub cancel: Option<std::sync::Arc<AtomicBool>>,
    pub tile: usize,
    #[cfg(test)]
    pub cancel_after_tile: bool,
    #[cfg(test)]
    pub serial_prep: bool,
    #[cfg(test)]
    pub moe_outputs: Option<Vec<u32>>,
    pub gdp_buffers: GdpScratch,
    pub stats: Stats,
    pub shared: std::sync::Arc<crate::NemoShared>,
    pub s: Shape,
    pub kv: Vec<Kv>,
    pub embeddings: Vec<(u32, Row)>,
    pub remote: Option<crate::mesh_fleet::Remote>,
    pub warm: Option<std::sync::mpsc::Receiver<(usize, crate::cache::Image)>>,
}
// Trunk, draft and teacher forcing revisit the same IDs. Retain at
// most one verify batch of immutable rows per session (96 KiB on Nano).
fn embedding(recent: &mut Vec<(u32, Row)>, root: &Weights, id: u32) -> Result<Row> {
    let row = if let Some(i) = recent.iter().position(|(t, _)| *t == id) {
        recent.remove(i).1
    } else {
        let row = root
            .m
            .get("token_embd")
            .ok_or("missing fleet embedding")?
            .embed(id)?;
        if recent.len() == 8 {
            recent.remove(0);
        }
        row
    };
    recent.push((id, row.clone()));
    Ok(row)
}
pub(crate) enum TrunkMode {
    Decode,
    Prefill,
    PrefillLast,
}

pub(crate) struct TrunkRows {
    pub hidden: Batch,
    pub mtp: Option<Batch>,
}

struct TapRows {
    layers: [usize; 3],
    rows: [Batch; 3],
}

impl TapRows {
    fn capture(&mut self, layer: usize, streams: &Streams, read_weights: &Row) {
        if let Some(slot) = self.layers.iter().position(|&tap| tap == layer) {
            self.rows[slot] = read(streams, read_weights, None).0;
        }
    }
}

impl Graph {
    pub fn trunk(
        &mut self,
        cache: &mut Cache,
        tokens: &[u32],
        gdp: &mut [Gdp],
        journal: &mut Journal,
        base: Option<&[Gdp]>,
        mode: TrunkMode,
    ) -> Result<TrunkRows> {
        let prefilling = !matches!(mode, TrunkMode::Decode);
        self.stats.prefilling = prefilling;
        if !prefilling {
            self.stats.decode_tokens += tokens.len() as u64;
        }
        let start = Instant::now();
        let mut streams = self.embed(tokens)?;
        self.stats.backbone += start.elapsed();
        if !prefilling {
            cache.oracle_begin_step(tokens, &self.shared.plan.blocks, &mut self.stats);
        }
        let tail = matches!(mode, TrunkMode::PrefillLast);
        let mut taps = self.tap_rows();
        self.layers_inner(
            cache,
            0..40,
            &mut streams,
            gdp,
            journal,
            base,
            None,
            tail,
            taps.as_mut(),
        )?;
        self.trunk_rows(&streams, taps)
    }
    pub fn embed(&mut self, tokens: &[u32]) -> Result<Streams> {
        let root = &self.shared.plan.root;
        tokens
            .iter()
            .map(|&t| {
                let e = embedding(&mut self.embeddings, root, t)?;
                Ok([e.clone(), e.clone(), e])
            })
            .collect()
    }
    pub fn layers(
        &mut self,
        cache: &mut Cache,
        range: std::ops::Range<usize>,
        streams: &mut Streams,
        gdp: &mut [Gdp],
        journal: &mut Journal,
        base: Option<&[Gdp]>,
    ) -> Result<()> {
        self.layers_inner(cache, range, streams, gdp, journal, base, None, false, None)
    }

    pub fn sessions(
        &mut self,
        cache: &mut Cache,
        tokens: &[u32],
        scratch: &mut [Gdp],
        bank: &[Gdp],
        peers: &mut [Peer<'_>],
        journal: &mut Journal,
    ) -> Result<TrunkRows> {
        self.stats.prefilling = false;
        let mut streams = self.embed(tokens)?;
        cache.oracle_begin_step(tokens, &self.shared.plan.blocks, &mut self.stats);
        self.stats.rendezvous = self.shared.rendezvous
            && tokens.len() > 1
            && cache.stq.is_none()
            && !self.stats.fast_stq;
        let mut taps = self.tap_rows();
        let result = self.layers_inner(
            cache,
            0..40,
            &mut streams,
            scratch,
            journal,
            Some(bank),
            Some(peers),
            false,
            taps.as_mut(),
        );
        self.stats.rendezvous = false;
        result?;
        self.trunk_rows(&streams, taps)
    }

    #[allow(clippy::too_many_arguments)]
    fn layers_inner(
        &mut self,
        cache: &mut Cache,
        range: std::ops::Range<usize>,
        streams: &mut Streams,
        gdp: &mut [Gdp],
        journal: &mut Journal,
        base: Option<&[Gdp]>,
        mut peers: Option<&mut [Peer<'_>]>,
        tail: bool,
        mut taps: Option<&mut TapRows>,
    ) -> Result<()> {
        let s = self.s;
        let start = Instant::now();
        let prefilling = self.stats.prefilling;
        // Independent sessions account for one row each at commit.
        if peers.is_none() {
            self.stats.tokens += streams.len() as u64;
        }
        // One wide shortcut per layers call, reused by every MoE block.
        let mut shortcut: Vec<Batch> = Vec::new();
        let mut dsa_scratch = dsa::Scratch::default();
        for b in range {
            if let (Some(taps), Some(previous)) = (&mut taps, b.checked_sub(1)) {
                // Streams still hold the previous block's complete residual.
                taps.capture(previous, streams, &self.shared.plan.root.v["hc_head_read"]);
            }
            let (block, w) = &self.shared.plan.blocks[b];
            // A previous verification window is now expired. Reuse its rows
            // once per block, before any tiles append to the new journal.
            if base.is_some() && peers.is_none() {
                let [q, _, _, _, a, beta] = &mut self.gdp_buffers.buffers;
                for d in journal[b].drain(..) {
                    q.recycle(d.raw);
                    a.recycle(d.decay);
                    beta.recycle(d.beta);
                }
            }
            if let Some(rx) = &self.warm {
                for (k, bytes) in rx.try_iter().take(8) {
                    cache.admit_image(k, bytes)?;
                }
            }
            let v = &w.v;
            let compact = self.shared.plan.dense != crate::weights::DenseQuantMode::Bf16;
            let mut stage = DsaStage::default();
            #[cfg(feature = "npu-prefill")]
            let hmx = self.shared.hmx.as_ref().and_then(|rt| {
                prefill_hmx(rt, b, prefilling, block.ffn == Ffn::Moe, streams.len())
            });
            #[cfg(feature = "npu-prefill")]
            let gdp_hvx = self
                .shared
                .hmx
                .as_ref()
                .and_then(|rt| cpu_projection_gdp(rt, b, s, streams.len(), &self.stats));
            #[cfg(feature = "npu-prefill")]
            let accelerated = hmx.is_some();
            #[cfg(not(feature = "npu-prefill"))]
            let accelerated = false;
            // Use the same overlapping expert sweep even for a single HMX tile.
            let fleet_wide = self.remote.is_some() && streams.len() > 8;
            let tiled = prefilling && (streams.len() > self.tile || accelerated || fleet_wide);
            let tile_ffn = |x: &Batch, shared: bool, stats: &mut Stats| -> Result<Batch> {
                #[cfg(feature = "npu-prefill")]
                if let Some(layer) = dense_hmx_layer(hmx, x.len()) {
                    let (up, down) = if shared {
                        ("ffn_up_shexp", "ffn_down_shexp")
                    } else {
                        ("ffn_up", "ffn_down")
                    };
                    let mut h = layer.project_one(up, x, stats)?;
                    activate(&mut h, shared, stats);
                    return layer.project_one(down, &h, stats);
                }
                Ok(ffn(w, x, shared, stats))
            };
            let latent_projection =
                |name: &str, input: &crate::q8::Shared<'_>, _stats: &mut Stats| -> Result<Batch> {
                    #[cfg(feature = "npu-prefill")]
                    if let Some(layer) = dense_hmx_layer(hmx, input.rows.len()) {
                        return layer.project_one(name, input.rows, _stats);
                    }
                    Ok(w.m[name].shared(input))
                };
            let trim = tail && b == 39 && block.ffn == Ffn::Dense;
            let ffn_input = |streams: &[[Row; 3]]| {
                if trim || block.ffn == Ffn::None {
                    return vec![];
                }
                normalized(read(streams, &v["hc_ffn_read"], None).0, &v["ffn_norm"])
            };
            #[cfg(nemo_asm)]
            let fused_read =
                (!prefilling && block.ffn == Ffn::Moe && s.d == crate::NANO.d).then(|| {
                    shortcut_norm(
                        streams,
                        &v["hc_attn_read"],
                        &v["hc_moe_read"],
                        &v["attn_norm"],
                        &v["ffn_pre_exp_norm"],
                    )
                });
            #[cfg(nemo_asm)]
            let fused = fused_read.is_some();
            #[cfg(not(nemo_asm))]
            let fused = false;
            let mut mix =
                |streams: &mut [[Row; 3]], x: Batch, stats: &mut Stats| -> Result<Batch> {
                    let x = if fused {
                        x
                    } else {
                        normalized(x, &v["attn_norm"])
                    };
                    let begin = Instant::now();
                    #[cfg(feature = "npu-prefill")]
                    if let Some(layer) =
                        dense_hmx_layer(hmx, x.len()).filter(|_| block.mixer == Mixer::Gdp)
                    {
                        gdp[b].run_hmx(w, s, &x, &mut self.gdp_buffers, layer, stats)?;
                        stats.gdp += begin.elapsed();
                        write(
                            streams,
                            self.gdp_buffers.raw[..x.len() * s.d].chunks_exact(s.d),
                            &v["hc_attn_mix"],
                            &v["hc_attn_write"],
                        );
                        return Ok(ffn_input(streams));
                    }
                    let y = match block.mixer {
                        Mixer::Gdp => gdp[b].run(
                            w,
                            s,
                            &x,
                            &mut self.gdp_buffers,
                            match (base, peers.as_deref_mut()) {
                                (Some(v), Some(rest)) => {
                                    Scan::Sessions(&v[b], b, rest, journal.get_mut(b))
                                }
                                (Some(v), None) => Scan::Verify(
                                    &v[b],
                                    &mut journal[b],
                                    self.prefix1
                                        .as_mut()
                                        .filter(|_| x.len() > 1)
                                        .map(|p| &mut p[b]),
                                ),
                                _ => Scan::Commit,
                            },
                            #[cfg(feature = "npu-prefill")]
                            gdp_hvx,
                            stats,
                        )?,
                        Mixer::Dsa => {
                            let mut others: Vec<_> = peers
                                .as_deref_mut()
                                .unwrap_or_default()
                                .iter_mut()
                                .map(|p| (&mut p.kv[b], p.rows))
                                .collect();
                            self.kv[b].run_rows(
                                w,
                                s,
                                &x,
                                stats,
                                &mut stage,
                                &mut dsa_scratch,
                                &mut others,
                                #[cfg(feature = "npu-prefill")]
                                dense_hmx_layer(hmx, x.len()),
                            )?
                        }
                    };
                    match block.mixer {
                        Mixer::Gdp => stats.gdp += begin.elapsed(),
                        Mixer::Dsa => stats.dsa += begin.elapsed(),
                    }
                    write(streams, y, &v["hc_attn_mix"], &v["hc_attn_write"]);
                    Ok(ffn_input(streams))
                };
            if trim {
                // GDP is recurrent. Preserve the original mixer tile schedule
                // before dropping any rows. Dense FFN and readout are row-local.
                for chunk in streams.chunks_mut(self.tile) {
                    check_cancel(self.cancel.as_deref())?;
                    let x = read(chunk, &v["hc_attn_read"], None).0;
                    mix(chunk, x, &mut self.stats)?;
                }
                streams.drain(..streams.len() - 1);
                let h = normalized(read(streams, &v["hc_ffn_read"], None).0, &v["ffn_norm"]);
                let start = Instant::now();
                let y = tile_ffn(&h, false, &mut self.stats)?;
                self.stats.dense_ffn_ns += start.elapsed().as_nanos();
                write(streams, y, &v["hc_ffn_mix"], &v["hc_ffn_write"]);
                continue;
            }
            if tiled {
                let cancel = self.cancel.as_deref();
                let tile = self.tile;
                if block.ffn != Ffn::Moe {
                    for chunk in streams.chunks_mut(tile) {
                        check_cancel(cancel)?;
                        let x = read(chunk, &v["hc_attn_read"], None).0;
                        let h = mix(chunk, x, &mut self.stats)?;
                        if block.ffn == Ffn::Dense {
                            let start = Instant::now();
                            let y = tile_ffn(&h, false, &mut self.stats)?;
                            self.stats.dense_ffn_ns += start.elapsed().as_nanos();
                            write(chunk, y, &v["hc_ffn_mix"], &v["hc_ffn_write"]);
                        }
                        #[cfg(test)]
                        if self.cancel_after_tile {
                            cancel.unwrap().store(true, Ordering::Relaxed);
                        }
                    }
                    continue;
                }
                let mut timing = Stats {
                    detail: self.stats.detail,
                    ..Default::default()
                };
                let ahead = std::sync::Mutex::new(Some(crate::route_prefetch::Queue::default()));
                let early = self.remote.is_none() && cache.stq.is_none() && cache.route_prefetch;
                #[cfg(feature = "npu-prefill")]
                let early = early && hmx.is_none();
                let prepare = |r: &Batch,
                               routes: &mut Routes,
                               stats: &mut Stats,
                               cache: &Cache|
                 -> Result<()> {
                    let input = crate::q8::Shared::new(r);
                    let prep = Instant::now();
                    let ((rank, router_ns), (latent, down_ns)) = crate::dispatch::join(
                        || {
                            let start = Instant::now();
                            (
                                route(w, &input, cache, b, false).and_then(|rank| {
                                    if early {
                                        cache.route_ahead(
                                            b,
                                            &w.experts,
                                            &rank.0,
                                            ahead.lock().unwrap().as_mut().unwrap(),
                                        )?;
                                    }
                                    Ok(rank)
                                }),
                                start.elapsed().as_nanos(),
                            )
                        },
                        || {
                            let start = Instant::now();
                            (
                                latent_projection("ffn_latent_down", &input, stats),
                                start.elapsed().as_nanos(),
                            )
                        },
                    );
                    stats.moe_prep_wall_ns += prep.elapsed().as_nanos();
                    let (ids, weights) = rank?;
                    routes.ids.extend(ids);
                    routes.weights.extend(weights);
                    routes.latent.extend(latent?);
                    stats.router_ns += router_ns;
                    stats.latent_proj_ns += down_ns;
                    Ok(())
                };
                // Keep the original read and prep-before-mix schedule as an oracle.
                #[cfg(test)]
                let prepared = if self.serial_prep {
                    let mut routes = Routes::default();
                    for chunk in streams.chunks(tile) {
                        check_cancel(cancel)?;
                        let r = normalized(
                            read(chunk, &v["hc_moe_read"], None).0,
                            &v["ffn_pre_exp_norm"],
                        );
                        prepare(&r, &mut routes, &mut self.stats, cache)?;
                    }
                    Some(routes)
                } else {
                    None
                };
                #[cfg(not(test))]
                let prepared: Option<Routes> = None;
                if prepared.is_none() {
                    if streams.len() > MAX_PREFILL_BATCH {
                        return Err("wide shortcut exceeds prefill batch limit".into());
                    }
                    if shortcut.is_empty() {
                        shortcut = streams
                            .chunks(tile)
                            .map(|chunk| vec![vec![0.; s.d]; chunk.len()])
                            .collect();
                    }
                    // Same channel order and positive-zero accumulator as read().
                    // Only this read must finish before mix overwrites streams.
                    for (chunk, rows) in streams.chunks(tile).zip(&mut shortcut) {
                        check_cancel(cancel)?;
                        let coeff = &v["hc_moe_read"];
                        rows.par_iter_mut().zip(chunk).for_each(|(dst, src)| {
                            dst.fill(0.);
                            for i in 0..3 {
                                for (out, val) in dst.iter_mut().zip(&src[i]) {
                                    *out += coeff[i] * val;
                                }
                            }
                        });
                    }
                }
                // Prep still measures router + down per tile. Body starts at
                // routes-ready, so overlapped mixer time isn't counted twice.
                let mut body = Instant::now();
                let (sum, shared) = crate::dispatch::join(
                    || {
                        let routes = if let Some(routes) = prepared {
                            routes
                        } else {
                            let mut routes = Routes::default();
                            for rows in &mut shortcut {
                                check_cancel(cancel)?;
                                for row in rows.iter_mut() {
                                    norm(row, &v["ffn_pre_exp_norm"], None);
                                }
                                prepare(rows, &mut routes, &mut self.stats, cache)?;
                            }
                            routes
                        };
                        body = Instant::now();
                        if let Some(peer) = self.remote.as_mut().filter(|p| p.has_remote(b)) {
                            let inputs = mxfp4::Input::batch(&routes.latent, compact);
                            peer.wide(b, &routes, &inputs, |owned| {
                                stream_outputs(
                                    w,
                                    b,
                                    cache,
                                    &routes,
                                    &inputs,
                                    &mut self.stats,
                                    cancel,
                                    #[cfg(feature = "npu-prefill")]
                                    hmx,
                                    owned,
                                )
                            })
                        } else {
                            stream_routes(
                                w,
                                b,
                                cache,
                                routes,
                                ahead.lock().unwrap().take().unwrap(),
                                compact,
                                &mut self.stats,
                                cancel,
                                #[cfg(feature = "npu-prefill")]
                                hmx,
                            )
                        }
                    },
                    || -> Result<Batch> {
                        let mut shared = Vec::with_capacity(streams.len());
                        for chunk in streams.chunks_mut(tile) {
                            check_cancel(cancel)?;
                            let x = read(chunk, &v["hc_attn_read"], None).0;
                            let h = mix(chunk, x, &mut timing)?;
                            let start = Instant::now();
                            shared.extend(tile_ffn(&h, true, &mut timing)?);
                            timing.shared_ffn_ns += start.elapsed().as_nanos();
                            #[cfg(test)]
                            if self.cancel_after_tile {
                                cancel.unwrap().store(true, Ordering::Relaxed);
                            }
                        }
                        Ok(shared)
                    },
                );
                self.stats.moe_body_wall_ns += body.elapsed().as_nanos();
                merge_mixer(&mut self.stats, &timing);
                let mut sum = sum?.into_iter();
                let mut shared = shared?.into_iter();
                for chunk in streams.chunks_mut(tile) {
                    check_cancel(cancel)?;
                    let h = normalized(sum.by_ref().take(tile).collect(), &v["ffn_routed_norm"]);
                    let start = Instant::now();
                    let up = latent_projection(
                        "ffn_latent_up",
                        &crate::q8::Shared::new(&h),
                        &mut self.stats,
                    )?;
                    self.stats.latent_proj_ns += start.elapsed().as_nanos();
                    let mut y = shared.by_ref().take(tile).collect();
                    add(&mut y, up);
                    write(chunk, y, &v["hc_ffn_mix"], &v["hc_ffn_write"]);
                }
                #[cfg(test)]
                if let Some(out) = &mut self.moe_outputs {
                    out.extend(streams.iter().flatten().flatten().map(|x| x.to_bits()));
                }
                continue;
            }
            #[cfg(not(nemo_asm))]
            let (x, r) = read(streams, &v["hc_attn_read"], v.get("hc_moe_read"));
            #[cfg(nemo_asm)]
            let (x, r) = fused_read
                .unwrap_or_else(|| read(streams, &v["hc_attn_read"], v.get("hc_moe_read")));
            let (mut x, mut r) = (x, r);
            let mut gated = None;
            if block.ffn == Ffn::Moe && !fused {
                r = normalized(r, &v["ffn_pre_exp_norm"]);
            }
            // Only verify_burst sets verify_union. Gate the independent shortcut
            // before the mixer or any submission and reuse the exact routes.
            if let Some(budget) = self.stats.miss_budget.filter(|_| {
                b == 3
                    && r.len() > 1
                    && self.stats.verify_union.is_some()
                    && self.remote.is_none()
                    && cache.stq.is_none()
                    && !self.stats.fast_stq
            }) {
                let start = Instant::now();
                let (mut ids, mut weights) =
                    route(w, &crate::q8::Shared::new(&r), cache, b, false)?;
                let n = gate_prefix(&ids, budget, |id| cache.resident(b, id), &mut self.stats);
                let dropped = (r.len() - n) as u64;
                self.stats.tokens -= dropped;
                self.stats.decode_tokens -= dropped;
                streams.truncate(n);
                x.truncate(n);
                r.truncate(n);
                ids.truncate(n * 10);
                weights.truncate(n * 10);
                gated = Some((ids, weights));
                self.stats.router_ns += start.elapsed().as_nanos();
            }
            let mixer = |stats: &mut Stats| mix(streams, x, stats);
            let y = match block.ffn {
                Ffn::None => {
                    mixer(&mut self.stats)?;
                    continue;
                }
                Ffn::Dense => {
                    let x = mixer(&mut self.stats)?;
                    let start = Instant::now();
                    let y = ffn(w, &x, false, &mut self.stats);
                    self.stats.dense_ffn_ns += start.elapsed().as_nanos();
                    y
                }
                Ffn::Moe => moe(
                    self.overlap
                        .schedule(&self.shared, r.len(), block.mixer, base.is_some()),
                    w,
                    b,
                    &self.shared.plan.blocks,
                    cache,
                    &mut self.remote,
                    r,
                    gated,
                    compact,
                    &mut self.stats,
                    self.cancel
                        .as_deref()
                        .filter(|_| prefilling || base.is_some()),
                    mixer,
                )?,
            };
            write(streams, y, &v["hc_ffn_mix"], &v["hc_ffn_write"]);
        }
        cache.oracle_sync_stats(&mut self.stats);
        self.stats.backbone += start.elapsed();
        Ok(())
    }
    fn tap_rows(&self) -> Option<TapRows> {
        self.shared.plan.eagle3.as_ref().map(|overlay| TapRows {
            layers: overlay.taps(),
            rows: Default::default(),
        })
    }

    fn trunk_rows(&self, streams: &Streams, taps: Option<TapRows>) -> Result<TrunkRows> {
        let mtp = if let Some(mut taps) = taps {
            taps.capture(39, streams, &self.shared.plan.root.v["hc_head_read"]);
            let graft = self.shared.plan.eagle3.as_ref().unwrap();
            let mut projected = Vec::with_capacity(streams.len());
            // The early taps can still include rows dropped by the verify
            // gate. The final tap determines the surviving prefix.
            let [early, middle, late] = &taps.rows;
            for ((a, b), c) in early.iter().zip(middle).zip(late) {
                let mut row = vec![0.; self.s.d];
                graft.project([a, b, c], &mut row)?;
                projected.push(row);
            }
            Some(projected)
        } else {
            None
        };
        Ok(TrunkRows {
            hidden: self.readout(streams),
            mtp,
        })
    }

    pub fn readout(&self, streams: &Streams) -> Batch {
        let root = &self.shared.plan.root;
        normalized(
            read(streams, &root.v["hc_head_read"], None).0,
            &root.v["output_norm"],
        )
    }
    fn mtp_input<'a>(
        &mut self,
        tokens: &[u32],
        prev: impl IntoIterator<Item = &'a Row>,
        inputs: Option<&[f32]>,
    ) -> Result<Batch> {
        let w = &self.shared.plan.blocks[40].1;
        let v = &w.v;
        let mut input = vec![];
        for (i, (&t, h)) in tokens.iter().zip(prev).enumerate() {
            let mut e = match inputs {
                Some(rows) => rows[i * self.s.d..][..self.s.d].to_vec(),
                None => embedding(&mut self.embeddings, &self.shared.plan.root, t)?,
            };
            norm(&mut e, &v["nextn.enorm"], None);
            let offset = e.len();
            // Trunk callers provide the projected EAGLE-3 row when enabled.
            // Recursive draft steps supply the previous stock MTP output.
            e.extend_from_slice(h);
            norm(&mut e[offset..], &v["nextn.hnorm"], None);
            input.push(e);
        }
        Ok(w.m["nextn.eh_proj"].apply(&input))
    }

    pub fn teacher_rows<'a>(
        &mut self,
        tokens: &[u32],
        prev: impl IntoIterator<Item = &'a Row>,
    ) -> Result<Kv> {
        let x = self.mtp_input(tokens, prev, None)?;
        let w = &self.shared.plan.blocks[40].1;
        let a = normalized(x, &w.v["attn_norm"]);
        let mut packed = Kv::new(self.kv[40].mode);
        packed.append(w, &crate::q8::Shared::new(&a));
        Ok(packed)
    }

    // Teacher forcing needs only the MTP input and its K/V projections.
    pub fn mtp<'a>(
        &mut self,
        cache: &mut Cache,
        tokens: &[u32],
        prev: impl IntoIterator<Item = &'a Row>,
        draft: bool,
    ) -> Result<Batch> {
        self.mtp_with_inputs(cache, tokens, prev, draft, None)
    }

    // Wide stage prefill carries more input rows than the eight-entry draft cache.
    pub fn mtp_with_inputs<'a>(
        &mut self,
        cache: &mut Cache,
        tokens: &[u32],
        prev: impl IntoIterator<Item = &'a Row>,
        draft: bool,
        inputs: Option<&[f32]>,
    ) -> Result<Batch> {
        let mut x = self.mtp_input(tokens, prev, inputs)?;
        let w = &self.shared.plan.blocks[40].1;
        let v = &w.v;
        let kv = &mut self.kv[40];
        if !draft {
            let a = normalized(x, &v["attn_norm"]);
            kv.append(w, &crate::q8::Shared::new(&a));
            return Ok(vec![]);
        }
        let a = normalized(x.clone(), &v["attn_norm"]);
        let r = normalized(x.clone(), &v["ffn_pre_exp_norm"]);
        let s = self.s;
        let y = moe(
            self.overlap
                .schedule(&self.shared, r.len(), Mixer::Dsa, false),
            w,
            40,
            &self.shared.plan.blocks,
            cache,
            &mut self.remote,
            r,
            None,
            self.shared.plan.dense != crate::weights::DenseQuantMode::Bf16,
            &mut self.stats,
            None,
            |stats| {
                let begin = Instant::now();
                add(&mut x, kv.run(w, s, &a, stats, &mut DsaStage::default()));
                stats.dsa += begin.elapsed();
                Ok(normalized(x.clone(), &v["ffn_norm"]))
            },
        )?;
        add(&mut x, y);
        Ok(normalized(x, &v["nextn.shared_head_norm"]))
    }
}

#[cfg(test)]
mod bench {
    use super::*;
    use crate::{cache::Cache, weights::bench_matrix, NANO};
    use std::hint::black_box;

    fn measure<T>(name: &str, mut f: impl FnMut() -> T) {
        for _ in 0..3 {
            black_box(f());
        }
        let mut times = [0.; 15];
        for t in &mut times {
            let begin = Instant::now();
            black_box(f());
            *t = begin.elapsed().as_secs_f64() * 1000.;
        }
        times.sort_by(f64::total_cmp);
        println!("{name} median {:.4} ms", times[7]);
    }
    #[test]
    #[ignore = "native ordered prefill microbenchmarks"]
    fn prefill_kernels() {
        let head: Row = (0..256).map(|i| (i as f32).cos()).collect();
        let selected: Row = (0..2048 * 512)
            .map(|i| f16::from_f32((i as f32).sin()).to_f32())
            .collect();
        let keys = stage_keys(
            &selected
                .iter()
                .copied()
                .map(f16::from_f32)
                .collect::<Vec<_>>(),
            512,
            256,
        );
        measure("DSA 2048 x 256 four lanes", || {
            ordered_scores(black_box(&head), &selected, 512)
        });
        measure("DSA 2048 x 256 sixteen lanes", || {
            let mut scores = ordered_scores_wide(black_box(&head), &keys, 2048);
            for x in &mut scores {
                *x /= 16.;
            }
            scores
        });
        let mut state = vec![0.125; 128 * 64];
        let key = vec![0.02; 128];
        let diff = vec![0.125; 64];
        let mut out = vec![0.; 64];
        measure("GDP separate 128 x 64", || {
            for x in &mut state {
                *x *= 0.95;
            }
            project(&state, &key, black_box(&mut out));
            for _ in 0..3 {
                reflect(&mut state, &key, &diff);
                project(&state, &key, black_box(&mut out));
            }
        });
        state.fill(0.125);
        measure("GDP fused 128 x 64", || {
            decay_project(&mut state, 0.95, &key, black_box(&mut out));
            for _ in 0..3 {
                reflect_project(&mut state, &key, &diff, &key, black_box(&mut out));
            }
        });
    }
    #[test]
    #[ignore = "full Nano dimensions, ~1 GiB working set"]
    fn nano_speed() {
        let head = bench_matrix(262144, 3072);
        let x: Batch = (0..4)
            .map(|i| {
                (0..3072)
                    .map(|j| ((j * 31 + i) % 257) as f32 / 128. - 1.)
                    .collect()
            })
            .collect();
        let one = x[..1].to_vec();
        let mut w = Weights::default();
        for (name, r, c) in [
            ("attn_q", 3072, 3072),
            ("attn_k", 9216, 3072),
            ("attn_v", 4608, 3072),
            ("attn_gate", 1536, 3072),
            ("attn_output", 3072, 1536),
            ("ssm_alpha", 24, 3072),
            ("ssm_beta", 72, 3072),
        ] {
            let mut m = bench_matrix(r, c);
            if name.starts_with("ssm") {
                m = crate::weights::bench_decay(r, c);
            }
            w.m.insert(name.into(), m);
        }
        for (k, n, v) in [
            ("ssm_a", 24, -1.),
            ("ssm_dt.bias", 24, 0.),
            ("ssm_conv1d", 16896 * 4, 0.25),
            ("ssm_norm", 1536, 1.),
        ] {
            w.v.insert(k.into(), vec![v; n]);
        }
        let mut cache = Cache::new(NANO, 10).unwrap();
        let mut seed = 123u32;
        let ids: Vec<_> = (0..10).collect();
        for &id in &ids {
            let bytes: Vec<u8> = (0..3342336)
                .map(|i| {
                    seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                    if (i < 1671168 && i % 17 == 0) || (1671168..1671168 + 98304).contains(&i) {
                        120
                    } else {
                        (seed >> 24) as u8
                    }
                })
                .collect();
            cache.admit_hint(id, &bytes);
        }
        let latent = vec![x[0][..768].to_vec()];
        let grouped: Batch = x.iter().map(|row| row[..768].to_vec()).collect();
        let repeated = ids.repeat(4);
        for n in [1, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            pool.install(|| {
                println!("threads={n}");
                let mut stats = Stats::default();
                measure("10 experts 768x4096x768", || {
                    let rows =
                        routed(&mut cache, 0, &ids, &latent, true, &mut stats, None).unwrap();
                    let mut sum = vec![0.; 768];
                    for row in rows {
                        for (a, v) in sum.iter_mut().zip(row) {
                            *a += v * 0.316
                        }
                    }
                    sum
                });
                println!("zero_pct={:.2}", 100. * stats.zeros as f64 / (18. * 40960.));
                measure("10 shared experts B=4", || {
                    routed(&mut cache, 0, &repeated, &grouped, true, &mut stats, None).unwrap()
                });
                measure("draft head 32K B=1", || head.prefix(&one, 32768));
                measure("lm_head B=1", || head.apply(&one));
                measure("lm_head B=4", || head.apply(&x));
                let mut state = Gdp::default();
                let mut buffers = Default::default();
                measure("GDP B=1", || {
                    state.run(
                        &w,
                        NANO,
                        &one,
                        &mut buffers,
                        Scan::Commit,
                        #[cfg(feature = "npu-prefill")]
                        None,
                        &mut Stats::default(),
                    )
                });
            });
        }
    }
}

#[test]
fn ordered_gdp_matches_every_commit_prefix() {
    use crate::gdp_ref::{self, DK, DV};
    let s = Shape {
        heads: 1,
        ..crate::NANO
    };
    let n = 4 * DK + 3 * DV;
    let mut w = Weights::default();
    let mut seed = 42u32;
    let mut gen = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        seed as i32 as f32 / 2147483648.
    };
    let kernel: Row = (0..4 * n).map(|_| gen()).collect();
    w.v.insert("ssm_conv1d".into(), kernel.clone());
    let deltas: Vec<_> = (0..crate::MAX_VERIFY_ROWS)
        .map(|_| {
            let mut raw: Row = (0..n).map(|_| gen()).collect();
            for row in raw[4 * DK..].chunks_mut(DV) {
                row[..2].copy_from_slice(&[0., -0.])
            }
            Delta {
                raw,
                decay: vec![0.95],
                beta: vec![0.2, 0.7, 0.4],
            }
        })
        .collect();
    let mut state = [[0.; DK]; DV];
    state[1].fill(-0.);
    for x in state[2..].iter_mut().flatten() {
        *x = gen()
    }
    let transpose = |a: &gdp_ref::State| -> Row {
        (0..DK)
            .flat_map(|j| a.iter().map(move |row| row[j]))
            .collect()
    };
    let base = Gdp {
        conv: vec![0.; 3 * n],
        oldest: 0,
        state: transpose(&state),
    };
    let mut conv = base.conv.clone();
    let mut expected = vec![];
    let mut prefixes = vec![];
    for d in &deltas {
        let mut mixed: Row = (0..n)
            .map(|i| {
                let c = &kernel[i * 4..];
                let v =
                    conv[i] * c[0] + conv[n + i] * c[1] + conv[2 * n + i] * c[2] + d.raw[i] * c[3];
                v * sig(v)
            })
            .collect();
        conv.copy_within(n.., 0);
        conv[2 * n..].copy_from_slice(&d.raw);
        for x in mixed[..4 * DK].chunks_mut(DK) {
            let r = (dot(x, x) + 1e-6).sqrt().recip();
            for a in x {
                *a *= r
            }
        }
        let mut out = [0.; DV];
        gdp_ref::step(
            &mut state,
            &gdp_ref::Step {
                query: mixed[..DK].try_into().unwrap(),
                keys: mixed[DK..4 * DK].as_chunks::<DK>().0.try_into().unwrap(),
                values: mixed[4 * DK..].as_chunks::<DV>().0.try_into().unwrap(),
                decay: d.decay[0],
                beta: d.beta[..].try_into().unwrap(),
            },
            &mut out,
        );
        expected.push(out.map(f32::to_bits));
        prefixes.push(Gdp {
            conv: conv.clone(),
            oldest: 0,
            state: transpose(&state),
        });
    }
    for split in 1..crate::MAX_VERIFY_ROWS {
        let mut rotated = base.clone();
        rotated.step_batch(&w, s, &deltas[..split], None);
        let mut scratch = Gdp::default();
        for end in (split + 1..=crate::MAX_VERIFY_ROWS).rev() {
            scratch.step_batch(&w, s, &deltas[split..end], Some(&rotated));
            assert!(scratch == prefixes[end - 1]);
        }
    }
    let mut flat = GdpScratch::default();
    for b in 1..=crate::MAX_VERIFY_ROWS {
        let mut fused = base.clone();
        flat.raw = deltas[..b]
            .iter()
            .flat_map(|d| d.raw.iter().copied())
            .collect();
        fused
            .flat_scan(
                &w,
                s,
                &mut flat,
                &vec![vec![0.95]; b],
                &vec![vec![0.2, 0.7, 0.4]; b],
                #[cfg(feature = "npu-prefill")]
                None,
                &mut Stats::default(),
            )
            .unwrap();
        assert!(fused == prefixes[b - 1]);
        assert!(flat
            .heads
            .iter()
            .map(|x| x.to_bits())
            .eq(expected[..b].iter().flatten().copied()));
        let mut scratch = base.clone();
        let out = scratch.step_batch(&w, s, &deltas[..b], None);
        assert!(scratch == prefixes[b - 1]);
        for (row, reference) in out.iter().zip(&expected) {
            assert!(row
                .iter()
                .map(|x| x.to_bits())
                .eq(reference.iter().copied()))
        }
        for keep in 1..b {
            scratch.step_batch(&w, s, &deltas[..keep], Some(&base));
            assert!(scratch == prefixes[keep - 1]);
        }
    }
}

#[test]
fn ordered_score_lanes_match_scalar_bits() {
    assert!(DsaStage::fits(32768, 512));
    assert!(!DsaStage::fits(32769, 512));
    let head: Row = (0..256).map(|i| (i as f32).cos()).collect();
    let selected: Row = (0..512 * 19).map(|i| (i as f32).sin()).collect();
    let scores = ordered_scores(&head, &selected, 512);
    assert_eq!(scores.len(), 19);
    for (key, score) in selected.as_chunks::<512>().0.iter().zip(scores) {
        assert_eq!(score.to_bits(), (dot(&head, key) / 16.).to_bits());
    }

    let rows: Vec<_> = selected.iter().copied().map(f16::from_f32).collect();
    let keys = stage_keys(&rows, 512, 256);
    let values: Row = rows.iter().map(|v| v.to_f32()).collect();
    let index = stage_keys(&rows, 512, 128);
    let iq = &values[..512];
    let proj = [1., -0.5, 0., 0.25];
    for n in [1, 15, 16, 17, 19] {
        let wide = ordered_scores_wide(&head, &keys, n);
        assert_eq!(wide.len(), n);
        for (score, key) in wide.iter().zip(values.as_chunks::<512>().0) {
            assert_eq!(score.to_bits(), dot(&head, key).to_bits());
        }
        let scalar = ordered_scores(&head, &values[..n * 512], 512);
        assert!(wide
            .iter()
            .zip(scalar)
            .all(|(&a, b)| (a / 16.).to_bits() == b.to_bits()));
        let actual = index_scores(crate::NANO, iq, &proj, &index, n);
        let expected: Row = values
            .as_chunks::<512>()
            .0
            .iter()
            .take(n)
            .map(|key| {
                iq.as_chunks::<128>()
                    .0
                    .iter()
                    .zip(proj)
                    .map(|(h, p)| dot(h, key).max(0.) * (p / 512f32.sqrt()))
                    .sum()
            })
            .collect();
        assert!(actual
            .iter()
            .map(|v| v.to_bits())
            .eq(expected.iter().map(|v| v.to_bits())));
        #[cfg(nemo_graph_asm)]
        {
            let packed: Vec<_> = rows
                .as_chunks::<512>()
                .0
                .iter()
                .take(n)
                .flat_map(|row| row[..128].iter().copied())
                .collect();
            let ranked = neon::rank(iq, &proj, &packed);
            assert!(ranked
                .iter()
                .map(|x| x.to_bits())
                .eq(expected.iter().map(|x| x.to_bits())));
        }
        if n > 8 {
            let rank =
                |v: Row| top_ids(v.into_iter().enumerate().map(|(i, x)| (x, i)).collect(), 8);
            assert_eq!(rank(actual), rank(expected));
            assert_eq!(rank(vec![0.; n]), (0..8).collect::<Vec<_>>());
        }
    }
}

#[test]
fn mixer_channels_match_scalar_bits() {
    fn bits(x: &[f32]) -> Vec<u32> {
        x.iter().map(|v| v.to_bits()).collect()
    }
    let data: Row = (0..4096)
        .map(|i| match i % 31 {
            0 => -0.,
            1 => f32::from_bits(1),
            _ => (i as f32 * 0.317).sin(),
        })
        .collect();
    for n in [1, 15, 16, 17, 64, 128, 256, 259] {
        let mut output = vec![0.; n];
        let mut expected = output.clone();
        for (&weight, row) in data.iter().zip(data.chunks_exact(n)).take(15) {
            add_value(&mut output, weight, row);
            for j in 0..n {
                expected[j] += weight * row[j];
            }
            assert_eq!(bits(&output), bits(&expected));
        }
        let input = [0, 1, 2, 3].map(|i| &data[i * n..][..n]);
        let k = &data[4 * n..8 * n];
        conv_row(input, k, &mut output);
        for i in 0..n {
            let mut v = input[0][i] * k[4 * i];
            for t in 1..4 {
                v += input[t][i] * k[4 * i + t];
            }
            expected[i] = v * sig(v);
        }
        assert_eq!(bits(&output), bits(&expected));
    }
    let mut state = data.clone();
    let mut reference = data.clone();
    let mut out = [0.; 64];
    let key = &data[..64];
    let diff = &data[64..128];
    let next = &data[128..192];
    for reflect in [false, true] {
        if reflect {
            reflect_project(&mut state, key, diff, next, &mut out);
        } else {
            decay_project(&mut state, 0.9371, key, &mut out);
        }
        for j in 0..64 {
            let mut sum = -0f32;
            for i in 0..64 {
                let x = &mut reference[i * 64 + j];
                if reflect {
                    *x += diff[j] * key[i];
                    sum += *x * next[i];
                } else {
                    *x *= 0.9371;
                    sum += *x * key[i];
                }
            }
            assert_eq!(out[j].to_bits(), sum.to_bits());
        }
        assert_eq!(bits(&state), bits(&reference));
    }
}

#[test]
fn decode_index_widens_rounded_keys_after_rewind() {
    let s = crate::NANO;
    let mut kv = Kv::default();
    kv.reserve(s, s.top + 8).unwrap();
    let capacity = kv.index.capacity();
    let mut reference = Vec::new();
    for (keep, add) in [(0, s.top + 1), (s.top + 1, 7), (s.top + 2, 3), (0, 4)] {
        kv.truncate(s, keep);
        reference.truncate(keep * s.idx);
        for i in 0..add * s.idx {
            let v = f16::from_f32(-(i as f32) / add as f32);
            kv.index.push(v);
            reference.push(v.to_f32().to_bits());
        }
        assert_eq!(kv.index.capacity(), capacity);
        assert_eq!(kv.index.len(), reference.len());
        let mut key = vec![0.; s.idx];
        for (half, expected) in kv
            .index
            .chunks_exact(s.idx)
            .zip(reference.chunks_exact(s.idx))
        {
            widen(half, &mut key);
            assert!(key.iter().map(|v| v.to_bits()).eq(expected.iter().copied()));
        }
    }
}

#[cfg(all(test, target_os = "linux"))]
#[test]
#[ignore = "native eight-core dispatch benchmark"]
fn nano_dispatch_bench() {
    use std::hint::black_box;
    fn measure(label: &str, mut run: impl FnMut()) {
        for _ in 0..20 {
            run();
        }
        let mut samples = [0; 1000];
        for ns in &mut samples {
            let start = Instant::now();
            run();
            *ns = start.elapsed().as_nanos();
        }
        samples.sort_unstable();
        eprintln!(
            "{label}: median {} ns, p95 {} ns",
            samples[500], samples[950]
        );
    }
    let cpus = sched::online_allowed_cpus();
    let cpus = &cpus[..8];
    let run = || {
        let mut lanes = [0u32; 8];
        measure("8 tiny tiles", || {
            crate::dispatch::chunks(&mut lanes, 1, 1, |i, x| {
                x[0] = black_box(i as u32);
            })
        });
        let x = vec![vec![0.125; 256]];
        let input = crate::q8::Shared::new(&x);
        let mut bits = Vec::new();
        for q5 in [false, true] {
            let w = vec![0x31; 256 * 8 * if q5 { 22 } else { 18 }];
            let mut buffers = Buffers::default();
            let mut project = || {
                if q5 {
                    crate::q4::project::<true>(&input, &w, 256, &mut buffers)
                } else {
                    crate::q4::project::<false>(&input, &w, 256, &mut buffers)
                }
            };
            measure(if q5 { "Q5" } else { "Q4" }, || {
                black_box(project());
            });
            bits.extend(project().into_iter().flatten().map(f32::to_bits));
        }
        let s = Shape {
            hidden: 256,
            latent: 128,
            ..crate::NANO
        };
        let mut cache = Cache::new(s, 10).unwrap();
        let ids: Vec<_> = (0..10).collect();
        for &id in &ids {
            let mut w = vec![0x11 + id as u8; 34 * s.hidden * s.latent / 32];
            let (up, down) = w.split_at_mut(17 * s.hidden * s.latent / 32);
            for block in up.as_chunks_mut::<17>().0 {
                block[0] = 124;
            }
            down[..s.hidden * s.latent / 32].fill(124);
            cache.admit_hint(id, &w);
        }
        let x = vec![vec![0.25; s.latent]];
        let mut stats = Stats::default();
        measure("10 experts", || {
            evaluate_routes(&mut cache, 0, &ids, &x, true, &mut stats, !0, 0)
        });
        for i in 0..10 {
            bits.extend(cache.decode.row(i).iter().map(|v| v.to_bits()));
        }
        let n = s.heads * (4 * s.dk + 3 * s.dv);
        let mut w = Weights::default();
        w.v.insert("ssm_conv1d".into(), vec![0.1; 4 * n]);
        let mut g = Gdp::default();
        let delta = [Delta {
            raw: vec![0.25; n],
            decay: vec![0.95; s.heads],
            beta: vec![0.3; s.heads * 3],
        }];
        let mut heads = Vec::new();
        measure("GDP 24", || g.decode(&w, s, &delta, None, None, &mut heads));
        bits.extend(heads.into_iter().map(f32::to_bits));
        bits
    };
    let pool = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    };
    eprintln!("Rayon");
    let rayon = pool(8);
    rayon.broadcast(|ctx| sched::pin_current_thread(cpus[ctx.index()]).unwrap());
    let reference = rayon.install(run);
    drop(rayon);
    eprintln!("sched");
    let spin = pool(1);
    spin.install(|| crate::dispatch::start(cpus).unwrap());
    assert_eq!(reference, spin.install(run));
    drop(spin);
    for n in [10, 80, 320] {
        let ids: Vec<_> = (0..n).map(|i| (i * 179 + i * i * 13) % 512).collect();
        let mut order = [0; 320];
        eprintln!("routes={n}");
        measure("unstable", || {
            for (i, x) in order[..n].iter_mut().enumerate() {
                *x = i;
            }
            order[..n].sort_unstable_by_key(|&i| ids[i]);
            black_box(&order);
        });
        measure("scatter", || {
            mxfp4::scatter(&ids, |_| true, &mut order);
            black_box(&order);
        });
    }
}

#[cfg(all(test, feature = "npu-prefill"))]
mod dsa_tests {
    use super::*;
    use crate::{
        hmx::{HmxRuntime, Layer, Slot, TEST_LOCK},
        NANO,
    };

    #[test]
    fn dsa_emu_append() {
        compare(false);
    }

    #[test]
    #[ignore = "full 4096-row scalar emulator sweep, run optimized"]
    fn dsa_emu_full_prefill() {
        compare(true);
    }

    fn compare(full: bool) {
        let name = if full {
            "dsa_emu_full_prefill"
        } else {
            "dsa_emu_append"
        };
        if std::env::var("OXE_NEMO_HMX_DSA").as_deref() != Ok("1") {
            assert!(std::process::Command::new(std::env::current_exe().unwrap())
                .args([name, "--include-ignored", "--nocapture"])
                .env("OXE_NEMO_HMX_DSA", "1")
                .status()
                .unwrap()
                .success());
            return;
        }
        let _guard = TEST_LOCK.lock().unwrap();
        let policy = crate::weights::HmxPolicy::configured();
        let list = &[(0, "attn_q", 64, 64)];
        let slot = Slot::new(HmxRuntime::open(true, policy, list).unwrap(), None, NANO).unwrap();
        let layer = Layer(&slot, 0);
        assert!(layer.for_dsa(NANO, 4097, 1).is_some());
        assert!(layer.for_dsa(NANO, 27000, 1).is_none());
        let resident_only = Slot::new(
            HmxRuntime::open_with_caps(true, policy, list, oxn::CAP_DSA).unwrap(),
            None,
            NANO,
        )
        .unwrap();
        assert!(Layer(&resident_only, 0).for_dsa(NANO, 4096, 1).is_some());
        assert!(Layer(&resident_only, 0).for_dsa(NANO, 4097, 1).is_none());
        let mut kv = Kv::default();
        let mut seed = 42u32;
        let mut sample = || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            ((seed >> 24) as f32 - 128.) / 128.
        };
        let mut stats = Stats::default();
        for n in [64, 512, 1024, 2048, 2064, 4096, 4200] {
            let mut pos = kv.rows.len() / 512;
            if !full {
                pos = n - 1;
            }
            while pos < n {
                let m = (n - pos).min(1024);
                let end = pos + m;
                kv.rows.resize_with(end * 512, || f16::from_f32(sample()));
                kv.index.resize_with(end * 128, || f16::from_f32(sample()));
                let mut matrix = |width| {
                    (0..m)
                        .map(|_| (0..width).map(|_| sample()).collect())
                        .collect::<Batch>()
                };
                let mut q = matrix(4096);
                let iq = matrix(512);
                let proj = matrix(4);
                let mut reference = q.clone();
                kv.wide(
                    NANO,
                    &mut reference,
                    (&iq, &proj),
                    &mut stats,
                    &mut DsaStage::default(),
                    None,
                )
                .unwrap();
                kv.wide(
                    NANO,
                    &mut q,
                    (&iq, &proj),
                    &mut stats,
                    &mut DsaStage::default(),
                    Some(layer),
                )
                .unwrap();
                for (x, y) in q.iter().zip(&reference) {
                    let cos = dot(x, y) / (dot(x, x) * dot(y, y)).sqrt();
                    assert!(cos >= 0.9999, "end={end}, cos={cos}");
                }
                pos = end;
            }
            eprintln!("DSA n={n} passed");
        }
        assert!(!stats.hmx_dsa.is_zero());
        let disabled = Slot::new(
            HmxRuntime::open_with_caps(true, policy, list, 0).unwrap(),
            None,
            NANO,
        )
        .unwrap();
        let elapsed = stats.hmx_dsa;
        for (end, fallback) in [(4096, Layer(&disabled, 0)), (27000, layer)] {
            kv.rows.resize(end * 512, f16::ZERO);
            kv.index.resize(end * 128, f16::ZERO);
            let iq = vec![vec![0.; 512]];
            let proj = vec![vec![0.; 4]];
            let mut q = vec![vec![1.; 4096]];
            let mut reference = q.clone();
            kv.wide(
                NANO,
                &mut reference,
                (&iq, &proj),
                &mut stats,
                &mut DsaStage::default(),
                None,
            )
            .unwrap();
            kv.wide(
                NANO,
                &mut q,
                (&iq, &proj),
                &mut stats,
                &mut DsaStage::default(),
                Some(fallback),
            )
            .unwrap();
            assert_eq!(q, reference);
            assert_eq!(stats.hmx_dsa, elapsed);
        }
    }
}

#[cfg(nemo_asm)]
#[test]
fn shortcut_and_write_match_scalar_bits() {
    let data = |n: usize, j: usize| {
        (0..n)
            .map(|i| match (i + j) % 17 {
                0 => -0.,
                1 => f32::from_bits(1),
                _ => ((71 * i + j) % 29) as f32 / 11. - 1.,
            })
            .collect::<Row>()
    };
    let a = vec![0.3, 0.51, 0.63];
    let r = vec![-0.7, 0.2, 0.45];
    for n in [4, 32, crate::NANO.d] {
        let attn = data(n, 3);
        let routed = data(n, 7);
        let mut streams = vec![
            [data(n, 11), data(n, 13), data(n, 19)],
            [vec![-0.; n], vec![0.; n], vec![f32::from_bits(1); n]],
        ];
        let (x, y) = read(&streams, &a, Some(&r));
        let (u, v) = shortcut_norm(&streams, &a, &r, &attn, &routed);
        let bits = |x: &Batch| x.iter().flatten().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&u), bits(&normalized(x, &attn)));
        assert_eq!(bits(&v), bits(&normalized(y, &routed)));
        let mut expected = streams.clone();
        for (rows, x) in expected.iter_mut().zip(&u) {
            for i in 0..3 {
                for (z, &b) in rows[i].iter_mut().zip(x) {
                    *z = a[i] * *z + r[i] * b;
                }
            }
        }
        write(&mut streams, u, &a, &r);
        let words = |s: &Streams| {
            s.iter()
                .flatten()
                .flatten()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(words(&streams), words(&expected));
    }
}

#[test]
fn attn_prefetch_drains_on_mixer_error() {
    let (shared, s) = crate::engine::mini::attn_prefetch_fixture();
    let mut cache = Cache::new(s, 100).unwrap();
    cache.attn_prefetch = crate::engine::overlap::Mode::On;
    let mut stats = Stats::default();
    let mut control = Controller::default();
    let (b, (block, w)) = shared
        .plan
        .blocks
        .iter()
        .enumerate()
        .find(|(_, (block, _))| block.ffn == Ffn::Moe)
        .unwrap();
    for fail in [true, false] {
        let result = moe(
            control.schedule(&shared, 1, block.mixer, false),
            w,
            b,
            &shared.plan.blocks,
            &mut cache,
            &mut None,
            vec![vec![1.; s.d]],
            None,
            true,
            &mut stats,
            None,
            |_| {
                if fail {
                    Err("[cancelled] mixer".into())
                } else {
                    Ok(vec![vec![1.; s.d]])
                }
            },
        );
        if fail {
            assert_eq!(result.unwrap_err(), "[cancelled] mixer");
        } else {
            result.unwrap();
        }
        // All ten images were admitted before cancellation escaped. Retry
        // must reuse every slot without another submission.
        assert_eq!(stats.attn_prefetch_submitted, 10);
        assert_eq!(stats.decode_misses, 10);
    }
}

#[test]
fn miss_gate_counts_incremental_union() {
    let ids: Vec<_> = (0..10).chain(2..12).chain(5..15).chain(6..16).collect();
    for (budget, keep, saved) in [(0, 1, 5), (1, 2, 4), (3, 4, 0)] {
        let mut stats = Stats::default();
        assert_eq!(gate_prefix(&ids, budget, |id| id == 11, &mut stats), keep);
        assert_eq!(stats.miss_gate_cold_reads_saved, saved);
        assert_eq!(stats.miss_gate_lanes_dropped, 4 - keep as u64);
    }
}

#[test]
fn resident_draft_preserves_rank_and_filters_before_capping() {
    for raw in [false, true] {
        let mut stats = Stats {
            draft_raw: raw,
            ..Default::default()
        };
        let mut ids = vec![8, 4, 1, 0, 3];
        let mut weights = vec![0.8, 0.4, 0.2, 0.1, 0.05];
        resident_draft(&mut ids, &mut weights, 2, |id| id < 4, &mut stats);
        assert_eq!(ids, [1, 0]);
        assert_eq!(stats.mtp_draft_cold_skipped, 2);
        assert_eq!(stats.mtp_draft_resident_hits, 2);
        if raw {
            assert_eq!(weights, [0.2, 0.1]);
        } else {
            assert!((weights.iter().sum::<f32>() - 3.16).abs() < 1e-6);
            assert_eq!(weights[0], 2. * weights[1]);
        }
    }
}

#[test]
fn kv_tq4_attention() {
    let s = crate::NANO;
    let mut seed = 1337u64;
    let mut sample = |n: usize, outlier: f32| {
        let mut out: Vec<f32> = (0..n)
            .map(|i| {
                let mut sum = 0.0f32;
                for _ in 0..12 {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    sum += (seed >> 40) as f32 / (1u64 << 24) as f32;
                }
                let v = sum - 6.0;
                if i % 37 == 0 {
                    v * outlier
                } else {
                    v
                }
            })
            .collect();
        let r = (out.iter().map(|x| x * x).sum::<f32>() / out.len() as f32).sqrt();
        for x in &mut out {
            *x /= r;
        }
        out
    };
    let mut full = Kv::default();
    let mut tq4_kv = Kv::new(crate::KvMode::Tq4);
    let q = vec![sample(s.q * s.att, 1.0)];
    let iq = vec![sample(s.idx * s.ih, 1.0)];
    let proj = vec![vec![1.0; s.ih]];
    for n in [1024usize, 4096] {
        while full.index.len() < n * s.idx {
            for _ in 0..2 {
                let row = sample(s.att, 15.0);
                crate::tq4::pack_vec_words(&mut tq4_kv.rows, &row);
                full.rows.extend(row.into_iter().map(f16::from_f32));
            }
            let idx = sample(s.idx, 10.0);
            crate::tq4::pack_vec_words(&mut tq4_kv.index, &idx);
            full.index.extend(idx.into_iter().map(f16::from_f32));
        }
        let mut out_full = q.clone();
        let mut out_tq4 = q.clone();
        full.decode_attention(s, &mut out_full, &iq, &proj, &mut Stats::default(), &[]);
        tq4_kv.decode_attention(s, &mut out_tq4, &iq, &proj, &mut Stats::default(), &[]);
        let a = &out_full[0];
        let b = &out_tq4[0];
        let cos = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        let full_bytes = 2 * (full.rows.len() + full.index.len());
        let tq4_bytes = 2 * (tq4_kv.rows.len() + tq4_kv.index.len());
        eprintln!(
            "TQ4 DSA n={n}: bytes={full_bytes}/{tq4_bytes} ({:.2}x smaller) cos={cos:.6}",
            full_bytes as f64 / tq4_bytes as f64
        );
        assert_eq!((full_bytes, tq4_bytes), (1280 * n, 340 * n));
        // For n <= top (no sparse index cutoff) cosine matches the 4.25-bit Lloyd-Max
        // i.i.d. ceiling (~0.992). Above top, ~2.6% borderline median flips on pure i.i.d.
        // white noise reduce white-noise cosine to ~0.95 (97.4% top-2048 recall).
        let floor = if n <= s.top { 0.99 } else { 0.94 };
        assert!(cos >= floor, "TQ4 DSA n={n} cos={cos} < {floor}");
    }
}

#[test]
#[ignore = "TQ4 + Quest 4K-128K benchmark on physical snapdragon-x-plus"]
fn kv_tq4_benchmark() {
    let s = crate::NANO;
    let mut seed = 424242u64;
    let mut sample = |n: usize, outlier: f32| {
        let mut out: Vec<f32> = (0..n)
            .map(|i| {
                let mut sum = 0.0f32;
                for _ in 0..12 {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    sum += (seed >> 40) as f32 / (1u64 << 24) as f32;
                }
                let v = sum - 6.0;
                if i % 37 == 0 {
                    v * outlier
                } else {
                    v
                }
            })
            .collect();
        let r = (out.iter().map(|x| x * x).sum::<f32>() / out.len() as f32).sqrt();
        for x in &mut out {
            *x /= r;
        }
        out
    };
    let q_head = sample(s.att, 2.0);
    let mut q_rot = vec![0.0f32; s.att];
    crate::tq4::rotate_query(&q_head, &mut q_rot);
    let att_scale = 1.0 / (s.att as f32).sqrt();
    let n_blocks = s.att / crate::tq4::BLOCK_DIM;
    let masks: [u64; 4] = crate::tq4::sign_masks();
    let tq4_stride = 2 * n_blocks * crate::tq4::BLOCK_BYTES; // 272 B (K+V)
    let tq4_k_off = n_blocks * crate::tq4::BLOCK_BYTES; // 136 B

    let mut f16_kv = Vec::<f16>::new();
    let mut fp8_kv = Vec::<f16>::new();
    let mut tq4_kv = Kv::new(crate::KvMode::Tq4);
    let mut f16_k_f32 = Vec::<f32>::new();
    let mut f16_v_f32 = Vec::<f32>::new();
    let mut built = 0usize;

    for &n in &[4096usize, 16384, 65536, 131072] {
        while built < n {
            // Mix low-norm and high-norm pages to mimic RoPE/sink/bursty LLM KV caches.
            let norm_boost = if (built / 16).is_multiple_of(8) {
                2.5
            } else {
                0.45
            };
            let k: Vec<f32> = sample(s.att, 12.0)
                .into_iter()
                .map(|x| x * norm_boost)
                .collect();
            let v: Vec<f32> = sample(s.att, 12.0)
                .into_iter()
                .map(|x| x * norm_boost)
                .collect();
            f16_kv.extend(k.iter().chain(v.iter()).map(|&x| f16::from_f32(x)));
            pack_head(&mut fp8_kv, &k);
            pack_head(&mut fp8_kv, &v);
            crate::tq4::pack_vec_words(&mut tq4_kv.rows, &k);
            crate::tq4::pack_vec_words(&mut tq4_kv.rows, &v);
            f16_k_f32.extend(k.iter().map(|&x| f16::from_f32(x).to_f32()));
            f16_v_f32.extend(v.iter().map(|&x| f16::from_f32(x).to_f32()));
            built += 1;
        }
        let quest = crate::tq4::QuestIndex::from_tq4_rows(
            crate::tq4::words_as_bytes(&tq4_kv.rows),
            tq4_stride,
            n,
            n_blocks,
        );

        let repeats = if n <= 16384 { 21 } else { 9 };
        fn median_us(repeats: usize, mut f: impl FnMut() -> Vec<f32>) -> (f64, Vec<f32>) {
            let mut times = Vec::with_capacity(repeats);
            let mut last = Vec::new();
            for _ in 0..repeats {
                let t0 = Instant::now();
                last = f();
                times.push(t0.elapsed().as_secs_f64() * 1e6);
            }
            times.sort_by(f64::total_cmp);
            (times[times.len() / 2], last)
        }

        // FP16 reference (single head full attention QK^T + softmax + PV)
        let (f16_us, o_f16) = median_us(repeats, || {
            let mut scores = vec![0.0f32; n];
            let mut kbuf = vec![0.0f32; s.att];
            let mut vbuf = vec![0.0f32; s.att];
            for (i, row) in f16_kv.chunks_exact(2 * s.att).enumerate() {
                widen(&row[..s.att], &mut kbuf);
                scores[i] = dot(&q_head, &kbuf) * att_scale;
            }
            softmax(&mut scores);
            let mut out = vec![0.0f32; s.att];
            for (&p, row) in scores.iter().zip(f16_kv.chunks_exact(2 * s.att)) {
                widen(&row[s.att..], &mut vbuf);
                add_value(&mut out, p, &vbuf);
            }
            out
        });

        // FP8 Q8 baseline
        let fp8_stride = 2 * (s.att / 2 + 2);
        let (fp8_us, o_fp8) = median_us(repeats, || {
            let mut scores = vec![0.0f32; n];
            let mut kbuf = vec![0.0f32; s.att];
            let mut vbuf = vec![0.0f32; s.att];
            for (i, row) in fp8_kv.chunks_exact(fp8_stride).enumerate() {
                unpack_head(&row[..fp8_stride / 2], &mut kbuf);
                scores[i] = dot(&q_head, &kbuf) * att_scale;
            }
            softmax(&mut scores);
            let mut out = vec![0.0f32; s.att];
            for (&p, row) in scores.iter().zip(fp8_kv.chunks_exact(fp8_stride)) {
                unpack_head(&row[fp8_stride / 2..], &mut vbuf);
                add_value(&mut out, p, &vbuf);
            }
            out
        });

        // TQ4 bare-metal ARM64 .S (full scan, zero FWHT on K/V)
        let raw_tq4 = crate::tq4::words_as_bytes(&tq4_kv.rows);
        let (tq4_us, o_tq4) = median_us(repeats, || {
            let mut scores = vec![0.0f32; n];
            crate::tq4::qk_dots(&q_rot, raw_tq4, n, n_blocks, tq4_stride, &mut scores);
            for v in &mut scores {
                *v *= att_scale;
            }
            softmax(&mut scores);
            let mut out = vec![0.0f32; s.att];
            crate::tq4::pv_accum(
                &scores,
                &raw_tq4[tq4_k_off..],
                n,
                n_blocks,
                tq4_stride,
                &masks,
                &mut out,
            );
            out
        });

        // TQ4 + 2-stage Quest page-bounds pruning (margin = 14.0 -> exp(-14) < 8.3e-7 tail)
        let mut kept_p = 0usize;
        let mut total_p = 0usize;
        let (quest_us, o_quest) = median_us(repeats, || {
            let (out, k, tot) = tq4_kv.tq4_quest_head(s, &quest, &q_head, n, 14.0);
            kept_p = k;
            total_p = tot;
            out
        });

        // Also compute raw QK^T SNR/cos for TQ4 vs FP16 reference
        let mut qk_ref = vec![0.0f32; n];
        for (i, k) in f16_k_f32.chunks_exact(s.att).enumerate() {
            qk_ref[i] = dot(&q_head, k) * att_scale;
        }
        let mut qk_tq4 = vec![0.0f32; n];
        crate::tq4::qk_dots(&q_rot, raw_tq4, n, n_blocks, tq4_stride, &mut qk_tq4);
        for v in &mut qk_tq4 {
            *v *= att_scale;
        }
        let qk_sig: f64 = qk_ref.iter().map(|&x| (x as f64) * (x as f64)).sum();
        let qk_err: f64 = qk_ref
            .iter()
            .zip(&qk_tq4)
            .map(|(&a, &b)| ((a - b) as f64).powi(2))
            .sum();
        let qk_snr = 10.0 * (qk_sig / qk_err.max(1e-30)).log10();
        let cos = |a: &[f32], b: &[f32]| dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
        let tq4_bytes = n * tq4_stride;
        let f16_bytes = n * 2 * s.att * 2;
        let fp8_bytes = n * fp8_stride * 2;
        let tq4_gbs = tq4_bytes as f64 / (tq4_us * 1e3);
        let f16_gbs = f16_bytes as f64 / (f16_us * 1e3);
        let fp8_gbs = fp8_bytes as f64 / (fp8_us * 1e3);
        let quest_gbs = tq4_bytes as f64 / (quest_us * 1e3);
        eprintln!(
            "BENCH N={n:6}: f16={f16_us:9.1}us ({f16_gbs:5.2}GB/s, {f16_b}B/t) fp8={fp8_us:9.1}us ({fp8_gbs:5.2}GB/s, {fp8_b}B/t, cos={:.5}) tq4={tq4_us:9.1}us ({tq4_gbs:5.2}GB/s, {tq4_b}B/t, snr={qk_snr:.2}dB, cos={:.5}) quest={quest_us:9.1}us ({quest_gbs:5.2}GB/s, kept={kept_p}/{total_p}, cos={:.5})",
            cos(&o_f16, &o_fp8),
            cos(&o_f16, &o_tq4),
            cos(&o_f16, &o_quest),
            f16_b = 2 * s.att * 2,
            fp8_b = fp8_stride * 2,
            tq4_b = tq4_stride,
        );
        // Parallel 16-head MQA scan (all 16 query heads share the same packed KV).
        let q16: Vec<Vec<f32>> = (0..s.q).map(|_| sample(s.att, 1.0)).collect();
        let (mqa_tq4_us, _) = median_us(repeats, || {
            let out: Vec<Vec<f32>> = q16
                .par_iter()
                .map(|qh| {
                    let mut qr = vec![0.0f32; s.att];
                    crate::tq4::rotate_query(qh, &mut qr);
                    let mut sc = vec![0.0f32; n];
                    crate::tq4::qk_dots(&qr, raw_tq4, n, n_blocks, tq4_stride, &mut sc);
                    for v in &mut sc {
                        *v *= att_scale;
                    }
                    softmax(&mut sc);
                    let mut o = vec![0.0f32; s.att];
                    crate::tq4::pv_accum(
                        &sc,
                        &raw_tq4[tq4_k_off..],
                        n,
                        n_blocks,
                        tq4_stride,
                        &masks,
                        &mut o,
                    );
                    o
                })
                .collect();
            out.into_iter().next().unwrap()
        });
        let (mqa_quest_us, _) = median_us(repeats, || {
            let out: Vec<Vec<f32>> = q16
                .par_iter()
                .map(|qh| tq4_kv.tq4_quest_head(s, &quest, qh, n, 14.0).0)
                .collect();
            out.into_iter().next().unwrap()
        });
        eprintln!(
            "  MQA16 N={n:6} threads={}: tq4={mqa_tq4_us:9.1}us ({:.2}GB/s) quest={mqa_quest_us:9.1}us ({:.2}GB/s)",
            rayon::current_num_threads(),
            tq4_bytes as f64 / (mqa_tq4_us * 1e3),
            tq4_bytes as f64 / (mqa_quest_us * 1e3),
        );
    }
    let _ = f16_v_f32.len();
}

#[test]
fn kv_fp8_attention() {
    compare_kv(1);
}

#[test]
#[ignore = "DSA decode timing, run with RAYON_NUM_THREADS=8"]
fn kv_fp8_benchmark() {
    compare_kv(31);
}

#[cfg(test)]
fn compare_kv(repeats: usize) {
    let s = crate::NANO;
    let mut seed = 999u32;
    let mut sample = |n: usize| {
        (0..n)
            .map(|_| {
                (0..6)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 8) as f32 / 16777216. - 0.5
                    })
                    .sum::<f32>()
            })
            .collect::<Vec<_>>()
    };
    let mut full = Kv::default();
    let mut small = Kv::new(crate::KvMode::Fp8);
    let q = vec![sample(s.q * s.att)];
    let iq = vec![sample(s.idx * s.ih)];
    let proj = vec![vec![1.; s.ih]];
    for n in [4096, 8192, 16384] {
        while full.index.len() < n * s.idx {
            for _ in 0..2 {
                let row = sample(s.att);
                pack_head(&mut small.rows, &row);
                full.rows.extend(row.into_iter().map(f16::from_f32));
            }
            let row = sample(s.idx);
            pack_index(&mut small.index, &row);
            full.index.extend(row.into_iter().map(f16::from_f32));
        }
        let run = |kv: &Kv| {
            let mut times = vec![];
            let mut out = q.clone();
            for _ in 0..repeats {
                out.clone_from(&q);
                let now = Instant::now();
                kv.decode_attention(s, &mut out, &iq, &proj, &mut Stats::default(), &[]);
                times.push(now.elapsed().as_secs_f64() * 1000.);
            }
            times.sort_by(f64::total_cmp);
            (
                out.remove(0),
                times[times.len() / 2],
                2 * (kv.rows.len() + kv.index.len()),
            )
        };
        let (a, t, b) = run(&full);
        let (c, u, d) = run(&small);
        let cos = dot(&a, &c) / (dot(&a, &a) * dot(&c, &c)).sqrt();
        let err = a
            .iter()
            .zip(c)
            .map(|(x, y)| (x - y).abs())
            .fold(0., f32::max);
        eprintln!("{n} bytes/layer={b}/{d} median_ms={t:.4}/{u:.4} speedup={:.3} cos={cos:.7} max_abs={err:.6}",t/u);
        assert_eq!((b, d), (1280 * n, 716 * n));
        assert!(cos > 0.999);
    }
}

#[cfg(feature = "npu-prefill")]
fn cpu_projection_gdp<'a>(
    slot: &'a crate::hmx::Slot,
    b: usize,
    s: Shape,
    rows: usize,
    stats: &Stats,
) -> Option<crate::hmx::Layer<'a>> {
    crate::hmx::Layer(slot, b).for_gdp(s, rows, stats.prefilling)
}

#[cfg(feature = "npu-prefill")]
fn prefill_hmx<'a>(
    slot: &'a crate::hmx::Slot,
    b: usize,
    prefilling: bool,
    is_moe: bool,
    rows: usize,
) -> Option<crate::hmx::Layer<'a>> {
    if !prefilling {
        return None;
    }
    let mxfp4_ok = is_moe
        && slot
            .mxfp4_experts
            .as_ref()
            .is_some_and(|e| rows >= e.mode.min_rows());
    (rows >= crate::hmx::MIN_ROWS || mxfp4_ok).then_some(crate::hmx::Layer(slot, b))
}

#[cfg(feature = "npu-prefill")]
fn dense_hmx_layer<'a>(
    hmx: Option<crate::hmx::Layer<'a>>,
    rows: usize,
) -> Option<crate::hmx::Layer<'a>> {
    hmx.filter(|_| rows >= crate::hmx::MIN_ROWS)
}

#[cfg(all(test, feature = "npu-prefill"))]
mod mxfp4_gate_tests {
    use super::*;
    use crate::{
        hmx::{mxfp4_hmx::Mode, HmxRuntime, Slot, TEST_LOCK},
        NANO,
    };

    #[test]
    fn mxfp4_passes_below_dense_min_rows_while_dense_stays_gated() {
        let _guard = TEST_LOCK.lock().unwrap();
        let policy = crate::weights::HmxPolicy::configured();
        let list = &[(0, "attn_q", 64, 64)];
        let make_slot = |mode: Mode| {
            let rt =
                HmxRuntime::open_with_caps(true, policy, list, oxn::CAP_NEMO_MXFP4_MOE).unwrap();
            Slot::new(rt, None, NANO)
                .unwrap()
                .with_mxfp4(mode, NANO)
                .unwrap()
        };

        let on = make_slot(Mode::On);
        assert!(on.mxfp4_experts.is_some());
        assert!(prefill_hmx(&on, 0, false, true, 64).is_none());
        assert!(prefill_hmx(&on, 0, true, true, 15).is_none());
        for rows in [16, 32, 63] {
            let layer = prefill_hmx(&on, 0, true, true, rows);
            assert!(layer.is_some(), "on mode should pass {rows} rows to MoE");
            assert!(
                dense_hmx_layer(layer, rows).is_none(),
                "dense/W8A8/GDP/DSA must stay gated at MIN_ROWS for {rows} rows"
            );
            assert!(
                prefill_hmx(&on, 0, true, false, rows).is_none(),
                "non-MoE layer must stay gated at MIN_ROWS for {rows} rows"
            );
        }
        let layer64 = prefill_hmx(&on, 0, true, true, 64);
        assert!(dense_hmx_layer(layer64, 64).is_some());
        assert!(prefill_hmx(&on, 0, true, false, 64).is_some());

        let auto = make_slot(Mode::Auto);
        assert!(auto.mxfp4_experts.is_some());
        assert!(prefill_hmx(&auto, 0, true, true, 16).is_none());
        assert!(prefill_hmx(&auto, 0, true, true, 31).is_none());
        for rows in [32, 48, 63] {
            let layer = prefill_hmx(&auto, 0, true, true, rows);
            assert!(layer.is_some(), "auto mode should pass {rows} rows to MoE");
            assert!(
                dense_hmx_layer(layer, rows).is_none(),
                "dense/W8A8/GDP/DSA must stay gated at MIN_ROWS for {rows} rows"
            );
            assert!(
                prefill_hmx(&auto, 0, true, false, rows).is_none(),
                "non-MoE layer must stay gated at MIN_ROWS for {rows} rows"
            );
        }
        assert!(dense_hmx_layer(prefill_hmx(&auto, 0, true, true, 64), 64).is_some());

        let off = make_slot(Mode::Off);
        assert!(off.mxfp4_experts.is_none());
        assert!(prefill_hmx(&off, 0, true, true, 63).is_none());
        assert!(dense_hmx_layer(prefill_hmx(&off, 0, true, true, 64), 64).is_some());
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "metal/dsa_tests.rs"]
mod metal_dsa_tests;

#[cfg(target_os = "macos")]
#[test]
#[ignore = "physical Apple GPU, OXE_NEMO_METAL=experimental"]
fn recurrent_prefix_replay() {
    use mixer_tests::{data, gdp_inputs};
    assert!(crate::metal::experimental());
    let s = crate::NANO;
    let mut w = Weights::default();
    w.v.insert("ssm_conv1d".into(), data(16896 * 4, 13));
    let (raw, a, b) = gdp_inputs(8, s);
    let deltas: Vec<_> = raw
        .as_chunks::<16896>()
        .0
        .iter()
        .zip(a)
        .zip(b)
        .map(|((x, decay), beta)| Delta {
            raw: x.to_vec(),
            decay,
            beta,
        })
        .collect();
    let base = Gdp {
        conv: data(3 * 16896, 31),
        oldest: 2,
        state: data(24 * 8192, 43),
    };
    let mut plain = base.clone();
    let mut scratch = Gdp::default();
    let mut prefix = Gdp::default();
    let mut expected = vec![];
    for (t, d) in deltas.iter().enumerate() {
        expected.extend(plain.step_batch(&w, s, std::slice::from_ref(d), None));
        let mut heads = vec![];
        scratch.decode(
            &w,
            s,
            &deltas[..=t],
            Some((&base, Some(&mut prefix))),
            None,
            &mut heads,
        );
        let mut actual = vec![vec![0.; 24 * 64]; t + 1];
        scatter_heads(&heads, s, &mut actual);
        assert_eq!(actual, expected);
        assert!(scratch == plain);
        let mut replay = prefix.clone();
        if t > 0 {
            replay.step_batch(&w, s, &deltas[1..=t], None);
        }
        assert!(replay == plain);
    }
}
