use super::{
    cache::Cache,
    descriptor::{Ffn, Mixer},
    mxfp4,
    weights::{Plan, Weights},
    Batch, Result, Row, Shape,
};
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
fn norm(x: &mut [f32], w: &[f32], bias: Option<&Row>) {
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
fn normalized(mut x: Batch, w: &Row) -> Batch {
    for row in &mut x {
        norm(row, w, None)
    }
    x
}
fn add(x: &mut Batch, y: Batch) {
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
fn read(streams: &Streams, a: &Row, r: Option<&Row>) -> (Batch, Batch) {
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
fn write(streams: &mut Streams, x: Batch, m: &Row, w: &Row) {
    for (rows, v) in streams.iter_mut().zip(x) {
        for i in 0..3 {
            for (a, b) in rows[i].iter_mut().zip(&v) {
                *a = m[i] * *a + w[i] * b
            }
        }
    }
}

#[derive(Default, Clone)]
pub(crate) struct Gdp {
    conv: Row,
    state: Row,
}
#[cfg(test)]
impl PartialEq for Gdp {
    fn eq(&self, other: &Self) -> bool {
        let words = |v: &Row| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        words(&self.conv) == words(&other.conv) && words(&self.state) == words(&other.state)
    }
}
pub(crate) struct Delta {
    raw: Row,
    decay: Row,
    beta: Row,
}
impl Gdp {
    fn step(&mut self, w: &Weights, s: Shape, delta: &Delta, base: Option<&Gdp>) -> Row {
        let n = delta.raw.len();
        if base.is_some_and(|g| g.state.is_empty()) {
            self.conv.clear();
            self.state.clear();
        }
        let base = base.filter(|g| !g.state.is_empty());
        self.conv.resize(3 * n, 0.);
        self.state.resize(s.heads * s.dk * s.dv, 0.);
        let mut mixed = vec![0.; n];
        let kernel = &w.v["ssm_conv1d"];
        // First speculative step reads the committed bank directly. Subsequent
        // steps operate in place. Never reverse rounded GDP updates.
        let conv = base.map_or(&self.conv, |g| &g.conv);
        mixed
            .par_iter_mut()
            .with_min_len(512)
            .enumerate()
            .for_each(|(i, dst)| {
                let c = &kernel[4 * i..];
                let v = conv[i] * c[0]
                    + conv[n + i] * c[1]
                    + conv[2 * n + i] * c[2]
                    + delta.raw[i] * c[3];
                *dst = v * sig(v);
            });
        if let Some(g) = base {
            self.conv[..2 * n].copy_from_slice(&g.conv[n..]);
        } else {
            self.conv.copy_within(n.., 0);
        }
        self.conv[2 * n..].copy_from_slice(&delta.raw);
        let (qk, val) = mixed.split_at_mut(4 * s.heads * s.dk);
        for x in qk.chunks_mut(s.dk) {
            let r = (dot(x, x) + 1e-6).sqrt().recip();
            for a in x {
                *a *= r
            }
        }
        let mut out = vec![0.; s.heads * s.dv];
        self.state
            .par_chunks_mut(s.dk * s.dv)
            .zip(out.par_chunks_mut(s.dv))
            .enumerate()
            .for_each(|(h, (state, out))| {
                let q = &qk[h * s.dk..][..s.dk];
                for (i, row) in state.chunks_mut(s.dk).enumerate() {
                    if let Some(g) = base {
                        let start = (h * s.dv + i) * s.dk;
                        for (dst, src) in row.iter_mut().zip(&g.state[start..]) {
                            *dst = *src * delta.decay[h];
                        }
                    } else {
                        for a in &mut *row {
                            *a *= delta.decay[h]
                        }
                    }
                    for t in 0..3 {
                        let j = t * s.heads + h;
                        let key = &qk[(s.heads + j) * s.dk..][..s.dk];
                        let diff = (val[j * s.dv + i] - dot(row, key)) * delta.beta[j];
                        for (a, b) in row.iter_mut().zip(key) {
                            *a += diff * b
                        }
                    }
                    out[i] = dot(row, q) / (s.dk as f32).sqrt();
                }
            });
        out
    }
    fn run(
        &mut self,
        w: &Weights,
        s: Shape,
        x: &Batch,
        journal: &mut Vec<Delta>,
        mut base: Option<&Gdp>,
    ) -> Batch {
        let mm = |k: &str| w.m[k].apply(x);
        let ((mut raw, k), ((v, gate), (alpha, beta))) = rayon::join(
            || rayon::join(|| mm("attn_q"), || mm("attn_k")),
            || {
                rayon::join(
                    || rayon::join(|| mm("attn_v"), || mm("attn_gate")),
                    || (mm("ssm_alpha"), mm("ssm_beta")),
                )
            },
        );
        for values in [k, v] {
            for (r, v) in raw.iter_mut().zip(values) {
                r.extend(v)
            }
        }
        let mut y = vec![];
        for (((raw, mut decay), mut beta), gate) in raw.into_iter().zip(alpha).zip(beta).zip(gate) {
            for (i, v) in decay.iter_mut().enumerate() {
                let t = *v + w.v["ssm_dt.bias"][i];
                *v = ((t.max(0.) + (-t.abs()).exp().ln_1p()) * w.v["ssm_a"][i]).exp()
            }
            for v in &mut beta {
                *v = sig(*v)
            }
            let delta = Delta { raw, decay, beta };
            let mut out = self.step(w, s, &delta, base.take());
            journal.push(delta);
            for (a, g) in out.iter_mut().zip(gate) {
                *a *= g * sig(g)
            }
            for (o, scale) in out.chunks_mut(s.dv).zip(w.v["ssm_norm"].chunks(s.dv)) {
                norm(o, scale, None)
            }
            y.push(out);
        }
        w.m["attn_output"].apply(&y)
    }
}
pub(crate) type Journal = Vec<Vec<Delta>>;
pub(crate) fn replay(
    plan: &Plan,
    s: Shape,
    gdp: &mut [Gdp],
    base: &[Gdp],
    journal: &Journal,
    keep: usize,
) {
    for (((state, (_, w)), deltas), old) in gdp.iter_mut().zip(&plan.blocks).zip(journal).zip(base)
    {
        let mut src = Some(old);
        for delta in deltas.iter().take(keep) {
            state.step(w, s, delta, src.take());
        }
    }
}

#[derive(Default)]
pub(crate) struct Kv {
    rows: Vec<f16>,
    index: Vec<f16>,
}
impl Kv {
    pub fn reserve(&mut self, s: Shape, n: usize) -> Result<()> {
        self.rows
            .try_reserve_exact((n * s.att * 2).saturating_sub(self.rows.len()))
            .map_err(|e| e.to_string())?;
        self.index
            .try_reserve_exact((n * s.idx).saturating_sub(self.index.len()))
            .map_err(|e| e.to_string())
    }

    pub fn truncate(&mut self, s: Shape, n: usize) {
        self.rows.truncate(n * 2 * s.att);
        self.index.truncate(n * s.idx)
    }
    fn append(&mut self, w: &Weights, x: &Batch) {
        let mut idx = w.m["indexer.attn_k"].apply(x);
        for k in &mut idx {
            norm(k, &w.v["indexer.k_norm"], Some(&w.v["indexer.k_norm.bias"]))
        }
        for ((k, v), i) in w.m["attn_k"]
            .apply(x)
            .into_iter()
            .zip(w.m["attn_v"].apply(x))
            .zip(idx)
        {
            self.rows.extend(k.into_iter().chain(v).map(f16::from_f32));
            self.index.extend(i.into_iter().map(f16::from_f32));
        }
    }
    fn run(&mut self, w: &Weights, s: Shape, x: &Batch) -> Batch {
        self.append(w, x);
        let stride = 2 * s.att;
        let end = self.rows.len() / stride;
        let mut q = w.m["attn_q"].apply(x);
        let mut iq = vec![];
        let mut proj = vec![];
        if end > s.top {
            let mut nq = x.clone();
            for a in &mut nq {
                norm(a, &w.v["indexer.q_norm"], Some(&w.v["indexer.q_norm.bias"]))
            }
            iq = w.m["indexer.attn_q_b"].apply(&nq);
            proj = w.m["indexer.proj"].apply(x);
        }
        for (t, row) in q.iter_mut().enumerate() {
            let n = end - x.len() + t + 1;
            let kv = |i: usize| &self.rows[i * stride..][..stride];
            let ids = if n > s.top {
                let mut ranked: Vec<_> = self.index[..n * s.idx]
                    .par_chunks_exact(s.idx)
                    .with_min_len(128)
                    .enumerate()
                    .map_init(
                        || vec![0.; s.idx],
                        |key, (i, src)| {
                            for (a, b) in key.iter_mut().zip(src) {
                                *a = b.to_f32();
                            }
                            let score: f32 = iq[t]
                                .chunks(s.idx)
                                .zip(&proj[t])
                                .map(|(q, p)| {
                                    dot(q, key).max(0.) * (p / ((s.idx * s.ih) as f32).sqrt())
                                })
                                .sum();
                            (score, i)
                        },
                    )
                    .collect();
                ranked
                    .select_nth_unstable_by(s.top, |a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
                let mut ids: Vec<_> = ranked[..s.top].iter().map(|p| p.1).collect();
                ids.sort_unstable();
                ids
            } else {
                (0..n).collect()
            };
            let mut selected = vec![0.; ids.len() * stride];
            selected
                .par_chunks_mut(stride)
                .zip(&ids)
                .for_each(|(dst, &i)| {
                    for (a, b) in dst.iter_mut().zip(kv(i)) {
                        *a = b.to_f32();
                    }
                });
            row.par_chunks_mut(s.att).for_each(|head| {
                let mut scores: Row = selected
                    .chunks_exact(stride)
                    .map(|key| dot(head, key) / (s.att as f32).sqrt())
                    .collect();
                softmax(&mut scores);
                head.fill(0.);
                for (pair, p) in selected.chunks_exact(stride).zip(scores) {
                    for (v, y) in head.iter_mut().zip(&pair[s.att..]) {
                        *v += p * y
                    }
                }
            });
        }
        w.m["attn_output"].apply(&q)
    }
}

fn ffn(w: &Weights, x: &Batch, shared: bool) -> Batch {
    let (up, down) = if shared {
        ("ffn_up_shexp", "ffn_down_shexp")
    } else {
        ("ffn_up", "ffn_down")
    };
    let mut h = w.m[up].apply(x);
    h.par_iter_mut().for_each(|row| {
        row.par_iter_mut()
            .with_min_len(512)
            .for_each(|a| *a = mxfp4::squared_relu(*a))
    });
    w.m[down].apply(&h)
}
#[allow(clippy::too_many_arguments)]
fn moe(
    w: &Weights,
    b: usize,
    cache: &mut Cache,
    remote: &mut Option<crate::mesh_fleet::Remote>,
    r: Batch,
    compact: bool,
    stats: &mut Stats,
    mixer: impl FnOnce(&mut Stats) -> Batch + Send,
) -> Result<Batch> {
    // Block 40 is proposal-only. Teacher forcing ends at KV append.
    // Fleet drafts evaluate every route, including cold local MTP experts.
    let resident_only = b == 40 && remote.is_none();
    if resident_only {
        assert_eq!(r.len(), 1);
    }
    let streaming = remote.as_ref().is_some_and(|peer| peer.streams(b));
    let distributed = remote.is_some() && !streaming;
    let mut route = || -> Result<_> {
        let bias = &w.v["exp_probs_b.bias"];
        let mut ids = vec![];
        let mut weights = vec![];
        for logits in w.m["ffn_gate_inp"].apply(&r) {
            let p: Row = logits.into_iter().map(sig).collect();
            let mut rank: Vec<_> = (0..p.len()).collect();
            let score = |i: usize| p[i] + bias[i];
            if rank.iter().any(|&i| !score(i).is_finite()) {
                return Err("nonfinite router".into());
            }
            rank.select_nth_unstable_by(9, |&i, &j| score(j).total_cmp(&score(i)).then(i.cmp(&j)));
            rank.truncate(10);
            rank.sort_unstable_by(|&i, &j| score(j).total_cmp(&score(i)).then(i.cmp(&j)));
            if resident_only {
                rank.retain(|&id| cache.resident(b, id));
            }
            let sum = rank.iter().map(|&i| p[i]).sum::<f32>();
            if resident_only && sum == 0. {
                continue;
            }
            if sum == 0. {
                return Err("zero router mass".into());
            }
            weights.extend(rank.iter().map(|&i| p[i] / sum * 3.16));
            ids.extend(rank);
        }
        let pending = if resident_only || distributed {
            None
        } else {
            cache.submit(b, &w.experts, &ids, stats)?
        };
        Ok((ids, weights, pending))
    };
    let project = || w.m["ffn_latent_down"].apply(&r);
    let shared_expert = |timing: &mut Stats| ffn(w, &mixer(timing), true);
    let (mut shared, sum) = if let Some(peer) = remote.as_mut().filter(|_| distributed) {
        // Send the latent rows before computing the shared and local experts.
        let (routes, latent) = rayon::join(route, project);
        let (ids, weights, _) = routes?;
        peer.evaluate(b, &ids, &weights, &latent, |first| {
            let shared = shared_expert(stats);
            let rows = if first == 0 {
                vec![]
            } else {
                routed(cache, b, &ids, &latent, compact, stats, 0..first)
            };
            (shared, rows)
        })?
    } else {
        let mut timing = Stats::default();
        let mix = || rayon::join(project, || shared_expert(&mut timing));
        // Launch local fleet reads before entering the mixer.
        let (routes, (latent, shared)) = if streaming {
            (route(), mix())
        } else {
            rayon::join(route, mix)
        };
        stats.gdp += timing.gdp;
        stats.dsa += timing.dsa;
        let (ids, weights, pending) = routes?;
        // With no resident mass the shared expert alone supplies the draft.
        if ids.is_empty() {
            return Ok(shared);
        }
        if let Some(pending) = pending {
            let wait = Instant::now();
            cache.finish(pending)?;
            stats.wait += wait.elapsed();
        }
        let start = Instant::now();
        let outputs = routed(cache, b, &ids, &latent, compact, stats, 0..usize::MAX);
        stats.expert += start.elapsed();
        (shared, weighted_routed_sum(outputs, &weights))
    };
    add(
        &mut shared,
        w.m["ffn_latent_up"].apply(&normalized(sum, &w.v["ffn_routed_norm"])),
    );
    Ok(shared)
}

// Accumulate in router rank order on either peer. Never reduce per core.
pub(crate) fn weighted_routed_sum(outputs: Batch, weights: &[f32]) -> Batch {
    assert_eq!(outputs.len(), weights.len());
    let mut sum = vec![vec![0.; outputs[0].len()]; weights.len().div_ceil(10)];
    for (i, (y, &p)) in outputs.into_iter().zip(weights).enumerate() {
        for (a, v) in sum[i / 10].iter_mut().zip(y) {
            *a += v * p
        }
    }
    sum
}

pub(crate) fn routed(
    cache: &Cache,
    b: usize,
    ids: &[usize],
    latent: &Batch,
    compact: bool,
    stats: &mut Stats,
    owned: std::ops::Range<usize>,
) -> Batch {
    stats.activations += (ids.len() * cache.hidden()) as u64;
    let x: Vec<_> = latent
        .iter()
        .map(|v| mxfp4::Input::new(v, compact))
        .collect();
    let mut order: Vec<_> = (0..ids.len())
        .filter(|&i| owned.contains(&ids[i]))
        .collect();
    order.sort_unstable_by_key(|&i| ids[i]);
    let groups: Vec<_> = order.chunk_by(|&i, &j| ids[i] == ids[j]).collect();
    let results: Vec<_> = groups
        .par_iter()
        .map(|g| {
            let inputs: Vec<_> = g.iter().map(|&i| &x[i / 10]).collect();
            cache.eval(b, ids[g[0]], &inputs)
        })
        .collect();
    let mut outputs = vec![vec![]; ids.len()];
    for (group, (rows, zeros)) in groups.into_iter().zip(results) {
        stats.zeros += zeros as u64;
        for (&i, row) in group.iter().zip(rows) {
            outputs[i] = row
        }
    }
    outputs
}

pub(crate) struct Graph {
    pub stats: Stats,
    pub shared: std::sync::Arc<crate::NemoShared>,
    pub s: Shape,
    pub kv: Vec<Kv>,
    pub embeddings: Vec<(u32, Row)>,
    pub remote: Option<crate::mesh_fleet::Remote>,
    pub warm: Option<std::sync::mpsc::Receiver<(usize, Vec<u8>)>>,
}
// Trunk, draft and teacher forcing revisit the same IDs. Retain at
// most one verify batch of immutable rows per session (96 KiB on Nano).
fn embedding(recent: &mut Vec<(u32, Row)>, root: &Weights, id: u32) -> Result<Row> {
    let row = if let Some(i) = recent.iter().position(|(t, _)| *t == id) {
        recent.remove(i).1
    } else {
        let row = root.m["token_embd"].embed(id)?;
        if recent.len() == 8 {
            recent.remove(0);
        }
        row
    };
    recent.push((id, row.clone()));
    Ok(row)
}
impl Graph {
    pub fn trunk(
        &mut self,
        cache: &mut Cache,
        tokens: &[u32],
        gdp: &mut [Gdp],
        journal: &mut Journal,
        base: Option<&[Gdp]>,
    ) -> Result<Batch> {
        let mut streams = self.embed(tokens)?;
        self.layers(cache, 0..40, &mut streams, gdp, journal, base)?;
        Ok(self.readout(&streams))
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
        let s = self.s;
        let start = Instant::now();
        self.stats.tokens += streams.len() as u64;
        for b in range {
            let (block, w) = &self.shared.plan.blocks[b];
            if let Some(rx) = &self.warm {
                for (k, bytes) in rx.try_iter().take(8) {
                    cache.admit_hint(k, &bytes);
                }
            }
            let v = &w.v;
            let (x, r) = read(streams, &v["hc_attn_read"], v.get("hc_moe_read"));
            let x = normalized(x, &v["attn_norm"]);
            let mut mixer = |stats: &mut Stats| {
                let begin = Instant::now();
                let y = match block.mixer {
                    Mixer::Gdp => gdp[b].run(w, s, &x, &mut journal[b], base.map(|v| &v[b])),
                    Mixer::Dsa => self.kv[b].run(w, s, &x),
                };
                match block.mixer {
                    Mixer::Gdp => stats.gdp += begin.elapsed(),
                    Mixer::Dsa => stats.dsa += begin.elapsed(),
                }
                write(streams, y, &v["hc_attn_mix"], &v["hc_attn_write"]);
                if block.ffn == Ffn::None {
                    return vec![];
                }
                normalized(read(streams, &v["hc_ffn_read"], None).0, &v["ffn_norm"])
            };
            let y = match block.ffn {
                Ffn::None => {
                    mixer(&mut self.stats);
                    continue;
                }
                Ffn::Dense => ffn(w, &mixer(&mut self.stats), false),
                Ffn::Moe => moe(
                    w,
                    b,
                    cache,
                    &mut self.remote,
                    normalized(r, &v["ffn_pre_exp_norm"]),
                    self.shared.plan.compact,
                    &mut self.stats,
                    mixer,
                )?,
            };
            write(streams, y, &v["hc_ffn_mix"], &v["hc_ffn_write"]);
        }
        self.stats.backbone += start.elapsed();
        Ok(())
    }
    pub fn readout(&self, streams: &Streams) -> Batch {
        let root = &self.shared.plan.root;
        normalized(
            read(streams, &root.v["hc_head_read"], None).0,
            &root.v["output_norm"],
        )
    }
    // Teacher forcing needs only the MTP input and its K/V projections.
    pub fn mtp(
        &mut self,
        cache: &mut Cache,
        tokens: &[u32],
        prev: &[Row],
        draft: bool,
    ) -> Result<Batch> {
        let w = &self.shared.plan.blocks[40].1;
        let v = &w.v;
        let mut input = vec![];
        for (&t, h) in tokens.iter().zip(prev) {
            let mut e = embedding(&mut self.embeddings, &self.shared.plan.root, t)?;
            let mut h = h.clone();
            norm(&mut e, &v["nextn.enorm"], None);
            norm(&mut h, &v["nextn.hnorm"], None);
            e.extend(h);
            input.push(e);
        }
        let mut x = w.m["nextn.eh_proj"].apply(&input);
        let a = normalized(x.clone(), &v["attn_norm"]);
        let kv = &mut self.kv[40];
        if !draft {
            kv.append(w, &a);
            return Ok(vec![]);
        }
        let r = normalized(x.clone(), &v["ffn_pre_exp_norm"]);
        let s = self.s;
        let y = moe(
            w,
            40,
            cache,
            &mut self.remote,
            r,
            self.shared.plan.compact,
            &mut self.stats,
            |stats| {
                let begin = Instant::now();
                add(&mut x, kv.run(w, s, &a));
                stats.dsa += begin.elapsed();
                normalized(x.clone(), &v["ffn_norm"])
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
        for n in [1, 8] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(n)
                .build()
                .unwrap();
            pool.install(|| {
                println!("threads={n}");
                let mut stats = Stats::default();
                measure("10 experts 768x4096x768", || {
                    let rows = routed(&cache, 0, &ids, &latent, true, &mut stats, 0..usize::MAX);
                    let mut sum = vec![0.; 768];
                    for row in rows {
                        for (a, v) in sum.iter_mut().zip(row) {
                            *a += v * 0.316
                        }
                    }
                    sum
                });
                println!("zero_pct={:.2}", 100. * stats.zeros as f64 / (18. * 40960.));
                measure("draft head 32K B=1", || head.prefix(&one, 32768));
                measure("lm_head B=1", || head.apply(&one));
                measure("lm_head B=4", || head.apply(&x));
                let mut state = Gdp::default();
                measure("GDP B=1", || state.run(&w, NANO, &one, &mut vec![], None));
            });
        }
    }
}
