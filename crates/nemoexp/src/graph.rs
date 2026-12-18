use super::{
    cache::Cache,
    descriptor::{Ffn, Mixer},
    mxfp4,
    weights::{Plan, Weights},
    Batch, Result, Row, Shape,
};
use half::f16;
use rayon::prelude::*;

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
    fn step(&mut self, w: &Weights, s: Shape, delta: &Delta) -> Row {
        let n = delta.raw.len();
        self.conv.resize(3 * n, 0.);
        self.state.resize(s.heads * s.dk * s.dv, 0.);
        let mut mixed = vec![0.; n];
        let kernel = &w.v["ssm_conv1d"];
        for i in 0..n {
            let c = &kernel[4 * i..];
            let v = self.conv[i] * c[0]
                + self.conv[n + i] * c[1]
                + self.conv[2 * n + i] * c[2]
                + delta.raw[i] * c[3];
            mixed[i] = v * sig(v);
        }
        self.conv.copy_within(n.., 0);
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
                    for a in &mut *row {
                        *a *= delta.decay[h]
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
    fn run(&mut self, w: &Weights, s: Shape, x: &Batch, journal: &mut Vec<Delta>) -> Batch {
        let mm = |k: &str| w.m[k].apply(x);
        let mut raw = mm("attn_q");
        for key in ["attn_k", "attn_v"] {
            for (r, v) in raw.iter_mut().zip(mm(key)) {
                r.extend(v)
            }
        }
        let mut y = vec![];
        for (((raw, mut decay), mut beta), gate) in raw
            .into_iter()
            .zip(mm("ssm_alpha"))
            .zip(mm("ssm_beta"))
            .zip(mm("attn_gate"))
        {
            for (i, v) in decay.iter_mut().enumerate() {
                let t = *v + w.v["ssm_dt.bias"][i];
                *v = ((t.max(0.) + (-t.abs()).exp().ln_1p()) * w.v["ssm_a"][i]).exp()
            }
            for v in &mut beta {
                *v = sig(*v)
            }
            let delta = Delta { raw, decay, beta };
            let mut out = self.step(w, s, &delta);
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
pub(crate) fn replay(plan: &Plan, s: Shape, gdp: &mut [Gdp], journal: &Journal, keep: usize) {
    for ((state, (_, w)), deltas) in gdp.iter_mut().zip(&plan.blocks).zip(journal) {
        for delta in deltas.iter().take(keep) {
            state.step(w, s, delta);
        }
    }
}

#[derive(Default)]
pub(crate) struct Kv {
    rows: Vec<f16>,
}
impl Kv {
    pub fn reserve(&mut self, s: Shape, n: usize) -> Result<()> {
        self.rows
            .try_reserve_exact(n * (s.att * 2 + s.idx))
            .map_err(|e| e.to_string())
    }

    pub fn truncate(&mut self, s: Shape, n: usize) {
        self.rows.truncate(n * (2 * s.att + s.idx))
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
            self.rows
                .extend(k.into_iter().chain(v).chain(i).map(f16::from_f32));
        }
    }
    fn run(&mut self, w: &Weights, s: Shape, x: &Batch) -> Batch {
        self.append(w, x);
        let stride = 2 * s.att + s.idx;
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
        let prod = |a: &[f32], b: &[f16]| a.iter().zip(b).map(|(x, y)| x * y.to_f32()).sum::<f32>();
        for (t, row) in q.iter_mut().enumerate() {
            let n = end - x.len() + t + 1;
            let kv = |i: usize| &self.rows[i * stride..][..stride];
            let mut ids: Vec<_> = (0..n).collect();
            if n > s.top {
                let scores: Row = ids
                    .par_iter()
                    .with_min_len(128)
                    .map(|&i| {
                        let key = &kv(i)[2 * s.att..];
                        iq[t]
                            .chunks(s.idx)
                            .zip(&proj[t])
                            .map(|(q, p)| {
                                prod(q, key).max(0.) * (p / ((s.idx * s.ih) as f32).sqrt())
                            })
                            .sum()
                    })
                    .collect();
                ids.select_nth_unstable_by(s.top, |&a, &b| {
                    scores[b].total_cmp(&scores[a]).then(a.cmp(&b))
                });
                ids.truncate(s.top);
                ids.sort_unstable();
            }
            row.par_chunks_mut(s.att).for_each(|head| {
                let mut scores: Row = ids
                    .iter()
                    .map(|&i| prod(head, kv(i)) / (s.att as f32).sqrt())
                    .collect();
                softmax(&mut scores);
                head.fill(0.);
                for (&i, p) in ids.iter().zip(scores) {
                    for (v, y) in head.iter_mut().zip(&kv(i)[s.att..]) {
                        *v += p * y.to_f32()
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
    for a in h.iter_mut().flatten() {
        *a = mxfp4::squared_relu(*a)
    }
    w.m[down].apply(&h)
}
fn moe(
    w: &Weights,
    b: usize,
    cache: &mut Cache,
    remote: &mut Option<crate::mesh_fleet::Remote>,
    r: Batch,
    mixer: impl FnOnce() -> Batch,
) -> Result<Batch> {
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
        let sum = rank.iter().map(|&i| p[i]).sum::<f32>();
        if sum == 0. {
            return Err("zero router mass".into());
        }
        weights.extend(rank.iter().map(|&i| p[i] / sum * 3.16));
        ids.extend(rank);
    }
    let latent = w.m["ffn_latent_down"].apply(&r);
    let (mut shared, outputs) = if let Some(peer) = remote {
        peer.evaluate(b, cache, &ids, &weights, &latent, || ffn(w, &mixer(), true))?
    } else {
        let pending = cache.submit(b, &w.experts, &ids)?;
        let shared = ffn(w, &mixer(), true);
        cache.finish(pending)?;
        let outputs: Batch = ids
            .par_iter()
            .enumerate()
            .map(|(i, &id)| cache.eval(b, id, &latent[i / 10]))
            .collect();
        (shared, outputs)
    };
    let mut sum = vec![vec![0.; latent[0].len()]; r.len()];
    for (i, (y, p)) in outputs.into_iter().zip(weights).enumerate() {
        for (a, v) in sum[i / 10].iter_mut().zip(y) {
            *a += v * p
        }
    }
    add(
        &mut shared,
        w.m["ffn_latent_up"].apply(&normalized(sum, &w.v["ffn_routed_norm"])),
    );
    Ok(shared)
}

pub(crate) struct Graph {
    pub plan: Plan,
    pub s: Shape,
    pub kv: Vec<Kv>,
    pub cache: Cache,
    pub remote: Option<crate::mesh_fleet::Remote>,
    pub warm: Option<std::sync::mpsc::Receiver<(usize, Vec<u8>)>>,
}
impl Graph {
    pub fn trunk(
        &mut self,
        tokens: &[u32],
        gdp: &mut [Gdp],
        journal: &mut Journal,
    ) -> Result<Batch> {
        let mut streams = self.embed(tokens);
        self.layers(0..40, &mut streams, gdp, journal)?;
        Ok(self.readout(&streams))
    }
    pub fn embed(&self, tokens: &[u32]) -> Streams {
        let root = &self.plan.root;
        tokens
            .iter()
            .map(|&t| {
                let e = root.m["token_embd"].embed(t);
                [e.clone(), e.clone(), e]
            })
            .collect()
    }
    pub fn layers(
        &mut self,
        range: std::ops::Range<usize>,
        streams: &mut Streams,
        gdp: &mut [Gdp],
        journal: &mut Journal,
    ) -> Result<()> {
        let s = self.s;
        for b in range {
            let (block, w) = &self.plan.blocks[b];
            if let Some(rx) = &self.warm {
                for (k, bytes) in rx.try_iter().take(8) {
                    self.cache.admit_hint(k, &bytes);
                }
            }
            let v = &w.v;
            let (x, r) = read(streams, &v["hc_attn_read"], v.get("hc_moe_read"));
            let x = normalized(x, &v["attn_norm"]);
            let mut mixer = || {
                let y = match block.mixer {
                    Mixer::Gdp => gdp[b].run(w, s, &x, &mut journal[b]),
                    Mixer::Dsa => self.kv[b].run(w, s, &x),
                };
                write(streams, y, &v["hc_attn_mix"], &v["hc_attn_write"]);
                if block.ffn == Ffn::None {
                    return vec![];
                }
                normalized(read(streams, &v["hc_ffn_read"], None).0, &v["ffn_norm"])
            };
            let y = match block.ffn {
                Ffn::None => {
                    mixer();
                    continue;
                }
                Ffn::Dense => ffn(w, &mixer(), false),
                Ffn::Moe => moe(
                    w,
                    b,
                    &mut self.cache,
                    &mut self.remote,
                    normalized(r, &v["ffn_pre_exp_norm"]),
                    mixer,
                )?,
            };
            write(streams, y, &v["hc_ffn_mix"], &v["hc_ffn_write"]);
        }
        Ok(())
    }
    pub fn readout(&self, streams: &Streams) -> Batch {
        let root = &self.plan.root;
        normalized(
            read(streams, &root.v["hc_head_read"], None).0,
            &root.v["output_norm"],
        )
    }
    // Teacher forcing needs only the MTP input and its K/V projections.
    pub fn mtp(&mut self, tokens: &[u32], prev: &[Row], draft: bool) -> Result<Batch> {
        let w = &self.plan.blocks[40].1;
        let v = &w.v;
        let mut input = vec![];
        for (&t, h) in tokens.iter().zip(prev) {
            let mut e = self.plan.root.m["token_embd"].embed(t);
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
        let y = moe(w, 40, &mut self.cache, &mut self.remote, r, || {
            add(&mut x, kv.run(w, s, &a));
            normalized(x.clone(), &v["ffn_norm"])
        })?;
        add(&mut x, y);
        Ok(normalized(x, &v["nextn.shared_head_norm"]))
    }
}
