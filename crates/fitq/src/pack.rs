// SPDX-License-Identifier: MIT
//! Offline encoder for input-major FITQ 2.0 projections.
mod beam;
use crate::{
    check,
    code::{CodeId, CodeSpec, K0, K1},
    invalid, rco, reference, rotation,
    validate::*,
    Result,
};
pub use beam::fq35;
use serde_json::{json, Value};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Seek, SeekFrom, Write},
    ops::Range,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

#[derive(Clone, Copy)]
struct PathState {
    history: u32,
    cost: f64,
    symbols: [u16; 64],
}

#[inline]
fn coarse(c: CodeSpec, t: usize, x: u32) -> [u8; 4] {
    let a = x.wrapping_mul(K0[t % 4]).to_le_bytes();
    let b = x.wrapping_mul(K1[t % 4]).to_le_bytes();
    std::array::from_fn(|i| {
        (a[i] & 15)
            + (a[i] >> 4)
            + if c.nibbles >= 3 { b[i] & 15 } else { 0 }
            + if c.nibbles == 4 { b[i] >> 4 } else { 0 }
    })
}

#[inline]
fn residual(c: CodeSpec, target: f64, q: u8) -> (f64, u8) {
    let diff = target + c.centre as f64 - (q * c.coarse_scale) as f64;
    let fine = if c.fine == 0 {
        0
    } else {
        (diff / c.delta as f64)
            .round()
            .clamp(0., ((1 << c.fine) - 1) as f64) as u8
    };
    (diff - (fine * c.delta) as f64, fine)
}

// Thousands of transitions per step share at most 61 coarse levels per
// lane. Fit fine bits once per level, preserving f64 comparison and tie order.
struct StepCost([[f64; 64]; 4]);
impl StepCost {
    fn new(c: CodeSpec, target: &[f64], h: &[f64]) -> Self {
        let mut table = [[0.; 64]; 4];
        for i in 0..4 {
            for (q, cost) in table[i][..=15 * c.nibbles].iter_mut().enumerate() {
                let (e, _) = residual(c, target[i], q as u8);
                *cost = e * e * h[i];
            }
        }
        Self(table)
    }
    #[inline]
    fn loss(&self, c: CodeSpec, t: usize, x: u32) -> f64 {
        let q = coarse(c, t, x).map(usize::from);
        self.0[0][q[0]] + self.0[1][q[1]] + self.0[2][q[2]] + self.0[3][q[3]]
    }
}

fn tile(c: CodeSpec, target: &[f64; 256], h: &[f64; 256], width: usize) -> Vec<u8> {
    const MAX_WIDTH: usize = 16;
    let mut beam = [PathState {
        history: 0,
        cost: 0.,
        symbols: [0; 64],
    }; MAX_WIDTH];
    let mask = u32::MAX >> (32 - c.l);
    let costs = |t: usize| StepCost::new(c, &target[t * 4..], &h[t * 4..]);
    for t in 0..64 {
        let table = costs(t);
        let mut next = [PathState {
            cost: f64::INFINITY,
            ..beam[0]
        }; MAX_WIDTH];
        for prev in beam.iter().take(if t == 0 { 1 } else { width }) {
            for s in 0..1u32 << c.b {
                let x = ((prev.history << c.b) | s) & mask;
                let cost = prev.cost + table.loss(c, t, x);
                if cost >= next[width - 1].cost {
                    continue;
                }
                let i = next[..width].partition_point(|p| p.cost <= cost);
                next[i..width].rotate_right(1);
                next[i] = *prev;
                next[i].history = x;
                next[i].symbols[t] = s as u16;
                next[i].cost = cost;
            }
        }
        beam = next;
    }
    // Tail biting changes the initial history. Re-score every survivor and
    // re-fit its fine bits with the actual cyclic history used by the decoder.
    let mut best = (f64::INFINITY, Vec::new());
    // Refine the seam. A single symbol can only affect four consecutive
    // steps, including the wrap from the final step back to step zero.
    let seam: Vec<_> = (61..70).map(|i| costs(i % 64)).collect();
    for mut p in beam.into_iter().take(width) {
        for j in 61..67 {
            let mut best_loss = f64::INFINITY;
            let mut symbol = p.symbols[j % 64];
            let mut history = 0u32;
            for i in j + 61..j + 64 {
                history = (history << c.b) | p.symbols[i % 64] as u32;
            }
            for s in 0..1u32 << c.b {
                let mut x = ((history << c.b) | s) & mask;
                let mut loss = 0.;
                for i in j..j + 4 {
                    let t = i % 64;
                    loss += seam[i - 61].loss(c, t, x);
                    x = ((x << c.b) | p.symbols[(t + 1) % 64] as u32) & mask;
                }
                if loss < best_loss {
                    best_loss = loss;
                    symbol = s as u16;
                }
            }
            p.symbols[j % 64] = symbol;
        }
        p.history = p.symbols[61..]
            .iter()
            .fold(0, |x, &s| (x << c.b) | s as u32);
        let mut words = vec![0u32; c.tile_bytes / 4];
        let mut x = p.history;
        let mut cost = 0.;
        for (t, s) in p.symbols.into_iter().enumerate() {
            x = ((x << c.b) | s as u32) & mask;
            let mut loss = 0.;
            let mut f = [0; 4];
            for (i, q) in coarse(c, t, x).into_iter().enumerate() {
                let (e, fine) = residual(c, target[t * 4 + i], q);
                loss += e * e * h[t * 4 + i];
                f[i] = fine;
            }
            cost += loss;
            for i in 0..c.b {
                let j = t * c.b + i;
                words[j / 32] |= ((s as u32 >> (c.b - 1 - i)) & 1) << (31 - j % 32);
            }
            if c.fine != 0 {
                words[c.b * 2 + t * c.fine / 8] |= u32::from_le_bytes(f) << (t * c.fine % 8);
            }
        }
        if cost < best.0 {
            best = (cost, words.into_iter().flat_map(u32::to_le_bytes).collect());
        }
    }
    best.1
}
pub struct Packed {
    pub code: CodeId,
    pub scales: Vec<f32>,
    pub streams: Vec<u8>,
    pub k: usize,
    pub sqnr: f64,
    pub kl: f64,
}
/// Diagonal is expressed in the rotated input basis.
pub fn encode(w: &[f32], k: usize, id: CodeId, h: Option<&[f32]>) -> Result<Packed> {
    let mut score = Score::default();
    let (scales, streams) = encode_block(w, k, id, h, 4, &mut score)?;
    let (sqnr, kl) = score.quality(w.len());
    Ok(Packed {
        code: id,
        k,
        scales,
        streams,
        sqnr,
        kl,
    })
}

#[derive(Default, Debug, PartialEq)]
struct Score {
    power: f64,
    error: f64,
    kl: f64,
    loss: f64,
}
impl Score {
    fn quality(&self, count: usize) -> (f64, f64) {
        (
            10. * (self.power.max(1e-200) / self.error.max(1e-200)).log10(),
            self.kl / (count / 16) as f64,
        )
    }
}
fn encode_block(
    w: &[f32],
    k: usize,
    id: CodeId,
    h: Option<&[f32]>,
    width: usize,
    score: &mut Score,
) -> Result<(Vec<f32>, Vec<u8>)> {
    check(
        CodeId::RCO.contains(&id)
            && k > 0
            && k.is_multiple_of(128)
            && !w.is_empty()
            && w.len().is_multiple_of(k)
            && (w.len() / k).is_multiple_of(16)
            && k <= 131072
            && w.iter().all(|v| v.is_finite()),
    )?;
    if let Some(d) = h {
        check(
            d.len() == k
                && d.iter().all(|v| v.is_finite() && *v >= 0.)
                && d.iter().any(|v| *v > 0.),
        )?;
    }
    let c = id.spec();
    let n = w.len() / k;
    let mut scales = Vec::with_capacity(n);
    let mut streams = vec![0; w.len() / 256 * c.tile_bytes];

    // Each worker owns a row stripe. Bound rotated scratch to 32 MiB and
    // reduce in source order so promotion does not depend on core count.
    let jobs = std::thread::available_parallelism()
        .map_or(1, |n| n.get())
        .min(16)
        .min((32 << 20) / (k * 16 * 8))
        .min(n / 16);
    let mut store = |r: usize, stripe: Stripe| {
        scales.extend(stripe.scales);
        for (j, tile) in stripe.streams.chunks_exact(c.tile_bytes).enumerate() {
            let off = (j * (n / 16) + r) * c.tile_bytes;
            streams[off..off + c.tile_bytes].copy_from_slice(tile);
        }
        score.power += stripe.power;
        score.error += stripe.error;
        score.kl += stripe.kl;
        score.loss += stripe.loss;
    };
    for (batch, rows) in w.chunks(k * 16 * jobs).enumerate() {
        if jobs == 1 {
            store(batch, encode_stripe(rows, k, id, h, width)?);
            continue;
        }
        std::thread::scope(|scope| -> Result<()> {
            let mut handles = Vec::with_capacity(jobs);
            for row in rows.chunks_exact(k * 16) {
                handles.push(
                    std::thread::Builder::new()
                        .spawn_scoped(scope, move || encode_stripe(row, k, id, h, width))?,
                );
            }
            for (i, handle) in handles.into_iter().enumerate() {
                store(batch * jobs + i, handle.join().map_err(|_| invalid())??);
            }
            Ok(())
        })?;
    }
    Ok((scales, streams))
}

// R_out = H D. The native readout applies D H after scaling each row.
// Process independent aligned groups, so no rotation spans an I/O boundary.
fn rotate_rows(rows: &mut [f32], k: usize, signs: &[u8]) -> Result<()> {
    let mut col = [0.; 128];
    for (block, bits) in rows
        .chunks_exact_mut(k * 128)
        .zip(signs.as_chunks::<16>().0)
    {
        for j in 0..k {
            for (i, x) in col.iter_mut().enumerate() {
                let val = f64::from(block[i * k + j]);
                *x = if bits[i / 8] >> (i % 8) & 1 == 0 {
                    val
                } else {
                    -val
                };
            }
            rotation::hadamard(&mut col, 128)?;
            for (i, x) in col.iter().enumerate() {
                block[i * k + j] = *x as f32;
            }
        }
    }
    Ok(())
}

type ReadRow<'a> = dyn FnMut(usize, &mut [f32]) -> Result<()> + 'a;
struct MatrixSource<'a> {
    n: usize,
    k: usize,
    read: &'a mut ReadRow<'a>,
    h: Option<&'a [f32]>,
    rotate: bool,
    beam_width: usize,
}
impl MatrixSource<'_> {
    // 16 MiB decoded, or a single rotation block at the widest legal K.
    fn stream(
        &mut self,
        id: CodeId,
        mut file: Option<&mut fs::File>,
        max_values: usize,
    ) -> Result<Score> {
        let (n, k) = (self.n, self.k);
        mul(n, k)?;
        let rows = (max_values / k / 128).max(1) * 128;
        let mut buf = vec![0.; rows.min(n) * k];
        let mut score = Score::default();
        let sign_bytes = if self.rotate { n / 8 } else { 0 };
        let mut seed = 17u32;
        let mut put = |offset: usize, bytes: &[u8]| -> Result<()> {
            if let Some(f) = &mut file {
                f.seek(SeekFrom::Start(offset as u64))?;
                f.write_all(bytes)?;
            }
            Ok(())
        };
        for first in (0..n).step_by(rows) {
            let len = rows.min(n - first);
            let block = &mut buf[..len * k];
            for (i, row) in block.chunks_exact_mut(k).enumerate() {
                (self.read)(first + i, row)?;
            }
            if self.rotate {
                let signs: Vec<_> = (0..len / 8)
                    .map(|_| {
                        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                        (seed >> 24) as u8
                    })
                    .collect();
                rotate_rows(block, k, &signs)?;
                put(first / 8, &signs)?;
            }
            let (scales, streams) =
                encode_block(block, k, id, self.h, self.beam_width, &mut score)?;
            let bytes: Vec<_> = scales.into_iter().flat_map(f32::to_le_bytes).collect();
            put(sign_bytes + first * 4, &bytes)?;
            // Scatter consecutive N tiles into the final input-major K planes.
            let tile = id.spec().tile_bytes;
            for (j, plane) in streams.chunks_exact(len / 16 * tile).enumerate() {
                put(
                    sign_bytes + n * 4 + (j * (n / 16) + first / 16) * tile,
                    plane,
                )?;
            }
        }
        check(
            score.loss.is_finite()
                && score.kl.is_finite()
                && score.error.is_finite()
                && score.power.is_finite(),
        )?;
        Ok(score)
    }
}

struct Stripe {
    scales: Vec<f32>,
    streams: Vec<u8>,
    power: f64,
    error: f64,
    kl: f64,
    loss: f64,
}
fn encode_stripe(
    block: &[f32],
    k: usize,
    id: CodeId,
    h: Option<&[f32]>,
    width: usize,
) -> Result<Stripe> {
    let c = id.spec();
    let mut scales = Vec::with_capacity(16);
    let mut streams = Vec::with_capacity(k / 16 * c.tile_bytes);
    let (mut power, mut error, mut kl);

    let mut rotated: Vec<_> = block.iter().map(|&x| x as f64).collect();
    rotation::hadamard(&mut rotated, 128)?;
    for row in rotated.chunks_exact_mut(k) {
        let scale = ((row.iter().map(|x| x * x).sum::<f64>() / k as f64).sqrt() as f32)
            .max(f32::MIN_POSITIVE);
        check(scale.is_finite())?;
        scales.push(scale);
        for x in row {
            *x /= scale as f64 * c.unit as f64;
        }
    }
    // Alternate trellis selection and weighted least squares in physical units.
    // Preserve the original pair if either reconstruction or KL regresses.
    let physical: Vec<_> = rotated
        .iter()
        .enumerate()
        .map(|(i, x)| x * scales[i / k] as f64 * c.unit as f64)
        .collect();
    let mut best = None;
    let mut best_loss = f64::INFINITY;
    let mut best_kl = f64::INFINITY;
    // Score the fitted scales against the same codes before changing the
    // trellis. Re-encoding can lose a good path, especially at the seam.
    let passes = if h.is_some() {
        6
    } else if width > 4 {
        2
    } else {
        1
    };
    for pass in 0..passes {
        let refit = pass % 2 == 1;
        let mut xy = [0.; 16];
        let mut yy = [0.; 16];
        let mut loss = 0.;
        let mut weighted_kl = 0.;
        if !refit {
            streams.clear();
        }
        power = 0.;
        error = 0.;
        kl = 0.;
        for j in (0..k).step_by(16) {
            let target = std::array::from_fn(|i| rotated[i / 16 * k + j + i % 16]);
            if !refit {
                // Restore physical row units before scoring against the diagonal.
                let weights = std::array::from_fn(|i| {
                    (scales[i / 16] as f64).powi(2) * h.map_or(1., |d| d[j + i % 16] as f64)
                });
                streams.extend_from_slice(&tile(c, &target, &weights, width));
            }
            let offset = j / 16 * c.tile_bytes;
            let decoded = reference::decode(id, &streams[offset..][..c.tile_bytes], 256)?;
            // Mean KL across rotated one-hot inputs within each 16-row stripe.
            for col in 0..16 {
                let logits = |reconstructed: bool| {
                    std::array::from_fn::<_, 16, _>(|row| {
                        let i = row * 16 + col;
                        let y = if reconstructed {
                            decoded[i] as f64 - c.centre as f64
                        } else {
                            target[i]
                        };
                        y * scales[row] as f64 * c.unit as f64
                    })
                };
                let divergence = rco::divergence(logits(false), logits(true));
                kl += divergence;
                weighted_kl += divergence * h.map_or(1., |d| d[j + col] as f64);
            }
            for (i, q) in decoded.into_iter().enumerate() {
                let row = i / 16;
                let col = j + i % 16;
                let weight = h.map_or(1., |d| d[col] as f64);
                let x = physical[row * k + col];
                let y = (q as f64 - c.centre as f64) * c.unit as f64;
                xy[row] += weight * x * y;
                yy[row] += weight * y * y;
                loss += weight * (x - scales[row] as f64 * y).powi(2);
                let u = scales[i / 16] as f64 * c.unit as f64;
                power += (target[i] * u).powi(2);
                error += ((target[i] + c.centre as f64 - q as f64) * u).powi(2);
            }
        }
        if loss <= best_loss && weighted_kl <= best_kl {
            best_loss = loss;
            best_kl = weighted_kl;
            best = Some(Stripe {
                scales: scales.clone(),
                streams: streams.clone(),
                power,
                error,
                kl,
                loss: rco::distortion(weighted_kl, loss, 16),
            });
        }
        if refit || pass + 1 == passes {
            continue;
        }
        for r in 0..16 {
            let scale = (xy[r] / yy[r]) as f32;
            if scale.is_finite() && scale >= f32::MIN_POSITIVE {
                scales[r] = scale;
            }
            for col in 0..k {
                rotated[r * k + col] = physical[r * k + col] / (scales[r] as f64 * c.unit as f64);
            }
        }
    }
    best.ok_or_else(invalid)
}
const BASE: usize = 256 << 10;
struct Pending {
    file: fs::File,
    name: String,
    hdr: Value,
    len: usize,
    group: &'static str,
    header_budget: usize,
}
static STAGE_NONCE: AtomicU64 = AtomicU64::new(0);

fn sync_dir(dir: &Path) -> Result<()> {
    fs::File::open(dir)?.sync_all()
}

pub struct Writer<'a> {
    dir: &'a Path,
    stage: PathBuf,
    committed: bool,
    root: Value,
    pending: Option<Pending>,
    gate: Option<f64>,
    plan: crate::rco::Plan,
    output_rotation: bool,
    qwen4_35b: bool,
    fp8_tables: bool,
    beam_width: usize,
    hessian: Option<Hessian>,
}
impl Drop for Writer<'_> {
    fn drop(&mut self) {
        self.pending = None;
        if !self.committed {
            let _ = fs::remove_dir_all(&self.stage);
        }
    }
}
impl Writer<'_> {
    fn flush(&mut self) -> Result<()> {
        use std::io::{Seek, Write};
        let Some(mut p) = self.pending.take() else {
            return Ok(());
        };
        let size = (BASE + p.len).next_multiple_of(16384);
        if size > BASE + p.len {
            p.hdr["__fitq_shard_pad"] =
                json!({"dtype":"U8","shape":[size-BASE-p.len],"data_offsets":[p.len,size-BASE]});
        }
        let mut buf = ((BASE - 8) as u64).to_le_bytes().to_vec();
        buf.extend(canon(&p.hdr).bytes());
        check(buf.len() <= BASE)?;
        buf.resize(BASE, 32);
        p.file.rewind()?;
        p.file.write_all(&buf)?;
        p.file.set_len(size as u64)?;
        p.file.sync_all()?;
        drop(p.file);
        let digest = sha(&map(&self.stage.join(&p.name))?);
        self.root["meta"]["shards"]
            .as_array_mut()
            .unwrap()
            .push(json!({
                "file":p.name,"group":p.group,"bytes":size,"data_offset":BASE,"sha256":digest
            }));
        Ok(())
    }
    fn add(
        &mut self,
        name: &str,
        mut r: Value,
        parts: &[(&str, &str, Vec<usize>, &[u8])],
    ) -> Result<()> {
        use sha2::{Digest, Sha256};
        use std::io::{Seek, SeekFrom, Write};
        check(
            !name.is_empty()
                && name.len() <= 4096
                && !name.starts_with("__fitq_")
                && self.root["tensors"].get(name).is_none(),
        )?;
        // Tensor roles describe the schema. Shard groups describe residency:
        // even the routed projections of the optional head leave with MTP.
        let expert = r["kind"] != "signs"
            && (name.starts_with("experts.")
                || name.contains(".experts.")
                || name.contains(".expert.")
                || name.contains("_exps."));
        if expert {
            r["role"] = json!("expert");
        }
        let group = if name.starts_with("mtp.") || name.starts_with("L40.in.mtp.") {
            "mtp"
        } else if r["role"] == "table" {
            "tables"
        } else if expert {
            "experts"
        } else {
            "core"
        };
        let estimate = parts.len() * (canon(&json!(name)).len() + 400 + parts[0].2.len() * 22);
        if self.pending.as_ref().is_some_and(|p| {
            p.len >= 512 << 20 || p.group != group || p.header_budget + estimate >= BASE - 1024
        }) {
            self.flush()?;
        }
        let idx = self.root["meta"]["shards"].as_array().unwrap().len();
        check(idx < 65536)?;
        if self.pending.is_none() {
            let name = format!("model-{idx:06}.safetensors");
            let mut file = fs::File::create_new(self.stage.join(&name))?;
            file.seek(SeekFrom::Start(BASE as u64))?;
            self.pending = Some(Pending {
                file,
                name,
                hdr: json!({"__metadata__":{"format":"fitq","version":"2.0","tile_order":"input_major","manifest":"fitq_manifest.json"}}),
                len: 0,
                group,
                header_budget: 0,
            });
        }
        let p = self.pending.as_mut().unwrap();
        p.header_budget += estimate;
        r["shard"] = json!(idx);
        let mut digest = Sha256::new();
        for (key, dt, dims, data) in parts {
            check(bytes(dt, dims)? == data.len())?;
            let start = p.len.next_multiple_of(256);
            if start > p.len {
                p.hdr[format!("__fitq_pad_{}", p.len)] =
                    json!({"dtype":"U8","shape":[start-p.len],"data_offsets":[p.len,start]});
                p.file.write_all(&[0; 256][..start - p.len])?;
            }
            p.len = start.checked_add(data.len()).ok_or_else(invalid)?;
            let st = format!("{name}.{key}");
            p.hdr[&st] = json!({"dtype":dt,"shape":dims,"data_offsets":[start,p.len]});
            r["parts"][key] = json!(st);
            digest.update(data);
            p.file.write_all(data)?;
        }
        if self.plan.budget.is_some() {
            let packed = parts
                .iter()
                .try_fold(0usize, |n, p| n.checked_add(p.3.len()))
                .ok_or_else(invalid)?;
            let row = &mut self.root["meta"]["rco"]["tensors"][name];
            row["bytes"] = json!(packed);
            row["output_rotation"] = json!(r["rot_out"] == 128);
        }
        self.root["meta"]["tensor_sha256"][name] = json!(format!("{:x}", digest.finalize()));
        self.root["tensors"][name] = r;
        Ok(())
    }
    /// Sidecars reference all untouched bytes in the immutable source GGUF.
    pub fn sidecar(&mut self, digest: &str, gate: f64) -> Result<()> {
        check(gate.is_finite() && digest.len() == 64)?;
        self.gate = Some(gate);
        self.root["meta"]["source_sha256"] = json!(digest);
        self.root["meta"]["sqnr_gate_db"] = json!(gate);
        self.root["meta"]["quality"] = json!({});
        // A digest record keeps even an all-original overlay a valid v2 folder.
        self.add(
            "fitq_source",
            json!({"kind":"exact","dtype":"U8","shape":[64],"layer":-1,"role":"core"}),
            &[("data", "U8", vec![64], digest.as_bytes())],
        )
    }
    pub fn original(&mut self, name: &str) -> Result<()> {
        check(self.gate.is_some() && name.len() <= 512)?;
        let q = &mut self.root["meta"]["quality"];
        check(q.get(name).is_none() && q.as_object().is_some_and(|m| m.len() < 65536))?;
        q[name] = json!({"source":"gguf","sqnr_db":null,"kl":null});
        Ok(())
    }
    pub fn start_rco(&mut self) {
        self.plan.measuring = true;
    }
    pub fn start_budget(&mut self, budget: rco::Budget) -> Result<()> {
        if budget.mixed() {
            budget.limit(8)?;
            self.output_rotation(true);
        }
        self.plan.budget = Some(budget);
        self.start_rco();
        Ok(())
    }
    pub fn solve_rco(&mut self, budget: rco::Budget) -> Result<()> {
        check(self.plan.measuring && self.plan.budget.map_or(!budget.mixed(), |b| b == budget))?;
        self.plan.solve(budget)?;
        self.root["meta"]["rco"] = json!({"tensors":{}});
        Ok(())
    }
    pub fn tensor(
        &mut self,
        name: &str,
        dt: &str,
        dims: Vec<usize>,
        raw: &[u8],
        h: Option<&[f32]>,
    ) -> Result<()> {
        check(dims.len() <= 64 && !dims.contains(&0) && bytes(dt, &dims)? == raw.len())?;
        let width = if dt == "F32" { 4 } else { 2 };
        self.tensor_inner(name, dt, dims, Some(raw), h, &mut |i, row| {
            let stride = row.len() * width;
            for (x, b) in row.iter_mut().zip(raw[i * stride..].chunks_exact(width)) {
                *x = match dt {
                    "F16" => half::f16::from_le_bytes(b.try_into().unwrap()).to_f32(),
                    "BF16" => half::bf16::from_le_bytes(b.try_into().unwrap()).to_f32(),
                    _ => f32::from_le_bytes(b.try_into().unwrap()),
                };
            }
            Ok(())
        })
    }
    pub fn beam_width(&mut self, width: usize) -> Result<()> {
        if !(1..=16).contains(&width) {
            return Err(std::io::Error::other("beam width must be 1..16"));
        }
        self.beam_width = width;
        Ok(())
    }
    pub fn hessian(&mut self, path: &Path) -> Result<()> {
        self.hessian = Some(Hessian::open(path)?);
        Ok(())
    }
    pub fn output_rotation(&mut self, enabled: bool) {
        self.output_rotation = enabled;
        if enabled {
            self.root["meta"]["output_rotation"] = json!(128);
        }
    }
    /// Decode one GGUF row at a time. Each quality or RCO pass can restart at row zero.
    pub fn tensor_rows(
        &mut self,
        name: &str,
        n: usize,
        k: usize,
        h: Option<&[f32]>,
        mut read: impl FnMut(usize, &mut [f32]) -> Result<()>,
    ) -> Result<()> {
        check(n > 0 && (1..=131072).contains(&k))?;
        self.tensor_inner(name, "F32", vec![n, k], None, h, &mut read)
    }
    fn tensor_inner(
        &mut self,
        name: &str,
        dt: &str,
        dims: Vec<usize>,
        raw: Option<&[u8]>,
        h: Option<&[f32]>,
        read: &mut ReadRow<'_>,
    ) -> Result<()> {
        let size = bytes(dt, &dims)?;
        if self.gate.is_some() {
            self.original(name)?;
        }
        let layer = if name.starts_with("mtp.") || name.starts_with("L40.in.mtp.") {
            40
        } else {
            name.split('.')
                .skip_while(|s| !matches!(*s, "layers" | "blk"))
                .nth(1)
                .and_then(|s| s.parse::<i32>().ok())
                .unwrap_or(-1)
        };
        let resident = self.plan.budget.is_some_and(rco::Budget::routed_only);
        if !resident
            && (self.qwen4_35b || name.contains(".ple.ple_embedding.ngram_embedding.shard_"))
        {
            return Err(std::io::Error::other(
                "Qwen4-35B requires --profile resident-32g-3, resident-32g-3.5 or resident-32g-3.75 for per-layer signs and output rotation",
            ));
        }
        let mixed = self.plan.budget.is_some_and(rco::Budget::mixed);
        let fixed = resident && !rco::routed(name);
        if fixed && self.plan.measuring {
            return Ok(());
        }
        let lower = name.to_ascii_lowercase();
        // FP8 PLE activates the published schema, whose non-expert MTP
        // weights are exact BF16. The BF16 checkpoint accepts packed linears.
        let mtp_linear = resident
            && !self.fp8_tables
            && name.starts_with("mtp.")
            // Turbo staging reads the MTP key projection directly as BF16.
            && name != "mtp.layers.0.self_attn.k_proj.weight"
            && (name == "mtp.fc_embedding.weight"
                || name == "mtp.fc_hidden.weight"
                || name.ends_with("_proj.weight"));
        let keep = [
            "norm",
            "selector_predecessor",
            "selector_successor",
            "conv_base",
            "router",
            "gate_inp",
            "wte",
            "tok_embeddings",
            "token_embd",
            "nextn",
            "shared_expert_gate",
        ]
        .iter()
        .any(|s| lower.contains(s))
            || (lower.contains("embed") && !(mtp_linear && name == "mtp.fc_embedding.weight"))
            || (lower.contains("mtp")
                && !mtp_linear
                && !(resident && name.contains(".mlp.experts.")))
            || (lower.contains("gate.weight") && !(mixed && rco::routed(name)))
            || (mixed
                && [
                    "hyper_connection",
                    ".ple.",
                    ".in_proj_a.",
                    ".in_proj_b.",
                    "model.visual.",
                ]
                .iter()
                .any(|s| name.contains(s)));
        let selected = self.plan.selected.get(name).copied();
        if !self.plan.measuring && self.plan.budget.is_some() {
            check(fixed || selected.is_some())?;
        }
        let mut ladder = vec![(size, 0., None)];
        let head =
            name.contains("lm_head") || name == "output.weight" || name == "drafter.output.weight";
        let temp = self.stage.join(".matrix");
        if let &[n, k] = dims.as_slice() {
            let rotate = self.output_rotation && n.is_multiple_of(128);
            if !keep
                && (!self.plan.measuring || !head || rotate)
                && selected != Some(None)
                && n.is_multiple_of(16)
                && k.is_multiple_of(128)
                && k <= 131072
                && matches!(dt, "F16" | "BF16" | "F32")
            {
                let named = self
                    .hessian
                    .as_mut()
                    .map(|d| d.diagonal(name, k))
                    .transpose()?
                    .flatten();
                let h = named.as_deref().or(h);
                let mut src = MatrixSource {
                    n,
                    k,
                    read,
                    h,
                    rotate,
                    beam_width: self.beam_width,
                };
                if mixed {
                    // Never turn a packable expert into a raw promotion. The
                    // native expert callback requires a projection descriptor.
                    ladder.clear();
                }
                let codes: &[CodeId] = if fixed || (head && rotate && self.gate.is_none()) {
                    &[CodeId::Fq6]
                } else if self.plan.measuring || selected.is_some() {
                    self.plan
                        .budget
                        .and_then(rco::Budget::resident_codes)
                        .unwrap_or_else(|| rco::codes(name))
                } else {
                    &CodeId::PACK
                };
                for &id in codes {
                    if selected.is_some_and(|c| c != Some(id)) {
                        continue;
                    }
                    let length = crate::rco::packed_bytes(n, k, id, rotate)?;
                    let mut file = (!self.plan.measuring)
                        .then(|| fs::File::create_new(&temp))
                        .transpose()?;
                    let score = src.stream(id, file.as_mut(), 1 << 22)?;
                    let (sqnr, kl) = score.quality(mul(n, k)?);
                    drop(file);
                    if self.plan.measuring {
                        ladder.push((length, score.loss, Some(id)));
                        continue;
                    }
                    eprintln!("{name} {} SQNR {:.4} dB", id.name(), sqnr);
                    if let Some(gate) = self.gate {
                        let packed = sqnr >= gate;
                        self.root["meta"]["quality"][name] =
                            json!({"source":if packed{"fq3p5"}else{"gguf"},"sqnr_db":sqnr,"kl":kl});
                        if !packed {
                            fs::remove_file(&temp)?;
                            return Ok(());
                        }
                    } else if selected.is_none() && !fixed && sqnr < 22. {
                        fs::remove_file(&temp)?;
                        continue;
                    }
                    if self.plan.budget.is_some() {
                        self.root["meta"]["rco"]["tensors"][name] = json!({
                            "calibrated":h.is_some(),
                            "kl_sum":score.kl, "sqnr_db":sqnr, "signal":score.power,
                            "squared_error":score.error, "distortion":score.loss
                        });
                    }
                    let signs = if resident && name.starts_with("model.language_model.layers.") {
                        let group = if fixed { "core" } else { "experts" };
                        format!("L{layer}.in.{group}.k{k}")
                    } else if resident && name.starts_with("mtp.") {
                        format!("L40.in.mtp.k{k}")
                    } else if resident && head {
                        format!("head.in.core.k{k}")
                    } else if resident && fixed {
                        format!("fitq_core_signs.{k}")
                    } else {
                        format!("fitq_signs.{k}")
                    };
                    if self.root["tensors"].get(&signs).is_none() {
                        let role = if mixed { "signs" } else { "core" };
                        self.add(
                            &signs,
                            json!({"kind":"signs","n":k,"block":128,"shape":[k],"layer":layer,"role":role}),
                            &[("bits","U32",vec![k/32],&vec![0;k/8])],
                        )?;
                    }
                    let payload = map(&temp)?;
                    check(payload.len() == length)?;
                    let (out, rest) = payload.split_at(if rotate { n / 8 } else { 0 });
                    let (scales, streams) = rest.split_at(n * 4);
                    let mut parts = vec![];
                    if rotate {
                        parts.push(("out_signs", "U32", vec![n / 32], out));
                    }
                    parts.push(("s_row", "F32", vec![n], scales));
                    parts.push((
                        "streams",
                        "U32",
                        vec![k / 16, n / 16, id.spec().tile_bytes / 4],
                        streams,
                    ));
                    self.add(
                        name,
                        json!({
                            "kind":"packed", "code":id.name(), "shape":dims, "layer":layer,
                            "role":if mixed && head {"head"} else {"core"},
                            "effort":self.beam_width.to_string(), "tile_order":"input_major",
                            "rot_in":128, "rot_out":if rotate {128} else {1}, "sign_in":signs
                        }),
                        &parts,
                    )?;
                    drop(payload);
                    return fs::remove_file(&temp);
                }
            }
        }
        if self.gate.is_some() {
            return Ok(());
        }
        if !fixed
            && self
                .plan
                .budget
                .and_then(rco::Budget::resident_codes)
                .is_some()
            && ladder.iter().any(|v| v.2.is_none())
        {
            return Err(std::io::Error::other(format!(
                "unpackable routed projection {name}"
            )));
        }
        if self.plan.measuring {
            let count = dims
                .iter()
                .try_fold(1usize, |a, &b| a.checked_mul(b))
                .ok_or_else(invalid)?;
            return self
                .plan
                .add(name, layer, *dims.last().unwrap_or(&0), count, ladder);
        }
        let spool;
        let data = if let Some(bytes) = raw {
            bytes
        } else {
            let mut file = std::io::BufWriter::new(fs::File::create_new(&temp)?);
            let mut row = vec![0.; dims[1]];
            for i in 0..dims[0] {
                read(i, &mut row)?;
                for x in &row {
                    file.write_all(&x.to_le_bytes())?;
                }
            }
            file.flush()?;
            drop(file);
            spool = map(&temp)?;
            &spool
        };
        self.add(
            name,
            json!({"kind":"exact","dtype":dt,"shape":dims,"layer":layer,"role":if name.contains("ngram_embedding.shard_") {"table"} else if mixed {"native"} else {"core"}}),
            &[("data", dt, dims, data)],
        )?;
        if raw.is_none() {
            fs::remove_file(&temp)?;
        }
        Ok(())
    }
}
const INDEX: &str = "model.safetensors.index.json";
const MAX_TENSORS: usize = 262144;

struct Tensor {
    name: String,
    dtype: String,
    dims: Vec<usize>,
    range: Range<usize>,
}

/// Validate the complete safetensors directory, including any skipped tensors.
/// File offsets are absolute so the payload never needs to be copied.
fn tensors(data: &[u8]) -> Result<Vec<Tensor>> {
    let len = u64::from_le_bytes(*data.first_chunk().ok_or_else(invalid)?);
    check(len <= (16 << 20))?;
    let base = 8 + len as usize;
    let metadata = parse(data.get(8..base).ok_or_else(invalid)?)?;
    let mut records = Vec::new();
    for (name, t) in obj(&metadata)? {
        if name == "__metadata__" {
            continue;
        }
        check(!name.is_empty() && name.len() <= 4096 && records.len() < MAX_TENSORS)?;
        let dtype = string(&t["dtype"])?;
        let dims = shape(&t["shape"])?;
        let offsets = t["data_offsets"].as_array().ok_or_else(invalid)?;
        check(offsets.len() == 2)?;
        let start = base.checked_add(num(&offsets[0])?).ok_or_else(invalid)?;
        let end = base.checked_add(num(&offsets[1])?).ok_or_else(invalid)?;
        check(end <= data.len() && end.checked_sub(start) == Some(bytes(dtype, &dims)?))?;
        records.push(Tensor {
            name: name.clone(),
            dtype: dtype.into(),
            dims,
            range: start..end,
        });
    }
    records.sort_unstable_by_key(|r| r.range.start);
    let mut pos = base;
    for r in &records {
        check(r.range.start == pos)?;
        pos = r.range.end;
    }
    check(pos == data.len() && !records.is_empty())?;
    Ok(records)
}

/// OXH2 is the ASCII magic followed by a safetensors dictionary of F32[K]
/// diagonals in the rotated input basis. Bare safetensors works too. Keep
/// only the offsets resident and materialize one input vector at a time.
struct Hessian {
    data: memmap2::Mmap,
    named: BTreeMap<String, Range<usize>>,
    matched: bool,
}
impl Hessian {
    fn open(path: &Path) -> Result<Self> {
        let data = map(path)?;
        let mut named = BTreeMap::new();
        let prefix = if data.starts_with(b"OXH2") { 4 } else { 0 };
        if prefix != 0
            || path.extension().is_some_and(|x| x == "safetensors")
            || (data.get(8) == Some(&b'{')
                && data
                    .first_chunk()
                    .is_some_and(|&b| u64::from_le_bytes(b) <= (16 << 20)))
        {
            for t in tensors(&data[prefix..])? {
                check(t.dtype == "F32" && t.dims.len() == 1 && t.dims[0] <= 131072)?;
                let range = prefix + t.range.start..prefix + t.range.end;
                let mut positive = false;
                for &bytes in data[range.clone()].as_chunks::<4>().0 {
                    let x = f32::from_le_bytes(bytes);
                    check(x.is_finite() && x >= 0.)?;
                    positive |= x > 0.;
                }
                check(positive)?;
                named.insert(t.name, range);
            }
        } else {
            // Legacy single diagonal for homogeneous widths only.
            check(
                !data.starts_with(b"OXH1")
                    && data.len().is_multiple_of(4)
                    && (4..=131072 * 4).contains(&data.len()),
            )?;
        }
        Ok(Self {
            data,
            named,
            matched: false,
        })
    }

    fn diagonal(&mut self, name: &str, k: usize) -> Result<Option<Vec<f32>>> {
        let range = if self.named.is_empty() {
            0..self.data.len()
        } else if let Some(r) = self.named.get(name) {
            r.clone()
        } else {
            // A fused calibration record can cover all its experts. A more
            // specific post-split record always takes precedence.
            let fused = if let Some((base, tail)) = name.rsplit_once(".mlp.experts.") {
                let proj = match tail.split_once('.').map(|(_, proj)| proj) {
                    Some("gate_proj.weight" | "up_proj.weight") => "gate_up_proj",
                    Some("down_proj.weight") => "down_proj",
                    _ => return Ok(None),
                };
                format!("{base}.mlp.experts.{proj}")
            } else if let Some((base, _)) = name.rsplit_once(".expert.") {
                base.to_owned()
            } else {
                return Ok(None);
            };
            let Some(r) = self
                .named
                .get(&fused)
                .or_else(|| self.named.get(&format!("{fused}.weight")))
            else {
                return Ok(None);
            };
            r.clone()
        };
        if range.len() != mul(k, 4)? {
            return Err(std::io::Error::other(format!(
                "Hessian width mismatch for {name}, expected {k}"
            )));
        }
        self.matched = true;
        Ok(Some(
            self.data[range]
                .as_chunks::<4>()
                .0
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect(),
        ))
    }
}

struct Source {
    path: PathBuf,
    len: usize,
    records: Vec<Tensor>,
}

/// Preflight headers before spending time on the global search. Shards are
/// ordered by basename, tensors by file offset. Only one shard is mapped.
fn sources(model: &Path) -> Result<Vec<Source>> {
    let index = model.file_name().is_some_and(|n| n == INDEX);
    let mut files = BTreeMap::new();
    let mut total_size = None;
    if index {
        let root = parse(&map(model)?)?;
        let weights = obj(&root["weight_map"])?;
        check(!weights.is_empty() && weights.len() <= MAX_TENSORS)?;
        for (name, file) in weights {
            let file = string(file)?;
            filename(file)?;
            check(file.ends_with(".safetensors"))?;
            let path = model.parent().ok_or_else(invalid)?.join(file);
            files
                .entry(path)
                .or_insert_with(BTreeSet::new)
                .insert(name.clone());
            check(files.len() <= 1024)?;
        }
        // HF also writes total_size as an integral JSON float.
        if let Some(v) = root["metadata"].get("total_size") {
            total_size = Some(v.as_f64().ok_or_else(invalid)?);
        }
    } else {
        files.insert(model.to_owned(), Default::default());
    }
    let mut shards = Vec::new();
    let mut total = 0usize;
    let mut names = BTreeSet::new();
    let mut name_bytes = 0usize;
    for (path, expected) in files {
        let data = map(&path)?;
        let records = tensors(&data)?;
        if index {
            check(
                records.len() == expected.len()
                    && records.iter().all(|t| expected.contains(&t.name)),
            )?;
        }
        total = total
            .checked_add(data.len() - records[0].range.start)
            .ok_or_else(invalid)?;
        let mut shard = Source {
            path,
            len: data.len(),
            records: Vec::new(),
        };
        for t in records {
            expand(t, |tensor| {
                // Catch collisions with already split records before either pass.
                name_bytes = name_bytes
                    .checked_add(tensor.name.len())
                    .ok_or_else(invalid)?;
                check(
                    name_bytes <= MAX_HEADER
                        && names.len() < MAX_TENSORS
                        && names.insert(tensor.name.clone()),
                )?;
                shard.records.push(tensor);
                Ok(())
            })?;
        }
        if !shard.records.is_empty() {
            shards.push(shard);
        }
    }
    check(
        !shards.is_empty()
            && total_size.is_none_or(|n| (total as u128) <= 1 << 53 && n == total as f64),
    )?;
    Ok(shards)
}

/// Normalize HF expert ranges once, without touching the matrix data.
fn expand(t: Tensor, mut emit: impl FnMut(Tensor) -> Result<()>) -> Result<()> {
    let name = &t.name;
    if name.starts_with("model.visual.") {
        return Ok(());
    }
    if let Some((base, suffix)) = name.rsplit_once(".mlp.experts.") {
        let projections: &[&str] = match suffix.strip_suffix(".weight").unwrap_or(suffix) {
            "gate_up_proj" => &["gate_proj", "up_proj"],
            "down_proj" => &["down_proj"],
            _ => return emit(t),
        };
        let &[experts, rows, k] = t.dims.as_slice() else {
            return Err(invalid());
        };
        check(
            experts <= 4096
                && rows.is_multiple_of(projections.len())
                && matches!(t.dtype.as_str(), "BF16" | "F16" | "F32"),
        )?;
        let n = rows / projections.len();
        let stride = bytes(&t.dtype, &[n, k])?;
        // HF stores [expert, gate then up, input]. Keep slices borrowed
        // from the current mapping, including for the optional MTP layer.
        let mut start = t.range.start;
        for expert in 0..experts {
            for proj in projections {
                let end = start.checked_add(stride).ok_or_else(invalid)?;
                check(end <= t.range.end)?;
                emit(Tensor {
                    name: format!("{base}.mlp.experts.{expert}.{proj}.weight"),
                    dtype: t.dtype.clone(),
                    dims: vec![n, k],
                    range: start..end,
                })?;
                start = end;
            }
        }
        return check(start == t.range.end);
    }
    emit(t)
}

/// Convert an immutable safetensors file, HF index or folder. Publish the manifest last.
pub fn pack_file(model: &Path, hessian: Option<&Path>, out: &Path) -> Result<()> {
    pack_budget(model, hessian, out, None)
}
pub fn pack_budget(
    model: &Path,
    hessian: Option<&Path>,
    out: &Path,
    budget: Option<crate::rco::Budget>,
) -> Result<()> {
    pack_options(model, hessian, out, budget, false)
}
pub fn pack_options(
    model: &Path,
    hessian: Option<&Path>,
    out: &Path,
    budget: Option<crate::rco::Budget>,
    output_rotation: bool,
) -> Result<()> {
    pack_with_beam(model, hessian, out, budget, output_rotation, 4)
}
pub fn pack_with_beam(
    model: &Path,
    hessian: Option<&Path>,
    out: &Path,
    budget: Option<rco::Budget>,
    output_rotation: bool,
    beam_width: usize,
) -> Result<()> {
    let model = if model.is_dir() {
        let index = model.join(INDEX);
        if index.try_exists()? {
            index
        } else {
            model.join("model.safetensors")
        }
    } else {
        model.to_owned()
    };
    let mut writer = Writer::new(out)?;
    writer.beam_width(beam_width)?;
    writer.output_rotation(output_rotation);
    writer.checkpoint(&model, None)?;
    if let Some(path) = hessian {
        writer.hessian(path)?;
    }
    let shards = sources(&model)?;
    if shards
        .iter()
        .flat_map(|s| &s.records)
        .any(|t| t.name.starts_with("model.language_model.layers."))
    {
        writer.root["meta"]["names"]["experts"] = json!("mlp.experts");
        writer.root["meta"]["names"]["head"] = json!("lm_head.weight");
        writer.root["meta"]["names"]["layers"] = json!("model.language_model.layers");
        writer.root["meta"]["names"]["embedding"] = json!("model.language_model.embed_tokens");
    }
    writer.fp8_tables = shards
        .iter()
        .flat_map(|s| &s.records)
        .any(|t| t.dtype == "F8_E4M3" && t.name.contains("ngram_embedding.shard_"));
    if let Some(b) = budget {
        writer.start_budget(b)?;
    }
    for pass in 0..=usize::from(budget.is_some()) {
        for shard in &shards {
            let data = map(&shard.path)?;
            check(data.len() == shard.len)?;
            for t in &shard.records {
                writer.tensor(
                    &t.name,
                    &t.dtype,
                    t.dims.clone(),
                    &data[t.range.clone()],
                    None,
                )?;
            }
        }
        if let Some(b) = budget.filter(|_| pass == 0) {
            writer.solve_rco(b)?;
        }
    }
    writer.finish()
}
impl<'a> Writer<'a> {
    pub fn new(out: &'a Path) -> Result<Self> {
        if out.try_exists()? {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "FITQ output directory already exists",
            ));
        }
        let parent = out
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let stem = out
            .file_name()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("fitq");
        let pid = std::process::id();
        let mut stage = None;
        for _ in 0..64 {
            let nonce = STAGE_NONCE.fetch_add(1, Ordering::Relaxed);
            let cand = parent.join(format!(".{stem}.fitq-stage.{pid}.{nonce}"));
            match fs::create_dir(&cand) {
                Ok(()) => {
                    stage = Some(cand);
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => return Err(e),
            }
        }
        let stage = stage.ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "could not allocate FITQ staging directory",
            )
        })?;
        Ok(Writer {
            dir: out,
            stage,
            committed: false,
            pending: None,
            gate: None,
            plan: Default::default(),
            output_rotation: false,
            qwen4_35b: false,
            fp8_tables: false,
            beam_width: 4,
            hessian: None,
            root: json!({"format":"FITQ","version":2,"tile_order":"input_major","meta":{"names":{"layers":"model.layers","head":"lm_head","embedding":"model.embed_tokens","experts":"experts"},"snapshot":"2.0","a8_block_size":128,"shards":[],"tensor_sha256":{}},"tensors":{}}),
        })
    }
    /// Stage runtime metadata before signing and atomically publishing the folder.
    pub fn checkpoint(&mut self, source: &Path, arch: Option<&str>) -> Result<()> {
        use std::io::{Read, Write};
        let parent = source.parent().ok_or_else(invalid)?;
        let mut architecture = arch.map(str::to_owned);
        for (name, limit) in [
            ("config.json", 4 << 20),
            ("generation_config.json", 1 << 20),
            ("tokenizer.json", 64 << 20),
            ("tokenizer_config.json", 1 << 20),
            ("chat_template.jinja", 1 << 20),
            ("tiktoken.model", 8 << 20),
        ] {
            let path = parent.join(name);
            if !path.try_exists()? {
                continue;
            }
            let mut options = fs::File::options();
            options.read(true);
            #[cfg(unix)]
            {
                use std::os::unix::fs::OpenOptionsExt;
                options.custom_flags(libc::O_NONBLOCK);
            }
            let file = options.open(path)?;
            let metadata = file.metadata()?;
            check(metadata.is_file() && metadata.len() <= limit)?;
            let mut dest = fs::File::create_new(self.stage.join(name))?;
            let size = std::io::copy(&mut file.take(limit + 1), &mut dest)?;
            check(size <= limit)?;
            dest.flush()?;
            dest.sync_all()?;
            if name == "config.json" {
                let data = fs::read(self.stage.join(name))?;
                let cfg = parse(&data)?;
                let digest = sha(&data);
                if let Some(kind) = cfg["model_type"].as_str() {
                    check(arch.is_none_or(|a| a == kind))?;
                    architecture = Some(kind.to_owned());
                }
                self.root["meta"]["config_sha256"] = json!(digest);
                self.root["meta"]["model"] = json!({
                    "model_type": architecture.as_deref().unwrap_or("unknown"),
                    "config_sha256": digest,
                });
                let text = cfg.get("text_config").unwrap_or(&cfg);
                self.qwen4_35b = matches!(
                    architecture.as_deref(),
                    Some("qwen4_moe" | "Qwen4MoeForCausalLM")
                ) && text["hidden_size"] == 2048;
            }
        }
        self.root["meta"]["architecture"] = json!(architecture.as_deref().unwrap_or("unknown"));
        Ok(())
    }
    /// Companion identity is the SHA-256 of the target configuration.
    pub fn dflash(&mut self, config: Value, target_config: &str) -> Result<()> {
        check(
            config.is_object()
                && target_config.len() == 64
                && target_config.bytes().all(|b| b.is_ascii_hexdigit()),
        )?;
        self.root["meta"]["architecture"] = json!("dflash2");
        self.root["meta"]["config_sha256"] = json!(target_config);
        self.root["meta"]["dflash"] = config;
        Ok(())
    }
    pub fn finish(mut self) -> Result<()> {
        check(!self.plan.measuring)?;
        if self.hessian.as_ref().is_some_and(|h| !h.matched) {
            return Err(std::io::Error::other(
                "Hessian matched no packed projection",
            ));
        }
        self.hessian = None;
        self.flush()?;
        self.plan.summarize(&mut self.root)?;
        let mut root = self.root.take();
        root["meta"]["weights_sha256"] = json!(identity(&root, true)?);
        root["meta"]["signature"] = json!("0".repeat(64));
        root["meta"]["signature"] = json!(sha(canon(&root).as_bytes()));
        let manifest = canon(&root);
        check(manifest.len() <= MAX_HEADER)?;
        let count = root["meta"]["shards"].as_array().unwrap().len();
        drop(root);
        use std::io::Write;
        let mut mf = fs::File::create_new(self.stage.join("fitq_manifest.json"))?;
        mf.write_all(manifest.as_bytes())?;
        mf.sync_all()?;
        drop(mf);
        drop(manifest);
        // Folder::open validates the signed manifest. Release the writer's
        // copies before reloading it and checking one output shard at a time.
        let folder = crate::container_v2::Folder::open(&self.stage)?;
        for i in 0..count {
            folder.load(i)?;
        }
        drop(folder);
        sync_dir(&self.stage)?;
        if self.dir.try_exists()? {
            return Err(std::io::Error::new(
                std::io::ErrorKind::AlreadyExists,
                "FITQ output directory already exists",
            ));
        }
        fs::rename(&self.stage, self.dir)?;
        self.committed = true;
        if let Some(parent) = self.dir.parent().filter(|p| !p.as_os_str().is_empty()) {
            sync_dir(parent)?;
        } else {
            sync_dir(Path::new("."))?;
        }
        Ok(())
    }
}
impl Packed {
    pub fn projection(&self) -> crate::cpu::Projection<'_> {
        crate::cpu::Projection {
            plan: crate::descriptor::MatrixPlan {
                code: self.code,
                k: self.k,
                n: self.scales.len(),
                unit: self.code.spec().unit,
                order: crate::descriptor::TileOrder::InputMajor,
            },
            weights: &self.streams,
            scales: &self.scales,
            out_signs: None,
        }
    }
}

/// Small signed DFlash2 fixture shared by the three native verification suites.
#[cfg(feature = "testkit")]
pub fn draft_fixture(dir: &Path, d: usize, mixed: bool, hash: &str) -> Result<()> {
    let mut w = Writer::new(dir)?;
    w.dflash(json!({"embedding_length":d,"attention.head_count":2,"attention.head_count_kv":1,
        "attention.key_length":64,"attention.sliding_window":5,"selector_rank":8,"selector_top_k":4,
        "target_layers":[if mixed{0}else{1}],"target_feature":if mixed{"hc_mixed"}else{"hc_stream_mean"},
        "mask_token_id":1,"block_count":1,"feed_forward_length":128}),hash)?;
    let mut add = |name: &str, shape: Vec<usize>| {
        let n = shape.iter().product::<usize>();
        let data: Vec<_> = (0..n)
            .flat_map(|i| {
                let x = if name.contains("norm") {
                    1.0f32
                } else if name.ends_with("_base") {
                    if (i / d).is_multiple_of(2) {
                        1.
                    } else {
                        0.
                    }
                } else {
                    ((i * 31 % 113) as f32 - 56.) / 2048.
                };
                x.to_le_bytes()
            })
            .collect();
        w.tensor(name, "F32", shape, &data, None)
    };
    for name in [
        "enc.output_norm.weight",
        "output_norm.weight",
        "blk.0.attn_norm.weight",
        "blk.0.ffn_norm.weight",
    ] {
        add(name, vec![d])?;
    }
    for name in ["blk.0.attn_conv_base", "blk.0.ffn_conv_base"] {
        add(name, vec![4 * d])?;
    }
    for (name, n, k) in [
        ("fc", d, d),
        ("selector_hidden", 8, d),
        ("selector_successor", 128, 8),
        ("selector_predecessor", 128, 8),
        ("blk.0.attn_q", 128, d),
        ("blk.0.attn_k", 64, d),
        ("blk.0.attn_v", 64, d),
        ("blk.0.attn_output", d, 128),
        ("blk.0.ffn_gate", 128, d),
        ("blk.0.ffn_up", 128, d),
        ("blk.0.ffn_down", d, 128),
        ("blk.0.attn_conv_proj", d / 4, d),
        ("blk.0.ffn_conv_proj", d / 4, d),
    ] {
        add(&format!("{name}.weight"), vec![n, k])?;
    }
    w.finish()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn streamed_input_major_and_output_rotation() -> Result<()> {
        use std::io::Read;
        let (n, k) = (256, 128);
        let mut seed = 101u32;
        let x: Vec<_> = (0..n * k)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                seed as i32 as f32 / 2147483648.
            })
            .collect();
        let read = |i: usize, row: &mut [f32]| {
            row.copy_from_slice(&x[i * k..][..k]);
            Ok(())
        };
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("pack");
        let mut writer = Writer::new(&out)?;
        writer.output_rotation(true);
        let name = "output.weight";
        writer.tensor_rows(name, n, k, None, read)?;
        writer.finish()?;
        let folder = crate::container_v2::Folder::open(&out)?;
        assert_eq!(folder.manifest()["meta"]["output_rotation"], 128);
        let shard = folder.load(folder.shard_for(name).unwrap())?;
        let p = shard.projection(name)?;
        assert_eq!(p.plan.code, CodeId::Fq6);
        let signs = p.out_signs.unwrap();
        assert!(signs.iter().any(|&s| s != 0));
        let mut tmp = tempfile::tempfile()?;
        let mut reader = read;
        let mut source = MatrixSource {
            n,
            k,
            read: &mut reader,
            h: None,
            rotate: true,
            beam_width: 4,
        };
        let score = source.stream(p.plan.code, Some(&mut tmp), 128 * k)?;
        assert_eq!(score, source.stream(p.plan.code, None, n * k)?);
        let score = score.quality(n * k);
        tmp.rewind()?;
        let mut bytes = Vec::new();
        tmp.read_to_end(&mut bytes)?;
        assert_eq!(
            bytes.len(),
            crate::rco::packed_bytes(n, k, p.plan.code, true)?
        );
        assert_eq!(
            bytes,
            [signs, shard.part(name, "s_row").unwrap(), p.weights].concat()
        );
        let mut decoded = vec![0.; n * k];
        for (t, tile) in p
            .weights
            .chunks_exact(p.plan.code.spec().tile_bytes)
            .enumerate()
        {
            for (i, q) in reference::decode(p.plan.code, tile, 256)?
                .into_iter()
                .enumerate()
            {
                let row = (t % (n / 16)) * 16 + i / 16;
                let col = t / (n / 16) * 16 + i % 16;
                decoded[row * k + col] = f64::from(reference::weight(
                    p.plan.code,
                    q,
                    p.plan.unit,
                    p.scales[row],
                ));
            }
        }
        rotation::unrotate(&mut decoded, k, (128, &[0; 16]), (128, signs))?;
        let signal = x.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        let error = x
            .iter()
            .zip(decoded)
            .map(|(&x, y)| (f64::from(x) - y).powi(2))
            .sum::<f64>();
        assert!((10. * (signal / error).log10() - score.0).abs() < 1e-4);
        assert!(score.0 >= 22.);
        Ok(())
    }

    #[test]
    fn large_quantized_embedding_streams_without_a_matrix_buffer() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("packed");
        let mut writer = Writer::new(&out)?;
        let mut count = 0;
        let (n, k) = (32769, 2048);
        writer.tensor_rows("token_embd.weight", n, k, None, |i, row| {
            assert_eq!(count, i);
            count += 1;
            row.fill(i as f32);
            Ok(())
        })?;
        assert_eq!(count, n);
        writer.finish()?;
        let folder = crate::container_v2::Folder::open(&out)?;
        let shard = folder.load(0)?;
        let data = shard.part("token_embd.weight", "data").unwrap();
        assert_eq!(data.len(), n * k * 4);
        assert_eq!(data.last_chunk(), Some(&((n - 1) as f32).to_le_bytes()));
        Ok(())
    }
    fn fixture() -> Vec<f32> {
        let mut seed = 17u32;
        (0..2048)
            .map(|_| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                (seed as i32) as f32 / 2147483648.
            })
            .collect()
    }
    fn decode(p: &Packed) -> Vec<f64> {
        let mut out = vec![0.; 2048];
        for (j, tile) in p.streams.chunks_exact(p.code.spec().tile_bytes).enumerate() {
            for (i, q) in reference::decode(p.code, tile, 256)
                .unwrap()
                .into_iter()
                .enumerate()
            {
                out[i / 16 * 128 + j * 16 + i % 16] =
                    reference::weight(p.code, q, p.code.spec().unit, p.scales[i / 16]) as f64;
            }
        }
        out
    }
    fn softmax(x: &[f64], j: usize) -> Vec<f64> {
        let mut y: Vec<_> = x.as_chunks::<128>().0.iter().map(|r| r[j].exp()).collect();
        let sum = y.iter().sum::<f64>();
        for v in &mut y {
            *v /= sum;
        }
        y
    }
    #[test]
    fn offline_beam_improves_the_default_at_fixed_payload() -> Result<()> {
        let w = fixture();
        for code in CodeId::PACK {
            let mut first = Score::default();
            let mut wide = Score::default();
            let (a, b) = encode_block(&w, 128, code, None, 4, &mut first)?;
            let (c, d) = encode_block(&w, 128, code, None, 16, &mut wide)?;
            assert_eq!((a.len(), b.len()), (c.len(), d.len()));
            assert!(
                wide.error < first.error && wide.kl < first.kl,
                "{code:?} {first:?} {wide:?}"
            );
        }
        Ok(())
    }

    #[test]
    fn calibrated() {
        let w = fixture();
        let mut original: Vec<_> = w.iter().map(|x| *x as f64).collect();
        rotation::hadamard(&mut original, 128).unwrap();
        let h: Vec<_> = (0..128)
            .map(|i| if i % 4 == 0 { 100. } else { 1. })
            .collect();
        let score = |d| {
            let p = encode(&w, 128, CodeId::Fq3p5, d).unwrap();
            let x = decode(&p);
            assert!(x.iter().all(|v| v.is_finite()));
            let mut kl = 0.;
            let mut signal = 0.;
            let mut error = 0.;
            for (j, &hj) in h.iter().enumerate() {
                let weight = hj as f64;
                for (a, b) in softmax(&original, j).iter().zip(softmax(&x, j)) {
                    kl += weight * a * (a / b).ln();
                }
                for i in (j..2048).step_by(128) {
                    signal += weight * original[i].powi(2);
                    error += weight * (original[i] - x[i]).powi(2);
                }
            }
            kl /= h.iter().sum::<f32>() as f64;
            let sqnr = 10. * (signal / error).log10();
            eprintln!("Fq3p5 raw={} weighted={} KL={}", p.sqnr, sqnr, kl);
            (sqnr, kl)
        };
        let a = score(None);
        let b = score(Some(&h));
        assert!(b.0 > a.0 && b.1 < a.1);
        assert!(b.0 > 25.32 && b.1 < 0.000500);
    }
    #[test]
    fn sharded_retention_and_rejection() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("model");
        let mut writer = Writer::new(&out).unwrap();
        let data: Vec<_> = fixture().into_iter().flat_map(f32::to_le_bytes).collect();
        for name in [
            "norm",
            "selector_predecessor",
            "selector_successor",
            "conv_base",
            "router",
            "mtp.proj",
            "model.embed_tokens",
            "model.experts.12.router",
        ] {
            writer
                .tensor(name, "F32", vec![16, 128], &data, None)
                .unwrap();
        }
        assert!(writer
            .tensor("bad", "F32", vec![usize::MAX, 2], &[], None)
            .is_err());
        assert!(encode(&fixture(), 128, CodeId::Fq3p5, Some(&[f32::NAN; 128])).is_err());
        writer.finish().unwrap();
        let f = crate::container_v2::Folder::open(&out).unwrap();
        for (name, group) in [
            ("router", "core"),
            ("mtp.proj", "mtp"),
            ("model.embed_tokens", "core"),
            ("model.experts.12.router", "experts"),
        ] {
            let shard = f.shard_for(name).unwrap();
            assert_eq!(f.manifest()["meta"]["shards"][shard]["group"], group);
        }
        for name in [
            "norm",
            "selector_predecessor",
            "selector_successor",
            "conv_base",
            "router",
            "mtp.proj",
            "model.embed_tokens",
            "model.experts.12.router",
        ] {
            assert_eq!(
                f.load(f.shard_for(name).unwrap())
                    .unwrap()
                    .part(name, "data")
                    .unwrap(),
                data
            );
        }
    }
    #[test]
    fn already_quantized_matrix_stays_fq3p5() {
        // A synthetic near-codebook fixture exercises the non-promoted
        // container path separately from the independent quality fixture.
        let mut w = fixture();
        for _ in 0..4 {
            let p = encode(&w, 128, CodeId::Fq3p5, None).unwrap();
            let mut x = decode(&p);
            rotation::hadamard(&mut x, 128).unwrap();
            w = x.into_iter().map(|v| v as f32).collect();
        }
        let expected = encode(&w, 128, CodeId::Fq3p5, None).unwrap();
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("packed");
        let mut writer = Writer::new(&out).unwrap();
        let bytes: Vec<_> = w.into_iter().flat_map(f32::to_le_bytes).collect();
        writer
            .tensor("q_proj.weight", "F32", vec![16, 128], &bytes, None)
            .unwrap();
        writer.finish().unwrap();
        let f = crate::container_v2::Folder::open(&out).unwrap();
        let shard = f.load(0).unwrap();
        let p = shard.projection("q_proj.weight").unwrap();
        assert_eq!(p.plan.code, CodeId::Fq3p5);
        assert_eq!(p.weights.len(), 8 * 112);
        assert_eq!(p.weights, expected.streams);
        assert_eq!(p.scales, expected.scales);
        #[cfg(target_arch = "aarch64")]
        {
            use crate::{activation::Activation128, cpu::Backend};
            let a = Activation128::prepare(&[0.2; 128], Some(&[0; 16])).unwrap();
            let mut y = [0.; 16];
            let mut z = [0.; 16];
            p.project(&[a], &mut y, Backend::Sdot).unwrap();
            p.project(&[a], &mut z, Backend::I8mm).unwrap();
            assert_eq!(y.map(f32::to_bits), z.map(f32::to_bits));
        }
    }
    #[test]
    fn all_codes_mixed_folder() -> Result<()> {
        let dir = tempfile::tempdir()?;
        let out = dir.path().join("mixed");
        let mut writer = Writer::new(&out)?;
        let budget = rco::Budget::Mixed(3.5);
        writer.start_budget(budget)?;
        let w = fixture();
        let raw: Vec<_> = w.iter().flat_map(|x| x.to_le_bytes()).collect();
        let mut rates = CodeId::RCO.to_vec();
        rates.extend([CodeId::Fq2; 2]);
        let name = |i| format!("layers.0.experts.{i}.gate_proj.weight");
        // Pin one candidate per matrix to exercise even dominated codes.
        // The separate quality tests solve the unrestricted ladders.
        for (i, &id) in rates.iter().enumerate() {
            writer.plan.add(
                &name(i),
                0,
                128,
                w.len(),
                vec![(rco::packed_bytes(16, 128, id, false)?, 0., Some(id))],
            )?;
        }
        writer.solve_rco(budget)?;
        for i in 0..rates.len() {
            writer.tensor(&name(i), "F32", vec![16, 128], &raw, None)?;
        }
        writer.finish()?;
        let folder = crate::container_v2::Folder::open_with_options(&out, Default::default())?;
        let q: [i8; 128] = std::array::from_fn(|i| (i * 31) as i8);
        for (i, &id) in rates.iter().enumerate() {
            let key = name(i);
            let p = folder
                .mapped(folder.shard_for(&key).unwrap())
                .unwrap()
                .projection(&key)?;
            let expected = encode(&w, 128, id, None)?;
            assert_eq!(p.plan.code, id);
            assert_eq!(p.scales, expected.scales);
            assert_eq!(p.weights, expected.streams);
            let mut dots = [0i32; 16];
            for (j, tile) in p.weights.chunks_exact(id.spec().tile_bytes).enumerate() {
                for (k, v) in reference::decode(id, tile, 256)?.into_iter().enumerate() {
                    dots[k / 16] += (2 * i32::from(v) - (2. * id.spec().centre) as i32)
                        * i32::from(q[16 * j + k % 16]);
                }
            }
            let y: [f32; 16] =
                std::array::from_fn(|r| dots[r] as f32 * p.scales[r] * p.plan.unit / 256.);
            for (row, actual) in decode(&expected).as_chunks::<128>().0.iter().zip(y) {
                let value: f64 = row
                    .iter()
                    .zip(q)
                    .map(|(x, v)| x * f64::from(v) / 128.)
                    .sum();
                assert!((value - f64::from(actual)).abs() < 1e-4);
            }
            #[cfg(target_arch = "aarch64")]
            {
                let a = crate::activation::Activation128 {
                    q,
                    scale: 1. / 128.,
                    sum: q.into_iter().map(i32::from).sum(),
                };
                let mut native = [0.; 16];
                p.project(&[a], &mut native, crate::cpu::Backend::Auto)?;
                assert!(native.iter().zip(y).all(|(v, w)| (v - w).abs() < 1e-4));
            }
        }
        Ok(())
    }

    #[test]
    fn rco_expert_checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("packed");
        let name = "model.layers.12.experts.0.up_proj.weight";
        let bytes: Vec<_> = fixture()
            .into_iter()
            .cycle()
            .take(4096)
            .flat_map(f32::to_le_bytes)
            .collect();
        let mut writer = Writer::new(&out).unwrap();
        writer.start_rco();
        writer
            .tensor(name, "F32", vec![16, 256], &bytes, None)
            .unwrap();
        writer.solve_rco(crate::rco::Budget::Bpw(2.25)).unwrap();
        writer
            .tensor(name, "F32", vec![16, 256], &bytes, None)
            .unwrap();
        writer.finish().unwrap();
        let folder = crate::container_v2::Folder::open(&out).unwrap();
        let shard = folder.load(folder.shard_for(name).unwrap()).unwrap();
        assert_eq!(shard.projection(name).unwrap().plan.code, CodeId::Fq2);
        let payload = shard.part(name, "streams").unwrap().len()
            + shard.part(name, "s_row").unwrap().len()
            + folder
                .load(folder.shard_for("fitq_signs.256").unwrap())
                .unwrap()
                .part("fitq_signs.256", "bits")
                .unwrap()
                .len();
        assert_eq!(payload, 1120);
    }

    #[test]
    fn checkpoint() {
        let dir = tempfile::tempdir().unwrap();
        let src = dir.path().join("model.safetensors");
        let out = dir.path().join("packed");
        let hdr = canon(
            &json!({"model.layers.0.q_proj.weight":{"shape":[16,128],"dtype":"F32","data_offsets":[0,8192]},"norm":{"shape":[1],"dtype":"F32","data_offsets":[8192,8196]}}),
        );
        let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
        buf.extend(hdr.bytes());
        buf.extend(fixture().into_iter().flat_map(f32::to_le_bytes));
        buf.extend(1f32.to_le_bytes());
        fs::write(&src, buf).unwrap();
        let constrained = dir.path().join("constrained");
        assert!(pack_budget(&src, None, &constrained, Some(crate::rco::Budget::Bpw(2.5))).is_err());
        assert!(!constrained.exists());
        pack_budget(&src, None, &constrained, Some(crate::rco::Budget::Bpw(4.5))).unwrap();
        let budgeted = crate::container_v2::Folder::open(&constrained).unwrap();
        assert_eq!(
            budgeted
                .load(0)
                .unwrap()
                .projection("model.layers.0.q_proj.weight")
                .unwrap()
                .plan
                .code,
            CodeId::Fq4
        );
        let config = br#"{"model_type":"qwen4_moe"}"#;
        fs::write(dir.path().join("config.json"), config).unwrap();
        pack_file(dir.path(), None, &out).unwrap();
        let f = crate::container_v2::Folder::open(&out).unwrap();
        let meta = &f.manifest()["meta"];
        assert_eq!(meta["model"]["config_sha256"], sha(config));
        assert_eq!(meta["model"]["model_type"], "qwen4_moe");
        assert_eq!(meta["config_sha256"], meta["model"]["config_sha256"]);
        assert_eq!(meta["architecture"], meta["model"]["model_type"]);
        assert_eq!(f.a8_block_size(), Some(128));
        assert_eq!(
            f.load(0).unwrap().part("norm", "data").unwrap(),
            1f32.to_le_bytes()
        );
        assert!(f
            .load(0)
            .unwrap()
            .projection("model.layers.0.q_proj.weight")
            .is_ok());
    }
    #[cfg(target_arch = "aarch64")]
    #[test]
    fn native_roundtrip() {
        use crate::{activation::Activation128, cpu::Backend};
        let w = fixture();
        let a = Activation128::prepare(w[..128].try_into().unwrap(), Some(&[0; 16])).unwrap();
        for id in CodeId::RCO {
            let p = encode(&w, 128, id, None).unwrap();
            let mut y = [0.; 16];
            let mut z = [0.; 16];
            p.projection().project(&[a], &mut y, Backend::Sdot).unwrap();
            p.projection().project(&[a], &mut z, Backend::I8mm).unwrap();
            assert_eq!(y.map(f32::to_bits), z.map(f32::to_bits));
            for (row, v) in decode(&p).as_chunks::<128>().0.iter().zip(y) {
                let expected = row
                    .iter()
                    .zip(a.q)
                    .map(|(x, q)| x * q as f64 * a.scale as f64)
                    .sum::<f64>();
                assert!((expected - v as f64).abs() < 1e-4);
            }
        }
    }
}

#[test]
fn named_diagonals_cover_real_widths_and_override_fused_inputs() -> Result<()> {
    let dir = tempfile::tempdir()?;
    let file = dir.path().join("curvature.safetensors");
    let mut header = json!({});
    let mut data = Vec::new();
    let base = "model.language_model.layers.0.mlp.experts";
    let mut put = |name: String, k: usize, value: f32| {
        let start = data.len();
        data.extend(value.to_le_bytes().repeat(k));
        header[name] = json!({"dtype":"F32","shape":[k],"data_offsets":[start,data.len()]});
    };
    put(format!("{base}.gate_up_proj"), 2048, 2.);
    put(format!("{base}.12.gate_proj.weight"), 2048, 3.);
    put(format!("{base}.down_proj.weight"), 512, 4.);
    for i in 0..65 {
        put(format!("attn.{i}.o_proj.weight"), 4096, 5.);
    }
    assert!(data.len() > 1 << 20);
    let hdr = serde_json::to_vec(&header)?;
    fs::write(
        &file,
        [&(hdr.len() as u64).to_le_bytes()[..], &hdr, &data].concat(),
    )?;
    let mut h = Hessian::open(&file)?;
    for (name, k, v) in [
        (format!("{base}.12.gate_proj.weight"), 2048, 3.),
        (format!("{base}.12.up_proj.weight"), 2048, 2.),
        (format!("{base}.11.down_proj.weight"), 512, 4.),
        ("attn.64.o_proj.weight".to_string(), 4096, 5.),
    ] {
        assert_eq!(h.diagonal(&name, k)?, Some(vec![v; k]));
    }
    assert!(h.diagonal("attn.0.o_proj.weight", 2048).is_err());
    assert_eq!(h.diagonal("other", 4096)?, None);
    Ok(())
}

#[test]
fn full_size_fused_ranges_match_the_native_schema() -> Result<()> {
    let schema: Value = serde_json::from_str(include_str!(
        "../../qwen4exp/src/fitq_engine/schema_35b.json"
    ))?;
    for root in ["model.language_model.layers.@", "mtp.layers.0"] {
        for (proj, rows, k, parts) in [
            ("gate_up_proj", 1024, 2048, &["gate_proj", "up_proj"][..]),
            ("down_proj", 2048, 512, &["down_proj"][..]),
        ] {
            let base = format!("{root}.mlp.experts");
            let offset = 3usize << 30;
            let t = Tensor {
                name: format!("{base}.{proj}"),
                dtype: "BF16".into(),
                dims: vec![256, rows, k],
                range: offset..offset + 256 * rows * k * 2,
            };
            let mut count = 0;
            expand(t, |tensor| {
                let part = parts[count % parts.len()];
                let expert = count / parts.len();
                let key = format!("{base}.#.{part}.weight");
                assert_eq!(tensor.name, key.replace('#', &expert.to_string()));
                assert_eq!(schema[&key][2], json!(tensor.dims));
                assert_eq!(tensor.range.start, offset + count * (2 << 20));
                assert_eq!(tensor.range.len(), 2 << 20);
                count += 1;
                Ok(())
            })?;
            assert_eq!(count, 256 * parts.len());
        }
    }
    Ok(())
}
