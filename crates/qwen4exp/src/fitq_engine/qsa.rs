//! QSA cache: two 256-lane KV heads per layer, pooled FP16 index keys.
//! Each trunk layer costs 2*(272+144)+256/4 = 896 bytes/token.
use super::*;
use half::f16;
#[repr(C, align(2))]
struct Cell {
    key: [u8; 272],
    value: [u8; 144],
}
const _: () = assert!(std::mem::size_of::<Cell>() == 416);
#[cfg(target_arch = "aarch64")]
use crate::{graph::fg_ple_dequant_rows, stream::fg_from_float};
#[cfg(target_arch = "aarch64")]
const Q8_0: i32 = 8;
#[cfg(target_arch = "aarch64")]
const Q4_0: i32 = 2;
impl Cell {
    fn pack(k: &[f32; 256], v: &[f32; 256]) -> Result<Self> {
        if !k
            .iter()
            .chain(v)
            .all(|x| x.is_finite() && x.abs() <= 65504.)
        {
            return Err(invalid());
        }
        #[cfg(target_arch = "aarch64")]
        {
            let mut cell = Self {
                key: [0; 272],
                value: [0; 144],
            };
            // SAFETY: fixed 256-float sources, disjoint two-byte aligned fields
            // holding exactly eight production ggml blocks of 34 and 18 bytes.
            unsafe {
                fg_from_float(Q8_0, k.as_ptr(), cell.key.as_mut_ptr().cast(), 256);
                fg_from_float(Q4_0, v.as_ptr(), cell.value.as_mut_ptr().cast(), 256);
            }
            Ok(cell)
        }
        #[cfg(not(target_arch = "aarch64"))]
        Err(invalid())
    }
    fn unpack(&self, k: &mut [f32; 256], v: &mut [f32; 256]) -> Result<()> {
        #[cfg(target_arch = "aarch64")]
        {
            // SAFETY: inverse of pack, with two distinct complete destination rows.
            unsafe {
                if fg_ple_dequant_rows(Q8_0, 256, self.key.as_ptr(), k.as_mut_ptr(), 1) != 0
                    || fg_ple_dequant_rows(Q4_0, 256, self.value.as_ptr(), v.as_mut_ptr(), 1) != 0
                {
                    return Err(invalid());
                }
            }
            Ok(())
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = (k, v);
            Err(invalid())
        }
    }
}
struct Index {
    ids: Vec<usize>,
    scored: Vec<(usize, f32)>,
    keys: Vec<[f16; 128]>,
    pending: [f32; 128],
}
impl Index {
    fn append(&mut self, pos: usize, key: &[f32], kn: &[f32]) -> Result<()> {
        for (sum, x) in self.pending.iter_mut().zip(key) {
            *sum += *x * 0.25;
        }
        if pos % 4 == 3 {
            rms(&mut self.pending, kn);
            rope(&mut self.pending, pos - 3);
            if !self
                .pending
                .iter()
                .all(|v| v.is_finite() && v.abs() <= 65504.)
            {
                return Err(invalid());
            }
            self.keys.push(self.pending.map(f16::from_f32));
            self.pending.fill(0.);
        }
        Ok(())
    }
    fn select(&mut self, pos: usize, proj: &mut [f32], kn: &[f32], qn: &[f32]) -> Result<&[usize]> {
        let (queries, key) = proj.split_at_mut(512);
        self.append(pos, key, kn)?;
        self.ids.clear();
        if self.keys.len() <= 512 {
            self.ids.extend(0..=pos);
            return Ok(&self.ids);
        }
        let q = queries.as_chunks_mut::<128>().0;
        for row in &mut *q {
            rms(row, qn);
            rope(row, pos)
        }
        let scored = &mut self.scored;
        scored.clear();
        for (id, pool) in self.keys.iter().enumerate() {
            let key = pool.map(f16::to_f32);
            let score = q
                .iter()
                .map(|row| dot(row, &key).max(0.) / 128f32.sqrt())
                .sum::<f32>();
            scored.push((id, score));
        }
        scored.select_nth_unstable_by(512, |(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
        scored.truncate(512);
        scored.sort_unstable_by_key(|&(i, _)| i);
        self.ids.extend(
            scored
                .iter()
                .copied()
                .flat_map(|(id, _)| 4 * id..4 * id + 4)
                .chain(4 * self.keys.len()..=pos),
        );
        Ok(&self.ids)
    }
}
pub(super) struct Qsa<'a> {
    q: Linear<'a>,
    k: Linear<'a>,
    v: Linear<'a>,
    out: Linear<'a>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    index: Index,
    iqk: Linear<'a>,
    iqn: Vec<f32>,
    ikn: Vec<f32>,
    cells: Vec<Cell>,
    decode: [Vec<f32>; 5],
    result: Vec<f32>,
    scratch: Vec<([f32; 256], [f32; 256])>,
    s: Shape,
}
impl<'a> Qsa<'a> {
    pub(super) fn load(v: &'a Views<'_>, p: &str, s: Shape) -> Result<Self> {
        let mat = |name: &str, k, n| Linear::load(v, &format!("{p}.{name}_proj.weight"), k, n);
        Ok(Self {
            q: mat("q", s.d, s.heads * 512)?,
            k: mat("k", s.d, s.kv * 256)?,
            v: mat("v", s.d, s.kv * 256)?,
            out: mat("o", s.heads * 256, s.d)?,
            qn: gamma(v, &format!("{p}.q_norm.weight"), &[256])?,
            kn: gamma(v, &format!("{p}.k_norm.weight"), &[256])?,
            index: Index {
                keys: Vec::new(),
                pending: [0.; 128],
                ids: Vec::with_capacity(2051),
                scored: Vec::new(),
            },
            iqk: mat("indexer.index_qk", s.d, 640)?,
            iqn: gamma(v, &format!("{p}.indexer.q_layernorm.weight"), &[128])?,
            ikn: gamma(v, &format!("{p}.indexer.k_layernorm.weight"), &[128])?,
            cells: Vec::new(),
            decode: Default::default(),
            result: Vec::new(),
            scratch: Vec::with_capacity(2051 * s.kv),
            s,
        })
    }
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.cells.len() / self.s.kv
    }
    pub(super) fn mark(&self) -> [f32; 128] {
        self.index.pending
    }
    pub(super) fn rewind(&mut self, pos: usize, pending: [f32; 128]) {
        self.cells.truncate(pos * self.s.kv);
        self.index.keys.truncate(pos / 4);
        self.index.pending = pending;
    }
    pub(super) fn reset(&mut self) {
        self.cells.clear();
        self.index.keys.clear();
        self.index.pending.fill(0.);
    }
    fn reserve(&mut self, t: usize) -> Result<()> {
        let cap = (self.cells.len() / self.s.kv + t).next_multiple_of(LIMIT);
        self.cells
            .try_reserve_exact(cap * self.s.kv - self.cells.len())
            .map_err(|_| invalid())?;
        self.index
            .keys
            .try_reserve_exact(cap / 4 - self.index.keys.len())
            .map_err(|_| invalid())?;
        Ok(())
    }
    /// Prompt catch-up for the draft layer needs only KV and pooled index keys.
    pub(super) fn prime(&mut self, exec: &mut Executor<'_, '_>, x: &[f32]) -> Result<()> {
        let mut k = self.k.run(exec, x)?;
        let v = self.v.run(exec, x)?;
        let index = self.iqk.run(exec, x)?;
        let stride = self.s.kv * 256;
        self.reserve(x.len() / self.s.d)?;
        for ((keys, values), idx) in k
            .chunks_exact_mut(stride)
            .zip(v.chunks_exact(stride))
            .zip(index.as_chunks::<640>().0)
        {
            let pos = self.cells.len() / self.s.kv;
            self.index.append(pos, &idx[512..], &self.ikn)?;
            for (key, val) in keys
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(values.as_chunks::<256>().0)
            {
                rms(key, &self.kn);
                rope(key, pos);
                self.cells.push(Cell::pack(key, val)?);
            }
        }
        Ok(())
    }
    pub(super) fn run(&mut self, exec: &mut Executor<'_, '_>, x: &[f32]) -> Result<&[f32]> {
        let _timer = Timer::start(1);
        let tokens = x.len() / self.s.d;
        self.reserve(tokens)?;
        // Large prompt matrices are temporary. Retain only decode-size scratch.
        let mut prompt = Default::default();
        let [q, k, v, index, out] = if tokens <= 16 {
            &mut self.decode
        } else {
            &mut prompt
        };
        self.q.run_into(exec, x, q)?;
        self.k.run_into(exec, x, k)?;
        self.v.run_into(exec, x, v)?;
        self.iqk.run_into(exec, x, index)?;
        let kv = self.s.kv;
        let stride = kv * 256;
        out.resize(q.len() / 2, 0.);
        out.fill(0.);
        for (t, queries) in q.chunks_exact_mut(self.s.heads * 512).enumerate() {
            let pos = self.cells.len() / kv;
            let ids = self
                .index
                .select(pos, &mut index[t * 640..][..640], &self.ikn, &self.iqn)?;
            for (key, val) in k[t * stride..][..stride]
                .as_chunks_mut::<256>()
                .0
                .iter_mut()
                .zip(v[t * stride..][..stride].as_chunks::<256>().0)
            {
                rms(key, &self.kn);
                rope(key, pos);
                self.cells.push(Cell::pack(key, val)?)
            }
            let group = self.s.heads / kv;
            self.scratch.resize(ids.len() * kv, ([0.; 256], [0.; 256]));
            let cells = &self.cells;
            crate::fitq_experts::parallel(exec.team(), &mut self.scratch, 32, |off, part| {
                for (i, (key, value)) in part.iter_mut().enumerate() {
                    let r = off + i;
                    cells[ids[r / kv] * kv + r % kv].unpack(key, value)?;
                }
                Ok(())
            })?;
            for head in queries.as_chunks_mut::<512>().0 {
                rms(&mut head[..256], &self.qn);
                rope(&mut head[..256], pos);
            }
            let row = self.s.heads * 256;
            let scratch = &self.scratch;
            crate::fitq_experts::parallel(
                exec.team(),
                &mut out[t * row..][..row],
                256,
                |off, part| {
                    let mut buf = [0.; 2051];
                    for (i, y) in part.as_chunks_mut::<256>().0.iter_mut().enumerate() {
                        let h = off / 256 + i;
                        let (query, gate) = queries[h * 512..][..512].split_at(256);
                        let scores = &mut buf[..ids.len()];
                        // Four independent keys preserve ordered FP32 dots.
                        for (block, chunk) in scores.chunks_mut(4).enumerate() {
                            let keys = &scratch[block * 4 * kv + h / group..];
                            if let Ok(dst) = <&mut [f32; 4]>::try_from(&mut *chunk) {
                                let [a, b, c, d] = [0, 1, 2, 3].map(|i| &keys[i * kv].0);
                                let mut sum = [0.; 4];
                                for (j, &q) in query.iter().enumerate() {
                                    sum[0] += q * a[j];
                                    sum[1] += q * b[j];
                                    sum[2] += q * c[j];
                                    sum[3] += q * d[j];
                                }
                                *dst = sum.map(|s| s / 16.);
                            } else {
                                for (i, score) in chunk.iter_mut().enumerate() {
                                    *score = dot(query, &keys[i * kv].0) / 16.;
                                }
                            }
                        }
                        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                        for a in scores.iter_mut() {
                            *a = (*a - max).exp()
                        }
                        let sum = scores.iter().sum::<f32>();

                        for (&prob, pair) in scores.iter().zip(scratch.chunks_exact(kv)) {
                            let row = &pair[h / group].1;
                            for (a, b) in y.iter_mut().zip(row) {
                                *a += prob / sum * b
                            }
                        }
                        for (z, g) in y.iter_mut().zip(gate) {
                            *z *= sigmoid(*g)
                        }
                    }
                    Ok(())
                },
            )?;
        }
        self.out.run_into(exec, out, &mut self.result)?;
        Ok(&self.result)
    }
}
#[test]
fn pool_ties_keep_lowest_and_tail() {
    let mut idx = Index {
        keys: vec![[f16::ZERO; 128]; 513],
        pending: [0.; 128],
        ids: Vec::with_capacity(2051),
        scored: Vec::new(),
    };
    let ids = idx
        .select(2052, &mut [0.; 640], &[1.; 128], &[1.; 128])
        .unwrap();
    assert_eq!(ids.len(), 2049);
    assert_eq!(ids[2047..], [2047, 2052]);
}
