//! Request-local packed KV. The strict prompt stays intact in the original
//! arena. Only the committed suffix is materialized on exit for fast replay.
use super::*;
use oxe_tq4 as tq;
use std::sync::RwLock;
const HD: usize = 128;
const ROW: usize = 68;
const PAIR: usize = ROW * 2;
pub(super) struct Cache {
    pub(super) start: usize,
    heads: Vec<RwLock<Vec<u8>>>,
}

fn pack(x: &[f32], dst: &mut [u8]) {
    for (i, (src, out)) in x
        .as_chunks::<64>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<34>().0)
        .enumerate()
    {
        tq::pack64(src, out, tq::sign_mask(i as u64));
    }
}
fn unpack(src: &[u8]) -> [u16; HD] {
    let mut row = [0.; HD];
    for (i, (block, dst)) in src
        .as_chunks::<34>()
        .0
        .iter()
        .zip(row.as_chunks_mut::<64>().0)
        .enumerate()
    {
        tq::unpack64(block, dst, tq::sign_mask(i as u64));
    }
    let mut out = [0; HD];
    ops::fp32_to_fp16(&row, &mut out);
    out
}
impl Cache {
    pub(super) fn new(eng: &Engine) -> Result<Self, String> {
        if !tq::asm_active() {
            return Err("TQ4 requires native ARM64 assembly".into());
        }
        let start = eng.pos();
        let capacity = eng
            .n_ctx
            .checked_mul(PAIR)
            .filter(|&v| v <= (512 << 20) / 56)
            .ok_or("TQ4 request exceeds 512 MiB cache limit")?;
        let mut heads = Vec::with_capacity(56);
        for ai in 0..28 {
            for h in 0..2 {
                let mut data = Vec::new();
                data.try_reserve_exact(capacity)
                    .map_err(|_| "cannot reserve packed KV")?;
                data.resize(start * PAIR, 0);
                let (k, v) = eng.kv_head_f32(ai, h, start);
                for (p, row) in data.as_chunks_mut::<PAIR>().0.iter_mut().enumerate() {
                    pack(&k[p * HD..(p + 1) * HD], &mut row[..ROW]);
                    pack(&v[p * HD..(p + 1) * HD], &mut row[ROW..]);
                }
                heads.push(RwLock::new(data));
            }
        }
        Ok(Self { start, heads })
    }
    pub(super) fn compact(&self, pos: usize, path: &[usize]) {
        for head in &self.heads {
            let mut rows = head.write().unwrap();
            for (dst, &src) in path.iter().enumerate() {
                if dst != src {
                    rows.copy_within(
                        (pos + src) * PAIR..(pos + src + 1) * PAIR,
                        (pos + dst) * PAIR,
                    )
                }
            }
        }
    }
}

impl Engine<'_> {
    pub(super) fn finish_tq4(&mut self) {
        let Some(cache) = self.tq4.take() else { return };
        if self.tq4_stale.swap(false, AcqRel) || self.pos() < cache.start {
            return;
        }
        if self.pos() > cache.start {
            self.tq4_tainted.store(true, Release);
        }
        for (index, head) in cache.heads.into_iter().enumerate() {
            let rows = head.into_inner().unwrap();
            let (ai, h) = (index / 2, index % 2);
            for p in cache.start..self.pos() {
                let row = &rows[p * PAIR..(p + 1) * PAIR];
                let k = unpack(&row[..ROW]);
                let v = unpack(&row[ROW..]);
                let at = (index * self.n_ctx + p) * HD;
                // SAFETY: between runs with exclusive engine access. Only committed
                // positions after the strict prompt are written in the F16 arena.
                unsafe {
                    self.kcache.at(at..at + HD).copy_from_slice(&k);
                    for (j, x) in v.into_iter().enumerate() {
                        *self.vcache.ptr_at(self.vrow(ai, h * HD + j) + p) = x;
                    }
                }
            }
        }
    }
    #[allow(clippy::too_many_arguments)]
    pub(super) fn tq4_attention(
        &self,
        cache: &Cache,
        ctx: &mut Ctx,
        tss: &mut [ThreadState],
        l: usize,
        pos: usize,
        heads: Range<usize>,
        tree: Option<&fattn::TreeSpec>,
    ) {
        let d = &self.plan.desc;
        let ai = self.att_index[l];
        let n = pos + tss.len();
        for h in 0..2 {
            if !heads.contains(&(h * 16)) {
                continue;
            }
            let mut data = cache.heads[ai * 2 + h].write().unwrap();
            assert!(data.len() >= pos * PAIR);
            data.resize(n * PAIR, 0);
            for (ln, ts) in tss.iter_mut().enumerate() {
                let row = &mut data[(pos + ln) * PAIR..(pos + ln + 1) * PAIR];
                let r = h * HD..(h + 1) * HD;
                // SAFETY: the QKV barrier published complete raw rows. Only the
                // designated writer of this KV head consumes each head slice.
                unsafe {
                    ts.kn.copy_from_slice(self.scratch.kraw.at(ln, r.clone()));
                    apply_rope_inplace(
                        &mut ts.kn,
                        d.n_rot,
                        self.scratch.rope.at(ln, 0..HD),
                        d.rope_neox,
                    );
                    pack(&ts.kn, &mut row[..ROW]);
                    pack(self.scratch.vraw.at(ln, r), &mut row[ROW..]);
                }
            }
        }
        self.ibar(ctx);
        let masks = tq::sign_masks::<2>();
        let scale = 1. / (HD as f32).sqrt();
        for h in heads {
            let data = cache.heads[ai * 2 + h / 16].read().unwrap();
            let r = h * HD..(h + 1) * HD;
            for (ln, ts) in tss.iter_mut().enumerate() {
                let count = pos + ln + 1;
                let mut q = [0.; HD];
                tq::rotate_query(&ts.q[r.clone()], &mut q);
                ts.tq_scores.resize(count, 0.);
                let scores = &mut ts.tq_scores;
                tq::qk_dots(&q, &data, count, 2, PAIR, scores);
                let mut max = f32::NEG_INFINITY;
                let mut sum = 0.;
                for (p, x) in scores.iter_mut().enumerate() {
                    if p >= pos && tree.is_some_and(|tr| tr.mask32[ln] & (1 << (p - pos)) == 0) {
                        *x = f32::NEG_INFINITY;
                        continue;
                    }
                    *x *= scale;
                    let next = max.max(*x);
                    sum = sum * (max - next).exp() + (*x - next).exp();
                    max = next;
                }
                for x in scores.iter_mut() {
                    *x = (*x - max).exp() / sum;
                }
                tq::pv_accum(scores, &data[ROW..], count, 2, PAIR, &masks, &mut ts.aout);
                ops::sigmoid(self.attn_gate_slice(&ts.qg, h), &mut ts.gsig);
                // SAFETY: this worker exclusively owns head h until AttnOut.
                let o = unsafe { self.scratch.o.at(ln, r.clone()) };
                for j in 0..HD {
                    o[j] = ts.aout[j] * ts.gsig[j];
                }
            }
        }
    }
}

#[test]
fn packed_tree_compaction_preserves_prompt() {
    assert_eq!(PAIR * 56, 7616);
    let rows = (0..6u8).flat_map(|i| [i; PAIR]).collect();
    let cache = Cache {
        start: 2,
        heads: vec![RwLock::new(rows)],
    };
    cache.compact(2, &[0, 2, 3]);
    let data = cache.heads[0].read().unwrap();
    for (i, v) in [0, 1, 2, 4, 5].iter().enumerate() {
        assert_eq!(&data[i * PAIR..(i + 1) * PAIR], &[*v; PAIR]);
    }
    assert_ne!(KvType::Tq4.state_tag(), KvType::F16.state_tag());
}

#[test]
fn gqa16_native_attention() {
    if !tq::asm_active() {
        return;
    }
    let mut v = vec![0; PAIR * 5];
    for (i, row) in v.as_chunks_mut::<PAIR>().0.iter_mut().enumerate() {
        let x = std::array::from_fn::<_, HD, _>(|j| ((j + 17 * i) as f32).sin());
        pack(&x, &mut row[..ROW]);
        pack(&x, &mut row[ROW..]);
    }
    for h in 0..16 {
        let mut q = [0.; HD];
        tq::rotate_query(&[h as f32; HD], &mut q);
        let mut a = [0.; 5];
        let mut b = a;
        tq::qk_dots(&q, &v, 5, 2, PAIR, &mut a);
        tq::qk_dots_scalar(&q, &v, 5, 2, PAIR, &mut b);
        assert_eq!(a, b);
        let mut y = [0.; HD];
        let mut z = y;
        let masks = tq::sign_masks::<2>();
        tq::pv_accum(&a, &v[ROW..], 5, 2, PAIR, &masks, &mut y);
        tq::pv_accum_scalar(&a, &v[ROW..], 5, 2, PAIR, &masks, &mut z);
        assert_eq!(y, z);
    }
}
