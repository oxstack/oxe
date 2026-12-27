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
#[cfg(all(feature = "npu-prefill", target_os = "linux", target_arch = "aarch64"))]
pub(super) fn q8_prompt_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("OXE_FITQ_Q8_ATTN").as_deref() == Ok("1"))
}

#[cfg(all(feature = "npu-prefill", target_os = "linux", target_arch = "aarch64"))]
fn q8_prompt(
    stage: &mut oxn::fitq::Staging<'_>,
    team: &crate::fitq_experts::CpuTeam<'_>,
    cells: &[Cell],
    q: &[f32],
    v: &[f32],
    out: &mut [f32],
) -> Result<()> {
    use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
    let tokens = cells.len() / 2;
    if v.len() != tokens * 512 || q.len() != tokens * 8192 || out.len() != tokens * 4096 {
        return Err(invalid());
    }
    let raw = stage
        .gated_q8_prompt(tokens, |queries, kv| {
            // [Q, gate] x KV head x token x eight query heads.
            parallel(Some(team), queries, 2048, |off, part| {
                for (i, dst) in part.as_chunks_mut::<256>().0.iter_mut().enumerate() {
                    let r = off / 256 + i;
                    let gate = r / (tokens * 16);
                    let head = r / (tokens * 8) % 2;
                    let t = r / 8 % tokens;
                    let start = 512 * (t * 16 + head * 8 + r % 8) + gate * 256;
                    let src = &q[start..start + 256];
                    if !src.iter().all(|x| x.abs() <= 65504.) {
                        return Err(invalid());
                    }
                    dst.reinterpret_cast_mut::<f16>()
                        .convert_from_f32_slice(src);
                }
                Ok(())
            })
            .map_err(|e| e.to_string())?;
            // Retain the ordinary Q8/Q4 cache for decode. Fresh FP32 V goes
            // directly to temporary Q8 rows without an intermediate Q4 decode.
            parallel(Some(team), kv, 272, |off, part| {
                for (i, dst) in part.as_chunks_mut::<272>().0.iter_mut().enumerate() {
                    let r = off / 272 + i;
                    let index = 2 * (r % tokens) + (r / tokens) % 2;
                    if r < tokens * 2 {
                        dst.copy_from_slice(&cells[index].key);
                    } else {
                        // SAFETY: each aligned row holds eight Q8_0 blocks. Cell
                        // packing validated the corresponding 256 input values.
                        unsafe {
                            fg_from_float(
                                Q8_0,
                                v[index * 256..].as_ptr(),
                                dst.as_mut_ptr().cast(),
                                256,
                            );
                        }
                    }
                }
                Ok(())
            })
            .map_err(|e| e.to_string())
        })
        .map_err(Error::other)?;
    parallel(Some(team), out, 4096, |off, part| {
        raw[off..off + part.len()]
            .reinterpret_cast::<f16>()
            .convert_to_f32_slice(part);
        if !part.iter().all(|x| x.is_finite()) {
            return Err(invalid());
        }
        Ok(())
    })
}

#[derive(Default)]
struct Selection {
    ids: Vec<usize>,
    scored: Vec<(usize, f32)>,
}
impl Default for Index {
    fn default() -> Self {
        Self {
            recent: Box::new([[0.; 128]; 9]),
            keys: vec![],
            pending: [0.; 128],
        }
    }
}
struct Index {
    recent: Box<[[f32; 128]; 9]>,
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
        self.recent[pos % 9] = self.pending;
        Ok(())
    }
}
#[cfg(target_arch = "aarch64")]
fn pool_dots(q: &[[f32; 4]; 128], key: &[f16; 128]) -> [f32; 4] {
    unsafe extern "C" {
        fn fitq_pool4(q: *const f32, k: *const f16, out: *mut f32);
    }
    let mut sums = [0.; 4];
    // SAFETY: fixed arrays supply all 128 four-lane queries, 128 half
    // elements and four disjoint output floats. Loads permit unaligned data.
    unsafe { fitq_pool4(q.as_ptr().cast(), key.as_ptr(), sums.as_mut_ptr()) }
    sums
}
impl Selection {
    fn select(
        &mut self,
        pos: usize,
        proj: &mut [f32],
        keys: &[[f16; 128]],
        qn: &[f32],
        team: Option<&crate::fitq_experts::CpuTeam<'_>>,
    ) -> Result<()> {
        // Later keys from the same ubatch must never enter this causal prefix.
        let keys = &keys[..(pos + 1) / 4];
        let queries = &mut proj[..512];
        self.ids.clear();
        if keys.len() <= 512 {
            self.ids.extend(0..=pos);
            return Ok(());
        }
        let q = queries.as_chunks_mut::<128>().0;
        for row in &mut *q {
            rms(row, qn);
            rope(row, pos)
        }
        let scored = &mut self.scored;
        scored.resize(keys.len(), (0, 0.));
        #[cfg(target_arch = "aarch64")]
        let transposed: [[f32; 4]; 128] = std::array::from_fn(|i| std::array::from_fn(|h| q[h][i]));
        parallel(team, scored, 128, |off, part| {
            for (i, dst) in part.iter_mut().enumerate() {
                let id = off + i;
                #[cfg(target_arch = "aarch64")]
                let dots = pool_dots(&transposed, &keys[id]);
                #[cfg(not(target_arch = "aarch64"))]
                let dots: [f32; 4] = {
                    let key = keys[id].map(f16::to_f32);
                    std::array::from_fn(|h| dot(&q[h], &key))
                };
                *dst = (
                    id,
                    dots.into_iter().map(|x| x.max(0.) / 128f32.sqrt()).sum(),
                );
            }
            Ok(())
        })?;
        scored.select_nth_unstable_by(512, |(i, a), (j, b)| b.total_cmp(a).then(i.cmp(j)));
        scored.truncate(512);
        scored.sort_unstable_by_key(|&(i, _)| i);
        self.ids.extend(
            scored
                .iter()
                .copied()
                .flat_map(|(id, _)| 4 * id..4 * id + 4)
                .chain(4 * keys.len()..=pos),
        );
        Ok(())
    }
}
// Pooled IDs always name complete consecutive groups of four followed
// by at most three tail tokens. Transpose K once for ordered four-way dots.
struct Block {
    k: [[f32; 4]; 256],
    v: [[f32; 256]; 4],
}
thread_local! {
    static BLOCKS:std::cell::RefCell<Vec<Block>>=const{std::cell::RefCell::new(Vec::new())};
    static PICKS:std::cell::RefCell<Vec<Selection>>=const{std::cell::RefCell::new(Vec::new())};
}
impl Block {
    // Each cell holds eight ggml Q8_0 and Q4_0 blocks. Expand the four
    // keys straight into QK lane order, without four temporary FP32 rows.
    fn read(&mut self, cells: &[Cell], kv: usize, base: usize) -> Result<()> {
        if base + 3 * kv >= cells.len() {
            return self.read_rows(cells, kv, base);
        }
        let group: [&Cell; 4] = std::array::from_fn(|i| &cells[base + i * kv]);
        for (b, keys) in self.k.as_chunks_mut::<32>().0.iter_mut().enumerate() {
            let blocks = group.map(|c| &c.key.as_chunks::<34>().0[b]);
            let scales = blocks.map(|q| f16::from_le_bytes([q[0], q[1]]).to_f32());
            for (j, k) in keys.iter_mut().enumerate() {
                *k = std::array::from_fn(|h| (blocks[h][j + 2] as i8) as f32 * scales[h]);
            }
        }
        for (v, c) in self.v.iter_mut().zip(group) {
            for (dst, q) in v
                .as_chunks_mut::<32>()
                .0
                .iter_mut()
                .zip(c.value.as_chunks::<18>().0)
            {
                let d = f16::from_le_bytes([q[0], q[1]]).to_f32();
                for i in 0..16 {
                    dst[i] = ((q[i + 2] & 15) as i32 - 8) as f32 * d;
                    dst[i + 16] = ((q[i + 2] >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        Ok(())
    }
    fn read_rows(&mut self, cells: &[Cell], kv: usize, base: usize) -> Result<()> {
        let mut key = [0.; 256];
        for lane in 0..4 {
            if let Some(cell) = cells.get(base + lane * kv) {
                cell.unpack(&mut key, &mut self.v[lane])?;
                for (dst, x) in self.k.iter_mut().zip(key) {
                    dst[lane] = x;
                }
            }
        }
        Ok(())
    }
}

fn attend(
    query: &[f32],
    y: &mut [f32],
    ids: &[usize],
    blocks: &[Block],
    dense: bool,
    kv: usize,
) -> Result<()> {
    attention::<true>(query, y, ids, blocks, dense, kv)
}

fn attention<const NATIVE: bool>(
    query: &[f32],
    y: &mut [f32],
    ids: &[usize],
    blocks: &[Block],
    dense: bool,
    kv: usize,
) -> Result<()> {
    thread_local! {
        static SCORES:std::cell::RefCell<[[f32;2052];4]>=const{std::cell::RefCell::new([[0.;2052];4])};
    }
    let heads = y.len() / 256;
    let index = |i: usize| if dense { ids[i * 4] / 4 } else { i };
    SCORES.with_borrow_mut(|scores| {
        for i in 0..ids.len().div_ceil(4) {
            let k = &blocks[index(i) * kv].k;
            let mut dots = [[0.; 4]; 4];
            #[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "macos")))]
            if NATIVE && heads == 1 {
                unsafe extern "C" {
                    fn fitq_qk1(q: *const f32, k: *const f32, dst: *mut f32);
                }
                // SAFETY: 256 query elements, 256 transposed keys of four lanes and four output lanes.
                unsafe {
                    fitq_qk1(
                        query[..256].as_ptr(),
                        k.as_ptr().cast(),
                        dots[0].as_mut_ptr(),
                    )
                }
            } else if NATIVE && heads == 4 {
                unsafe extern "C" {
                    fn fitq_qk4(q: *const f32, k: *const f32, dst: *mut f32);
                }
                // SAFETY: four 512-float heads, 256x4 transposed keys
                // and 16 writable result lanes, each in separate storage.
                unsafe {
                    fitq_qk4(
                        query[..2048].as_ptr(),
                        k.as_ptr().cast(),
                        dots.as_mut_ptr().cast(),
                    );
                }
            }
            if !NATIVE
                || !matches!(heads, 1 | 4)
                || !cfg!(all(
                    target_arch = "aarch64",
                    any(target_os = "linux", target_os = "macos")
                ))
            {
                for (dst, q) in dots.iter_mut().zip(query.as_chunks::<512>().0.iter()) {
                    for (&q, key) in q.iter().zip(k) {
                        for lane in 0..4 {
                            dst[lane] += q * key[lane];
                        }
                    }
                }
            }
            for (dst, dot) in scores.iter_mut().zip(dots).take(heads) {
                dst[i * 4..][..4].copy_from_slice(&dot.map(|x| x / 16.));
            }
        }
        for scores in &mut scores[..heads] {
            let scores = &mut scores[..ids.len()];
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for a in scores.iter_mut() {
                *a = (*a - max).exp();
            }
            let sum = scores.iter().sum::<f32>();
            if !sum.is_finite() || sum <= 0. {
                return Err(invalid());
            }
            for a in scores {
                *a /= sum;
            }
        }
        y.fill(0.);
        for i in 0..ids.len().div_ceil(4) {
            #[cfg(all(target_arch = "aarch64", any(target_os = "linux", target_os = "macos")))]
            if NATIVE && heads == 1 {
                unsafe extern "C" {
                    fn fitq_pv1(y: *mut f32, v: *const f32, p: *const f32, rows: usize);
                }
                // SAFETY: one 256-element output, four allocated value rows
                // and a padded score tile. Only live lanes contribute.
                unsafe {
                    fitq_pv1(
                        y[..256].as_mut_ptr(),
                        blocks[index(i) * kv].v.as_ptr().cast(),
                        scores[0][4 * i..][..4].as_ptr(),
                        (ids.len() - 4 * i).min(4),
                    )
                }
                continue;
            } else if NATIVE && heads == 4 && ids.len() - 4 * i >= 4 {
                unsafe extern "C" {
                    fn fitq_pv4(y: *mut f32, v: *const f32, p: *const f32);
                }
                let probs: [[f32; 4]; 4] =
                    std::array::from_fn(|h| scores[h][4 * i..][..4].try_into().unwrap());
                // SAFETY: four disjoint 256-float output rows, four full
                // value rows, and a complete 4x4 probability tile.
                unsafe {
                    fitq_pv4(
                        y[..1024].as_mut_ptr(),
                        blocks[index(i) * kv].v.as_ptr().cast(),
                        probs.as_ptr().cast(),
                    );
                }
                continue;
            }
            for (lane, v) in blocks[index(i) * kv]
                .v
                .iter()
                .take(ids.len() - 4 * i)
                .enumerate()
            {
                for (dst, score) in y.as_chunks_mut::<256>().0.iter_mut().zip(scores.iter()) {
                    let p = score[4 * i + lane];
                    for (a, b) in dst.iter_mut().zip(v) {
                        *a += p * b;
                    }
                }
            }
        }
        for (dst, head) in y
            .as_chunks_mut::<256>()
            .0
            .iter_mut()
            .zip(query.as_chunks::<512>().0.iter())
        {
            for (z, g) in dst.iter_mut().zip(&head[256..]) {
                *z *= sigmoid(*g);
            }
        }
        Ok::<_, Error>(())
    })?;
    Ok(())
}
fn append_cells(
    team: Option<&crate::fitq_experts::CpuTeam<'_>>,
    cells: &mut Vec<Cell>,
    kv: usize,
    kn: &[f32],
    k: &mut [f32],
    v: &[f32],
) -> Result<()> {
    let first = cells.len() / kv;
    let keys = k.as_chunks_mut::<256>().0;
    let values = v.as_chunks::<256>().0;
    let Some(team) = team.filter(|_| keys.len() >= 16 * kv) else {
        for (i, (key, val)) in keys.iter_mut().zip(values).enumerate() {
            rms(key, kn);
            rope(key, first + i / kv);
            cells.push(Cell::pack(key, val)?);
        }
        return Ok(());
    };
    let start = cells.len();
    cells.resize_with(start + keys.len(), || Cell {
        key: [0; 272],
        value: [0; 144],
    });
    parallel(Some(team), &mut cells[start..], kv, |off, part| {
        for (j, cell) in part.iter_mut().enumerate() {
            let i = off + j;
            let mut key = keys[i];
            rms(&mut key, kn);
            rope(&mut key, first + i / kv);
            *cell = Cell::pack(&key, &values[i])?;
        }
        Ok(())
    })
}

#[cfg(all(test, target_arch = "aarch64"))]
#[test]
fn parallel_pack_matches_serial_at_nonzero_position() {
    let cpus = sched::online_allowed_cpus();
    let pool = sched::Pool::new(&cpus[..cpus.len().min(3)], std::time::Duration::ZERO).unwrap();
    let team = crate::fitq_experts::CpuTeam::for_test(&pool);
    let mut serial = Vec::new();
    let mut parallel = Vec::new();
    for tokens in [3, 16, 33, 128] {
        let mut keys: Vec<_> = (0..tokens * 2 * 256)
            .map(|i| ((i * 71 % 137) as f32 - 68.) / 73.)
            .collect();
        let values: Vec<_> = keys.iter().rev().copied().collect();
        append_cells(None, &mut serial, 2, &[1.; 256], &mut keys.clone(), &values).unwrap();
        append_cells(
            Some(&team),
            &mut parallel,
            2,
            &[1.; 256],
            &mut keys,
            &values,
        )
        .unwrap();
        assert_eq!(serial.len(), parallel.len());
        for (a, b) in serial.iter().zip(&parallel) {
            assert_eq!(a.key, b.key);
            assert_eq!(a.value, b.value);
        }
    }
}
#[derive(Default)]
pub(super) struct Bank {
    index: Index,
    cells: Vec<Cell>,
}
pub(super) struct Qsa<'a> {
    q: Linear<'a>,
    pub(super) k: Linear<'a>,
    v: Linear<'a>,
    out: Linear<'a>,
    qn: Vec<f32>,
    kn: Vec<f32>,
    index: Index,
    iqk: Linear<'a>,
    iqn: Vec<f32>,
    ikn: Vec<f32>,
    cells: Vec<Cell>,
    s: Shape,
}
impl<'a> Qsa<'a> {
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    pub(super) fn projections(&mut self) -> [&mut Linear<'a>; 5] {
        [
            &mut self.q,
            &mut self.k,
            &mut self.v,
            &mut self.out,
            &mut self.iqk,
        ]
    }

    pub(super) fn exchange(&mut self, bank: &mut Bank) {
        std::mem::swap(&mut self.index, &mut bank.index);
        std::mem::swap(&mut self.cells, &mut bank.cells);
    }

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
                recent: Box::new([[0.; 128]; 9]),
                keys: Vec::new(),
                pending: [0.; 128],
            },
            iqk: mat("indexer.index_qk", s.d, 640)?,
            iqn: gamma(v, &format!("{p}.indexer.q_layernorm.weight"), &[128])?,
            ikn: gamma(v, &format!("{p}.indexer.k_layernorm.weight"), &[128])?,
            cells: Vec::new(),
            s,
        })
    }
    #[cfg(all(test, target_arch = "aarch64"))]
    pub(super) fn len(&self) -> usize {
        self.cells.len() / self.s.kv
    }
    pub(super) fn mark(&self) -> [f32; 128] {
        self.index.pending
    }
    // Only immediately after a burst of at most nine rows.
    pub(super) fn truncate_recent(&mut self, pos: usize) {
        self.rewind(pos, self.index.recent[(pos - 1) % 9]);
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
    fn prime_projections(
        &self,
        exec: &mut Executor<'_, '_>,
        x: &[f32],
    ) -> Result<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
        let turbo = matches!(exec, Executor::HybridQFloat(..));
        #[cfg(all(feature = "npu-prefill", target_arch = "aarch64", target_os = "linux"))]
        if let (
            Some((_, Some(i))),
            Executor::Hybrid(team, stage) | Executor::HybridQFloat(team, stage, _),
        ) = (&self.k.panel, &mut *exec)
        {
            let rows = x.len() / self.k.k;
            // Exact HVX pads short bursts to 32 rows. The ordered CPU panel won
            // on v73 even at 512 rows. Keep device parity testing opt-in.
            static EXACT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let hmx = turbo && rows >= 32;
            if (6..=LIMIT / 4).contains(&rows)
                && (hmx
                    || *EXACT.get_or_init(|| {
                        std::env::var("OXE_FITQ_MTP_KEY_EXACT_NPU").as_deref() == Ok("1")
                    }))
            {
                let mut k = vec![0.; rows * self.k.n];
                if hmx {
                    submit_hmx(team, stage, *i, rows, x)?;
                } else {
                    stage
                        .submit_bf16(*i, rows, x, oxn::bf16::Mode::Exact)
                        .map_err(Error::other)?;
                }
                let mut cpu = Executor::CpuTeam(team);
                let other = self
                    .v
                    .run(&mut cpu, x)
                    .and_then(|v| self.iqk.run(&mut cpu, x).map(|index| (v, index)));
                finish_bf16(team, stage, &mut k)?;
                let (v, index) = other?;
                return Ok((k, v, index));
            }
        }
        Ok((
            self.k.run(exec, x)?,
            self.v.run(exec, x)?,
            self.iqk.run(exec, x)?,
        ))
    }
    /// Prompt catch-up for the draft layer needs only KV and pooled index keys.
    pub(super) fn prime(&mut self, exec: &mut Executor<'_, '_>, x: &[f32]) -> Result<()> {
        let (mut k, v, index) = self.prime_projections(exec, x)?;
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
    pub(super) fn run(
        &mut self,
        exec: &mut Executor<'_, '_>,
        x: &[f32],
        [q, k, v, index, out, result]: &mut [Vec<f32>; 6],
    ) -> Result<()> {
        let _timer = Timer::start(1);
        let tokens = x.len() / self.s.d;
        self.reserve(tokens)?;
        project_group(
            exec,
            x,
            [&self.q, &self.k, &self.v, &self.iqk],
            [q, k, v, index],
        )?;
        let kv = self.s.kv;
        let first = self.cells.len() / kv;
        let row = self.s.heads * 256;
        let group = self.s.heads / kv;
        out.resize(tokens * row, 0.);
        for (t, idx) in index.as_chunks::<640>().0.iter().enumerate() {
            self.index.append(first + t, &idx[512..], &self.ikn)?;
        }
        let team = exec.team();
        parallel(team, q, row * 2, |off, part| {
            for (i, head) in part.as_chunks_mut::<512>().0.iter_mut().enumerate() {
                rms(&mut head[..256], &self.qn);
                rope(&mut head[..256], first + off / (2 * row) + i / self.s.heads);
            }
            Ok(())
        })?;
        append_cells(team, &mut self.cells, kv, &self.kn, k, v)?;
        // Only the initial ubatch has fresh V for every key. Above 512
        // complete four-token pools the model also requires sparse selection.
        #[cfg(all(feature = "npu-prefill", target_os = "linux", target_arch = "aarch64"))]
        if first == 0
            && (64..=2048).contains(&tokens)
            && tokens.is_multiple_of(64)
            && kv == 2
            && group == 8
            && q8_prompt_enabled()
        {
            if let Executor::HybridQFloat(team, stage, _) = exec {
                q8_prompt(stage, team, &self.cells, q, v, out)?;
                return self.out.run_into(exec, out, result);
            }
        }
        // Bound the dense working set to 16 MiB. Beyond that, unpack only
        // selected pools, keeping the cost independent of context length.
        let dense = first + tokens <= 4096 && (tokens > 1 || first < 2051);
        PICKS.with_borrow_mut(|picks| {
            BLOCKS.with_borrow_mut(|blocks| {
                // Sparse selection can score up to 262144 pools per token.
                // Limit those score lists and expanded KV to eight queries.
                const POOLS: usize = 513;
                let chunk = if dense { 128 } else { 8 };
                picks.resize_with(chunk.min(tokens), Selection::default);
                let mut ready = 0;
                for start in (0..tokens).step_by(chunk) {
                    let end = tokens.min(start + chunk);
                    let sel = &mut picks[..end - start];
                    parallel(team, sel, 1, |off, part| {
                        for (j, pick) in part.iter_mut().enumerate() {
                            let t = start + off + j;
                            let mut proj = [0.; 512];
                            proj.copy_from_slice(&index[t * 640..][..512]);
                            // A single item runs inline. Never nest pool dispatch.
                            let inner = if end - start == 1 { team } else { None };
                            pick.select(first + t, &mut proj, &self.index.keys, &self.iqn, inner)?;
                        }
                        Ok(())
                    })?;
                    let count = if dense {
                        (first + end).div_ceil(4)
                    } else {
                        sel.len() * POOLS
                    };
                    blocks.resize_with(count * kv, || Block {
                        k: [[0.; 4]; 256],
                        v: [[0.; 256]; 4],
                    });
                    // Interleave KV heads so extending the prefix keeps previous blocks valid.
                    parallel(team, &mut blocks[ready * kv..], 8, |off, part| {
                        for (i, b) in part.iter_mut().enumerate() {
                            let r = ready * kv + off + i;
                            let id = if dense {
                                r / kv * 4
                            } else {
                                let pool = r / kv;
                                let Some(&id) = sel[pool / POOLS].ids.get(pool % POOLS * 4) else {
                                    continue;
                                };
                                id
                            };
                            b.read(&self.cells, kv, id * kv + r % kv)?;
                        }
                        Ok(())
                    })?;
                    if dense {
                        ready = count;
                    }
                    let width = if group.is_multiple_of(4) { 4 } else { 1 };
                    parallel(
                        team,
                        &mut out[start * row..end * row],
                        width * 256,
                        |off, part| {
                            for (i, y) in part.chunks_exact_mut(width * 256).enumerate() {
                                let h = off / 256 + i * width;
                                let t = h / self.s.heads;
                                let base = start * row * 2 + h * 512;
                                attend(
                                    &q[base..][..width * 512],
                                    y,
                                    &sel[t].ids,
                                    &blocks[if dense { 0 } else { t * POOLS * kv }
                                        + h % self.s.heads / group..],
                                    dense,
                                    kv,
                                )?;
                            }
                            Ok(())
                        },
                    )?;
                }
                Ok::<_, Error>(())
            })
        })?;
        self.out.run_into(exec, out, result)
    }
}
#[test]
fn pool_ties_keep_lowest_and_tail() {
    let mut pick = Selection::default();
    pick.select(
        2052,
        &mut [0.; 512],
        &vec![[f16::ZERO; 128]; 520],
        &[1.; 128],
        None,
    )
    .unwrap();
    assert_eq!(pick.ids.len(), 2049);
    assert_eq!(pick.ids[2047..], [2047, 2052]);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn ordered_attention_sparse_tail_and_nan() {
    let sample = |i: usize| (i.wrapping_mul(539) % 101) as f32 / 43. - 1.;
    let cells: Vec<_> = (0..11)
        .map(|r| {
            Cell::pack(
                &std::array::from_fn(|i| sample(i + 17 * r)),
                &std::array::from_fn(|i| sample(13 * i + 19 * r)),
            )
            .unwrap()
        })
        .collect();
    let blocks: Vec<_> = (0..3)
        .map(|r| {
            let mut b = Block {
                k: [[0.; 4]; 256],
                v: [[0.; 256]; 4],
            };
            b.read(&cells, 1, r * 4).unwrap();
            b
        })
        .collect();
    let mut q: Vec<_> = (0..2048).map(sample).collect();
    for n in 4..=7 {
        let ids = &[0, 1, 2, 3, 8, 9, 10][..n];
        let mut one = [0.; 256];
        let mut scalar = [0.; 256];
        attend(&q[..512], &mut one, ids, &blocks, true, 1).unwrap();
        attention::<false>(&q[..512], &mut scalar, ids, &blocks, true, 1).unwrap();
        assert_eq!(one.map(f32::to_bits), scalar.map(f32::to_bits));
        let mut y = vec![0.; 1024];
        attend(&q, &mut y, ids, &blocks, true, 1).unwrap();
        for (head, actual) in q
            .as_chunks::<512>()
            .0
            .iter()
            .zip(y.as_chunks::<256>().0.iter())
        {
            let mut values = Vec::new();
            let mut scores = Vec::new();
            for &id in ids {
                let (mut k, mut v) = ([0.; 256], [0.; 256]);
                cells[id].unpack(&mut k, &mut v).unwrap();
                scores.push(dot(&head[..256], &k) / 16.);
                values.push(v);
            }
            let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            for a in &mut scores {
                *a = (*a - max).exp();
            }
            let sum = scores.iter().sum::<f32>();
            for (j, &a) in actual.iter().enumerate() {
                let z = scores
                    .iter()
                    .zip(&values)
                    .fold(0., |z, (p, v)| z + p / sum * v[j]);
                assert_eq!(a.to_bits(), (z * sigmoid(head[256 + j])).to_bits());
            }
        }
    }
    q[0] = f32::from_bits(0x7fc00001);
    assert!(attend(&q, &mut [0.; 1024], &[0], &blocks, true, 1).is_err());
    assert_eq!(fitq::counters::scalar_fallbacks(), 0);
}

#[cfg(target_arch = "aarch64")]
#[test]
#[ignore = "single-head attention timing, run in release mode"]
fn single_head_latency() {
    let blocks: Vec<_> = (0..512)
        .map(|i| Block {
            k: [[i as f32 / 1024.; 4]; 256],
            v: [[0.1; 256]; 4],
        })
        .collect();
    let ids: Vec<_> = (0..2048).collect();
    for native in [false, true] {
        let mut y = [0.; 256];
        let run = if native {
            attention::<true>
        } else {
            attention::<false>
        };
        let mut times = [std::time::Duration::ZERO; 101];
        for elapsed in &mut times {
            let start = std::time::Instant::now();
            run(&[0.125; 512], &mut y, &ids, &blocks, true, 1).unwrap();
            std::hint::black_box(&y);
            *elapsed = start.elapsed();
        }
        times.sort();
        eprintln!("one head, 2048 keys, native={native} {:?}", times[50]);
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod parity;

impl Qsa<'_> {
    pub(super) fn transfer(&mut self, io: &mut fitq::state::Transfer<'_>, n: usize) -> Result<()> {
        if io.loading() {
            self.reset();
            self.reserve(n)?;
            self.cells.resize_with(n * self.s.kv, || Cell {
                key: [0; 272],
                value: [0; 144],
            });
            self.index.keys.resize(n / 4, [f16::ZERO; 128]);
        }
        if self.cells.len() != n * self.s.kv || self.index.keys.len() != n / 4 {
            return Err(invalid());
        }
        for cell in &mut self.cells {
            io.bytes(&mut cell.key)?;
            io.bytes(&mut cell.value)?;
        }
        io.halves(self.index.keys.as_flattened_mut())?;
        io.floats(&mut self.index.pending)?;
        Ok(())
    }
}
