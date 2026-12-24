//! Strict QSA selection for branches with the same contiguous, fully visible prefix.
//! Pass only completed four-token pools. A pool straddling the fork belongs in
//! each private suffix. Tail tokens, attention and recurrent state stay with the caller.
//! Like fg_qsa_select_op, scores are backend-specific (serial scalar vs four NEON lanes).

#[path = "qsa_exact_prune.rs"]
pub mod qsa_exact_prune;
#[path = "qsa_precision.rs"]
pub mod qsa_precision;
use qsa_precision::Keys;

type Release<'a> = dyn FnMut(usize, &[SelectedPool]) + 'a;

const D: usize = 128;
const HEADS: usize = 4;
const TILE: usize = 8;
pub(crate) const MAX_BRANCHES: usize = 16;
pub(crate) const MAX_K: usize = 2048 / 4; // IDX_TOP_K / KPOOL

/// One row of pk_l, IEEE binary16 bits.
pub type PoolKey = [u16; D];
type Row = [f32; D];

/// Four heads, each containing four little-endian GGML Q8_0 blocks.
pub type Q8Query = [[[u8; 34]; D / 32]; HEADS];

#[cfg(qsa_asm)]
unsafe extern "C" {
    fn fg_w3_packed(keys: *const PoolKey, query: &Heads, out: &mut [f32; 4], scale: f32);
    fn fg_w3_scores(keys: *const Row, query: &Heads, out: *mut f32, scale: f32);
    fn fg_w3_upper(lo: &Row, query: &Heads, hi: &Row, scale: f32) -> f32;
    fn fg_w3_query_q8(src: &Q8Query, dst: &mut Heads);
}

#[cfg(qsa_asm)]
fn asm_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("OXE_ASM_KERNELS").is_none_or(|v| v != "off"))
}

fn expand_q8(src: &Q8Query, dst: &mut Heads) {
    #[cfg(qsa_asm)]
    if asm_enabled() {
        // SAFETY: fixed arrays cover 16 packed blocks and 512 f32 outputs.
        return unsafe { fg_w3_query_q8(src, dst) };
    }
    expand_q8_scalar(src, dst);
}

#[expect(clippy::chunks_exact_to_as_chunks)]
fn expand_q8_scalar(src: &Q8Query, dst: &mut Heads) {
    for (blocks, head) in src.iter().zip(dst) {
        for (block, row) in blocks.iter().zip(head.chunks_exact_mut(32)) {
            let d = crate::ffi::f16_to_f32(u16::from_le_bytes([block[0], block[1]]));
            for (v, &b) in row.iter_mut().zip(&block[2..]) {
                *v = (b as i8 as f32) * d;
            }
        }
    }
}

/// Match the graph build's query precision. For __ARM_FEATURE_FP16_FML
/// supply the same once-rounded binary16 query as the graph's qh.
/// Widening both halves before f32 FMA preserves that operation exactly.
#[derive(Clone, Copy)]
pub enum Query<'a> {
    F32(&'a [[f32; D]; HEADS]),
    F16(&'a [PoolKey; HEADS]),
    Q8_0(&'a Q8Query),
}

#[derive(Clone, Copy)]
pub struct Branch<'a> {
    pub query: Query<'a>,
    pub suffix: &'a [PoolKey],
    pub top_k: usize,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelectedPool {
    /// Local to this branch. Suffix IDs start at prefix.len().
    pub id: u32,
    pub score: f32,
}

/// Logical Indexer-K bytes only. Excludes queries, scratch and cache effects.
#[derive(Default, Debug, PartialEq, Eq)]
pub struct Traffic {
    pub shared_bytes: u64,
    pub independent_bytes: u64,
}

#[derive(Debug, PartialEq, Eq)]
pub enum ScanError {
    BranchCount,
    TopK,
    PoolCount,
    NonFiniteKey,
    Allocation,
}

/// Reusable scratch bounded by 8 widened rows, 16 queries and 2k candidates
/// per branch. No score buffer proportional to context length.
pub struct QsaSharedIndexScan {
    tile: Vec<Row>,
    lanes: Vec<Lane>,
    refinement: qsa_precision::Refinement,
}

struct Lane {
    query: [Row; HEADS],
    best: Vec<SelectedPool>,
    k: usize,
    tau: f32,
}

fn by_rank(a: &SelectedPool, b: &SelectedPool) -> std::cmp::Ordering {
    b.score.partial_cmp(&a.score).unwrap().then(a.id.cmp(&b.id))
}

impl Lane {
    fn score_tile(&mut self, rows: &[Row], base: usize) {
        let mut scores = [0.; TILE];
        score_rows(rows, &self.query, &mut scores[..rows.len()]);
        self.merge(&scores[..rows.len()], base);
    }

    fn merge(&mut self, scores: &[f32], base: usize) {
        for (i, &score) in scores.iter().enumerate() {
            if score > f32::NEG_INFINITY {
                self.best.push(SelectedPool {
                    id: (base + i) as u32, // combined pool count checked before scanning
                    score,
                });
                if self.best.len() == 2 * self.k {
                    self.reduce();
                }
            }
        }
    }

    fn reduce(&mut self) {
        if self.best.len() >= self.k {
            // Same strict ordering as fg_qsa_emit_from_scores. A discarded
            // pool already has k better competitors, even before the suffix.
            let (_, kth, _) = self.best.select_nth_unstable_by(self.k - 1, by_rank);
            self.tau = kth.score;
            self.best.truncate(self.k);
        }
    }
}

impl Default for QsaSharedIndexScan {
    fn default() -> Self {
        Self {
            tile: vec![[0.; D]; TILE],
            lanes: Vec::new(),
            refinement: Default::default(),
        }
    }
}

impl QsaSharedIndexScan {
    /// Score every supplied pool (including when all fit, so scores are available).
    /// Accepts 1..=16 branches and 1..=512 pools per selection.
    pub fn scan(
        &mut self,
        prefix: &[PoolKey],
        branches: &[Branch<'_>],
    ) -> Result<Traffic, ScanError> {
        self.run(
            &Keys::Plain(prefix.into()),
            branches,
            None,
            MAX_BRANCHES,
            None,
        )
    }

    fn run(
        &mut self,
        prefix: &Keys,
        branches: &[Branch<'_>],
        directory: Option<(&[qsa_exact_prune::Envelope], &[qsa_exact_prune::Envelope])>,
        limit: usize,
        release: Option<&mut Release<'_>>,
    ) -> Result<Traffic, ScanError> {
        self.refinement.reset(prefix, &self.lanes);
        if !(1..=limit).contains(&branches.len()) {
            return Err(ScanError::BranchCount);
        }
        for branch in branches {
            if !(1..=MAX_K).contains(&branch.top_k) {
                return Err(ScanError::TopK);
            }
            if prefix.len().saturating_add(branch.suffix.len()) > i32::MAX as usize {
                return Err(ScanError::PoolCount);
            }
        }
        self.lanes.resize_with(branches.len(), || Lane {
            query: [[0.; D]; HEADS],
            best: Vec::with_capacity(2 * MAX_K),
            k: 0,
            tau: f32::NEG_INFINITY,
        });
        for (lane, branch) in self.lanes.iter_mut().zip(branches) {
            lane.best.clear();
            lane.tau = f32::NEG_INFINITY;
            lane.k = branch.top_k;
            match branch.query {
                Query::F32(q) => lane.query.copy_from_slice(q),
                Query::Q8_0(q) => expand_q8(q, &mut lane.query),
                Query::F16(q) => widen(q, &mut lane.query),
            }
        }
        let mut traffic = Traffic::default();
        // Private competitors count toward exact rank, but are never paged
        // as shared IDs. Score them first when publishing certificates.
        let suffix_first = release.is_some();
        if suffix_first {
            for (b, branch) in branches.iter().enumerate() {
                self.stream(branch.suffix, prefix.len(), b..b + 1, &mut traffic);
            }
        }
        if let Some((blocks, parents)) = directory {
            self.prune(prefix, blocks, parents, &mut traffic, release);
        } else {
            self.exhaustive(prefix, &mut traffic);
        }
        for (b, branch) in branches.iter().enumerate() {
            if !suffix_first {
                self.stream(branch.suffix, prefix.len(), b..b + 1, &mut traffic);
            }
            let lane = &mut self.lanes[b];
            lane.reduce();
            lane.best.sort_unstable_by_key(|p| p.id);
        }
        self.refinement.finish(prefix);
        Ok(traffic)
    }

    /// Winners in ascending pool order from the last successful scan.
    pub fn selected(&self, branch: usize) -> Option<&[SelectedPool]> {
        self.lanes.get(branch).map(|lane| lane.best.as_slice())
    }

    #[cfg_attr(qsa_asm, expect(clippy::chunks_exact_to_as_chunks))]
    fn stream(
        &mut self,
        keys: &[PoolKey],
        mut base: usize,
        range: std::ops::Range<usize>,
        traffic: &mut Traffic,
    ) {
        let lanes = &mut self.lanes[range];
        let bytes = std::mem::size_of_val(keys) as u64;
        traffic.shared_bytes += bytes;
        traffic.independent_bytes += bytes * lanes.len() as u64;
        #[cfg(qsa_asm)]
        let keys = if lanes.len() == 1 && asm_enabled() {
            let lane = &mut lanes[0];
            let mut chunks = keys.chunks_exact(4);
            for chunk in &mut chunks {
                let mut scores = [0.; 4];
                // SAFETY: four complete binary16 rows and a separate four-score output.
                unsafe {
                    fg_w3_packed(
                        chunk.as_ptr(),
                        &lane.query,
                        &mut scores,
                        1. / (D as f32).sqrt(),
                    );
                }
                lane.merge(&scores, base);
                base += 4;
            }
            chunks.remainder()
        } else {
            keys
        };
        stream_tiles(keys, &mut self.tile, |chunk, rows| {
            for lane in &mut *lanes {
                lane.score_tile(rows, base);
            }
            base += chunk.len();
        });
    }
}

fn stream_tiles(keys: &[PoolKey], tile: &mut [Row], mut visit: impl FnMut(&[PoolKey], &[Row])) {
    for chunk in keys.chunks(TILE) {
        let rows = &mut tile[..chunk.len()];
        widen(chunk, rows);
        visit(chunk, rows);
    }
}

#[cfg_attr(qsa_asm, expect(clippy::chunks_exact_to_as_chunks))]
fn score_rows(rows: &[Row], query: &Heads, out: &mut [f32]) {
    assert_eq!(rows.len(), out.len());
    #[cfg(qsa_asm)]
    let start = if asm_enabled() {
        for (keys, dst) in rows.chunks_exact(4).zip(out.chunks_exact_mut(4)) {
            // SAFETY: four complete rows, four heads and four disjoint outputs.
            unsafe {
                fg_w3_scores(
                    keys.as_ptr(),
                    query,
                    dst.as_mut_ptr(),
                    1. / (D as f32).sqrt(),
                )
            };
        }
        rows.len() & !3
    } else {
        0
    };
    #[cfg(not(qsa_asm))]
    let start = 0;
    for (key, slot) in rows[start..].iter().zip(&mut out[start..]) {
        *slot = score(key, query);
    }
}

#[inline]
fn score(key: &Row, query: &Heads) -> f32 {
    score_heads([key; HEADS], query)
}

// The graph merges worker stripes with masked and private scores before global top-k.
const GRAPH_SLOTS: usize = 25;
type Heads = [Row; HEADS];

thread_local! {
    static GRAPH_SCRATCH: std::cell::RefCell<(Vec<Row>, Vec<Heads>)> =
        std::cell::RefCell::new((vec![[0.; D]; TILE], Vec::new()));
}

/// # Safety
/// fg_qsa_select_op supplies count packed keys and branches pointers to
/// contiguous [4][128] queries (binary16 bits or f32) and disjoint writable
/// score stripes of length count. Inputs remain immutable until return.
/// A non-null directory is exclusive to this worker, covers count/BLOCK
/// aligned complete blocks, and is invalidated on any change to those keys.
#[no_mangle]
unsafe extern "C" fn fg_qsa_shared_scores(
    keys: *const PoolKey,
    count: usize,
    queries: *const *const std::ffi::c_void,
    half: bool,
    scores: *const *mut f32,
    branches: usize,
    directory: *mut qsa_exact_prune::Envelope,
    k: usize,
) -> bool {
    if !(1..=GRAPH_SLOTS).contains(&branches) || count == 0 || count > i32::MAX as usize {
        return false;
    }
    // SAFETY: the graph checks the tensor strides, row mapping and extent.
    // Only borrow this worker's columns, never the intervening score memory.
    let keys = unsafe { std::slice::from_raw_parts(keys, count) };
    let queries = unsafe { std::slice::from_raw_parts(queries, branches) };
    let scores = unsafe { std::slice::from_raw_parts(scores, branches) };
    if !directory.is_null() {
        // SAFETY: all buffers and the directory follow the contract above.
        return unsafe { qsa_exact_prune::graph(keys, queries, half, scores, directory, k) };
    }
    if branches == 1 {
        return false;
    }
    GRAPH_SCRATCH.with(|scratch| {
        let mut scratch = scratch.borrow_mut();
        let (tile, heads) = &mut *scratch;
        heads.resize(branches, [[0.; D]; HEADS]);
        for (&q, dst) in queries.iter().zip(heads.iter_mut()) {
            // SAFETY: the FML build passes its rounded qh, other builds pass F32.
            if half {
                widen(unsafe { &*q.cast::<[PoolKey; HEADS]>() }, dst);
            } else {
                dst.copy_from_slice(unsafe { &*q.cast::<Heads>() });
            }
        }
        let mut offset = 0;
        stream_tiles(keys, tile, |_, rows| {
            for (query, &out) in heads.iter().zip(scores) {
                // SAFETY: offset + rows.len() <= count, disjoint worker/branch stripes.
                let dst = unsafe { std::slice::from_raw_parts_mut(out.add(offset), rows.len()) };
                score_rows(rows, query, dst);
            }
            offset += rows.len();
        });
    });
    true
}

#[cfg(not(target_arch = "aarch64"))]
fn widen(src: &[PoolKey], dst: &mut [Row]) {
    for (key, row) in src.iter().zip(dst) {
        for (&h, x) in key.iter().zip(row) {
            *x = crate::ffi::f16_to_f32(h);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn score_heads(keys: [&Row; HEADS], query: &Heads) -> f32 {
    let scale = 1.0 / (D as f32).sqrt();
    let mut sum = 0.;
    for (head, key) in query.iter().zip(keys) {
        let mut dot = 0.;
        for i in 0..D {
            dot += head[i] * key[i];
        }
        if dot > 0. {
            sum += dot * scale;
        }
    }
    sum
}

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[cfg(target_arch = "aarch64")]
#[expect(clippy::chunks_exact_to_as_chunks)]
fn widen(src: &[PoolKey], dst: &mut [Row]) {
    for (key, row) in src.iter().zip(dst) {
        for (h, x) in key.chunks_exact(4).zip(row.chunks_exact_mut(4)) {
            // SAFETY: AArch64 NEON, exactly four readable/writable lanes.
            unsafe {
                let halves = vreinterpret_f16_u16(vld1_u16(h.as_ptr()));
                vst1q_f32(x.as_mut_ptr(), vcvt_f32_f16(halves));
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn score_heads(keys: [&Row; HEADS], query: &Heads) -> f32 {
    // SAFETY: NEON on the supported AArch64 target. All rows have D elements
    // and D is divisible by four, so each load stays inside its row.
    unsafe {
        let zero = vdupq_n_f32(0.);
        let mut a = [zero; HEADS];
        for i in (0..D).step_by(4) {
            for h in 0..HEADS {
                let k = vld1q_f32(keys[h][i..].as_ptr());
                a[h] = vfmaq_f32(a[h], k, vld1q_f32(query[h][i..].as_ptr()));
            }
        }
        let dots = vpaddq_f32(vpaddq_f32(a[0], a[1]), vpaddq_f32(a[2], a[3]));
        vaddvq_f32(vmulq_n_f32(vmaxq_f32(dots, zero), 1. / (D as f32).sqrt()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffi::f16_to_f32;

    // Independent single-query scan. Materialize and stable-sort all candidates
    // so ties retain input order, without sharing the production selector.
    fn reference(prefix: &[PoolKey], branch: Branch<'_>) -> Vec<(u32, u32)> {
        let query = match branch.query {
            Query::F32(q) => *q,
            Query::Q8_0(q) => {
                let mut heads = [[0.; D]; HEADS];
                expand_q8_scalar(q, &mut heads);
                heads
            }
            Query::F16(q) => q.map(|head| head.map(f16_to_f32)),
        };
        let scale = 1.0 / 128.0_f32.sqrt();
        let mut all = Vec::new();
        for (id, key) in prefix.iter().chain(branch.suffix).enumerate() {
            let x = key.map(f16_to_f32);
            #[cfg(not(target_arch = "aarch64"))]
            let s = query
                .iter()
                .map(|head| {
                    head.iter()
                        .zip(x.iter())
                        .map(|(a, b)| a * b)
                        .sum::<f32>()
                        .max(0.)
                        * scale
                })
                .sum::<f32>();
            #[cfg(target_arch = "aarch64")]
            let s = {
                let pair_sum = |a: [f32; 4]| (a[0] + a[1]) + (a[2] + a[3]);
                let heads = std::array::from_fn(|h| {
                    let dots = std::array::from_fn(|lane| {
                        (lane..128)
                            .step_by(4)
                            .fold(0., |acc, i| x[i].mul_add(query[h][i], acc))
                    });
                    pair_sum(dots).max(0.) * scale
                });
                pair_sum(heads)
            };
            all.push((id as u32, s));
        }
        all.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        all.truncate(branch.top_k);
        all.sort_unstable_by_key(|p| p.0);
        all.into_iter().map(|(id, s)| (id, s.to_bits())).collect()
    }

    fn bits(scan: &QsaSharedIndexScan, b: usize) -> Vec<(u32, u32)> {
        scan.selected(b)
            .unwrap()
            .iter()
            .map(|p| (p.id, p.score.to_bits()))
            .collect()
    }

    fn keys(n: usize) -> Vec<PoolKey> {
        let mut state = 123_u32;
        (0..n)
            .map(|_| {
                std::array::from_fn(|_| {
                    state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                    ((state >> 16) as u16 & 0x8fff) | 0x3000
                })
            })
            .collect()
    }

    #[test]
    fn q8_expansion_matches_every_signed_byte() {
        for scale in [0_u16, 0x8000, 1, 0x3555, 0xbc00, 0x7bff] {
            let mut src = [[[0; 34]; 4]; HEADS];
            for (i, block) in src.iter_mut().flatten().enumerate() {
                block[..2].copy_from_slice(&scale.to_le_bytes());
                for (j, b) in block[2..].iter_mut().enumerate() {
                    *b = (i * 32 + j) as u8;
                }
            }
            let mut expected = [[0.; D]; HEADS];
            let mut actual = expected;
            expand_q8_scalar(&src, &mut expected);
            expand_q8(&src, &mut actual);
            assert_eq!(
                actual.map(|x| x.map(f32::to_bits)),
                expected.map(|x| x.map(f32::to_bits))
            );
        }
    }

    #[test]
    fn packed_queries_all_lane_counts() {
        let prefix = keys(263);
        let packed: Vec<Q8Query> = (0..16)
            .map(|b| {
                std::array::from_fn(|h| {
                    std::array::from_fn(|j| {
                        std::array::from_fn(|i| match i {
                            0 => b,
                            1 => 0x34 + j as u8,
                            _ => (i * 17 + h * 31 + b as usize) as u8,
                        })
                    })
                })
            })
            .collect();
        let index = qsa_exact_prune::ExactPrefix::new(&prefix).unwrap();
        let mut scan = QsaSharedIndexScan::default();
        for n in 1..=16 {
            let branches: Vec<_> = packed[..n]
                .iter()
                .map(|q| Branch {
                    query: Query::Q8_0(q),
                    suffix: &[],
                    top_k: 17,
                })
                .collect();
            index.scan(&mut scan, &branches).unwrap();
            for (i, &branch) in branches.iter().enumerate() {
                assert_eq!(bits(&scan, i), reference(&prefix, branch));
            }
        }
    }

    #[test]
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn graph_stripes_match_independent_scores() {
        let data = keys(4 * GRAPH_SLOTS + 37);
        let prefix = &data[4 * GRAPH_SLOTS..];
        let full: Vec<Heads> = data
            .chunks_exact(4)
            .map(|q| std::array::from_fn(|h| q[h].map(|x| f16_to_f32(x) * 1.017)))
            .collect();
        for half in [false, true] {
            let ptrs: Vec<*const std::ffi::c_void> = (0..GRAPH_SLOTS)
                .map(|b| {
                    if half {
                        data[4 * b].as_ptr().cast()
                    } else {
                        full[b].as_ptr().cast()
                    }
                })
                .collect();
            for n in [1, 2, 4, 16, GRAPH_SLOTS] {
                let mut rows = vec![vec![-1.; prefix.len() + 2]; n];
                for range in [0..13, 13..prefix.len()] {
                    let dst: Vec<_> = rows
                        .iter_mut()
                        .map(|r| r[1 + range.start..].as_mut_ptr())
                        .collect();
                    // SAFETY: the n output stripes are disjoint and the query
                    // buffers and key slices cover the entire call.
                    assert_eq!(
                        unsafe {
                            fg_qsa_shared_scores(
                                prefix[range.clone()].as_ptr(),
                                range.len(),
                                ptrs.as_ptr(),
                                half,
                                dst.as_ptr(),
                                n,
                                std::ptr::null_mut(),
                                0,
                            )
                        },
                        n >= 2
                    );
                }
                for (b, row) in rows.iter().enumerate() {
                    assert_eq!(row[0], -1.);
                    assert_eq!(row[prefix.len() + 1], -1.);
                    if n == 1 {
                        assert!(row.iter().all(|&x| x == -1.));
                        continue;
                    }
                    let query = if half {
                        Query::F16(data[4 * b..4 * b + 4].try_into().unwrap())
                    } else {
                        Query::F32(&full[b])
                    };
                    for (id, bits) in reference(
                        prefix,
                        Branch {
                            query,
                            suffix: &[],
                            top_k: MAX_K,
                        },
                    ) {
                        assert_eq!(row[1 + id as usize].to_bits(), bits);
                    }
                }
            }
        }
    }

    fn check_matrix(n: usize) {
        let suffix_len = n / 128;
        let data = keys(n + MAX_BRANCHES * suffix_len);
        let (prefix, suffixes) = data.split_at(n);
        let queries: Vec<[Row; HEADS]> = (0..MAX_BRANCHES)
            .map(|b| std::array::from_fn(|h| prefix[4 * b + h].map(|v| f16_to_f32(v) * 1.017)))
            .collect();
        let branches: Vec<_> = queries
            .iter()
            .enumerate()
            .map(|(b, q)| Branch {
                query: if b % 2 == 0 {
                    Query::F32(q)
                } else {
                    Query::F16(prefix[4 * b..4 * b + 4].try_into().unwrap())
                },
                suffix: &suffixes[b * suffix_len..(b + 1) * suffix_len],
                top_k: MAX_K,
            })
            .collect();
        let expected: Vec<_> = branches.iter().map(|&b| reference(prefix, b)).collect();
        let mut scan = QsaSharedIndexScan::default();
        for count in [1, 2, 4, 8, 16] {
            let traffic = scan.scan(prefix, &branches[..count]).unwrap();
            assert_eq!(
                traffic.shared_bytes,
                ((n + count * suffix_len) * 256) as u64
            );
            assert_eq!(
                traffic.independent_bytes,
                (count * (n + suffix_len) * 256) as u64
            );
            for (b, want) in expected.iter().take(count).enumerate() {
                assert_eq!(&bits(&scan, b), want, "N={n} B={count} branch={b}");
            }
            eprintln!("N={n} B={count} exact={} {traffic:?}", count * MAX_K);
        }
    }

    #[test]
    fn long_context_parity() {
        for n in [4096, 16384, 65536, 262144] {
            check_matrix(n);
        }
    }

    #[test]
    fn partial_tiles_and_mixed_queries() {
        check_matrix(1031);
    }

    #[test]
    fn ties_and_private_winners() {
        let q = [[1.; D]; HEADS];
        let prefix = [[0x3c00; D]; 19];
        let suffix = [[0x4000; D]; 2];
        let base = Branch {
            query: Query::F32(&q),
            suffix: &[],
            top_k: 3,
        };
        let branches = [
            base,
            Branch {
                suffix: &suffix,
                ..base
            },
            Branch { top_k: 1, ..base },
        ];
        let mut scan = QsaSharedIndexScan::default();
        scan.scan(&prefix, &branches).unwrap();
        for (b, ids) in [vec![0, 1, 2], vec![0, 19, 20], vec![0]].iter().enumerate() {
            let got = bits(&scan, b);
            assert_eq!(got, reference(&prefix, branches[b]));
            assert_eq!(&got.iter().map(|p| p.0).collect::<Vec<_>>(), ids);
        }
        scan.scan(&[], &branches[..2]).unwrap();
        assert_eq!(bits(&scan, 0), vec![]);
        assert_eq!(bits(&scan, 1), reference(&[], branches[1]));
        assert!(scan.selected(2).is_none());
    }

    #[test]
    fn bounds() {
        let mut scan = QsaSharedIndexScan::default();
        let branch = Branch {
            query: Query::F32(&[[0.; D]; HEADS]),
            suffix: &[],
            top_k: 1,
        };
        assert_eq!(scan.scan(&[], &[]), Err(ScanError::BranchCount));
        assert_eq!(scan.scan(&[], &[branch; 17]), Err(ScanError::BranchCount));
        for top_k in [0, MAX_K + 1] {
            assert_eq!(
                scan.scan(&[], &[Branch { top_k, ..branch }]),
                Err(ScanError::TopK)
            );
        }
    }

    #[test]
    #[ignore = "microbenchmark: run with --ignored --nocapture"]
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn prefix_microbench() {
        let prefix = keys(262144);
        let queries: Vec<_> = prefix
            .chunks_exact(4)
            .take(16)
            .map(|q| Branch {
                query: Query::F16(q.try_into().unwrap()),
                suffix: &[],
                top_k: MAX_K,
            })
            .collect();
        let mut scan = QsaSharedIndexScan::default();
        for count in [1, 2, 4, 8, 16] {
            let start = std::time::Instant::now();
            let traffic = scan.scan(&prefix, &queries[..count]).unwrap();
            let elapsed = start.elapsed();
            assert_eq!(traffic.shared_bytes, 64 << 20);
            assert_eq!(traffic.independent_bytes, (count as u64) * (64 << 20));
            let start = std::time::Instant::now();
            let mut single = QsaSharedIndexScan::default();
            let mut bytes = 0;
            for (b, branch) in queries[..count].iter().enumerate() {
                bytes += single
                    .scan(&prefix, std::slice::from_ref(branch))
                    .unwrap()
                    .shared_bytes;
                assert_eq!(bits(&scan, b), bits(&single, 0));
            }
            assert_eq!(traffic.independent_bytes, bytes);
            eprintln!(
                "B={count} {traffic:?} shared={elapsed:?} independent={:?}",
                start.elapsed()
            );
        }
    }
}
