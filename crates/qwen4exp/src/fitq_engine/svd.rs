//! Optional proposal-only heads from fitq-head-svd.py and fitq-head-plus.py.
//! Sampled decoding bypasses this module and always uses full probabilities.
use super::{invalid, Executor, FitqQwen4Engine, Result, Timer, QWEN};
use crate::fitq_experts::parallel;
use fitq::{
    activation::Activation128,
    code::CodeId,
    cpu::{Backend, Projection},
    descriptor::{MatrixPlan, TileOrder},
};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, io::Read, path::Path};

mod plus;
pub(super) enum Proposal {
    Legacy(DraftHead),
    Plus(plus::Plus),
}
impl Proposal {
    pub(super) fn propose(
        &self,
        exec: &Executor<'_, '_>,
        h: &[f32],
        output: &super::Linear<'_>,
        blocks: Option<usize>,
    ) -> Result<(usize, f32)> {
        match self {
            Self::Legacy(head) => head.propose(exec, h, output, blocks),
            Self::Plus(head) => match blocks {
                Some(b) => head.shortlist(exec, h, output, b),
                None => head
                    .winner(exec, h, output)
                    .map(|(id, _)| (id, f32::INFINITY)),
            },
        }
    }
}

const EXACT: usize = 8;
const N: usize = QWEN.vocab;
const D: usize = QWEN.d;

#[derive(Default)]
struct Scratch {
    out: Vec<f32>,
    peaks: Vec<(usize, f32)>,
    blocks: Vec<usize>,
    rows: Vec<Activation128>,
    scores: Vec<f32>,
}

thread_local! {
    static SCRATCH: RefCell<Scratch> = RefCell::default();
}

pub(super) struct DraftHead {
    rank: usize,
    exact: Vec<f32>,
    tail: Vec<f32>,
    signs: Vec<u8>,
    basis: Vec<f32>,
    scales: Vec<f32>,
    weights: Vec<u8>,
    rerank: bool,
}

impl FitqQwen4Engine<'_> {
    /// Only the plus format carries both certificate norms.
    pub fn has_plus_head(&self) -> bool {
        matches!(self.draft_head, Some(Proposal::Plus(_)))
    }

    /// Compare every held-out A8 winner with an exhaustive packed CPU head.
    pub fn audit_plus(
        &self,
        exec: &mut Executor<'_, '_>,
        hidden: &[f32],
    ) -> Result<(usize, usize)> {
        let Some(Proposal::Plus(head)) = &self.draft_head else {
            return Err(invalid());
        };
        if hidden.is_empty() || !hidden.len().is_multiple_of(D) {
            return Err(invalid());
        }
        let mut touched = 0;
        let mut misses = 0;
        for h in hidden.as_chunks::<D>().0 {
            let (id, count) = head.winner(exec, h, &self.output)?;
            let logits = self.output.run(exec, h)?;
            misses += usize::from(id != super::greedy(&logits)?);
            touched += count;
        }
        Ok((touched, misses))
    }
    /// Load a fixed-size 35B sidecar. Only greedy draft projections use it.
    pub fn load_draft_head(&mut self, path: &Path, rerank: bool) -> Result<()> {
        self.install_head(path, rerank, true)
    }
    /// Directory discovery must never activate experimental sidecars.
    pub fn load_discovered_head(&mut self, path: &Path) -> Result<()> {
        self.install_head(path, true, false)
    }
    fn install_head(&mut self, path: &Path, rerank: bool, explicit: bool) -> Result<()> {
        let key = self.head_digest.as_deref().ok_or_else(invalid)?;
        if (self.mtp.is_none() && self.companion.is_none())
            || !cfg!(target_endian = "little")
            || (rerank && !matches!(self.output.weight, super::Weight::Packed(_)))
        {
            return Err(invalid());
        }
        let mut file = std::fs::File::open(path)?;
        #[cfg(feature = "fitq-testkit")]
        if self.s.d == super::testkit::MINI.d && self.s.vocab == super::testkit::MINI.vocab {
            // The miniature has just one rotation block. Use the raw
            // low-rank proposal and verify against its packed target.
            self.draft_head = Some(Proposal::Legacy(DraftHead::read_for::<128, 128>(
                file, key,
            )?));
            return Ok(());
        }
        if self.s.d != D || self.s.vocab != N {
            return Err(invalid());
        }
        use std::io::Seek;
        let mut magic = [0; 9];
        file.read_exact(&mut magic)?;
        file.rewind()?;
        // A v2 key may also begin with '+'. Its fixed file lengths differ
        // from every supported plus geometry.
        let len = file.metadata()?.len();
        if &magic == b"FQSV2562+"
            && [256, 384].into_iter().any(|rank| {
                (8..=16).any(|exact| {
                    len == (81 + 4 * D * (rank + exact) + N * (rank + 4 * (exact + 4))) as u64
                })
            })
        {
            if !explicit {
                return Err(std::io::Error::other(
                    "experimental FQSV2562+ requires an explicit path",
                ));
            }
            if !matches!(self.output.weight, super::Weight::Packed(_)) {
                return Err(invalid());
            }
            self.draft_head = Some(Proposal::Plus(plus::Plus::read(file, key)?));
            return Ok(());
        }
        let mut head = DraftHead::read(&mut file, key)?;
        head.rerank = rerank;
        self.draft_head = Some(Proposal::Legacy(head));
        Ok(())
    }
}
impl DraftHead {
    fn read(file: impl Read, key: &str) -> Result<Self> {
        Self::read_for::<D, N>(file, key)
    }
    fn read_for<const WIDTH: usize, const VOCAB: usize>(
        mut file: impl Read,
        key: &str,
    ) -> Result<Self> {
        let mut header = [0; 72];
        file.read_exact(&mut header)?;
        let legacy = &header[..8] == b"FQSV2561";
        if (!legacy && &header[..8] != b"FQSV2562")
            || key.len() != 64
            || !key.bytes().all(|b| b.is_ascii_hexdigit())
            || header[8..40].iter().enumerate().any(|(i, b)| {
                key.get(i * 2..i * 2 + 2)
                    .and_then(|s| u8::from_str_radix(s, 16).ok())
                    != Some(*b)
            })
        {
            return Err(invalid());
        }
        let mut hash = Sha256::new();
        let (rank, extra) = if legacy {
            (256, 0)
        } else {
            let mut bytes = [0; 4];
            file.read_exact(&mut bytes)?;
            hash.update(bytes);
            match u32::from_le_bytes(bytes) {
                r @ (128 | 256 | 384 | 512) => (r as usize, EXACT),
                _ => return Err(invalid()),
            }
        };
        let split = (rank + extra) * WIDTH;
        let mut floats = vec![0f32; split + VOCAB];
        let mut halves = vec![0u16; if legacy { 0 } else { VOCAB * (EXACT + 1) }];
        let mut signs = vec![0u8; if legacy { 0 } else { rank / 8 }];
        let mut weights = vec![0u8; VOCAB * rank];
        for bytes in [
            bytemuck::cast_slice_mut(&mut floats),
            bytemuck::cast_slice_mut(&mut halves),
            &mut signs[..],
            &mut weights[..],
        ] {
            file.read_exact(bytes)?;
            hash.update(bytes);
        }
        let mut exact: Vec<_> = halves
            .into_iter()
            .map(|v| half::f16::from_bits(v).to_f32())
            .collect();
        if file.read(&mut [0])? != 0
            || hash.finalize()[..] != header[40..]
            || !floats.iter().chain(&exact).all(|v| v.is_finite())
            || !floats[split..].iter().all(|&v| v.is_normal() && v > 0.)
        {
            return Err(invalid());
        }
        let tail = if legacy {
            eprintln!("deprecated FQSV2561 proposal head, rebuild with fitq-head-svd.py");
            vec![0.; VOCAB]
        } else {
            exact.split_off(VOCAB * EXACT)
        };
        if tail.iter().any(|v| *v < 0.) {
            return Err(invalid());
        }
        let scales = floats.split_off(split);
        Ok(Self {
            rank,
            exact,
            tail,
            signs,
            basis: floats,
            scales,
            weights,
            rerank: false,
        })
    }

    // DFlash2 needs approximate scores for its predecessor-conditioned
    // selector. MTP uses the same projection followed by block reranking.
    pub(super) fn project(
        &self,
        exec: &Executor<'_, '_>,
        h: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<f32> {
        #[cfg(feature = "fitq-testkit")]
        if self.scales.len() == super::testkit::MINI.vocab {
            return self.project_for::<128>(exec, h, out);
        }
        self.project_for::<D>(exec, h, out)
    }
    fn project_for<const WIDTH: usize>(
        &self,
        exec: &Executor<'_, '_>,
        h: &[f32],
        out: &mut Vec<f32>,
    ) -> Result<f32> {
        if h.len() != WIDTH {
            return Err(invalid());
        }
        let mut storage = [0.; 512 + EXACT];
        let hidden = &mut storage[..self.basis.len() / WIDTH];
        parallel(exec.team(), hidden, 8, |off, part| {
            for (v, row) in part
                .iter_mut()
                .zip(self.basis[off * WIDTH..].as_chunks::<WIDTH>().0)
            {
                let mut sums = [0f32; 8];
                #[cfg(target_arch = "aarch64")]
                {
                    use core::arch::aarch64::*;
                    // SAFETY: WIDTH is divisible by eight and both inputs have WIDTH
                    // elements. Keep both chains and the scalar final reduction.
                    unsafe {
                        let mut lo = vdupq_n_f32(0.);
                        let mut hi = lo;
                        for (a, b) in row.as_chunks::<8>().0.iter().zip(h.as_chunks::<8>().0) {
                            let a = vld1q_f32_x2(a.as_ptr());
                            let b = vld1q_f32_x2(b.as_ptr());
                            lo = vaddq_f32(lo, vmulq_f32(a.0, b.0));
                            hi = vaddq_f32(hi, vmulq_f32(a.1, b.1));
                        }
                        vst1q_f32(sums.as_mut_ptr(), lo);
                        vst1q_f32(sums.as_mut_ptr().add(4), hi);
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for (a, b) in row.as_chunks::<8>().0.iter().zip(h.as_chunks::<8>().0) {
                    for i in 0..8 {
                        sums[i] += a[i] * b[i];
                    }
                }
                *v = sums.iter().sum();
            }
            Ok(())
        })?;
        let norm = (h.iter().map(|v| v * v).sum::<f32>()
            - hidden.iter().map(|v| v * v).sum::<f32>())
        .max(0.)
        .sqrt();
        let (bias, residual) = hidden.split_at(hidden.len() - self.rank);
        let mut a = [Activation128 {
            q: [0; 128],
            scale: 0.,
            sum: 0,
        }; 4];
        let a = &mut a[..self.rank / 128];
        Activation128::prepare_rows(
            residual,
            self.rank,
            (!bias.is_empty()).then_some(&self.signs),
            a,
        )?;
        let p = Projection {
            plan: MatrixPlan {
                code: CodeId::Plain8,
                order: TileOrder::InputMajor,
                n: self.scales.len(),
                k: self.rank,
                unit: 1.,
            },
            weights: &self.weights,
            scales: &self.scales,
            out_signs: None,
        };
        out.resize(self.scales.len(), 0.);
        parallel(exec.team(), out, 128, |off, dst| {
            p.project_range(off, dst.len(), a, dst, Backend::Sdot)?;
            if !bias.is_empty() {
                for (score, row) in dst
                    .iter_mut()
                    .zip(self.exact[off * EXACT..].as_chunks::<EXACT>().0)
                {
                    for (w, x) in row.iter().zip(bias) {
                        *score += w * x;
                    }
                }
            }
            Ok(())
        })?;
        Ok(norm)
    }

    pub(super) fn propose(
        &self,
        exec: &Executor<'_, '_>,
        h: &[f32],
        output: &super::Linear<'_>,
        blocks: Option<usize>,
    ) -> Result<(usize, f32)> {
        let _timer = Timer::start(6);
        SCRATCH.with_borrow_mut(|scratch| {
            let norm = self.project(exec, h, &mut scratch.out)?;
            if !self.rerank && blocks.is_none() {
                return super::greedy(&scratch.out).map(|id| (id, f32::INFINITY));
            }
            let super::Weight::Packed(m) = &output.weight else {
                return Err(invalid());
            };
            if let Some(b) = blocks {
                crate::fitq_experts::prepare_into(m, h, &mut scratch.rows)?;
                return rerank_top(
                    exec,
                    m,
                    &scratch.rows,
                    scratch
                        .out
                        .as_chunks::<128>()
                        .0
                        .iter()
                        .map(|r| r.iter().copied().fold(f32::NEG_INFINITY, f32::max)),
                    b,
                );
            }
            shortlist_into(
                &scratch.out,
                &self.tail,
                norm,
                &mut scratch.peaks,
                &mut scratch.blocks,
            )?;
            crate::fitq_experts::prepare_into(m, h, &mut scratch.rows)?;
            let rows = &scratch.rows;
            let mut first = 0;
            loop {
                let blocks = &scratch.blocks;
                scratch.scores.resize(blocks.len() * 128, 0.);
                parallel(
                    exec.team(),
                    &mut scratch.scores[first * 128..],
                    128,
                    |off, dst| {
                        for (&block, y) in blocks[first + off / 128..]
                            .iter()
                            .zip(dst.as_chunks_mut::<128>().0)
                        {
                            m.tile(block * 128, rows, 1, y)?;
                        }
                        Ok(())
                    },
                )?;
                let i = super::greedy(&scratch.scores)?;
                let best = scratch.scores[i];
                let id = blocks[i / 128] * 128 + i % 128;
                if first != 0
                    || !scratch
                        .scores
                        .iter()
                        .enumerate()
                        .any(|(j, &v)| j != i && best - v < 1.5)
                {
                    return Ok((id, f32::INFINITY));
                }
                let rest = &mut scratch.peaks[KEEP_DYN..];
                for (block, peak) in rest.iter_mut() {
                    *peak = bound(&scratch.out, &self.tail, *block, 0.5 * norm);
                }
                select(rest, 64);
                if rest[..64].iter().all(|p| p.1 <= best) {
                    return Ok((id, f32::INFINITY));
                }
                first = blocks.len();
                scratch.blocks.extend(rest[..64].iter().map(|p| p.0));
            }
        })
    }
}

#[test]
fn full_size_v2_projection_loads() {
    // Stream the zero-filled rank-256 payload so the test only allocates
    // the loader's own weights and the nonzero row scales.
    let key = "ab".repeat(32);
    let rank = 256usize;
    let scales = 1f32.to_le_bytes().repeat(N);
    let payload = || {
        std::io::Cursor::new((rank as u32).to_le_bytes())
            .chain(std::io::repeat(0).take(((rank + EXACT) * D * 4) as u64))
            .chain(scales.as_slice())
            .chain(std::io::repeat(0).take((N * (2 * (EXACT + 1) + rank) + rank / 8) as u64))
    };
    let mut hash = Sha256::new();
    std::io::copy(&mut payload(), &mut hash).unwrap();
    let mut header = b"FQSV2562".to_vec();
    header.extend([0xab; 32]);
    header.extend(hash.finalize());
    let head = DraftHead::read(header.as_slice().chain(payload()), &key).unwrap();
    assert_eq!(head.scales.len(), N);
    assert_eq!(head.weights.len(), N * rank);
    assert_eq!(head.basis.len(), (rank + EXACT) * D);
}

#[test]
fn sidecar_rejects_wrong_model_and_corruption() {
    let mut header = [0u8; 72];
    header[..8].copy_from_slice(b"FQSV2561");
    assert!(DraftHead::read(&header[..], &"01".repeat(32)).is_err());
    let key = "00".repeat(32);
    assert!(DraftHead::read(&header[..], &key).is_err());
    let zeros = std::io::repeat(0).take(((256 * D + N) * 4 + N * 256) as u64);
    assert!(DraftHead::read(header.as_slice().chain(zeros), &key).is_err());
}

// Keep the low BPE ranks and select further whole rotation blocks by peak
// proposal score. Only the draft can miss a winner outside this shortlist.
fn shortlist_into(
    scores: &[f32],
    tail: &[f32],
    norm: f32,
    peaks: &mut Vec<(usize, f32)>,
    blocks: &mut Vec<usize>,
) -> Result<()> {
    if scores.len() != N
        || tail.len() != N
        || !norm.is_finite()
        || scores.iter().any(|v| !v.is_finite())
    {
        return Err(invalid());
    }
    peaks.clear();
    peaks.extend((KEEP_COMMON..N / 128).map(|i| (i, bound(scores, tail, i, 0.35 * norm))));
    select(peaks, KEEP_DYN);
    blocks.clear();
    blocks.extend(0..KEEP_COMMON);
    blocks.extend(peaks[..KEEP_DYN].iter().map(|p| p.0));
    blocks[KEEP_COMMON..].sort_unstable();
    Ok(())
}
const KEEP_COMMON: usize = 16;
const KEEP_DYN: usize = 112;
fn select(peaks: &mut [(usize, f32)], k: usize) {
    peaks.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
}
// A discounted Cauchy-Schwarz estimate is only a proposal heuristic.
fn bound(scores: &[f32], tail: &[f32], i: usize, factor: f32) -> f32 {
    let mut peak = f32::NEG_INFINITY;
    for j in i * 128..(i + 1) * 128 {
        peak = peak.max(scores[j] + factor * tail[j]);
    }
    peak
}

#[test]
fn shortlist_covers_tail_and_breaks_ties_by_id() {
    let mut scores = vec![0.; N];
    scores[N - 1] = 1.;
    let (mut peaks, mut blocks) = (Vec::new(), Vec::new());
    shortlist_into(&scores, &scores, 0., &mut peaks, &mut blocks).unwrap();
    assert_eq!(blocks.len(), 128);
    assert!(blocks[..127].iter().copied().eq(0..127));
    assert_eq!(blocks[127], N / 128 - 1);
    scores[1] = f32::NAN;
    assert!(shortlist_into(&scores, &scores, 0., &mut peaks, &mut blocks).is_err());
}

#[test]
fn v2_rejects_invalid_rank_truncation_and_digest() {
    let key = "00".repeat(32);
    let mut header = [0u8; 76];
    header[..8].copy_from_slice(b"FQSV2562");
    header[72..].copy_from_slice(&257u32.to_le_bytes());
    assert!(DraftHead::read(header.as_slice(), &key).is_err());
    header[72..].copy_from_slice(&128u32.to_le_bytes());
    assert!(DraftHead::read(header.as_slice(), &"ab".repeat(32)).is_err());
    let body = 4 * ((128 + EXACT) * D + N) + 2 * N * (EXACT + 1) + 16 + N * 128;
    for missing in [2 * N, 0] {
        let zeros = std::io::repeat(0).take((body - missing) as u64);
        assert!(DraftHead::read(header.as_slice().chain(zeros), &key).is_err());
    }
}

#[test]
fn discarded_norm_can_promote_a_rare_block() {
    let mut scores = vec![0.; N];
    scores[N - 1] = -1.;
    let mut tail = vec![0.; N];
    tail[N - 1] = 2.;
    let (mut peaks, mut blocks) = (Vec::new(), Vec::new());
    shortlist_into(&scores, &tail, 2., &mut peaks, &mut blocks).unwrap();
    assert!(blocks.contains(&(N / 128 - 1)));
    assert_eq!(
        &blocks[..KEEP_COMMON],
        &(0..KEEP_COMMON).collect::<Vec<_>>()
    );
}

pub(super) fn margin(scores: &[f32], winner: usize) -> f32 {
    scores[winner]
        - scores[..winner]
            .iter()
            .chain(&scores[winner + 1..])
            .copied()
            .fold(f32::NEG_INFINITY, f32::max)
}
fn top_blocks(peaks: impl Iterator<Item = f32>, b: usize) -> Result<Vec<usize>> {
    let mut peaks: Vec<_> = peaks.enumerate().collect();
    if !matches!(b, 16 | 32) || peaks.len() != N / 128 || peaks.iter().any(|p| !p.1.is_finite()) {
        return Err(invalid());
    }
    select(&mut peaks, b);
    let mut blocks: Vec<_> = peaks[..b].iter().map(|v| v.0).collect();
    blocks.sort_unstable();
    Ok(blocks)
}
// Uncertified and confined to recursive greedy proposals. Recompute exact
// scores only in the chosen rotations, in ID order for deterministic ties.
fn rerank_top(
    exec: &Executor<'_, '_>,
    m: &super::Matrix<'_>,
    input: &[Activation128],
    peaks: impl Iterator<Item = f32>,
    b: usize,
) -> Result<(usize, f32)> {
    let blocks = top_blocks(peaks, b)?;
    let mut scores = vec![0.; b * 128];
    parallel(exec.team(), &mut scores, 128, |off, dst| {
        for (&block, row) in blocks[off / 128..].iter().zip(dst.as_chunks_mut::<128>().0) {
            m.tile(block * 128, input, 1, row)?;
        }
        Ok(())
    })?;
    let i = super::greedy(&scores)?;
    Ok((blocks[i / 128] * 128 + i % 128, margin(&scores, i)))
}

#[test]
fn proposal_blocks_and_margin() {
    for b in [16, 32] {
        let blocks = top_blocks(
            (0..N / 128).map(|i| if i == N / 128 - 1 { 1. } else { 0. }),
            b,
        )
        .unwrap();
        assert_eq!(&blocks[..b - 1], &(0..b - 1).collect::<Vec<_>>());
        assert_eq!(blocks[b - 1], N / 128 - 1);
    }
    assert_eq!(margin(&[1., 3., 2.], 1), 1.);
    assert_eq!(margin(&[3., 3.], 0), 0.);
}

#[cfg(target_arch = "aarch64")]
#[test]
fn discovery_rejects_plus_before_reading_the_payload() {
    let dir = tempfile::tempdir().unwrap();
    super::testkit::write(dir.path());
    let model = crate::fitq_model::FitqModel::open_preverified(dir.path(), false).unwrap();
    let views = model.load().unwrap();
    let mut session = super::testkit::mtp_session(&views).unwrap();
    // Only the header probe runs. No full-size model allocation is needed.
    session.s = QWEN;
    let path = dir.path().join("lm_head.svd256.fqsv");
    std::fs::write(&path, b"FQSV2562+").unwrap();
    let file = std::fs::File::options().write(true).open(&path).unwrap();
    for (rank, exact) in [(256, 8), (384, 16)] {
        file.set_len((81 + 4 * D * (rank + exact) + N * (rank + 4 * (exact + 4))) as u64)
            .unwrap();
        let error = session.load_discovered_head(&path).unwrap_err();
        assert!(error.to_string().contains("explicit path"));
        assert!(session.draft_head.is_none());
    }
    // A legacy key can start with byte 0x2b. Let its regular parser handle it.
    file.set_len(9).unwrap();
    assert_eq!(
        session.load_discovered_head(&path).unwrap_err().kind(),
        std::io::ErrorKind::UnexpectedEof
    );
}

#[cfg(target_arch = "aarch64")]
#[test]
fn legacy_shortlist_reranks_even_without_dynamic_reranking() {
    let dir = tempfile::tempdir().unwrap();
    super::testkit::write(dir.path());
    let model = crate::fitq_model::FitqModel::open_preverified(dir.path(), true).unwrap();
    let views = model.load().unwrap();
    // Equal approximate scores nominate the lowest blocks. Limit the synthetic
    // packed matrix to 32 rotations so any expansion beyond them fails.
    let original = views.matrix("lm_head.weight").unwrap();
    let weights = original.weights.repeat(32 * (D / 128));
    let signs = original.signs.repeat(D / 128);
    let out_signs = original.out_signs.unwrap().repeat(32);
    let scales = original.scales.repeat(32);
    let mut m = views.matrix("lm_head.weight").unwrap();
    m.plan.k = D;
    m.plan.n = 32 * 128;
    m.weights = &weights;
    m.signs = &signs;
    m.out_signs = Some(&out_signs);
    m.scales = std::borrow::Cow::Borrowed(&scales);
    let mut output = super::Linear::load(&views, "lm_head.weight", 128, 128).unwrap();
    output.weight = super::Weight::Packed(Box::new(m));
    let rank = 128;
    let head = DraftHead {
        rank,
        exact: vec![0.; N * EXACT],
        tail: vec![0.; N],
        signs: vec![0; rank / 8],
        basis: vec![0.; (rank + EXACT) * D],
        scales: vec![1.; N],
        weights: vec![0; N * rank],
        rerank: false,
    };
    for b in [16, 32] {
        let result = head
            .propose(&Executor::Cpu, &[0.; D], &output, Some(b))
            .unwrap();
        assert_eq!(result, (0, 0.));
    }
}
