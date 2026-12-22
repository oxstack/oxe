//! Optional proposal-only truncated SVD, produced by examples/fitq-head-svd.py.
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

const R: usize = 256;
const N: usize = QWEN.vocab;
const D: usize = QWEN.d;
const FLOATS: usize = R * D + N;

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
    basis: Vec<f32>,
    scales: Vec<f32>,
    weights: Vec<u8>,
    rerank: bool,
}

impl FitqQwen4Engine<'_> {
    /// Load a fixed-size 35B sidecar. Only recursive greedy proposals use it.
    pub fn load_draft_head(&mut self, path: &Path, rerank: bool) -> Result<()> {
        let key = self.head_digest.as_deref().ok_or_else(invalid)?;
        if self.mtp.is_none()
            || self.s.d != D
            || self.s.vocab != N
            || !cfg!(target_endian = "little")
            || (rerank && !matches!(self.output.weight, super::Weight::Packed(_)))
        {
            return Err(invalid());
        }
        let mut file = std::fs::File::open(path)?;
        if file.metadata()?.len() != (72 + FLOATS * 4 + N * R) as u64 {
            return Err(invalid());
        }
        let mut head = DraftHead::read(&mut file, key)?;
        head.rerank = rerank;
        self.draft_head = Some(head);
        Ok(())
    }
}
impl DraftHead {
    fn read(mut file: impl Read, key: &str) -> Result<Self> {
        let mut header = [0; 72];
        file.read_exact(&mut header)?;
        if &header[..8] != b"FQSV2561"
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
        let mut floats = vec![0f32; FLOATS];
        let mut weights = vec![0u8; N * R];
        file.read_exact(bytemuck::cast_slice_mut(&mut floats))?;
        file.read_exact(&mut weights)?;
        let hash = Sha256::new()
            .chain_update(bytemuck::cast_slice::<_, u8>(&floats))
            .chain_update(&weights)
            .finalize();
        if file.read(&mut [0])? != 0
            || hash[..] != header[40..]
            || !floats.iter().all(|v| v.is_finite())
            || !floats[R * D..].iter().all(|&v| v.is_normal() && v > 0.)
        {
            return Err(invalid());
        }
        let scales = floats.split_off(R * D);
        Ok(Self {
            basis: floats,
            scales,
            weights,
            rerank: false,
        })
    }

    pub(super) fn propose(
        &self,
        exec: &Executor<'_, '_>,
        h: &[f32],
        output: &super::Linear<'_>,
    ) -> Result<usize> {
        let _timer = Timer::start(6);
        if h.len() != D {
            return Err(invalid());
        }
        let mut hidden = [0.; R];
        parallel(exec.team(), &mut hidden, 8, |off, part| {
            for (v, row) in part
                .iter_mut()
                .zip(self.basis[off * D..].as_chunks::<D>().0)
            {
                let mut sums = [0f32; 8];
                #[cfg(target_arch = "aarch64")]
                {
                    use core::arch::aarch64::*;
                    // SAFETY: D is divisible by eight and both inputs have D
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
        let mut a = [Activation128 {
            q: [0; 128],
            scale: 0.,
            sum: 0,
        }; R / 128];
        for (dst, x) in a.iter_mut().zip(hidden.as_chunks::<128>().0) {
            *dst = Activation128::prepare(x, None)?;
        }
        let p = Projection {
            plan: MatrixPlan {
                code: CodeId::Plain8,
                order: TileOrder::InputMajor,
                n: N,
                k: R,
                unit: 1.,
            },
            weights: &self.weights,
            scales: &self.scales,
            out_signs: None,
        };
        SCRATCH.with_borrow_mut(|scratch| {
            scratch.out.resize(N, 0.);
            parallel(exec.team(), &mut scratch.out, 128, |off, dst| {
                p.project_range(off, dst.len(), &a, dst, Backend::Sdot)
            })?;
            if !self.rerank {
                return super::greedy(&scratch.out);
            }
            let super::Weight::Packed(m) = &output.weight else {
                return Err(invalid());
            };
            shortlist_into(&scratch.out, &mut scratch.peaks, &mut scratch.blocks)?;
            crate::fitq_experts::prepare_into(m, h, &mut scratch.rows)?;
            let blocks = &scratch.blocks;
            let rows = &scratch.rows;
            scratch.scores.resize(blocks.len() * 128, 0.);
            parallel(exec.team(), &mut scratch.scores, 128, |off, dst| {
                for (&block, y) in blocks[off / 128..].iter().zip(dst.as_chunks_mut::<128>().0) {
                    m.tile(block * 128, rows, 1, y)?;
                }
                Ok(())
            })?;
            let i = super::greedy(&scratch.scores)?;
            Ok(blocks[i / 128] * 128 + i % 128)
        })
    }
}

#[test]
fn sidecar_rejects_wrong_model_and_corruption() {
    let mut header = [0u8; 72];
    header[..8].copy_from_slice(b"FQSV2561");
    assert!(DraftHead::read(&header[..], &"01".repeat(32)).is_err());
    let key = "00".repeat(32);
    assert!(DraftHead::read(&header[..], &key).is_err());
    let zeros = std::io::repeat(0).take((FLOATS * 4 + N * R) as u64);
    assert!(DraftHead::read(header.as_slice().chain(zeros), &key).is_err());
}

// Keep the low BPE ranks and select further whole rotation blocks by peak
// proposal score. Only the draft can miss a winner outside this shortlist.
fn shortlist_into(
    scores: &[f32],
    peaks: &mut Vec<(usize, f32)>,
    blocks: &mut Vec<usize>,
) -> Result<()> {
    const KEEP: usize = 64;
    const _: () = assert!(N.is_multiple_of(128) && N / 128 > 2 * KEEP);
    if scores.len() != N || scores.iter().any(|v| !v.is_finite()) {
        return Err(invalid());
    }
    peaks.clear();
    peaks.extend(
        scores
            .as_chunks::<128>()
            .0
            .iter()
            .enumerate()
            .skip(KEEP)
            .map(|(i, row)| (i, row.iter().copied().fold(f32::NEG_INFINITY, f32::max))),
    );
    peaks.select_nth_unstable_by(KEEP, |a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    blocks.clear();
    blocks.extend(0..KEEP);
    blocks.extend(peaks[..KEEP].iter().map(|p| p.0));
    blocks[KEEP..].sort_unstable();
    Ok(())
}

#[test]
fn shortlist_covers_tail_and_breaks_ties_by_id() {
    let mut scores = vec![0.; N];
    scores[N - 1] = 1.;
    let (mut peaks, mut blocks) = (Vec::new(), Vec::new());
    shortlist_into(&scores, &mut peaks, &mut blocks).unwrap();
    assert_eq!(blocks.len(), 128);
    assert!(blocks[..127].iter().copied().eq(0..127));
    assert_eq!(blocks[127], N / 128 - 1);
    scores[1] = f32::NAN;
    assert!(shortlist_into(&scores, &mut peaks, &mut blocks).is_err());
}
