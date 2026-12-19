#[cfg(any(test, not(nemo_asm), feature = "portable-stq"))]
use super::kernel::decode;
use super::{f16, mxfp4, rotation, search, Rate, Result, NANO};

// One contiguous record per hidden channel. Interleave 16 trellis paths
// so a step yields 16 adjacent output coordinates in one table lookup.
pub(super) fn pack(rate: Rate, raw: &[u8]) -> Result<Vec<u8>> {
    use rayon::prelude::*;
    let stride = NANO.latent / 128 * (2 + rate.bytes());
    let mut bytes = vec![0; NANO.hidden * stride];
    bytes
        .par_chunks_mut(stride)
        .enumerate()
        .try_for_each(|(c, col)| {
            let mut x = [0.; NANO.latent];
            for (v, row) in x
                .iter_mut()
                .zip(raw.as_chunks::<{ NANO.hidden / 32 * 17 }>().0.iter())
            {
                let b = &row[c / 32 * 17..];
                *v = mxfp4::dequant(b[0], (b[1 + c % 16] >> (4 * (c % 32 / 16))) & 15);
            }
            rotation::rotate(&mut x);
            // State zero restricts the first symbol to an asymmetric LUT.
            // Mirror the codebook on alternate columns so its residual
            // does not add coherently under nonnegative squared ReLU.
            let sign = if c % 2 == 0 { 1. } else { -1. };
            for (tile, w) in x
                .as_chunks::<128>()
                .0
                .iter()
                .zip(col.chunks_exact_mut(2 + rate.bytes()))
            {
                let scale = f16::from_f32(
                    sign * (tile.iter().map(|v| v * v).sum::<f32>() / 128.).sqrt() / 42.,
                );
                if !scale.is_finite() {
                    return Err("invalid STQ column scale".to_owned());
                }
                w[..2].copy_from_slice(&scale.to_le_bytes());
                for r in 0..4 {
                    let path = std::array::from_fn(|i| tile[i / 4 * 16 + r * 4 + i % 4]);
                    search(rate, &path, scale.to_f32(), &mut w[2..], r);
                }
            }
            Ok(())
        })?;
    Ok(bytes)
}

#[cfg(any(test, not(nemo_asm), feature = "portable-stq"))]
fn reference(rate: Rate, col: &[u8], offsets: &[usize], values: &[f32], out: &mut [f32]) {
    for (b, w) in col.chunks_exact(2 + rate.bytes()).enumerate() {
        let scale = f16::from_le_bytes([w[0], w[1]]).to_f32();
        let mut weights = [0.; 128];
        decode(rate, &w[2..], |r, i, q| {
            weights[i / 4 * 16 + r * 4 + i % 4] = q as f32;
        });
        for (&offset, &h) in offsets.iter().zip(values) {
            let factor = h * scale;
            let dst = &mut out[offset / 4 + b * 128..][..128];
            for (y, &q) in dst.iter_mut().zip(&weights) {
                *y = q.mul_add(factor, *y);
            }
        }
    }
}

#[cfg(all(nemo_asm, not(feature = "portable-stq")))]
mod arm {
    type Column = unsafe extern "C" fn(
        *const u8,
        *const usize,
        *mut f32,
        *const i8,
        *const f32,
        usize,
        usize,
    );
    macro_rules! columns {
        ($($name:ident),*)=>{
            unsafe extern "C" {$(fn $name(w:*const u8,offsets:*const usize,y:*mut f32,lut:*const i8,h:*const f32,n:usize,tiles:usize);)*}
            pub(super) const TABLE:[Column;3]=[$($name),*];
        }
    }
    columns!(oxe_stq_column_4, oxe_stq_column_5, oxe_stq_column_6);
}

pub(super) fn project(rate: Rate, w: &[u8], h: &[f32], out: &mut [f32]) -> u64 {
    let stride = NANO.latent / 128 * (2 + rate.bytes());
    assert_eq!(w.len(), stride * NANO.hidden);
    assert!(h.len().is_multiple_of(NANO.hidden) && h.len() <= 8 * NANO.hidden);
    assert_eq!(out.len(), h.len() / NANO.hidden * NANO.latent);
    out.fill(0.);
    let mut active = 0;
    let mut offsets = [0; 8];
    let mut values = [0.; 8];
    for c in 0..NANO.hidden {
        let mut n = 0;
        for (r, row) in h.as_chunks::<{ NANO.hidden }>().0.iter().enumerate() {
            if row[c] != 0. {
                offsets[n] = r * NANO.latent * 4;
                values[n] = row[c];
                n += 1;
            }
        }
        if n == 0 {
            continue;
        }
        active += n;
        let col = &w[c * stride..][..stride];
        #[cfg(all(nemo_asm, not(feature = "portable-stq")))]
        // SAFETY: a complete column, 1..=8 offsets to full output rows,
        // matching coefficients and a 16-entry table live through the call.
        unsafe {
            arm::TABLE[rate as usize - 4](
                col.as_ptr(),
                offsets.as_ptr(),
                out.as_mut_ptr(),
                rate.levels().as_ptr(),
                values.as_ptr(),
                n,
                NANO.latent / 128,
            )
        }
        #[cfg(any(not(nemo_asm), feature = "portable-stq"))]
        reference(rate, col, &offsets[..n], &values[..n], out);
    }
    (h.len() - active) as u64
}

// Bounded per-expert workspace. Only the up projection pads to SIMD width.
// Keep all actual rows together for a single sparse down traversal.
pub(super) struct Worker {
    rows: Vec<f32>,
    q: Vec<[i8; 32]>,
    factors: Vec<f32>,
    output: Vec<f32>,
    zeros: u64,
}

impl Worker {
    pub(super) fn new() -> Self {
        Self {
            rows: vec![0.; 8 * NANO.hidden],
            q: vec![[0; 32]; 8 * NANO.latent / 32],
            factors: vec![0.; 8 * NANO.latent / 32],
            output: vec![0.; 8 * NANO.latent],
            zeros: 0,
        }
    }
    fn run<const M: usize>(&mut self, rate: Rate, w: &[u8], ranks: &[usize], x: &[crate::Row]) {
        let (up, down) = w.split_at(w.len() / 2);
        for (a, &rank) in ranks.iter().enumerate() {
            let mut row = [0.; NANO.latent];
            row.copy_from_slice(&x[rank / 10]);
            rotation::rotate(&mut row);
            for (j, v) in row.as_chunks::<32>().0.iter().enumerate() {
                let block = crate::q8::Block::quant(v);
                self.q[j * M + a] = block.values;
                self.factors[j * M + a] = block.scale;
            }
        }
        super::Scratch::multiply::<M>(
            rate,
            up,
            NANO.latent,
            &self.q,
            &self.factors,
            &mut self.rows[..M * NANO.hidden],
        );
        let h = &mut self.rows[..ranks.len() * NANO.hidden];
        for v in &mut *h {
            *v = mxfp4::squared_relu(*v);
        }
        self.zeros = project(rate, down, h, &mut self.output[..ranks.len() * NANO.latent]);
    }
}

impl super::Store {
    pub(super) fn sparse_group(
        &mut self,
        arena: &mut [u8],
        block: usize,
        group: &[usize],
        x: &[crate::Row],
        stats: &mut crate::stats::Stats,
    ) -> Result<()> {
        let mut order: [usize; 80] = std::array::from_fn(|i| i);
        let order = &mut order[..group.len()];
        order.sort_unstable_by_key(|&i| group[i]);
        let mut groups = order.chunk_by(|&i, &j| group[i] == group[j]).peekable();
        while groups.peek().is_some() {
            let mut jobs = [(Rate::Two, 0, &[][..]); 10];
            let mut n = 0;
            while n < jobs.len() {
                let Some(&ranks) = groups.peek() else { break };
                let key = block * NANO.experts + group[ranks[0]];
                // A miss can wrap the FIFO. Drain borrowed records first.
                if n > 0
                    && self.entries[key]
                        .as_ref()
                        .is_none_or(|e| e.resident.is_none())
                {
                    break;
                }
                let (rate, pos) = self.lookup(key, arena, ranks.len(), stats)?;
                jobs[n] = (rate, pos, ranks);
                groups.next();
                n += 1;
            }
            let start = std::time::Instant::now();
            crate::dispatch::chunks(&mut self.columns[..n], 1, 1, |i, worker| {
                let (rate, pos, ranks) = jobs[i];
                let w = &arena[pos..][..super::length(rate)];
                match ranks.len() {
                    1 => worker[0].run::<1>(rate, w, ranks, x),
                    2..=4 => worker[0].run::<4>(rate, w, ranks, x),
                    5..=8 => worker[0].run::<8>(rate, w, ranks, x),
                    _ => unreachable!("distinct routes per token"),
                }
            });
            stats.expert_decode_ns += start.elapsed().as_nanos();
            for (worker, (_, _, ranks)) in self.columns.iter().zip(&jobs[..n]) {
                stats.zeros += worker.zeros;
                for (&rank, row) in ranks
                    .iter()
                    .zip(worker.output.as_chunks::<{ NANO.latent }>().0.iter())
                {
                    self.scratch.outputs[rank * NANO.latent..][..NANO.latent].copy_from_slice(row);
                }
            }
        }
        Ok(())
    }
}

#[cfg(all(test, nemo_asm, not(feature = "portable-stq")))]
#[test]
fn column_parity() {
    let mut seed = 73u32;
    let mut rand = || {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        seed
    };
    for rate in [Rate::Two, Rate::TwoAndHalf, Rate::Three] {
        let mut col = vec![0; 6 * (rate.bytes() + 2)];
        let mut out = vec![0.; 8 * NANO.latent];
        let mut expected = out.clone();
        for case in 0..30000 {
            let n = case % 8 + 1;
            let tiles = 6;
            let col = &mut col[..tiles * (rate.bytes() + 2)];
            for w in col.chunks_exact_mut(rate.bytes() + 2) {
                for b in &mut w[2..] {
                    *b = rand() as u8;
                }
                w[..2].copy_from_slice(
                    &(((rand() % 0x7c00) as u16) | ((rand() as u16 & 1) << 15)).to_le_bytes(),
                );
            }
            let offsets: [usize; 8] =
                std::array::from_fn(|i| ((i * 3 + case) % 8) * NANO.latent * 4);
            let values: [f32; 8] = std::array::from_fn(|_| rand() as f32 / 1e9);
            for &offset in &offsets[..n] {
                let range = offset / 4..offset / 4 + tiles * 128;
                out[range.clone()].fill(rand() as i32 as f32 / 1e8);
                expected[range.clone()].copy_from_slice(&out[range]);
            }
            reference(rate, col, &offsets[..n], &values[..n], &mut expected);
            // SAFETY: offsets select distinct full rows and col holds tiles complete records.
            unsafe {
                arm::TABLE[rate as usize - 4](
                    col.as_ptr(),
                    offsets.as_ptr(),
                    out.as_mut_ptr(),
                    rate.levels().as_ptr(),
                    values.as_ptr(),
                    n,
                    tiles,
                )
            }
            assert_eq!(
                bytemuck::cast_slice::<_, u32>(&out),
                bytemuck::cast_slice::<_, u32>(&expected),
                "{rate:?} {case}"
            );
        }
    }
}
