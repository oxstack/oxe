// SPDX-License-Identifier: MIT
//! Immutable ultra safetensors. The caller supplies the trusted whole-file
//! SHA-256 because standalone safetensors don't include a payload digest.
use crate::{
    check,
    code::CodeId,
    cpu::Projection,
    descriptor::{MatrixPlan, TileOrder},
    invalid,
    validate::*,
    Result,
};
use memmap2::Mmap;
use std::{collections::BTreeMap, ops::Range, path::Path, sync::Arc};

struct Tensor {
    dtype: String,
    dims: Vec<usize>,
    range: Range<usize>,
}
pub struct UltraShard {
    data: Arc<Mmap>,
    tensors: BTreeMap<String, Tensor>,
}

impl UltraShard {
    /// Keep the regular file immutable while any view is live.
    pub fn open(path: impl AsRef<Path>, sha256: &str) -> Result<Self> {
        let data = map(path.as_ref())?;
        check(sha256.len() == 64 && sha(&data) == sha256)?;
        let size = u64::from_le_bytes(data.get(..8).ok_or_else(invalid)?.try_into().unwrap());
        check(size <= MAX_HEADER as u64)?;
        let base = 8 + size as usize;
        let header = parse(data.get(8..base).ok_or_else(invalid)?)?;
        let mut tensors = BTreeMap::new();
        let mut ranges = Vec::new();
        for (name, v) in obj(&header)? {
            if name == "__metadata__" {
                check(obj(v)?.values().all(|s| s.is_string()))?;
                continue;
            }
            let dims = shape(&v["shape"])?;
            let dtype = string(&v["dtype"])?;
            let offsets = &v["data_offsets"];
            check(offsets.as_array().is_some_and(|a| a.len() == 2))?;
            let start = base.checked_add(num(&offsets[0])?).ok_or_else(invalid)?;
            let end = base.checked_add(num(&offsets[1])?).ok_or_else(invalid)?;
            check(end <= data.len() && end.checked_sub(start) == Some(bytes(dtype, &dims)?))?;
            ranges.push((start, end));
            tensors.insert(
                name.clone(),
                Tensor {
                    dtype: dtype.into(),
                    dims,
                    range: start..end,
                },
            );
        }
        ranges.sort_unstable();
        let mut cursor = base;
        for (start, end) in ranges {
            check(start == cursor)?;
            cursor = end;
        }
        check(cursor == data.len() && !tensors.is_empty())?;
        Ok(Self {
            data: Arc::new(data),
            tensors,
        })
    }
    fn tensor(&self, prefix: &str, key: &str, dt: &str) -> Result<&Tensor> {
        self.tensors
            .get(&format!("{prefix}.{key}"))
            .filter(|t| t.dtype == dt)
            .ok_or_else(invalid)
    }

    /// A table may outlive the shard index. Codes, gains and centroids
    /// remain borrowed from the same mapping.
    pub fn vq(&self, prefix: &str) -> Result<MmapVq> {
        let codes = self.tensor(prefix, "vq_codes", "U8")?;
        let book = self.tensor(prefix, "vq_codebook", "F32")?;
        let &[rows, stride] = codes.dims.as_slice() else {
            return Err(invalid());
        };
        let (width, dim) = match book.dims.as_slice() {
            [32, 4] if stride.is_multiple_of(5) => (4, mul(stride / 5, 32)?),
            [256, 8] => (8, mul(stride, 8)?),
            _ => return Err(invalid()),
        };
        let mut peak = 0f32;
        for &b in self.data[book.range.clone()].as_chunks::<4>().0 {
            let x = f32::from_le_bytes(b);
            check(x.is_finite())?;
            peak = peak.max(x.abs());
        }
        let scales = if let Some(s) = self.tensors.get(&format!("{prefix}.vq_scales")) {
            check(s.dtype == "F16" && s.dims == [rows, 1])?;
            for &b in self.data[s.range.clone()].as_chunks::<2>().0 {
                check((peak * gain(b)).is_finite())?;
            }
            Some(s.range.clone())
        } else {
            None
        };
        Ok(MmapVq {
            data: self.data.clone(),
            codes: codes.range.clone(),
            book: book.range.clone(),
            scales,
            rows,
            stride,
            width,
            dim,
        })
    }

    /// Resolve either one [N,W] matrix or an expert in [E,N,W].
    /// Row gains already include the trellis unit. Input signs are shared
    /// across stacked experts and may require a rotation wider than A8.
    pub fn expert(&self, prefix: &str, index: usize) -> Result<UltraExpert<'_>> {
        let words = self.tensor(prefix, "tq_words", "U32")?;
        let scales = self.tensor(prefix, "tq_rscale", "F32")?;
        let input = self.tensor(prefix, "tq_isign", "U32")?;
        let output = self.tensor(prefix, "tq_osign", "U32")?;
        let &[blocks, sign_words] = input.dims.as_slice() else {
            return Err(invalid());
        };
        let rotation = mul(sign_words, 32)?;
        check(rotation.is_power_of_two() && (128..=4096).contains(&rotation))?;
        let k = mul(blocks, rotation)?;
        let (experts, n, w) = match *words.dims.as_slice() {
            [n, w] if scales.dims == [n] && output.dims == [n / 128, 4] => (1, n, w),
            [e, n, w] if scales.dims == [e, n] && output.dims == [e, n / 128, 4] => (e, n, w),
            _ => return Err(invalid()),
        };
        check(index < experts && n.is_multiple_of(128))?;
        let code = [CodeId::T1p5, CodeId::T2, CodeId::T2p5]
            .into_iter()
            .find(|c| (k / 128).checked_mul(c.spec().tile_bytes / 8) == Some(w))
            .ok_or_else(invalid)?;
        let plan = MatrixPlan {
            code,
            n,
            k,
            order: TileOrder::Grouped32,
            unit: 1.,
        };
        let part = |t: &Tensor| {
            let size = t.range.len() / experts;
            &self.data[t.range.clone()][index * size..][..size]
        };
        let weights = part(words);
        check(weights.len() == plan.bytes()? && cfg!(target_endian = "little"))?;
        // SAFETY: immutable mapping, all f32 bit patterns valid. Reject
        // unaligned or incomplete views before exposing the scales.
        let (head, scales, tail) = unsafe { part(scales).align_to::<f32>() };
        check(
            head.is_empty()
                && tail.is_empty()
                && scales.len() == n
                && scales.iter().all(|s| s.is_normal() && *s > 0.),
        )?;
        Ok(UltraExpert {
            projection: Projection {
                plan,
                weights,
                scales,
                out_signs: Some(part(output)),
            },
            rotation,
            signs: &self.data[input.range.clone()],
        })
    }
}

pub struct UltraExpert<'a> {
    pub projection: Projection<'a>,
    pub rotation: usize,
    pub signs: &'a [u8],
}
fn gain(bytes: [u8; 2]) -> f32 {
    half::f16::from_le_bytes(bytes).to_f32()
}

pub struct MmapVq {
    data: Arc<Mmap>,
    codes: Range<usize>,
    book: Range<usize>,
    scales: Option<Range<usize>>,
    rows: usize,
    stride: usize,
    width: usize,
    dim: usize,
}
impl MmapVq {
    pub fn open(path: impl AsRef<Path>, prefix: &str, sha256: &str) -> Result<Self> {
        UltraShard::open(path, sha256)?.vq(prefix)
    }
    pub fn rows(&self) -> usize {
        self.rows
    }
    pub fn dim(&self) -> usize {
        self.dim
    }
    pub fn codes(&self, row: usize) -> Result<&[u8]> {
        check(row < self.rows)?;
        Ok(&self.data[self.codes.clone()][row * self.stride..][..self.stride])
    }
    /// Expand a row directly into caller storage, with optional F16 gain.
    pub fn lookup(&self, row: usize, out: &mut [f32]) -> Result<()> {
        let codes = self.codes(row)?;
        check(out.len() == self.dim)?;
        let scale = self.scales.as_ref().map_or(1., |r| {
            gain(self.data[r.clone()][row * 2..][..2].try_into().unwrap())
        });
        let book = &self.data[self.book.clone()];
        let mut dst = out.chunks_exact_mut(self.width);
        let mut emit = |index: usize| {
            let values = &book[index * self.width * 4..];
            for (v, &b) in dst
                .next()
                .unwrap()
                .iter_mut()
                .zip(values.as_chunks::<4>().0)
            {
                *v = f32::from_le_bytes(b) * scale;
            }
        };
        if self.width == 8 {
            for &b in codes {
                emit(b as usize);
            }
        } else {
            for group in codes.as_chunks::<5>().0 {
                let mut packed = [0u8; 8];
                packed[..5].copy_from_slice(group);
                let bits = u64::from_le_bytes(packed);
                for shift in (0..40).step_by(5) {
                    emit(((bits >> shift) & 31) as usize);
                }
            }
        }
        Ok(())
    }
}

impl UltraExpert<'_> {
    /// Apply shared input signs and wide FWHT stages in caller scratch.
    /// The native A8 kernel completes the last 128-wide stages.
    pub fn prepare_rows(
        &self,
        x: &[f32],
        scratch: &mut [f32],
        out: &mut [crate::activation::Activation128],
    ) -> Result<()> {
        use crate::activation::Activation128;
        let dim = self.projection.plan.k;
        let r = self.rotation;
        check(
            dim > 0
                && (128..=4096).contains(&r)
                && r.is_power_of_two()
                && dim.is_multiple_of(r)
                && self.signs.len() == dim / 8
                && x.len().is_multiple_of(dim)
                && (1..=16).contains(&(x.len() / dim))
                && out.len() == x.len() / 128,
        )?;
        if r == 128 {
            return Activation128::prepare_rows(x, dim, Some(self.signs), out);
        }
        let work = scratch.get_mut(..r).ok_or_else(invalid)?;
        let t = x.len() / dim;
        let scale = (128. / r as f32).sqrt();
        for (token, row) in x.chunks_exact(dim).enumerate() {
            for (group, values) in row.chunks_exact(r).enumerate() {
                for (i, (dst, &v)) in work.iter_mut().zip(values).enumerate() {
                    *dst = if self.signs[(group * r + i) / 8] >> (i % 8) & 1 == 0 {
                        v
                    } else {
                        -v
                    };
                }
                let mut width = r;
                while width > 128 {
                    for pair in work.chunks_exact_mut(width) {
                        let (lo, hi) = pair.split_at_mut(width / 2);
                        for (a, b) in lo.iter_mut().zip(hi) {
                            (*a, *b) = (*a + *b, *a - *b);
                        }
                    }
                    width /= 2;
                }
                for v in work.iter_mut() {
                    *v *= scale;
                }
                for (i, block) in work.as_chunks::<128>().0.iter().enumerate() {
                    out[(group * (r / 128) + i) * t + token] =
                        Activation128::prepare(block, Some(&[0; 16]))?;
                }
            }
        }
        Ok(())
    }
}
