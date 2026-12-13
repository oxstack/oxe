//! Private, fixed-matrix integer checkpoint. Raw dots only: always apply the
//! CURRENT activation scales and affine corrections in the original FP order.
//! Drop on request, model, adapter or mode change. No cross-request lookup.

use crate::ActType;

#[derive(Debug, Default, PartialEq, Eq)]
pub struct Stats {
    pub nnz: usize,
    pub touched: usize,
    pub sparse: usize,
    pub full: usize,
}

pub struct Partials<'a> {
    weights: &'a [i8],
    rows: usize,
    groups: usize,
    format: ActType,
    prev: Vec<u8>,
    dots: Vec<i32>,
}

impl<'a> Partials<'a> {
    /// Signed unpacked weights [width/32, rows, 32]. Cap private storage
    /// before allocating, even if the caller supplies an excessive budget.
    pub fn new(weights: &'a [i8], width: usize, format: ActType, budget: usize) -> Option<Self> {
        let block = match format {
            ActType::Q8K => 256,
            ActType::Q8_0 => 32,
        };
        if width == 0
            || width > 65536
            || !width.is_multiple_of(block)
            || weights.is_empty()
            || !weights.len().is_multiple_of(width)
        {
            return None;
        }
        let count = weights.len() / 32;
        let bytes = format.bytes(width);
        if count * 4 + bytes > budget.min(4 * 1024 * 1024) {
            return None;
        }
        Some(Self {
            weights,
            rows: weights.len() / width,
            groups: width / 32,
            format,
            prev: Vec::with_capacity(bytes),
            dots: vec![0; count],
        })
    }

    /// Accept exactly one quantize_act row. Reuse unchanged groups, patch
    /// 1..=threshold changes, and recompute denser groups. The first call
    /// always seeds all groups. Returned dots are [group, row].
    pub fn update(&mut self, next: &[u8], threshold: usize) -> Option<(&[i32], Stats)> {
        if threshold > 32 || next.len() != self.format.bytes(self.groups * 32) {
            return None;
        }
        let stats = self.apply(next, threshold);
        self.prev.clear();
        self.prev.extend_from_slice(next);
        Some((&self.dots, stats))
    }

    #[cfg(target_arch = "aarch64")]
    fn apply(&mut self, next: &[u8], threshold: usize) -> Stats {
        extern "C" {
            fn oxe_exact_delta(
                w: *const i8,
                rows: usize,
                groups: usize,
                q8k: i32,
                old: *const u8,
                next: *const u8,
                threshold: usize,
                partial: *mut i32,
                stats: *mut usize,
            );
        }
        let mut stats = [0; 4];
        let old = if self.prev.is_empty() {
            std::ptr::null()
        } else {
            self.prev.as_ptr()
        };
        // SAFETY: constructor bounds rows*groups*32, update checks the exact
        // packed size for both formats. Old is null or a previously checked row.
        // 32*128*128 bounds each dot, even mid-update (a mix of old/new codes).
        unsafe {
            oxe_exact_delta(
                self.weights.as_ptr(),
                self.rows,
                self.groups,
                i32::from(self.format == ActType::Q8K),
                old,
                next.as_ptr(),
                threshold,
                self.dots.as_mut_ptr(),
                stats.as_mut_ptr(),
            );
        }
        let [nnz, touched, sparse, full] = stats;
        Stats {
            nnz,
            touched,
            sparse,
            full,
        }
    }

    #[cfg(not(target_arch = "aarch64"))]
    fn apply(&mut self, next: &[u8], threshold: usize) -> Stats {
        let mut stats = Stats::default();
        for g in 0..self.groups {
            let off = match self.format {
                ActType::Q8K => g / 8 * 292 + 4 + g % 8 * 32,
                ActType::Q8_0 => g * 34 + 2,
            };
            let x = &next[off..][..32];
            let mut changes = [(0, 0); 32];
            let mut count = 0;
            if !self.prev.is_empty() {
                for (i, &b) in x.iter().enumerate() {
                    let delta = b as i8 as i32 - self.prev[off + i] as i8 as i32;
                    if delta != 0 {
                        changes[count] = (i, delta);
                        count += 1;
                    }
                }
                if count == 0 {
                    continue;
                }
                stats.nnz += count;
                stats.touched += 1;
            }
            let sparse = count != 0 && count <= threshold;
            if sparse {
                stats.sparse += 1;
            } else {
                stats.full += 1;
            }
            for r in 0..self.rows {
                let i = g * self.rows + r;
                let w = &self.weights[i * 32..][..32];
                if sparse {
                    for &(j, d) in &changes[..count] {
                        self.dots[i] += i32::from(w[j]) * d;
                    }
                } else {
                    self.dots[i] = w
                        .iter()
                        .zip(x)
                        .map(|(&a, &b)| i32::from(a) * i32::from(b as i8))
                        .sum();
                }
            }
        }
        stats
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_groups_match_independent_full_dots() {
        for format in [ActType::Q8K, ActType::Q8_0] {
            let weights: Vec<_> = (0..512 * 7).map(|i| (i * 113 + 1) as i8).collect();
            let mut cache = Partials::new(&weights, 512, format, 4096).unwrap();
            let mut x = [-128i8; 512];
            for step in 0..40 {
                if step > 1 {
                    x[0] = if step % 2 == 0 { 127 } else { -128 };
                    x[256..258].fill(step);
                    x[480..].fill(-step);
                }
                let mut packed = Vec::new();
                for block in x.chunks(if format == ActType::Q8K { 256 } else { 32 }) {
                    packed.extend_from_slice(&[step as u8; 2]);
                    if format == ActType::Q8K {
                        packed.extend_from_slice(&[0; 2]);
                    }
                    packed.extend(block.iter().map(|&v| v as u8));
                    if format == ActType::Q8K {
                        packed.extend_from_slice(&[0; 32]);
                    }
                }
                let (dots, stats) = cache.update(&packed, 2).unwrap();
                assert_eq!(
                    stats,
                    match step {
                        0 => Stats {
                            full: 16,
                            ..Stats::default()
                        },
                        1 => Stats::default(),
                        _ => Stats {
                            nnz: 35,
                            touched: 3,
                            sparse: 2,
                            full: 1
                        },
                    }
                );
                for (i, w) in weights.chunks_exact(32).enumerate() {
                    let expected: i32 = (0..32)
                        .map(|j| i32::from(w[j]) * i32::from(x[i / 7 * 32 + j]))
                        .sum();
                    assert_eq!(dots[i].to_ne_bytes(), expected.to_ne_bytes());
                }
            }
        }
    }

    #[test]
    fn bounds() {
        assert!(Partials::new(&[0; 32], 32, ActType::Q8K, 1024).is_none());
        assert!(Partials::new(&[0; 32], 32, ActType::Q8_0, 37).is_none());
        let mut cache = Partials::new(&[1; 32], 32, ActType::Q8_0, 38).unwrap();
        assert!(cache.update(&[0; 33], 0).is_none());
        assert!(cache.update(&[0; 34], 33).is_none());
    }
}
