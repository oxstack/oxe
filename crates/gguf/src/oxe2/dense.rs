//! Four rows per panel. Each SDOT operand holds the same four K
//! coordinates of all four rows. The inverse validates expanded codes.
use super::{invalid, Kind, Result};

impl Kind {
    pub fn dense_bytes(self) -> usize {
        match self {
            Self::Q4 => 148,
            Self::Q6 => 210,
        }
    }
    pub(super) fn pack_dense(self, rows: &[u8], n: usize) -> Vec<u8> {
        let stride = self.size() * n;
        let mut dst = Vec::with_capacity(rows.len() / self.size() * self.dense_bytes());
        for panel in rows.chunks_exact(4 * stride) {
            for i in 0..n {
                let block = |r: usize| &panel[r * stride + i * self.size()..][..self.size()];
                let mut emit = |f: &dyn Fn(&[u8]) -> u8| {
                    for r in 0..4 {
                        dst.push(f(block(r)));
                    }
                };
                match self {
                    Self::Q4 => {
                        for g in 0..8 {
                            emit(&|b| {
                                if g < 4 {
                                    b[4 + g] & 63
                                } else {
                                    (b[8 + g] & 15) | ((b[g] >> 6) << 4)
                                }
                            });
                        }
                        for g in 0..8 {
                            emit(&|b| {
                                if g < 4 {
                                    b[8 + g] & 63
                                } else {
                                    (b[8 + g] >> 4) | ((b[4 + g] >> 6) << 4)
                                }
                            });
                        }
                        for j in [0, 2] {
                            for r in 0..4 {
                                dst.extend(&block(r)[j..j + 2]);
                            }
                        }
                        for j in (16..144).step_by(4) {
                            for r in 0..4 {
                                dst.extend(&block(r)[j..j + 4]);
                            }
                        }
                    }
                    Self::Q6 => {
                        for g in 0..16 {
                            emit(&|b| b[192 + g]);
                        }
                        for r in 0..4 {
                            dst.extend(&block(r)[208..210]);
                        }
                        // Three high-six-bit signed codes and the fourth
                        // split across their low two bits. No padding.
                        for base in (0..16).step_by(4) {
                            for g in 0..3 {
                                for j in (0..16).step_by(4) {
                                    for r in 0..4 {
                                        let b = block(r);
                                        for p in j..j + 4 {
                                            let code = |i| {
                                                let (l, s, h, t) = self.coords(i);
                                                let raw = ((b[l + p] >> s) & 15)
                                                    | (((b[h + p] >> t) & 3) << 4);
                                                raw ^ 32
                                            };
                                            dst.push(
                                                (code(base + g) << 2)
                                                    | ((code(base + 3) >> (2 * g)) & 3),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        dst
    }

    pub(super) fn restore_dense(
        self,
        legacy: bool,
        src: &[u8],
        n: usize,
        rows: &mut [u8],
    ) -> Result<()> {
        let bytes = if legacy { 274 } else { self.dense_bytes() };
        let stride = n * self.size();
        if !rows.len().is_multiple_of(4 * stride) || src.len() != rows.len() / self.size() * bytes {
            return Err(invalid());
        }
        for (panel, packed) in rows
            .chunks_exact_mut(4 * stride)
            .zip(src.chunks_exact(4 * n * bytes))
        {
            for (r, row) in panel.chunks_exact_mut(stride).enumerate() {
                for (b, w) in row
                    .chunks_exact_mut(self.size())
                    .zip(packed.chunks_exact(4 * bytes))
                {
                    match self {
                        Self::Q4 => {
                            for j in 0..4 {
                                let [s, m, u, v] = [0, 32, 16, 48].map(|i| w[i + 4 * j + r]);
                                if (s | m | u | v) > 63 {
                                    return Err(invalid());
                                }
                                b[4 + j] = s | ((u >> 4) << 6);
                                b[8 + j] = m | ((v >> 4) << 6);
                                b[12 + j] = (u & 15) | (v << 4);
                            }
                            for j in [0, 2] {
                                let i = 64 + j * 4 + r * 2;
                                b[j..j + 2].copy_from_slice(&w[i..i + 2]);
                            }
                            for j in 0..128 {
                                b[16 + j] = w[80 + 16 * (j / 4) + 4 * r + j % 4];
                            }
                        }
                        Self::Q6 => {
                            b[208..].copy_from_slice(&w[64 + 2 * r..66 + 2 * r]);
                            for g in 0..16 {
                                b[192 + g] = w[4 * g + r];
                            }
                            if !legacy {
                                restore_q6(w, r, b);
                                continue;
                            }
                            b[..192].fill(0);
                            for g in 0..16 {
                                let (l, s, h, t) = self.coords(g);
                                for j in 0..16 {
                                    let code = w[72 + 64 * g + 16 * (j / 4) + 4 * r + j % 4]
                                        .wrapping_add(32);
                                    if code > 63 {
                                        return Err(invalid());
                                    }
                                    b[l + j] |= (code & 15) << s;
                                    b[h + j] |= (code >> 4) << t;
                                }
                            }
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

// Reassemble four independent bytes per word. Mask before each
// cross-byte shift so neighbouring codes cannot affect one another.
fn restore_q6(w: &[u8], r: usize, b: &mut [u8]) {
    const LOW: u32 = 0x0f0f0f0f;
    const TWO: u32 = 0x03030303;
    for half in 0..2 {
        for j in 0..4 {
            let codes = |bank: usize| {
                let at = 72 + 384 * half + 192 * bank + 16 * j + 4 * r;
                let [x, y, z] = [0, 64, 128]
                    .map(|off| u32::from_le_bytes(w[at + off..at + off + 4].try_into().unwrap()));
                let last = (x & TWO) | ((y & TWO) << 2) | ((z & TWO) << 4);
                [x >> 2, y >> 2, z >> 2, last].map(|v| (v & 0x3f3f3f3f) ^ 0x20202020)
            };
            let lo = codes(0);
            let hi = codes(1);
            for g in 0..4 {
                let k = 64 * half + 16 * g + 4 * j;
                b[k..k + 4].copy_from_slice(&((lo[g] & LOW) | ((hi[g] & LOW) << 4)).to_le_bytes());
            }
            for g in 0..2 {
                let k = 128 + 32 * half + 16 * g + 4 * j;
                let qh = (lo[g] >> 4 & TWO)
                    | ((lo[g + 2] >> 4 & TWO) << 2)
                    | ((hi[g] >> 4 & TWO) << 4)
                    | ((hi[g + 2] >> 4 & TWO) << 6);
                b[k..k + 4].copy_from_slice(&qh.to_le_bytes());
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[expect(clippy::chunks_exact_to_as_chunks)]
    fn expanded_q6_remains_readable() {
        let mut old = vec![0; 4 * 274];
        let mut restored = vec![0; 4 * 210];
        // Centered zero maps to ql=0, qh=0xaa.
        Kind::Q6
            .restore_dense(true, &old, 1, &mut restored)
            .unwrap();
        for block in restored.chunks_exact(210) {
            assert_eq!(block[..128], [0; 128]);
            assert_eq!(block[128..192], [0xaa; 64]);
        }
        old[72] = 32;
        assert!(Kind::Q6
            .restore_dense(true, &old, 1, &mut restored)
            .is_err());
    }

    #[test]
    fn dense_inverse_and_bounds() {
        for kind in [Kind::Q4, Kind::Q6] {
            for n in [1, 3, 8] {
                let mut state = 7u32;
                let source: Vec<_> = (0..12 * n * kind.size())
                    .map(|_| {
                        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                        (state >> 24) as u8
                    })
                    .collect();
                let mut data = kind.pack_dense(&source, n);
                let mut restored = vec![0; source.len()];
                kind.restore_dense(false, &data, n, &mut restored).unwrap();
                assert_eq!(source, restored);
                assert!(kind
                    .restore_dense(false, &data[1..], n, &mut restored)
                    .is_err());
                assert!(kind
                    .restore_dense(false, &data, n, &mut restored[kind.size() * n..])
                    .is_err());
                // A bad scale or centered code must fail even when the
                // invalid high bits would disappear on reconstruction.
                match kind {
                    Kind::Q4 => data[0] |= 64,
                    Kind::Q6 => continue, // every packed bit pattern is legal
                }
                assert!(kind.restore_dense(false, &data, n, &mut restored).is_err());
            }
        }
    }
}
