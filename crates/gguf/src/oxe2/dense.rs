//! Four rows per panel. Each SDOT operand holds the same four K
//! coordinates of all four rows. The inverse validates expanded codes.
use super::{invalid, Kind, Result};

impl Kind {
    pub fn dense_bytes(self) -> usize {
        match self {
            Self::Q4 => 148,
            Self::Q6 => 274,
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
                        for g in 0..16 {
                            let (l, s, h, t) = self.coords(g);
                            for j in (0..16).step_by(4) {
                                for r in 0..4 {
                                    let b = block(r);
                                    for p in j..j + 4 {
                                        let code =
                                            ((b[l + p] >> s) & 15) | (((b[h + p] >> t) & 3) << 4);
                                        dst.push(code.wrapping_sub(32));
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

    pub(super) fn restore_dense(self, src: &[u8], n: usize, rows: &mut [u8]) -> Result<()> {
        let stride = n * self.size();
        if !rows.len().is_multiple_of(4 * stride)
            || src.len() != rows.len() / self.size() * self.dense_bytes()
        {
            return Err(invalid());
        }
        for (panel, packed) in rows
            .chunks_exact_mut(4 * stride)
            .zip(src.chunks_exact(4 * n * self.dense_bytes()))
        {
            for (r, row) in panel.chunks_exact_mut(stride).enumerate() {
                for (b, w) in row
                    .chunks_exact_mut(self.size())
                    .zip(packed.chunks_exact(4 * self.dense_bytes()))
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
                            b[..192].fill(0);
                            b[208..].copy_from_slice(&w[64 + 2 * r..66 + 2 * r]);
                            for g in 0..16 {
                                b[192 + g] = w[4 * g + r];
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

#[cfg(test)]
mod tests {
    use super::*;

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
                kind.restore_dense(&data, n, &mut restored).unwrap();
                assert_eq!(source, restored);
                assert!(kind.restore_dense(&data[1..], n, &mut restored).is_err());
                assert!(kind
                    .restore_dense(&data, n, &mut restored[kind.size() * n..])
                    .is_err());
                // A bad scale or centered code must fail even when the
                // invalid high bits would disappear on reconstruction.
                match kind {
                    Kind::Q4 => data[0] |= 64,
                    Kind::Q6 => data[72] = 32,
                }
                assert!(kind.restore_dense(&data, n, &mut restored).is_err());
            }
        }
    }
}
