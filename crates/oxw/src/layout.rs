//! Eight output rows at one K block. All tile strides are cache-line multiples.
use half::f16;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum Layout {
    Raw = 0,
    MetalQ4k8x256 = 1,
    MetalQ5k8x256 = 2,
    MetalIq4xs = 3,
    Aarch64Q2kInterleaved = 4,
    Aarch64Q20Interleaved = 5,
}

use Layout::*;
impl Layout {
    pub fn select(target: &str, ty: u32) -> Self {
        match (target, ty) {
            ("metal-agx-v1" | "vulkan-coop-v1", 12) => MetalQ4k8x256,
            ("metal-agx-v1" | "vulkan-coop-v1", 13) => MetalQ5k8x256,
            ("metal-agx-v1" | "vulkan-coop-v1", 23) => MetalIq4xs,
            ("aarch64-oryon-v1" | "aarch64-apple-v1", 10) => Aarch64Q2kInterleaved,
            ("aarch64-oryon-v1" | "aarch64-apple-v1", 42) => Aarch64Q20Interleaved,
            _ => Raw,
        }
    }

    pub fn stride(self) -> usize {
        match self {
            Raw => 0,
            MetalQ4k8x256 => 1216,
            MetalQ5k8x256 => 1472,
            MetalIq4xs => 1152,
            Aarch64Q2kInterleaved => 2240,
            Aarch64Q20Interleaved => 576,
        }
    }

    pub fn block(self) -> usize {
        match self {
            Raw => 0,
            MetalQ4k8x256 => 144,
            MetalQ5k8x256 => 176,
            MetalIq4xs => 136,
            Aarch64Q2kInterleaved => 84,
            Aarch64Q20Interleaved => 18,
        }
    }

    pub fn width(self) -> usize {
        match self {
            Raw => 0,
            Aarch64Q20Interleaved => 64,
            _ => 256,
        }
    }

    /// Transpose one block into a zero-initialized tile.
    pub fn pack(self, b: &[u8], t: &mut [u8], r: usize) {
        assert!(r < 8 && b.len() == self.block() && t.len() == self.stride());
        match self {
            Raw => panic!("raw bytes are copied directly"),
            Aarch64Q2kInterleaved | Aarch64Q20Interleaved => {
                let k = self == Aarch64Q2kInterleaved;
                for i in 0..self.width() {
                    let (p, s) = qpos(k, i);
                    t[stripe(i, r)] = ((b[p] >> s) & 3).wrapping_sub(u8::from(!k));
                }
                if k {
                    t[2048 + r * 16..2064 + r * 16].copy_from_slice(&b[..16]);
                    t[2176 + 4 * r..2180 + 4 * r].copy_from_slice(&b[80..]);
                } else {
                    t[512 + 2 * r..514 + 2 * r].copy_from_slice(&b[..2]);
                }
            }
            _ => {
                let iq = self == MetalIq4xs;
                let five = self == MetalQ5k8x256;
                let base = if five { 1280 } else { 1024 };
                for j in 0..8 {
                    let p = j * 128 + r * 16;
                    let q = self.block() - 128 + j * 16;
                    t[p..p + 16].copy_from_slice(&b[q..q + 16]);
                    if iq {
                        t[base + j * 8 + r] = ((b[4 + j / 2] >> (4 * (j % 2))) & 15)
                            | (((b[2 + j / 4] >> (2 * (j % 4))) & 3) << 4);
                    } else {
                        t[base + j * 8 + r] = if j < 4 {
                            b[4 + j] & 63
                        } else {
                            (b[8 + j] & 15) | ((b[j] >> 6) << 4)
                        };
                        t[base + 64 + j * 8 + r] = if j < 4 {
                            b[8 + j] & 63
                        } else {
                            (b[8 + j] >> 4) | ((b[4 + j] >> 6) << 4)
                        };
                    }
                }
                if five {
                    for j in 0..2 {
                        let p = 1024 + 128 * j + 16 * r;
                        t[p..p + 16].copy_from_slice(&b[16 + j * 16..32 + j * 16]);
                    }
                }
                let (off, n) = if iq { (1088, 2) } else { (base + 128, 4) };
                t[off + n * r..off + n * (r + 1)].copy_from_slice(&b[..n]);
            }
        }
    }

    /// Reconstitute every bit, including signaling NaNs.
    pub fn inverse(self, t: &[u8], r: usize, b: &mut [u8]) {
        assert!(r < 8 && b.len() == self.block() && t.len() == self.stride());
        b.fill(0);
        match self {
            Raw => panic!("raw bytes are copied directly"),
            Aarch64Q2kInterleaved | Aarch64Q20Interleaved => {
                let k = self == Aarch64Q2kInterleaved;
                for i in 0..self.width() {
                    let (p, s) = qpos(k, i);
                    b[p] |= t[stripe(i, r)].wrapping_add(u8::from(!k)) << s;
                }
                if k {
                    b[..16].copy_from_slice(&t[2048 + r * 16..2064 + r * 16]);
                    b[80..].copy_from_slice(&t[2176 + r * 4..2180 + r * 4]);
                } else {
                    b[..2].copy_from_slice(&t[512 + 2 * r..514 + 2 * r]);
                }
            }
            _ => {
                let base = if self == MetalQ5k8x256 { 1280 } else { 1024 };
                for j in 0..8 {
                    let p = j * 128 + r * 16;
                    let q = self.block() - 128 + j * 16;
                    b[q..q + 16].copy_from_slice(&t[p..p + 16]);
                    let a = t[base + j * 8 + r];
                    if self == MetalIq4xs {
                        b[4 + j / 2] |= (a & 15) << (4 * (j % 2));
                        b[2 + j / 4] |= (a >> 4) << (2 * (j % 4));
                    } else {
                        let m = t[base + 64 + j * 8 + r];
                        if j < 4 {
                            b[4 + j] |= a;
                            b[8 + j] |= m;
                        } else {
                            b[j] |= (a >> 4) << 6;
                            b[4 + j] |= (m >> 4) << 6;
                            b[8 + j] = (a & 15) | (m << 4);
                        }
                    }
                }
                if self == MetalIq4xs {
                    b[..2].copy_from_slice(&t[1088 + 2 * r..1090 + 2 * r]);
                } else {
                    b[..4].copy_from_slice(&t[base + 128 + 4 * r..base + 132 + 4 * r]);
                }
                if self == MetalQ5k8x256 {
                    for j in 0..2 {
                        let p = 1024 + 128 * j + 16 * r;
                        b[16 + j * 16..32 + j * 16].copy_from_slice(&t[p..p + 16]);
                    }
                }
            }
        }
    }

    /// Scalar evaluator in ggml operation order (no contraction).
    pub fn value(self, t: &[u8], r: usize, i: usize) -> f32 {
        assert!(r < 8 && i < self.width() && t.len() == self.stride());
        let h = |p: usize| f16::from_le_bytes([t[p], t[p + 1]]).to_f32();
        match self {
            Raw => unreachable!(),
            Aarch64Q20Interleaved => h(512 + 2 * r) * (t[stripe(i, r)] as i8 as f32),
            Aarch64Q2kInterleaved => {
                let s = t[2048 + r * 16 + i / 16];
                h(2176 + 4 * r) * (s & 15) as f32 * t[stripe(i, r)] as f32
                    - h(2178 + 4 * r) * (s >> 4) as f32
            }
            _ => {
                let j = i / 32;
                let x = i % 32;
                let (g, l) = if self == MetalIq4xs {
                    (j, x % 16)
                } else {
                    (i / 64 * 2 + x / 16, x % 16)
                };
                let shift = if self == MetalIq4xs { x / 16 } else { j % 2 };
                let mut q = (t[g * 128 + 16 * r + l] >> (4 * shift)) & 15;
                if self == MetalIq4xs {
                    const LUT: [i8; 16] = [
                        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
                    ];
                    return h(1088 + 2 * r)
                        * (t[1024 + j * 8 + r] as f32 - 32.)
                        * LUT[q as usize] as f32;
                }
                let mut base = 1024;
                if self == MetalQ5k8x256 {
                    q |= ((t[1024 + x / 16 * 128 + r * 16 + l] >> j) & 1) << 4;
                    base += 256;
                }
                h(base + 128 + 4 * r) * t[base + j * 8 + r] as f32 * q as f32
                    - h(base + 130 + 4 * r) * t[base + 64 + j * 8 + r] as f32
            }
        }
    }
}

fn stripe(i: usize, r: usize) -> usize {
    i / 8 * 64 + r * 8 + i % 8
}

fn qpos(k: bool, i: usize) -> (usize, usize) {
    if k {
        (16 + i / 128 * 32 + i % 32, i / 32 % 4 * 2)
    } else {
        (2 + i / 4, i % 4 * 2)
    }
}
