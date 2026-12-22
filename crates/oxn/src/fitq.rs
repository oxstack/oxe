//! Native FITQ 2.0, pre-rotated signed A8 input. No implicit backend selection.
use crate::{Backend, Buf, MAX_SLOTS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Code {
    Fq2 = 4,
    Fq2p5 = 5,
    Fq3 = 6,
    Fq3p5 = 7,
    Fq4 = 8,
    Fq6 = 12,
    Plain8 = 16,
}
impl Code {
    pub fn centre_delta2(self) -> i32 {
        match self {
            Self::Fq2 | Self::Fq2p5 => -45,
            Self::Fq3 => -38,
            Self::Fq3p5 => -42,
            Self::Fq4 => -57,
            _ => 0,
        }
    }
}
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub code: Code,
}
impl Shape {
    pub fn sizes(self, scaled: bool) -> Result<[usize; 3], String> {
        let Self { m, k, n, code } = self;
        if !(1..=2048).contains(&m)
            || m & 63 != 0
            || !(1..=8192).contains(&k)
            || k & 127 != 0
            || !(1..=8192).contains(&n)
            || n & 31 != 0
            || scaled && n & 127 != 0
        {
            return Err("FITQ2: unsupported shape".into());
        }
        Ok([
            m * k
                + m * k / 32
                + if scaled {
                    m * k / 32 + 4 + n * 4 + n / 8
                } else {
                    0
                },
            k * n * (code as usize) / 16,
            m * n * 4,
        ])
    }
}
pub struct Scale<'a> {
    /// Row-major [M,K/128].
    pub alpha: &'a [f32],
    pub unit: f32,
    pub row: &'a [f32],
    /// Output sign bits, LSB first, one means negative.
    pub signs: &'a [u8],
}
pub enum Output<'a> {
    /// Twice the exact centred dot, preserving half-integer centres.
    Raw(&'a mut [i32]),
    Probe(&'a mut [i32]),
    Scaled(Scale<'a>, &'a mut [f32]),
}
#[derive(Debug, Default, Copy, Clone)]
pub struct Stats {
    pub us: u32,
    pub cycles: u32,
    pub probe_cycles: u32,
    pub probe_vectors: u32,
    pub vectors: u32,
    pub workers: u32,
    pub vtcm: u32,
}

pub(crate) mod sealed {
    use super::*;
    pub trait Engine: Backend {
        fn fitq_slots(&mut self) -> Result<usize, String>;
        fn execute_fitq(&mut self, a: [u32; 8]) -> Result<[u32; 12], String>;
    }
}
/// Four exclusive session-0 mappings, including two weight slots capped at 64 MiB each.
/// The backend borrow prevents remapping or releasing a slot during execution.
pub struct Staging<'a> {
    backend: &'a mut dyn sealed::Engine,
    buf: Vec<Buf>,
    next: usize,
}
impl Drop for Staging<'_> {
    fn drop(&mut self) {
        while let Some(b) = self.buf.pop() {
            if self.backend.free_last(b).is_err() {
                break;
            }
        }
    }
}
impl<'a> Staging<'a> {
    pub fn new(backend: &'a mut impl sealed::Engine, shape: Shape) -> Result<Self, String> {
        let [x, w, y] = shape.sizes(shape.n & 127 == 0)?;
        if backend.vtcm_bytes() < 512 * 1024 || backend.fitq_slots()? > MAX_SLOTS - 1 - 4 {
            return Err("FITQ2: insufficient VTCM or mapping slots".into());
        }
        let mut s = Self {
            backend,
            buf: Vec::with_capacity(4),
            next: 0,
        };
        for size in [x, w, w, y] {
            let b = s.backend.alloc(0, size.next_multiple_of(4096))?;
            s.buf.push(b);
            if b.slot as usize >= MAX_SLOTS - 1 {
                return Err("FITQ2: preserve batch slot".into());
            }
        }
        Ok(s)
    }
    /// `act` is signed row-major [M,K]. Sums are computed during crouton packing.
    pub fn run(
        &mut self,
        shape: Shape,
        act: &[i8],
        weights: &[u8],
        output: Output<'_>,
    ) -> Result<Stats, String> {
        let Shape { m, k, n, code } = shape;
        let (mode, len) = match &output {
            Output::Raw(o) => (0, o.len()),
            Output::Scaled(_, o) => (1, o.len()),
            Output::Probe(o) => (2, o.len()),
        };
        let [xb, wb, yb] = shape.sizes(mode == 1)?;
        let (x, w, y) = (self.buf[0], self.buf[1 + self.next], self.buf[3]);
        if act.len() != m * k
            || weights.len() != wb
            || len != m * n
            || xb > x.len
            || wb > w.len
            || yb > y.len
        {
            return Err("FITQ2: buffer size".into());
        }
        // SAFETY: sealed backends allocate distinct live mappings; bounds checked above.
        let data = unsafe { std::slice::from_raw_parts_mut(x.ptr, xb) };
        for (r, row) in act.chunks_exact(k).enumerate() {
            for (b, block) in row.as_chunks::<128>().0.iter().enumerate() {
                let mut sum = 0i32;
                for (l, &a) in block.iter().enumerate() {
                    let i = (b * m + r / 64 * 64) * 128
                        + l / 32 * 2048
                        + r % 64 / 4 * 128
                        + l % 32 * 4
                        + r % 4;
                    data[i] = a as u8 ^ 128;
                    sum += a as i32;
                }
                let off = m * k + (b * m + r) * 4;
                data[off..off + 4].copy_from_slice(&sum.to_le_bytes());
            }
        }
        if let Output::Scaled(s, _) = &output {
            if s.row.len() != n
                || s.alpha.len() != m * k / 128
                || s.signs.len() != n / 8
                || !s.unit.is_finite()
                || !s.row.iter().chain(s.alpha).all(|x| x.is_finite())
            {
                return Err("FITQ2: invalid scales".into());
            }
            let mut pos = m * k + m * k / 32;
            for val in (0..k / 128)
                .flat_map(|b| (0..m).map(move |r| s.alpha[r * (k / 128) + b]))
                .chain([s.unit])
                .chain(s.row.iter().copied())
            {
                data[pos..pos + 4].copy_from_slice(&val.to_le_bytes());
                pos += 4;
            }
            data[pos..].copy_from_slice(s.signs);
        }
        // SAFETY: exclusive weight mapping, validated size; synchronous command.
        unsafe { w.ptr.copy_from_nonoverlapping(weights.as_ptr(), wb) };
        let v = self.backend.execute_fitq([
            x.slot, w.slot, y.slot, m as _, k as _, n as _, code as _, mode,
        ])?;
        self.next ^= 1;
        let dst = match output {
            Output::Raw(o) | Output::Probe(o) => o.as_mut_ptr().cast::<u8>(),
            Output::Scaled(_, o) => o.as_mut_ptr().cast(),
        };
        // SAFETY: synchronous completion, both slices have yb live bytes.
        unsafe { dst.copy_from_nonoverlapping(y.ptr, yb) };
        Ok(Stats {
            us: v[0],
            cycles: v[1],
            probe_cycles: v[2],
            probe_vectors: v[3],
            vectors: v[4],
            workers: v[5],
            vtcm: v[6],
        })
    }
}

/// Scalar oracle for four consecutive signed HMX weights. Not a device fallback.
pub fn reference_step(shape: Shape, w: &[u8], n: usize, k: usize) -> [i8; 4] {
    let code = shape.code as usize;
    if code == 16 {
        return std::array::from_fn(|l| (w[n * shape.k + k + l] ^ 128) as i8);
    }
    let base = ((k / 16) * (shape.n / 16) + n / 16) * code * 16;
    let word = |i: usize| u32::from_le_bytes(w[base + i * 4..base + i * 4 + 4].try_into().unwrap());
    let b = match code {
        5 => 10,
        7 => 6,
        _ => 8,
    };
    let t = n % 16 * 4 + k % 16 / 4;
    let end = (t + 1) * b;
    let i = (end - 1) / 32;
    let pair = (u64::from(word((i + 2 * b - 1) % (2 * b))) << 32) | u64::from(word(i));
    let x = (pair >> (32 * (i + 1) - end)) as u32 & if code == 7 { 0xffffff } else { u32::MAX };
    let lo = x.wrapping_mul([0xa4b0a0d3, 0x56a38bfb, 0x67bc822d, 0xed744423][t % 4]);
    let hi = x.wrapping_mul([0xca260199, 0xe0a3bae7, 0x30541ca5, 0x6764aa37][t % 4]);
    let f = match code {
        6 => 1,
        7 | 8 => 2,
        12 => 4,
        _ => 0,
    };
    let fine = if f == 0 {
        0
    } else {
        word(2 * b + t * f / 8) >> (t * f % 8)
    };
    std::array::from_fn(|l| {
        let a = lo >> (l * 8);
        let h = hi >> (l * 8);
        let q = (a & 15)
            + (a >> 4 & 15)
            + match code {
                6 | 7 => 0,
                12 => (h & 15) + (h >> 4 & 15),
                _ => h & 15,
            };
        let v = (fine >> (l * 8)) & ((1 << f) - 1);
        (match code {
            12 => (3 * q + 4 * v) as i32 - 120,
            6 => (q + 8 * v) as i32,
            _ => (q + 4 * v) as i32,
        }) as i8
    })
}

#[cfg(test)]
mod tests {
    use super::{sealed::Engine, *};
    use crate::emu::Emu;

    #[test]
    fn wire_rejects_bad_shapes_modes_codes_slots_and_missing_metadata() {
        let mut emu = Emu::new(1 << 20, 1);
        for bytes in [12288, 4096, 8192] {
            emu.alloc(0, bytes).unwrap();
        }
        let good = [0, 1, 2, 64, 128, 32, 4, 0];
        emu.execute_fitq(good).unwrap();
        for (i, value) in [
            (0, 42),
            (1, 2),
            (2, 0),
            (3, 0),
            (4, 63),
            (5, 33),
            (6, 9),
            (7, 3),
            (7, 1),
            (3, 128),
            (6, 10),
            (5, 64),
        ] {
            let mut bad = good;
            bad[i] = value;
            assert!(emu.execute_fitq(bad).is_err(), "{bad:?}");
        }
    }

    #[test]
    fn staging_leaves_batch_headroom_and_releases_slots() {
        let mut emu = Emu::new(1 << 20, 1);
        let s = Shape {
            m: 64,
            k: 128,
            n: 32,
            code: Code::Fq2,
        };
        for _ in 0..MAX_SLOTS - 5 {
            emu.alloc(0, 4096).unwrap();
        }
        drop(Staging::new(&mut emu, s).unwrap());
        assert_eq!(emu.alloc(0, 4096).unwrap().slot as usize, MAX_SLOTS - 5);
        assert!(Staging::new(&mut emu, s).is_err());
        assert_eq!(emu.fitq_slots().unwrap(), MAX_SLOTS - 4);
    }
}
