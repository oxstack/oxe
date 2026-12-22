//! Resident BF16 weight panels. No implicit selection by the inference engine.
use crate::{fitq::sealed::Engine, Buf, MAX_SLOTS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Mode {
    /// Separate FP32 multiply and add, increasing K. Exceptional lanes replay on host.
    Exact,
    /// HVX QFloat accumulation. Emulator uses FP32 as reference.
    QFloat,
    /// Convert both operands to half, accumulate on HMX and round output to half.
    Hmx,
}
#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub m: usize,
    pub k: usize,
    pub n: usize,
}
impl Shape {
    pub(crate) fn sizes(self) -> Result<[usize; 3], String> {
        let Self { m, k, n } = self;
        if !(32..=2048).contains(&m)
            || !(32..=8192).contains(&k)
            || !(32..=8192).contains(&n)
            || (m | k | n) & 31 != 0
            || k * n > 32 << 20
        {
            return Err("BF16: unsupported shape".into());
        }
        Ok([4 * m * k, 2 * n * k, 4 * m * n])
    }
}
pub(crate) fn weight(c: usize, i: usize, k: usize) -> usize {
    c / 32 * 32 * k + i / 2 * 64 + c % 32 * 2 + i % 2
}
pub(crate) fn float(x: u16) -> f32 {
    f32::from_bits(u32::from(x) << 16)
}

#[derive(Debug)]
pub struct Stats {
    /// Device kernel only, excluding upload, RPC, unpack and exceptional replay.
    pub us: u32,
    pub replayed: usize,
}
pub struct Plan<'a> {
    backend: &'a mut dyn Engine,
    buffers: Vec<Buf>,
    shape: Shape,
}
impl Drop for Plan<'_> {
    fn drop(&mut self) {
        while let Some(b) = self.buffers.pop() {
            if self.backend.free_last(b).is_err() {
                break;
            }
        }
    }
}
impl<'a> Plan<'a> {
    /// Upload row-major [N,K] BF16 bits once.
    pub fn new(backend: &'a mut impl Engine, shape: Shape, w: &[u16]) -> Result<Self, String> {
        let sizes = shape.sizes()?;
        if w.len() != sizes[1] / 2 || backend.fitq_slots()? > MAX_SLOTS - 4 {
            return Err("BF16: weights or slots".into());
        }
        let mut plan = Self {
            backend,
            buffers: Vec::with_capacity(3),
            shape,
        };
        for bytes in sizes {
            let b = plan.backend.alloc(0, bytes.next_multiple_of(4096))?;
            plan.buffers.push(b);
            if b.slot as usize >= MAX_SLOTS - 1 {
                return Err("BF16: preserve batch slot".into());
            }
        }
        // SAFETY: exclusive aligned mapping sized above, packed indices permute N*K.
        let packed =
            unsafe { std::slice::from_raw_parts_mut(plan.buffers[1].ptr.cast::<u16>(), w.len()) };
        for (c, row) in w.chunks_exact(shape.k).enumerate() {
            for (i, &v) in row.iter().enumerate() {
                packed[weight(c, i, shape.k)] = v;
            }
        }
        Ok(plan)
    }
    /// Row-major [M,K] FP32 input and [M,N] FP32 output.
    pub fn run(&mut self, x: &[f32], out: &mut [f32], mode: Mode) -> Result<Stats, String> {
        let Shape { m, k, n } = self.shape;
        if x.len() != m * k || out.len() != m * n {
            return Err("BF16: input or output size".into());
        }
        let (a, b, y) = (self.buffers[0], self.buffers[1], self.buffers[2]);
        // SAFETY: exclusive mapping of M*K floats, disjoint from caller slices.
        unsafe {
            a.ptr
                .cast::<f32>()
                .copy_from_nonoverlapping(x.as_ptr(), x.len())
        };
        let us = self
            .backend
            .execute_bf16([a.slot, b.slot, y.slot, m as _, k as _, n as _, 0, mode as _])?;
        let mut replayed = 0;
        // SAFETY: all mappings remain live after synchronous completion. HMX
        // initializes only the first 2*M*N bytes, accessed as row-major halves.
        if mode == Mode::Hmx {
            let halves = unsafe { std::slice::from_raw_parts(y.ptr.cast::<u16>(), m * n) };
            crate::tiles::halfs_to_f32s(halves, out);
        } else {
            // SAFETY: FP32 modes initialize the full M*N output mapping.
            unsafe {
                out.as_mut_ptr()
                    .copy_from_nonoverlapping(y.ptr.cast::<f32>(), out.len())
            };
            if mode == Mode::Exact {
                // SAFETY: immutable packed weights remain resident until drop.
                let w = unsafe { std::slice::from_raw_parts(b.ptr.cast::<u16>(), n * k) };
                for (index, dst) in out.iter_mut().enumerate() {
                    if !dst.is_finite() {
                        replayed += 1;
                        let (r, c) = (index / n, index % n);
                        *dst = (0..k).fold(0., |s, i| s + x[r * k + i] * float(w[weight(c, i, k)]));
                    }
                }
            }
        }
        Ok(Stats { us, replayed })
    }
}
