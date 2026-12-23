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
pub(crate) fn minimum(k: usize, hmx: bool) -> usize {
    // Scale page, weight banks, 32 input rows (plus HMX halves), output banks.
    let (banks, input_bytes) = if hmx { (3, 6) } else { (2, 4) };
    2048 + banks * 64 * k + 32 * (input_bytes * k + 128)
}

pub struct Plan<'a>(Staging<'a>);
impl<'a> Plan<'a> {
    /// Upload one matrix and check for enough VTCM for all three modes.
    pub fn new(backend: &'a mut impl Engine, shape: Shape, w: &[u16]) -> Result<Self, String> {
        Self::new_for_mode(backend, shape, w, Mode::Hmx)
    }
    /// Preflight a specific mode on devices with smaller VTCM grants.
    pub fn new_for_mode(
        backend: &'a mut impl Engine,
        shape: Shape,
        w: &[u16],
        mode: Mode,
    ) -> Result<Self, String> {
        if w.len() != shape.sizes()?[1] / 2 {
            return Err("BF16: weights".into());
        }
        let mut stage = Staging::new(backend, &[shape], mode)?;
        stage.upload(0, w)?;
        Ok(Self(stage))
    }
    pub fn run(&mut self, x: &[f32], out: &mut [f32], mode: Mode) -> Result<Stats, String> {
        self.0.run(0, x, out, mode)
    }
}

struct Matrix {
    shape: Shape,
    bank: usize,
    offset: usize,
    loaded: bool,
}

pub(crate) type Pack<'a> = &'a mut dyn FnMut(&mut [u16], usize) -> Result<(), String>;
/// Shared input/output scratch and densely packed 64 MiB weight slots.
/// Matrix indices follow the order of the shapes passed to new.
pub struct Staging<'a> {
    pub(crate) backend: &'a mut dyn Engine,
    buffers: Vec<Buf>,
    matrices: Vec<Matrix>,
    pending: Option<(crate::fitq::Submission, usize, usize, Mode)>,
}
impl Drop for Staging<'_> {
    fn drop(&mut self) {
        self.release();
    }
}
impl<'a> Staging<'a> {
    pub(crate) fn empty(backend: &'a mut dyn Engine) -> Self {
        Self {
            backend,
            buffers: vec![],
            matrices: vec![],
            pending: None,
        }
    }
    pub(crate) fn busy(&self) -> bool {
        self.pending.is_some()
    }
    pub(crate) fn install(&mut self, shapes: &[Shape], mode: Mode) -> Result<(), String> {
        if !self.buffers.is_empty() {
            return Err("BF16: already staged".into());
        }
        let mut tmp = Staging::new(self.backend, shapes, mode)?;
        self.buffers = std::mem::take(&mut tmp.buffers);
        self.matrices = std::mem::take(&mut tmp.matrices);
        Ok(())
    }
    pub(crate) fn release(&mut self) {
        if let Some((cmd, ..)) = self.pending.take() {
            let _ = self.backend.stream_wait_u32_rsp(cmd);
        }
        while let Some(b) = self.buffers.pop() {
            if self.backend.free_last(b).is_err() {
                break;
            }
        }
    }
}
impl<'a> Staging<'a> {
    /// Allocate scratch for the largest input and output, preflight the selected
    /// mode, and assign tile-aligned offsets in order. Upload each index once
    /// before running it. Other modes are checked against the grant at run time.
    pub fn new(backend: &'a mut dyn Engine, shapes: &[Shape], mode: Mode) -> Result<Self, String> {
        const CAP: usize = 64 << 20;
        let available = (MAX_SLOTS - 1).saturating_sub(backend.fitq_slots()?);
        if shapes.is_empty() || available < 3 {
            return Err("BF16: shapes or slots".into());
        }
        let mut sizes = vec![0usize; 3];
        let mut matrices = Vec::new();
        for &shape in shapes {
            let [x, w, y] = shape.sizes()?;
            if (backend.vtcm_bytes() as usize) < minimum(shape.k, mode == Mode::Hmx) {
                return Err("BF16: insufficient VTCM".into());
            }
            sizes[0] = sizes[0].max(x);
            sizes[1] = sizes[1].max(y);
            if sizes[sizes.len() - 1] + w > CAP {
                if sizes.len() >= available {
                    return Err("BF16: preserve batch slot".into());
                }
                sizes.push(0);
            }
            let bank = sizes.len() - 1;
            matrices.push(Matrix {
                shape,
                bank,
                offset: sizes[bank],
                loaded: false,
            });
            sizes[bank] += w;
        }
        let mut stage = Self {
            backend,
            buffers: Vec::with_capacity(sizes.len()),
            matrices,
            pending: None,
        };
        for bytes in sizes {
            let b = stage.backend.alloc(0, bytes.next_multiple_of(4096))?;
            stage.buffers.push(b);
            if b.slot as usize >= MAX_SLOTS - 1 {
                return Err("BF16: preserve batch slot".into());
            }
        }
        Ok(stage)
    }
    /// Return the resident slot and the byte offset used by OP_BF16_GEMM.
    pub fn location(&self, index: usize) -> Option<(u32, usize)> {
        let entry = self.matrices.get(index)?;
        Some((self.buffers[entry.bank].slot, entry.offset))
    }
    /// Pack row-major [N,K] BF16 bits directly into this matrix's slot range.
    pub fn upload(&mut self, index: usize, w: &[u16]) -> Result<(), String> {
        self.upload_from(index, w.len(), |i| w[i])
    }
    /// Accept unaligned little-endian mmap spans without a conversion buffer.
    pub fn upload_le_bytes(&mut self, index: usize, raw_bf16_le: &[u8]) -> Result<(), String> {
        if !raw_bf16_le.len().is_multiple_of(2) {
            return Err("BF16: partial word".into());
        }
        self.upload_from(index, raw_bf16_le.len() / 2, |i| {
            u16::from_le_bytes([raw_bf16_le[2 * i], raw_bf16_le[2 * i + 1]])
        })
    }
    fn upload_from(
        &mut self,
        index: usize,
        len: usize,
        read: impl Fn(usize) -> u16,
    ) -> Result<(), String> {
        if self.pending.is_some() || self.backend.session_failed() {
            return Err("BF16: busy or failed".into());
        }
        let entry = self.matrices.get_mut(index).ok_or("BF16: matrix index")?;
        let shape = entry.shape;
        if len != shape.k * shape.n {
            return Err("BF16: weights".into());
        }
        // SAFETY: the layout reserves exactly 2*N*K bytes at a tile-aligned
        // offset in this bank. The exclusive borrow prevents concurrent runs.
        let packed = unsafe {
            std::slice::from_raw_parts_mut(
                self.buffers[entry.bank].ptr.add(entry.offset).cast::<u16>(),
                len,
            )
        };
        for c in 0..shape.n {
            for i in 0..shape.k {
                packed[weight(c, i, shape.k)] = read(c * shape.k + i);
            }
        }
        entry.loaded = true;
        Ok(())
    }
    /// Row-major [M,K] FP32 input and [M,N] FP32 output.
    pub fn run(
        &mut self,
        index: usize,
        x: &[f32],
        out: &mut [f32],
        mode: Mode,
    ) -> Result<Stats, String> {
        let rows = self
            .matrices
            .get(index)
            .ok_or("BF16: matrix index")?
            .shape
            .m;
        self.run_rows(index, rows, x, out, mode)
    }
    /// Run a prefix of up to shape.m rows. Only the DSP sees zero padding.
    pub fn run_rows(
        &mut self,
        index: usize,
        rows: usize,
        x: &[f32],
        out: &mut [f32],
        mode: Mode,
    ) -> Result<Stats, String> {
        let shape = self.matrices.get(index).ok_or("BF16: matrix index")?.shape;
        if rows > shape.m || out.len() != rows * shape.n {
            return Err("BF16: output size".into());
        }
        self.submit_rows(index, rows, x, mode)?;
        self.wait_rows(out)
    }
    /// Copy the input and submit. Without a doorbell the computation finishes
    /// synchronously and wait_rows still performs host readback.
    pub fn submit_rows(
        &mut self,
        index: usize,
        rows: usize,
        x: &[f32],
        mode: Mode,
    ) -> Result<(), String> {
        self.submit_with(index, rows, x, mode, None)
    }
    pub(crate) fn submit_with(
        &mut self,
        index: usize,
        rows: usize,
        x: &[f32],
        mode: Mode,
        pack: Option<Pack<'_>>,
    ) -> Result<(), String> {
        if self.pending.is_some() || self.backend.session_failed() {
            return Err("BF16: busy or failed".into());
        }
        let entry = self.matrices.get(index).ok_or("BF16: matrix index")?;
        let Shape { m, k, n } = entry.shape;
        if !entry.loaded || (self.backend.vtcm_bytes() as usize) < minimum(k, mode == Mode::Hmx) {
            return Err("BF16: missing weights or insufficient VTCM".into());
        }
        if rows == 0 || rows > m || x.len() != rows * k {
            return Err("BF16: input or output size".into());
        }
        let m = rows.next_multiple_of(32);
        let (a, b, y) = (self.buffers[0], self.buffers[entry.bank], self.buffers[1]);
        let packed = pack.is_some();
        if let Some(fill) = pack {
            if mode != Mode::Hmx || rows != m {
                return Err("BF16: packed HMX requires complete tiles".into());
            }
            // SAFETY: the exclusive activation slot holds m*k FP32 values and is idle.
            fill(
                unsafe { std::slice::from_raw_parts_mut(a.ptr.cast::<u16>(), m * k) },
                k,
            )?;
        } else {
            // SAFETY: exclusive mapping of M*K floats, disjoint from caller slices.
            unsafe {
                a.ptr
                    .cast::<f32>()
                    .copy_from_nonoverlapping(x.as_ptr(), x.len());
                a.ptr
                    .cast::<f32>()
                    .add(x.len())
                    .write_bytes(0, (m - rows) * k)
            };
        }
        let cmd = self.backend.stream_submit_bf16([
            a.slot,
            b.slot,
            y.slot,
            m as _,
            k as _,
            n as _,
            entry.offset as u32,
            if packed { 3 } else { mode as _ },
        ])?;
        self.pending = Some((cmd, index, rows, mode));
        Ok(())
    }
    /// Complete the pending command, replaying exceptional Exact lanes.
    pub fn wait_rows(&mut self, out: &mut [f32]) -> Result<Stats, String> {
        self.wait_rows_with(out, |src, dst| {
            crate::tiles::halfs_to_f32s(src, dst);
            Ok(())
        })
    }
    pub fn wait_rows_with(
        &mut self,
        out: &mut [f32],
        convert: impl FnOnce(&[u16], &mut [f32]) -> Result<(), String>,
    ) -> Result<Stats, String> {
        let (cmd, index, m, mode) = self.pending.take().ok_or("BF16: no submission")?;
        let us = self.backend.stream_wait_u32_rsp(cmd)?[0];
        let entry = &self.matrices[index];
        let Shape { k, n, .. } = entry.shape;
        if out.len() != m * n {
            return Err("BF16: output size".into());
        }
        let (a, b, y) = (self.buffers[0], self.buffers[entry.bank], self.buffers[1]);
        let mut replayed = 0;
        // SAFETY: all mappings remain live after synchronous completion. HMX
        // initializes only the first 2*M*N bytes, accessed as row-major halves.
        if mode == Mode::Hmx {
            let halves = unsafe { std::slice::from_raw_parts(y.ptr.cast::<u16>(), m * n) };
            convert(halves, out)?;
        } else {
            // SAFETY: FP32 modes initialize the full M*N output mapping.
            unsafe {
                out.as_mut_ptr()
                    .copy_from_nonoverlapping(y.ptr.cast::<f32>(), out.len())
            };
            if mode == Mode::Exact {
                // SAFETY: the submission copied m*k values and has completed.
                let x = unsafe { std::slice::from_raw_parts(a.ptr.cast::<f32>(), m * k) };

                // SAFETY: immutable packed weights remain resident until drop.
                let w = unsafe {
                    std::slice::from_raw_parts(b.ptr.add(entry.offset).cast::<u16>(), n * k)
                };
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{emu::Emu, Backend};

    #[test]
    fn wire_offset_and_vtcm_bounds() {
        for (mode, limit) in [(0, 2_103_296), (1, 2_103_296), (2, 3_151_872)] {
            for grant in [limit - 1, limit] {
                let mut d = Emu::new(grant, 1);
                for bytes in [4 * 32 * 8192, 2 * 32 * 8192 + 4096, 4096] {
                    d.alloc(0, bytes).unwrap();
                }
                for offset in [1, 4097, 4224, u32::MAX - 127, 4096] {
                    let result = d.execute_bf16([0, 1, 2, 32, 8192, 32, offset, mode]);
                    assert_eq!(result.is_ok(), offset == 4096 && grant == limit);
                }
            }
        }
    }
}
