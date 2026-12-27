//! Native FITQ 2.0, pre-rotated signed A8 input. No implicit backend selection.
use crate::{Backend, Buf, MAX_SLOTS};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Code {
    /// Model ID 7. Raw outputs use offset 128, scaled outputs use the fractional centre.
    T1p5 = 3,
    Fq2 = 4,
    Fq2p5 = 5,
    Fq3 = 6,
    Fq3p5 = 7,
    Fq4 = 8,
    Fq6 = 12,
    Plain8 = 16,
}
impl Code {
    /// Apply one K128 raw result in native activation scaling order.
    /// Raw T1p5 is twice the signed dot. Its fractional centre correction
    /// must be included before the integer-to-float conversion.
    #[inline]
    pub fn scale_raw_block(self, raw: i32, sum: i32, alpha: f32) -> f32 {
        if self == Self::T1p5 {
            (raw * 128 + sum * 421) as f32 * (alpha / 256.)
        } else {
            raw as f32 * (0.5 * alpha)
        }
    }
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
    /// Opt in to HVX QFloat accumulation and rotation. Rounding differs from
    /// Scaled. Requires DSP support for mode 3. Emulation uses FP32 as reference.
    ScaledQFloat(Scale<'a>, &'a mut [f32]),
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
    /// MoE only: A8 blocks refined at a half-step on the device.
    pub refined: u32,
}

/// A session-0 command. Complete it on the same backend before reusing its slots.
#[must_use]
pub struct Submission(pub(crate) Completion);
pub(crate) enum Completion {
    Completed([u32; 12]),
    #[cfg(feature = "device")]
    InFlight(u32),
}
/// Low-level FITQ/BF16 doorbell. Prefer the typed staging methods, which
/// retain the mappings and drain outstanding work on drop.
pub trait Stream {
    fn stream_submit_bf16(&mut self, a: [u32; 8]) -> Result<Submission, String>;
    fn stream_submit_fitq(&mut self, a: [u32; 8]) -> Result<Submission, String>;
    fn stream_submit_moe(&mut self, a: [u32; 8]) -> Result<Submission, String>;
    fn stream_wait_u32_rsp(&mut self, p: Submission) -> Result<[u32; 12], String>;
}
pub(crate) fn check_slots(a: &[u32; 8]) -> Result<(), String> {
    if a[..3].iter().any(|&slot| slot as usize >= MAX_SLOTS - 1) {
        return Err("FITQ2: reserved slot".into());
    }
    Ok(())
}
pub(crate) mod sealed {
    use super::*;
    pub trait Engine: Backend + Stream {
        fn fitq_slots(&mut self) -> Result<usize, String>;
        fn execute_bf16(&mut self, a: [u32; 8]) -> Result<u32, String>;
        fn execute_moe(&mut self, a: [u32; 8]) -> Result<[u32; 12], String>;
        fn execute_fitq(&mut self, a: [u32; 8]) -> Result<[u32; 12], String>;
    }
}
fn pack_rows(data: &mut [u8], act: &[i8], m: usize, k: usize) {
    pack_quads(data, act, m, m, k);
}

// The MoE panel has a fixed 64-row stride, including the padded last panel.
// Dense input uses the same crouton layout across all M rows.
fn pack_quads(data: &mut [u8], act: &[i8], rows: usize, m: usize, k: usize) {
    for r in (0..rows).step_by(4) {
        for b in 0..k / 128 {
            let off = (b * m + r / 64 * 64) * 128 + r % 64 / 4 * 128;
            let mut sums = [0i32; 4];
            for lane in 0..8 {
                let at = off + lane / 2 * 2048 + lane % 2 * 64;
                let quad = &mut data[at..][..64];
                let rows: [&[i8]; 4] =
                    std::array::from_fn(|i| &act[(r + i) * k + b * 128 + lane * 16..][..16]);
                #[cfg(target_arch = "aarch64")]
                {
                    use std::arch::aarch64::*;
                    // SAFETY: each row spans 16 bytes, the interleaved
                    // destination spans 4*16 bytes. Signed partial sums fit i16.
                    unsafe {
                        let [a, b, c, d] = std::array::from_fn(|i| {
                            let v = vld1q_s8(rows[i].as_ptr());
                            sums[i] += i32::from(vaddlvq_s8(v));
                            veorq_u8(vreinterpretq_u8_s8(v), vdupq_n_u8(128))
                        });
                        vst4q_u8(quad.as_mut_ptr(), uint8x16x4_t(a, b, c, d));
                    }
                }
                #[cfg(not(target_arch = "aarch64"))]
                for (j, dst) in quad.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                    for i in 0..4 {
                        sums[i] += i32::from(rows[i][j]);
                        dst[i] = rows[i][j] as u8 ^ 128;
                    }
                }
            }
            for (i, sum) in sums.iter().enumerate() {
                let pos = m * k + (b * m + r + i) * 4;
                data[pos..pos + 4].copy_from_slice(&sum.to_le_bytes());
            }
        }
    }
}

/// Binary-compatible with fitq::activation::Activation128.
#[derive(Clone, Copy)]
#[repr(C)]
pub struct BlockAct {
    pub q: [i8; 128],
    pub scale: f32,
    pub sum: i32,
}
const _: () = {
    assert!(std::mem::size_of::<BlockAct>() == 136);
    assert!(std::mem::offset_of!(BlockAct, scale) == 128);
    assert!(std::mem::offset_of!(BlockAct, sum) == 132);
};

/// One independent K block. Pass an empty alpha slice for raw projections.
/// Signed zero pads to 0x80 in the HMX unsigned activation format.
pub fn pack_crouton_k_block(
    croutons: &mut [u8],
    sums: &mut [i32],
    alphas: &mut [f32],
    src: &[BlockAct],
    m_pad: usize,
) -> Result<(), String> {
    if !(64..=2048).contains(&m_pad)
        || !m_pad.is_multiple_of(64)
        || src.len() > m_pad
        || croutons.len() != 128 * m_pad
        || sums.len() != m_pad
        || (!alphas.is_empty() && alphas.len() != m_pad)
    {
        return Err("FITQ2: block size".into());
    }
    const ZERO: BlockAct = BlockAct {
        q: [0; 128],
        scale: 0.,
        sum: 0,
    };
    for r in (0..m_pad).step_by(4) {
        let rows: [_; 4] = std::array::from_fn(|i| src.get(r + i).unwrap_or(&ZERO));
        for (i, row) in rows.iter().enumerate() {
            sums[r + i] = row.sum;
            if !alphas.is_empty() {
                alphas[r + i] = row.scale;
            }
        }
        let off = r / 64 * 8192 + r % 64 / 4 * 128;
        for lane in 0..8 {
            let at = off + lane / 2 * 2048 + lane % 2 * 64;
            let quad = &mut croutons[at..at + 64];
            #[cfg(target_arch = "aarch64")]
            {
                use std::arch::aarch64::*;
                // SAFETY: each 128-byte row covers eight lanes and quad covers four interleaved lanes.
                unsafe {
                    let [a, b, c, d] = rows.map(|row| {
                        veorq_u8(
                            vreinterpretq_u8_s8(vld1q_s8(row.q.as_ptr().add(lane * 16))),
                            vdupq_n_u8(128),
                        )
                    });
                    vst4q_u8(quad.as_mut_ptr(), uint8x16x4_t(a, b, c, d));
                }
            }
            #[cfg(not(target_arch = "aarch64"))]
            for (j, dst) in quad.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                for i in 0..4 {
                    dst[i] = rows[i].q[lane * 16 + j] as u8 ^ 128;
                }
            }
        }
    }
    Ok(())
}
/// Split the first three slices into K/128 independent chunks for parallel packing.
/// On reuse these slices are empty. Tail contains unit, row scales and signs.
pub struct PreparedSlot<'a> {
    pub croutons: &'a mut [u8],
    pub sums: &'a mut [i32],
    pub alphas: &'a mut [f32],
    pub tail: &'a mut [u8],
    pub weights: &'a mut [u8],
}
pub enum PreparedOutput<'a> {
    Raw(&'a mut [i32]),
    Scaled(&'a mut [f32]),
}

impl<'a> Staging<'a> {
    /// Scope auto doorbell dispatch to a prefill pass. Explicit on/off
    /// choices remain under the control of the FastRPC host.
    pub fn prefill_stream(&mut self, active: bool) {
        self.banks.backend.prefill_stream(active);
    }
    fn idle(&self) -> Result<(), String> {
        if self.pending.is_some()
            || self.banks.busy()
            || self.banks.backend.session_failed()
            || self.held.is_some_and(|s| s != 0)
            || (self.lanes.len() > 1 && self.held.is_none())
        {
            Err("FITQ2: busy or failed".into())
        } else {
            Ok(())
        }
    }
    /// Prompt-only gated attention for 16 query heads and two Q8 KV heads.
    /// Reuse the dense slots. No activation or weight layout survives this call.
    pub fn gated_q8_prompt(
        &mut self,
        tokens: usize,
        pack: impl FnOnce(&mut [u16], &mut [u8]) -> Result<(), String>,
    ) -> Result<&[u16], String> {
        use crate::{AttnFlags, AttnParams};
        self.idle()?;
        if !(64..=2048).contains(&tokens)
            || !tokens.is_multiple_of(64)
            || !self.banks.backend.supports_attn_v2()
        {
            return Err("FITQ2: unsupported Q8 attention".into());
        }
        let [kv, q, y] = [self.buf[0], self.buf[1], self.buf[3]];
        let elements = tokens * 16 * 256;
        let stride = tokens * 272;
        if q.len < 4 * elements
            || kv.len < 4 * stride
            || y.len < 2 * elements
            || ![q, kv, y].iter().all(|b| b.ptr.cast::<u16>().is_aligned())
        {
            return Err("FITQ2: attention storage".into());
        }
        self.prepared = None;
        self.reusable = None;
        // SAFETY: idle, exclusive, distinct mappings with lengths and alignment
        // checked above. The packing callback cannot retain either borrow.
        unsafe {
            pack(
                std::slice::from_raw_parts_mut(q.ptr.cast(), 2 * elements),
                std::slice::from_raw_parts_mut(kv.ptr, 4 * stride),
            )?;
        }
        let params = AttnParams {
            q_slot: q.slot,
            kv_slot: kv.slot,
            v_off: (2 * stride) as u32,
            o_slot: y.slot,
            gate_off: (2 * elements) as u32,
            nq: tokens as u32,
            nkv: tokens as u32,
            hq: 16,
            hkv: 2,
            kv_head_stride_elems: stride as u32,
            flags: AttnFlags::CAUSAL | AttnFlags::GATED | AttnFlags::KV_Q8,
            head_dim: 256,
            ..Default::default()
        }
        .with_scale(1. / 16.);
        self.banks.backend.attn(0, &params)?;
        // SAFETY: synchronous FP16 row-major writeback, exclusively borrowed
        // until the caller releases the view. No padded rows are exposed.
        Ok(unsafe { std::slice::from_raw_parts(y.ptr.cast(), elements) })
    }

    /// Install resident banks above the four FITQ slots. Only one command
    /// may own the shared doorbell at a time, including across formats.
    pub fn install_bf16(
        &mut self,
        shapes: &[crate::bf16::Shape],
        mode: crate::bf16::Mode,
    ) -> Result<(), String> {
        self.idle()?;
        self.banks.install(shapes, mode)
    }
    pub fn upload_bf16(&mut self, index: usize, bytes: &[u8]) -> Result<(), String> {
        self.idle()?;
        self.banks.upload_le_bytes(index, bytes)
    }
    pub fn submit_bf16(
        &mut self,
        index: usize,
        rows: usize,
        x: &[f32],
        mode: crate::bf16::Mode,
    ) -> Result<(), String> {
        self.idle()?;
        self.banks.submit_rows(index, rows, x, mode)
    }
    /// Mode 3 uses host-interleaved FP16 HMX tiles. Requires the matching skeleton.
    pub fn submit_packed_hmx(
        &mut self,
        index: usize,
        rows: usize,
        x: &[f32],
        mut pack: impl FnMut(&mut [u16], usize) -> Result<(), String>,
    ) -> Result<(), String> {
        self.idle()?;
        self.banks
            .submit_with(index, rows, x, crate::bf16::Mode::Hmx, Some(&mut pack))
    }
    pub fn wait_bf16(
        &mut self,
        out: &mut [f32],
        convert: impl FnOnce(&[u16], &mut [f32]) -> Result<(), String>,
    ) -> Result<crate::bf16::Stats, String> {
        self.banks.wait_rows_with(out, convert)
    }
    /// Allocate BF16 banks above this staging area, preserving LIFO teardown.
    pub fn bf16(
        &mut self,
        shapes: &[crate::bf16::Shape],
        mode: crate::bf16::Mode,
    ) -> Result<crate::bf16::Staging<'_>, String> {
        self.idle()?;
        crate::bf16::Staging::new(self.banks.backend, shapes, mode)
    }
    /// Reuse requires a successfully completed projection with the same M, K
    /// and scaling format. The caller is responsible for input identity.
    pub fn prepare_buffers(
        &mut self,
        shape: Shape,
        scaled: bool,
        reuse_x: bool,
    ) -> Result<PreparedSlot<'_>, String> {
        self.idle()?;
        self.prepared = None;
        let [xb, wb, yb] = shape.sizes(scaled)?;
        let [x, w, y] = [self.buf[0], self.buf[1 + self.next], self.buf[3]];
        let Shape { m, k, .. } = shape;
        if xb > x.len
            || wb > w.len
            || yb > y.len
            || reuse_x && self.reusable != Some((m, k, scaled))
        {
            return Err("FITQ2: capacity or reuse".into());
        }
        self.prepared = Some((shape, scaled));
        self.reusable = None;
        // SAFETY: distinct exclusive live mappings checked against the validated sizes.
        let (data, weights) = unsafe {
            (
                std::slice::from_raw_parts_mut(x.ptr, xb),
                std::slice::from_raw_parts_mut(w.ptr, wb),
            )
        };
        let (croutons, rest) = data.split_at_mut(m * k);
        let (sums, rest) = rest.split_at_mut(m * k / 32);
        let (alphas, tail) = rest.split_at_mut(if scaled { m * k / 32 } else { 0 });
        let len = if reuse_x { 0 } else { m * k / 128 };
        // SAFETY: the mappings are page aligned, offsets are multiples of four,
        // all bit patterns valid and the three regions disjoint.
        unsafe {
            Ok(PreparedSlot {
                croutons: &mut croutons[..len * 128],
                sums: std::slice::from_raw_parts_mut(sums.as_mut_ptr().cast(), len),
                alphas: std::slice::from_raw_parts_mut(
                    alphas.as_mut_ptr().cast(),
                    if scaled { len } else { 0 },
                ),
                tail,
                weights,
            })
        }
    }
    /// Submit the current direct buffers after all packing workers have joined.
    /// Call wait_prepared before modifying any slot.
    pub fn submit_prepared(&mut self) -> Result<(), String> {
        self.submit_scaled(false)
    }
    pub fn submit_scaled(&mut self, qfloat: bool) -> Result<(), String> {
        self.idle()?;
        let (shape, scaled) = self.prepared.take().ok_or("FITQ2: no buffers")?;
        let Shape { m, k, n, code } = shape;
        let cmd = self.banks.backend.stream_submit_fitq([
            self.buf[0].slot,
            self.buf[1 + self.next].slot,
            self.buf[3].slot,
            m as _,
            k as _,
            n as _,
            code as _,
            if scaled && qfloat { 3 } else { scaled as _ },
        ])?;
        self.pending = Some(Pending {
            command: cmd,
            elements: m * n,
            scaled,
            dense_input: Some((m, k)),
        });
        self.next ^= 1;
        Ok(())
    }
    /// Stage native expert weights. Finish with wait_prepared and Scaled output.
    pub fn submit_moe(&mut self, k: usize, ff: usize, experts: &[Expert]) -> Result<(), String> {
        let batch = self.prepare_moe_native(k, ff, experts, 0)?;
        batch.check_vtcm(0)?;
        let len = batch.yb / 4;
        let cmd = batch.backend.stream_submit_moe(batch.cmd)?;
        self.pending = Some(Pending {
            command: cmd,
            elements: len,
            scaled: true,
            dense_input: None,
        });
        Ok(())
    }
    /// Drain a dense or MoE submission and copy exactly its logical output.
    pub fn wait_prepared(&mut self, out: PreparedOutput<'_>) -> Result<Stats, String> {
        self.wait_with(out, |src, dst| {
            dst.copy_from_slice(src);
            Ok(())
        })
    }
    /// Drain a scaled command and borrow the padded rows in place.
    pub fn wait_scaled_view(&mut self) -> Result<&[f32], String> {
        self.wait_scaled_rows().map(|(_, rows)| rows)
    }
    /// Return the DSP counters and padded row view without copying the padding.
    pub fn wait_scaled_rows(&mut self) -> Result<(Stats, &[f32]), String> {
        let pending = self.pending.take().ok_or("FITQ2: no submission")?;
        let response = self.banks.backend.stream_wait_u32_rsp(pending.command)?;
        self.reusable = pending.dense_input.map(|(m, k)| (m, k, pending.scaled));
        if !pending.scaled {
            return Err("FITQ2: expected scaled output".into());
        }
        // SAFETY: the completed command initialized exactly this validated
        // extent. The mutable borrow prevents resubmission while it is read.
        let bytes = unsafe { std::slice::from_raw_parts(self.buf[3].ptr, pending.elements * 4) };
        Ok((Stats::from_response(response), output_view(bytes)?))
    }
    pub fn wait_with(
        &mut self,
        out: PreparedOutput<'_>,
        copy: impl FnOnce(&[u8], &mut [u8]) -> Result<(), String>,
    ) -> Result<Stats, String> {
        let Pending {
            command: cmd,
            elements: len,
            scaled,
            dense_input,
        } = self.pending.take().ok_or("FITQ2: no submission")?;
        let v = self.banks.backend.stream_wait_u32_rsp(cmd)?;
        self.reusable = dense_input.map(|(m, k)| (m, k, scaled));
        let dst = match out {
            PreparedOutput::Raw(o) if !scaled && o.len() == len => o.as_mut_ptr().cast::<u8>(),
            PreparedOutput::Scaled(o) if scaled && o.len() == len => o.as_mut_ptr().cast::<u8>(),
            _ => return Err("FITQ2: output".into()),
        };
        // SAFETY: completed command and exact validated output byte count.
        unsafe {
            copy(
                std::slice::from_raw_parts(self.buf[3].ptr, len * 4),
                std::slice::from_raw_parts_mut(dst, len * 4),
            )?
        };
        Ok(Stats::from_response(v))
    }
    pub fn dispatch(&mut self, out: PreparedOutput<'_>) -> Result<Stats, String> {
        self.submit_prepared()?;
        self.wait_prepared(out)
    }
}

struct Pending {
    command: Submission,
    elements: usize,
    scaled: bool,
    // Only a dense projection leaves the activation layout intact.
    dense_input: Option<(usize, usize)>,
}
/// Four dense mappings, optionally followed by disjoint MoE preparation banks.
/// The backend borrow prevents remapping or releasing a slot during execution.
pub struct Staging<'a> {
    banks: crate::bf16::Staging<'a>,
    buf: Vec<Buf>,
    next: usize,
    prepared: Option<(Shape, bool)>,
    reusable: Option<(usize, usize, bool)>,
    pending: Option<Pending>,
    lanes: Vec<[Lane; 2]>,
    held: Option<usize>,
    cache: u64,
}
impl Drop for Staging<'_> {
    fn drop(&mut self) {
        if let Some(pending) = self.pending.take() {
            let _ = self.banks.backend.stream_wait_u32_rsp(pending.command);
        }
        if let Some(held) = self.held.take() {
            let _ = self.banks.backend.set_resmode(held, false);
        }
        self.banks.release();
        while let Some(b) = self.buf.pop() {
            if self.banks.backend.free_last(b).is_err() {
                break;
            }
        }
    }
}
impl<'a> Staging<'a> {
    pub fn new(backend: &'a mut impl sealed::Engine, shape: Shape) -> Result<Self, String> {
        Self::allocate(backend, shape.sizes(shape.n & 127 == 0)?)
    }
    fn allocate(
        backend: &'a mut impl sealed::Engine,
        [x, w, y]: [usize; 3],
    ) -> Result<Self, String> {
        if backend.vtcm_bytes() < 512 * 1024 || backend.fitq_slots()? > MAX_SLOTS - 1 - 4 {
            return Err("FITQ2: insufficient VTCM or mapping slots".into());
        }
        let mut s = Self {
            banks: crate::bf16::Staging::empty(backend),
            buf: Vec::with_capacity(4),
            next: 0,
            prepared: None,
            reusable: None,
            pending: None,
            lanes: Vec::new(),
            held: None,
            cache: 0,
        };
        for size in [x, w, w, y] {
            let b = s.banks.backend.alloc(0, size.next_multiple_of(4096))?;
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
        self.idle()?;
        self.prepared = None;
        self.reusable = None;
        let (mode, len) = match &output {
            Output::Raw(o) => (0, o.len()),
            Output::Scaled(_, o) => (1, o.len()),
            Output::ScaledQFloat(_, o) => (3, o.len()),
            Output::Probe(o) => (2, o.len()),
        };
        let [xb, wb, yb] = shape.sizes(mode & 1 != 0)?;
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
        pack_rows(data, act, m, k);
        if let Output::Scaled(s, _) | Output::ScaledQFloat(s, _) = &output {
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
        let v = self.banks.backend.execute_fitq([
            x.slot, w.slot, y.slot, m as _, k as _, n as _, code as _, mode,
        ])?;
        self.next ^= 1;
        let dst = match output {
            Output::Raw(o) | Output::Probe(o) => o.as_mut_ptr().cast::<u8>(),
            Output::Scaled(_, o) | Output::ScaledQFloat(_, o) => o.as_mut_ptr().cast(),
        };
        // SAFETY: synchronous completion, both slices have yb live bytes.
        unsafe { dst.copy_from_nonoverlapping(y.ptr, yb) };
        Ok(Stats::from_response(v))
    }
}
impl Stats {
    fn from_response(v: [u32; 12]) -> Self {
        Self {
            us: v[0],
            cycles: v[1],
            probe_cycles: v[2],
            probe_vectors: v[3],
            vectors: v[4],
            workers: v[5],
            vtcm: v[6],
            refined: v[7],
        }
    }
}

#[derive(Clone, Copy)]
pub struct Projection<'a> {
    pub code: Code,
    pub weights: &'a [u8],
    pub unit: f32,
    pub row: &'a [f32],
    /// LSB first. None means all positive, not an identity transform.
    pub out_signs: Option<&'a [u8]>,
}
#[derive(Clone, Copy)]
pub struct Expert<'a> {
    /// Signed pre-rotated rows, and one FP32 scale per 128 values.
    pub act: &'a [i8],
    pub alpha: &'a [f32],
    pub gate: Projection<'a>,
    pub up: Projection<'a>,
    pub down: Projection<'a>,
    pub down_signs: Option<&'a [u8]>,
}
/// Fixed workspace, M64 panels and exact gate/up dot history for A8 refinement.
/// Reuse x only when the down panel cannot overwrite x's preserved sums and alpha.
pub(crate) fn moe_vtcm(k: usize, ff: usize) -> usize {
    moe_qfloat_vtcm(k, ff) + 3 * k * ff
}
pub(crate) fn moe_qfloat_vtcm(k: usize, ff: usize) -> usize {
    let panels = if 68 * ff > 64 * k {
        (68 * k).next_multiple_of(2048) + 68 * ff
    } else {
        68 * k
    };
    (512 << 10) + panels.next_multiple_of(2048) + 512 * ff
}

pub(crate) fn moe_sizes(
    k: usize,
    ff: usize,
    descs: &[(usize, [Code; 3])],
) -> Result<[usize; 3], String> {
    if !(1..=32).contains(&descs.len())
        || !(128..=2048).contains(&k)
        || !(128..=512).contains(&ff)
        || (k | ff) & 127 != 0
    {
        return Err("FITQ2_MOE: unsupported shape".into());
    }
    let (mut x, mut w, mut y) = (256, 0, 0);
    for &(m, codes) in descs {
        if !(1..=2048).contains(&m) {
            return Err("FITQ2_MOE: rows".into());
        }
        x += m.div_ceil(64) * 68 * k;
        w += codes
            .iter()
            .map(|&c| k * ff / 16 * c as usize)
            .sum::<usize>()
            + 12
            + (2 * ff + k) * 33 / 8
            + ff / 8;
        y += m * k * 4;
    }
    if x.max(w).max(y) > 64 << 20 {
        return Err("FITQ2_MOE: staging cap".into());
    }
    Ok([x, w, y])
}
fn layout(k: usize, ff: usize, experts: &[Expert], streamed: bool) -> Result<[usize; 3], String> {
    if k == 0 || experts.len() > 32 {
        return Err("FITQ2_MOE: dimensions".into());
    }
    let descs: Vec<_> = experts
        .iter()
        .map(|e| (e.act.len() / k, [e.gate.code, e.up.code, e.down.code]))
        .collect();
    let sizes = moe_sizes(k, ff, &descs)?;
    for e in experts {
        if e.act.len() % k != 0
            || e.alpha.len() != e.act.len() / 128
            || !e.alpha.iter().all(|x| x.is_finite())
            || e.down_signs.is_some_and(|s| s.len() != ff / 8)
        {
            return Err("FITQ2_MOE: invalid input".into());
        }
        for (p, n) in [(e.gate, ff), (e.up, ff), (e.down, k)] {
            if p.weights.len() != k * ff / 16 * p.code as usize
                || p.row.len() != n
                || !p.unit.is_finite()
                || (!streamed && !p.row.iter().all(|x| x.is_finite()))
                || p.out_signs.is_some_and(|s| s.len() != n / 8)
            {
                return Err("FITQ2_MOE: invalid projection".into());
            }
        }
    }
    Ok(sizes)
}
// Gather sixteen coarse words per tile, undoing the LE byte permutation
// during the gather. Interleave their high bytes across the four tiles.
#[cfg(target_arch = "aarch64")]
fn transpose_group<const C: usize>(src: &[u8], dst: &mut [u8]) {
    use std::arch::aarch64::*;
    assert!(matches!(C, 3 | 5 | 7) && src.len() == C * 128 && dst.len() == C * 128);
    let bytes = if C == 5 { 5 } else { 3 };
    // SAFETY: each half-tile has C * 16 bytes. Table reads cover 48 or 80
    // bytes. Each 64-byte store owns one half of a 128-byte plane. C=7
    // has four additional planes of unpermuted fine bytes.
    unsafe {
        for half in 0..2 {
            let mut high = [vdupq_n_u8(0); 4];
            let mut low = [vdupq_n_u8(0); 4];
            for tile in 0..4 {
                let base = (2 * tile + half) * C * 16;
                let ptr = src[base..].as_ptr();
                let gather = |field| {
                    let idx: [u8; 16] =
                        std::array::from_fn(|i| ((i * bytes + field) ^ 3usize) as u8);
                    let index = vld1q_u8(idx.as_ptr());
                    if C == 5 {
                        let first = vqtbl4q_u8(vld1q_u8_x4(ptr), index);
                        vqtbx1q_u8(
                            first,
                            vld1q_u8(ptr.add(64)),
                            vsubq_u8(index, vdupq_n_u8(64)),
                        )
                    } else {
                        vqtbl3q_u8(vld1q_u8_x3(ptr), index)
                    }
                };
                high[tile] = gather(0);
                if C == 5 {
                    let lanes = uint8x16x4_t(gather(4), gather(3), gather(2), gather(1));
                    vst4q_u8(dst[128 * (1 + tile) + half * 64..].as_mut_ptr(), lanes);
                } else {
                    low[2 * (tile % 2)] = gather(2);
                    low[2 * (tile % 2) + 1] = gather(1);
                    if tile % 2 == 1 {
                        let lanes = uint8x16x4_t(low[0], low[1], low[2], low[3]);
                        vst4q_u8(dst[128 * (1 + tile / 2) + half * 64..].as_mut_ptr(), lanes);
                    }
                    if C == 7 {
                        let start = 128 * (3 + tile) + half * 64;
                        dst[start..start + 64].copy_from_slice(&src[base + 48..base + 112]);
                    }
                }
            }
            let lanes = uint8x16x4_t(high[0], high[1], high[2], high[3]);
            vst4q_u8(dst[half * 64..].as_mut_ptr(), lanes);
        }
    }
}
// Transpose the coarse ring into four columns of 32 lanes per group.
// The MSB-first coarse stream uses little-endian words; fine bytes do not.
pub(crate) fn transpose<const INVERSE: bool>(src: &[u8], dst: &mut [u8], code: Code) {
    let c = code as usize;
    if !matches!(code, Code::T1p5 | Code::Fq2p5 | Code::Fq3p5) {
        dst.copy_from_slice(src);
        return;
    }
    let bytes = if c == 5 { 5 } else { 3 };
    for (s, d) in src.chunks_exact(128 * c).zip(dst.chunks_exact_mut(128 * c)) {
        #[cfg(target_arch = "aarch64")]
        if !INVERSE {
            match c {
                3 => transpose_group::<3>(s, d),
                5 => transpose_group::<5>(s, d),
                7 => transpose_group::<7>(s, d),
                _ => unreachable!(),
            }
            continue;
        }
        for tile in 0..4 {
            for lane in 0..32 {
                let base = (tile * 2 + lane / 16) * 16 * c;
                let col = lane % 16;
                let mut put = |i: usize, j: usize| if INVERSE { d[i] = s[j] } else { d[j] = s[i] };
                put(base + ((col * bytes) ^ 3), 4 * lane + tile);
                let low = 128
                    + if c == 5 {
                        128 * tile + 4 * lane
                    } else {
                        128 * (tile / 2) + 4 * lane + 2 * (tile % 2)
                    };
                for l in 0..bytes - 1 {
                    put(base + (((col + 1) * bytes - 1 - l) ^ 3), low + l);
                }
                if c == 7 {
                    for l in 0..4 {
                        put(base + 48 + 4 * col + l, 128 * (3 + tile) + 4 * lane + l);
                    }
                }
            }
        }
    }
}
fn put_signs(dst: &mut [u8], src: Option<&[u8]>) {
    if let Some(s) = src {
        dst.copy_from_slice(s)
    } else {
        dst.fill(0)
    }
}
impl<'a> Staging<'a> {
    /// Size two reusable weight mappings to this batch (at most 64 MiB each).
    pub fn for_moe(
        backend: &'a mut impl sealed::Engine,
        k: usize,
        ff: usize,
        experts: &[Expert],
    ) -> Result<Self, String> {
        let sizes = layout(k, ff, experts, false)?;
        if (backend.vtcm_bytes() as usize) < moe_qfloat_vtcm(k, ff) {
            return Err("FITQ2_MOE: insufficient VTCM".into());
        }
        Self::allocate(backend, sizes)
    }
    /// One synchronous command. Results are concatenated without padded rows.
    /// K and FF are multiples of 128 up to 2048 and 512. Each of up to 32
    /// experts supplies 1..=2048 rows. The DSP uses FP32 HVX arithmetic and
    /// refines blocks near A8 half-steps; unlike raw GEMM this is not a
    /// bit-exact FP32 contract across backends.
    pub fn moe(
        &mut self,
        k: usize,
        ff: usize,
        experts: &[Expert],
        dst: &mut [f32],
    ) -> Result<Stats, String> {
        self.prepare_moe_native(k, ff, experts, 0)?.run(dst)
    }
    /// As `prepare_moe`, but copies native FITQ streams without transposing them.
    /// Prefer this for a single invocation rather than a reused batch.
    pub fn prepare_moe_native(
        &mut self,
        k: usize,
        ff: usize,
        experts: &[Expert],
        offset: usize,
    ) -> Result<ResidentMoe<'_>, String> {
        self.stage_moe(k, ff, experts, offset, false)
    }
    /// Upload once at a four-byte aligned byte offset in the selected weight slot.
    /// Transpose FQ2.5/FQ3.5 into vector planes without expanding either stream.
    /// The returned borrow pins all three mappings until the batch is dropped.
    pub fn prepare_moe(
        &mut self,
        k: usize,
        ff: usize,
        experts: &[Expert],
        offset: usize,
    ) -> Result<ResidentMoe<'_>, String> {
        self.stage_moe(k, ff, experts, offset, true)
    }
    fn stage_moe(
        &mut self,
        k: usize,
        ff: usize,
        experts: &[Expert],
        offset: usize,
        packed: bool,
    ) -> Result<ResidentMoe<'_>, String> {
        self.idle()?;
        self.prepared = None;
        self.reusable = None;
        let [xb, wb, yb] = layout(k, ff, experts, false)?;
        let (x, w, y) = (self.buf[0], self.buf[1 + self.next], self.buf[3]);
        if xb > x.len
            || offset & 3 != 0
            || offset >= 64 << 20
            || offset > w.len
            || wb > w.len - offset
            || yb > y.len
            || (self.banks.backend.vtcm_bytes() as usize) < moe_qfloat_vtcm(k, ff)
        {
            return Err("FITQ2_MOE: buffer or VTCM size".into());
        }
        // SAFETY: exclusive borrow of distinct live mappings, validated payloads above.
        let (data, weights) = unsafe {
            (
                std::slice::from_raw_parts_mut(x.ptr, xb),
                std::slice::from_raw_parts_mut(w.ptr.add(offset), wb),
            )
        };
        let upload = MoePayload {
            x: data,
            w: weights,
        }
        .pack(k, ff, experts, packed, None, false)
        .map_err(|e| e.to_string())?;
        self.next ^= 1;
        Ok(ResidentMoe {
            backend: self.banks.backend,
            cmd: [
                x.slot,
                w.slot,
                y.slot,
                experts.len() as _,
                k as _,
                ff as _,
                offset as _,
                if packed { 4 } else { 0 },
            ],
            x,
            y,
            yb,
            upload,
        })
    }
}
/// A producer can fill one bank while the owner runs the other. Only ordinary
/// slices cross the thread boundary. The backend and output mappings stay on
/// the FastRPC owner. No command can be published after a partial read.
pub struct MoeBank<'a> {
    x: &'a mut [u8],
    w: &'a mut [u8],
    command: Option<([u32; 8], usize)>,
    cache: Option<(usize, &'a mut u64)>,
}

/// A pager may lend a single projection at a time, including from a reusable
/// direct-I/O buffer. Return the adjacent row scales with the stream so that
/// first touch never faults the file mapping just to load its scales. Both
/// slices are consumed before requesting the next projection.
pub trait MoeSource {
    fn load(&mut self, expert: usize, projection: usize) -> std::io::Result<(&[u8], &[f32])>;
}

#[derive(Clone, Copy)]
struct Lane {
    x: Buf,
    w: Buf,
    y: Buf,
    cmd: Option<Buf>,
}

pub struct MoeRunner<'a> {
    backend: &'a mut dyn sealed::Engine,
    lanes: [Option<Lane>; 2],
    held: &'a mut Option<usize>,
}

impl Staging<'_> {
    /// Additional mapped bytes beyond the ordinary four dense slots. A second
    /// PD needs its own output, weights and a single OXN_OP_BATCH descriptor.
    pub fn pipeline_bytes(sessions: usize) -> Result<usize, String> {
        match sessions {
            1..=4 => Ok(MOE_X + (sessions - 1) * (2 * (MOE_X + MOE_W) + MOE_Y + 4096)),
            _ => Err("FITQ2_MOE: expected 1..=4 sessions".into()),
        }
    }

    /// Select the pipeline after accounting for dense staging and the rest
    /// of the graph. Only an unset session count may shrink to one PD.
    pub fn pipeline_plan(requested: Option<&str>, headroom: u64) -> Result<(usize, u64), String> {
        let sessions = match requested {
            Some(value) => value
                .parse()
                .map_err(|_| "FITQ expects 1..=4 device sessions")?,
            None if Self::pipeline_bytes(2)? as u64 <= headroom => 2,
            None => 1,
        };
        Ok((sessions, Self::pipeline_bytes(sessions)? as u64))
    }

    /// Borrow two disjoint preparation banks when provisioned. Basic staging
    /// still supports one bank, for small shapes and slot-constrained callers.
    pub fn moe_banks(
        &mut self,
        layer: usize,
    ) -> Result<(MoeRunner<'_>, MoeBank<'_>, Option<MoeBank<'_>>), String> {
        self.idle()?;
        self.prepared = None;
        self.reusable = None;
        // Each PD owns a complete pair. Move HOLD at most once per MoE
        // layer in each direction, never between its consecutive commands.
        let (first, second) = if self.lanes.is_empty() {
            (
                Lane {
                    x: self.buf[0],
                    w: self.buf[1 + layer % 2],
                    y: self.buf[3],
                    cmd: None,
                },
                None,
            )
        } else {
            let pair = self.lanes[layer % self.lanes.len()];
            let side = layer / self.lanes.len() % 2;
            (pair[side], Some(pair[1 - side]))
        };
        fn bank(lane: Lane, cache: Option<(usize, &mut u64)>) -> MoeBank<'_> {
            // SAFETY: the private lanes above select distinct live mappings.
            // The borrow of Staging prevents reuse, free or remap until the
            // scoped producer and all synchronous consumers have returned.
            unsafe {
                MoeBank {
                    x: std::slice::from_raw_parts_mut(lane.x.ptr, lane.x.len),
                    w: std::slice::from_raw_parts_mut(lane.w.ptr, lane.w.len),
                    command: None,
                    cache,
                }
            }
        }
        Ok((
            MoeRunner {
                backend: self.banks.backend,
                lanes: [Some(first), second],
                held: &mut self.held,
            },
            bank(first, Some((layer, &mut self.cache))),
            second.map(|lane| bank(lane, None)),
        ))
    }
}

const MOE_X: usize = 2048 * 68 * 2048 / 64 + 4096;
const MOE_W: usize = 64 << 20;
const MOE_Y: usize = 2048 * 2048 * 4;

impl<'a> Staging<'a> {
    /// Reserve all mappings before installing BF16 banks. No mapping changes
    /// or heap allocation on the dispatch path. Hold VTCM on just one PD.
    pub fn new_pipelined(
        backend: &'a mut impl sealed::Engine,
        shape: Shape,
    ) -> Result<Self, String> {
        let sessions = backend.sessions();
        Self::pipeline_bytes(sessions)?;
        if sessions > 1 && !backend.supports_batch() {
            return Err("FITQ2_MOE: multi-PD requires batch support".into());
        }
        let mut s = Self::new(backend, shape)?;
        if s.buf[3].slot as usize >= MAX_SLOTS - 2 {
            return Err("FITQ2_MOE: preserve batch slot".into());
        }
        let x1 = s.banks.backend.alloc(0, MOE_X)?;
        s.buf.push(x1);
        let primary = Lane {
            x: s.buf[0],
            w: s.buf[1],
            y: s.buf[3],
            cmd: None,
        };
        s.lanes.push([
            primary,
            Lane {
                x: x1,
                w: s.buf[2],
                ..primary
            },
        ]);
        for session in 1..sessions {
            let mut reserve = |size, commands| {
                let b = if commands {
                    s.banks.backend.alloc_commands(session, size)?
                } else {
                    s.banks.backend.alloc(session, size)?
                };
                s.buf.push(b);
                if b.slot as usize >= MAX_SLOTS - 1 {
                    return Err(String::from("FITQ2_MOE: preserve batch slot"));
                }
                Ok(b)
            };
            let y = reserve(MOE_Y, false)?;
            let cmd = Some(reserve(4096, true)?);
            let mut lane = || -> Result<Lane, String> {
                Ok(Lane {
                    x: reserve(MOE_X, false)?,
                    w: reserve(MOE_W, false)?,
                    y,
                    cmd,
                })
            };
            s.lanes.push([lane()?, lane()?]);
        }
        if sessions > 1 {
            s.banks.backend.set_resmode(0, true)?;
            s.held = Some(0);
        }
        Ok(s)
    }
}

impl MoeRunner<'_> {
    fn select(&mut self, session: usize) -> Result<(), String> {
        if self.lanes[1].is_some() && self.backend.sessions() > 1 && *self.held != Some(session) {
            if let Some(prev) = *self.held {
                self.backend.set_resmode(prev, false)?;
                *self.held = None;
            }
            self.backend.set_resmode(session, true)?;
            *self.held = Some(session);
        }
        Ok(())
    }

    /// Restore the dense PD before returning to the trunk, even on a loader error.
    pub fn finish(mut self) -> Result<(), String> {
        self.select(0)
    }

    pub fn run(&mut self, bank: &MoeBank<'_>, qfloat: bool) -> Result<&[f32], String> {
        let (mut cmd, yb) = bank.command.ok_or("FITQ2_MOE: incomplete bank")?;
        let lane = self
            .lanes
            .iter()
            .flatten()
            .find(|lane| {
                std::ptr::eq(lane.x.ptr, bank.x.as_ptr())
                    && std::ptr::eq(lane.w.ptr, bank.w.as_ptr())
            })
            .copied()
            .ok_or("FITQ2_MOE: foreign bank")?;
        let (k, ff) = (cmd[4] as usize, cmd[5] as usize);
        let need = if qfloat {
            moe_qfloat_vtcm(k, ff)
        } else {
            moe_vtcm(k, ff)
        };
        if yb > lane.y.len || (self.backend.vtcm_bytes() as usize) < need {
            return Err("FITQ2_MOE: output or VTCM capacity".into());
        }
        cmd[..3].copy_from_slice(&[lane.x.slot, lane.w.slot, lane.y.slot]);
        if qfloat {
            cmd[7] |= 8;
        }
        let session = lane.x.session as usize;
        self.select(session)?;
        if let Some(slot) = lane.cmd {
            let mut sub = crate::BatchCmd {
                op: crate::OP_FITQ2_MOE,
                ver: crate::OXN_PROTO_VER,
                a: [0; 14],
            };
            sub.a[..8].copy_from_slice(&cmd);
            // SAFETY: dedicated page-sized mapping, no pending command.
            // The synchronous batch consumes this single 64-byte descriptor.
            unsafe { slot.ptr.cast::<crate::BatchCmd>().write(sub) };
            self.backend.batch(
                session,
                &crate::BatchArgs {
                    cmd_slot: slot.slot,
                    count: 1,
                    ..Default::default()
                },
            )?;
        } else {
            self.backend.execute_moe(cmd)?;
        }
        // SAFETY: the synchronous command wrote exactly the validated logical
        // rows. Only the runner can reuse Y, after this borrow ends.
        output_view(unsafe { std::slice::from_raw_parts(lane.y.ptr, yb) })
    }
}

impl MoeBank<'_> {
    pub fn prepare(
        &mut self,
        k: usize,
        ff: usize,
        experts: &[Expert<'_>],
        packed: bool,
        source: Option<&mut dyn MoeSource>,
    ) -> std::io::Result<()> {
        self.command = None;
        let [xb, wb, yb] =
            layout(k, ff, experts, source.is_some()).map_err(std::io::Error::other)?;
        // Forty FQ6 shared experts fit at fixed offsets in the unused tails of
        // the two 64 MiB dense weight banks. No pointer identity or route hash
        // is trusted. Compare each stream byte-for-byte before eliding a write,
        // including after a larger dense or routed job overwrote that region.
        let cache = self.cache.as_ref().map(|c| c.0).filter(|&layer| {
            layer < 40
                && experts.len() == 1
                && k == 2048
                && ff == 512
                && [experts[0].gate, experts[0].up, experts[0].down]
                    .iter()
                    .all(|p| p.code == Code::Fq6)
                && self.w.len() >= MOE_W
        });
        let offset = cache.map_or(0, |layer| MOE_W - (1 + layer / 2) * wb);
        if xb > self.x.len() || offset + wb > self.w.len() || offset + wb > MOE_W {
            return Err(std::io::Error::other("FITQ2_MOE: staging capacity"));
        }
        let bit = cache.map_or(0, |layer| 1u64 << layer);
        let mut data = MoePayload {
            x: &mut self.x[..xb],
            w: &mut self.w[offset..offset + wb],
        };
        data.pack(
            k,
            ff,
            experts,
            packed,
            source,
            self.cache.as_ref().is_some_and(|(_, v)| **v & bit != 0),
        )?;
        if let Some((_, mask)) = &mut self.cache {
            **mask |= bit;
        }
        self.command = Some((
            [
                0,
                0,
                0,
                experts.len() as _,
                k as _,
                ff as _,
                offset as _,
                if packed { 4 } else { 0 },
            ],
            yb,
        ));
        Ok(())
    }
}

struct MoePayload<'a> {
    x: &'a mut [u8],
    w: &'a mut [u8],
}
impl MoePayload<'_> {
    fn pack(
        &mut self,
        k: usize,
        ff: usize,
        experts: &[Expert<'_>],
        packed: bool,
        mut source: Option<&mut dyn MoeSource>,
        cached: bool,
    ) -> std::io::Result<std::time::Duration> {
        let data = &mut *self.x;
        let weights = &mut *self.w;
        let mut upload = std::time::Duration::ZERO;
        data[..256].fill(0);
        let (mut pos, mut wp) = (256, 0);
        for (i, e) in experts.iter().enumerate() {
            let m = e.act.len() / k;
            data[i * 8..i * 8 + 4].copy_from_slice(&(m as u32).to_le_bytes());
            data[i * 8 + 4..i * 8 + 7].copy_from_slice(&[
                e.gate.code as _,
                e.up.code as _,
                e.down.code as _,
            ]);
            pack_panels(data, &mut pos, k, e.act, e.alpha);
            let start = std::time::Instant::now();
            for (j, p) in [e.gate, e.up, e.down].into_iter().enumerate() {
                let (src, row) = match &mut source {
                    Some(reader) => {
                        let (src, row) = reader.load(i, j)?;
                        if row.len() != p.row.len() || !row.iter().all(|x| x.is_finite()) {
                            return Err(std::io::Error::other(
                                "FITQ2_MOE: invalid streamed scales",
                            ));
                        }
                        (src, row)
                    }
                    None => (p.weights, p.row),
                };
                if src.len() != p.weights.len() {
                    return Err(std::io::Error::other("FITQ2_MOE: invalid stream size"));
                }
                let stream = &mut weights[wp..wp + p.weights.len()];
                if !cached || stream != src {
                    if packed {
                        transpose::<false>(src, stream, p.code);
                    } else {
                        stream.copy_from_slice(src);
                    }
                }
                wp += p.weights.len();
                for val in std::iter::once(&p.unit).chain(row) {
                    weights[wp..wp + 4].copy_from_slice(&val.to_le_bytes());
                    wp += 4;
                }
                put_signs(&mut weights[wp..wp + p.row.len() / 8], p.out_signs);
                wp += p.row.len() / 8;
            }
            put_signs(&mut weights[wp..wp + ff / 8], e.down_signs);
            wp += ff / 8;
            upload += start.elapsed();
        }
        Ok(upload)
    }
}
fn pack_panels(data: &mut [u8], pos: &mut usize, k: usize, act: &[i8], alpha: &[f32]) {
    let m = act.len() / k;
    for r in (0..m).step_by(64) {
        let panel = &mut data[*pos..*pos + 68 * k];
        *pos += 68 * k;
        if m - r < 64 {
            panel[..64 * k].fill(128);
            panel[64 * k..].fill(0)
        }
        let rows = 64.min(m - r);
        let full = rows / 4 * 4;
        pack_quads(panel, &act[r * k..], full, 64, k);
        for b in 0..k / 128 {
            let scales = &mut panel[66 * k + b * 256..][..full * 4];
            for (row, dst) in scales.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                dst.copy_from_slice(&alpha[(r + row) * (k / 128) + b].to_le_bytes());
            }
        }
        for row in full..rows {
            for b in 0..k / 128 {
                let index = (r + row) * (k / 128) + b;
                let mut sum = 0i32;
                for (l, &a) in act[index * 128..][..128].iter().enumerate() {
                    panel[b * 8192 + l / 32 * 2048 + row / 4 * 128 + l % 32 * 4 + row % 4] =
                        a as u8 ^ 128;
                    sum += a as i32;
                }
                let off = 64 * k + (b * 64 + row) * 4;
                panel[off..off + 4].copy_from_slice(&sum.to_le_bytes());
                panel[off + 2 * k..off + 2 * k + 4].copy_from_slice(&alpha[index].to_le_bytes());
            }
        }
    }
}
/// A fixed routing layout with replaceable inputs and resident compressed weights.
pub struct ResidentMoe<'a> {
    backend: &'a mut dyn sealed::Engine,
    cmd: [u32; 8],
    x: Buf,
    y: Buf,
    yb: usize,
    /// One-time stream transpose and metadata upload, excluding activation packing.
    pub upload: std::time::Duration,
}
fn output_view(bytes: &[u8]) -> Result<&[f32], String> {
    // SAFETY: f32 accepts any bit pattern. Check alignment even for emulation.
    let (prefix, output, suffix) = unsafe { bytes.align_to::<f32>() };
    if !prefix.is_empty() || !suffix.is_empty() {
        return Err("FITQ2: output alignment".into());
    }
    Ok(output)
}

impl ResidentMoe<'_> {
    pub fn update(&mut self, inputs: &[(&[i8], &[f32])]) -> Result<(), String> {
        let k = self.cmd[4] as usize;
        // SAFETY: resident borrow keeps this exclusive input mapping live between RPCs.
        let data = unsafe { std::slice::from_raw_parts_mut(self.x.ptr, self.x.len) };
        if inputs.len() != self.cmd[3] as usize
            || inputs.iter().enumerate().any(|(i, (a, b))| {
                let m = u32::from_le_bytes(data[i * 8..][..4].try_into().unwrap()) as usize;
                a.len() != m * k || b.len() != m * k / 128 || !b.iter().all(|v| v.is_finite())
            })
        {
            return Err("FITQ2_MOE: resident input layout".into());
        }
        let mut pos = 256;
        for &(a, b) in inputs {
            pack_panels(data, &mut pos, k, a, b);
        }
        Ok(())
    }
    /// Profile a resident FP32 invocation. Cycle intervals overlap across T0 and HVX.
    pub fn profile(&mut self, dst: &mut [f32]) -> Result<MoeProfile, String> {
        if dst.len() != self.yb / 4 {
            return Err("FITQ2_MOE: output size".into());
        }
        let mut cmd = self.cmd;
        self.check_vtcm(0)?;
        cmd[7] |= 1;
        let t = std::time::Instant::now();
        let v = self.backend.execute_moe(cmd)?;
        let rpc = t.elapsed();
        let t = std::time::Instant::now();
        // SAFETY: completed RPC, live exclusive output, length checked above.
        unsafe {
            dst.as_mut_ptr()
                .cast::<u8>()
                .copy_from_nonoverlapping(self.y.ptr, self.yb)
        };
        Ok(MoeProfile {
            copy: t.elapsed(),
            rpc,
            refine_cycles: v[6],
            us: v[0],
            cycles: v[1],
            weight_wait: v[2],
            hmx: v[3],
            combine: v[4],
            write: v[5],
            refined: v[7],
            decode: [v[8], v[9], v[10]],
            mid: v[11],
        })
    }
    /// Borrow the synchronous FP32 output until the next staging operation.
    pub fn run_view(&mut self, qfloat: bool) -> Result<&[f32], String> {
        let flags = if qfloat { 8 } else { 0 };
        self.check_vtcm(flags)?;
        let mut cmd = self.cmd;
        cmd[7] |= flags;
        self.backend.execute_moe(cmd)?;
        // SAFETY: layout bounds yb by the exclusive mapping. The call filled
        // all unpadded rows and this borrow prevents another command or free.
        let bytes = unsafe { std::slice::from_raw_parts(self.y.ptr, self.yb) };
        output_view(bytes)
    }
    pub fn run(&mut self, dst: &mut [f32]) -> Result<Stats, String> {
        if dst.len() != self.yb / 4 {
            return Err("FITQ2_MOE: output size".into());
        }
        self.invoke(dst.as_mut_ptr().cast(), self.yb, 0)
    }
    /// Opt in to QFloat A8 rounding without half-step replay. Emu returns the FP32 reference.
    /// Exceptional inputs can require a retry with the full refinement workspace.
    pub fn run_qfloat(&mut self, dst: &mut [f32]) -> Result<Stats, String> {
        if dst.len() != self.yb / 4 {
            return Err("FITQ2_MOE: output size".into());
        }
        self.invoke(dst.as_mut_ptr().cast(), self.yb, 8)
    }
    /// Opt-in FP16 writeback; the FFN itself still uses refined A8 and FP32.
    pub fn run_half(&mut self, dst: &mut [u16]) -> Result<Stats, String> {
        if dst.len() != self.yb / 4 {
            return Err("FITQ2_MOE: output size".into());
        }
        self.invoke(dst.as_mut_ptr().cast(), self.yb / 2, 2)
    }
    fn check_vtcm(&self, flags: u32) -> Result<(), String> {
        if flags & 8 == 0
            && (self.backend.vtcm_bytes() as usize)
                < moe_vtcm(self.cmd[4] as usize, self.cmd[5] as usize)
        {
            return Err("FITQ2_MOE: insufficient VTCM for refinement".into());
        }
        Ok(())
    }
    fn invoke(&mut self, dst: *mut u8, bytes: usize, flags: u32) -> Result<Stats, String> {
        self.check_vtcm(flags)?;
        let mut cmd = self.cmd;
        cmd[7] |= flags;
        let v = self.backend.execute_moe(cmd)?;
        // SAFETY: synchronous completion, exclusive output mapping, exact checked size.
        unsafe { dst.copy_from_nonoverlapping(self.y.ptr, bytes) };
        Ok(Stats {
            us: v[0],
            cycles: v[1],
            vectors: v[4],
            workers: v[5],
            vtcm: v[6],
            refined: v[7],
            ..Default::default()
        })
    }
}

#[derive(Debug)]
pub struct MoeProfile {
    pub copy: std::time::Duration,
    pub rpc: std::time::Duration,
    /// Sum over panels of the longest worker's refinement time in cycles (part of mid).
    pub refine_cycles: u32,
    pub us: u32,
    pub cycles: u32,
    /// Exposed wait only, excluding overlapped transfer time.
    pub weight_wait: u32,
    pub hmx: u32,
    /// Worker zero, including the final down butterfly.
    pub combine: u32,
    pub write: u32,
    pub refined: u32,
    /// Worker zero cycles for gate, up and down (not the sum across workers).
    pub decode: [u32; 3],
    pub mid: u32,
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
        3 | 7 => 6,
        _ => 8,
    };
    let t = n % 16 * 4 + k % 16 / 4;
    let end = (t + 1) * b;
    let i = (end - 1) / 32;
    let pair = (u64::from(word((i + 2 * b - 1) % (2 * b))) << 32) | u64::from(word(i));
    let x = (pair >> (32 * (i + 1) - end)) as u32 & if b == 6 { 0xffffff } else { u32::MAX };
    if code == 3 {
        let r = x.wrapping_mul([0x229c08b7, 0x1721c301, 0x1cbe79b1, 0xef93fded][t % 4]);
        return r
            .wrapping_add((r & 0x87878787).wrapping_mul(17))
            .to_le_bytes()
            .map(|x| (x ^ 128) as i8);
    }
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
    fn packed_stream_round_trip() {
        for code in [Code::T1p5, Code::Fq2p5, Code::Fq3p5, Code::Fq6] {
            let src: Vec<_> = (0..384 * code as usize)
                .map(|i| (i * 97 + i / 13) as u8)
                .collect();
            let mut packed = vec![0; src.len()];
            let mut native = vec![0; src.len()];
            transpose::<false>(&src, &mut packed, code);
            transpose::<true>(&packed, &mut native, code);
            assert_eq!(native, src);
        }
    }

    #[test]
    fn moe_interleaving_and_padding() {
        for k in [128, 512, 2048] {
            for m in [1usize, 3, 4, 63, 64, 65, 127, 132] {
                let act: Vec<_> = (0..m * k).map(|i| (i * 17 + i / k) as i8).collect();
                let alpha: Vec<_> = (0..m * k / 128).map(|i| i as f32 + 0.5).collect();
                let mut buf = vec![99; m.div_ceil(64) * 68 * k];
                let mut pos = 0;
                pack_panels(&mut buf, &mut pos, k, &act, &alpha);
                assert_eq!(pos, buf.len());
                for (p, panel) in buf.chunks_exact(68 * k).enumerate() {
                    for r in 0..64 {
                        for b in 0..k / 128 {
                            let index = (64 * p + r) * (k / 128) + b;
                            let mut sum = 0i32;
                            for j in 0..128 {
                                let x = act.get(index * 128 + j).copied().unwrap_or(0);
                                sum += i32::from(x);
                                assert_eq!(
                                    panel[b * 8192
                                        + j / 32 * 2048
                                        + r / 4 * 128
                                        + j % 32 * 4
                                        + r % 4],
                                    x as u8 ^ 128
                                );
                            }
                            let off = 64 * k + (b * 64 + r) * 4;
                            assert_eq!(&panel[off..off + 4], &sum.to_le_bytes());
                            assert_eq!(
                                &panel[off + 2 * k..off + 2 * k + 4],
                                &alpha.get(index).copied().unwrap_or_default().to_le_bytes()
                            );
                        }
                    }
                }
            }
        }
    }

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
            (7, 4),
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
    fn producer_banks_are_independent_and_failed_loads_cannot_dispatch() {
        struct ShortRead;
        impl MoeSource for ShortRead {
            fn load(&mut self, _: usize, _: usize) -> std::io::Result<(&[u8], &[f32])> {
                Ok((&[], &[1.; 128]))
            }
        }
        let mut backend = Emu::new(1 << 20, 1);
        let shape = Shape {
            m: 64,
            k: 256,
            n: 512,
            code: Code::Plain8,
        };
        let weights: Vec<_> = (0..5120).map(|i| (i * 7 + i / 251) as u8).collect();
        let p = Projection {
            code: Code::Fq2p5,
            weights: &weights,
            unit: 0.01,
            row: &[1.; 128],
            out_signs: None,
        };
        let x: Vec<_> = (0..64 * 128).map(|i| (i * 17 + i / 137) as i8).collect();
        let first = Expert {
            act: &x,
            alpha: &[0.001; 64],
            gate: p,
            up: p,
            down: p,
            down_signs: None,
        };
        let second = Expert {
            act: &x[..17 * 128],
            alpha: &[0.01; 17],
            ..first
        };
        {
            let mut stage = Staging::new_pipelined(&mut backend, shape).unwrap();
            let expected = stage
                .prepare_moe(128, 128, &[first], 0)
                .unwrap()
                .run_view(false)
                .unwrap()
                .to_vec();
            let (mut runner, mut a, b) = stage.moe_banks(0).unwrap();
            let mut b = b.unwrap();
            a.prepare(128, 128, &[first], true, None).unwrap();
            b.prepare(128, 128, &[second], false, None).unwrap();
            assert_eq!(runner.run(&a, false).unwrap(), expected);
            assert_eq!(runner.run(&b, true).unwrap().len(), 17 * 128);
            assert!(b
                .prepare(128, 128, &[second], true, Some(&mut ShortRead))
                .is_err());
            assert!(runner.run(&b, false).is_err());
            assert_eq!(runner.run(&a, false).unwrap(), expected);
            runner.finish().unwrap();
        }
        assert_eq!(backend.fitq_slots().unwrap(), 0);
        for n in [0, 5, usize::MAX] {
            assert!(Staging::pipeline_bytes(n).is_err());
        }
    }

    #[test]
    fn shared_panel_rechecks_after_overwrite_and_refreshes_scales() {
        let mut x = vec![0; 256 + 68 * 2048];
        let mut w = vec![0; MOE_W];
        let mut cache = 0;
        let mut bank = MoeBank {
            x: &mut x,
            w: &mut w,
            command: None,
            cache: Some((39, &mut cache)),
        };
        let weights = vec![42; 2048 * 512 * 12 / 16];
        let p = Projection {
            code: Code::Fq6,
            weights: &weights,
            unit: 0.125,
            row: &[1.; 512],
            out_signs: None,
        };
        let mut e = Expert {
            act: &[1; 2048],
            alpha: &[1.; 16],
            gate: p,
            up: p,
            down: Projection {
                row: &[1.; 2048],
                ..p
            },
            down_signs: None,
        };
        bank.prepare(2048, 512, &[e], true, None).unwrap();
        let offset = bank.command.unwrap().0[6] as usize;
        assert!(offset >= 16 << 20);
        bank.w[offset] = 77;
        e.gate.unit = 0.5;
        bank.prepare(2048, 512, &[e], true, None).unwrap();
        assert_eq!(bank.w[offset], 42);
        let unit = offset + weights.len();
        assert_eq!(bank.w[unit..unit + 4], 0.5f32.to_le_bytes());
        assert_eq!(cache, 1 << 39);
    }

    #[cfg(feature = "device")]
    #[test]
    #[ignore = "requires attended Hexagon v73 with four available PDs"]
    fn live_pipelined_moe_matches_single_pd_per_mode() {
        let mut dev = crate::device::Device::open(4).unwrap();
        let data: Vec<_> = (0..2048 * 512 * 7 / 16)
            .map(|i| (i * 37 + i / 157) as u8)
            .collect();
        let act: Vec<_> = (0..193 * 2048).map(|i| (i * 11 + i / 251) as i8).collect();
        let p = Projection {
            code: Code::Fq3p5,
            weights: &data,
            unit: 1. / 128.,
            row: &[1.; 512],
            out_signs: None,
        };
        let e = Expert {
            act: &act,
            alpha: &[1. / 512.; 193 * 16],
            gate: p,
            up: p,
            down: Projection {
                row: &[1.; 2048],
                ..p
            },
            down_signs: None,
        };
        let shape = Shape {
            m: 256,
            k: 2048,
            n: 2048,
            code: Code::Plain8,
        };
        {
            let mut stage = Staging::new_pipelined(&mut dev, shape).unwrap();
            for qfloat in [false, true] {
                let reference = stage
                    .prepare_moe(2048, 512, &[e], 0)
                    .unwrap()
                    .run_view(qfloat)
                    .unwrap()
                    .to_vec();
                assert!(reference.iter().all(|x| x.is_finite()));
                for layer in 0..4 {
                    let (mut runner, mut first, second) = stage.moe_banks(layer).unwrap();
                    let mut second = second.unwrap();
                    first.prepare(2048, 512, &[e], true, None).unwrap();
                    second.prepare(2048, 512, &[e], false, None).unwrap();
                    for bank in [&first, &second, &first] {
                        let got = runner.run(bank, qfloat).unwrap();
                        assert_eq!(got.len(), reference.len());
                        assert!(got
                            .iter()
                            .zip(&reference)
                            .all(|(a, b)| a.to_bits() == b.to_bits()));
                    }
                    runner.finish().unwrap();
                }
            }
        }
        dev.close().unwrap();
    }

    #[test]
    fn moe_history_budget() {
        for k in (128..=2048).step_by(128) {
            for ff in (128..=512).step_by(128) {
                let history = 2 * (k / 128) * 64 * ff * 3;
                let panel_bytes = moe_vtcm(k, ff) - (512 << 10) - 512 * ff - history;
                assert_eq!(panel_bytes % 2048, 0);
                assert!(panel_bytes >= 68 * k);
                if 68 * ff > 64 * k {
                    assert!(panel_bytes >= (68 * k).next_multiple_of(2048) + 68 * ff);
                }
            }
        }
        assert_eq!(moe_vtcm(2048, 512), 4_071_424);
    }

    #[test]
    fn moe_wire_bounds() {
        let mut e = Emu::new(1 << 20, 1);
        let d = (1, [Code::Fq2p5; 3]);
        let sizes = moe_sizes(128, 128, &[d]).unwrap();
        assert!(moe_sizes(2048, 512, &[(2048, [Code::Fq6; 3]); 32]).is_err());
        assert!(moe_sizes(2048, 512, &[(1, [Code::Plain8; 3]); 32]).is_err());
        let x = e.alloc(0, sizes[0].next_multiple_of(4096)).unwrap();
        for size in &sizes[1..] {
            e.alloc(0, size.next_multiple_of(4096)).unwrap();
        }
        let cmd = [0, 1, 2, 1, 128, 128, 0, 0];

        assert!(e.execute_moe(cmd).is_err());
        let short = [0, 1, 2, 2, 128, 128, 0, 0];
        for (m, c) in [
            (0, 0x050505),
            (1, 0x050905),
            (1, 0x01050505),
            (2049, 0x050505),
            (1, 0x050505),
        ] {
            // SAFETY: first eight bytes of a fresh, page-aligned allocation.
            unsafe {
                x.ptr.cast::<u32>().write(m);
                x.ptr.cast::<u32>().add(1).write(c);
            }
            if m == 1 && c == 0x050505 {
                e.execute_moe(cmd).unwrap();
                for (offset, flags) in [(1, 0), (4096, 0), (u32::MAX - 3, 0), (0, 16)] {
                    let mut invalid = cmd;
                    invalid[6] = offset;
                    invalid[7] = flags;
                    assert!(e.execute_moe(invalid).is_err());
                }
            } else {
                assert!(e.execute_moe(cmd).is_err());
            }
            assert!(e.execute_moe(short).is_err());
        }
    }

    #[test]
    fn shared_banks_serialize_and_drop_in_reverse_order() {
        let mut emu = Emu::new(1 << 20, 1);
        let shape = Shape {
            m: 64,
            k: 128,
            n: 128,
            code: Code::Fq6,
        };
        let mode = crate::bf16::Mode::Hmx;
        let b = crate::bf16::Shape {
            m: 32,
            k: 32,
            n: 32,
        };
        {
            let mut s = Staging::new(&mut emu, shape).unwrap();
            s.install_bf16(&[b], mode).unwrap();
            s.upload_bf16(0, &[0; 2048]).unwrap();
            s.submit_bf16(0, 9, &[1.; 288], mode).unwrap();
            assert!(s.prepare_buffers(shape, false, false).is_err());
            let mut out = [1.; 288];
            s.wait_bf16(&mut out, |h, y| {
                crate::tiles::halfs_to_f32s(h, y);
                Ok(())
            })
            .unwrap();
            assert_eq!(out, [0.; 288]);
            let buf = s.prepare_buffers(shape, false, false).unwrap();
            buf.weights.fill(0);
            buf.croutons.fill(128);
            buf.sums.fill(0);
            s.submit_prepared().unwrap();
            assert!(s.submit_bf16(0, 1, &[0.; 32], mode).is_err());
            let mut raw = vec![0; 64 * 128];
            s.wait_prepared(PreparedOutput::Raw(&mut raw)).unwrap();
            s.submit_bf16(0, 1, &[0.; 32], mode).unwrap();
        }
        assert_eq!(emu.fitq_slots().unwrap(), 0);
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
        assert!(Staging::new_pipelined(&mut emu, s).is_err());
        assert_eq!(emu.alloc(0, 4096).unwrap().slot as usize, MAX_SLOTS - 5);
        assert!(Staging::new(&mut emu, s).is_err());
        assert_eq!(emu.fitq_slots().unwrap(), MAX_SLOTS - 4);
    }
}

#[test]
#[ignore = "release-mode host packing benchmark"]
fn pack_benchmark() {
    use std::{hint::black_box, time::Instant};
    let (m, k) = (1024, 2048);
    let a: Vec<_> = (0..m * k).map(|i| (i * 37 + i / 128) as i8).collect();
    let blocks: Vec<_> = (0..m * k / 128)
        .map(|i| {
            let q: [i8; 128] = a[(i % m) * k + i / m * 128..][..128].try_into().unwrap();
            BlockAct {
                q,
                sum: q.iter().map(|&v| i32::from(v)).sum(),
                scale: 1.,
            }
        })
        .collect();
    let mut legacy = vec![0; m * k + m * k / 32];
    let mut direct = vec![0; m * k];
    let mut sums = vec![0; m * k / 128];
    let mut times = [vec![], vec![]];
    for _ in 0..51 {
        let t = Instant::now();
        pack_rows(black_box(&mut legacy), &a, m, k);
        times[0].push(t.elapsed());
        let t = Instant::now();
        for ((src, c), s) in blocks
            .chunks_exact(m)
            .zip(black_box(&mut direct).chunks_exact_mut(m * 128))
            .zip(black_box(&mut sums).chunks_exact_mut(m))
        {
            pack_crouton_k_block(c, s, &mut [], src, m).unwrap();
        }
        times[1].push(t.elapsed());
    }
    assert_eq!(legacy[..m * k], direct);
    assert!(legacy[m * k..]
        .as_chunks::<4>()
        .0
        .iter()
        .zip(sums)
        .all(|(b, v)| *b == v.to_le_bytes()));
    let [before, after] = times.map(|mut t| {
        t.sort();
        t[25]
    });
    eprintln!("pack M={m} K={k} row-major={before:?} block-major={after:?}");
}
