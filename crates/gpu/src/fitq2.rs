//! FITQ 2.0 input-major U32 streams on Adreno (feature `hyperdrive`).
//! Each plan owns its coherent weight panels and serializes submissions.
//! Use [`Plan::load`] for direct file reads, [`Plan::upload`] for an explicit
//! copy, or [`Plan::import`] to transfer a compatible host allocation. There
//! is no CPU path or automatic retry with different memory semantics.
//!
//! `Mode::Raw` is for verification: allow `4*M*(K/128)*N` bytes each for
//! mapped and caller output, in addition to the compressed stream. In
//! `Mode::Scaled` each lane reduces blocks in order and stores one FP32 value
//! per (row, column). Neither mode materializes a decoded weight tensor.
use super::{External, Kernel, Queue, R};

#[derive(Clone, Copy, Debug)]
pub enum CodeId {
    Fq2,
    Fq2p5,
    Fq3,
    Fq3p5,
    Fq4,
    Fq6,
}
impl CodeId {
    pub fn tile_words(self) -> usize {
        match self {
            Self::Fq2 => 16,
            Self::Fq2p5 => 20,
            Self::Fq3 => 24,
            Self::Fq3p5 => 28,
            Self::Fq4 => 32,
            Self::Fq6 => 48,
        }
    }
    fn shader(self, m: usize) -> &'static [u8] {
        macro_rules! shader {
            ($id:literal) => {
                if m == 1 {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, "_gemv.spv"))
                } else if m >= 8 {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, "_eight.spv"))
                } else {
                    include_bytes!(concat!(env!("OUT_DIR"), "/", $id, ".spv"))
                }
            };
        }
        match self {
            Self::Fq2 => shader!("fq2"),
            Self::Fq2p5 => shader!("fq2p5"),
            Self::Fq3 => shader!("fq3"),
            Self::Fq3p5 => shader!("fq3p5"),
            Self::Fq4 => shader!("fq4"),
            Self::Fq6 => shader!("fq6"),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Shape {
    pub code: CodeId,
    pub m: usize,
    pub k: usize,
    pub n: usize,
}
impl Shape {
    pub fn stream_words(self) -> R<usize> {
        if !(1..=64).contains(&self.m)
            || !(128..=2048).contains(&self.k)
            || !self.k.is_multiple_of(128)
            || !(16..=248320).contains(&self.n)
            || !self.n.is_multiple_of(16)
        {
            return Err("FITQ requires M=1..64, K=128..2048 by 128, N=16..248320 by 16".into());
        }
        Ok((self.k / 16) * (self.n / 16) * self.code.tile_words())
    }
}

pub struct Input<'a> {
    /// Row-major [M,K].
    pub a_i8: &'a [i8],
    /// Per [M,K/128] block, checked against a_i8.
    pub sum_a: &'a [i32],
    /// Per-block activation scales [M,K/128].
    pub alpha_b: &'a [f32],
    /// Weight scales [N].
    pub s_row: &'a [f32],
    pub unit: f32,
}
#[derive(Clone, Copy, PartialEq)]
pub enum Mode {
    Raw,
    Scaled,
}
pub enum Output<'a> {
    /// Doubled centre-corrected integers [M,K/128,N].
    Raw(&'a mut [i32]),
    /// FP32 [M,N].
    Scaled(&'a mut [f32]),
}
struct Panel {
    queue: Queue,
    cols: usize,
}
pub struct Plan {
    shape: Shape,
    mode: Mode,
    panels: Vec<Panel>,
    input: Vec<u32>,
}

impl Plan {
    /// Explicit one-time upload from [K/16,N/16,W].
    pub fn upload(shape: Shape, mode: Mode, streams: &[u32]) -> R<Self> {
        if shape.stream_words()? != streams.len() {
            return Err("FITQ stream length".into());
        }
        Self::load(shape, mode, |start, dst| {
            dst.copy_from_slice(&streams[start..start + dst.len()]);
            Ok(())
        })
    }
    /// Zero staging: read each span directly into HOST_CACHED coherent memory.
    /// `start` is a word offset in the original input-major stream. Splitting N
    /// keeps even the full head within Turnip's 128 MiB per-descriptor limit.
    pub fn load(
        shape: Shape,
        mode: Mode,
        mut read: impl FnMut(usize, &mut [u32]) -> R<()>,
    ) -> R<Self> {
        let mut plan = Self::allocate(shape, mode, None)?;
        let stride = shape.n / 16 * shape.code.tile_words();
        let mut offset = 0;
        for panel in &mut plan.panels {
            let b = &panel.queue.buffers[0];
            let ptr = b.mapped.unwrap().as_ptr().cast::<u32>();
            // SAFETY: new private coherent Vulkan mapping, aligned for words,
            // initialized before lending any mutable reference to the loader.
            let words = unsafe {
                ptr.write_bytes(0, b.len / 4);
                std::slice::from_raw_parts_mut(ptr, b.len / 4)
            };
            let width = panel.cols / 16 * shape.code.tile_words();
            for (j, dst) in words.chunks_exact_mut(width).enumerate() {
                read(j * stride + offset, dst)?;
            }
            offset += width;
        }
        Ok(plan)
    }
    /// Transfer exclusive ownership of an aligned single-panel allocation.
    /// Requires VK_EXT_external_memory_host; never retries with an upload.
    pub fn import(shape: Shape, mode: Mode, streams: Box<[u32]>) -> R<Self> {
        if shape.stream_words()? != streams.len() {
            return Err("FITQ stream length".into());
        }
        Self::allocate(shape, mode, Some(streams))
    }
    fn allocate(shape: Shape, mode: Mode, mut host: Option<Box<[u32]>>) -> R<Self> {
        shape.stream_words()?;
        let Shape { code, m, k, n } = shape;
        let blocks = k / 128;
        let stripes = if mode == Mode::Raw { blocks } else { 1 };
        let per_tile = (k / 16 * code.tile_words()).max(16 * m * stripes);
        let max_cols = (128 * 1024 * 1024 / 4 / per_tile) * 16;
        if host.is_some() && n > max_cols {
            return Err("FITQ host import exceeds single descriptor limit".into());
        }
        let mut panels = Vec::new();
        // Wide panels share 8 x 32 activation words in workgroup memory.
        // All lanes load that tile, including the padded rows of a tail.
        // Small expert panels lose occupancy with eight accumulators.
        let rows = if m == 1 {
            1
        } else if m >= 8 && n >= 65536 {
            8
        } else {
            4
        };
        let input = vec![0; 5 + n.min(max_cols) + m.next_multiple_of(rows) * blocks * 34];
        for start in (0..n).step_by(max_cols) {
            let cols = (n - start).min(max_cols);
            let kernel = Kernel {
                lengths: [
                    k / 16 * (cols / 16) * code.tile_words() * 4,
                    input.len() * 4,
                    m * stripes * cols * 4,
                ],
                code: code.shader(rows),
                groups: Some([
                    cols.div_ceil(64) as u32,
                    (m.div_ceil(rows) * stripes) as u32,
                ]),
                cache_readback: true,
                ffn: false,
            };
            // SAFETY: validated sizes and dispatch match fitq2.comp. Queue
            // retains any imported allocation until vkFreeMemory completes.
            let queue =
                unsafe { Queue::init(Some(External::Fitq(host.take())), kernel) }.map_err(|e| {
                    format!(
                        "FITQ requires Adreno Vulkan 1.3, accelerated packed mixed \
                    shaderIntegerDotProduct and HOST_CACHED coherent memory \
                    (import requires VK_EXT_external_memory_host): {e:?}"
                    )
                })?;
            panels.push(Panel { queue, cols });
        }
        Ok(Self {
            shape,
            mode,
            panels,
            input,
        })
    }
    pub fn run(&mut self, x: &Input<'_>, mut out: Output<'_>) -> R<()> {
        let Shape { m, k, n, .. } = self.shape;
        let blocks = k / 128;
        let mb = m * blocks;
        let valid = match &out {
            Output::Raw(y) => self.mode == Mode::Raw && y.len() == mb * n,
            Output::Scaled(y) => self.mode == Mode::Scaled && y.len() == m * n,
        };
        if !valid
            || x.a_i8.len() != m * k
            || x.sum_a.len() != mb
            || x.alpha_b.len() != mb
            || x.s_row.len() != n
            || !x.unit.is_finite()
            || !x.alpha_b.iter().chain(x.s_row).all(|v| v.is_finite())
            || self.panels.iter().any(|p| p.queue.failed)
        {
            return Err("invalid FITQ input, output or failed queue".into());
        }
        if x.a_i8
            .as_chunks::<128>()
            .0
            .iter()
            .zip(x.sum_a)
            .any(|(a, &s)| a.iter().map(|&v| i32::from(v)).sum::<i32>() != s)
        {
            return Err("FITQ activation sum mismatch".into());
        }
        let mut start = 0;
        for Panel { queue, cols } in &mut self.panels {
            let cols = *cols;
            let data = &mut self.input;
            data[..5].copy_from_slice(&[
                cols as u32,
                blocks as u32,
                m as u32,
                (self.mode == Mode::Raw) as u32,
                x.unit.to_bits(),
            ]);
            for (dst, s) in data[5..5 + cols].iter_mut().zip(&x.s_row[start..]) {
                *dst = s.to_bits();
            }
            for (i, a) in x.a_i8.as_chunks::<128>().0.iter().enumerate() {
                let d = &mut data[5 + cols + 34 * i..];
                d[0] = x.sum_a[i] as u32;
                d[1] = x.alpha_b[i].to_bits();
                for (dst, w) in d[2..].iter_mut().zip(a.as_chunks::<4>().0) {
                    *dst = u32::from_le_bytes(w.map(|v| v as u8));
                }
            }
            // SAFETY: initialized u32 words have no padding, binding 1 is exactly this size.
            queue.write(1, unsafe {
                std::slice::from_raw_parts(data.as_ptr().cast(), data.len() * 4)
            });
            queue.dispatch()?;
            let b = &queue.buffers[2];
            // SAFETY: host barrier + completed fence, coherent aligned mapping;
            // every output word was written, and this borrow ends before reuse.
            let src = unsafe {
                std::slice::from_raw_parts(b.mapped.unwrap().as_ptr().cast::<u32>(), b.len / 4)
            };
            for (i, row) in src.chunks_exact(cols).enumerate() {
                let pos = i * n + start;
                match &mut out {
                    Output::Raw(y) => {
                        for (d, &v) in y[pos..pos + cols].iter_mut().zip(row) {
                            *d = v as i32
                        }
                    }
                    Output::Scaled(y) => {
                        for (d, &v) in y[pos..pos + cols].iter_mut().zip(row) {
                            *d = f32::from_bits(v)
                        }
                    }
                }
            }
            start += cols;
        }
        Ok(())
    }
}
