//! Batched Metal projections with borrowed immutable packed weights.
use crate::{activation::Activation128, code::CodeId, cpu::Projection, invalid};
use std::io::{Error, Result};

const SOURCE: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n#pragma clang fp contract(off)\n",
    include_str!("../../metal/src/fitq2.metal"),
    "\0"
);

unsafe extern "C" {
    fn oxe_fitq_create(
        source: *const u8,
        dims: *const u32,
        w: *const u8,
        bytes: usize,
        offset: usize,
        scales: *const f32,
        signs: *const u8,
    ) -> usize;
    fn oxe_fitq_shard(source: *const u8, base: *const u8, len: usize) -> usize;
    fn oxe_fitq_allocated(source: *const u8) -> usize;
    fn oxe_fitq_destroy(handle: usize);
    fn oxe_fitq_begin(source: *const u8, bytes: usize) -> usize;
    fn oxe_fitq_encode(
        batch: usize,
        handle: usize,
        dims: *const u32,
        offsets: *const usize,
        input: *const u8,
        signs: *const u8,
        rows: u32,
        raw: bool,
        greedy: bool,
        benchmark: bool,
    ) -> usize;
    fn oxe_fitq_commit(batch: usize);
    fn oxe_fitq_wait(batch: usize, seconds: *mut f64) -> *const u8;
    fn oxe_fitq_end(batch: usize);
    fn oxe_fitq_counts(out: *mut u64);
}

pub fn validate(m: &Projection<'_>) -> Result<()> {
    let p = m.plan;
    if !(CodeId::RCO.contains(&p.code) || p.code == CodeId::T3p5)
        || !(16..=262144).contains(&p.n)
        || !(128..=8192).contains(&p.k)
        || !p.k.is_multiple_of(128)
        || p.bytes()? != m.weights.len()
        || m.scales.len() != p.n
        || m.out_signs
            .is_some_and(|v| !p.n.is_multiple_of(128) || v.len() != p.n / 8)
    {
        return Err(invalid());
    }
    Ok(())
}

// Borrow complete pages where possible. A tensor can begin within the
// first page or end on a partial final page (copied by the native bridge).
fn region<'a>(mapping: &'a [u8], m: &Projection<'_>) -> Result<(&'a [u8], usize)> {
    validate(m)?;
    // SAFETY: sysconf takes a constant and no pointers.
    let page =
        usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).map_err(|_| invalid())?;
    if !page.is_power_of_two() || mapping.as_ptr().align_offset(page) != 0 {
        return Err(invalid());
    }
    let off = (m.weights.as_ptr() as usize)
        .checked_sub(mapping.as_ptr() as usize)
        .ok_or_else(invalid)?;
    let end = off
        .checked_add(m.weights.len())
        .filter(|&v| v <= mapping.len())
        .and_then(|v| v.checked_next_multiple_of(page))
        .ok_or_else(invalid)?;
    let start = off / page * page;
    if !off.is_multiple_of(4) {
        return Err(invalid());
    }
    Ok((&mapping[start..end.min(mapping.len())], off - start))
}

// Scratch is owned by the submitting batch, never by the binding.
pub struct Head<'a> {
    handle: usize,
    _pages: &'a [u8],
    n: usize,
    blocks: usize,
}
impl Drop for Head<'_> {
    fn drop(&mut self) {
        // SAFETY: commands retain their buffers independently.
        unsafe { oxe_fitq_destroy(self.handle) }
    }
}
impl<'a> Head<'a> {
    pub fn n(&self) -> usize {
        self.n
    }
    pub fn blocks(&self) -> usize {
        self.blocks
    }
    pub fn new(mapping: &'a [u8], m: &Projection<'_>) -> Result<Self> {
        let (pages, offset) = region(mapping, m)?;
        if m.scales.iter().any(|s| !s.is_finite() || *s == 0.) {
            return Err(invalid());
        }
        let p = m.plan;
        let blocks = p.k / 128;
        let dims = dimensions(m)?;
        // SAFETY: region checked every plane. Only pages are borrowed after creation.
        let handle = unsafe {
            oxe_fitq_create(
                SOURCE.as_ptr(),
                dims.as_ptr(),
                pages.as_ptr(),
                pages.len(),
                offset,
                m.scales.as_ptr(),
                m.out_signs.map_or(std::ptr::null(), <[u8]>::as_ptr),
            )
        };
        if handle == 0 {
            return Err(Error::other("Metal FITQ binding failed"));
        }
        Ok(Self {
            handle,
            _pages: pages,
            n: p.n,
            blocks,
        })
    }
    pub fn submit(&mut self, acts: &[Activation128], greedy: bool) -> Result<Vec<u32>> {
        self.dispatch(acts, greedy, None)
    }
    pub fn dispatch(
        &mut self,
        acts: &[Activation128],
        greedy: bool,
        benchmark: Option<&mut f64>,
    ) -> Result<Vec<u32>> {
        let rows = acts.len() / self.blocks;
        if !(1..=2048).contains(&rows) || acts.len() != rows * self.blocks {
            return Err(invalid());
        }
        let mut batch = FitqMetalBatch::begin(scratch(self.blocks * 128, self.n, rows, false)?)?;
        batch.push(
            self.handle,
            None,
            Input::Prepared(acts),
            rows,
            self.n,
            greedy,
            benchmark.is_some(),
        )?;
        let done = batch.commit(|| Ok(()))?;
        if let Some(seconds) = benchmark {
            *seconds = done.seconds / 18.;
        }
        Ok(done.output(0)?.iter().map(|x| x.to_bits()).collect())
    }
}

fn dimensions(m: &Projection<'_>) -> Result<[u32; 4]> {
    let p = m.plan;
    Ok([
        p.n as u32,
        (p.k / 128) as u32,
        match p.code {
            CodeId::Fq3p5 => 1,
            CodeId::T3p5 => 2,
            CodeId::Fq6 => 0,
            CodeId::Fq2 => 3,
            CodeId::Fq2p5 => 4,
            CodeId::Fq3 => 5,
            CodeId::Fq4 => 6,
            _ => return Err(invalid()),
        },
        p.unit.to_bits(),
    ])
}

/// Current Metal allocations on the selected unified-memory device.
pub fn allocated_bytes() -> usize {
    // SAFETY: static, NUL-terminated source.
    unsafe { oxe_fitq_allocated(SOURCE.as_ptr()) }
}

/// Immutable, page-aligned FITQ2 shard.
pub struct Shard<'a> {
    handle: usize,
    pages: &'a [u8],
}
impl Drop for Shard<'_> {
    fn drop(&mut self) {
        // SAFETY: commands retain their buffers independently.
        unsafe { oxe_fitq_destroy(self.handle) }
    }
}
impl<'a> Shard<'a> {
    pub fn new(pages: &'a [u8]) -> Result<Self> {
        // SAFETY: Metal checks alignment and length before retaining pages.
        let handle = unsafe { oxe_fitq_shard(SOURCE.as_ptr(), pages.as_ptr(), pages.len()) };
        if handle == 0 {
            return Err(Error::other("Metal FITQ shard unavailable or over budget"));
        }
        Ok(Self { handle, pages })
    }
    pub fn check(&self, m: &Projection<'_>) -> Result<()> {
        self.offsets(m).map(|_| ())
    }
    fn offsets(&self, m: &Projection<'_>) -> Result<[usize; 3]> {
        validate(m)?;
        if m.plan.n > 8192 || !(m.scales.as_ptr() as usize).is_multiple_of(16) {
            return Err(invalid());
        }
        let offset = |ptr: usize, len: usize| {
            ptr.checked_sub(self.pages.as_ptr() as usize)
                .filter(|off| {
                    off.is_multiple_of(4)
                        && off
                            .checked_add(len)
                            .is_some_and(|end| end <= self.pages.len())
                })
                .ok_or_else(invalid)
        };
        Ok([
            offset(m.weights.as_ptr() as usize, m.weights.len())?,
            offset(m.scales.as_ptr() as usize, std::mem::size_of_val(m.scales))?,
            m.out_signs
                .map(|v| offset(v.as_ptr() as usize, v.len()))
                .transpose()?
                .unwrap_or(usize::MAX),
        ])
    }
    pub fn project(
        &mut self,
        m: &Projection<'_>,
        a: &[Activation128],
        tokens: usize,
        out: &mut [f32],
    ) -> Result<()> {
        let (k, n) = (m.plan.k, m.plan.n);
        let mut batch = FitqMetalBatch::begin(scratch(k, n, tokens, false)?)?;
        if a.len() != tokens * (k / 128) || out.len() != tokens * n {
            return Err(invalid());
        }
        batch.push(
            self.handle,
            Some((dimensions(m)?, self.offsets(m)?)),
            Input::Prepared(a),
            tokens,
            n,
            false,
            false,
        )?;
        out.copy_from_slice(batch.commit(|| Ok(()))?.output(0)?);
        Ok(())
    }
}

enum Input<'a> {
    Prepared(&'a [Activation128]),
    Raw(&'a [f32], Option<&'a [u8]>),
}

// Includes top-two scratch, alignment and optional expanded four-row A8.
fn scratch(k: usize, n: usize, rows: usize, raw: bool) -> Result<usize> {
    if !(1..=2048).contains(&rows) || !(128..=8192).contains(&k) || !(16..=262144).contains(&n) {
        return Err(invalid());
    }
    let a = if rows == 4 { 2080 } else { 136 * rows };
    Ok(96
        + (k / 128) * a
        + rows * (4 * n + 20 * n.div_ceil(512) + 48)
        + if raw { 4 * k * rows + k / 8 } else { 0 })
}

/// Upper bound for a raw projection, including both activation layouts.
pub fn projection_bytes(k: usize, n: usize, rows: usize) -> Result<usize> {
    scratch(k, n, rows, true)
}

/// An exclusive arena lease. Only the immutable backing pages must live
/// through submission. Inputs and descriptor arrays are copied at encode.
pub struct FitqMetalBatch<'a> {
    handle: usize,
    bytes: usize,
    outputs: Vec<(usize, usize)>,
    pages: std::marker::PhantomData<&'a [u8]>,
}
impl Drop for FitqMetalBatch<'_> {
    fn drop(&mut self) {
        // SAFETY: unique lease. A panic during overlap drains the command.
        unsafe { oxe_fitq_end(self.handle) }
    }
}
impl<'a> FitqMetalBatch<'a> {
    pub fn begin(bytes: usize) -> Result<Self> {
        // SAFETY: static source. Native admission enforces the pool budget.
        let handle = unsafe { oxe_fitq_begin(SOURCE.as_ptr(), bytes) };
        if handle == 0 {
            return Err(Error::other("Metal FITQ scratch unavailable"));
        }
        Ok(Self {
            handle,
            bytes,
            outputs: Vec::new(),
            pages: std::marker::PhantomData,
        })
    }

    pub fn encode(
        &mut self,
        shard: &Shard<'a>,
        m: &Projection<'_>,
        x: &[f32],
        signs: Option<&[u8]>,
    ) -> Result<usize> {
        let offsets = shard.offsets(m)?;
        let rows = raw_rows(x, m.plan.k, signs)?;
        self.push(
            shard.handle,
            Some((dimensions(m)?, offsets)),
            Input::Raw(x, signs),
            rows,
            m.plan.n,
            false,
            false,
        )
    }

    pub fn encode_head(
        &mut self,
        head: &Head<'a>,
        x: &[f32],
        signs: Option<&[u8]>,
        greedy: bool,
    ) -> Result<usize> {
        let rows = raw_rows(x, head.blocks * 128, signs)?;
        self.push(
            head.handle,
            None,
            Input::Raw(x, signs),
            rows,
            head.n,
            greedy,
            false,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        handle: usize,
        planes: Option<([u32; 4], [usize; 3])>,
        input: Input<'_>,
        rows: usize,
        n: usize,
        greedy: bool,
        benchmark: bool,
    ) -> Result<usize> {
        let (dims, offsets) = planes
            .as_ref()
            .map_or((std::ptr::null(), std::ptr::null()), |(d, o)| {
                (d.as_ptr(), o.as_ptr())
            });
        let (src, signs, raw) = match input {
            Input::Prepared(a) => (a.as_ptr().cast(), std::ptr::null(), false),
            Input::Raw(x, s) => (
                x.as_ptr().cast(),
                s.map_or(std::ptr::null(), <[u8]>::as_ptr),
                true,
            ),
        };
        // SAFETY: callers checked complete rows and live binding planes.
        // No borrowed I/O is retained. Native code checks each arena range.
        let off = unsafe {
            oxe_fitq_encode(
                self.handle,
                handle,
                dims,
                offsets,
                src,
                signs,
                rows as u32,
                raw,
                greedy,
                benchmark,
            )
        };
        let len = rows * if greedy { 12 } else { n };
        if !off.is_multiple_of(4) || off > self.bytes || len > (self.bytes - off) / 4 {
            return Err(Error::other("Metal FITQ encode failed"));
        }
        let index = self.outputs.len();
        self.outputs.push((off, len));
        Ok(index)
    }

    /// Submit asynchronously, run independent host work, then wait once.
    /// Keeping the in-flight owner private prevents forgetting a guard from
    /// releasing borrowed no-copy pages while the GPU is still reading.
    pub fn commit(self, overlap: impl FnOnce() -> Result<()>) -> Result<CompletedBatch<'a>> {
        if self.outputs.is_empty() {
            return Err(invalid());
        }
        // SAFETY: consuming self excludes further encoding or a second commit.
        unsafe { oxe_fitq_commit(self.handle) };
        overlap()?;
        let mut seconds = 0.;
        // SAFETY: command submitted, arena still exclusively leased.
        let base = unsafe { oxe_fitq_wait(self.handle, &mut seconds) };
        if base.is_null() {
            return Err(Error::other("Metal FITQ command failed"));
        }
        Ok(CompletedBatch {
            batch: self,
            base,
            seconds,
        })
    }
}

fn raw_rows(x: &[f32], k: usize, signs: Option<&[u8]>) -> Result<usize> {
    let rows = x.len() / k;
    if !(1..=2048).contains(&rows)
        || x.len() != rows * k
        || signs.is_some_and(|s| s.len() != k / 8)
        || !x.iter().all(|v| v.abs() <= f32::MAX / 256.)
    {
        return Err(invalid());
    }
    Ok(rows)
}

pub struct CompletedBatch<'a> {
    batch: FitqMetalBatch<'a>,
    base: *const u8,
    seconds: f64,
}
impl CompletedBatch<'_> {
    pub fn output(&self, index: usize) -> Result<&[f32]> {
        let &(offset, len) = self.batch.outputs.get(index).ok_or_else(invalid)?;
        // SAFETY: checked alignment and bounds at encode. Completed GPU writes
        // are visible on unified memory and this borrow prevents arena reuse.
        Ok(unsafe { std::slice::from_raw_parts(self.base.add(offset).cast(), len) })
    }
}

/// Per-thread command, blocking wait and equivalent 16-row panel counts.
pub fn submission_counts() -> [u64; 3] {
    let mut counts = [0; 3];
    // SAFETY: fixed three-element native record.
    unsafe { oxe_fitq_counts(counts.as_mut_ptr()) };
    counts
}
