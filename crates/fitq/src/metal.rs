//! Synchronous Metal projections with borrowed immutable packed weights.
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
    fn oxe_fitq_project(
        handle: usize,
        dims: *const u32,
        offsets: *const usize,
        acts: *const Activation128,
        rows: u32,
        out: *mut f32,
    ) -> bool;
    fn oxe_fitq_destroy(handle: usize);
    fn oxe_fitq_head(
        handle: usize,
        acts: *const Activation128,
        rows: u32,
        greedy: bool,
        out: *mut u32,
        benchmark: *mut f64,
    ) -> bool;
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

// The page binding cannot outlive the immutable mapping. Each dispatch
// exclusively borrows this session's activation and reduction scratch.
pub struct Head<'a> {
    handle: usize,
    _pages: &'a [u8],
    n: usize,
    blocks: usize,
}
impl Drop for Head<'_> {
    fn drop(&mut self) {
        // SAFETY: unique owner, all commands are synchronous.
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
        if !(1..=16).contains(&rows) || acts.len() != rows * self.blocks {
            return Err(invalid());
        }
        let mut out = vec![0; rows * if greedy { 12 } else { self.n }];
        // SAFETY: checked full A8 rows and matching output record count.
        if !unsafe {
            oxe_fitq_head(
                self.handle,
                acts.as_ptr(),
                rows as u32,
                greedy,
                out.as_mut_ptr(),
                benchmark.map_or(std::ptr::null_mut(), std::ptr::from_mut),
            )
        } {
            return Err(Error::other("Metal FITQ dispatch failed"));
        }
        Ok(out)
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

/// Borrow a complete page-aligned FITQ2 shard. Scratch is shared between
/// its tensors, so submit requires exclusive access even for disjoint planes.
pub struct Shard<'a> {
    handle: usize,
    pages: &'a [u8],
}
impl Drop for Shard<'_> {
    fn drop(&mut self) {
        // SAFETY: unique owner, all submissions have completed.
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
        let offsets = self.offsets(m)?;
        let dims = dimensions(m)?;
        let n = m.plan.n;
        if !(1..=2048).contains(&tokens)
            || a.len() != tokens * (m.plan.k / 128)
            || out.len() != tokens * n
        {
            return Err(invalid());
        }
        let mut panel = Vec::new();
        for (i, dst) in out.chunks_mut(16 * n).enumerate() {
            let rows = dst.len() / n;
            let src = if tokens <= 16 {
                a
            } else {
                panel.clear();
                for block in a.chunks_exact(tokens) {
                    panel.extend_from_slice(&block[i * 16..][..rows]);
                }
                &panel
            };
            // SAFETY: complete block-major panel and output; offsets
            // checked within the live mapping. Synchronous, no retained I/O.
            if !unsafe {
                oxe_fitq_project(
                    self.handle,
                    dims.as_ptr(),
                    offsets.as_ptr(),
                    src.as_ptr(),
                    rows as u32,
                    dst.as_mut_ptr(),
                )
            } {
                return Err(Error::other("Metal FITQ resident projection failed"));
            }
        }
        Ok(())
    }
}
