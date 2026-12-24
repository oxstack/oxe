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
    if !matches!(p.code, CodeId::Fq6 | CodeId::Fq3p5 | CodeId::T3p5)
        || !(128..=262144).contains(&p.n)
        || !(128..=8192).contains(&p.k)
        || !(p.n | p.k).is_multiple_of(128)
        || p.bytes()? != m.weights.len()
        || m.scales.len() != p.n
        || m.out_signs.is_none_or(|v| v.len() != p.n / 8)
    {
        return Err(invalid());
    }
    Ok(())
}

// Include only complete pages within the original immutable shard. A tensor
// may begin at a 256-byte boundary within the first of those pages.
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
        .and_then(|x| x.checked_next_multiple_of(page))
        .ok_or_else(invalid)?;
    let start = off / page * page;
    if !off.is_multiple_of(4) {
        return Err(invalid());
    }
    Ok((mapping.get(start..end).ok_or_else(invalid)?, off - start))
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
        let dims = [
            p.n as u32,
            blocks as u32,
            match p.code {
                CodeId::Fq3p5 => 1,
                CodeId::T3p5 => 2,
                _ => 0,
            },
            p.unit.to_bits(),
        ];
        // SAFETY: region checked every plane. Only pages are borrowed after creation.
        let handle = unsafe {
            oxe_fitq_create(
                SOURCE.as_ptr(),
                dims.as_ptr(),
                pages.as_ptr(),
                pages.len(),
                offset,
                m.scales.as_ptr(),
                m.out_signs.unwrap().as_ptr(),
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
