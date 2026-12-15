//! Experimental Apple Neural Engine projection kernels. No automatic model routing.
#[cfg(target_os = "linux")]
pub mod drm;
pub mod emu;
pub mod hwx;
pub use half::f16;
use std::{io, sync::Arc};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Chip {
    H13,
    H14,
}
impl Chip {
    pub fn width(self) -> usize {
        match self {
            Self::H13 => 512,
            Self::H14 => 256,
        }
    }
    pub fn stride(self) -> usize {
        match self {
            Self::H13 => 64,
            Self::H14 => 2,
        }
    }
    pub fn surface_size(self) -> usize {
        (self.width() * self.stride()).next_multiple_of(16384)
    }
}

fn invalid() -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidInput,
        "invalid ANE matrix or surface dimensions",
    )
}

/// Immutable K by N projection, zero extended to one hardware tile.
#[derive(Clone)]
pub struct Program {
    chip: Chip,
    k: usize,
    n: usize,
    weights: Arc<[f16]>,
}
impl Program {
    pub fn new(chip: Chip, k: usize, n: usize, b: &[f16]) -> io::Result<Self> {
        let d = chip.width();
        if !(1..=d).contains(&k) || !(1..=d).contains(&n) || b.len() != k * n {
            return Err(invalid());
        }
        let mut weights = vec![f16::ZERO; d * d];
        for (r, row) in b.chunks_exact(n).enumerate() {
            for (c, &w) in row.iter().enumerate() {
                weights[index(d, r, c)] = w;
            }
        }
        Ok(Self {
            chip,
            k,
            n,
            weights: weights.into(),
        })
    }
    pub fn chip(&self) -> Chip {
        self.chip
    }
    pub fn packed(&self) -> &[f16] {
        &self.weights
    }
    pub fn pack_input(&self, row: &[f16], surface: &mut [u8]) -> io::Result<()> {
        if row.len() != self.k || surface.len() != self.chip.surface_size() {
            return Err(invalid());
        }
        surface.fill(0);
        self.write_row(row, surface);
        Ok(())
    }
    fn write_row(&self, row: &[f16], surface: &mut [u8]) {
        for (v, lane) in row.iter().zip(surface.chunks_exact_mut(self.chip.stride())) {
            lane[..2].copy_from_slice(&v.to_le_bytes());
        }
    }
    pub fn unpack_output(&self, surface: &[u8], row: &mut [f16]) -> io::Result<()> {
        if row.len() != self.n || surface.len() != self.chip.surface_size() {
            return Err(invalid());
        }
        for (v, lane) in row.iter_mut().zip(surface.chunks_exact(self.chip.stride())) {
            *v = f16::from_le_bytes([lane[0], lane[1]]);
        }
        Ok(())
    }
    fn check(&self, x: &[f16], y: &[f16]) -> io::Result<()> {
        if x.is_empty()
            || !x.len().is_multiple_of(self.k)
            || (x.len() / self.k).checked_mul(self.n) != Some(y.len())
        {
            return Err(invalid());
        }
        Ok(())
    }
}

// Sixteen DMA groups, each containing interleaved blocks of sixteen outputs.
fn index(d: usize, r: usize, c: usize) -> usize {
    ((c / 16 % 16) * (d / 256) + c / 256) * d * 16 + r * 16 + c % 16
}

pub trait AneBackend {
    /// Row-major [M,K] times resident [K,N]. Discard output on any error.
    fn gemm(&mut self, p: &Program, x: &[f16], y: &mut [f16]) -> io::Result<()>;
}

/// Opt-in selection. No implicit replay following a driver error.
pub fn open_or_emu(chip: Chip) -> Box<dyn AneBackend> {
    #[cfg(target_os = "linux")]
    if let Ok(device) = drm::Device::open(chip) {
        return Box::new(device);
    }
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if macos::available() {
        return Box::new(macos::Device::default());
    }
    let _ = chip;
    Box::new(emu::Emu)
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod macos;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod mil;
