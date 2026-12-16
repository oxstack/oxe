//! Experimental Apple Neural Engine projection kernels. No automatic model routing.
#[cfg(target_os = "linux")]
pub mod drm;
pub mod emu;
pub mod graph;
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
    rows: usize,
    width: usize,
    weights: Arc<[f16]>,
}
impl Program {
    pub fn new(chip: Chip, k: usize, n: usize, b: &[f16]) -> io::Result<Self> {
        let d = chip.width();
        if !(1..=d).contains(&k) || !(1..=d).contains(&n) || b.len() != k * n {
            return Err(invalid());
        }
        Ok(Self::pack(chip, 1, d, k, n, b))
    }

    /// One H14 EXEC per complete block of rows, with square D by D weights.
    pub fn h14(rows: usize, d: usize, b: &[f16]) -> io::Result<Self> {
        if !(matches!(rows, 8 | 32 | 64 | 256) || (rows, d) == (7, 2048))
            || !matches!(d, 256 | 512 | 1024 | 2048)
            || b.len() != d * d
        {
            return Err(invalid());
        }
        Ok(Self::pack(Chip::H14, rows, d, d, d, b))
    }

    fn output_width(&self) -> usize {
        if self.rows == 1 {
            self.width
        } else {
            self.n
        }
    }

    fn panel(&self) -> usize {
        let n = self.output_width();
        let limit = panel_width(self.rows, self.width);
        (1..=limit / 256)
            .rev()
            .map(|i| i * 256)
            .find(|&v| n.is_multiple_of(v))
            .unwrap_or(256)
    }

    // Keep the wide QKV input BO below 16 MiB by putting the final
    // complete panel after the output in BAR4. The first two panels
    // use the pooled 3072-output geometry in BAR5.
    fn output_span(&self) -> usize {
        self.surface_size() + 2 * (self.weights.len() - self.input_weights())
    }
    fn input_span(&self) -> usize {
        if self.input_weights() < self.weights.len() {
            8 * 3072 * 2
        } else {
            self.surface_size()
        }
    }
    fn input_weights(&self) -> usize {
        if (self.rows, self.width, self.n) == (8, 2048, 4608) {
            self.width * (self.n - self.panel())
        } else {
            self.weights.len()
        }
    }

    pub fn surface_size(&self) -> usize {
        (self.rows * self.width.max(self.output_width()) * self.chip.stride())
            .next_multiple_of(16384)
    }

    fn pack(chip: Chip, rows: usize, d: usize, k: usize, n: usize, b: &[f16]) -> Self {
        let mut weights = vec![f16::ZERO; d * d];
        for (r, row) in b.chunks_exact(n).enumerate() {
            for (c, &w) in row.iter().enumerate() {
                weights[index(panel_width(rows, d), d, r, c)] = w;
            }
        }
        Self {
            rows,
            width: d,
            chip,
            k,
            n,
            weights: weights.into(),
        }
    }
    pub fn chip(&self) -> Chip {
        self.chip
    }
    pub fn packed(&self) -> &[f16] {
        &self.weights
    }
    /// Pack one complete block into a native surface.
    pub fn pack_input(&self, row: &[f16], surface: &mut [u8]) -> io::Result<()> {
        if row.len() != self.k * self.rows || surface.len() != self.surface_size() {
            return Err(invalid());
        }
        if self.chip == Chip::H14 {
            surface[row.len() * 2..].fill(0);
            for (v, lane) in row.iter().zip(surface.as_chunks_mut::<2>().0) {
                *lane = v.to_le_bytes();
            }
            return Ok(());
        }
        surface.fill(0);
        for (v, lane) in row.iter().zip(surface.chunks_exact_mut(self.chip.stride())) {
            lane[..2].copy_from_slice(&v.to_le_bytes());
        }
        Ok(())
    }
    pub fn unpack_output(&self, surface: &[u8], row: &mut [f16]) -> io::Result<()> {
        if row.len() != self.n * self.rows || surface.len() != self.surface_size() {
            return Err(invalid());
        }
        if self.chip == Chip::H14 {
            for (v, &lane) in row.iter_mut().zip(surface.as_chunks::<2>().0) {
                *v = f16::from_le_bytes(lane);
            }
            return Ok(());
        }
        for (v, lane) in row.iter_mut().zip(surface.chunks_exact(self.chip.stride())) {
            *v = f16::from_le_bytes([lane[0], lane[1]]);
        }
        Ok(())
    }
    fn check(&self, x: &[f16], y: &[f16]) -> io::Result<()> {
        if x.is_empty()
            || !x.len().is_multiple_of(self.k * self.rows)
            || (x.len() / self.k).checked_mul(self.n) != Some(y.len())
        {
            return Err(invalid());
        }
        Ok(())
    }
}

// Keep the largest spatial programs within the measured per-task weight budget.
fn panel_width(rows: usize, d: usize) -> usize {
    match (rows, d) {
        (256, 1024) => 512,
        (256, 2048) => 256,
        _ => d,
    }
}
// Each panel contains sixteen DMA groups of interleaved 16-output blocks.
fn index(n: usize, d: usize, r: usize, c: usize) -> usize {
    let base = (c / n) * n * d;
    let c = c % n;
    base + ((c / 16 % 16) * (n / 256) + c / 256) * d * 16 + r * 16 + c % 16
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

#[cfg(target_os = "linux")]
pub use drm as linux_drm;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub mod macos;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
pub use macos as macos_coreml;
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
mod mil;

/// No model route has passed both performance and quality gates for auto.
pub fn enabled() -> bool {
    explicit_opt_in(std::env::var("OXE_ANE").ok().as_deref())
}

fn explicit_opt_in(value: Option<&str>) -> bool {
    matches!(value, Some("1" | "on"))
}

#[cfg(test)]
mod tests {
    #[test]
    fn model_routing_requires_explicit_opt_in() {
        for value in [
            None,
            Some("auto"),
            Some("off"),
            Some("0"),
            Some(""),
            Some("typo"),
        ] {
            assert!(!super::explicit_opt_in(value));
        }
        for value in ["1", "on"] {
            assert!(super::explicit_opt_in(Some(value)));
        }
    }
}
