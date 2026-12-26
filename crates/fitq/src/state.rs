//! Native causal state. Lengths come from the validated model and token count,
//! never from a length field inside the payload.
use crate::{check, invalid, Result};

#[derive(Clone, Copy, Default, Debug)]
pub struct Layout {
    pub fixed: usize,
    pub row: usize,
    pub pooled: usize,
    /// The first Nano token has no preceding hidden state for the teacher.
    pub shifted: usize,
}

impl Layout {
    pub fn bytes(self, n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        self.fixed
            .saturating_add(self.row.saturating_mul(n))
            .saturating_add(self.pooled.saturating_mul(n / 4))
            .saturating_add(self.shifted.saturating_mul(n - 1))
    }
}

pub enum Transfer<'a> {
    Save(&'a mut Vec<u8>),
    Load(&'a [u8]),
}

impl Transfer<'_> {
    pub fn loading(&self) -> bool {
        matches!(self, Self::Load(_))
    }
    pub fn begin(&mut self, bytes: usize) -> Result<()> {
        match self {
            Self::Save(out) => out.try_reserve_exact(bytes).map_err(std::io::Error::other),
            Self::Load(src) => check(src.len() == bytes),
        }
    }
    pub fn bytes(&mut self, data: &mut [u8]) -> Result<()> {
        match self {
            Self::Save(out) => out.extend_from_slice(data),
            Self::Load(src) => {
                data.copy_from_slice(src.split_off(..data.len()).ok_or_else(invalid)?);
            }
        }
        Ok(())
    }
    pub fn floats(&mut self, data: &mut [f32]) -> Result<()> {
        match self {
            Self::Save(out) => out.extend(data.iter().flat_map(|x| x.to_le_bytes())),
            Self::Load(src) => {
                let bytes = src.split_off(..size_of_val(data)).ok_or_else(invalid)?;
                for (x, word) in data.iter_mut().zip(bytes.as_chunks::<4>().0) {
                    *x = f32::from_le_bytes(*word);
                }
            }
        }
        Ok(())
    }
    // Packed KV words may contain arbitrary bit patterns, including NaN.
    pub fn halves(&mut self, data: &mut [half::f16]) -> Result<()> {
        match self {
            Self::Save(out) => out.extend(data.iter().flat_map(|x| x.to_le_bytes())),
            Self::Load(src) => {
                let bytes = src.split_off(..size_of_val(data)).ok_or_else(invalid)?;
                for (x, word) in data.iter_mut().zip(bytes.as_chunks::<2>().0) {
                    *x = half::f16::from_le_bytes(*word);
                }
            }
        }
        Ok(())
    }
}
