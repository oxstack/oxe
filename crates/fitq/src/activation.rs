// SPDX-License-Identifier: MIT
use crate::{check, Result};
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Activation128 {
    pub q: [i8; 128],
    pub scale: f32,
    pub sum: i32,
}
const _: () = assert!(std::mem::size_of::<Activation128>() == 136);
impl Activation128 {
    pub fn prepare(x: &[f32; 128], signs: Option<&[u8; 16]>) -> Result<Self> {
        check(
            x.iter()
                .all(|v| v.is_finite() && v.abs() <= f32::MAX / 256.),
        )?;
        #[cfg(target_arch = "aarch64")]
        {
            unsafe extern "C" {
                fn fitq_a8(x: *const f32, signs: *const u8, out: *mut Activation128);
            }
            let mut out = Self {
                q: [0; 128],
                scale: 0.,
                sum: 0,
            };
            // SAFETY: the ABI reads exactly one fixed-size input and optional sign block.
            unsafe {
                fitq_a8(
                    x.as_ptr(),
                    signs.map_or(std::ptr::null(), |s| s.as_ptr()),
                    &mut out,
                )
            };
            Ok(out)
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            let _ = signs;
            Err(crate::invalid())
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ActivationKey {
    pub activation_id: u64,
    pub dim: usize,
    pub sign_group_id: u64,
    pub rot: usize,
    pub block_size: usize,
}
/// One live token batch. IDs must uniquely identify immutable inputs and signs.
#[derive(Default)]
pub struct ActivationCache {
    #[cfg(test)]
    pub(crate) transforms: usize,
    key: Option<ActivationKey>,
    blocks: Vec<Activation128>,
}
impl ActivationCache {
    /// Token-major input, block-major result (tokens contiguous within a block).
    pub fn prepare(
        &mut self,
        key: ActivationKey,
        x: &[f32],
        signs: &[u8],
    ) -> Result<&[Activation128]> {
        check(
            key.block_size == 128
                && matches!(key.rot, 1 | 128)
                && key.dim > 0
                && key.dim.is_multiple_of(128)
                && x.len().is_multiple_of(key.dim)
                && (1..=16).contains(&(x.len() / key.dim))
                && signs.len() == if key.rot == 128 { key.dim / 8 } else { 0 },
        )?;
        if self.key != Some(key) || self.blocks.len() != x.len() / 128 {
            self.key = None;
            self.blocks.clear();
            self.blocks
                .try_reserve(x.len() / 128)
                .map_err(|_| crate::invalid())?;
            for b in 0..key.dim / 128 {
                let s = signs
                    .get(b * 16..b * 16 + 16)
                    .map(|s| s.try_into().unwrap());
                for row in x.chunks_exact(key.dim) {
                    #[cfg(test)]
                    {
                        self.transforms += 1;
                    }
                    self.blocks.push(Activation128::prepare(
                        row[128 * b..128 * b + 128].try_into().unwrap(),
                        s,
                    )?);
                }
            }
            self.key = Some(key);
        }
        Ok(&self.blocks)
    }
}
