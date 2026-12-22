// SPDX-License-Identifier: MIT
use crate::{check, code::CodeId, invalid, Result};
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileOrder {
    InputMajor,
    OutputMajor,
    /// Ultra trellises interleave 16-byte planes across up to 32 K tiles.
    Grouped32,
}
#[derive(Clone, Copy, Debug)]
pub struct MatrixPlan {
    pub code: CodeId,
    pub order: TileOrder,
    pub n: usize,
    pub k: usize,
    pub unit: f32,
}
impl MatrixPlan {
    pub fn bytes(self) -> Result<usize> {
        check(
            self.n > 0
                && self.k > 0
                && self.n.is_multiple_of(16)
                && self.k.is_multiple_of(16)
                && self.unit > 0.
                && self.unit.is_finite(),
        )?;
        check(if self.order == TileOrder::Grouped32 {
            matches!(self.code, CodeId::T1p5 | CodeId::T2 | CodeId::T2p5)
        } else if self.code == CodeId::Plain8 {
            self.unit == 1.
        } else {
            self.code == CodeId::T1p5
                || self.code.name().starts_with('t') == (self.order == TileOrder::OutputMajor)
        })?;
        (self.n / 16)
            .checked_mul(self.k / 16)
            .and_then(|v| v.checked_mul(self.code.spec().tile_bytes))
            .ok_or_else(invalid)
    }
    #[cfg(target_arch = "aarch64")]
    pub(crate) fn tile(self, n: usize, k: usize) -> usize {
        if self.code == CodeId::Plain8 {
            return n * 16 * self.k + k * 16;
        }
        let i = match self.order {
            TileOrder::InputMajor => k * (self.n / 16) + n,
            TileOrder::OutputMajor | TileOrder::Grouped32 => n * (self.k / 16) + k,
        };
        i * self.code.spec().tile_bytes
    }
}
/// Byte offsets relative to the owning shard, not host addresses.
#[repr(C, align(64))]
#[derive(Clone, Copy, Debug)]
pub struct ExpertProjDesc {
    pub weights: u64,
    pub scales: u64,
    pub out_signs: u64,
    pub n: u64,
    pub k: u64,
    pub code: CodeId,
    pub order: TileOrder,
    pub unit: f32,
    pub rot_in: u32,
    pub rot_out: u32,
    pub shard: u32,
}

impl ExpertProjDesc {
    pub(crate) fn from_record(
        plan: MatrixPlan,
        record: &serde_json::Value,
        shard: usize,
        parts: &std::collections::BTreeMap<String, std::ops::Range<usize>>,
    ) -> Result<Self> {
        let offset = |key: &str| parts.get(key).map(|r| r.start as u64).ok_or_else(invalid);
        let rotation =
            |key: &str| u32::try_from(crate::validate::num(&record[key])?).map_err(|_| invalid());
        let rot_out = rotation("rot_out")?;
        Ok(Self {
            weights: offset(if plan.code == CodeId::Plain8 {
                "u8"
            } else {
                "streams"
            })?,
            scales: offset("s_row")?,
            out_signs: if rot_out > 1 { offset("out_signs")? } else { 0 },
            n: plan.n as u64,
            k: plan.k as u64,
            code: plan.code,
            order: plan.order,
            unit: plan.unit,
            rot_in: rotation("rot_in")?,
            rot_out,
            shard: shard.try_into().map_err(|_| invalid())?,
        })
    }
    /// Only called on descriptors derived from this immutable mapping.
    pub(crate) fn projection<'a>(
        &self,
        map: &'a [u8],
        scales: &'a [f32],
    ) -> Result<crate::cpu::Projection<'a>> {
        check(
            matches!(self.rot_in, 1 | 128)
                && matches!(self.rot_out, 1 | 128)
                && self.k.is_multiple_of(128),
        )?;
        let plan = MatrixPlan {
            code: self.code,
            order: self.order,
            n: self.n.try_into().map_err(|_| invalid())?,
            k: self.k.try_into().map_err(|_| invalid())?,
            unit: self.unit,
        };
        let view = |offset: u64, len: usize| map.get(usize::try_from(offset).ok()?..)?.get(..len);
        Ok(crate::cpu::Projection {
            plan,
            weights: view(self.weights, plan.bytes()?).ok_or_else(invalid)?,
            scales,
            out_signs: if self.rot_out == 1 {
                None
            } else {
                Some(view(self.out_signs, plan.n / 8).ok_or_else(invalid)?)
            },
        })
    }
}
const _: () = assert!(std::mem::size_of::<ExpertProjDesc>() == 64);
