use crate::Error;
use oxe_core::Mode;
pub const LIMIT: usize = 1024;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    I8,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Scan {
    Gdn,
    Gdp,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sparse {
    Dsa,
    Qsa,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Activation {
    SwiGlu,
    SqRelu,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MacroOp {
    RmsNormLinear,
    QkvNormRope,
    GatedAttn {
        causal: bool,
        gqa: u16,
        head_dim: u16,
        kv_fmt: Dtype,
    },
    RecurrentScan {
        kind: Scan,
        chunk_wy: u16,
    },
    SparseAttn {
        kind: Sparse,
        topk: u16,
    },
    HyperConnChain,
    MoEBlock {
        routed: u16,
        shared: u16,
        act: Activation,
    },
    DitBlock {
        double: bool,
        adaln: bool,
        ras_mask: bool,
    },
    VaeConvTile {
        i8: bool,
        halo: u16,
    },
    AudioCodecFrame,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tensor {
    pub rows: u32,
    pub width: u32,
    pub dtype: Dtype,
}
impl Tensor {
    pub fn bytes(self) -> Result<u64, Error> {
        let size = match self.dtype {
            Dtype::F32 => 4,
            Dtype::F16 => 2,
            Dtype::I8 => 1,
        };
        (self.rows as u64 * self.width as u64)
            .checked_mul(size)
            .filter(|&n| n > 0 && n <= isize::MAX as u64)
            .ok_or(Error::Graph)
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StateSlot {
    pub id: u16,
    pub version: u32,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Reduction {
    Ordered,
    Reassociated,
}
#[derive(Clone, Debug)]
pub struct Region {
    pub op: MacroOp,
    pub tensor: Tensor,
    pub reads: StateSlot,
    pub writes: StateSlot,
    /// Additional control predecessors, indexed in declaration order.
    pub after: Vec<usize>,
    pub reduction: Reduction,
}
#[derive(Clone, Debug)]
pub struct SemanticGraph {
    pub mode: Mode,
    pub regions: Vec<Region>,
}
impl SemanticGraph {
    /// The pilot uses shape-preserving in-place kernels. Version zero is
    /// external. Require topological declaration order to preserve strict folds.
    pub fn validate(&self) -> Result<(), Error> {
        if self.regions.is_empty() || self.regions.len() > LIMIT {
            return Err(Error::Graph);
        }
        let mut live = std::collections::BTreeMap::new();
        for (i, r) in self.regions.iter().enumerate() {
            r.tensor.bytes()?;
            if r.after.len() > LIMIT
                || r.after.iter().any(|&j| j >= i)
                || r.reads.id != r.writes.id
                || r.reads.version.checked_add(1) != Some(r.writes.version)
                || live
                    .insert(r.writes.id, (r.writes.version, r.tensor))
                    .unwrap_or((0, r.tensor))
                    != (r.reads.version, r.tensor)
            {
                return Err(Error::Graph);
            }
            if self.mode == Mode::Strict && r.reduction != Reduction::Ordered {
                return Err(Error::Contract);
            }
            use MacroOp::*;
            match r.op {
                GatedAttn { gqa: 0, .. }
                | GatedAttn { head_dim: 0, .. }
                | RecurrentScan { chunk_wy: 0, .. }
                | SparseAttn { topk: 0, .. }
                | MoEBlock { routed: 0, .. } => return Err(Error::Graph),
                GatedAttn { head_dim, gqa, .. }
                    if !r
                        .tensor
                        .width
                        .is_multiple_of(u32::from(head_dim) * u32::from(gqa)) =>
                {
                    return Err(Error::Graph)
                }
                _ => (),
            }
        }
        Ok(())
    }
    pub(crate) fn chain(tensor: Tensor, ops: impl IntoIterator<Item = MacroOp>) -> Self {
        Self {
            mode: Mode::Strict,
            regions: ops
                .into_iter()
                .enumerate()
                .map(|(i, op)| Region {
                    op,
                    tensor,
                    reads: StateSlot {
                        id: 0,
                        version: i as u32,
                    },
                    writes: StateSlot {
                        id: 0,
                        version: i as u32 + 1,
                    },
                    after: vec![],
                    reduction: Reduction::Ordered,
                })
                .collect(),
        }
    }
}

impl MacroOp {
    /// Four fixed-width fields for the versioned plan digest.
    pub(crate) fn encoding(self) -> u64 {
        use MacroOp::*;
        let words: [u16; 4] = match self {
            RmsNormLinear => [1, 0, 0, 0],
            QkvNormRope => [2, 0, 0, 0],
            GatedAttn {
                causal,
                gqa,
                head_dim,
                kv_fmt,
            } => [3, gqa, head_dim, (kv_fmt as u16) * 2 + u16::from(causal)],
            RecurrentScan { kind, chunk_wy } => [4, kind as u16, chunk_wy, 0],
            SparseAttn { kind, topk } => [5, kind as u16, topk, 0],
            HyperConnChain => [6, 0, 0, 0],
            MoEBlock {
                routed,
                shared,
                act,
            } => [7, routed, shared, act as u16],
            DitBlock {
                double,
                adaln,
                ras_mask,
            } => [8, double.into(), adaln.into(), ras_mask.into()],
            VaeConvTile { i8, halo } => [9, i8.into(), halo, 0],
            AudioCodecFrame => [10, 0, 0, 0],
        };
        words.into_iter().fold(0, |v, w| (v << 16) | u64::from(w))
    }
}
