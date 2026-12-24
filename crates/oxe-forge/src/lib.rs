//! Shape-specialized forward reductions. All widths and register costs
//! describe this lowering, not guarantees about a downstream MSL compiler.
mod arm;
mod metal;
mod pack;
pub mod production;
pub use arm::emit_arm;
pub use metal::emit_metal;
pub use pack::{pack_activations, pack_weights};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SiliconTarget {
    AppleM4ProMetal,
    SnapdragonOryon,
    AppleM2Avalanche,
    HexagonV73,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantFmt {
    Q4K,
    Q6K,
    Q8_0,
    BF16,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelSpec {
    pub target: SiliconTarget,
    pub quant: QuantFmt,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub has_bias: bool,
    /// Apply ReLU after optional bias.
    pub fused_epilogue: bool,
    pub activation_stationary: bool,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Op {
    Sdot,
    Smmla,
    HalfMma,
    Hvx,
}
/// One left-fold step. Every FP operation rounds separately to FP32
/// except inside the opaque Metal MMA primitive.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    Dot32,
    Convert,
    WeightScale,
    SubtractMinTimesSum,
    ActivationScale,
    Add,
    HalfMma8,
    Bias,
    Relu,
}
/// Compact tree: fold from +0 in increasing K, then apply the suffix once.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReductionTree {
    pub spec: KernelSpec,
    pub start: u32,
    pub stride: u32,
    pub groups: u32,
    /// Group offsets visited within one unrolled loop iteration.
    pub offsets: Vec<u32>,
    pub body: Vec<Step>,
    pub suffix: Vec<Step>,
}
impl ReductionTree {
    pub fn canonical(spec: KernelSpec) -> Self {
        use Step::*;
        let (stride, body) = if spec.target == SiliconTarget::AppleM4ProMetal {
            (8, vec![HalfMma8])
        } else {
            let mut v = vec![Dot32, Convert, WeightScale];
            if spec.quant == QuantFmt::Q4K {
                v.push(SubtractMinTimesSum)
            }
            v.extend([ActivationScale, Add]);
            (32, v)
        };
        let mut suffix = vec![];
        if spec.has_bias {
            suffix.push(Bias)
        }
        if spec.fused_epilogue {
            suffix.push(Relu)
        }
        Self {
            spec,
            start: 0,
            stride,
            groups: spec.k.div_ceil(stride),
            offsets: vec![0],
            body,
            suffix,
        }
    }
    pub fn verify(&self, spec: KernelSpec) -> Result<(), &'static str> {
        let expected = Self::canonical(spec);
        // Induction on loop iterations. Iteration i starts at i*width.
        // Equality of the ordered children proves that every group is
        // visited once with the previous group's rounded accumulator.
        let width = u32::try_from(self.offsets.len()).map_err(|_| "unroll overflow")?;
        if width == 0
            || !self.groups.is_multiple_of(width)
            || !self.offsets.iter().copied().eq(0..width)
        {
            return Err("reordered or missing group");
        }
        if self.spec != spec
            || self.start != expected.start
            || self.stride != expected.stride
            || self.groups != expected.groups
            || self.body != expected.body
            || self.suffix != expected.suffix
        {
            return Err("noncanonical reduction");
        }
        Ok(())
    }
}
#[derive(Debug)]
pub struct Schedule {
    pub op: Op,
    pub mr: u32,
    pub nr: u32,
    pub unroll: u32,
    pub prefetch: u32,
    pub registers: u32,
    pub limit: u32,
    pub reduction: ReductionTree,
}
pub fn synthesize(s: KernelSpec) -> Result<Schedule, &'static str> {
    use SiliconTarget::*;
    if s.m == 0
        || s.m > 16
        || s.n == 0
        || s.k == 0
        || s.k > 1 << 20
        || s.n > 1 << 20
        || s.k.checked_mul(s.n).is_none_or(|x| x > u32::MAX / 4)
        || !s.activation_stationary
    {
        return Err("unsupported shape or dataflow");
    }
    let groups = s.k / 32;
    let (op, mr, nr, unroll, prefetch, registers, limit) = match s.target {
        AppleM2Avalanche | SnapdragonOryon => {
            if !matches!(s.quant, QuantFmt::Q4K | QuantFmt::Q6K | QuantFmt::Q8_0)
                || (s.quant == QuantFmt::Q6K && !s.k.is_multiple_of(256))
                || s.m > 8
                || !s.n.is_multiple_of(2)
                || !s.k.is_multiple_of(32)
            {
                return Err("ARM requires paired columns and full packed groups");
            }
            // Avalanche measured 202.3 vs 172.3 GMAC/s. Oryon prefers I8MM.
            // Only caller-saved vectors are allocatable. One accumulator per
            // row, twelve scratch vectors plus four zipped operands for I8MM.
            // Rank candidates by target throughput. Oryon uses ordinal
            // preferences until the shape-specific measurements land.
            let (dot, mma, lookahead, cap) = if s.target == AppleM2Avalanche {
                (2023, 1723, 2, 2)
            } else {
                (1, 2, 4, 4)
            };
            let op = if dot > mma || s.quant == QuantFmt::Q6K {
                Op::Sdot
            } else {
                Op::Smmla
            };
            let scratch = if op == Op::Sdot { 12 } else { 16 };
            let mr = s.m.min(24 - scratch);
            let unroll = [4, 2, 1]
                .into_iter()
                .find(|&u| u <= cap && groups.is_multiple_of(u))
                .unwrap();
            let bytes = if s.quant == QuantFmt::Q4K { 48 } else { 80 };
            (op, mr, 2, unroll, bytes * lookahead, scratch + mr, 32)
        }
        AppleM4ProMetal => {
            // One SIMD group. Each 8x8 FP32 fragment costs two scalars per lane.
            let mr = s.m.next_multiple_of(8);
            // Minimize staged half elements over the whole N sweep,
            // charging for padded lanes and repeated activation loads.
            let nr = [8, 16, 24, 32]
                .into_iter()
                .min_by_key(|&c| s.n.div_ceil(c) * (mr + c))
                .unwrap();
            (
                Op::HalfMma,
                mr,
                nr,
                1,
                0,
                24 + mr * nr / 32 + (mr + nr) / 4,
                128,
            )
        }
        HexagonV73 => (Op::Hvx, s.m.min(8), 4, 1, 0, 12 + 2 * s.m.min(8), 32),
    };
    if registers > limit || mr < s.m && op != Op::Hvx {
        return Err("register spill");
    }
    let mut reduction = ReductionTree::canonical(s);
    reduction.offsets = (0..unroll).collect();
    reduction.verify(s)?;
    Ok(Schedule {
        op,
        mr,
        nr,
        unroll,
        prefetch,
        registers,
        limit,
        reduction,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn order() {
        for target in [
            SiliconTarget::AppleM4ProMetal,
            SiliconTarget::SnapdragonOryon,
            SiliconTarget::AppleM2Avalanche,
            SiliconTarget::HexagonV73,
        ] {
            let s = KernelSpec {
                target,
                quant: QuantFmt::Q4K,
                m: 8,
                k: 256,
                n: 128,
                has_bias: true,
                fused_epilogue: true,
                activation_stationary: true,
            };
            let p = synthesize(s).unwrap();
            assert!(p.registers <= p.limit);
            let mut tree = p.reduction;
            tree.verify(s).unwrap();
            let mut reordered = tree.clone();
            reordered.offsets = vec![1, 0];
            assert!(reordered.verify(s).is_err());
            tree.suffix.reverse();
            assert!(tree.verify(s).is_err());
            tree.suffix.reverse();
            tree.body.reverse();
            if tree.body.len() > 1 {
                assert!(tree.verify(s).is_err())
            }
            tree.stride *= 2;
            assert!(tree.verify(s).is_err());
            assert!(synthesize(KernelSpec { k: u32::MAX, ..s }).is_err());
        }
    }
}
