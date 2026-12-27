//! Byte accounting for the Qwen4-35B text trunk. Budget excludes OS reserve.
use std::io::{Error, Result};
const MIB: u64 = 1 << 20;

mod verify;
pub(crate) use verify::checkpoint_bytes;
pub use verify::{qwen_depth, verify_workspace, DEFAULT_DRAFT_DEPTH};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FitqExpertResidency {
    Resident,
    Streamed { hot_bytes: u64 },
}
#[derive(Debug, Clone, Copy, Default)]
pub struct ActiveWeights {
    /// Includes all scales, rotations and expert metadata tensors.
    pub fixed: u64,
    /// Compressed gate, up and down streams only.
    pub experts: u64,
}
#[derive(Debug, Clone, Copy)]
pub struct FitqAdmissionEstimate {
    pub active: ActiveWeights,
    pub resident: u64,
    pub ple_cache: u64,
    pub kv: u64,
    pub workspace: u64,
    pub staging: u64,
    pub total: u64,
}
impl FitqAdmissionEstimate {
    /// Workspace must include recurrent state, graph, direct I/O scratch, and host buffers.
    pub fn new(
        active: ActiveWeights,
        mode: FitqExpertResidency,
        context: u64,
        workspace: u64,
        npu: bool,
    ) -> Result<Self> {
        let invalid = || Error::other("invalid FITQ memory plan");
        if !(1..=1 << 20).contains(&context) || workspace == 0 {
            return Err(invalid());
        }
        let (payload, ple_cache) = match mode {
            FitqExpertResidency::Resident => (active.experts, 256 * MIB),
            FitqExpertResidency::Streamed { hot_bytes } if (1..=6 << 30).contains(&hot_bytes) => {
                (hot_bytes.min(active.experts), 64 * MIB)
            }
            _ => return Err(invalid()),
        };
        let resident = active.fixed.checked_add(payload).ok_or_else(invalid)?;
        let kv = context * 8960;
        // Staging::new with the maximum shape includes crouton input and FP32 output.
        let staging = if npu {
            128 * MIB
                + 17 * MIB
                + 40960
                + 64 * MIB
                + if matches!(mode, FitqExpertResidency::Streamed { .. }) {
                    2 * 64 * MIB
                } else {
                    0
                }
        } else {
            0
        };
        let total = [resident, ple_cache, kv, workspace, staging]
            .into_iter()
            .try_fold(0u64, u64::checked_add)
            .ok_or_else(invalid)?;
        Ok(Self {
            active,
            resident,
            ple_cache,
            kv,
            workspace,
            staging,
            total,
        })
    }
    /// Optional resident BF16 banks plus two 2048 x 8192 FP32 buffers.
    pub fn with_bf16(mut self, ple: bool, mtp: bool) -> Result<Self> {
        if self.staging == 0 {
            return Err(Error::other("BF16 requires FITQ staging"));
        }
        let bytes =
            (128 + 695 + if mtp { 2 } else { 0 } + if ple { 40 } else { 0 }) * MIB + MIB / 2;
        self.total = self
            .total
            .checked_add(bytes)
            .ok_or_else(|| Error::other("BF16 budget overflow"))?;
        self.staging += bytes;
        Ok(self)
    }
    pub fn admit(&self, budget: u64) -> Result<()> {
        if self.total > budget {
            Err(Error::other("FITQ exceeds resident budget"))
        } else {
            Ok(())
        }
    }
}
#[test]
fn budgets() {
    use FitqExpertResidency::*;
    let plan = |mode| {
        FitqAdmissionEstimate::new(
            ActiveWeights {
                fixed: 4 << 30,
                experts: 12 << 30,
            },
            mode,
            65536,
            2 << 30,
            true,
        )
        .unwrap()
    };
    let base = plan(Resident);
    assert_eq!(
        plan(Streamed { hot_bytes: 1 }).staging - base.staging,
        128 * MIB
    );
    let core = base.with_bf16(false, false).unwrap();
    let full = base.with_bf16(true, true).unwrap();
    assert_eq!(core.staging - base.staging, 823 * MIB + MIB / 2);
    assert_eq!(full.total - core.total, 42 * MIB);
    assert!(full.admit(full.total - 1).is_err());
    assert!(core.admit(full.total - 1).is_ok());
    assert!(plan(Resident).admit(32 << 30).is_ok());
    assert!(plan(Resident).admit(16 << 30).is_err());
    assert!(plan(Streamed { hot_bytes: 4 << 30 })
        .admit(16 << 30)
        .is_ok());
    assert!(FitqAdmissionEstimate::new(
        ActiveWeights {
            fixed: u64::MAX,
            experts: 1
        },
        Resident,
        1,
        1,
        false
    )
    .is_err());
}
