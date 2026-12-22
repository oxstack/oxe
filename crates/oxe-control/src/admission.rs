use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Fit {
    FitsComfortably,
    FitsSmallerContext,
    SwapActiveModel,
    AvailableOnFleet,
    ExceedsMemory,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Estimate {
    /// Includes scratch space, excludes KV and separate draft weights.
    pub resident_mib: u64,
    pub draft_mib: u64,
    pub kv_mib: u64,
    pub context: u32,
}

impl Estimate {
    /// Reserve 1 GiB for the host. Only offer context reduction down to 4K.
    pub fn fit(&self, available_mib: u64, reclaimable_mib: u64, fleet_mib: Option<u64>) -> Fit {
        let base = self.resident_mib as u128 + self.draft_mib as u128 + 1024;
        let full = base + self.kv_mib as u128;
        let free = available_mib as u128;
        if full <= free {
            Fit::FitsComfortably
        } else if self.context > 4096
            && base + (self.kv_mib as u128 * 4096).div_ceil(self.context as u128) <= free
        {
            Fit::FitsSmallerContext
        } else if full <= free + reclaimable_mib as u128 {
            Fit::SwapActiveModel
        } else if fleet_mib.is_some_and(|n| full <= n as u128) {
            Fit::AvailableOnFleet
        } else {
            Fit::ExceedsMemory
        }
    }
}

#[test]
fn fit_includes_draft_headroom_and_context() {
    use Fit::*;
    let e = Estimate {
        resident_mib: 2048,
        draft_mib: 1024,
        kv_mib: 2048,
        context: 8192,
    };
    assert_eq!(e.fit(6144, 0, None), FitsComfortably);
    assert_eq!(e.fit(5120, 0, None), FitsSmallerContext);
    assert_eq!(e.fit(5119, 1025, None), SwapActiveModel);
    assert_eq!(e.fit(4096, 0, Some(6144)), AvailableOnFleet);
    assert_eq!(e.fit(4096, 0, None), ExceedsMemory);
}
