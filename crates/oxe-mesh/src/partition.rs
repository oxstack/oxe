//! Ordered four-host placement. Embedding and readout stay on host zero.
//! Capacities must already exclude runtime, scratch and endpoint weights.
use crate::Result;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Layer {
    pub weights: u64,
    #[serde(default)]
    pub kv_per_token: u64,
    #[serde(default)]
    pub recurrent: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placement {
    pub available: [u64; 4],
    pub context: u64,
    pub layers: Vec<Layer>,
}

impl Placement {
    /// Minimize the highest fraction of capacity used, to one basis point.
    /// Reserve a rollback copy of each recurrent bank. Attention rewinds by
    /// cursor, so the existing KV allocation suffices.
    pub fn cuts(&self) -> Result<[u32; 4]> {
        let n = self.layers.len();
        if !(5..=512).contains(&n) || self.context == 0 || self.available.contains(&0) {
            return Err("expected four host budgets, a context and 5..512 layers".into());
        }
        let mut sums = vec![0u64];
        for layer in &self.layers {
            if layer.weights == 0 {
                return Err("missing layer weight size".into());
            }
            let bytes = layer
                .kv_per_token
                .checked_mul(self.context)
                .and_then(|kv| kv.checked_add(layer.weights))
                .and_then(|s| s.checked_add(layer.recurrent.checked_mul(2)?))
                .and_then(|s| s.checked_add(*sums.last()?))
                .ok_or("layer budget overflow")?;
            sums.push(bytes);
        }
        let fit = |bp: u64| {
            let budget = self
                .available
                .map(|v| (u128::from(v) * u128::from(bp) / 10000) as u64);
            // For each reachable end keep the earliest starting cut. It
            // leaves the smallest total prefix + suffix for the local host.
            let mut paths = vec![None; n];
            for (i, path) in paths.iter_mut().enumerate().skip(1) {
                *path = Some([i, 0, 0, 0]);
            }
            for host in 1..=3 {
                let mut next = vec![None; n];
                for end in host + 1..n {
                    for start in (host..end).rev() {
                        if sums[end] - sums[start] > budget[host] {
                            break;
                        }
                        if let Some(mut path) = paths[start] {
                            path[host] = end;
                            if next[end].is_none_or(|old: [usize; 4]| path[0] < old[0]) {
                                next[end] = Some(path);
                            }
                        }
                    }
                }
                paths = next;
            }
            paths
                .into_iter()
                .flatten()
                .find(|p| sums[p[0]] + (sums[n] - sums[p[3]]) <= budget[0])
        };
        let (mut lo, mut hi) = (0, 10000);
        while lo < hi {
            let mid = (lo + hi) / 2;
            if fit(mid).is_some() {
                hi = mid
            } else {
                lo = mid + 1
            }
        }
        Ok(fit(lo)
            .ok_or("no four-host split fits the context and rollback budget")?
            .map(|v| v as u32))
    }
}

#[test]
fn hybrid_budget_includes_journal_and_both_local_edges() {
    let mut p = Placement {
        available: [20, 18, 14, 10],
        context: 4,
        layers: (0..5)
            .map(|i| Layer {
                weights: 10,
                kv_per_token: u64::from(i == 2),
                recurrent: if i == 1 { 4 } else { 0 },
            })
            .collect(),
    };
    assert_eq!(p.cuts().unwrap(), [1, 2, 3, 4]);
    for i in 0..4 {
        p.available[i] -= 1;
        assert!(p.cuts().is_err());
        p.available[i] += 1;
    }
    p.layers[1].recurrent = u64::MAX;
    assert!(p.cuts().is_err());
}
