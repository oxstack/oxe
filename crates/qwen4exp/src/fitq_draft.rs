//! Strict verification and cache identity. A rejected proposal never enters target KV.
use crate::fitq_model::{invalid, FitqModel};
use serde_json::Value;
use std::io::Result;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefillIdentity {
    OryonA8_128,
    HexagonA8_128,
    HexagonTurboHmx {
        min_n: usize,
        ple: bool,
        routed_stripes: Option<usize>,
    },
    HexagonExperimental {
        q8_attention: bool,
        wy: bool,
        min_n: usize,
        packed: bool,
        ple: bool,
        routed_stripes: Option<usize>,
    },
    HexagonQFloat(usize),
    HexagonQFloatBudget {
        min_n: usize,
        routed_stripes: usize,
    },
}
#[derive(Debug, Clone, Copy, Default)]
pub struct StrictBoundary {
    first_tainted: Option<usize>,
}
impl StrictBoundary {
    pub fn taint(&mut self, pos: usize) {
        self.first_tainted = Some(self.reusable(pos));
    }
    pub fn reusable(self, end: usize) -> usize {
        self.first_tainted.map_or(end, |p| p.min(end))
    }
    pub fn truncate(&mut self, end: usize) {
        if self.first_tainted.is_some_and(|pos| end <= pos) {
            self.first_tainted = None
        }
    }
}
pub fn validate_dflash2(target: &FitqModel, draft: &Value) -> Result<()> {
    let expected = target.manifest()["meta"]["model"]["config_sha256"]
        .as_str()
        .ok_or_else(invalid)?;
    if expected.len() != 64
        || !expected.bytes().all(|c| c.is_ascii_hexdigit())
        || draft["config_sha256"] != expected
    {
        return Err(invalid());
    }
    Ok(())
}
pub fn greedy(logits: &[f32]) -> Result<usize> {
    if logits.is_empty() || !logits.iter().all(|v| v.is_finite()) {
        return Err(invalid());
    }
    Ok((1..logits.len()).fold(0, |i, j| if logits[j] > logits[i] { j } else { i }))
}
/// Leviathan acceptance with independent uniform draws in [0,1). Inputs are
/// nonnegative target/draft masses over the same vocabulary, not logits.
pub fn verify_sampled(
    p: &[f64],
    q: &[f64],
    candidate: usize,
    accept: f64,
    resample: f64,
) -> Result<usize> {
    if p.len() != q.len()
        || candidate >= q.len()
        || q[candidate] <= 0.
        || !(0.0..1.).contains(&accept)
        || !(0.0..1.).contains(&resample)
        || !p.iter().chain(q).all(|x| x.is_finite() && *x >= 0.)
    {
        return Err(invalid());
    }
    let ps = p.iter().sum::<f64>();
    let qs = q.iter().sum::<f64>();
    verify_masses(p, q, [ps, qs], candidate, accept, resample)
}
/// Caller checks draws, lengths and masses before passing precomputed totals.
pub(crate) fn verify_masses(
    p: &[f64],
    q: &[f64],
    [ps, qs]: [f64; 2],
    candidate: usize,
    accept: f64,
    resample: f64,
) -> Result<usize> {
    if ps <= 0. || !ps.is_finite() || !qs.is_finite() {
        return Err(invalid());
    }
    if accept < (p[candidate] / ps) / (q[candidate] / qs) {
        return Ok(candidate);
    }
    let residual = || p.iter().zip(q).map(|(x, y)| (x / ps - y / qs).max(0.));
    let mut threshold = resample * residual().sum::<f64>();
    let mut last = None;
    for (i, m) in residual().enumerate() {
        if m > 0. {
            last = Some(i);
            if threshold < m {
                return Ok(i);
            }
            threshold -= m;
        }
    }
    last.ok_or_else(invalid)
}
#[test]
fn strict() {
    let p = [0.2, 0.8];
    let q = [0.5, 0.5];
    assert_eq!(verify_sampled(&p, &q, 0, 0.39, 0.).unwrap(), 0);
    assert_eq!(verify_sampled(&p, &q, 0, 0.41, 0.99).unwrap(), 1);
    let mut b = StrictBoundary::default();
    b.taint(10);
    b.taint(13);
    assert_eq!(b.reusable(11), 10);
    b.truncate(8);
    assert_eq!(b.reusable(11), 11);
}
