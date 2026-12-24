//! Target-only decisions. Caller supplies independent uniforms in [0,1).
//! A sampled proposal must actually be drawn from q before observing the
//! acceptance uniform. Deterministic forest candidates use point coupling.
use super::{Forest, Plan, Result};
#[derive(Debug, PartialEq)]
pub struct Decision {
    pub token: usize,
    pub accepted: bool,
}
fn distribution(p: &[f64]) -> Result<()> {
    if p.iter()
        .any(|&v| !v.is_finite() || !(0. ..=1.).contains(&v))
        || (p.iter().sum::<f64>() - 1.).abs() > 1e-12
    {
        return Err("invalid distribution");
    }
    Ok(())
}
fn uniform(x: f64) -> Result<()> {
    if !(0. ..1.).contains(&x) {
        Err("invalid uniform")
    } else {
        Ok(())
    }
}
fn sample(p: &[f64], u: f64) -> Result<usize> {
    uniform(u)?;
    let mut t = u * p.iter().sum::<f64>();
    let mut last = None;
    for (i, &x) in p.iter().enumerate() {
        if x > 0. {
            last = Some(i);
            if t < x {
                return Ok(i);
            }
            t -= x
        }
    }
    last.ok_or("empty residual")
}
pub fn leviathan(
    p: &[f64],
    q: &[f64],
    candidate: usize,
    accept: f64,
    resample: f64,
) -> Result<Decision> {
    distribution(p)?;
    distribution(q)?;
    uniform(accept)?;
    uniform(resample)?;
    if q.len() != p.len() || candidate >= p.len() || q[candidate] == 0. {
        return Err("impossible draft");
    }
    if accept < (p[candidate] / q[candidate]).min(1.) {
        return Ok(Decision {
            token: candidate,
            accepted: true,
        });
    }
    let residual: Vec<_> = p.iter().zip(q).map(|(x, y)| (x - y).max(0.)).collect();
    Ok(Decision {
        token: sample(&residual, resample)?,
        accepted: false,
    })
}
pub fn point(p: &[f64], candidate: usize, accept: f64, resample: f64) -> Result<Decision> {
    if candidate >= p.len() {
        return Err("invalid candidate");
    }
    let mut q = vec![0.; p.len()];
    q[candidate] = 1.;
    leviathan(p, &q, candidate, accept, resample)
}
/// Reuse a child only after the target has chosen its token. The last
/// token is the target bonus or mismatch. No draft state is committed.
pub fn walk(
    f: &Forest,
    plan: &Plan,
    mut target: impl FnMut(Option<usize>) -> Result<u32>,
) -> Result<Vec<u32>> {
    let mut path = vec![];
    let mut parent = None;
    for _ in 0..=plan.active.len() {
        let token = target(parent)?;
        path.push(token);
        let mut next = None;
        for &i in &plan.active {
            let b = f.nodes.get(i).ok_or("bad index")?;
            if b.parent == parent && b.token == token {
                next = Some(i);
                break;
            }
        }
        if next.is_none() {
            return Ok(path);
        }
        parent = next;
    }
    Err("cycle")
}
pub fn greedy(logits: &[f32]) -> Result<u32> {
    if logits.is_empty() || logits.iter().any(|v| !v.is_finite()) {
        return Err("invalid logits");
    }
    let mut winner = 0;
    for i in 1..logits.len() {
        if logits[i] > logits[winner] {
            winner = i
        }
    }
    winner.try_into().map_err(|_| "vocabulary overflow")
}

/// Point-couple a deterministic sibling list in plan order. Each rejection
/// removes its point mass. One uniform selects consecutive intervals for
/// these points, then a second independent draw samples the remainder.
pub fn siblings(p: &[f64], tokens: &[usize], u: f64, v: f64) -> Result<Decision> {
    distribution(p)?;
    uniform(u)?;
    uniform(v)?;
    let mut residual = p.to_vec();
    let mut cumulative = 0.;
    let mut accepted = None;
    for (i, &token) in tokens.iter().enumerate() {
        if token >= p.len() || tokens[..i].contains(&token) {
            return Err("bad sibling");
        }
        cumulative += p[token];
        if accepted.is_none() && u < cumulative {
            accepted = Some(token)
        }
        residual[token] = 0.;
    }
    if let Some(token) = accepted {
        return Ok(Decision {
            token,
            accepted: true,
        });
    }
    if residual.iter().all(|&x| x == 0.) {
        // Rounding at the final CDF boundary cannot create residual mass.
        let token = *tokens
            .iter()
            .rev()
            .find(|&&t| p[t] > 0.)
            .ok_or("empty distribution")?;
        return Ok(Decision {
            token,
            accepted: true,
        });
    }
    Ok(Decision {
        token: sample(&residual, v)?,
        accepted: false,
    })
}
