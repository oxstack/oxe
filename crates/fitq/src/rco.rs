// SPDX-License-Identifier: MIT
//! Multiple-choice knapsack over measured per-tensor distortion. Each
//! frontier retains only strict improvements at increasing payload sizes.
use crate::{check, code::CodeId, invalid, Result};
use std::collections::BTreeMap;
#[derive(Clone, Copy)]
pub enum Budget {
    Bpw(f64),
    Gib(f64),
    JointBpw(f64, f64),
    JointGib(f64, f64),
}
type Choice = Option<CodeId>;
type Ladder = Vec<(usize, f64, Choice)>;
#[derive(Default)]
pub(crate) struct Plan {
    pub measuring: bool,
    pub selected: BTreeMap<String, Choice>,
    weights: usize,
    ladders: Vec<(usize, String, i32, Ladder)>,
}
impl Plan {
    pub fn add(
        &mut self,
        name: &str,
        layer: i32,
        k: usize,
        count: usize,
        ladder: Ladder,
    ) -> Result<()> {
        self.weights = self.weights.checked_add(count).ok_or_else(invalid)?;
        check(self.ladders.len() < 262144)?;
        self.ladders.push((k, name.into(), layer, ladder));
        Ok(())
    }
    pub fn solve(&mut self, budget: Budget) -> Result<()> {
        let draft_weight = match budget {
            Budget::JointBpw(_, w) | Budget::JointGib(_, w) => {
                check(w.is_finite() && w > 0. && w <= 1000.)?;
                check(self.ladders.iter().any(|l| l.1.starts_with("drafter.")))?;
                w
            }
            _ => 1.,
        };
        let bytes = match budget {
            Budget::Bpw(x) | Budget::JointBpw(x, _) => x * self.weights as f64 / 8.,
            Budget::Gib(x) | Budget::JointGib(x, _) => x * 1073741824.,
        };
        check(bytes.is_finite() && bytes >= 1. && bytes < usize::MAX as f64)?;
        let limit = bytes.floor() as usize;
        self.ladders.sort_by_key(|x| x.0);
        let last: [i32; 2] = std::array::from_fn(|i| {
            self.ladders
                .iter()
                .filter(|x| usize::from(x.1.starts_with("drafter.")) == i)
                .map(|x| x.2)
                .max()
                .unwrap_or(-1)
        });
        let mut minimum = 0usize;
        let mut prev = None;
        let mut remaining = 0usize;
        for (k, _, _, ladder) in &self.ladders {
            let cheapest = ladder.iter().min_by_key(|v| v.0).ok_or_else(invalid)?;
            minimum = minimum.checked_add(cheapest.0).ok_or_else(invalid)?;
            remaining = remaining.checked_add(cheapest.0).ok_or_else(invalid)?;
            if cheapest.2.is_some() && prev != Some(*k) {
                minimum = minimum.checked_add(k / 8).ok_or_else(invalid)?;
                prev = Some(*k);
            }
        }
        if minimum > limit {
            return Err(std::io::Error::other(format!(
                "RCO requires at least {minimum} payload bytes (budget {limit})"
            )));
        }
        // Group by input width so one extra bit tracks shared sign storage.
        let mut paths = Vec::new();
        let mut frontier = vec![(0usize, false, 0., 0usize)];
        for (i, (k, name, layer, ladder)) in self.ladders.iter().enumerate() {
            remaining -= ladder.iter().map(|v| v.0).min().ok_or_else(invalid)?;
            let draft = name.starts_with("drafter.");
            let last = last[usize::from(draft)];
            let shared = self.ladders.get(i + 1).is_some_and(|next| next.0 == *k);
            let factor = if [
                "attn",
                "attention",
                "shared",
                "shexp",
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
            ]
            .iter()
            .any(|s| name.contains(s))
            {
                4.
            } else {
                1.
            } * if *layer >= 0 && (*layer < 2 || *layer >= last - 1) {
                2.
            } else {
                1.
            };
            let factor = factor * if draft { draft_weight } else { 1. };
            let mut next = Vec::new();
            for &(used, paid, loss, parent) in &frontier {
                for &(size, err, code) in ladder {
                    let extra = if !paid && code.is_some() { k / 8 } else { 0 };
                    let Some(total) = used
                        .checked_add(size)
                        .and_then(|x| x.checked_add(extra))
                        .filter(|v| *v <= limit - remaining)
                    else {
                        continue;
                    };
                    next.push((
                        shared && (paid || code.is_some()),
                        total,
                        loss + err * factor,
                        parent,
                        code,
                    ));
                }
            }
            next.sort_unstable_by(|a, b| (a.0, a.1).cmp(&(b.0, b.1)).then(a.2.total_cmp(&b.2)));
            let mut best = [f64::INFINITY; 2];
            frontier.clear();
            for (paid, size, loss, parent, code) in next {
                if loss < best[paid as usize] {
                    best[paid as usize] = loss;
                    if paths.len() >= 4_000_000 || frontier.len() >= 131072 {
                        return Err(std::io::Error::other("RCO frontier memory limit"));
                    }
                    paths.push((parent, code));
                    frontier.push((size, paid, loss, paths.len()));
                }
            }
        }
        let mut node = frontier.last().ok_or_else(invalid)?.3;
        for (_, name, _, _) in self.ladders.drain(..).rev() {
            let (parent, code) = paths[node - 1];
            check(self.selected.insert(name, code).is_none())?;
            node = parent;
        }
        self.measuring = false;
        Ok(())
    }
}
#[test]
fn rco_protect_attention() {
    let mut p = Plan::default();
    for name in ["expert", "attn"] {
        p.add(
            name,
            3,
            128,
            2048,
            vec![(1000, 0., None), (500, 1., Some(CodeId::Fq3p5))],
        )
        .unwrap();
    }
    assert!(p.solve(Budget::Bpw(1.)).is_err());
    p.solve(Budget::Gib(1516. / 1073741824.)).unwrap();
    assert_eq!(p.selected["attn"], None);
    assert_eq!(p.selected["expert"], Some(CodeId::Fq3p5));
}

#[test]
fn rco_joint_draft_acceptance() {
    let mut plan = Plan::default();
    for name in ["target.expert", "drafter.expert"] {
        plan.add(
            name,
            0,
            128,
            2048,
            vec![(1000, 0., None), (500, 1., Some(CodeId::Fq3p5))],
        )
        .unwrap();
    }
    plan.solve(Budget::JointGib(1516. / 1073741824., 2.))
        .unwrap();
    assert_eq!(plan.selected["drafter.expert"], None);
    assert_eq!(plan.selected["target.expert"], Some(CodeId::Fq3p5));
}
