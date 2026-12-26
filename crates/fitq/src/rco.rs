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
        check(
            self.ladders.len() < 262144
                && ladder
                    .iter()
                    .all(|&(_, err, _)| err.is_finite() && err >= 0.),
        )?;
        self.weights = self.weights.checked_add(count).ok_or_else(invalid)?;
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
        // Thousands of independently routed matrices can exhaust the
        // exact frontier. Bound memory to one pending upgrade per tensor.
        if self.ladders.len() > 1024
            && self
                .ladders
                .iter()
                .any(|l| l.3.iter().any(|v| v.2 == Some(CodeId::Fq2)))
        {
            return self.upgrade(limit - minimum, last, draft_weight);
        }
        // Group by input width so one extra bit tracks shared sign storage.
        let mut paths = Vec::new();
        let mut frontier = vec![(0usize, false, 0., 0usize)];
        for (i, (k, name, layer, ladder)) in self.ladders.iter().enumerate() {
            remaining -= ladder.iter().map(|v| v.0).min().ok_or_else(invalid)?;
            let shared = self.ladders.get(i + 1).is_some_and(|next| next.0 == *k);
            let factor = sensitivity(name, *layer, last, draft_weight);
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

    fn upgrade(&mut self, mut slack: usize, last: [i32; 2], draft_weight: f64) -> Result<()> {
        use std::collections::BinaryHeap;
        let mut queue = BinaryHeap::new();
        let mut choices = Vec::with_capacity(self.ladders.len());
        // Start with the charged minimum, including signs. A promotion
        // to raw storage never refunds signs, which another tensor may use.
        let offer = |i: usize, current: usize, room: usize| {
            let (_, name, layer, ladder) = &self.ladders[i];
            let (size, loss, code) = ladder[current];
            let factor = sensitivity(name, *layer, last, draft_weight);
            ladder
                .iter()
                .enumerate()
                .filter_map(|(j, &(bytes, err, next))| {
                    let cost = bytes.checked_sub(size)?;
                    if cost > room || err >= loss || (code.is_none() && next.is_some()) {
                        return None;
                    }
                    let gain = (loss - err) * factor / cost.max(1) as f64;
                    // Positive IEEE values sort by unsigned representation.
                    (gain.is_finite() && gain > 0.).then_some((gain.to_bits(), i, j, cost))
                })
                .max()
        };
        for (i, (_, _, _, ladder)) in self.ladders.iter().enumerate() {
            let start = ladder
                .iter()
                .enumerate()
                .min_by_key(|(_, v)| v.0)
                .ok_or_else(invalid)?
                .0;
            choices.push(start);
            if let Some(item) = offer(i, start, slack) {
                queue.push(item);
            }
        }
        while let Some((_, i, j, cost)) = queue.pop() {
            if cost <= slack {
                slack -= cost;
                choices[i] = j;
            }
            if let Some(item) = offer(i, choices[i], slack) {
                queue.push(item);
            }
        }
        for ((_, name, _, ladder), j) in self.ladders.drain(..).zip(choices) {
            check(self.selected.insert(name, ladder[j].2).is_none())?;
        }
        self.measuring = false;
        Ok(())
    }
}

fn sensitivity(name: &str, layer: i32, last: [i32; 2], draft_weight: f64) -> f64 {
    let draft = name.starts_with("drafter.");
    let edge = layer >= 0 && (layer < 2 || layer >= last[usize::from(draft)] - 1);
    let mut factor = if protected(name) { 4. } else { 1. };
    if edge {
        factor *= 2.;
    }
    if draft {
        factor *= draft_weight;
    }
    factor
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

pub(crate) fn packed_bytes(n: usize, k: usize, id: CodeId, output_rotation: bool) -> Result<usize> {
    let streams = (n / 16)
        .checked_mul(k / 16)
        .and_then(|tiles| tiles.checked_mul(id.spec().tile_bytes));
    n.checked_mul(4)
        .and_then(|b| b.checked_add(if output_rotation { n / 8 } else { 0 }))
        .and_then(|b| b.checked_add(streams?))
        .ok_or_else(invalid)
}

fn protected(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    [
        "attn",
        "attention",
        "shared",
        "shexp",
        "router",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
    ]
    .iter()
    .any(|tag| name.contains(tag))
}

pub(crate) fn codes(name: &str) -> &'static [CodeId] {
    if protected(name) {
        &CodeId::RCO[4..]
    } else if name.contains("expert") || name.contains("_exps.") {
        &CodeId::RCO
    } else {
        &CodeId::PACK
    }
}

#[test]
fn rco_low_budget() {
    let k = 2048;
    let count = k * 16;
    let bytes = |id: CodeId| count / 256 * id.spec().tile_bytes + 16 * 4;
    for (target, n) in [
        (2.05, 256),
        (2.25, 256),
        (2.50, 256),
        (2.25, 30720),
        (2.50, 30720),
    ] {
        let mut plan = Plan::default();
        for i in 0..n {
            let name = match i {
                0 => "attn".into(),
                1 => "shared_expert".into(),
                _ => format!("layers.12.experts.{i}"),
            };
            let ladder = codes(&name)
                .iter()
                .map(|&id| (bytes(id), 1. / bytes(id) as f64, Some(id)))
                .collect();
            plan.add(&name, 12, k, count, ladder).unwrap();
        }
        plan.solve(Budget::Bpw(target)).unwrap();
        let used = k / 8
            + plan
                .selected
                .values()
                .map(|id| bytes(id.unwrap()))
                .sum::<usize>();
        let bpw = (used * 8) as f64 / plan.weights as f64;
        eprintln!("matrices={n} target={target} achieved={bpw}");
        assert!(bpw <= target && bpw > target - 0.002);
        for name in ["attn", "shared_expert"] {
            assert!(matches!(
                plan.selected[name],
                Some(CodeId::Fq4 | CodeId::Fq6)
            ));
        }
    }
}

#[test]
fn reject_bad_distortion_before_charging_weights() {
    let mut plan = Plan::default();
    for err in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -1.] {
        assert!(plan.add("x", 0, 128, 256, vec![(16, err, None)]).is_err());
    }
    assert_eq!(plan.weights, 0);
    assert!(protected("blk.3.Q_Proj"));
}
