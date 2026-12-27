// SPDX-License-Identifier: MIT
//! Multiple-choice knapsack over measured per-tensor distortion. Each
//! frontier retains only strict improvements at increasing payload sizes.
use crate::{check, code::CodeId, invalid, Result};
use std::collections::BTreeMap;
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Budget {
    /// Exact whole-payload cap, with signed output rotations and no raw promotions.
    Mixed(f64),
    /// Same policy for routed experts only. Fixed weights are reported separately.
    Resident(f64),
    Bpw(f64),
    Gib(f64),
    JointBpw(f64, f64),
    JointGib(f64, f64),
}
impl Budget {
    pub fn mixed(self) -> bool {
        matches!(self, Self::Mixed(_) | Self::Resident(_))
    }
    pub(crate) fn routed_only(self) -> bool {
        matches!(self, Self::Resident(_))
    }
    /// The high-quality resident presets have a hard Fq3p5 floor.
    pub(crate) fn resident_codes(self) -> Option<&'static [CodeId]> {
        match self {
            Self::Resident(3.5) => Some(&CodeId::PACK[..2]),
            Self::Resident(3.75) => Some(&CodeId::PACK),
            _ => None,
        }
    }
    pub(crate) fn limit(self, weights: usize) -> Result<usize> {
        match self {
            Self::Mixed(x) | Self::Resident(x) => mixed_bytes(weights, x),
            Self::Bpw(x) | Self::JointBpw(x, _) => {
                if (3.0..=4.5).contains(&x) {
                    return mixed_bytes(weights, x);
                }
                floor_bytes(x * weights as f64 / 8.)
            }
            Self::Gib(x) | Self::JointGib(x, _) => floor_bytes(x * 1073741824.),
        }
    }
}

fn floor_bytes(bytes: f64) -> Result<usize> {
    check(bytes.is_finite() && bytes >= 1. && bytes < usize::MAX as f64)?;
    Ok(bytes.floor() as usize)
}

/// Floor the decimal rate once, without passing the weight count through
/// f64. In [3, 4.5] the shortest round-trip decimal has at most 17 digits,
/// so its product with a 64-bit count fits u128.
pub fn mixed_bytes(weights: usize, bpw: f64) -> Result<usize> {
    if !(3.0..=4.5).contains(&bpw) {
        return Err(std::io::Error::other("target bpw must be 3.0..4.5"));
    }
    let decimal = bpw.to_string();
    let digits = decimal.split_once('.').map_or(0, |(_, f)| f.len());
    let numerator = decimal
        .replace('.', "")
        .parse::<u128>()
        .map_err(|_| invalid())?;
    let scale = 10u128.pow(digits as u32);
    let limit = (weights as u128 * numerator) / (8 * scale);
    check(limit > 0)?;
    usize::try_from(limit).map_err(|_| invalid())
}

/// KL(original || reconstructed) for a rotated one-hot projection.
/// Work in log space so even a very small reconstructed probability is finite.
pub fn divergence<const N: usize>(original: [f64; N], reconstructed: [f64; N]) -> f64 {
    let log_probs = |mut v: [f64; N]| {
        let max = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        for x in &mut v {
            *x -= max;
        }
        let z = v.iter().map(|x| x.exp()).sum::<f64>().ln();
        v.map(|x| x - z)
    };
    log_probs(original)
        .into_iter()
        .zip(log_probs(reconstructed))
        .map(|(a, b)| a.exp() * (a - b))
        .sum::<f64>()
        .max(0.)
}

/// Convert KL to the same sum scale as reconstruction error. Near uniform
/// logits KL is approximately half the mean centred squared error. The
/// second term also charges common shifts that softmax cannot see.
pub fn distortion(kl_sum: f64, squared_error: f64, classes: usize) -> f64 {
    classes as f64 * kl_sum + 0.5 * squared_error
}

type Choice = Option<CodeId>;
type Ladder = Vec<(usize, f64, Choice)>;
#[derive(Default)]
pub(crate) struct Plan {
    pub measuring: bool,
    pub selected: BTreeMap<String, Choice>,
    weights: usize,
    pub budget: Option<Budget>,
    byte_limit: usize,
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
                && !ladder.is_empty()
                && count > 0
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
        let limit = budget.limit(self.weights)?;
        self.budget = Some(budget);
        // The resident preset uses layer-local tables for native Qwen4.
        let group = |name: &str, layer| sign_layer(budget, name, layer);
        self.ladders.sort_by_key(|x| (x.0, group(&x.1, x.2)));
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
        for (k, name, layer, ladder) in &self.ladders {
            let key = (*k, group(name, *layer));
            let cheapest = ladder.iter().min_by_key(|v| v.0).ok_or_else(invalid)?;
            minimum = minimum.checked_add(cheapest.0).ok_or_else(invalid)?;
            remaining = remaining.checked_add(cheapest.0).ok_or_else(invalid)?;
            if cheapest.2.is_some() && prev != Some(key) {
                minimum = minimum.checked_add(k / 8).ok_or_else(invalid)?;
                prev = Some(key);
            }
        }
        // The 3.5 preset is a nominal stream rate. Even all-Fq3p5 needs
        // extra bytes for row scales and signs. Narrow test matrices may
        // also hit this floor at 3.75. Never grant slack for promotions
        // beyond the requested payload rate. Explicit targets stay strict.
        let limit = if let Some(codes) = budget.resident_codes() {
            check(self.ladders.iter().all(|(_, _, _, ladder)| {
                ladder
                    .iter()
                    .all(|(_, _, code)| code.is_some_and(|id| codes.contains(&id)))
                    && ladder.iter().any(|v| v.2 == Some(CodeId::Fq3p5))
            }))?;
            limit.max(minimum)
        } else {
            limit
        };
        self.byte_limit = limit;
        if minimum > limit {
            return Err(std::io::Error::other(format!(
                "RCO requires at least {minimum} payload bytes (budget {limit})"
            )));
        }
        // Thousands of independently routed matrices can exhaust the
        // exact frontier. Bound memory to one pending upgrade per tensor.
        if self.ladders.len() > 1024 {
            return self.upgrade(limit - minimum, last, draft_weight);
        }
        // Group by input width so one extra bit tracks shared sign storage.
        let mut paths = Vec::new();
        let mut frontier = vec![(0usize, false, 0., 0usize)];
        for (i, (k, name, layer, ladder)) in self.ladders.iter().enumerate() {
            remaining -= ladder.iter().map(|v| v.0).min().ok_or_else(invalid)?;
            let shared = self
                .ladders
                .get(i + 1)
                .is_some_and(|next| next.0 == *k && group(&next.1, next.2) == group(name, *layer));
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
                    let candidate = loss + err * factor;
                    check(candidate.is_finite())?;
                    next.push((
                        shared && (paid || code.is_some()),
                        total,
                        candidate,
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

    // Recount the emitted parts before signing. Signs belong to the
    // budget if any selected tensor references them, exactly once.
    pub fn summarize(&self, root: &mut serde_json::Value) -> Result<()> {
        use crate::validate::{num, obj, shape, string};
        use serde_json::json;
        use std::collections::BTreeSet;
        let Some(budget) = self.budget else {
            return Ok(());
        };
        let records = &root["tensors"];
        let audit = &root["meta"]["rco"]["tensors"];
        let mut signs = BTreeSet::new();
        for (name, &code) in &self.selected {
            let record = &records[name];
            if let Some(id) = code {
                check(record["code"] == id.name())?;
                signs.insert(string(&record["sign_in"])?);
            } else {
                check(record["kind"] == "exact")?;
            }
        }
        let mut used = 0usize;
        let mut total = 0usize;
        let mut weights = 0usize;
        let mut charged = 0usize;
        let mut probes = 0usize;
        let (mut kl, mut power, mut error, mut loss) = (0., 0., 0., 0.);
        for (name, r) in obj(records)? {
            let row = &audit[name];
            let bytes = num(&row["bytes"])?;
            total = total.checked_add(bytes).ok_or_else(invalid)?;
            let count = if r["kind"] == "signs" {
                0
            } else {
                shape(&r["shape"])?
                    .into_iter()
                    .try_fold(1usize, usize::checked_mul)
                    .ok_or_else(invalid)?
            };
            weights = weights.checked_add(count).ok_or_else(invalid)?;
            if r["kind"] == "packed" {
                probes = probes.checked_add(count / 16).ok_or_else(invalid)?;
                kl += row["kl_sum"].as_f64().ok_or_else(invalid)?;
                power += row["signal"].as_f64().ok_or_else(invalid)?;
                error += row["squared_error"].as_f64().ok_or_else(invalid)?;
                loss += row["distortion"].as_f64().ok_or_else(invalid)?;
            }
            if self.selected.contains_key(name) || signs.contains(name.as_str()) {
                used = used.checked_add(bytes).ok_or_else(invalid)?;
                charged = charged.checked_add(count).ok_or_else(invalid)?;
            }
        }
        check(
            used <= self.byte_limit
                && charged == self.weights
                && charged > 0
                && (budget.routed_only() || used == total)
                && [kl, power, error, loss].iter().all(|x: &f64| x.is_finite()),
        )?;
        let meta = &mut root["meta"]["rco"];
        meta["scope"] = json!(if budget.routed_only() {
            "routed"
        } else {
            "all"
        });
        match budget {
            Budget::Gib(x) | Budget::JointGib(x, _) => meta["target_gib"] = json!(x),
            Budget::Bpw(x) | Budget::JointBpw(x, _) | Budget::Mixed(x) | Budget::Resident(x) => {
                meta["target_bpw"] = json!(x)
            }
        }
        if let Budget::JointGib(_, w) | Budget::JointBpw(_, w) = budget {
            meta["draft_weight"] = json!(w);
        }
        if budget.resident_codes().is_some() {
            let target = budget.limit(charged)?;
            meta["nominal_bytes"] = json!(target);
            meta["floor_overhead_bytes"] = json!(self.byte_limit - target);
        }
        meta["limit_bytes"] = json!(self.byte_limit);
        meta["budgeted_bytes"] = json!(used);
        meta["budgeted_weights"] = json!(charged);
        meta["budgeted_bpw"] = json!(8. * used as f64 / charged as f64);
        meta["fixed_bytes"] = json!(total - used);
        meta["payload_bytes"] = json!(total);
        meta["weights"] = json!(weights);
        meta["weighted_bpw"] = json!(8. * total as f64 / weights as f64);
        meta["packed_quality"] = json!({
            "probes":probes,"kl_sum":kl,"signal":power,"squared_error":error,"distortion":loss,
            "sqnr_db":10. * (power.max(1e-200) / error.max(1e-200)).log10()
        });
        eprintln!(
            "RCO {} {used}/{} bytes, {:.6} bpw, {total} payload bytes",
            meta["scope"],
            self.byte_limit,
            8. * used as f64 / charged as f64
        );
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
    let edge = layer >= 0 && (layer < 2 || layer >= last[usize::from(draft)].saturating_sub(1));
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
    check(
        n > 0
            && k > 0
            && n.is_multiple_of(if output_rotation { 128 } else { 16 })
            && k.is_multiple_of(128)
            && n.checked_mul(k).is_some(),
    )?;
    let streams = (n / 16)
        .checked_mul(k / 16)
        .and_then(|tiles| tiles.checked_mul(id.spec().tile_bytes));
    n.checked_mul(4)
        .and_then(|b| b.checked_add(if output_rotation { n / 8 } else { 0 }))
        .and_then(|b| b.checked_add(streams?))
        .ok_or_else(invalid)
}

pub(crate) fn routed(name: &str) -> bool {
    !name.starts_with("mtp.")
        && !protected(name)
        && (name.contains("expert") || name.contains("_exps."))
}

fn sign_layer(budget: Budget, name: &str, layer: i32) -> Option<i32> {
    (budget.routed_only() && name.starts_with("model.language_model.layers.")).then_some(layer)
}

fn protected(name: &str) -> bool {
    let name = name.to_ascii_lowercase();
    [
        "attn",
        "attention",
        "shared",
        "shexp",
        "router",
        "lm_head",
        "output.weight",
        "readout",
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

#[test]
fn mixed_overflow_and_full_routed_bank() {
    for bad in [f64::NAN, f64::INFINITY, -1., 2.999, 4.5001] {
        assert!(mixed_bytes(usize::MAX, bad).is_err());
    }
    assert_eq!(
        mixed_bytes(usize::MAX, 3.5).unwrap(),
        (usize::MAX as u128 * 7 / 16) as usize
    );
    assert_eq!(mixed_bytes(80_000, 3.4999).unwrap(), 34_999);
    assert!(packed_bytes(usize::MAX - 127, 128, CodeId::Fq6, true).is_err());
    let mut p = Plan::default();
    p.add(
        "a",
        0,
        128,
        usize::MAX,
        vec![(usize::MAX, 1., Some(CodeId::Fq3))],
    )
    .unwrap();
    assert!(p.add("b", 0, 128, 1, vec![(1, 0., None)]).is_err());
    assert!(p.solve(Budget::Mixed(3.5)).is_err());
    for bpw in [3., 3.5, 3.75] {
        let budget = Budget::Resident(bpw);
        let mut p = Plan::default();
        for i in 0..30720 {
            let layer = i / 768;
            let name = format!("model.language_model.layers.{layer}.mlp.experts.{i}");
            let (n, k) = if i % 3 == 0 { (2048, 512) } else { (512, 2048) };
            let ladder = budget
                .resident_codes()
                .unwrap_or_else(|| codes(&name))
                .iter()
                .map(|&code| {
                    let bytes = packed_bytes(n, k, code, true).unwrap();
                    (bytes, (i % 7 + 1) as f64 / bytes as f64, Some(code))
                })
                .collect();
            p.add(&name, layer, k, n * k, ladder).unwrap();
        }
        p.solve(budget).unwrap();
        let mut bytes = 40 * (512 + 2048) / 8;
        for (name, code) in &p.selected {
            let i = name.rsplit('.').next().unwrap().parse::<usize>().unwrap();
            let (n, k) = if i % 3 == 0 { (2048, 512) } else { (512, 2048) };
            bytes += packed_bytes(n, k, code.unwrap(), true).unwrap();
        }
        assert_eq!(p.weights, 32_212_254_720);
        let cap = match bpw {
            3. => 12_079_595_520,
            3.5 => 14_092_861_440 + 10240 * (512 + 512 + 2048) * 33 / 8 + 40 * 320,
            3.75 => 15_099_494_400,
            _ => unreachable!(),
        };
        if bpw >= 3.5 {
            assert!(p
                .selected
                .values()
                .all(|v| matches!(v, Some(CodeId::Fq3p5 | CodeId::Fq4 | CodeId::Fq6))));
            if bpw == 3.75 {
                assert!(p.selected.values().any(|v| *v == Some(CodeId::Fq4)));
            }
        }
        assert_eq!(p.byte_limit, cap);
        assert!(bytes <= cap && cap - bytes < 65536);
    }
}
