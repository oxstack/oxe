//! Offline forest planning. Node indices are stable across pruning. The
//! target root is implicit and always produces one verified token.
pub mod replay;
pub mod verify;
use std::collections::BTreeSet;
pub type Result<T> = std::result::Result<T, &'static str>;
#[derive(Clone, Debug)]
pub struct Branch {
    pub parent: Option<usize>,
    pub token: u32,
    /// Unconditional probability that verification reaches and accepts this edge.
    pub mass: f64,
    /// Distinct expert IDs per target layer, empty for dense layers.
    pub routes: Vec<Vec<u16>>,
}
#[derive(Clone, Debug)]
pub struct Forest {
    pub root: Vec<Vec<u16>>,
    pub nodes: Vec<Branch>,
}
#[derive(Clone, Debug)]
pub struct Curve {
    /// Microseconds for widths 1..=65, excluding the costs below.
    pub width: [f64; 65],
    pub expert: f64,
    pub fork: f64,
    pub kv: f64,
}
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub active: Vec<usize>,
    pub unique: Vec<usize>,
    pub forks: usize,
    pub commits: f64,
    pub micros: f64,
    /// Minimum unconditional mass needed at each admission, in admission order.
    pub thresholds: Vec<f64>,
    completed: usize,
    sunk: f64,
}
impl Plan {
    pub fn rate(&self) -> f64 {
        self.commits / self.micros
    }
}
fn valid_cost(x: f64) -> bool {
    x.is_finite() && x >= 0.
}
impl Forest {
    fn validate(&self, c: &Curve) -> Result<()> {
        if self.root.iter().any(|ids| ids.len() > 256)
            || self.root.is_empty()
            || self.root.len() > 256
            || self.nodes.len() > 1024
        {
            return Err("forest bounds");
        }
        if c.width[0] <= 0.
            || c.width.windows(2).any(|p| p[0] > p[1])
            || c.width
                .iter()
                .copied()
                .chain([c.expert, c.fork, c.kv])
                .any(|x| !valid_cost(x) || x > 1e12)
        {
            return Err("invalid latency curve");
        }
        let mut sums = vec![0.; self.nodes.len() + 1];
        let mut seen = BTreeSet::new();
        for (i, b) in self.nodes.iter().enumerate() {
            if b.parent.is_some_and(|p| p >= i)
                || !seen.insert((b.parent, b.token))
                || b.routes.len() != self.root.len()
                || b.routes.iter().any(|ids| ids.len() > 256)
                || !valid_cost(b.mass)
            {
                return Err("invalid edge");
            }
            let p = b.parent.map_or(0, |j| j + 1);
            sums[p] += b.mass;
            if sums[p] > b.parent.map_or(1., |j| self.nodes[j].mass) + 1e-12 {
                return Err("inconsistent reach probabilities");
            }
        }
        Ok(())
    }
    pub fn plan(&self, c: &Curve, limit: usize) -> Result<Plan> {
        self.validate(c)?;
        self.grow(c, limit, None, 0)
    }
    /// Reprice only unexecuted layers, retaining the sunk prefix cost. A
    /// discarded node cannot return, and no descendant survives its parent.
    pub fn prune(&self, c: &Curve, live: &Plan, layer: usize) -> Result<Plan> {
        self.validate(c)?;
        if layer < 6
            || layer >= self.root.len()
            || layer <= live.completed
            || live.unique.len() != self.root.len()
            || live.active.len() > 64
            || live.active.iter().any(|&i| i >= self.nodes.len())
            || !valid_cost(live.micros)
        {
            return Err("invalid checkpoint");
        }
        self.grow(c, live.active.len(), Some(live), layer)
    }
    fn grow(&self, c: &Curve, limit: usize, live: Option<&Plan>, layer: usize) -> Result<Plan> {
        if limit > 64 {
            return Err("width exceeds curve");
        }
        let remaining = (self.root.len() - layer) as f64 / self.root.len() as f64;
        let mut union: Vec<BTreeSet<u16>> = self
            .root
            .iter()
            .map(|r| r.iter().copied().collect())
            .collect();
        let mut children = vec![0usize; self.nodes.len() + 1];
        let mut selected = vec![false; self.nodes.len()];
        let mut plan = Plan {
            active: vec![],
            unique: vec![],
            forks: 0,
            commits: 1.,
            micros: 0.,
            thresholds: vec![],
            completed: layer,
            sunk: 0.,
        };
        let root_cost = c.width[0] + c.kv;
        plan.micros = remaining * root_cost
            + c.expert * union[layer..].iter().map(BTreeSet::len).sum::<usize>() as f64;
        if let Some(old) = live {
            // The earlier union cannot shrink when a later checkpoint
            // discards an edge. Only price the newly executed interval.
            let fraction = (layer - old.completed) as f64 / self.root.len() as f64;
            plan.sunk = old.sunk
                + fraction
                    * (c.width[old.active.len()]
                        + c.kv * (old.active.len() + 1) as f64
                        + c.fork * old.forks as f64)
                + c.expert
                    * old.unique[old.completed..layer]
                        .iter()
                        .map(|&n| n as f64)
                        .sum::<f64>();
            plan.micros += plan.sunk;
        }
        for width in 0..limit {
            let mut best = None;
            let mut gain = 0.;
            for (i, b) in self.nodes.iter().enumerate() {
                if selected[i]
                    || b.parent.is_some_and(|p| !selected[p])
                    || live.is_some_and(|l| !l.active.contains(&i))
                {
                    continue;
                }
                let parent = b.parent.map_or(0, |p| p + 1);
                let fork = usize::from(children[parent] > 0);
                let mut extra = 0;
                for (u, ids) in union[layer..].iter().zip(&b.routes[layer..]) {
                    for (j, id) in ids.iter().enumerate() {
                        if !u.contains(id) && !ids[..j].contains(id) {
                            extra += 1
                        }
                    }
                }
                let cost = remaining
                    * (c.width[width + 1] - c.width[width] + c.kv + c.fork * fork as f64)
                    + c.expert * extra as f64;
                let threshold = cost * plan.rate();
                if b.mass <= threshold {
                    continue;
                }
                let rate = if cost == 0. {
                    f64::INFINITY
                } else {
                    b.mass / cost
                };
                if rate > gain {
                    best = Some((i, parent, cost, fork, threshold));
                    gain = rate
                }
            }
            let Some((i, parent, cost, fork, threshold)) = best else {
                break;
            };
            let b = &self.nodes[i];
            for (u, ids) in union[layer..].iter_mut().zip(&b.routes[layer..]) {
                u.extend(ids)
            }
            children[parent] += 1;
            selected[i] = true;
            plan.active.push(i);
            plan.thresholds.push(threshold);
            plan.forks += fork;
            plan.commits += b.mass;
            plan.micros += cost;
        }
        plan.unique = union.iter().map(BTreeSet::len).collect();
        if let Some(old) = live {
            plan.unique[..layer].copy_from_slice(&old.unique[..layer])
        }
        Ok(plan)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HydraMode {
    #[default]
    Strict,
    Fast,
    Turbo,
}

impl Forest {
    /// Use calibrated unconditional survival probabilities. This changes planning
    /// only. Token locks and actual acceptance remain the verifier's responsibility.
    pub fn with_survival(&self, mode: HydraMode, mass: &[f64], layer: usize) -> Result<Self> {
        if self.nodes.len() > 1024 {
            return Err("forest bounds");
        }
        if mode == HydraMode::Strict {
            return Ok(self.clone());
        }
        if mass.len() != self.nodes.len() {
            return Err("mass shape");
        }
        let mut best = vec![0f64; mass.len() + 1];
        let mut sums = best.clone();
        for (i, b) in self.nodes.iter().enumerate() {
            if b.parent.is_some_and(|p| p >= i) || !valid_cost(mass[i]) {
                return Err("invalid edge");
            }
            let p = b.parent.map_or(0, |p| p + 1);
            sums[p] += mass[i];
            if sums[p] > b.parent.map_or(1., |p| mass[p]) + 1e-12 {
                return Err("inconsistent reach probabilities");
            }
            best[p] = best[p].max(mass[i]);
        }
        let mut f = self.clone();
        for (i, b) in self.nodes.iter().enumerate() {
            let cut = mode == HydraMode::Turbo
                && layer == 6
                && mass[i] < 0.08 * best[b.parent.map_or(0, |p| p + 1)];
            f.nodes[i].mass = if cut || b.parent.is_some_and(|p| f.nodes[p].mass == 0.) {
                0.
            } else {
                mass[i]
            };
        }
        Ok(f)
    }
}

#[test]
fn turbo_cut_and_full_width() {
    let f = Forest {
        root: vec![vec![]; 8],
        nodes: (0..64)
            .map(|i| Branch {
                parent: None,
                token: i,
                mass: 1. / 64.,
                routes: vec![vec![]; 8],
            })
            .collect(),
    };
    let c = Curve {
        width: [1.; 65],
        expert: 0.,
        kv: 0.,
        fork: 0.,
    };
    let p = f.plan(&c, 64).unwrap();
    assert_eq!(p.active.len(), 64);
    let mut m = [0.001; 64];
    m[0] = 0.9;
    assert_eq!(
        f.with_survival(HydraMode::Strict, &m, 6)
            .unwrap()
            .plan(&c, 64)
            .unwrap(),
        p
    );
    for (mode, n) in [(HydraMode::Fast, 64), (HydraMode::Turbo, 1)] {
        assert_eq!(
            f.with_survival(mode, &m, 6)
                .unwrap()
                .prune(&c, &p, 6)
                .unwrap()
                .active
                .len(),
            n
        );
    }
}

/// Online latency regression per layer. A single observed width cannot
/// distinguish fixed cost from marginal cost.
#[derive(Default, Clone, Copy, Debug)]
pub struct LayerCost {
    n: u64,
    width: f64,
    us: f64,
    variance: f64,
    covariance: f64,
}
impl LayerCost {
    pub fn observe(&mut self, width: usize, elapsed: std::time::Duration) {
        let x = width as f64;
        let y = elapsed.as_secs_f64() * 1e6;
        self.n += 1;
        let dx = x - self.width;
        self.width += dx / self.n as f64;
        self.us += (y - self.us) / self.n as f64;
        self.variance += dx * (x - self.width);
        self.covariance += dx * (y - self.us);
    }
    pub fn marginal_us(&self) -> Option<f64> {
        (self.variance > 0.).then(|| (self.covariance / self.variance).max(0.))
    }
    pub fn samples(&self) -> u64 {
        self.n
    }
}
#[test]
fn marginal_excludes_fixed_cost() {
    let mut c = LayerCost::default();
    for width in [1, 1, 4, 2] {
        c.observe(
            width,
            std::time::Duration::from_micros(12 + 5 * width as u64),
        );
    }
    assert!((c.marginal_us().unwrap() - 5.).abs() < 1e-9)
}

/// Request-local exact copy evidence. Each eight consecutive verified
/// draft tokens earns one wider window. A rejected candidate loses both.
#[derive(Default, Clone, Copy, Debug)]
pub struct CopyRamp(u8);
impl CopyRamp {
    pub fn width(self) -> usize {
        16usize << (self.0 / 8)
    }
    pub fn observe(&mut self, proposed: usize, accepted: usize) {
        self.0 = if proposed != 0 && proposed == accepted {
            self.0.saturating_add(accepted.min(8) as u8).min(16)
        } else {
            0
        };
    }
}
#[test]
fn turbo_copy_streak() {
    let mut r = CopyRamp::default();
    for (n, a, w) in [
        (7, 7, 16),
        (1, 1, 32),
        (31, 31, 64),
        (63, 62, 16),
        (15, 15, 32),
        (16, 0, 16),
    ] {
        r.observe(n, a);
        assert_eq!(r.width(), w);
    }
}
