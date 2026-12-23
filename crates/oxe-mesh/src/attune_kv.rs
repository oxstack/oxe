//! Approximate handoff only. Never publish the resulting KV to strict caches.
use oxe_core::Mode;
use std::time::Duration;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Attention {
    Full,
    Hybrid,
    Recurrent,
    Gdn,
    Gdp,
    Mamba,
    SlidingWindow,
    Unknown,
}
#[derive(Clone, Copy)]
pub struct Model<'a> {
    pub weight_hash: [u8; 32],
    pub kv_format: &'a str,
    /// Complete per-layer declaration from the model metadata.
    pub layers: &'a [Attention],
}
#[derive(Clone, Copy)]
pub struct Measurements {
    pub transport: Duration,
    pub recompute: Duration,
    pub probe: Duration,
    pub full_prefill: Duration,
}
#[derive(Clone, Copy)]
pub struct Request<'a> {
    pub mode: Mode,
    pub allow_approx: bool,
    pub sender: Model<'a>,
    pub receiver: Model<'a>,
    pub measured: Option<Measurements>,
    pub source_start: u32,
    pub receiver_start: u32,
    pub percent: Option<u8>,
}
#[derive(Debug, PartialEq, Eq)]
pub enum Refusal {
    Disabled,
    Incompatible,
    Attention,
    Cost,
    InvalidProbe,
    PositionOverflow,
}
#[derive(Debug)]
#[non_exhaustive]
pub struct AttunePlan {
    /// Contiguous relocation for all cached keys, including replacements.
    pub source: std::ops::Range<u32>,
    pub destination: std::ops::Range<u32>,
    /// Receiver positions in descending probe mass, earliest wins ties.
    pub recompute: Vec<u32>,
}
impl AttunePlan {
    /// Sum post-softmax attention to reused tokens across receiver probe
    /// queries and heads. Each row covers the same source span. Scratch
    /// is caller-budgeted and reused across handoffs.
    pub fn from_probes(
        r: Request<'_>,
        rows: &[&[f32]],
        scratch: &mut [f32],
    ) -> Result<Self, Refusal> {
        Self::check(&r)?;
        if rows.is_empty() || !(1..=1 << 20).contains(&scratch.len()) {
            return Err(Refusal::InvalidProbe);
        }
        scratch.fill(0.);
        for row in rows {
            if row.len() != scratch.len() {
                return Err(Refusal::InvalidProbe);
            }
            for (sum, &v) in scratch.iter_mut().zip(*row) {
                if !(0.0..=1.0).contains(&v) {
                    return Err(Refusal::InvalidProbe);
                }
                *sum += v;
            }
        }
        Self::rank(r, scratch)
    }

    /// Each entry is the receiver's aggregate probe attention mass on one
    /// reused token, in source order. Limit scratch to 1M indices.
    pub fn build(r: Request<'_>, mass: &[f32]) -> Result<Self, Refusal> {
        Self::check(&r)?;
        Self::rank(r, mass)
    }

    fn check(r: &Request<'_>) -> Result<(), Refusal> {
        if !r.allow_approx || r.mode != Mode::Fast {
            return Err(Refusal::Disabled);
        }
        let (a, b) = (r.sender, r.receiver);
        if a.weight_hash == [0; 32]
            || a.weight_hash != b.weight_hash
            || a.kv_format.trim().is_empty()
            || a.kv_format != b.kv_format
        {
            return Err(Refusal::Incompatible);
        }
        if a.layers.is_empty()
            || a.layers != b.layers
            || a.layers.iter().any(|x| *x != Attention::Full)
        {
            return Err(Refusal::Attention);
        }
        let t = r.measured.ok_or(Refusal::Cost)?;
        let total = t
            .transport
            .checked_add(t.recompute)
            .and_then(|x| x.checked_add(t.probe))
            .ok_or(Refusal::Cost)?;
        if total >= t.full_prefill {
            return Err(Refusal::Cost);
        }
        Ok(())
    }

    fn rank(r: Request<'_>, mass: &[f32]) -> Result<Self, Refusal> {
        let pct = r.percent.unwrap_or(10);
        if !(1..=100).contains(&pct)
            || !(1..=1 << 20).contains(&mass.len())
            || mass.iter().any(|v| !v.is_finite() || *v < 0.)
            || !mass.iter().any(|&v| v > 0.)
        {
            return Err(Refusal::InvalidProbe);
        }
        let n = u32::try_from(mass.len()).map_err(|_| Refusal::InvalidProbe)?;
        let range = |start: u32| {
            start
                .checked_add(n)
                .map(|end| start..end)
                .ok_or(Refusal::PositionOverflow)
        };
        let source = range(r.source_start)?;
        let destination = range(r.receiver_start)?;
        let mut order: Vec<_> = (0..n).collect();
        let count = (mass.len() * usize::from(pct)).div_ceil(100);
        let compare = |&i: &u32, &j: &u32| {
            mass[j as usize]
                .total_cmp(&mass[i as usize])
                .then(i.cmp(&j))
        };
        if count < order.len() {
            order.select_nth_unstable_by(count, compare);
            order.truncate(count);
        }
        order.sort_unstable_by(compare);
        for i in &mut order {
            *i += destination.start;
        }
        Ok(Self {
            source,
            destination,
            recompute: order,
        })
    }
    /// For fixed-frequency RoPE, apply the relative rotation to one key
    /// pair. Supply its model-specific angular frequency in radians/token.
    pub fn relocate_pair(&self, [x, y]: [f32; 2], frequency: f64) -> [f32; 2] {
        let delta = f64::from(self.destination.start) - f64::from(self.source.start);
        let (sin, cos) = (delta * frequency).sin_cos();
        [
            x * cos as f32 - y * sin as f32,
            x * sin as f32 + y * cos as f32,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Request<'static> {
        let model = Model {
            weight_hash: [1; 32],
            kv_format: "f16",
            layers: &[Attention::Full; 2],
        };
        let ms = Duration::from_millis;
        Request {
            mode: Mode::Fast,
            allow_approx: true,
            sender: model,
            receiver: model,
            measured: Some(Measurements {
                transport: ms(1),
                probe: ms(2),
                recompute: ms(3),
                full_prefill: ms(7),
            }),
            source_start: 10,
            receiver_start: 9,
            percent: None,
        }
    }
    #[test]
    fn gates() {
        let r = request();
        let check = |r: Request<'_>, e| assert_eq!(AttunePlan::build(r, &[1.]).unwrap_err(), e);
        check(
            Request {
                mode: Mode::Strict,
                ..r
            },
            Refusal::Disabled,
        );
        check(
            Request {
                allow_approx: false,
                ..r
            },
            Refusal::Disabled,
        );
        for receiver in [
            Model {
                weight_hash: [2; 32],
                ..r.receiver
            },
            Model {
                kv_format: "q8",
                ..r.receiver
            },
        ] {
            check(Request { receiver, ..r }, Refusal::Incompatible);
        }
        for layer in [
            Attention::Hybrid,
            Attention::Gdn,
            Attention::Gdp,
            Attention::Mamba,
            Attention::Recurrent,
            Attention::SlidingWindow,
            Attention::Unknown,
        ] {
            let model = Model {
                layers: &[Attention::Full, layer],
                ..r.receiver
            };
            check(
                Request {
                    sender: model,
                    receiver: model,
                    ..r
                },
                Refusal::Attention,
            );
        }
        check(
            Request {
                measured: None,
                ..r
            },
            Refusal::Cost,
        );
        for ms in [5, 6] {
            check(
                Request {
                    measured: Some(Measurements {
                        full_prefill: Duration::from_millis(ms),
                        ..r.measured.unwrap()
                    }),
                    ..r
                },
                Refusal::Cost,
            );
        }
        check(
            Request {
                receiver_start: u32::MAX,
                ..r
            },
            Refusal::PositionOverflow,
        );
        assert!(AttunePlan::build(r, &[f32::NAN]).is_err());
    }
    #[test]
    fn aggregate_receiver_probes() {
        let rows: &[&[f32]] = &[&[0.5, 0.4, 0.1], &[0.0, 0.4, 0.6]];
        let plan = AttunePlan::from_probes(request(), rows, &mut [0.; 3]).unwrap();
        assert_eq!(plan.recompute, [10]);
        assert!(AttunePlan::from_probes(request(), rows, &mut [0.; 2]).is_err());
    }

    #[test]
    fn relocate() {
        let mut mass = [0.01; 20];
        mass[14] = 0.4;
        mass[3] = 0.2;
        let p = AttunePlan::build(request(), &mass).unwrap();
        assert_eq!(p.source, 10..30);
        assert_eq!(p.destination, 9..29);
        assert_eq!(p.recompute, [23, 12]);
        let [x, y] = p.relocate_pair([1., 0.], std::f64::consts::FRAC_PI_2);
        assert!(x.abs() < 1e-6 && y == -1.);
    }
}
