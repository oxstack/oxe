//! Approximate handoff only. Never publish the resulting KV to strict caches.
use oxe_core::Mode;
use std::{ops::Range, time::Duration};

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
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RopeKind {
    /// Unscaled RoPE with position-independent frequencies.
    Fixed {
        base: f64,
    },
    Unsupported,
}
#[derive(Clone, Copy)]
pub struct Model<'a> {
    pub weight_hash: [u8; 32],
    pub tokenizer_hash: [u8; 32],
    pub rope: RopeKind,
    pub head_dim: u32,
    pub kv_heads: u32,
    /// Physical KV encoding and layout identity.
    pub kv_format: &'a str,
    /// Storage per token for keys and values across all layers, including padding.
    pub kv_bytes_per_token: u64,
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
    /// Exclusive receiver position limit.
    pub max_position: u32,
    /// Receiver headroom reserved for relocated KV and recompute workspace.
    pub available_bytes: u64,
    /// Receiver workspace estimate in addition to relocated KV storage.
    pub recompute_scratch_bytes: u64,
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
    ContextLimit,
    InsufficientMemory,
}
#[derive(Debug)]
#[non_exhaustive]
pub struct AttunePlan {
    /// Contiguous relocation for all cached keys, including replacements.
    pub source: Range<u32>,
    pub destination: Range<u32>,
    /// Receiver positions in descending probe mass, earliest wins ties.
    pub recompute: Vec<u32>,
}
impl AttunePlan {
    /// Sum post-softmax attention to reused tokens across receiver probe
    /// queries and heads. Each row is one (query, head) slice over the same
    /// source span. Scratch is caller-budgeted and unspecified on Err.
    pub fn from_probes(
        r: Request<'_>,
        rows: &[&[f32]],
        scratch: &mut [f32],
    ) -> Result<Self, Refusal> {
        let (source, destination, count) = Self::check(&r, scratch.len())?;
        if rows.is_empty() {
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
        Self::rank(scratch, source, destination, count)
    }

    /// Each entry is the receiver's aggregate probe attention mass on one
    /// reused token, in source order. Limit scratch to 1M indices.
    pub fn build(r: Request<'_>, mass: &[f32]) -> Result<Self, Refusal> {
        let (source, destination, count) = Self::check(&r, mass.len())?;
        Self::rank(mass, source, destination, count)
    }

    fn check(r: &Request<'_>, len: usize) -> Result<(Range<u32>, Range<u32>, usize), Refusal> {
        if !r.allow_approx || r.mode != Mode::Fast {
            return Err(Refusal::Disabled);
        }
        let (a, b) = (r.sender, r.receiver);
        if a.weight_hash == [0; 32]
            || a.weight_hash != b.weight_hash
            || a.tokenizer_hash == [0; 32]
            || a.tokenizer_hash != b.tokenizer_hash
            || !matches!(a.rope, RopeKind::Fixed { base } if base.is_finite() && base > 0.)
            || a.rope != b.rope
            || a.head_dim == 0
            || a.head_dim != b.head_dim
            || a.kv_heads == 0
            || a.kv_heads != b.kv_heads
            || a.kv_format.trim().is_empty()
            || a.kv_format != b.kv_format
            || a.kv_bytes_per_token == 0
            || a.kv_bytes_per_token != b.kv_bytes_per_token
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
        let pct = r.percent.unwrap_or(10);
        if !(1..=100).contains(&pct) || !(1..=1 << 20).contains(&len) {
            return Err(Refusal::InvalidProbe);
        }
        let n = u32::try_from(len).map_err(|_| Refusal::InvalidProbe)?;
        let range = |start: u32| {
            start
                .checked_add(n)
                .map(|end| start..end)
                .ok_or(Refusal::PositionOverflow)
        };
        let source = range(r.source_start)?;
        let destination = range(r.receiver_start)?;
        if destination.end > r.max_position {
            return Err(Refusal::ContextLimit);
        }
        let required = b
            .kv_bytes_per_token
            .checked_mul(u64::from(n))
            .and_then(|kv| kv.checked_add(r.recompute_scratch_bytes))
            .ok_or(Refusal::InsufficientMemory)?;
        if required > r.available_bytes {
            return Err(Refusal::InsufficientMemory);
        }
        Ok((source, destination, (len * usize::from(pct)).div_ceil(100)))
    }

    fn rank(
        mass: &[f32],
        source: Range<u32>,
        destination: Range<u32>,
        count: usize,
    ) -> Result<Self, Refusal> {
        if mass.iter().any(|v| !v.is_finite() || *v < 0.) || !mass.iter().any(|&v| v > 0.) {
            return Err(Refusal::InvalidProbe);
        }
        let mut order: Vec<_> = (0..source.end - source.start).collect();
        let score = |i: u32| {
            let v = mass[i as usize];
            if v == 0. {
                0.
            } else {
                v
            }
        };
        let compare = |&i: &u32, &j: &u32| score(j).total_cmp(&score(i)).then(i.cmp(&j));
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
    /// Returns None for a non-finite frequency or rotation angle.
    pub fn relocate_pair(&self, pair: [f32; 2], frequency: f64) -> Option<[f32; 2]> {
        if !frequency.is_finite() {
            return None;
        }
        let delta = f64::from(self.destination.start) - f64::from(self.source.start);
        if delta == 0. {
            return Some(pair);
        }
        let angle = delta * frequency;
        if !angle.is_finite() {
            return None;
        }
        let (sin, cos) = angle.sin_cos();
        let [x, y] = pair.map(f64::from);
        Some([(x * cos - y * sin) as f32, (x * sin + y * cos) as f32])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn request() -> Request<'static> {
        let model = Model {
            weight_hash: [1; 32],
            tokenizer_hash: [2; 32],
            rope: RopeKind::Fixed { base: 10_000. },
            head_dim: 64,
            kv_heads: 2,
            kv_format: "f16",
            kv_bytes_per_token: 1024,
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
            max_position: 1024,
            available_bytes: 32 * 1024,
            recompute_scratch_bytes: 4096,
            percent: None,
        }
    }
    #[test]
    fn gates() {
        let r = request();
        let check = |r: Request<'_>, e| assert_eq!(AttunePlan::build(r, &[1.]).unwrap_err(), e);
        for mode in [Mode::Strict, Mode::Turbo] {
            check(Request { mode, ..r }, Refusal::Disabled);
        }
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
            Model {
                rope: RopeKind::Fixed { base: 5000. },
                ..r.receiver
            },
            Model {
                head_dim: 128,
                ..r.receiver
            },
            Model {
                kv_heads: 4,
                ..r.receiver
            },
            Model {
                tokenizer_hash: [3; 32],
                ..r.receiver
            },
        ] {
            check(Request { receiver, ..r }, Refusal::Incompatible);
        }
        for rope in [
            RopeKind::Unsupported,
            RopeKind::Fixed {
                base: f64::INFINITY,
            },
        ] {
            let model = Model { rope, ..r.receiver };
            check(
                Request {
                    sender: model,
                    receiver: model,
                    ..r
                },
                Refusal::Incompatible,
            );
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
    fn context_and_memory_admission() {
        let mut r = request();
        r.max_position = r.receiver_start + 2;
        r.available_bytes = 2 * r.receiver.kv_bytes_per_token + r.recompute_scratch_bytes;
        let mass = [1., 0.];
        assert_eq!(
            AttunePlan::build(r, &mass).unwrap().destination.end,
            r.max_position
        );
        assert_eq!(
            AttunePlan::build(
                Request {
                    max_position: r.max_position - 1,
                    ..r
                },
                &mass
            )
            .unwrap_err(),
            Refusal::ContextLimit
        );
        assert_eq!(
            AttunePlan::from_probes(
                Request {
                    available_bytes: r.available_bytes - 1,
                    ..r
                },
                &[&mass],
                &mut [0.; 2]
            )
            .unwrap_err(),
            Refusal::InsufficientMemory
        );
        for (kv_bytes_per_token, recompute_scratch_bytes) in [(u64::MAX, 0), (1, u64::MAX)] {
            let model = Model {
                kv_bytes_per_token,
                ..r.receiver
            };
            assert_eq!(
                AttunePlan::build(
                    Request {
                        sender: model,
                        receiver: model,
                        available_bytes: u64::MAX,
                        recompute_scratch_bytes,
                        ..r
                    },
                    &mass
                )
                .unwrap_err(),
                Refusal::InsufficientMemory
            );
        }
    }
    #[test]
    fn aggregate_receiver_probes() {
        let rows: &[&[f32]] = &[&[0.5, 0.4, 0.1], &[0.0, 0.4, 0.6]];
        let plan = AttunePlan::from_probes(request(), rows, &mut [0.; 3]).unwrap();
        assert_eq!(plan.recompute, [10]);
    }

    #[test]
    fn invalid_probes() {
        let mut scratch = [0.; 2];
        for rows in [&[][..], &[&[1.][..]][..], &[&[0., 0.][..]][..]] {
            assert_eq!(
                AttunePlan::from_probes(request(), rows, &mut scratch).unwrap_err(),
                Refusal::InvalidProbe
            );
        }
        for value in [f32::NAN, f32::INFINITY, -0.1, 1.1] {
            assert_eq!(
                AttunePlan::from_probes(request(), &[&[1., value]], &mut scratch).unwrap_err(),
                Refusal::InvalidProbe
            );
        }
    }

    #[test]
    fn signed_zero_ties_use_earliest_index() {
        let r = Request {
            percent: Some(50),
            ..request()
        };
        let p = AttunePlan::build(r, &[1., -0., 0., 0.]).unwrap();
        assert_eq!(p.recompute, [9, 10]);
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
        let [x, y] = p
            .relocate_pair([1., 0.], std::f64::consts::FRAC_PI_2)
            .unwrap();
        assert!(x.abs() < 1e-6 && y == -1.);
        for frequency in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            assert_eq!(p.relocate_pair([1., 0.], frequency), None);
        }
    }

    #[test]
    fn relocation_at_same_position_is_identity() {
        let mut r = request();
        r.receiver_start = r.source_start;
        let p = AttunePlan::build(r, &[1.]).unwrap();
        let pair = [-0.0f32, 1.25];
        assert_eq!(
            p.relocate_pair(pair, 0.7).unwrap().map(f32::to_bits),
            pair.map(f32::to_bits)
        );
    }
}
