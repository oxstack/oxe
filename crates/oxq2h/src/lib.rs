//! Standalone, lossy expert codec for bias-free feed-forward layers.
mod codec;
mod kernel;
#[cfg(target_os = "macos")]
pub mod metal;
mod trellis;
pub use codec::Hessian;
use codec::{encode_row, Metric};
pub use trellis::{rotate, Coding};
pub type Result<T> = std::result::Result<T, &'static str>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Profile {
    Titan32,
    Titan48,
}
#[derive(Clone, Copy, Debug)]
pub enum Rank {
    Sum,
    Product,
}
#[derive(Clone, Copy, Debug)]
pub enum Projection {
    Gate,
    Up,
    Down,
}
/// All slices are neuron-major [N,K]. Transpose a conventional [K,N] down
/// projection before packing. Omit gate for squared ReLU.
pub struct Weights<'a> {
    pub k: usize,
    pub up: &'a [f32],
    pub gate: Option<&'a [f32]>,
    pub down: &'a [f32],
}
const HEADER: usize = 56;
const LIMIT: usize = 1 << 20;
fn shape(k: usize, n: usize) -> Result<()> {
    if !(1..=LIMIT).contains(&k)
        || !(1..=LIMIT).contains(&n)
        || k.checked_mul(n).is_none_or(|s| s > 1 << 28)
    {
        return Err("unsupported expert shape");
    }
    Ok(())
}
fn high(profile: Profile, live: usize) -> usize {
    (live
        * match profile {
            Profile::Titan32 => 14,
            Profile::Titan48 => 36,
        }
        + 50)
        / 100
}
fn stride(width: usize, q4: bool) -> usize {
    4 + width.div_ceil(16) * if q4 { 8 } else { 3 }
}
fn size(k: usize, live: usize, hi: usize, gate: bool) -> usize {
    let mut bytes = HEADER + 4;
    for (rows, q4) in [(hi, true), (live - hi, false)] {
        if rows > 0 {
            bytes += rows * stride(k, q4) * (1 + usize::from(gate)) + k * stride(rows, q4)
        }
    }
    bytes
}
impl Weights<'_> {
    /// Returns original indices in descending order, excluding exactly dead paths.
    pub fn rank(&self, rank: Rank) -> Result<Vec<usize>> {
        let k = self.k;
        if k == 0
            || !self.up.len().is_multiple_of(k)
            || self.down.len() != self.up.len()
            || self.gate.is_some_and(|g| g.len() != self.up.len())
        {
            return Err("matrix length mismatch");
        }
        let n = self.up.len() / k;
        shape(k, n)?;
        let mut scores = Vec::with_capacity(n);
        for i in 0..n {
            let energy = |x: &[f32]| {
                x[i * k..][..k]
                    .iter()
                    .map(|&v| f64::from(v).powi(2))
                    .sum::<f64>()
            };
            let u = energy(self.up);
            let d = energy(self.down);
            let g = self.gate.map_or(1., energy);
            if !(u * d * g).is_finite() {
                return Err("nonfinite weight");
            }
            if u * d * g == 0. {
                continue;
            }
            let score = match (self.gate, rank) {
                (None, _) => u * d,
                (_, Rank::Sum) => (u + g) * d,
                (_, Rank::Product) => u * g * d,
            };
            scores.push((score, i));
        }
        scores.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then(a.1.cmp(&b.1)));
        Ok(scores.into_iter().map(|p| p.1).collect())
    }
    pub fn pack(&self, profile: Profile, rank: Rank, fingerprint: [u8; 32]) -> Result<Vec<u8>> {
        self.pack_with(profile, rank, fingerprint, |_, _, _| None)
    }
    /// Supply a covariance per rotated input block. The second argument lists
    /// original neuron indices for this rate group, in packed order.
    pub fn pack_with(
        &self,
        profile: Profile,
        rank: Rank,
        fingerprint: [u8; 32],
        mut metric: impl FnMut(Projection, &[usize], usize) -> Option<Hessian>,
    ) -> Result<Vec<u8>> {
        self.pack_coded(
            profile,
            rank,
            fingerprint,
            Coding::Legacy,
            |kind, group, _, b| metric(kind, group, b),
        )
    }
    /// Select a record format. Supply block second moments in the basis
    /// returned by [rotate] for Vq and Trellis, or return None for identity.
    /// The callback receives projection, original neuron indices, hidden gains,
    /// and block number. Multiply hidden activations by the matching gains
    /// before rotating to calculate Down moments.
    pub fn pack_coded(
        &self,
        profile: Profile,
        rank: Rank,
        fingerprint: [u8; 32],
        coding: Coding,
        metric: impl FnMut(Projection, &[usize], &[f32], usize) -> Option<Hessian>,
    ) -> Result<Vec<u8>> {
        self.pack_impl(profile, rank, fingerprint, coding, metric, |_, _, _, _| {
            Ok(false)
        })
    }

    // A backend can emit an entire rate group and return true, or leave
    // it to the scalar encoder. Both use the same header, gains and CRC.
    fn pack_impl(
        &self,
        profile: Profile,
        rank: Rank,
        fingerprint: [u8; 32],
        coding: Coding,
        mut metric: impl FnMut(Projection, &[usize], &[f32], usize) -> Option<Hessian>,
        mut encode_group: impl FnMut(&[usize], &[f32], bool, &mut Vec<u8>) -> Result<bool>,
    ) -> Result<Vec<u8>> {
        let ids = self.rank(rank)?;
        let k = self.k;
        let hi = high(profile, ids.len());
        let mut out = Vec::with_capacity(size(k, ids.len(), hi, self.gate.is_some()));
        out.extend(match coding {
            Coding::Legacy => b"OXQ2H2",
            Coding::Vq => b"OXQ2HV",
            Coding::Trellis => b"OXQ2HT",
        });
        out.push(self.gate.is_some() as u8);
        out.push((profile == Profile::Titan48) as u8);
        for v in [k, self.up.len() / k, ids.len(), hi] {
            out.extend((v as u32).to_le_bytes())
        }
        out.extend(fingerprint);
        for (group, q4) in [(&ids[..hi], true), (&ids[hi..], false)] {
            if group.is_empty() {
                continue;
            }
            let gains = trellis::gains(self, group, coding);
            if encode_group(group, &gains, q4, &mut out)? {
                continue;
            }
            let mut metrics = |kind, width: usize| {
                (0..width.div_ceil(16))
                    .map(|b| Metric::new(metric(kind, group, &gains, b)))
                    .collect::<Result<Vec<_>>>()
            };
            for (kind, data) in [
                (Projection::Gate, self.gate),
                (Projection::Up, Some(self.up)),
            ] {
                if let Some(w) = data {
                    let h = metrics(kind, k)?;
                    for (&i, &gain) in group.iter().zip(&gains) {
                        let at = out.len();
                        encode_row(&w[i * k..][..k], &h, q4, coding, &mut out)?;
                        if coding != Coding::Legacy && matches!(kind, Projection::Up) {
                            balance_up(&mut out[at..], gain, self.gate.is_some())?;
                        }
                    }
                }
            }
            let h = metrics(Projection::Down, group.len())?;
            let mut row = vec![0.; group.len()];
            for j in 0..k {
                for ((a, &i), &gain) in row.iter_mut().zip(group).zip(&gains) {
                    *a = self.down[i * k + j] / gain
                }
                encode_row(&row, &h, q4, coding, &mut out)?;
            }
        }
        out.extend(crc32fast::hash(&out).to_le_bytes());
        Ok(out)
    }
}

/// Reusable activation buffers for one worker. Capacity grows only to the
/// largest panel and expert dimensions passed to `forward_with`.
#[derive(Default)]
pub struct Workspace {
    result: Vec<f32>,
    rotated: Vec<codec::Block>,
    projected: Vec<codec::Block>,
    hidden: Vec<f32>,
    temp: Vec<f32>,
}

/// Zero-copy validated view over a single expert record.
pub struct Expert<'a> {
    bytes: &'a [u8],
    k: usize,
    n: usize,
    live: usize,
    hi: usize,
    gate: bool,
    coding: Coding,
}
fn balance_up(row: &mut [u8], gain: f32, gated: bool) -> Result<()> {
    let s = scale(row) * if gated { gain } else { gain.sqrt() };
    if !s.is_finite() {
        return Err("invalid balanced scale");
    }
    row[..4].copy_from_slice(&s.to_le_bytes());
    Ok(())
}

fn scale(row: &[u8]) -> f32 {
    f32::from_le_bytes(row[..4].try_into().unwrap())
}
impl<'a> Expert<'a> {
    pub fn open(bytes: &'a [u8], fingerprint: [u8; 32]) -> Result<Self> {
        if bytes.len() < HEADER + 4
            || bytes[6] > 1
            || bytes[7] > 1
            || bytes[24..HEADER] != fingerprint
        {
            return Err("header or fingerprint mismatch");
        }
        let coding = match &bytes[..6] {
            b"OXQ2H2" => Coding::Legacy,
            b"OXQ2HV" => Coding::Vq,
            b"OXQ2HT" => Coding::Trellis,
            _ => return Err("unknown coding"),
        };
        let field = |i: usize| u32::from_le_bytes(bytes[i..i + 4].try_into().unwrap()) as usize;
        let (k, n, live, hi) = (field(8), field(12), field(16), field(20));
        shape(k, n)?;
        let gate = bytes[6] != 0;
        let profile = if bytes[7] == 0 {
            Profile::Titan32
        } else {
            Profile::Titan48
        };
        if live > n
            || hi != high(profile, live)
            || bytes.len() != size(k, live, hi, gate)
            || crc32fast::hash(&bytes[..bytes.len() - 4]) != field(bytes.len() - 4) as u32
        {
            return Err("invalid layout or checksum");
        }
        let e = Self {
            bytes,
            k,
            n,
            live,
            hi,
            gate,
            coding,
        };
        let mut valid = true;
        e.visit(|data, width, _, q4, _| {
            valid &= data
                .chunks_exact(stride(width, q4))
                .all(|r| scale(r).is_finite())
        });
        if !valid {
            return Err("invalid scale");
        }
        Ok(e)
    }
    pub fn shape(&self) -> (usize, usize) {
        (self.k, self.n)
    }
    pub fn is_swiglu(&self) -> bool {
        self.gate
    }
    pub fn coding(&self) -> Coding {
        self.coding
    }
    pub fn profile(&self) -> Profile {
        if self.bytes[7] == 0 {
            Profile::Titan32
        } else {
            Profile::Titan48
        }
    }
    pub fn live_neurons(&self) -> usize {
        self.live
    }
    fn visit(&self, mut f: impl FnMut(&[u8], usize, usize, bool, Projection)) {
        let mut data = &self.bytes[HEADER..];
        for (n, q4) in [(self.hi, true), (self.live - self.hi, false)] {
            if n == 0 {
                continue;
            }
            let mut take = |kind, width, rows| {
                let (matrix, rest) = data.split_at(stride(width, q4) * rows);
                data = rest;
                f(matrix, width, rows, q4, kind);
            };
            if self.gate {
                take(Projection::Gate, self.k, n)
            }
            take(Projection::Up, self.k, n);
            take(Projection::Down, n, self.k);
        }
    }
    /// Token-major inputs and outputs, one to eight tokens.
    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>> {
        let mut work = Workspace::default();
        self.forward_with(input, &mut work)?;
        Ok(work.result)
    }
    /// Like `forward`, borrowing the output until the next workspace use.
    pub fn forward_with<'w>(&self, input: &[f32], work: &'w mut Workspace) -> Result<&'w [f32]> {
        if input.is_empty() || !input.len().is_multiple_of(self.k) || input.len() / self.k > 8 {
            return Err("expected M x K with M=1..8");
        }
        let m = input.len() / self.k;
        let Workspace {
            result,
            rotated,
            projected,
            hidden,
            temp,
        } = work;
        result.clear();
        result.resize(input.len(), 0.);
        let mut rotate = |x: &[f32], out: &mut Vec<codec::Block>| {
            if self.coding == Coding::Legacy {
                kernel::rotate(x, m, out)
            } else {
                trellis::batch(x, m, out, temp)
            }
        };
        rotate(input, rotated);
        self.visit(|data, width, rows, q4, kind| {
            let down = matches!(kind, Projection::Down);
            let x = if down {
                rotate(hidden, projected);
                &*projected
            } else {
                &*rotated
            };
            if !down {
                hidden.resize(m * rows, 0.);
            }
            for (i, r) in data.chunks_exact(stride(width, q4)).enumerate() {
                let dots = kernel::dot(&r[4..], x, m, q4, self.coding);
                for (t, dot) in dots[..m].iter().enumerate() {
                    let j = t * rows + i;
                    let v = dot * scale(r);
                    match kind {
                        Projection::Gate => hidden[j] = v / (1. + (-v).exp()),
                        Projection::Up if self.gate => hidden[j] *= v,
                        Projection::Up => hidden[j] = v.max(0.).powi(2),
                        Projection::Down => result[j] += v,
                    }
                }
            }
        });
        Ok(result)
    }
}
