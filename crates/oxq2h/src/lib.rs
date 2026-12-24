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
#[repr(u8)]
pub enum Profile {
    Titan32,
    Titan48,
    Cpm15,
    Cpm25,
    Cpm31,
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
const PROFILES: [Profile; 5] = [
    Profile::Titan32,
    Profile::Titan48,
    Profile::Cpm15,
    Profile::Cpm25,
    Profile::Cpm31,
];
fn high(profile: Profile, live: usize) -> usize {
    match profile {
        Profile::Titan32 => (live * 14 + 50) / 100,
        Profile::Titan48 => (live * 36 + 50) / 100,
        Profile::Cpm15 => 80.min(live),
        Profile::Cpm25 => 128.min(live),
        Profile::Cpm31 => 160.min(live),
    }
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
        out.push(profile as u8);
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
    q_input: Vec<kernel::Q8>,
    q_hidden: Vec<kernel::Q8>,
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
            || bytes[7] as usize >= PROFILES.len()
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
        let profile = PROFILES[bytes[7] as usize];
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
        PROFILES[self.bytes[7] as usize]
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
    /// Reference path with FP32 activations for comparison with ordered Metal.
    pub fn forward_fp32(&self, input: &[f32]) -> Result<Vec<f32>> {
        let mut work = Workspace::default();
        self.forward_impl(input, &mut work, None, false)?;
        Ok(work.result)
    }
    /// Like `forward`, borrowing the output until the next workspace use.
    pub fn forward_with<'w>(&self, input: &[f32], work: &'w mut Workspace) -> Result<&'w [f32]> {
        self.forward_impl(input, work, kernel::sdot(), false)
    }
    /// MiniCPM5 only. Require the native panel for VQ, including partial down groups.
    pub fn forward_panel<'w>(&self, input: &[f32], work: &'w mut Workspace) -> Result<&'w [f32]> {
        let dot = kernel::panel().ok_or("native dotprod panel unavailable")?;
        self.forward_impl(input, work, Some(dot), true)
    }
    fn forward_impl<'w>(
        &self,
        input: &[f32],
        work: &'w mut Workspace,
        panel_dot: Option<kernel::PanelDot>,
        panel: bool,
    ) -> Result<&'w [f32]> {
        if input.is_empty() || !input.len().is_multiple_of(self.k) || input.len() / self.k > 8 {
            return Err("expected M x K with M=1..8");
        }
        let m = input.len() / self.k;
        let Workspace {
            result,
            q_input,
            q_hidden,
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
        let vq = panel_dot.filter(|_| self.coding == Coding::Vq && self.live > self.hi);
        if vq.is_some() {
            if panel {
                kernel::quantize_panel(rotated, q_input, m)
            } else {
                kernel::quantize(rotated, q_input);
            }
        }
        self.visit(|data, width, rows, q4, kind| {
            let down = matches!(kind, Projection::Down);
            let vq = vq.filter(|_| !q4);
            let x = if down {
                rotate(hidden, projected);
                if vq.is_some() {
                    if panel {
                        kernel::quantize_panel(projected, q_hidden, m)
                    } else {
                        kernel::quantize(projected, q_hidden);
                    }
                }
                &*projected
            } else {
                &*rotated
            };
            if !down {
                hidden.resize(m * rows, 0.);
            }
            for (i, r) in data.chunks_exact(stride(width, q4)).enumerate() {
                // The weight scale is shared by the whole row and factors
                // out of the block sum for both dot kernels.
                let dots = if let Some(dot) = vq {
                    dot(&r[4..], if down { q_hidden } else { q_input }, m)
                } else {
                    kernel::dot(&r[4..], x, m, q4, self.coding)
                };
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

#[test]
fn vq_panels() {
    let mut seed = 17u32;
    let mut sample = || {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        (seed as i32 as f32) / (i32::MAX as f32)
    };
    let k = 128;
    let n = 96;
    let [up, gate, down] =
        std::array::from_fn(|_| (0..k * n).map(|_| sample() / 8.).collect::<Vec<_>>());
    let x: Vec<_> = (0..k * 8).map(|_| sample()).collect();
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let asm = kernel::sdot().is_some();
    eprintln!("SDOT enabled={asm}");
    for gate in [None, Some(gate.as_slice())] {
        let bytes = Weights {
            k,
            up: &up,
            gate,
            down: &down,
        }
        .pack_coded(
            Profile::Titan48,
            Rank::Product,
            [0; 32],
            Coding::Vq,
            |_, _, _, _| None,
        )
        .unwrap();
        let expert = Expert::open(&bytes, [0; 32]).unwrap();
        let mut dense = vec![];
        for row in x.chunks_exact(k) {
            let mut out = vec![0.; k];
            for i in 0..n {
                let u = dot(row, &up[i * k..][..k]);
                let h = if let Some(g) = gate {
                    let v = dot(row, &g[i * k..][..k]);
                    u * v / (1. + (-v).exp())
                } else {
                    u.max(0.).powi(2)
                };
                for (v, w) in out.iter_mut().zip(&down[i * k..][..k]) {
                    *v += h * w;
                }
            }
            dense.extend(out);
        }
        for m in 1..=8 {
            let input = &x[..m * k];
            let reference = expert
                .forward_impl(
                    input,
                    &mut Workspace::default(),
                    Some(kernel::vq_reference),
                    false,
                )
                .unwrap()
                .to_vec();
            let fp = expert.forward_fp32(input).unwrap();
            let actual = expert.forward(input).unwrap();
            assert!(actual
                .iter()
                .zip(if asm { &reference } else { &fp })
                .all(|(a, b)| a.to_bits() == b.to_bits()));
            let noise = |v: &[f32]| {
                v.iter()
                    .zip(&dense)
                    .map(|(a, b)| f64::from(a - b).powi(2))
                    .sum::<f64>()
            };
            let delta = 10. * (noise(&fp) / noise(&reference)).log10();
            eprintln!("SwiGLU={} M={m} delta={delta:.5} dB", gate.is_some());
            assert!(delta.abs() < 0.05);
        }
    }
}
pub fn native_panel_available() -> bool {
    kernel::panel().is_some()
}

#[test]
fn profile_tags_and_splits() {
    let data = vec![1.; 512 * 16];
    let w = Weights {
        k: 16,
        gate: Some(&data),
        up: &data,
        down: &data,
    };
    for (tag, (profile, hi)) in PROFILES
        .into_iter()
        .zip([72, 184, 80, 128, 160])
        .enumerate()
    {
        let bytes = w.pack(profile, Rank::Sum, [1; 32]).unwrap();
        assert_eq!(bytes[7], tag as u8);
        let e = Expert::open(&bytes, [1; 32]).unwrap();
        assert_eq!((e.profile(), e.hi), (profile, hi));
        if tag >= 2 {
            assert_eq!(
                stride(hi, true) + stride(512 - hi, false),
                8 + hi / 16 * 8 + (512 - hi) / 16 * 3
            );
        }
    }
}
mod quality;
pub use quality::{layer_kl, Quality};
