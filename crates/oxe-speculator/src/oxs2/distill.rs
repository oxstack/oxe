//! High bit of vocabulary selects a sparse multi-horizon token head.
//! The fixed trunk is identical to the legacy model. No router labels are implied.
use super::*;
pub fn project(x: &[f32]) -> [i8; WIDTH] {
    let mut row = [0f32; WIDTH];
    for (i, &v) in x.iter().enumerate() {
        row[i % WIDTH] += v
    }
    let peak = row.iter().fold(f32::MIN_POSITIVE, |s, v| s.max(v.abs()));
    row.map(|v| (v / peak * 127.).round() as i8)
}
pub struct Trace {
    pub taps: Taps,
    pub logits: Vec<f32>,
    pub start: bool,
}
pub(super) fn compact(b: &[u8]) -> bool {
    b[39] & 128 != 0
}
fn id(b: &[u8]) -> usize {
    u32::from_le_bytes(b[..4].try_into().unwrap()) as usize
}
pub(super) fn layout(b: &[u8], v: usize) -> Result<(usize, usize)> {
    let meta = b.get(HEAD..HEAD + 8).ok_or("short head")?;
    let (k, n) = (id(meta), id(&meta[4..]));
    if v > 1_048_576
        || !(1..=4).contains(&k)
        || !(1..=7168.min(v)).contains(&n)
        || b.len() != HEAD + 8 + n * (4 + k * WIDTH)
    {
        return Err("invalid sparse head");
    }
    let mut last = None;
    for row in b[HEAD + 8..][..4 * n].as_chunks::<4>().0 {
        let i = id(row);
        if i >= v || last.is_some_and(|a| a >= i) {
            return Err("invalid token map");
        }
        last = Some(i)
    }
    Ok((k, n))
}
impl Model<'_> {
    pub fn vocab_size(&self) -> usize {
        self.vocab
    }
    pub fn is_distilled(&self) -> bool {
        compact(self.bytes)
    }
    pub fn horizons(&self, taps: &Taps) -> Result<Vec<u32>> {
        if !self.is_distilled() {
            return Err("legacy head");
        }
        let (k, n) = layout(self.bytes, self.vocab)?;
        let x = self.features(taps);
        let (map, weights) = self.bytes[HEAD + 8..].split_at(n * 4);
        Ok(weights
            .chunks_exact(n * WIDTH)
            .take(k)
            .map(|head| {
                let mut best = f32::NEG_INFINITY;
                let mut winner = 0;
                for (i, row) in head.as_chunks::<WIDTH>().0.iter().enumerate() {
                    let s = dot(row, &x);
                    if s > best {
                        best = s;
                        winner = id(&map[i * 4..])
                    }
                }
                winner as u32
            })
            .collect())
    }
}
fn probabilities(mut a: Vec<f32>) -> Vec<f32> {
    let m = a.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    for x in &mut a {
        *x = (*x - m).exp()
    }
    let z = a.iter().sum::<f32>();
    for x in &mut a {
        *x /= z
    }
    a
}
/// Conditional KL on the teacher's highest-mass vocabulary subset.
pub fn distill(target: [u8; 32], traces: &[Trace], k: usize) -> Result<Vec<u8>> {
    let v = traces.first().ok_or("no traces")?.logits.len();
    if !(1..=4).contains(&k) || !(1..=1_048_576).contains(&v) || traces.len() > 8192 {
        return Err("training budget");
    }
    let mut mass = vec![0f32; v];
    for t in traces {
        if t.logits.len() != v || !t.logits.iter().all(|x| x.is_finite()) {
            return Err("invalid teacher");
        }
        for (a, p) in mass.iter_mut().zip(probabilities(t.logits.clone())) {
            *a += p
        }
    }
    let n = v.min(7168);
    let mut ids: Vec<_> = (0..v).collect();
    ids.select_nth_unstable_by(n - 1, |&a, &b| mass[b].total_cmp(&mass[a]).then(a.cmp(&b)));
    ids.truncate(n);
    ids.sort_unstable();
    let mut b = initialize(target, 1)?;
    b.truncate(HEAD);
    b[36..40].copy_from_slice(&(v as u32 | 1 << 31).to_le_bytes());
    for i in [k, n].iter().chain(&ids) {
        b.extend_from_slice(&(*i as u32).to_le_bytes())
    }
    let offset = b.len();
    b.resize(offset + k * n * WIDTH, 0);
    let model = Model::load(&b, &target)?;
    let features: Vec<_> = traces.iter().map(|t| model.features(&t.taps)).collect();
    for h in 0..k {
        let head = &mut b[offset + h * n * WIDTH..][..n * WIDTH];
        let mut master = vec![0f32; head.len()];
        for epoch in 0..=4 {
            let (mut loss, mut one, mut five, mut count) = (0f64, 0, 0, 0);
            for (i, t) in traces.iter().enumerate().skip(h) {
                if traces[i - h..=i].iter().skip(1).any(|r| r.start) {
                    continue;
                }
                let x = &features[i - h];
                let p = probabilities(ids.iter().map(|&j| t.logits[j]).collect());
                let q = probabilities(
                    head.as_chunks::<WIDTH>()
                        .0
                        .iter()
                        .map(|r| dot(r, x))
                        .collect(),
                );
                let winner = t
                    .logits
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .unwrap()
                    .0;
                if let Ok(j) = ids.binary_search(&winner) {
                    let rank = q
                        .iter()
                        .enumerate()
                        .filter(|&(a, &s)| s > q[j] || (s == q[j] && a < j))
                        .count();
                    one += usize::from(rank == 0);
                    five += usize::from(rank < 5);
                }
                count += 1;
                let rate = 256. / (1. + x.iter().map(|z| z * z).sum::<f32>());
                for (j, (&a, &c)) in p.iter().zip(&q).enumerate() {
                    if a > 0. {
                        loss += f64::from(a) * (f64::from(a).ln() - f64::from(c.max(1e-38)).ln())
                    }
                    if epoch == 4 {
                        continue;
                    }
                    // Diffuse rounding residuals so small coherent gradients survive INT8.
                    let mut carry = 0.;
                    for (l, &z) in x.iter().enumerate() {
                        let ix = j * WIDTH + l;
                        master[ix] = (master[ix] + rate * (a - c) * z).clamp(-127., 127.);
                        let q = (master[ix] + carry).round().clamp(-127., 127.);
                        carry = (master[ix] + carry - q).clamp(-0.5, 0.5);
                        head[ix] = q as i8 as u8;
                    }
                }
            }
            if count == 0 {
                return Err("prompt shorter than horizon");
            }
            eprintln!(
                "K={} epoch={epoch} KL={:.6} top1={one}/{count} top5={five}/{count}",
                h + 1,
                loss / count as f64
            );
        }
    }
    Ok(b)
}
#[test]
fn horizons_fit() {
    let rows: Vec<_> = (0..8)
        .map(|i| Trace {
            taps: [[[32; WIDTH]; 2]; 4],
            logits: (0..16).map(|j| if j == 9 { 5. } else { 0. }).collect(),
            start: i == 0,
        })
        .collect();
    let bytes = distill([7; 32], &rows, 4).unwrap();
    assert_eq!(
        Model::load(&bytes, &[7; 32])
            .unwrap()
            .horizons(&rows[0].taps)
            .unwrap(),
        [9; 4]
    );
    assert!(Model::load(&bytes[..bytes.len() - 1], &[7; 32]).is_err());
    assert!(Model::load(&bytes, &[8; 32]).is_err());
}
