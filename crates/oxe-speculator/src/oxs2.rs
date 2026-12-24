//! OXS2 advisory draft head. Input rows are projected INT8 L8 and L10
//! features, oldest first, with zeros for missing history at the prompt start.
use super::{EXPERTS, TOP};
pub const WIDTH: usize = 256;
pub const LIMIT: usize = 24 << 20;
pub type Taps = [[[i8; WIDTH]; 2]; 4];
const HEADER: usize = 40;
const CONV: usize = 8 * WIDTH;
const HEAD: usize = HEADER + CONV + 2 * 3 * WIDTH * WIDTH;
type Result<T> = std::result::Result<T, &'static str>;

/// Immutable backing storage and validated header for a long-lived decoder.
pub struct OwnedModel {
    bytes: Vec<u8>,
    vocab: usize,
}
impl OwnedModel {
    pub fn load(bytes: Vec<u8>, target: &[u8; 32]) -> Result<Self> {
        let vocab = Model::load(&bytes, target)?.vocab;
        Ok(Self { bytes, vocab })
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    pub fn is_compact(&self) -> bool {
        compact(&self.bytes)
    }
    pub fn view(&self) -> Model<'_> {
        Model {
            bytes: &self.bytes,
            vocab: self.vocab,
        }
    }
}
#[test]
fn owned_view_reuses_weights() {
    let bytes = initialize([0; 32], 64).unwrap();
    let ptr = bytes.as_ptr();
    let m = OwnedModel::load(bytes, &[0; 32]).unwrap();
    assert_eq!(m.vocab(), 64);
    assert_eq!(m.view().bytes.as_ptr(), ptr);
    assert!(m.view().predict(&[[[0; WIDTH]; 2]; 4], &[0]).is_ok());
}

pub struct Model<'a> {
    bytes: &'a [u8],
    vocab: usize,
}
#[derive(Debug, PartialEq)]
pub struct Forecast {
    pub token: u32,
    pub experts: [[u16; TOP]; 2],
}

fn size(vocab: usize) -> Result<usize> {
    if !(1..=(LIMIT - HEAD) / WIDTH - 2 * EXPERTS).contains(&vocab) {
        return Err("OXS2 vocabulary outside budget");
    }
    Ok(HEAD + (vocab + 2 * EXPERTS) * WIDTH)
}
/// Identity projections and a recency-weighted depthwise convolution for
/// offline head fitting. The loader accepts trained dense projections too.
pub fn initialize(target: [u8; 32], vocab: usize) -> Result<Vec<u8>> {
    let mut b = vec![0; size(vocab)?];
    b[..4].copy_from_slice(b"OXS2");
    b[4..36].copy_from_slice(&target);
    b[36..40].copy_from_slice(&(vocab as u32).to_le_bytes());
    for (i, row) in b[HEADER..HEADER + CONV]
        .as_chunks_mut::<WIDTH>()
        .0
        .iter_mut()
        .enumerate()
    {
        row.fill(1 << (i / 2))
    }
    for (i, row) in b[HEADER + CONV..HEAD]
        .as_chunks_mut::<WIDTH>()
        .0
        .iter_mut()
        .enumerate()
    {
        row[i % WIDTH] = 64
    }
    Ok(b)
}
fn dot(w: &[u8], x: &[f32; WIDTH]) -> f32 {
    w.iter()
        .zip(x)
        .map(|(&a, &b)| a as i8 as f32 * b)
        .sum::<f32>()
        / 64.
}
impl<'a> Model<'a> {
    pub fn load(bytes: &'a [u8], target: &[u8; 32]) -> Result<Self> {
        if bytes.len() < HEADER || &bytes[..4] != b"OXS2" || &bytes[4..36] != target {
            return Err("OXS2 identity");
        }
        let vocab = u32::from_le_bytes(bytes[36..40].try_into().unwrap()) as usize & 0x7fffffff;
        if compact(bytes) {
            layout(bytes, vocab)?;
        } else if bytes.len() != size(vocab)? {
            return Err("OXS2 size");
        }
        Ok(Self { bytes, vocab })
    }
    fn features(&self, taps: &Taps) -> [f32; WIDTH] {
        let mut x = [0.; WIDTH];
        for (w, t) in self.bytes[HEADER..HEADER + CONV]
            .as_chunks::<WIDTH>()
            .0
            .iter()
            .zip(taps.iter().flatten())
        {
            for ((v, &a), &b) in x.iter_mut().zip(w).zip(t) {
                *v += a as i8 as f32 * b as f32 / 1024.
            }
        }
        for layer in self.bytes[HEADER + CONV..HEAD]
            .as_chunks::<{ 3 * WIDTH * WIDTH }>()
            .0
        {
            let mut rows = layer.as_chunks::<WIDTH>().0.iter();
            let gate: [f32; WIDTH] = std::array::from_fn(|_| dot(rows.next().unwrap(), &x));
            let h: [f32; WIDTH] = std::array::from_fn(|i| {
                gate[i] / (1. + (-gate[i]).exp()) * dot(rows.next().unwrap(), &x)
            });
            for (v, w) in x.iter_mut().zip(rows) {
                *v = (*v + dot(w, &h)).clamp(-8., 8.)
            }
        }
        x
    }
    /// Head rows are dense local IDs. Callers can supply a different shortlist
    /// on each request. Repeated IDs do not change the winner.
    pub fn predict(&self, taps: &Taps, hot: &[u32]) -> Result<Forecast> {
        if hot.is_empty() || hot.len() > 4096 || hot.iter().any(|&id| id as usize >= self.vocab) {
            return Err("OXS2 shortlist");
        }
        if compact(self.bytes) {
            return Ok(Forecast {
                token: self.horizons(taps)?[0],
                experts: [[0; TOP]; 2],
            });
        }
        let x = self.features(taps);
        let score = |id: usize| dot(&self.bytes[HEAD + id * WIDTH..][..WIDTH], &x);
        let mut token = hot[0];
        let mut best = f32::NEG_INFINITY;
        for &id in hot {
            let s = score(id as usize);
            if s > best {
                best = s;
                token = id
            }
        }
        let experts = std::array::from_fn(|l| {
            let mut top = [(f32::NEG_INFINITY, 0u16); TOP];
            for e in 0..EXPERTS {
                let s = score(self.vocab + l * EXPERTS + e);
                if let Some(i) = top.iter().position(|&(v, _)| s > v) {
                    top[i..].rotate_right(1);
                    top[i] = (s, e as u16);
                }
            }
            top.map(|(_, e)| e)
        });
        Ok(Forecast { token, experts })
    }
}

/// Online prototype fitting from a teacher's next token and two route sets.
pub fn fit(bytes: &mut [u8], target: &[u8; 32], taps: &Taps, label: &Forecast) -> Result<()> {
    let model = Model::load(bytes, target)?;
    if compact(bytes) {
        return Err("use KL trainer");
    }
    let vocab = model.vocab;
    if label.token as usize >= vocab
        || label
            .experts
            .iter()
            .flatten()
            .any(|&e| e as usize >= EXPERTS)
    {
        return Err("OXS2 teacher ID");
    }
    let x = model.features(taps);
    let mut update = |id: usize| {
        for (v, &h) in bytes[HEAD + id * WIDTH..][..WIDTH].iter_mut().zip(&x) {
            *v = (*v as i8).saturating_add((h * 8.).round() as i8) as u8
        }
    };
    update(label.token as usize);
    for (l, ids) in label.experts.iter().enumerate() {
        for &e in ids {
            update(vocab + l * EXPERTS + e as usize)
        }
    }
    Ok(())
}

#[test]
fn distill_and_predict() {
    let taps = [[[32; WIDTH]; 2]; 4];
    let mut b = initialize([1; 32], 1024).unwrap();
    let label = Forecast {
        token: 9,
        experts: [[1, 3, 5, 7], [2, 4, 6, 8]],
    };
    fit(&mut b, &[1; 32], &taps, &label).unwrap();
    assert!(Model::load(&b, &[0; 32]).is_err());
    assert!(Model::load(&b[1..], &[1; 32]).is_err());
    assert!(initialize([1; 32], usize::MAX).is_err());
    let m = Model::load(&b, &[1; 32]).unwrap();
    let t = std::time::Instant::now();
    let hot: Vec<_> = (0..1024).collect();
    for _ in 0..8 {
        assert_eq!(m.predict(&taps, &hot).unwrap(), label)
    }
    eprintln!("OXS2 1024 rows + two routers, {:?}/call", t.elapsed() / 8);
    assert_eq!(m.predict(&taps, &[4]).unwrap().token, 4);
    assert!(m.predict(&taps, &[1024]).is_err());
}

/// A caller-owned prompt keeps a four-token causal window. Rebuild it from
/// the committed prefix on rollback. Speculative lanes never enter this ring.
pub struct Prompt<'a> {
    model: Model<'a>,
    taps: Taps,
    shortlist: Vec<u32>,
    cursor: usize,
}
impl<'a> Model<'a> {
    /// Copy into a preplaced arena when the platform provides one.
    pub fn place<'b>(&self, arena: &'b mut [u8]) -> Result<Model<'b>> {
        let dst = arena
            .get_mut(..self.bytes.len())
            .ok_or("short OXS2 arena")?;
        dst.copy_from_slice(self.bytes);
        Ok(Model {
            bytes: dst,
            vocab: self.vocab,
        })
    }
    pub fn prompt(self, tokens: &[u32]) -> Prompt<'a> {
        let mut p = Prompt {
            model: self,
            taps: [[[0; WIDTH]; 2]; 4],
            shortlist: Vec::with_capacity(4096),
            cursor: 0,
        };
        p.reset(tokens);
        p
    }
}

impl Prompt<'_> {
    pub fn reset(&mut self, tokens: &[u32]) {
        self.taps.fill([[0; WIDTH]; 2]);
        self.shortlist.clear();
        // Reserve frequent base IDs and use recent prompt IDs for the rest.
        self.shortlist.extend(0..self.model.vocab.min(256) as u32);
        self.cursor = self.shortlist.len();
        let mut seen = vec![false; self.model.vocab];
        for &id in tokens.iter().rev().take(16384) {
            if id >= 256 && (id as usize) < seen.len() && !seen[id as usize] {
                seen[id as usize] = true;
                self.shortlist.push(id);
                if self.shortlist.len() == 4096 {
                    break;
                }
            }
        }
    }

    /// Both layer inputs use the same fixed-width projection as the teacher.
    pub fn commit(&mut self, id: u32, l8: [i8; WIDTH], l10: [i8; WIDTH]) {
        self.taps.rotate_left(1);
        self.taps[3] = [l8, l10];
        if (id as usize) < self.model.vocab && !self.shortlist.contains(&id) {
            if self.shortlist.len() < 4096 {
                self.shortlist.push(id)
            } else {
                self.shortlist[self.cursor] = id;
                self.cursor += 1;
                if self.cursor == 4096 {
                    self.cursor = 256
                }
            }
        }
    }
    /// Queue advisory prefetches only. The target router still chooses all
    /// executed experts and their weights.
    pub fn forecast(&self, mut prefetch: impl FnMut(usize, &[u16; TOP])) -> Result<u32> {
        if self.model.is_distilled() {
            return Ok(self.model.horizons(&self.taps)?[0]);
        }
        let y = self.model.predict(&self.taps, &self.shortlist)?;
        for (i, ids) in y.experts.iter().enumerate() {
            prefetch(i + 1, ids)
        }
        Ok(y.token)
    }
}

#[test]
fn prompt_rollback_isolation() {
    let mut bytes = initialize([3; 32], 5000).unwrap();
    let taps = [[[1; WIDTH]; 2]; 4];
    let y = Forecast {
        token: 4999,
        experts: [[1, 2, 3, 4]; 2],
    };
    fit(&mut bytes, &[3; 32], &[[[64; WIDTH]; 2]; 4], &y).unwrap();
    let mut arena = vec![0; bytes.len()];
    let mut p = Model::load(&bytes, &[3; 32])
        .unwrap()
        .place(&mut arena)
        .unwrap()
        .prompt(&[4999]);
    for pair in taps {
        p.commit(7, pair[0], pair[1])
    }
    let mut called = 0;
    assert_eq!(
        p.forecast(|offset, ids| {
            called += 1;
            assert_eq!(offset, called);
            assert_eq!(ids, &[1, 2, 3, 4])
        })
        .unwrap(),
        4999
    );
    assert_eq!(called, 2);
    p.reset(&[3, 5]);
    assert_eq!(p.forecast(|_, _| {}).unwrap(), 0);
    assert!(!p.shortlist.contains(&4999));
}

mod distill;
use distill::{compact, layout};
pub use distill::{distill, project, Trace};
