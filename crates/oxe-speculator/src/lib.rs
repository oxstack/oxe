//! Standalone draft heads. Predictions are advisory and require target verification.
mod codec;
pub use codec::{bf16_pack, bf16_unpack};

use serde_json::{json, Value};

const WIDTH: usize = 32;
pub const ROW: usize = 34; // GGML Q8_0: little endian fp16 scale + 32 signed bytes
const HEADER: usize = 44;
pub const BUDGET: usize = 8 << 20;
pub const CANDIDATES: usize = 256;
pub const EXPERTS: usize = 128;
pub const TOP: usize = 4;
const MAX_LAYERS: usize = 64;
type Error = &'static str;

/// One contiguous borrowed checkpoint, suitable for a caller's preplaced
/// memory arena. No allocations, locks or accelerator calls during inference.
pub struct TinySpeculator<'a> {
    image: &'a [u8],
    vocab: usize,
    layers: usize,
    block: usize,
}

#[derive(Debug, PartialEq)]
pub struct Prediction {
    pub next_k_tokens: [u32; 12],
    pub predicted_top_k_experts: [[u8; TOP]; MAX_LAYERS],
    pub block: usize,
    pub layers: usize,
}

const _: () = assert!(
    std::mem::size_of::<TinySpeculator<'static>>() + std::mem::size_of::<Prediction>() + WIDTH * 4
        <= 4096
);

fn size(vocab: usize, layers: usize, block: usize) -> Result<usize, Error> {
    if !(1..=MAX_LAYERS).contains(&layers)
        || !matches!(block, 8 | 12)
        || !(CANDIDATES..=BUDGET / ROW).contains(&vocab)
    {
        return Err("invalid dimensions");
    }
    let n = HEADER + 4 * CANDIDATES + ROW * (vocab + layers * EXPERTS + block * CANDIDATES);
    // Reserve room for prediction, object and fixed-size activation scratch.
    if n + 4096 > BUDGET {
        return Err("memory budget");
    }
    Ok(n)
}

fn word(b: &[u8]) -> u32 {
    u32::from_le_bytes(b[..4].try_into().unwrap())
}

fn scale(row: &[u8]) -> f32 {
    let h = u16::from_le_bytes([row[0], row[1]]);
    let e = (h >> 10) & 31;
    let m = h & 1023;
    let x = if e == 0 {
        f32::from(m) / 16777216.0
    } else {
        f32::from_bits(((u32::from(e) + 112) << 23) | (u32::from(m) << 13))
    };
    if h & 0x8000 != 0 {
        -x
    } else {
        x
    }
}

fn score(row: &[u8], hidden: &[f32; WIDTH]) -> f32 {
    let mut sums = [0.; 8];
    for (xs, ws) in hidden
        .as_chunks::<8>()
        .0
        .iter()
        .zip(row[2..].as_chunks::<8>().0)
    {
        for i in 0..8 {
            sums[i] += xs[i] * f32::from(ws[i] as i8);
        }
    }
    sums.iter().sum::<f32>() * scale(row)
}

impl<'a> TinySpeculator<'a> {
    /// Initialize a trainable checkpoint in a supplied arena using one Q8_0
    /// embedding per target token. Fill the output heads with trainable zeros.
    pub fn initialize(
        arena: &'a mut [u8],
        target: &[u8; 32],
        shortlist: &[u32; CANDIDATES],
        embeddings: &[[u8; ROW]],
        layers: usize,
        block: usize,
    ) -> Result<Self, Error> {
        let n = size(embeddings.len(), layers, block)?;
        let image = arena.get_mut(..n).ok_or("arena too small")?;
        image[..4].copy_from_slice(b"OXS1");
        image[4..36].copy_from_slice(target);
        image[36..40].copy_from_slice(&(embeddings.len() as u32).to_le_bytes());
        image[40..44].copy_from_slice(&[layers as u8, block as u8, 0, 0]);
        let (ids, rows) = image[HEADER..].split_at_mut(CANDIDATES * 4);
        for (out, id) in ids.as_chunks_mut::<4>().0.iter_mut().zip(shortlist) {
            *out = id.to_le_bytes();
        }
        let (embed, heads) = rows.split_at_mut(embeddings.len() * ROW);
        embed.copy_from_slice(embeddings.as_flattened());
        heads.fill(0);
        for r in heads.as_chunks_mut::<ROW>().0 {
            r[1] = 0x24;
        } // fp16 1/64
        Self::load(image, target)
    }

    /// Return the exact checkpoint slice length for storage or arena reuse.
    pub fn image(&self) -> &'a [u8] {
        self.image
    }

    /// Copy an already validated checkpoint to a caller-provided local
    /// arena, e.g. a reserved VTCM slice. The borrow keeps its storage live.
    pub fn place<'b>(&self, arena: &'b mut [u8]) -> Result<TinySpeculator<'b>, Error> {
        let image = arena.get_mut(..self.image.len()).ok_or("arena too small")?;
        image.copy_from_slice(self.image);
        Ok(TinySpeculator {
            image,
            vocab: self.vocab,
            layers: self.layers,
            block: self.block,
        })
    }
    /// OXS1, target checkpoint digest, vocab u32, layers, block, two
    /// reserved bytes, shortlist token ids, embeddings, token heads, router heads.
    pub fn load(image: &'a [u8], target: &[u8; 32]) -> Result<Self, Error> {
        if image.len() < HEADER
            || &image[..4] != b"OXS1"
            || &image[4..36] != target
            || image[42..44] != [0, 0]
        {
            return Err("invalid checkpoint or target");
        }
        let vocab = word(&image[36..]) as usize;
        let layers = image[40] as usize;
        let block = image[41] as usize;
        if size(vocab, layers, block)? != image.len() {
            return Err("invalid checkpoint length");
        }
        let model = Self {
            image,
            vocab,
            layers,
            block,
        };
        for i in 0..CANDIDATES {
            if model.token(i) as usize >= vocab || (0..i).any(|j| model.token(j) == model.token(i))
            {
                return Err("invalid shortlist");
            }
        }
        if image[HEADER + 4 * CANDIDATES..]
            .as_chunks::<ROW>()
            .0
            .iter()
            .any(|r| r[1] & 0x7c == 0x7c)
        {
            return Err("nonfinite scale");
        }
        Ok(model)
    }
    fn token(&self, i: usize) -> u32 {
        word(&self.image[HEADER + i * 4..])
    }
    fn hidden(&self, context: &[u32]) -> Result<[f32; WIDTH], Error> {
        if context.is_empty() {
            return Err("empty context");
        }
        let mut h = [0.; WIDTH];
        for &id in context[context.len().saturating_sub(8)..].iter() {
            if id as usize >= self.vocab {
                return Err("invalid token");
            }
            let pos = HEADER + CANDIDATES * 4 + id as usize * ROW;
            let row = &self.image[pos..pos + ROW];
            let d = scale(row);
            for (x, &q) in h.iter_mut().zip(&row[2..]) {
                *x = *x * 0.5 + d * f32::from(q as i8);
            }
        }
        Ok(h)
    }
    fn head_offset(&self) -> usize {
        HEADER + CANDIDATES * 4 + self.vocab * ROW
    }

    /// All future offsets and layers share the same hidden state. There is
    /// no autoregressive dependence between draft heads.
    pub fn predict(&self, context: &[u32]) -> Result<Prediction, Error> {
        let h = self.hidden(context)?;
        let mut p = Prediction {
            next_k_tokens: [0; 12],
            predicted_top_k_experts: [[0; TOP]; MAX_LAYERS],
            block: self.block,
            layers: self.layers,
        };
        let mut rows = self.image[self.head_offset()..].as_chunks::<ROW>().0.iter();
        for id in &mut p.next_k_tokens[..self.block] {
            let mut best = f32::NEG_INFINITY;
            for (i, row) in rows.by_ref().take(CANDIDATES).enumerate() {
                let v = score(row, &h);
                if v > best {
                    best = v;
                    *id = self.token(i);
                }
            }
        }
        for ids in &mut p.predicted_top_k_experts[..self.layers] {
            let mut values = [f32::NEG_INFINITY; TOP];
            for (i, row) in rows.by_ref().take(EXPERTS).enumerate() {
                let v = score(row, &h);
                if v <= values[TOP - 1] {
                    continue;
                }
                let mut k = TOP - 1;
                while k > 0 && v > values[k - 1] {
                    values[k] = values[k - 1];
                    ids[k] = ids[k - 1];
                    k -= 1;
                }
                values[k] = v;
                ids[k] = i as u8;
            }
        }
        Ok(p)
    }
}

/// Fixed-shape teacher sample. Rows are future offsets in shortlist order,
/// then full router logits in layer order. Only the last eight ids are used.
pub struct Teacher {
    target: [u8; 32],
    context: Vec<u32>,
    logits: Vec<f32>,
    shortlist: [u32; CANDIDATES],
    block: usize,
}
impl Teacher {
    pub fn capture(
        model: &TinySpeculator<'_>,
        context: &[u32],
        tokens: &[&[f32]],
        routers: &[&[f32]],
    ) -> Result<Self, Error> {
        model.hidden(context)?;
        if tokens.len() != model.block || routers.len() != model.layers {
            return Err("wrong head count");
        }
        let shortlist = std::array::from_fn(|i| model.token(i));
        let mut logits = Vec::with_capacity(model.block * CANDIDATES + model.layers * EXPERTS);
        for row in tokens {
            if row.len() != model.vocab {
                return Err("wrong vocabulary");
            }
            logits.extend(shortlist.iter().map(|&id| row[id as usize]));
        }
        for row in routers {
            if row.len() != EXPERTS {
                return Err("wrong expert count");
            }
            logits.extend_from_slice(row);
        }
        if logits.iter().any(|v| !v.is_finite()) {
            return Err("invalid logits");
        }
        Ok(Self {
            target: model.image[4..36].try_into().unwrap(),
            context: context[context.len().saturating_sub(8)..].to_vec(),
            logits,
            shortlist,
            block: model.block,
        })
    }
    pub fn json(&self) -> Value {
        json!({"version":1,"target":self.target,"context":self.context,"block":self.block,"shortlist":self.shortlist.as_slice(),"experts":EXPERTS,"logits":self.logits})
    }
    pub fn binary(&self) -> Vec<u8> {
        let mut out = b"OXT1".to_vec();
        out.extend(self.target);
        out.extend([
            self.context.len() as u8,
            self.block as u8,
            ((self.logits.len() - self.block * CANDIDATES) / EXPERTS) as u8,
            0,
        ]);
        for id in self.context.iter().chain(&self.shortlist) {
            out.extend(id.to_le_bytes())
        }
        for x in &self.logits {
            out.extend(x.to_le_bytes())
        }
        out
    }

    /// Import one OXT1 record, rejecting incompatible target and head layouts
    /// before allocating or updating weights.
    pub fn from_binary(model: &TinySpeculator<'_>, bytes: &[u8]) -> Result<Self, Error> {
        if bytes.len() < 40
            || &bytes[..4] != b"OXT1"
            || bytes[4..36] != model.image[4..36]
            || !(1..=8).contains(&bytes[36])
            || bytes[37..40] != [model.block as u8, model.layers as u8, 0]
        {
            return Err("invalid sample header");
        }
        let n = bytes[36] as usize;
        let rows = model.block * CANDIDATES + model.layers * EXPERTS;
        if bytes.len() != 40 + 4 * (n + CANDIDATES + rows) {
            return Err("invalid sample length");
        }
        let mut words = bytes[40..]
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(u32::from_le_bytes);
        let context: Vec<_> = words.by_ref().take(n).collect();
        model.hidden(&context)?;
        let shortlist = std::array::from_fn(|i| model.token(i));
        if words.by_ref().take(CANDIDATES).ne(shortlist) {
            return Err("shortlist mismatch");
        }
        let logits: Vec<_> = words.map(f32::from_bits).collect();
        if logits.iter().any(|x| !x.is_finite()) {
            return Err("invalid logits");
        }
        Ok(Self {
            target: bytes[4..36].try_into().unwrap(),
            context,
            logits,
            shortlist,
            block: model.block,
        })
    }

    /// Online soft-target SGD on the output heads, freezing embeddings and
    /// scale factors. Training is offline, outside the inference arena.
    pub fn train(&self, image: &mut [u8], rate: f32) -> Result<(), Error> {
        let m = TinySpeculator::load(image, &self.target)?;
        let offset = m.head_offset();
        if !rate.is_finite()
            || rate <= 0.
            || rate > 1.
            || m.block != self.block
            || image.len() - offset != self.logits.len() * ROW
            || self
                .shortlist
                .iter()
                .enumerate()
                .any(|(i, &t)| m.token(i) != t)
        {
            return Err("incompatible training sample or rate");
        }
        let h = m.hidden(&self.context)?;
        let mut i = 0;
        while i < self.logits.len() {
            let n = if i < self.block * CANDIDATES {
                CANDIDATES
            } else {
                EXPERTS
            };
            let head = &mut image[offset + i * ROW..offset + (i + n) * ROW];
            let mut student: Vec<_> = head
                .as_chunks::<ROW>()
                .0
                .iter()
                .map(|r| score(r, &h))
                .collect();
            let mut teacher = self.logits[i..i + n].to_vec();
            for v in [&mut student, &mut teacher] {
                let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                for x in v.iter_mut() {
                    *x = (*x - max).exp();
                }
                let sum: f32 = v.iter().sum();
                for x in v.iter_mut() {
                    *x /= sum;
                }
            }
            for ((r, t), s) in head
                .as_chunks_mut::<ROW>()
                .0
                .iter_mut()
                .zip(teacher)
                .zip(student)
            {
                let d = scale(r);
                if d == 0. {
                    continue;
                }
                for (q, x) in r[2..].iter_mut().zip(h) {
                    *q = (f32::from(*q as i8) + rate * (t - s) * x / d)
                        .round()
                        .clamp(-127., 127.) as i8 as u8;
                }
            }
            i += n;
        }
        Ok(())
    }
}

pub mod oxs2;
#[cfg(test)]
mod tests;
