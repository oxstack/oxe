//! Optional single-layer NextN head. Draft KV and target KV never alias.
use super::{cap, Cache, Kv, Model, Result};
use crate::dflash::SuffixAutomaton;

const LAYER: &str = "mtp.layers.0";

pub struct MlxMtpHead<'a> {
    model: &'a Model,
    split: bool,
    kv: Kv,
    capacity: usize,
    pos: usize,
}

impl Model {
    /// Validate optional weights only when requesting speculation. Plain decoding
    /// does not allocate head KV or depend on a usable draft checkpoint.
    pub fn mtp_head(&self, capacity: usize) -> Result<Option<MlxMtpHead<'_>>> {
        if !self.weights.names().any(|n| n.starts_with("mtp.")) {
            return Ok(None);
        }
        let d = &self.desc;
        let h = d.n_embd;
        let split = self.weights.get("mtp.fc.weight").is_none();
        if split {
            self.matrix("mtp.fc_embedding", h, h)?;
            self.matrix("mtp.fc_hidden", h, h)?;
        } else {
            self.matrix("mtp.fc", h, 2 * h)?;
        }
        for key in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"] {
            self.vector(&format!("mtp.{key}.weight"), h)?;
        }
        self.validate_layer(LAYER)?;
        let mut cache = self.cache(capacity)?;
        let kv = cache.layers.pop().ok_or("missing target layer")?;
        Ok(Some(MlxMtpHead {
            model: self,
            split,
            kv,
            capacity,
            pos: 0,
        }))
    }
}

fn winner(row: &[f32]) -> u32 {
    let mut best = 0;
    for i in 1..row.len() {
        if row[i] > row[best] {
            best = i
        }
    }
    best as u32
}

impl MlxMtpHead<'_> {
    pub fn rewind(&mut self, pos: usize) -> Result<()> {
        if pos > self.pos {
            return Err("invalid MTP position".into());
        }
        self.pos = pos;
        Ok(())
    }
    /// Append one (token, previous pre-norm hidden) pair. Chaining uses the
    /// residual stream before mtp.norm, which is only applied for scoring.
    fn append(&mut self, token: u32, hidden: &[f32]) -> Result<Vec<f32>> {
        let m = self.model;
        let h = m.desc.n_embd;
        if self.pos >= self.capacity || hidden.len() != h || token as usize >= m.desc.n_vocab {
            return Err("invalid MTP input".into());
        }
        let mut emb = m
            .matrix("model.embed_tokens", m.desc.n_vocab, h)?
            .row(token as usize);
        if m.gemma() {
            for v in &mut emb {
                *v *= (h as f32).sqrt();
            }
        }
        m.norm(&mut emb, "mtp.pre_fc_norm_embedding", h)?;
        let mut prev = hidden.to_vec();
        m.norm(&mut prev, "mtp.pre_fc_norm_hidden", h)?;
        let mut x = if self.split {
            let mut a = m.mul(m.matrix("mtp.fc_embedding", h, h)?, &emb);
            for (y, b) in a
                .iter_mut()
                .zip(m.mul(m.matrix("mtp.fc_hidden", h, h)?, &prev))
            {
                *y += b
            }
            a
        } else {
            emb.extend(prev);
            m.mul(m.matrix("mtp.fc", h, 2 * h)?, &emb)
        };
        m.layer(LAYER, 0, &mut x, &mut self.kv, self.pos)?;
        self.pos += 1;
        Ok(x)
    }
    pub fn forward(&mut self, token: u32, hidden: &[f32]) -> Result<(Vec<f32>, Vec<f32>)> {
        let m = self.model;
        let x = self.append(token, hidden)?;
        let mut y = x.clone();
        m.norm(&mut y, "mtp.norm", m.desc.n_embd)?;
        let mut logits = m.mul(m.matrix(m.head(), m.desc.n_vocab, m.desc.n_embd)?, &y);
        for a in &mut logits {
            *a = cap(*a, m.cap);
            if !a.is_finite() {
                self.pos -= 1;
                return Err("nonfinite MTP logits".into());
            }
        }
        Ok((x, logits))
    }
    /// Proposals are transient. Only verified target pairs may persist.
    pub fn draft(&mut self, anchor: u32, hidden: &[f32], depth: usize) -> Result<Vec<u32>> {
        if !(1..=4).contains(&depth) {
            return Err("MTP depth must be 1..=4".into());
        }
        let start = self.pos;
        let result = (|| {
            let mut drafts = Vec::with_capacity(depth);
            let mut x = hidden.to_vec();
            let mut token = anchor;
            for _ in 0..depth {
                let (next, logits) = self.forward(token, &x)?;
                token = winner(&logits);
                x = next;
                drafts.push(token);
            }
            Ok(drafts)
        })();
        self.pos = start;
        result
    }
}

/// Greedy-only driver. The target verifies every proposal including SAM hits.
pub struct MlxMtpDriver<'a> {
    head: MlxMtpHead<'a>,
    target: Cache,
    hidden: Vec<f32>,
    sam: Option<SuffixAutomaton>,
}

impl<'a> MlxMtpDriver<'a> {
    pub fn new(model: &'a Model, capacity: usize, sam: bool) -> Result<Self> {
        let head = model.mtp_head(capacity)?.ok_or("no MTP head")?;
        if capacity
            .checked_mul(model.kv_bytes() + model.desc.n_head_kv * model.desc.head_dim * 8)
            .is_none_or(|n| n > 4usize << 30)
        {
            return Err("combined MTP KV exceeds 4 GiB".into());
        }
        Ok(Self {
            head,
            target: model.cache(capacity)?,
            hidden: vec![0.; model.desc.n_embd],
            sam: sam.then(SuffixAutomaton::new),
        })
    }

    /// Consume prompt tokens, returning the first greedy anchor.
    /// Resident Metal cannot capture pre-norm states and returns an error before evaluation.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<u32> {
        if tokens.is_empty() || tokens.len() > self.target.capacity - self.target.pos {
            return Err("invalid MTP prompt".into());
        }
        let mut next = 0;
        let start = self.target.pos;
        let previous = self.hidden.clone();
        for chunk in tokens.chunks(16) {
            match self.commit(chunk, false) {
                Ok(row) => next = row[0],
                Err(e) => {
                    self.target.pos = start;
                    self.head.pos = start;
                    self.hidden = previous;
                    if let Some(s) = &mut self.sam {
                        s.rewind(start)
                    }
                    return Err(e);
                }
            }
        }
        Ok(next)
    }

    /// Returns accepted drafts followed by the next (uncommitted) anchor.
    pub fn step(&mut self, anchor: u32, depth: usize) -> Result<Vec<u32>> {
        if !(1..=4).contains(&depth) {
            return Err("MTP depth must be 1..=4".into());
        }
        let remaining = self.target.capacity - self.target.pos;
        if remaining == 0 {
            return Err("context exhausted".into());
        }
        let k = depth.min(remaining - 1);
        let mut drafts = Vec::new();
        if k > 0
            && !self
                .sam
                .as_ref()
                .is_some_and(|s| s.try_draft(anchor, 5, k, k, &mut drafts))
        {
            drafts = self.head.draft(anchor, &self.hidden, k)?;
        }
        drafts.insert(0, anchor);
        self.commit(&drafts, true)
    }

    fn commit(&mut self, tokens: &[u32], verify: bool) -> Result<Vec<u32>> {
        let m = self.head.model;
        let start = self.target.pos;
        let mut rows = Vec::new();
        let result = (|| {
            let logits = m.evaluate(&mut self.target, tokens, verify, Some(&mut rows))?;
            let h = m.desc.n_embd;
            if h == 0 || tokens.len().checked_mul(h) != Some(rows.len()) {
                return Err("invalid MTP target hidden-state rows".into());
            }
            let expected = if verify { tokens.len() } else { 1 };
            if expected.checked_mul(m.desc.n_vocab) != Some(logits.len()) {
                return Err("invalid MTP target logits".into());
            }
            let mut out = Vec::new();
            for row in logits.chunks_exact(m.desc.n_vocab) {
                let t = winner(row);
                out.push(t);
                if tokens.get(out.len()) != Some(&t) {
                    break;
                }
            }
            let keep = if verify { out.len() } else { tokens.len() };
            self.target.rewind(start + keep)?;
            for (i, &token) in tokens[..keep].iter().enumerate() {
                let prev = if i == 0 {
                    &self.hidden[..]
                } else {
                    &rows[(i - 1) * h..i * h]
                };
                self.head.append(token, prev)?;
            }
            self.hidden.copy_from_slice(&rows[(keep - 1) * h..keep * h]);
            if let Some(s) = &mut self.sam {
                s.extend_slice(&tokens[..keep])
            }
            Ok(out)
        })();
        if result.is_err() {
            self.target.pos = start;
            self.head.pos = start
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};
    use std::{fs, path::Path};

    fn fixture(dir: &Path, bits: usize, split: bool, float: Option<&str>) {
        crate::testkit::mlx_fixture(dir, "llama", bits, false);
        let file = dir.join("model.safetensors");
        let raw = fs::read(&file).unwrap();
        let start = 8 + u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        let mut header: Value = serde_json::from_slice(&raw[8..start]).unwrap();
        let mut data = raw[start..].to_vec();
        let mut add = |name: &str, source: &str, wide: bool| {
            let mut info = header[source].clone();
            let off = &info["data_offsets"];
            let (a, b) = (
                off[0].as_u64().unwrap() as usize,
                off[1].as_u64().unwrap() as usize,
            );
            let begin = data.len();
            if let Some(dtype) = float.filter(|_| info["dtype"] == "U32") {
                let rows = info["shape"][0].as_u64().unwrap() as usize;
                let cols = if wide { 128 } else { 64 };
                info["dtype"] = json!(dtype);
                info["shape"] = json!([rows, cols]);
                for i in 0..rows * cols {
                    let sign = if i % 3 == 0 { 0x8000u16 } else { 0 };
                    match dtype {
                        "BF16" => data.extend((sign | 0x3c00).to_le_bytes()),
                        "F16" => data.extend((sign | 0x2000).to_le_bytes()),
                        _ => data.extend(
                            (if sign == 0 {
                                1.0f32 / 128.0
                            } else {
                                -1.0f32 / 128.0
                            })
                            .to_le_bytes(),
                        ),
                    }
                }
            } else if float.is_some() && !name.ends_with(".weight") {
                return;
            } else if wide {
                let stride = (b - a) / 64;
                for i in 0..64 {
                    for j in [i, 63 - i] {
                        data.extend_from_within(a + j * stride..a + (j + 1) * stride);
                    }
                }
                info["shape"][1] = json!(2 * info["shape"][1].as_u64().unwrap());
            } else {
                data.extend_from_within(a..b);
            }
            info["data_offsets"] = json!([begin, data.len()]);
            header[name] = info;
        };
        let original: Value = serde_json::from_slice(&raw[8..start]).unwrap();
        for key in original
            .as_object()
            .unwrap()
            .keys()
            .filter(|s| s.starts_with("model.layers.0."))
        {
            add(&key.replacen("model.", "mtp.", 1), key, false);
        }
        for n in ["pre_fc_norm_embedding", "pre_fc_norm_hidden", "norm"] {
            add(&format!("mtp.{n}.weight"), "model.norm.weight", false);
        }
        for n in if split {
            &["fc_embedding", "fc_hidden"][..]
        } else {
            &["fc"][..]
        } {
            for suffix in ["weight", "scales", "biases"] {
                add(
                    &format!("mtp.{n}.{suffix}"),
                    &format!("model.layers.1.mlp.up_proj.{suffix}"),
                    !split,
                );
            }
        }
        let mut bytes = header.to_string().into_bytes();
        bytes.resize(bytes.len().next_multiple_of(8), b' ');
        fs::write(
            file,
            [(bytes.len() as u64).to_le_bytes().as_slice(), &bytes, &data].concat(),
        )
        .unwrap();
    }

    #[test]
    fn optional_and_float_mtp() {
        let dir = std::env::temp_dir().join(format!("oxe-mlx-mtp-float-{}", std::process::id()));
        crate::testkit::mlx_fixture(&dir, "llama", 4, false);
        assert!(Model::open(&dir).unwrap().mtp_head(16).unwrap().is_none());
        let mut reference = None;
        for dtype in ["F32", "F16", "BF16"] {
            fixture(&dir, 4, false, Some(dtype));
            let model = Model::open(&dir).unwrap();
            let mut head = model.mtp_head(32).unwrap().unwrap();
            let result = head.forward(7, &[0.3; 64]).unwrap();
            assert_eq!(&result, reference.get_or_insert_with(|| result.clone()));
            let mut driver = MlxMtpDriver::new(&model, 32, true).unwrap();
            let mut bad = vec![1; 17];
            bad[16] = 64;
            assert!(driver.prefill(&bad).is_err());
            assert_eq!(driver.head.pos, 0);
            assert!(driver.target.is_empty());
            assert!(driver.sam.unwrap().is_empty());
        }
        fs::remove_dir_all(dir).unwrap();
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires a physical Apple Silicon GPU and OXE_METAL=on"]
    fn resident_metal_rejects_mtp_prefill_without_advancing() {
        let dir = std::env::temp_dir().join(format!("oxe-mlx-mtp-metal-{}", std::process::id()));
        fixture(&dir, 4, false, None);
        let model = Model::open(&dir).unwrap();
        let mut driver = MlxMtpDriver::new(&model, 32, true).unwrap();
        assert!(driver.target.uses_metal());
        for prompt in [&[1][..], &[1, 2, 3]] {
            assert_eq!(
                driver.prefill(prompt).unwrap_err(),
                "resident Metal does not support MTP hidden-state capture"
            );
            assert!(driver.target.uses_metal());
            assert!(driver.target.is_empty());
            assert_eq!(driver.head.pos, 0);
            assert!(driver.sam.as_ref().unwrap().is_empty());
        }
        let mut plain = model.cache(32).unwrap();
        assert!(plain.uses_metal());
        assert_eq!(
            model.forward(&mut driver.target, &[1]).unwrap(),
            model.forward(&mut plain, &[1]).unwrap()
        );
        fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn affine_mtp_scalar_rewind_and_verified_greedy() {
        for (bits, split) in [(4, false), (8, true)] {
            let dir =
                std::env::temp_dir().join(format!("oxe-mlx-mtp-{bits}-{}", std::process::id()));
            fixture(&dir, bits, split, None);
            let m = Model::open(&dir).unwrap();
            let scalar = Model::open(&dir).unwrap().with_scalar_reference();
            let mut a = m.mtp_head(64).unwrap().unwrap();
            let mut b = scalar.mtp_head(64).unwrap().unwrap();
            let mut hidden = vec![0.125; 64];
            for tok in 0..4 {
                let result = a.forward(tok, &hidden).unwrap();
                assert_eq!(result, b.forward(tok, &hidden).unwrap());
                a.rewind(tok as usize).unwrap();
                assert_eq!(result, a.forward(tok, &hidden).unwrap());
                hidden = result.0;
            }
            let prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7, 8, 9];
            let mut plain = m.cache(64).unwrap();
            if plain.uses_metal() {
                let mut driver = MlxMtpDriver::new(&m, 64, false).unwrap();
                assert!(driver.prefill(&prompt).is_err());
                assert!(driver.target.is_empty());
                fs::remove_dir_all(dir).unwrap();
                continue;
            }
            let mut want = vec![winner(&m.forward(&mut plain, &prompt).unwrap())];
            while want.len() < 21 {
                want.push(winner(
                    &m.forward(&mut plain, &[*want.last().unwrap()]).unwrap(),
                ))
            }
            for depth in 1..=4 {
                for sam in [false, true] {
                    let mut d = MlxMtpDriver::new(&m, 64, sam).unwrap();
                    let mut got = vec![d.prefill(&prompt).unwrap()];
                    while got.len() < want.len() {
                        got.extend(d.step(*got.last().unwrap(), depth).unwrap());
                        assert_eq!(d.head.pos, d.target.pos);
                    }
                    assert_eq!(&got[..want.len()], want);
                }
            }
            fs::remove_dir_all(dir).unwrap();
        }
    }
}
