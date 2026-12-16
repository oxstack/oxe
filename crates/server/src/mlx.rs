//! Strict CPU or resident MLX execution. Snapshots only refer to KV in this engine.
use crate::{
    engine::{Engine, EngineError, Result},
    sampling::argmax,
};
use model::{
    dflash::SuffixAutomaton,
    mlx::{Cache, Model},
};

pub struct MlxEngine {
    model: Model,
    kv: Cache,
    sam: SuffixAutomaton,
    logits: Vec<f32>,
    start: usize,
}
impl MlxEngine {
    pub fn new(model: Model, ctx: usize) -> Result<Self> {
        let kv = model.cache(ctx).map_err(EngineError)?;
        Ok(Self {
            model,
            kv,
            sam: SuffixAutomaton::new(),
            logits: vec![],
            start: 0,
        })
    }
}
impl Engine for MlxEngine {
    type Snapshot = usize;
    fn n_ctx(&self) -> usize {
        self.kv.capacity()
    }
    fn n_past(&self) -> usize {
        self.kv.len()
    }
    fn n_vocab(&self) -> usize {
        self.model.desc.n_vocab
    }
    fn reset(&mut self) {
        self.kv.rewind(0).unwrap();
        self.sam.reset();
        self.logits.clear();
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.logits = self
            .model
            .forward(&mut self.kv, tokens)
            .map_err(EngineError)?;
        self.sam.extend_slice(tokens);
        Ok(&self.logits)
    }
    fn decode_argmax(&mut self, token: u32) -> Result<u32> {
        if let Some(id) = self.kv.metal_argmax(token).map_err(EngineError)? {
            self.sam.extend_slice(&[token]);
            self.logits.clear();
            return Ok(id);
        }
        Ok(argmax(self.decode(token)?))
    }
    fn snapshot(&mut self) -> Result<usize> {
        Ok(self.n_past())
    }
    fn restore(&mut self, pos: &usize) -> Result<()> {
        self.kv.rewind(*pos).map_err(EngineError)?;
        self.sam.rewind(*pos);
        self.logits.clear();
        Ok(())
    }
    fn spec_max_depth(&self) -> usize {
        15
    }
    fn decode_spec(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        self.start = self.n_past();
        let mut draft = vec![];
        let limit = (self.n_ctx() - self.start).saturating_sub(1).min(15);
        if limit == 0 || !self.sam.try_draft(token, 2, 1, limit, &mut draft) {
            return Ok(None);
        }
        draft.insert(0, token);
        let logits = self
            .model
            .verify(&mut self.kv, &draft)
            .map_err(EngineError)?;
        let mut rows = Vec::new();
        for (i, row) in logits.chunks_exact(self.n_vocab()).enumerate() {
            rows.push(row.to_vec());
            if draft.get(i + 1) != Some(&argmax(row)) {
                break;
            }
        }
        // Discard every KV row after the first mismatch before exposing the block.
        draft.truncate(rows.len());
        self.kv
            .rewind(self.start + rows.len())
            .map_err(EngineError)?;
        self.sam.extend_slice(&draft);
        let extra = draft[1..].to_vec();
        Ok(Some((extra, rows)))
    }
    fn spec_rewind(&mut self, keep: usize) -> Result<()> {
        self.restore(&self.start.saturating_add(keep))
    }
    fn arith_id(&self) -> String {
        if self.kv.uses_metal() {
            return "safetensors-metal-affine-f32-kv-v1".into();
        }
        "safetensors-affine-f32-kv-v1".into()
    }
}

#[test]
fn mlx_strict_prefill_sam_and_replay() {
    for (arch, bits, split) in [
        ("llama", 4, false),
        ("qwen2", 4, true),
        ("qwen3", 4, true),
        ("llama", 8, true),
    ] {
        let dir =
            std::env::temp_dir().join(format!("oxe-mlx-{arch}-{bits}-{}", std::process::id()));
        model::testkit::mlx_fixture(&dir, arch, bits, split);
        let tok = tokenizer::Tokenizer::from_hf(&dir).unwrap();
        assert_eq!(tok.encode("ab", false, false), [2]);
        assert!(tok.is_eog(63));
        let mut e = MlxEngine::new(Model::open(&dir).unwrap(), 128).unwrap();
        let prompt = [0, 3, 5, 7, 11, 13, 17, 19];
        let mut other = Model::open(&dir).unwrap().cache(128).unwrap();
        assert!(e.model.forward(&mut other, &prompt).is_err());
        assert!(crate::prefix_store::model_id(&dir).starts_with("safetensors:"));
        assert_ne!(
            crate::prefix_store::model_id(&dir),
            crate::prefix_store::model_id(&dir.join("model.gguf"))
        );
        assert!(e.decode(64).is_err());
        assert_eq!(e.n_past(), 0);
        let rows = e.model.verify(&mut e.kv, &prompt).unwrap();
        e.reset();
        let batched = e.prefill(&prompt).unwrap().to_vec();
        assert!(batched.iter().all(|x| x.is_finite()));
        e.reset();
        for (t, row) in prompt.into_iter().zip(rows.as_chunks::<64>().0) {
            assert_eq!(e.decode(t).unwrap(), row);
        }
        assert_eq!(batched, e.logits);
        let snap = e.snapshot().unwrap();
        e.prefill(&[3, 1, 4]).unwrap();
        e.restore(&snap).unwrap();
        let mut t = argmax(&batched);
        let mut plain = vec![];
        for _ in 0..24 {
            plain.push(t);
            t = e.decode_argmax(t).unwrap();
        }
        e.restore(&snap).unwrap();
        let mut out = vec![];
        let mut accepted = 0;
        t = argmax(&batched);
        while out.len() < plain.len() {
            out.push(t);
            if let Some((extra, winners)) = e.decode_spec_argmax(t).unwrap() {
                accepted += extra.len();
                out.extend(extra);
                t = *winners.last().unwrap();
            } else {
                t = e.decode_argmax(t).unwrap();
            }
        }
        assert_eq!(plain, out[..plain.len()]);
        assert!(accepted > 0, "{arch} {bits}");
        e.spec_rewind(1).unwrap();
        assert_eq!(e.sam.len(), e.n_past());
        drop(e);
        if split {
            let path = dir.join("model.safetensors.index.json");
            let mut index: serde_json::Value =
                serde_json::from_slice(&std::fs::read(&path).unwrap()).unwrap();
            for shard in ["model-00002-of-00002.safetensors", "../escape.safetensors"] {
                index["weight_map"]["model.norm.weight"] = shard.into();
                std::fs::write(&path, index.to_string()).unwrap();
                assert!(Model::open(&dir).is_err());
            }
        }
        std::fs::remove_dir_all(dir).unwrap();
    }
}
