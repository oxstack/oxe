//! Qwen4-35B-A3B text inference on OXE's native CPU graph. Routed experts
//! and n-gram rows are read directly from the read-only GGUF mappings.
use crate::engine::{Engine, EngineError, Result};
use qwen4exp::graph::{FgOptions, GraphCtx, GraphModel};
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

pub struct Qwen4Engine {
    // Fields drop in order: ctx first (before experts / model backing buffers are freed).
    ctx: GraphCtx,
    _experts: Option<Box<qwen4exp::qwen4_experts::Qwen4Experts>>,
    _model: GraphModel,
    context: usize,
    threads: usize,
    threads_batch: usize,
    logits: Vec<f32>,
    state_id: Option<String>,
}

impl Qwen4Engine {
    pub fn open(path: &Path, context: usize, threads: usize, threads_batch: usize) -> Result<Self> {
        if !(1..=1_048_576).contains(&context) || threads == 0 || threads_batch == 0 {
            return Err(EngineError(
                "invalid Qwen4 context size or thread count".into(),
            ));
        }
        let weights = gguf::qwen4::Weights::open(path).map_err(EngineError)?;
        let state_id = weights.files.iter().try_fold(
            format!("qwen4-compact-v1 ctx={context} threads={threads}/{threads_batch}"),
            |mut id, shard| {
                let m = shard.file().metadata().ok()?;
                use std::fmt::Write as _;
                write!(
                    id,
                    " shard={}:{}:{}:{}.{}",
                    m.dev(),
                    m.ino(),
                    m.len(),
                    m.ctime(),
                    m.ctime_nsec()
                )
                .ok()?;
                Some(id)
            },
        );
        let model = GraphModel::qwen4_35b_from_weights(&weights).map_err(EngineError)?;
        // The graph pads visible attention cells to 256 positions.
        let padded_ctx = context.next_multiple_of(256) as u32;
        let mut ctx = GraphCtx::try_new(&model, padded_ctx).map_err(EngineError)?;
        let experts = if cfg!(target_arch = "aarch64") {
            let kv_budget = (ctx.state_bytes() as u64).saturating_add(256u64 << 20);
            match qwen4exp::qwen4_experts::Qwen4Experts::open(&weights, path, kv_budget) {
                Ok(exp) => {
                    let ud = (&*exp as *const qwen4exp::qwen4_experts::Qwen4Experts)
                        as *mut std::ffi::c_void;
                    // SAFETY: `_experts` is boxed (stable heap address) and dropped after `ctx`.
                    unsafe {
                        ctx.set_expert_fn(
                            Some(qwen4exp::qwen4_experts::Qwen4Experts::callback()),
                            ud,
                        )
                    };
                    Some(exp)
                }
                Err(e) => {
                    eprintln!("qwen4-r4: disabled ({e}); falling back to mapped experts");
                    None
                }
            }
        } else {
            None
        };
        ctx.set_options(&FgOptions {
            shexp_first: 0,
            batch_min_tokens: if experts.is_some() { 1 } else { 0 },
            rs_view: 1,
            executor: 1,
            ..FgOptions::default()
        });
        qwen4exp::graph::set_dense_gemm(true);
        Ok(Self {
            ctx,
            _experts: experts,
            _model: model,
            context,
            threads,
            threads_batch,
            logits: vec![0.; qwen4exp::model::N_VOCAB],
            state_id,
        })
    }
}

impl Engine for Qwen4Engine {
    type Snapshot = (usize, Vec<u8>);
    fn n_ctx(&self) -> usize {
        self.context
    }
    fn n_vocab(&self) -> usize {
        self.logits.len()
    }
    fn n_past(&self) -> usize {
        self.ctx.pos()
    }
    fn reset(&mut self) {
        self.ctx.clear()
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty()
            || tokens.len() > self.context.saturating_sub(self.n_past())
            || tokens.iter().any(|&t| t as usize >= self.n_vocab())
        {
            return Err(EngineError("invalid Qwen4 token or context extent".into()));
        }
        let ids = tokens.iter().map(|&t| t as i32).collect::<Vec<_>>();
        self.ctx
            .decode(
                &ids,
                if ids.len() == 1 {
                    self.threads
                } else {
                    self.threads_batch
                },
                &mut self.logits,
                None,
            )
            .map_err(EngineError)?;
        Ok(&self.logits)
    }
    fn set_cancel(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.ctx.set_abort(flag);
    }
    fn snapshot(&mut self) -> Result<Self::Snapshot> {
        Ok(self.ctx.save_recurrent())
    }
    fn restore(&mut self, s: &Self::Snapshot) -> Result<()> {
        self.ctx.restore_recurrent(s.0, &s.1).map_err(EngineError)
    }
    fn snapshot_bytes(s: &Self::Snapshot) -> usize {
        s.1.len()
    }
    fn state_id(&self) -> Option<String> {
        self.state_id.clone()
    }
    fn state_size_hint(&self) -> usize {
        8 + 4 * self.ctx.pos() + self.ctx.compact_bytes() + 4 * self.logits.len()
    }
    fn save_state(&mut self, w: &mut dyn Write) -> Result<()> {
        self.ctx.save_compact_to(w).map_err(state_io_error)?;
        for chunk in self.logits.chunks(16_384) {
            let bytes: Vec<u8> = chunk.iter().flat_map(|x| x.to_le_bytes()).collect();
            w.write_all(&bytes).map_err(state_io_error)?;
        }
        Ok(())
    }
    fn load_state(&mut self, r: &mut dyn Read, n_pos: usize) -> Result<()> {
        let expected = self
            .ctx
            .compact_bytes_at(n_pos, self.context)
            .ok_or_else(|| EngineError("Qwen4 cache position exceeds context".into()))?;
        let mut size = [0; 8];
        r.read_exact(&mut size).map_err(state_io_error)?;
        if u64::from_le_bytes(size) != expected as u64 {
            return Err(EngineError("Qwen4 cache state length mismatch".into()));
        }
        let mut token_bytes = vec![0; 4 * n_pos];
        r.read_exact(&mut token_bytes).map_err(state_io_error)?;
        let tokens = token_bytes
            .chunks_exact(4)
            .map(|b| i32::from_le_bytes(b.try_into().unwrap()))
            .collect::<Vec<_>>();
        if tokens.iter().any(|&t| t as usize >= self.n_vocab()) {
            return Err(EngineError("Qwen4 cache has an invalid token ID".into()));
        }
        let mut state = vec![0; expected];
        r.read_exact(&mut state).map_err(state_io_error)?;
        let mut logits = vec![0; 4 * self.logits.len()];
        r.read_exact(&mut logits).map_err(state_io_error)?;
        self.ctx
            .load_compact(&tokens, &state)
            .map_err(EngineError)?;
        for (value, bytes) in self.logits.iter_mut().zip(logits.chunks_exact(4)) {
            *value = f32::from_le_bytes(bytes.try_into().unwrap());
        }
        Ok(())
    }
}

fn state_io_error(error: std::io::Error) -> EngineError {
    EngineError(format!("Qwen4 cache state: {error}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qwen4_compact_state_roundtrip() {
        let Some(path) = std::env::var_os("OXE_MODEL_QWEN4") else {
            return;
        };
        let path = Path::new(&path);
        let mut original = Qwen4Engine::open(path, 256, 4, 6).unwrap();
        original.prefill(&[42, 126, 819, 2048]).unwrap();
        let checkpoint = original.save_state_vec().unwrap();
        assert_eq!(original.state_size_hint(), checkpoint.len());
        let checkpoint_logits: Vec<u32> = original.logits.iter().map(|v| v.to_bits()).collect();
        let next_logits: Vec<u32> = original
            .prefill(&[69])
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .collect();
        drop(original);

        let mut restored = Qwen4Engine::open(path, 256, 4, 6).unwrap();
        assert!(restored.load_state(&mut &checkpoint[..], 257).is_err());
        assert!(restored.load_state(&mut &checkpoint[..8], 4).is_err());
        assert_eq!(restored.n_past(), 0);
        restored.load_state(&mut &checkpoint[..], 4).unwrap();
        assert_eq!(restored.n_past(), 4);
        assert!(restored
            .logits
            .iter()
            .map(|v| v.to_bits())
            .eq(checkpoint_logits));
        assert!(restored
            .prefill(&[69])
            .unwrap()
            .iter()
            .map(|v| v.to_bits())
            .eq(next_logits));
    }
}
