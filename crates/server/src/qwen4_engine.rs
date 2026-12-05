//! Qwen4-35B-A3B text inference on OXE's native CPU graph. Routed experts
//! and n-gram rows are read directly from the read-only GGUF mappings.
use crate::engine::{Engine, EngineError, Result};
use qwen4exp::graph::{GraphCtx, GraphModel};
use std::path::Path;

pub struct Qwen4Engine {
    // Fields drop in order. The graph context borrows the weights' mappings.
    ctx: GraphCtx,
    _model: GraphModel,
    context: usize,
    threads: usize,
    threads_batch: usize,
    logits: Vec<f32>,
}

impl Qwen4Engine {
    pub fn open(path: &Path, context: usize, threads: usize, threads_batch: usize) -> Result<Self> {
        if !(1..=1_048_576).contains(&context) || threads == 0 || threads_batch == 0 {
            return Err(EngineError(
                "invalid Qwen4 context size or thread count".into(),
            ));
        }
        let model = GraphModel::qwen4_35b(path).map_err(EngineError)?;
        // The graph pads visible attention cells to 256 positions.
        let ctx =
            GraphCtx::try_new(&model, context.next_multiple_of(256) as u32).map_err(EngineError)?;
        Ok(Self {
            ctx,
            _model: model,
            context,
            threads,
            threads_batch,
            logits: vec![0.; qwen4exp::model::N_VOCAB],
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
    fn snapshot(&mut self) -> Result<Self::Snapshot> {
        Ok(self.ctx.save_recurrent())
    }
    fn restore(&mut self, s: &Self::Snapshot) -> Result<()> {
        self.ctx.restore_recurrent(s.0, &s.1).map_err(EngineError)
    }
    fn snapshot_bytes(s: &Self::Snapshot) -> usize {
        s.1.len()
    }
}
