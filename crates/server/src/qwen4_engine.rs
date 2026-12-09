//! Qwen4-35B-A3B text inference on OXE's native CPU graph, with repacked i8mm dense weights,
//! R4/SMMLA LFU expert streaming, and optional built-in blk.40 MTP speculative decoding.
use crate::engine::{Engine, EngineError, Result};
use qwen4exp::graph::{FgOptions, GraphCtx, GraphModel};
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::Path;

// Marginal cost of an extra verify lane in a 256-expert MoE (~6 extra unique experts/layer +
// draft pass) is ~35-40% of a 1-token decode, so require both per-step confidence >= 0.45 and
// cumulative joint probability >= 0.35 across chained drafts (adaptive depth 1..=3).
const MTP_PROB_FLOOR: f32 = 0.45;
const MTP_CUM_PROB_FLOOR: f32 = 0.35;

struct Qwen4Mtp {
    h_dim: usize,
    depth: usize,
    max_depth: usize,
    pending_h: Vec<f32>,
    synced: bool,
    pending_catchup: Option<(usize, Vec<i32>, Vec<f32>)>,
    last_toks: Vec<i32>,
    lbuf: Vec<f32>,
    hbuf: Vec<f32>,
    chain: Vec<f32>,
    drafted: u64,
    accepted: u64,
}

impl Qwen4Mtp {
    fn new(h_dim: usize, depth: usize, max_depth: usize) -> Self {
        Self {
            h_dim,
            depth: depth.clamp(1, max_depth),
            max_depth,
            pending_h: vec![0.0; h_dim],
            synced: true,
            pending_catchup: None,
            last_toks: Vec::new(),
            lbuf: Vec::new(),
            hbuf: Vec::new(),
            chain: vec![0.0; h_dim],
            drafted: 0,
            accepted: 0,
        }
    }
}

pub struct Qwen4Snapshot {
    pos: usize,
    rec: Vec<u8>,
    mtp: Option<(bool, Vec<f32>)>,
}

pub struct Qwen4Engine {
    // Fields drop in order: ctx first (before experts / npu / model backing buffers are freed).
    ctx: GraphCtx,
    _experts: Option<Box<qwen4exp::qwen4_experts::Qwen4Experts>>,
    #[cfg(feature = "flash-npu")]
    _npu: Option<Box<qwen4exp::npu_prefill::Qwen4NpuPrefill>>,
    _model: GraphModel,
    context: usize,
    threads: usize,
    threads_batch: usize,
    logits: Vec<f32>,
    state_id: Option<String>,
    mtp: Option<Qwen4Mtp>,
}

impl Qwen4Engine {
    pub fn open(path: &Path, context: usize, threads: usize, threads_batch: usize) -> Result<Self> {
        Self::open_with_mtp_and_npu(path, context, threads, threads_batch, 0, &[], None)
    }

    pub fn open_with_mtp(
        path: &Path,
        context: usize,
        threads: usize,
        threads_batch: usize,
        spec_depth: usize,
        extra_vocab_ids: &[i32],
    ) -> Result<Self> {
        Self::open_with_mtp_and_npu(
            path,
            context,
            threads,
            threads_batch,
            spec_depth,
            extra_vocab_ids,
            None,
        )
    }

    pub fn open_with_mtp_and_npu(
        path: &Path,
        context: usize,
        threads: usize,
        threads_batch: usize,
        spec_depth: usize,
        extra_vocab_ids: &[i32],
        npu_mode: Option<&str>,
    ) -> Result<Self> {
        if !(1..=1_048_576).contains(&context) || threads == 0 || threads_batch == 0 {
            return Err(EngineError(
                "invalid Qwen4 context size or thread count".into(),
            ));
        }
        let weights = gguf::qwen4::Weights::open(path).map_err(EngineError)?;
        let state_id = weights.files.iter().try_fold(
            format!("qwen4-compact-v2 ctx={context} threads={threads}/{threads_batch}"),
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
        let mut model = GraphModel::qwen4_35b_from_weights(&weights).map_err(EngineError)?;
        #[cfg(feature = "flash-npu")]
        let npu = if let Some(mode) = npu_mode {
            let npu = qwen4exp::npu_prefill::Qwen4NpuPrefill::open(
                &weights,
                mode,
                qwen4exp::npu_prefill::DEFAULT_MIN_TOKENS,
            )
            .map_err(EngineError)?;
            for name in npu.tensor_names() {
                model.mark_npu(name).map_err(EngineError)?;
            }
            eprintln!(
                "qwen4-npu: enabled {mode} prefill ({} dense linears, {:.2} GiB {:?}, min_tokens={})",
                npu.num_linears(),
                npu.placed_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                npu.fmt,
                npu.min_tokens,
            );
            Some(npu)
        } else {
            None
        };
        #[cfg(not(feature = "flash-npu"))]
        if let Some(mode) = npu_mode {
            return Err(EngineError(format!(
                "qwen4-npu: mode {mode:?} requires building with --features flash-npu"
            )));
        }
        let mtp_attached = if spec_depth > 0 && cfg!(target_arch = "aarch64") {
            match model.attach_qwen4_35b_mtp(&weights, extra_vocab_ids) {
                Ok(attached) => attached,
                Err(e) => {
                    eprintln!("qwen4-mtp: disabled ({e})");
                    false
                }
            }
        } else {
            false
        };
        // The graph pads visible attention cells to 256 positions.
        let padded_ctx = context.next_multiple_of(256) as u32;
        let mut ctx = GraphCtx::try_new(&model, padded_ctx).map_err(EngineError)?;
        #[cfg(feature = "flash-npu")]
        if let Some(ref npu) = npu {
            let ud =
                (&**npu as *const qwen4exp::npu_prefill::Qwen4NpuPrefill) as *mut std::ffi::c_void;
            // SAFETY: `_npu` is boxed (stable heap address) and dropped after `ctx`.
            unsafe {
                ctx.set_npu_mm_fn(
                    Some(qwen4exp::npu_prefill::Qwen4NpuPrefill::callback()),
                    ud,
                    npu.min_tokens,
                )
            };
        }
        let mtp = if mtp_attached {
            match ctx.mtp_init() {
                Ok(()) => {
                    qwen4exp::mtp_graph::set_verify_cache(true);
                    let h_dim = ctx.h_dim();
                    let d = spec_depth.clamp(1, 4);
                    eprintln!(
                        "qwen4-mtp: enabled built-in blk.40 head (depth={d}, h_dim={h_dim}, draft_vocab=16384)"
                    );
                    Some(Qwen4Mtp::new(h_dim, d, d))
                }
                Err(e) => {
                    eprintln!("qwen4-mtp: ctx init failed ({e}); running without speculation");
                    None
                }
            }
        } else {
            None
        };
        let experts = if cfg!(target_arch = "aarch64") {
            // KV/indexer pages in `GraphCtx` and `mtp_init` are lazily zeroed via `MADV_DONTNEED`,
            // so `MemAvailable` includes unfaulted KV headroom. Reserve graph scratch plus any
            // state beyond a 512 MiB soft window so 128K+ contexts stay OOM-safe while 64K
            // sessions gain extra resident-expert headroom.
            // 2-bank zero-copy GDN eliminates the 600 MiB dcs[4..7] verify snapshots (replacing them
            // with a single 60 MiB alt bank), freeing ~540 MiB for extra resident experts.
            let base_scratch = if mtp.is_some() {
                320u64 << 20
            } else {
                256u64 << 20
            };
            let kv_reserve = (ctx.state_bytes() as u64).saturating_sub(512u64 << 20);
            let extra_buf = base_scratch.saturating_add(kv_reserve);
            match qwen4exp::qwen4_experts::Qwen4Experts::open(&weights, path, extra_buf) {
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
        // Only overlap shexp ahead of routed experts when residency < 90% (frequent NVMe misses);
        // at >= 90% residency, zero-barrier FG_FUSE_COMB is faster.
        let overlap_shexp = experts.as_ref().is_some_and(|e| e.quota_per_layer < 230);
        ctx.set_options(&FgOptions {
            shexp_first: i32::from(overlap_shexp),
            batch_min_tokens: if experts.is_some() { 1 } else { 0 },
            rs_view: 1,
            executor: 1,
            // Enable all S-c fused phases with NEON fast paths (bar->param == 1) + 2-bank zero-copy GDN:
            // P1 folded hc_mix (1), P5 router (2), P6 shexp+combine (4), P2 hc_post (8),
            // P3+P4 GDN pre/post (16), and P7 attn pre/post (32).
            fuse: 1 | 2 | 4 | 8 | 16 | 32,
            ..FgOptions::default()
        });
        qwen4exp::graph::set_dense_gemm(true);
        Ok(Self {
            ctx,
            _experts: experts,
            #[cfg(feature = "flash-npu")]
            _npu: npu,
            _model: model,
            context,
            threads,
            threads_batch,
            logits: vec![0.; qwen4exp::model::N_VOCAB],
            state_id,
            mtp,
        })
    }

    /// Flush any deferred blk.40 prefill catch-up pass (kept out of prefill() to minimize TTFT).
    fn flush_mtp_catchup(&mut self) -> Result<()> {
        let Some(m) = &mut self.mtp else {
            return Ok(());
        };
        let Some((pos0, ids, hh)) = m.pending_catchup.take() else {
            return Ok(());
        };
        if !m.synced || ids.is_empty() {
            return Ok(());
        }
        let n_threads = if ids.len() == 1 {
            self.threads
        } else {
            self.threads_batch
        };
        self.ctx
            .mtp_step(&ids, &hh, pos0, n_threads, false, &mut [])
            .map_err(EngineError)?;
        Ok(())
    }

    /// Run one speculative cycle (propose up to `depth`, verify `[token, d_1..d_r]`, commit
    /// `1 + accepted`, catch up MTP head cells). Returns `(extra_accepted_tokens, commit_m, greedy_argmaxes)`.
    /// When `need_all_logits` is false (greedy fast path), uses parallel NEON `verify_argmax` to skip
    /// copying `n * N_VOCAB` logits (~5 MB) and single-threaded scanning.
    fn run_spec_cycle(
        &mut self,
        token: u32,
        need_all_logits: bool,
    ) -> Result<Option<(Vec<u32>, usize, Vec<u32>)>> {
        self.flush_mtp_catchup()?;
        let pos = self.ctx.pos();
        let (h_dim, k) = match &self.mtp {
            Some(m) if m.synced => {
                let avail = self.context.saturating_sub(pos + 1);
                let k = m.depth.min(m.max_depth).min(avail);
                if k == 0 {
                    return Ok(None);
                }
                (m.h_dim, k)
            }
            _ => return Ok(None),
        };
        if token as usize >= self.logits.len() {
            return Err(EngineError(format!("token {token} out of vocab")));
        }

        let m = self.mtp.as_mut().unwrap();

        // Propose up to `k` high-confidence draft tokens with the blk.40 head.
        // Low-confidence drafts (< MTP_PROB_FLOOR) are dropped before verify so we don't pay
        // MoE unique-expert bandwidth for unlikely guesses.
        let mut drafts = Vec::<i32>::with_capacity(k);
        let mut tok = token as i32;
        let mut h_in = m.pending_h.clone();
        let mut cum_p = 1.0f32;
        for i in 0..k {
            let mut h_out = std::mem::take(&mut m.chain);
            let res = self
                .ctx
                .mtp_step(&[tok], &h_in, pos + i, self.threads, true, &mut h_out);
            m.chain = h_out;
            let (d, prob) = res
                .map_err(EngineError)?
                .ok_or_else(|| EngineError("mtp_step returned no draft".into()))?;
            cum_p *= prob;
            if prob < MTP_PROB_FLOOR || cum_p < MTP_CUM_PROB_FLOOR {
                break;
            }
            drafts.push(d);
            tok = d;
            h_in.copy_from_slice(&m.chain);
        }

        // Verify `[token, d_1..d_r]` in one batched pass
        let mut vtoks = Vec::<i32>::with_capacity(1 + drafts.len());
        vtoks.push(token as i32);
        vtoks.extend_from_slice(&drafts);
        let n = vtoks.len();
        let n_vocab = self.logits.len();
        m.hbuf.resize(n * h_dim, 0.0);

        let mut accepted = 0usize;
        let mut argmaxes = Vec::<u32>::with_capacity(n);
        if need_all_logits {
            m.lbuf.resize(n * n_vocab, 0.0);
            self.ctx
                .verify(&vtoks, self.threads, &mut m.lbuf, &mut m.hbuf)
                .map_err(EngineError)?;
            for (i, &d) in drafts.iter().enumerate() {
                let row = &m.lbuf[i * n_vocab..(i + 1) * n_vocab];
                let g = crate::sampling::argmax(row);
                argmaxes.push(g);
                if g == d as u32 {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let commit_m = 1 + accepted;
            if argmaxes.len() < commit_m {
                let last_row = &m.lbuf[(commit_m - 1) * n_vocab..commit_m * n_vocab];
                argmaxes.push(crate::sampling::argmax(last_row));
            }
            self.logits
                .copy_from_slice(&m.lbuf[(commit_m - 1) * n_vocab..commit_m * n_vocab]);
        } else {
            let mut am = [0i32; qwen4exp::mtp_graph::MAX_VERIFY];
            self.ctx
                .verify_argmax(&vtoks, self.threads, &mut am[..n], &mut m.hbuf)
                .map_err(EngineError)?;
            for (i, &d) in drafts.iter().enumerate() {
                let g = am[i] as u32;
                argmaxes.push(g);
                if g == d as u32 {
                    accepted += 1;
                } else {
                    break;
                }
            }
            let commit_m = 1 + accepted;
            if argmaxes.len() < commit_m {
                argmaxes.push(am[commit_m - 1] as u32);
            }
            self.ctx
                .verify_copy_logits_row(commit_m - 1, &mut self.logits)
                .map_err(EngineError)?;
        }
        let commit_m = 1 + accepted;
        self.ctx.commit(commit_m).map_err(EngineError)?;
        m.drafted += drafts.len() as u64;
        m.accepted += accepted as u64;

        // Position `pos` was already written by draft step i=0 from exact `(token, pending_h)`.
        // Catch up head KV/indexer cells for committed draft positions `pos + 1 .. pos + commit_m`.
        if commit_m > 1 {
            let catch_n = commit_m - 1;
            let hh = &m.hbuf[..catch_n * h_dim];
            self.ctx
                .mtp_step(
                    &vtoks[1..commit_m],
                    hh,
                    pos + 1,
                    self.threads,
                    false,
                    &mut [],
                )
                .map_err(EngineError)?;
        }
        m.pending_h
            .copy_from_slice(&m.hbuf[(commit_m - 1) * h_dim..commit_m * h_dim]);
        m.last_toks.clear();
        m.last_toks.extend_from_slice(&vtoks[..commit_m]);

        let extra: Vec<u32> = drafts[..accepted].iter().map(|&d| d as u32).collect();
        Ok(Some((extra, commit_m, argmaxes)))
    }
}

impl Engine for Qwen4Engine {
    type Snapshot = Qwen4Snapshot;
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
        self.ctx.clear();
        if let Some(m) = &mut self.mtp {
            m.pending_h.fill(0.0);
            m.pending_catchup = None;
            m.synced = self.ctx.mtp_init().is_ok();
        }
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty()
            || tokens.len() > self.context.saturating_sub(self.n_past())
            || tokens.iter().any(|&t| t as usize >= self.n_vocab())
        {
            return Err(EngineError("invalid Qwen4 token or context extent".into()));
        }
        self.flush_mtp_catchup()?;
        let ids = tokens.iter().map(|&t| t as i32).collect::<Vec<_>>();
        let n_threads = if ids.len() == 1 {
            self.threads
        } else {
            self.threads_batch
        };
        if let Some(m) = &mut self.mtp {
            if m.synced {
                let pos0 = self.ctx.pos();
                let n = ids.len();
                let h_dim = m.h_dim;
                m.hbuf.resize(n * h_dim, 0.0);
                if n == 1 {
                    // Width-1 verify is graph-cached and runs via ex_run (unlike uncached decode_h).
                    let n_vocab = self.logits.len();
                    m.lbuf.resize(n_vocab, 0.0);
                    self.ctx
                        .verify(&ids, n_threads, &mut m.lbuf, &mut m.hbuf)
                        .map_err(EngineError)?;
                    self.ctx.commit(1).map_err(EngineError)?;
                    self.logits.copy_from_slice(&m.lbuf[..n_vocab]);
                } else {
                    self.ctx
                        .decode_h(&ids, n_threads, &mut self.logits, &mut m.hbuf)
                        .map_err(EngineError)?;
                }
                let mut hh = vec![0.0f32; n * h_dim];
                hh[..h_dim].copy_from_slice(&m.pending_h);
                if n > 1 {
                    hh[h_dim..].copy_from_slice(&m.hbuf[..(n - 1) * h_dim]);
                }
                m.pending_h
                    .copy_from_slice(&m.hbuf[(n - 1) * h_dim..n * h_dim]);
                // Defer blk.40 KV catch-up until the first decode/snapshot so token 1 streams immediately.
                m.pending_catchup = Some((pos0, ids, hh));
                return Ok(&self.logits);
            }
        }
        self.ctx
            .decode(&ids, n_threads, &mut self.logits, None)
            .map_err(EngineError)?;
        Ok(&self.logits)
    }
    fn decode_spec(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        let Some((extra, commit_m, _)) = self.run_spec_cycle(token, true)? else {
            return Ok(None);
        };
        let n_vocab = self.logits.len();
        let m = self.mtp.as_ref().unwrap();
        let rows = (0..commit_m)
            .map(|i| m.lbuf[i * n_vocab..(i + 1) * n_vocab].to_vec())
            .collect();
        Ok(Some((extra, rows)))
    }
    fn decode_spec_argmax(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        let Some((extra, _commit_m, g)) = self.run_spec_cycle(token, false)? else {
            return Ok(None);
        };
        Ok(Some((extra, g)))
    }
    fn spec_rewind(&mut self, keep: usize) -> Result<()> {
        self.flush_mtp_catchup()?;
        let Some(m) = &mut self.mtp else {
            return Ok(());
        };
        if keep == 0 || keep >= m.last_toks.len() {
            return Ok(());
        }
        self.ctx.rewind(keep).map_err(EngineError)?;
        let h_dim = m.h_dim;
        m.pending_h
            .copy_from_slice(&m.hbuf[(keep - 1) * h_dim..keep * h_dim]);
        m.last_toks.truncate(keep);
        Ok(())
    }
    fn spec_max_depth(&self) -> usize {
        self.mtp.as_ref().map_or(0, |m| m.max_depth)
    }
    fn spec_set_depth(&mut self, depth: usize) {
        if let Some(m) = &mut self.mtp {
            m.depth = depth.clamp(1, m.max_depth);
        }
    }
    fn spec_counters(&self) -> (u64, u64) {
        self.mtp
            .as_ref()
            .map_or((0, 0), |m| (m.drafted, m.accepted))
    }
    fn set_cancel(&mut self, flag: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>) {
        self.ctx.set_abort(flag);
    }
    fn snapshot(&mut self) -> Result<Self::Snapshot> {
        self.flush_mtp_catchup()?;
        let (pos, rec) = self.ctx.save_recurrent();
        let mtp = self.mtp.as_ref().map(|m| (m.synced, m.pending_h.clone()));
        Ok(Qwen4Snapshot { pos, rec, mtp })
    }
    fn restore(&mut self, s: &Self::Snapshot) -> Result<()> {
        self.ctx
            .restore_recurrent(s.pos, &s.rec)
            .map_err(EngineError)?;
        if let (Some(m), Some((synced, h))) = (&mut self.mtp, &s.mtp) {
            m.pending_catchup = None;
            m.synced = *synced;
            if h.len() == m.h_dim {
                m.pending_h.copy_from_slice(h);
            }
        }
        Ok(())
    }
    fn snapshot_bytes(s: &Self::Snapshot) -> usize {
        s.rec.len() + s.mtp.as_ref().map_or(0, |(_, h)| h.len() * 4)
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
        if let Some(m) = &mut self.mtp {
            // Compact SSD prefix state does not carry blk.40 head KV; fall back to plain decode on restored prefixes.
            m.pending_catchup = None;
            m.synced = false;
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
