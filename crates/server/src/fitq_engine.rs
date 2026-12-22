//! One owner thread keeps the model, borrowed views, pinned pool and causal
//! state together. A bounded rendezvous never queues unbounded logits or KV.
use crate::engine::{Engine, EngineError, Result};
use qwen4exp::{
    fitq_admission::{FitqAdmissionEstimate, FitqExpertResidency},
    fitq_experts::{CpuTeam, Executor},
    fitq_model::FitqModel,
    FitqQwen4Engine,
};
use std::{
    io,
    path::Path,
    sync::mpsc::{sync_channel, Receiver, SyncSender},
};

enum Op {
    Prompt(bool),
    Decode,
    Greedy(usize),
    VerifyOne,
    Sample(f64, [f64; 3]),
}
enum Output {
    Ready(bool),
    Row(Vec<f32>),
    Tokens(Vec<u32>),
    Verified(u32, bool),
}
type Replies = SyncSender<io::Result<Output>>;
struct Batch {
    op: Op,
    reset: bool,
    tokens: Vec<u32>,
}
pub struct Native {
    tx: Option<SyncSender<Batch>>,
    owner: Option<std::thread::JoinHandle<()>>,
    accelerated: bool,
    qfloat: bool,
    max_depth: usize,
    depth: usize,
    spec_start: usize,
    counters: (u64, u64),
    chunks: Vec<usize>,
    rx: Receiver<io::Result<Output>>,
    ctx: usize,
    vocab: usize,
    tokens: Vec<u32>,
    logits: Vec<f32>,
}
fn stopped() -> EngineError {
    EngineError("FITQ inference thread stopped".into())
}
// Both hybrid executors require direct access to resident expert rows.
fn hybrid_backend(
    mode: FitqExpertResidency,
    backend: Option<&'static str>,
) -> io::Result<Option<&'static str>> {
    match (mode, backend) {
        (FitqExpertResidency::Streamed { .. }, Some("auto")) => Ok(None),
        (FitqExpertResidency::Streamed { .. }, Some(_)) => Err(io::Error::other(
            "FITQ hybrid prefill requires resident experts. Remove --streamed-experts or use --oxe-npu-prefill none",
        )),
        _ => Ok(backend),
    }
}
#[test]
fn streamed_prefill_resolves_before_loading() {
    let mode = FitqExpertResidency::Streamed { hot_bytes: 1 << 30 };
    assert_eq!(hybrid_backend(mode, Some("auto")).unwrap(), None);
    assert!(hybrid_backend(mode, Some("device")).is_err());
    assert!(hybrid_backend(mode, Some("emu")).is_err());
}
impl Native {
    pub fn open(
        path: &Path,
        ctx: usize,
        threads: (Option<usize>, Option<usize>),
        mode: FitqExpertResidency,
        preverified: bool,
        depth: usize,
        backend: Option<&'static str>,
    ) -> io::Result<Self> {
        if depth > 5 {
            return Err(io::Error::other("FITQ MTP depth exceeds five"));
        }
        let backend = hybrid_backend(mode, backend)?;
        let path = path.to_owned();
        let mtp = depth > 0;
        let mut native = Self::launch(ctx, 248320, move |requests, replies| {
            let model = if preverified {
                FitqModel::open_preverified(&path, !mtp)?
            } else {
                FitqModel::open(&path, !mtp)?
            };
            if !(1..=1 << 20).contains(&ctx) {
                return Err(io::Error::other("invalid FITQ context"));
            }
            let extra = if mtp {
                896 * ctx.next_multiple_of(2048) as u64
            } else {
                0
            };
            let plan = FitqAdmissionEstimate::new(
                model.active_weights()?,
                mode,
                ctx.next_multiple_of(2048) as u64,
                (2 << 30) + extra + if mtp { 68 << 20 } else { 0 },
                backend.is_some(),
            )?;
            plan.admit(
                qwen4exp::pf_plan::mem_available_bytes()
                    .and_then(crate::cache::launch_available_memory)
                    .ok_or_else(|| io::Error::other("missing FITQ memory budget"))?,
            )?;
            let views = model.load()?;
            let prior = if mode == FitqExpertResidency::Resident {
                None
            } else {
                model.reply_prior()?
            };
            let mut session = FitqQwen4Engine::new(&views, mode, prior.as_deref(), mtp)?;
            session.set_context(ctx, plan.kv + extra)?;
            if mtp && discover_head(&path, &mut session) {
                eprintln!("FITQ validated FQSV2561 reranking head");
            }
            let data = sched::placement::read_cpu_tree(Path::new("/sys/devices/system/cpu"))?;
            let (decode, prefill) = sched::placement::fitq_pools(
                &data,
                &sched::online_allowed_cpus(),
                threads.0,
                threads.1,
            )
            .map_err(|e| io::Error::other(e.to_string()))?;
            eprintln!("FITQ decode={decode:?} prefill={prefill:?} depth={depth}");
            let spin = std::time::Duration::from_millis(2);
            let dp = sched::Pool::new(&decode, spin)?;
            let pp = sched::Pool::new(&prefill, spin)?;
            let dt = CpuTeam::new(&dp)?;
            let pt = CpuTeam::new(&pp)?;
            let cpu = Executor::CpuTeam(&dt);
            let prompt = Executor::CpuTeam(&pt);
            #[cfg(feature = "npu-prefill")]
            if let Some(kind) = backend {
                use oxn::fitq::Staging;
                use qwen4exp::fitq_npu_prefill::CAPACITY;
                let mut emu;
                #[cfg(feature = "npu-device")]
                let mut device = None;
                let stage = match kind {
                    "emu" => {
                        emu = oxn::emu::Emu::new(8 << 20, 1);
                        Staging::new(&mut emu, CAPACITY)
                    }
                    #[cfg(feature = "npu-device")]
                    "auto" | "device" => match oxn::device::Device::open(1) {
                        Ok(d) => Staging::new(device.insert(d), CAPACITY),
                        Err(e) => Err(e),
                    },
                    _ => Err("FITQ device support unavailable".into()),
                };
                match stage {
                    Ok(stage) => {
                        eprintln!("FITQ active prefill backend {kind}");
                        run(
                            requests,
                            replies,
                            &mut session,
                            cpu,
                            prompt,
                            Some((&pt, stage)),
                            mtp,
                        );
                        return Ok(());
                    }
                    Err(e) if kind == "auto" => eprintln!("FITQ CPU fallback: {e}"),
                    Err(e) => return Err(io::Error::other(e)),
                }
            }
            run(
                requests,
                replies,
                &mut session,
                cpu,
                prompt,
                #[cfg(feature = "npu-prefill")]
                None,
                mtp,
            );
            Ok(())
        })?;
        native.max_depth = depth;
        native.depth = depth;
        Ok(native)
    }
    fn launch(
        ctx: usize,
        vocab: usize,
        start: impl FnOnce(Receiver<Batch>, &Replies) -> io::Result<()> + Send + 'static,
    ) -> io::Result<Self> {
        let (tx, requests) = sync_channel(0);
        let (replies, rx) = sync_channel(0);
        let owner = std::thread::Builder::new()
            .name("fitq-text".into())
            .spawn(move || {
                if let Err(e) = start(requests, &replies) {
                    let _ = replies.send(Err(e));
                }
            })?;
        let Output::Ready(accelerated) = rx.recv().map_err(io::Error::other)?? else {
            return Err(io::Error::other("FITQ startup failed"));
        };
        Ok(Self {
            tx: Some(tx),
            owner: Some(owner),
            accelerated,
            qfloat: false,
            max_depth: 0,
            depth: 0,
            spec_start: 0,
            counters: (0, 0),
            chunks: vec![],
            rx,
            ctx,
            vocab,
            tokens: vec![],
            logits: vec![],
        })
    }
    fn request(&mut self, op: Op, tokens: &[u32]) -> Result<Output> {
        self.tx
            .as_ref()
            .ok_or_else(stopped)?
            .send(Batch {
                op,
                reset: self.tokens.is_empty(),
                tokens: tokens.to_vec(),
            })
            .map_err(|_| stopped())?;
        let out = self.rx.recv().map_err(|_| stopped())?.map_err(|e| {
            self.reset();
            EngineError(e.to_string())
        })?;
        self.tokens.extend_from_slice(tokens);
        Ok(out)
    }
    fn row(&mut self, op: Op, tokens: &[u32]) -> Result<&[f32]> {
        let Output::Row(row) = self.request(op, tokens)? else {
            return Err(stopped());
        };
        self.logits = row;
        Ok(&self.logits)
    }
    fn replay(&mut self, tokens: &[u32], chunks: &[usize]) -> Result<()> {
        self.reset();
        for &end in chunks {
            self.prefill(&tokens[self.tokens.len()..end])?;
        }
        for &t in &tokens[self.tokens.len()..] {
            self.decode(t)?;
        }
        Ok(())
    }
}
impl Drop for Native {
    fn drop(&mut self) {
        self.stop();
    }
}
impl Native {
    fn stop(&mut self) {
        self.tx.take();
        if let Some(owner) = self.owner.take() {
            let _ = owner.join();
        }
    }
}

// The engine validates the length, magic, payload SHA-256 and lm_head
// digest before installing any candidate. Bound work in shared directories.
fn discover_head(dir: &Path, session: &mut FitqQwen4Engine<'_>) -> bool {
    for root in [Some(dir), dir.parent()].into_iter().flatten() {
        let canonical = root.join("lm_head.svd256.fqsv");
        if canonical.is_file() && session.load_draft_head(&canonical, true).is_ok() {
            return true;
        }
        if let Ok(entries) = std::fs::read_dir(root) {
            for entry in entries
                .flatten()
                .filter(|e| {
                    e.path().extension().is_some_and(|x| x == "fqsv")
                        && e.path() != canonical
                        && e.file_type().is_ok_and(|t| t.is_file())
                })
                .take(16)
            {
                if session.load_draft_head(&entry.path(), true).is_ok() {
                    return true;
                }
            }
        }
    }
    false
}

fn run<'a>(
    requests: Receiver<Batch>,
    replies: &Replies,
    session: &mut FitqQwen4Engine<'_>,
    mut cpu: Executor<'_, '_>,
    mut prompt: Executor<'_, '_>,
    #[cfg(feature = "npu-prefill")] mut npu: Option<(&CpuTeam<'a>, oxn::fitq::Staging<'a>)>,
    mtp: bool,
) {
    #[cfg(feature = "npu-prefill")]
    let active = npu.is_some();
    #[cfg(not(feature = "npu-prefill"))]
    let active = false;
    if replies.send(Ok(Output::Ready(active))).is_err() {
        return;
    }
    #[cfg(feature = "npu-prefill")]
    let mut min_n = 512;
    for batch in requests {
        if batch.reset {
            session.reset();
        }
        let tokens = &batch.tokens;
        let result = (|| {
            Ok(match batch.op {
                Op::Prompt(fast) => {
                    #[cfg(feature = "npu-prefill")]
                    if let Some((team, stage)) = &mut npu {
                        if fast {
                            if batch.reset {
                                min_n = if tokens.len() == 1024 { 1024 } else { 512 };
                                session
                                    .set_routed_stripes(tokens.len().div_ceil(32).clamp(8, 64))?;
                            }
                            return session
                                .prefill(&mut Executor::HybridQFloat(team, stage, min_n), tokens)
                                .map(Output::Row);
                        }
                        // Recursive MTP accepts only an Oryon prefill identity.
                        if !mtp {
                            return session
                                .prefill(&mut Executor::Hybrid(team, stage), tokens)
                                .map(Output::Row);
                        }
                    }
                    let _ = (fast, mtp);
                    Output::Row(session.prefill(&mut prompt, tokens)?)
                }
                Op::Decode => Output::Row(session.prefill(&mut cpu, tokens)?),
                Op::Greedy(k) => {
                    Output::Tokens(session.speculative_step_with(&mut cpu, tokens[0], k)?)
                }
                Op::VerifyOne => {
                    let (winner, matched) = session.verified_step_with(&mut cpu, tokens[0])?;
                    Output::Verified(winner as u32, matched)
                }
                Op::Sample(t, draws) => {
                    Output::Tokens(vec![session.sampled_step(tokens[0], t, draws)? as u32])
                }
            })
        })();
        if replies.send(result).is_err() {
            break;
        }
    }
    #[cfg(feature = "npu-prefill")]
    if active {
        let [calls, experts, rows] = qwen4exp::fitq_experts::take_fused_counts();
        eprintln!("FITQ fused_commands={calls} fused_experts={experts} fused_rows={rows}");
    }
}

#[derive(Clone)]
pub struct Snapshot {
    spec_start: usize,
    qfloat: bool,
    tokens: Vec<u32>,
    chunks: Vec<usize>,
}
impl Engine for Native {
    type Snapshot = Snapshot;
    fn release_accelerators(&mut self) {
        // SIGTERM exits the process without running Drop. Disconnect first,
        // then wait for staging and the device to be destroyed by their owner.
        self.stop()
    }
    fn spec_budget(&self, predict: i64, decoded: usize) -> usize {
        usize::try_from(predict)
            .unwrap_or(usize::MAX)
            .saturating_sub(decoded.saturating_add(1))
    }
    fn prepare_request_mode(&mut self, mode: crate::engine::FastMode) -> Result<()> {
        let fast = self.accelerated && mode.is_fast();
        if fast != self.qfloat {
            self.reset();
            self.qfloat = fast;
        }
        Ok(())
    }
    fn prepare_fast_experts(&mut self, _: crate::engine::FastMode) -> Result<bool> {
        Ok(self.qfloat)
    }
    fn arith_id(&self) -> String {
        if self.qfloat {
            "fitq2-qfloat-balanced-v1"
        } else if self.accelerated && self.max_depth == 0 {
            "fitq2-hybrid-a8"
        } else {
            "fitq2-oryon-a8"
        }
        .into()
    }
    fn n_ctx(&self) -> usize {
        self.ctx
    }
    fn n_vocab(&self) -> usize {
        self.vocab
    }
    fn n_past(&self) -> usize {
        self.tokens.len()
    }
    fn prefill_limit(&self) -> usize {
        2048
    }
    fn reset(&mut self) {
        self.chunks.clear();
        self.tokens.clear();
        self.logits.clear();
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty() || tokens.len() > 2048 || tokens.len() > self.ctx - self.tokens.len() {
            return Err(EngineError("invalid FITQ batch".into()));
        }
        self.row(Op::Prompt(self.qfloat), tokens)?;
        self.chunks.push(self.tokens.len());
        Ok(&self.logits)
    }
    fn decode(&mut self, token: u32) -> Result<&[f32]> {
        self.row(Op::Decode, &[token])
    }
    fn spec_max_depth(&self) -> usize {
        self.max_depth
    }
    fn spec_set_depth(&mut self, n: usize) {
        self.depth = n.min(self.max_depth)
    }
    fn spec_counters(&self) -> (u64, u64) {
        self.counters
    }
    fn decode_spec_argmax(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        let k = self
            .depth
            .min(self.ctx.saturating_sub(self.tokens.len() + 1));
        if k == 0 {
            return Ok(None);
        }
        self.spec_start = self.tokens.len();
        if self.qfloat {
            let Output::Verified(winner, matched) = self.request(Op::VerifyOne, &[token])? else {
                return Err(stopped());
            };
            self.counters.0 += 1;
            self.counters.1 += u64::from(matched);
            return Ok(Some((vec![], vec![winner])));
        }
        let Output::Tokens(ids) = self.request(Op::Greedy(k), &[token])? else {
            return Err(stopped());
        };
        let extra = &ids[..ids.len() - 1];
        self.tokens.extend_from_slice(extra);
        self.counters.0 += k as u64;
        self.counters.1 += extra.len() as u64;
        Ok(Some((extra.to_vec(), ids)))
    }
    fn spec_rewind(&mut self, keep: usize) -> Result<()> {
        let end = self
            .spec_start
            .checked_add(keep)
            .filter(|&n| n <= self.tokens.len() && n >= self.chunks.last().copied().unwrap_or(0))
            .ok_or_else(|| EngineError("invalid FITQ rewind".into()))?;
        if end < self.tokens.len() {
            let t = self.tokens[..end].to_vec();
            self.replay(&t, &self.chunks.clone())?;
        }
        Ok(())
    }
    fn sample_verified_tree(
        &mut self,
        token: u32,
        retain: bool,
        sampler: &mut crate::sampling::Sampler,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        // The native rejection sampler handles full softmax only. Keep the
        // ordinary target row for filters, penalties and logprob consumers.
        let p = &sampler.p;
        if retain
            || self.depth == 0
            || p.adjusts_logits()
            || p.top_k > 0
            || p.top_p < 1.
            || p.min_p > 0.
            || p.temperature <= 0.
        {
            return Ok(None);
        }
        let t = f64::from(p.temperature);
        self.spec_start = self.tokens.len();
        let Output::Tokens(ids) = self.request(Op::Sample(t, sampler.fitq_draws()), &[token])?
        else {
            return Err(stopped());
        };
        sampler.accept(ids[0]);
        Ok(Some((ids, vec![vec![]])))
    }
    fn snapshot(&mut self) -> Result<Snapshot> {
        Ok(Snapshot {
            spec_start: self.spec_start,
            tokens: self.tokens.clone(),
            chunks: self.chunks.clone(),
            qfloat: self.qfloat,
        })
    }
    fn snapshot_bytes(s: &Snapshot) -> usize {
        s.tokens.len() * 4 + s.chunks.len() * size_of::<usize>()
    }
    fn restore(&mut self, s: &Snapshot) -> Result<()> {
        if self.qfloat != s.qfloat {
            return Err(EngineError("FITQ prefill identity mismatch".into()));
        }
        self.spec_start = s.spec_start;
        self.replay(&s.tokens, &s.chunks)
    }
}

#[test]
fn fitq_verified_bonus_and_rewind() {
    let mut engine = Native::launch(16, 8, |requests, replies| {
        replies.send(Ok(Output::Ready(false))).unwrap();
        for batch in requests {
            let reply = match batch.op {
                Op::Prompt(false) => {
                    assert!(batch.reset);
                    assert_eq!(batch.tokens, [0, 1]);
                    Output::Row(vec![0.; 8])
                }
                Op::Greedy(3) => {
                    assert_eq!(batch.tokens, [2]);
                    Output::Tokens(vec![3, 4, 5])
                }
                Op::Decode => Output::Row(vec![0.; 8]),
                Op::Sample(_, _) => Output::Tokens(vec![6]),
                _ => panic!("unexpected operation"),
            };
            replies.send(Ok(reply)).unwrap();
        }
        Ok(())
    })
    .unwrap();
    engine.max_depth = 5;
    engine.spec_set_depth(3);
    engine.prefill(&[0, 1]).unwrap();
    assert_eq!(
        engine.decode_spec_argmax(2).unwrap(),
        Some((vec![3, 4], vec![3, 4, 5]))
    );
    assert_eq!(engine.tokens, [0, 1, 2, 3, 4]);
    engine.spec_rewind(2).unwrap();
    assert_eq!(engine.tokens, [0, 1, 2, 3]);
    let mut sampler = crate::sampling::Sampler::new(Default::default());
    assert!(engine
        .sample_verified_tree(4, false, &mut sampler)
        .unwrap()
        .is_none());
    assert_eq!(engine.n_past(), 4);
    sampler.p.top_k = 0;
    sampler.p.top_p = 1.;
    sampler.p.min_p = 0.;
    assert_eq!(
        engine
            .sample_verified_tree(4, false, &mut sampler)
            .unwrap()
            .unwrap()
            .0,
        [6]
    );
    assert_eq!(engine.tokens, [0, 1, 2, 3, 4]);
    engine.release_accelerators();
    assert!(engine.owner.is_none());
}

#[test]
fn fitq_identity_isolation() {
    use crate::engine::{FastConfig, FastMode};
    let mut engine = Native::launch(16, 1, |requests, replies| {
        replies.send(Ok(Output::Ready(true))).unwrap();
        for batch in requests {
            assert!(batch.reset);
            replies.send(Ok(Output::Row(vec![1.]))).unwrap();
        }
        Ok(())
    })
    .unwrap();
    engine.prefill(&[0]).unwrap();
    let strict = engine.snapshot().unwrap();
    let strict_id = engine.arith_id();
    engine
        .prepare_request_mode(FastMode::NearLossless(FastConfig::default_near_lossless()))
        .unwrap();
    assert_eq!(engine.n_past(), 0);
    assert_ne!(strict_id, engine.arith_id());
    assert!(engine.restore(&strict).is_err());
    engine.prefill(&[0]).unwrap();
    let fast = engine.snapshot().unwrap();
    engine.prepare_request_mode(FastMode::Strict).unwrap();
    assert!(engine.restore(&fast).is_err());
    assert_eq!(engine.n_past(), 0);
}

#[cfg(all(test, feature = "fitq-testkit"))]
mod tests {
    use super::*;
    use crate::{
        generate::Worker,
        service::{Config, State},
    };
    use qwen4exp::fitq_engine::testkit;
    use std::{
        collections::HashMap,
        io::{Read, Write},
        sync::Arc,
        time::Duration,
    };
    use tokenizer::gguf_meta::Meta;

    #[test]
    fn failed_prefill_resets_next_batch() {
        let mut engine = Native::launch(16, 1, |requests, replies| {
            replies.send(Ok(Output::Ready(false))).unwrap();
            for (i, reset) in [true, false, true].into_iter().enumerate() {
                assert_eq!(requests.recv().unwrap().reset, reset);
                replies
                    .send(if i == 1 {
                        Err(io::Error::other("failed prefill"))
                    } else {
                        Ok(Output::Row(vec![1.]))
                    })
                    .unwrap();
            }
            Ok(())
        })
        .unwrap();
        engine.prefill(&[0]).unwrap();
        assert!(engine.prefill(&[0]).is_err());
        assert_eq!(engine.n_past(), 0);
        assert!(engine.logits.is_empty());
        assert_eq!(engine.prefill(&[0]).unwrap(), &[1.]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_fitq_http() {
        let dir = tempfile::tempdir().unwrap();
        testkit::write(dir.path());
        let path = dir.path().to_owned();
        let eng = Native::launch(256, 128, move |requests, replies| {
            let model = FitqModel::open(&path, false)?;
            let views = model.load()?;
            let mut session = testkit::session(&views)?;
            run(
                requests,
                replies,
                &mut session,
                Executor::Cpu,
                Executor::Cpu,
                #[cfg(feature = "npu-prefill")]
                None,
                false,
            );
            Ok(())
        })
        .unwrap();
        let chars = tokenizer::unicode::byte_to_cpt_table();
        let tok = tokenizer::Tokenizer::from_metadata(&HashMap::from([
            ("tokenizer.ggml.model".into(), Meta::Str("gpt2".into())),
            ("tokenizer.ggml.pre".into(), Meta::Str("qwen4".into())),
            (
                "tokenizer.ggml.tokens".into(),
                Meta::Array(
                    chars[..128]
                        .iter()
                        .map(|c| Meta::Str(c.to_string()))
                        .collect(),
                ),
            ),
            ("tokenizer.ggml.merges".into(), Meta::Array(vec![])),
            ("tokenizer.ggml.eos_token_id".into(), Meta::Int(0)),
            (
                "tokenizer.chat_template".into(),
                Meta::Str(qwen4exp::fitq_tokenizer::CHAT.into()),
            ),
        ]))
        .unwrap();
        let cfg = Config {
            model_name: "fitq-mini".into(),
            fast_alias: None,
            model_path: "mini".into(),
            chat_opts: Default::default(),
            fingerprint: "fitq-test".into(),
            slots: true,
            idle_reprefill: false,
            engine_status: None,
        };
        let st = Arc::new(State::new(cfg, tok, Worker::new(eng, 0)).unwrap());
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(crate::http::serve(st, listener));
        let call = |route: &str, body: &str| {
            let mut sock = std::net::TcpStream::connect(addr).unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(30)))
                .unwrap();
            let method = if body.is_empty() { "GET" } else { "POST" };
            write!(sock,"{method} {route} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
            let mut reply = String::new();
            sock.read_to_string(&mut reply).unwrap();
            assert!(reply.starts_with("HTTP/1.1 200"), "{reply}");
            reply
        };
        call("/health", "");
        assert!(call("/v1/models", "").contains("fitq-mini"));
        for stream in [false, true] {
            let body = serde_json::json!({"model":"fitq-mini","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":2,"stream":stream});
            let reply = call("/v1/chat/completions", &body.to_string());
            assert!(
                reply.contains(if stream { "[DONE]" } else { "\"choices\"" }),
                "{reply}"
            );
        }
        task.abort();
    }
}
