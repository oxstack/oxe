//! One owner thread keeps the model, borrowed views, pinned pool and causal
//! state together. A bounded rendezvous never queues unbounded logits or KV.
use crate::engine::{Engine, EngineError, Result};
use qwen4exp::{
    fitq_admission::{FitqAdmissionEstimate, FitqExpertResidency},
    fitq_experts::{quiet_pool, CpuTeam, Executor},
    fitq_model::FitqModel,
    FitqQwen4Engine,
};
use std::{
    io,
    path::Path,
    sync::mpsc::{sync_channel, Receiver, SyncSender},
};

struct Batch {
    reset: bool,
    tokens: Vec<u32>,
}
pub struct Native {
    tx: SyncSender<Batch>,
    rx: Receiver<io::Result<Vec<f32>>>,
    ctx: usize,
    vocab: usize,
    tokens: Vec<u32>,
    logits: Vec<f32>,
}
fn stopped() -> EngineError {
    EngineError("FITQ inference thread stopped".into())
}
impl Native {
    pub fn open(
        path: &Path,
        ctx: usize,
        threads: usize,
        mode: FitqExpertResidency,
        preverified: bool,
    ) -> io::Result<Self> {
        let path = path.to_owned();
        Self::launch(ctx, 248320, move |requests, replies| {
            let model = if preverified {
                FitqModel::open_preverified(&path, true)?
            } else {
                FitqModel::open(&path, true)?
            };
            if !(1..=1 << 20).contains(&ctx) {
                return Err(io::Error::other("invalid FITQ context"));
            }
            let plan = FitqAdmissionEstimate::new(
                model.active_weights()?,
                mode,
                ctx.next_multiple_of(2048) as u64,
                2 << 30,
                false,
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
            let mut session = FitqQwen4Engine::new(&views, mode, prior.as_deref(), false)?;
            session.set_context(ctx, plan.kv)?;
            let pool = quiet_pool(threads)?;
            let team = CpuTeam::new(&pool)?;
            run(
                requests,
                replies,
                &mut session,
                &mut Executor::CpuTeam(&team),
            );
            Ok(())
        })
    }
    fn launch(
        ctx: usize,
        vocab: usize,
        start: impl FnOnce(Receiver<Batch>, &SyncSender<io::Result<Vec<f32>>>) -> io::Result<()>
            + Send
            + 'static,
    ) -> io::Result<Self> {
        let (tx, requests) = sync_channel(0);
        let (replies, rx) = sync_channel(0);
        std::thread::Builder::new()
            .name("fitq-text".into())
            .spawn(move || {
                if let Err(e) = start(requests, &replies) {
                    let _ = replies.send(Err(e));
                }
            })?;
        rx.recv().map_err(io::Error::other)??;
        Ok(Self {
            tx,
            rx,
            ctx,
            vocab,
            tokens: vec![],
            logits: vec![],
        })
    }
}
fn run(
    requests: Receiver<Batch>,
    replies: &SyncSender<io::Result<Vec<f32>>>,
    session: &mut FitqQwen4Engine<'_>,
    exec: &mut Executor<'_, '_>,
) {
    if replies.send(Ok(vec![])).is_err() {
        return;
    }
    for batch in requests {
        if batch.reset {
            session.reset();
        }
        if replies.send(session.prefill(exec, &batch.tokens)).is_err() {
            break;
        }
    }
}
impl Engine for Native {
    type Snapshot = Vec<u32>;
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
        self.tokens.clear();
        self.logits.clear();
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty() || tokens.len() > 2048 || tokens.len() > self.ctx - self.tokens.len() {
            return Err(EngineError("invalid FITQ batch".into()));
        }
        self.tx
            .send(Batch {
                reset: self.tokens.is_empty(),
                tokens: tokens.to_vec(),
            })
            .map_err(|_| stopped())?;
        self.logits = self.rx.recv().map_err(|_| stopped())?.map_err(|e| {
            self.reset();
            EngineError(e.to_string())
        })?;
        self.tokens.extend_from_slice(tokens);
        Ok(&self.logits)
    }
    // No disk state identity: snapshots are replay-only on the same engine.
    fn snapshot(&mut self) -> Result<Self::Snapshot> {
        Ok(self.tokens.clone())
    }
    fn snapshot_bytes(s: &Self::Snapshot) -> usize {
        s.len() * 4
    }
    fn restore(&mut self, s: &Self::Snapshot) -> Result<()> {
        self.reset();
        for chunk in s.chunks(2048) {
            self.prefill(chunk)?;
        }
        Ok(())
    }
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
            replies.send(Ok(vec![])).unwrap();
            for (i, reset) in [true, false, true].into_iter().enumerate() {
                assert_eq!(requests.recv().unwrap().reset, reset);
                replies
                    .send(if i == 1 {
                        Err(io::Error::other("failed prefill"))
                    } else {
                        Ok(vec![1.])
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
            run(requests, replies, &mut session, &mut Executor::Cpu);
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
