//! Explicitly enabled, single-flight CPU GGUF stages. Never mutate supervised KV.
use super::*;
use crate::fleet::{Capability, Greedy, Peer, Split};
use model::{engine::GgufWeights, mlx::LayerRange};
use oxe_mesh::{
    real::{serve_handoff, winner, Handoff},
    wire::{self, KvCodec, Network},
    Result,
};
use tokio::time::timeout;

pub(super) struct Worker {
    cap: Capability,
    path: PathBuf,
    bind: SocketAddr,
    driver: iroh::Endpoint,
    slot: Arc<Semaphore>,
    pub(super) decoding: AtomicBool,
}

impl Worker {
    pub(super) async fn new(spec: &str, cfg: &Config) -> Result<Self> {
        let (name, ip) = spec.rsplit_once('@').ok_or("expected MODEL@IP")?;
        let bind = SocketAddr::new(ip.parse()?, 0);
        let model = cfg.models.get(name).ok_or("unknown mesh model")?;
        if bind.ip().is_unspecified()
            || model.image()
            || model.audio_kind().is_some()
            || name.ends_with(":fast")
            || name.ends_with(":turbo")
        {
            return Err("expected explicit interface IP and strict GGUF base model".into());
        }
        let path = model.model.clone();
        let context = (model.context_window as usize).min(8448);
        let layers = GgufWeights::blocks(&path)?;
        let driver = wire::handoff_endpoint(&Network::Direct(bind)).await?;
        let weights = GgufWeights::open(&path, LayerRange::new(0, layers, layers), context)?;
        let mut stage = weights.stage()?;
        if context < 1024 || stage.desc().num_loops != 1 {
            return Err("unsupported mesh context or loop count".into());
        }
        let mut samples = Vec::new();
        for _ in 0..20 {
            let start = Instant::now();
            stage.prompt_tile(&[0; 16], &[], false)?;
            samples.push(start.elapsed().as_secs_f64());
        }
        samples.sort_by(f64::total_cmp);
        let mean = samples.iter().sum::<f64>() / samples.len() as f64;
        let d = stage.desc();
        let cap = Capability {
            model: name.into(),
            driver: driver.id().to_string(),
            identity: stage.weights().info.model_sha256.clone(),
            layers,
            context,
            kv_bytes_per_token: (4 * d.n_head_kv * d.head_dim * layers) as u64,
            activation_bytes_per_token: (4 * d.n_embd) as u64,
            prefill_tps: 16. / mean,
            p95_factor: (samples[18] / mean).max(1.),
        };
        Ok(Self {
            cap,
            path,
            bind,
            driver,
            slot: Arc::new(Semaphore::new(1)),
            decoding: AtomicBool::new(false),
        })
    }
    pub(super) fn matches_catalog(&self, cfg: &Config) -> bool {
        cfg.models.get(&self.cap.model).is_some_and(|m| {
            m.advertised
                && m.model == self.path
                && !m.image()
                && m.audio_kind().is_none()
                && (m.context_window as usize).min(8448) == self.cap.context
        })
    }
    pub(super) fn capability(&self) -> Option<&Capability> {
        (self.slot.available_permits() > 0).then_some(&self.cap)
    }
    pub(super) async fn handle(
        self: Arc<Self>,
        request: Request<Incoming>,
        host: Arc<Host>,
    ) -> Result<Value> {
        let path = request.uri().path().to_owned();
        if path == "/_local/mesh/probe" && request.method() == Method::GET {
            return Ok(json!("0".repeat(65536)));
        }
        let _permit = self.slot.clone().try_acquire_owned()?;
        if request.method() != Method::POST {
            return Err("expected POST".into());
        }
        let body = timeout(
            Duration::from_secs(3),
            http_body_util::Limited::new(request.into_body(), 128 * 1024).collect(),
        )
        .await??
        .to_bytes();
        // The lease outlives the HTTP response on helpers and client disconnects.
        let lease = timeout(Duration::from_millis(100), host.exclusive())
            .await?
            .map_err(|_| "busy")?;
        let operation = (_permit, Activity::new(&host, 1), lease);
        let c = &self.cap;
        let layers = c.layers;
        if path == "/_local/mesh/help" {
            let s: Split = serde_json::from_slice(&body)?;
            if s.identity != c.identity
                || s.mid >= layers
                || !(1024..=8192).contains(&s.tokens)
                || s.tokens > c.context
                || !matches!(s.chunk, 64 | 128 | 256)
            {
                return Err("invalid split".into());
            }
            let id = s.driver.parse()?;
            let ep = wire::handoff_endpoint(&Network::Direct(self.bind)).await?;
            let addr = ep
                .bound_sockets()
                .into_iter()
                .find(|a| a.ip() == self.bind.ip())
                .ok_or("missing bound interface")?;
            let response = json!({"id":ep.id().to_string(),"addr":addr});
            tokio::task::spawn_blocking(move || -> Result<()> {
                let _lease = operation;
                let weights = GgufWeights::open(
                    &self.path,
                    LayerRange::new(s.mid, layers, layers),
                    s.tokens,
                )?;
                let mut stage = weights.stage()?;
                let _peer = server::routing::begin_handoff();
                tokio::runtime::Handle::current()
                    .block_on(serve_handoff(&ep, id, &mut stage, s.mid, s.tokens))
            });
            return Ok(response);
        }
        if path != "/_local/mesh/decode" {
            return Err("unknown operation".into());
        }
        let (req, peer): (Greedy, Option<Peer>) = serde_json::from_slice(&body)?;
        if !req.valid(c) {
            return Err("unsupported completion".into());
        }
        tokio::task::spawn_blocking(move || {
            let _lease = operation;
            let result = self.decode(req, peer);
            self.decoding.store(false, Ordering::Release);
            result
        })
        .await?
    }

    fn decode(&self, req: Greedy, peer: Option<Peer>) -> Result<Value> {
        let layers = self.cap.layers;
        let weights = GgufWeights::open(
            &self.path,
            LayerRange::new(0, layers, layers),
            self.cap.context,
        )?;
        let mut stage = weights.stage()?;
        if stage.weights().info.model_sha256 != self.cap.identity
            || req
                .prompt
                .iter()
                .any(|&x| x as usize >= stage.desc().n_vocab)
        {
            return Err("invalid checkpoint or token".into());
        }
        let mut first = None;
        if let Some(p) = peer {
            let handoff = Handoff {
                streaming_kv: true,
                serial: false,
                mid: p.mid,
                chunk: p.chunk,
                link: Default::default(),
                codec: KvCodec::Raw,
            };
            let addr = iroh::EndpointAddr::new(p.id.parse()?).with_ip_addr(p.addr);
            let _peer = server::routing::begin_handoff();
            let result = tokio::runtime::Handle::current().block_on(async {
                timeout(
                    Duration::from_millis(p.budget_ms.min(120000)),
                    handoff.prefill_handoff(&self.driver, addr, &mut stage, &req.prompt),
                )
                .await
            });
            if let Ok(Ok((logits, stats))) = result {
                first = Some((logits, stats.fallback.is_none()));
            } else {
                drop(stage);
                stage = weights.stage()?;
            }
        }
        let (mut logits, shared) = if let Some(pair) = first {
            pair
        } else {
            let mut last = Vec::new();
            for tile in req.prompt.chunks(16) {
                let end = stage.pos() + tile.len() == req.prompt.len();
                let y = stage.prompt_tile(tile, &[], end)?;
                if end {
                    last = y[y.len() - stage.desc().n_vocab..].to_vec();
                }
            }
            (last, false)
        };
        self.decoding.store(true, Ordering::Release);
        let tok = tokenizer::Tokenizer::from_gguf(&self.path)?;
        let mut completion = Completion::default();
        for i in 0..req.max_tokens {
            let next = winner(&logits);
            completion.record(next, tok.is_eog(next));
            if completion.stopped {
                break;
            }
            if i + 1 < req.max_tokens {
                logits = stage.tokens(&[next])?;
            }
        }
        let response = completion.response(
            &req.model,
            req.prompt.len(),
            tok.decode(&completion.ids, false),
        );
        Ok(json!({"shared": shared, "response": response}))
    }
}

#[derive(Default)]
struct Completion {
    ids: Vec<u32>,
    n_decoded: usize,
    stopped: bool,
}

impl Completion {
    // EOG counts toward usage but never appears in the decoded text.
    fn record(&mut self, token: u32, is_eog: bool) {
        self.n_decoded += 1;
        self.stopped = is_eog;
        if !is_eog {
            self.ids.push(token);
        }
    }

    fn response(&self, model: &str, prompt_tokens: usize, text: String) -> Value {
        json!({
            "id": format!("cmpl-{}", &server::api::random_hex()[..24]),
            "object": "text_completion",
            "created": server::api::now_secs(),
            "model": model,
            "choices": [{
                "index": 0,
                "text": text,
                "finish_reason": if self.stopped { "stop" } else { "length" },
                "logprobs": null
            }],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": self.n_decoded,
                "total_tokens": prompt_tokens + self.n_decoded
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_has_unique_id_and_creation_time() {
        let mut completion = Completion::default();
        completion.record(42, false);
        let before = server::api::now_secs();
        let response = completion.response("model", 3, "hello".into());
        let created = response["created"].as_u64().unwrap();
        assert!((before..=server::api::now_secs()).contains(&created));
        let id = response["id"]
            .as_str()
            .unwrap()
            .strip_prefix("cmpl-")
            .unwrap();
        assert_eq!(id.len(), 24);
        assert!(id.bytes().all(|b| b.is_ascii_hexdigit()));
        assert_ne!(
            response["id"],
            completion.response("model", 3, "hello".into())["id"]
        );
        assert_eq!(response["choices"][0]["finish_reason"], "length");
        assert_eq!(response["usage"]["completion_tokens"], 1);
    }

    #[test]
    fn usage_counts_eog_even_when_it_is_the_first_token() {
        for visible in [vec![], vec![42, 43]] {
            let mut completion = Completion::default();
            for &token in &visible {
                completion.record(token, false);
            }
            completion.record(99, true);
            assert_eq!(completion.ids, visible);
            let response = completion.response("model", 3, String::new());
            assert_eq!(response["choices"][0]["finish_reason"], "stop");
            assert_eq!(response["usage"]["completion_tokens"], visible.len() + 1);
            assert_eq!(response["usage"]["total_tokens"], 3 + visible.len() + 1);
        }
    }
}
