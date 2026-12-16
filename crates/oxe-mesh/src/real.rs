//! Strict, greedy MLX and GGUF inference. Each authenticated stream owns fresh shard KV.
use crate::{
    codec::Codec,
    coordinator::{Link, Peer},
    wire::{self, LayerShardBackend, Op, Plan, Worker, DEADLINE},
    Result,
};
use iroh::{Endpoint, EndpointAddr, EndpointId};
use model::engine::GgufWeights;
use model::mlx::{LayerRange, LayerShard};
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::{io::Read, ops::Range, path::Path, time::Instant};
use tokio::time::timeout;

pub const CONTEXT: usize = 512;
// PREPARE ceiling for packed weights and KV. The engine also admits against
// local available memory and reserves scratch and OS headroom before loading.
const GGUF_BUDGET: usize = 32usize << 30;
#[derive(Clone, Debug, Serialize)]
pub struct Memory {
    pub layers: Range<usize>,
    pub weights: u64,
    pub layer_weights: usize,
    pub kv_per_token: usize,
    pub kv_allocated: usize,
}
pub fn winner(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .reduce(|a, b| if b.1 > a.1 { b } else { a })
        .unwrap()
        .0 as u32
}
enum Backend {
    Mlx(Box<LayerShard>),
    Gguf(GgufWorker),
}
enum Request {
    Tokens(Vec<u32>),
    Hidden(Vec<f32>),
    Rewind(usize),
}
struct GgufWorker {
    tx: std::sync::mpsc::SyncSender<Request>,
    rx: std::sync::mpsc::Receiver<Result<(usize, Vec<f32>)>>,
    pos: usize,
}
impl GgufWorker {
    fn call(&mut self, request: Request) -> Result<Vec<f32>> {
        self.tx.send(request)?;
        let (pos, out) = self.rx.recv()??;
        self.pos = pos;
        Ok(out)
    }
}
pub struct ModelStage {
    backend: Backend,
    range: LayerRange,
    total: usize,
    width: usize,
    vocab: usize,
    passes: usize,
    memory: Memory,
    fingerprint: String,
    prepare_tokenizer: String,
    // Token-ID-only runs can use checkpoints without a supported tokenizer.
    tokenizer: Result<TokenizerIdentity>,
    greedy: bool,
}
pub fn is_gguf(path: &Path) -> bool {
    path.is_file()
        && path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}
fn digest(path: &Path) -> Result<String> {
    let mut hash = Sha256::new();
    std::io::copy(&mut std::fs::File::open(path)?, &mut hash)?;
    Ok(format!("{:x}", hash.finalize()))
}
#[derive(PartialEq, Eq)]
struct TokenizerIdentity {
    vocab: usize,
    digest: [u8; 32],
}

// Drafts consume target IDs directly. Hash the ordered vocabulary, independent
// of checkpoint weights, chat templates, JSON serialization and merge ranks.
fn tokenizer_identity(path: &Path) -> Result<TokenizerIdentity> {
    use tokenizer::{attr, PreType, Tokenizer};
    let t = Tokenizer::from_gguf(path)?;
    let vocab = t.n_vocab();
    let mut hash = Sha256::new();
    let count = u32::try_from(vocab)?;
    hash.update(count.to_le_bytes());
    // SPM and byte-level BPE decode the same spelling differently.
    hash.update([
        (t.pre_type() == PreType::Spm) as u8,
        t.add_bos as u8,
        t.add_eos as u8,
    ]);
    for special in [t.bos, t.eos, t.eot, t.pad] {
        hash.update(special.unwrap_or(u32::MAX).to_le_bytes());
    }
    for id in 0..count {
        let text = t.token_text(id).ok_or("missing token")?;
        hash.update((text.len() as u64).to_le_bytes());
        hash.update(text.as_bytes());
        // HF represents GGUF unknown tokens as added special tokens.
        let kind = match t.token_attr(id) {
            attr::UNKNOWN => attr::CONTROL,
            other => other,
        };
        hash.update(kind.to_le_bytes());
        hash.update([t.is_eog(id) as u8]);
    }
    Ok(TokenizerIdentity {
        vocab,
        digest: hash.finalize().into(),
    })
}
pub fn layer_count(path: &Path) -> Result<usize> {
    if is_gguf(path) {
        return Ok(GgufWeights::blocks(path)?);
    }
    let config: serde_json::Value =
        serde_json::from_reader(std::fs::File::open(path.join("config.json"))?.take(1 << 20))?;
    let v = config.get("text_config").unwrap_or(&config);
    Ok(v["num_hidden_layers"]
        .as_u64()
        .filter(|n| (1..=256).contains(n))
        .ok_or("invalid layer count")? as usize)
}
impl ModelStage {
    pub fn open(path: &Path, layers: Range<usize>, greedy: bool) -> Result<Self> {
        let range = LayerRange::new(layers.start, layers.end, layer_count(path)?);
        // Only the driver needs to interpret token IDs. Workers authenticate
        // the original checkpoint bytes without expanding the vocabulary.
        let tokenizer = if range.has_embed {
            tokenizer_identity(path)
        } else {
            Err("edge draft requires an embedding stage".into())
        };
        if is_gguf(path) {
            return Self::gguf(path, range, greedy, tokenizer);
        }
        let shard = LayerShard::open(path, range, CONTEXT)?;
        if wire::frame_rows(shard.width()) < 16 || wire::frame_rows(shard.vocab()) == 0 {
            return Err("unsupported mesh dimensions".into());
        }
        let mut hash = Sha256::new();
        hash.update(digest(&path.join("config.json"))?);
        for (key, t) in shard.tensors() {
            hash.update(serde_json::to_vec(&(
                key,
                format!("{:?}", t.dtype),
                t.shape,
                t.data.len(),
            ))?);
            hash.update(t.data);
        }
        let fingerprint = format!("{:x}", hash.finalize());
        let prepare_tokenizer = digest(&path.join("tokenizer.json"))?;
        let s = &shard;
        let memory = Memory {
            layers: s.range().start..s.range().end,
            weights: s.weight_bytes(),
            layer_weights: s.layer_bytes(),
            kv_per_token: s.kv_per_token(),
            kv_allocated: s.kv_allocated(),
        };
        Ok(Self {
            width: s.width(),
            vocab: s.vocab(),
            total: s.total(),
            range,
            passes: 1,
            memory,
            fingerprint,
            prepare_tokenizer,
            tokenizer,
            backend: Backend::Mlx(Box::new(shard)),
            greedy,
        })
    }
    fn gguf(
        path: &Path,
        range: LayerRange,
        greedy: bool,
        tokenizer: Result<TokenizerIdentity>,
    ) -> Result<Self> {
        use std::sync::mpsc::sync_channel;
        let path = path.to_owned();
        let (init, ready) = sync_channel(0);
        let (tx, requests) = sync_channel(0);
        let (reply, rx) = sync_channel(0);
        // A dedicated owner keeps Engine's plan and mapping borrows local.
        // Closing either end releases the pool, KV and weights on disconnect.
        std::thread::Builder::new()
            .name("gguf-stage".into())
            .spawn(move || {
                let run = || -> Result<()> {
                    let weights = GgufWeights::open(&path, range, CONTEXT)?;
                    let mut stage = weights.stage()?;
                    let width = stage.desc().n_embd;
                    let vocab = stage.desc().n_vocab;
                    if wire::frame_rows(width) < 16 || wire::frame_rows(vocab) == 0 {
                        return Err("unsupported mesh dimensions".into());
                    }
                    let memory = Memory {
                        layers: range.start..range.end,
                        weights: stage
                            .weights()
                            .refs
                            .iter()
                            .flatten()
                            .map(|t| t.bytes as u64)
                            .sum(),
                        layer_weights: weights.layer_bytes,
                        kv_per_token: stage.memory().kv_per_pos,
                        kv_allocated: stage.memory().kv,
                    };
                    if !(range.has_embed && range.has_head)
                        && memory.weights.saturating_add(memory.kv_allocated as u64)
                            > GGUF_BUDGET as u64
                    {
                        return Err("GGUF stage exceeds mesh budget".into());
                    }
                    // GGUF embeds the tokenizer (including long arrays skipped by
                    // the metadata parser). Bind the entire raw header and file ID.
                    let mut hash = Sha256::new();
                    std::io::copy(
                        &mut std::fs::File::open(&path)?.take(weights.header_bytes),
                        &mut hash,
                    )?;
                    hash.update(stage.weights().info.model_sha256.as_bytes());
                    let checkpoint = format!("{:x}", hash.finalize());
                    let mut hash = Sha256::new();
                    hash.update(checkpoint.as_bytes());
                    hash.update(serde_json::to_vec(&memory.layers)?);
                    let mut packed = std::fs::File::open(&stage.weights().info.cache_path)?;
                    std::io::Seek::seek(
                        &mut packed,
                        std::io::SeekFrom::Start(stage.weights().data_off as u64),
                    )?;
                    std::io::copy(&mut packed, &mut hash)?;
                    let fingerprint = format!("{:x}", hash.finalize());
                    let passes = if range.has_embed && range.has_head {
                        1
                    } else {
                        stage.desc().num_loops
                    };
                    init.send(Ok((
                        width,
                        vocab,
                        stage.total(),
                        passes,
                        memory,
                        checkpoint,
                        fingerprint,
                    )))
                    .map_err(|_| "stage dropped")?;
                    for request in requests {
                        let out = match request {
                            Request::Tokens(ids) => stage.tokens(&ids),
                            Request::Hidden(x) => stage.hidden(&x),
                            Request::Rewind(pos) => stage.rewind(pos).map(|()| vec![]),
                        };
                        if reply
                            .send(out.map(|y| (stage.pos(), y)).map_err(Into::into))
                            .is_err()
                        {
                            break;
                        }
                    }
                    Ok(())
                };
                if let Err(e) = run() {
                    let _ = init.send(Err(e));
                }
            })?;
        let (width, vocab, total, passes, memory, prepare_tokenizer, fingerprint) =
            ready.recv()??;
        Ok(Self {
            backend: Backend::Gguf(GgufWorker { tx, rx, pos: 0 }),
            range,
            total,
            width,
            vocab,
            passes,
            memory,
            prepare_tokenizer,
            tokenizer,
            fingerprint,
            greedy,
        })
    }
    pub fn tokens(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        if !(1..=16).contains(&ids.len()) {
            return Err("invalid batch size".into());
        }
        match &mut self.backend {
            Backend::Mlx(s) => Ok(s.tokens(ids)?),
            Backend::Gguf(s) => s.call(Request::Tokens(ids.to_vec())),
        }
    }
    pub fn vocab(&self) -> usize {
        self.vocab
    }
    /// Execute a single row in an isolated process for resident-memory probes.
    pub fn probe(&mut self) -> Result<()> {
        let mut y = if self.range.has_embed {
            self.tokens(&[1])?
        } else {
            self.hidden(vec![0.01; self.width])?
        };
        for _ in 1..self.passes {
            y = self.hidden(y)?;
        }
        self.rewind(0)
    }
    pub fn memory(&self) -> Memory {
        self.memory.clone()
    }
    pub fn fingerprint(&self) -> &str {
        &self.fingerprint
    }
    pub async fn serve(mut self, ep: &Endpoint, peer: EndpointId) -> Result<Memory> {
        let conn = timeout(DEADLINE, ep.accept().await.ok_or("closed")?).await??;
        if conn.remote_id() != peer || conn.alpn() != wire::ALPN {
            return Err("unauthorized".into());
        }
        let r = self.range;
        wire::session(conn, &mut self, r.start..r.end).await?;
        Ok(self.memory())
    }
}
impl LayerShardBackend for ModelStage {
    fn pos(&self) -> usize {
        match &self.backend {
            Backend::Mlx(s) => s.pos(),
            Backend::Gguf(s) => s.pos,
        }
    }
    fn rewind(&mut self, pos: usize) -> Result<()> {
        match &mut self.backend {
            Backend::Mlx(s) => s.rewind(pos)?,
            Backend::Gguf(s) => {
                s.call(Request::Rewind(pos))?;
            }
        }
        Ok(())
    }
    fn hidden(&mut self, x: Vec<f32>) -> Result<Vec<f32>> {
        let base = self.pos();
        let y = match &mut self.backend {
            Backend::Mlx(s) => s.hidden(x)?,
            Backend::Gguf(s) => s.call(Request::Hidden(x))?,
        };
        if y.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite stage output".into());
        }
        if self.pos() != base && self.greedy && self.range.has_head {
            // Every admitted vocabulary ID is exactly representable in FP32.
            return Ok(y
                .chunks_exact(self.vocab)
                .map(|r| winner(r) as f32)
                .collect());
        }
        Ok(y)
    }
}
impl Worker for ModelStage {
    fn passes(&self) -> usize {
        self.passes
    }
    fn max_rows(&self) -> usize {
        16
    }
    fn widths(&self, end: usize) -> (usize, usize) {
        let d = self.width;
        (
            d,
            if end != self.total {
                d
            } else if self.greedy {
                1
            } else {
                self.vocab
            },
        )
    }
    fn plan(&self, layers: Range<usize>, codec: Codec) -> Plan {
        Plan {
            version: 2,
            model: self.fingerprint.clone(),
            tokenizer: self.prepare_tokenizer.clone(),
            layers,
            context: CONTEXT,
            strict: true,
            backend: if matches!(self.backend, Backend::Gguf(_)) {
                format!(
                    "gguf-cpu-{}-{}",
                    self.passes,
                    if self.greedy { "greedy" } else { "logits" }
                )
            } else if self.greedy {
                "mlx-cpu-greedy".into()
            } else {
                "mlx-cpu-logits".into()
            },
            kv_layout: if matches!(self.backend, Backend::Gguf(_)) {
                "gguf-f16-vt"
            } else {
                "mlx-layer-token-kv-f32"
            }
            .into(),
            dtype: "f32le".into(),
            codec,
            memory_budget: if matches!(self.backend, Backend::Gguf(_)) {
                GGUF_BUDGET
            } else {
                8usize << 30
            },
            payload_limit: wire::LIMIT,
        }
    }
}

pub struct Assignment {
    pub addr: EndpointAddr,
    pub layers: Range<usize>,
    /// From the trusted checkpoint, never supplied by the remote endpoint.
    pub fingerprint: String,
}
pub struct ModelMesh {
    local: ModelStage,
    peers: Vec<Peer>,
    committed: usize,
    valid: bool,
    pub compute_ms: [f64; 3],
}
impl ModelMesh {
    pub async fn connect(
        ep: &Endpoint,
        local: ModelStage,
        workers: Vec<Assignment>,
        codec: Codec,
        link: Link,
    ) -> Result<Self> {
        if !local.range.has_embed
            || workers.is_empty()
            || workers.len() >= local.total
            || !codec.strict()
        {
            return Err("invalid real mesh".into());
        }
        let mut start = local.range.end;
        let mut peers = vec![];
        for w in workers {
            if w.layers.start != start || w.layers.end <= start || w.layers.end > local.total {
                return Err("noncontiguous layers".into());
            }
            start = w.layers.end;
            let (input, output) = local.widths(start);
            let mut plan = local.plan(w.layers, codec);
            plan.model = w.fingerprint;
            peers.push(Peer::prepare(ep, w.addr, plan, link, input, output, (1, 1)).await?);
        }
        if start != local.total {
            return Err("missing head".into());
        }
        Ok(Self {
            local,
            peers,
            committed: 0,
            valid: true,
            compute_ms: [0.; 3],
        })
    }
    pub fn memory(&self) -> Memory {
        self.local.memory()
    }
    pub fn edge_draft(&self, path: &Path) -> Result<EdgeDraft> {
        EdgeDraft::open(path, &self.local)
    }
    pub fn passes(&self) -> usize {
        self.local.passes
    }
    pub fn activation_bytes(&self) -> usize {
        self.peers[0].activation_bytes
    }
    pub fn pos(&self) -> usize {
        self.committed
    }
    pub fn vocab(&self) -> usize {
        self.local.vocab
    }
    pub fn width(&self) -> usize {
        self.local.width
    }
    pub async fn prefill_chunk(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        let y = self.verify_rows(self.committed, ids, false).await?;
        self.commit(ids.len()).await?;
        Ok(y)
    }
    pub async fn verify_burst(&mut self, base: usize, ids: &[u32]) -> Result<Vec<f32>> {
        self.verify_rows(base, ids, true).await
    }
    async fn verify_rows(&mut self, base: usize, ids: &[u32], burst: bool) -> Result<Vec<f32>> {
        if !self.valid || base != self.committed || self.local.pos() != base {
            return Err("invalid transaction".into());
        }
        let t = Instant::now();
        let mut x = self.local.tokens(ids)?;
        self.compute_ms = [0.; 3];
        self.valid = false;
        for pass in 0..self.local.passes {
            let start = if pass == 0 { t } else { Instant::now() };
            if pass != 0 {
                x = self.local.hidden(x)?;
            }
            self.compute_ms[0] += start.elapsed().as_secs_f64() * 1000. / ids.len() as f64;
            let last = pass + 1 == self.local.passes;
            let peer_count = self.peers.len();
            for (i, p) in self.peers.iter_mut().enumerate() {
                p.width = if last && i + 1 == peer_count {
                    self.local.widths(self.local.total).1
                } else {
                    self.local.width
                };
                x = p
                    .step(Some((base, x)), burst)
                    .await?
                    .ok_or("missing activation")?
                    .1;
                // The adaptive planner sums three slots. Accumulate additional
                // serial stages into the last slot.
                self.compute_ms[(i + 1).min(2)] += p.compute;
            }
        }
        if x.iter().any(|v| {
            !v.is_finite()
                || (self.local.greedy && (v.fract() != 0. || *v < 0. || *v >= self.vocab() as f32))
        }) {
            return Err("invalid output".into());
        }
        self.valid = true;
        Ok(x)
    }
    pub async fn commit(&mut self, n: usize) -> Result<()> {
        if n > self.local.pos() - self.committed {
            return Err("invalid commit".into());
        }
        self.control(Op::Commit { accepted_count: n }, self.committed + n)
            .await
    }
    pub async fn rewind(&mut self, valid_len: usize) -> Result<()> {
        if valid_len > self.committed {
            return Err("invalid rewind".into());
        }
        self.control(Op::Rewind { valid_len }, valid_len).await
    }
    pub async fn rollback(&mut self) -> Result<()> {
        self.control(Op::Rollback, self.committed).await
    }
    pub async fn cancel(mut self) -> Result<Memory> {
        self.control(Op::Cancel, 0).await?;
        Ok(self.memory())
    }
    async fn control(&mut self, op: Op, pos: usize) -> Result<()> {
        if !self.valid {
            return Err("discard failed stream".into());
        }
        self.valid = false;
        for p in &mut self.peers {
            p.control(op.clone(), pos).await?;
        }
        self.local.rewind(pos)?;
        self.committed = pos;
        self.valid = true;
        Ok(())
    }
}

/// Optional edge model. Its logits only propose tokens. The target always
/// supplies the first mismatch and the bonus token after a fully accepted draft.
pub struct EdgeDraft {
    backend: DraftBackend,
}
enum DraftBackend {
    Mlx(Box<model::mlx::Model>, model::mlx::Cache),
    Gguf(Box<ModelStage>),
}
impl EdgeDraft {
    pub fn open(path: &Path, target: &ModelStage) -> Result<Self> {
        let identity = target.tokenizer.as_ref().map_err(|e| e.to_string())?;
        let draft = tokenizer_identity(path)?;
        if draft != *identity || draft.vocab != target.vocab {
            return Err("draft tokenizer mismatch".into());
        }
        let backend = if is_gguf(path) {
            let total = layer_count(path)?;
            let range = LayerRange::new(0, total, total);
            let stage = ModelStage::gguf(path, range, false, Ok(draft))?;
            if stage.vocab != target.vocab {
                return Err("draft vocabulary mismatch".into());
            }
            DraftBackend::Gguf(Box::new(stage))
        } else {
            let model = model::mlx::Model::open(path)?;
            if model.desc.n_vocab != target.vocab {
                return Err("draft vocabulary mismatch".into());
            }
            let cache = model.cache(CONTEXT)?;
            DraftBackend::Mlx(Box::new(model), cache)
        };
        Ok(Self { backend })
    }
    fn pos(&self) -> usize {
        match &self.backend {
            DraftBackend::Mlx(_, cache) => cache.len(),
            DraftBackend::Gguf(stage) => stage.pos(),
        }
    }
    fn rewind(&mut self, pos: usize) -> Result<()> {
        match &mut self.backend {
            DraftBackend::Mlx(_, cache) => Ok(cache.rewind(pos)?),
            DraftBackend::Gguf(stage) => stage.rewind(pos),
        }
    }
    fn forward(&mut self, ids: &[u32]) -> Result<Vec<f32>> {
        match &mut self.backend {
            DraftBackend::Mlx(model, cache) => Ok(model.forward(cache, ids)?),
            DraftBackend::Gguf(stage) => stage.tokens(ids),
        }
    }
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<()> {
        if prompt.is_empty() || prompt.len() > CONTEXT {
            return Err("invalid draft prompt length".into());
        }
        self.rewind(0)?;
        let batch = match self.backend {
            DraftBackend::Mlx(..) => CONTEXT,
            DraftBackend::Gguf(_) => 16,
        };
        for chunk in prompt.chunks(batch) {
            self.forward(chunk)?;
        }
        Ok(())
    }
    pub fn propose(&mut self, base: usize, seed: u32, k: usize) -> Result<Vec<u32>> {
        if self.pos() != base || k > 15 || k >= CONTEXT - base {
            return Err("invalid draft position or width".into());
        }
        let mut input = vec![seed];
        for i in 0..k {
            let logits = self.forward(&input[i..])?;
            input.push(winner(&logits));
        }
        Ok(input)
    }
    pub fn commit(&mut self, base: usize, input: &[u32], n: usize) -> Result<()> {
        if !(1..=input.len()).contains(&n) || base.checked_add(input.len() - 1) != Some(self.pos())
        {
            return Err("invalid draft commit".into());
        }
        if n == input.len() {
            self.forward(&input[n - 1..])?;
        } else {
            self.rewind(base + n)?;
        }
        Ok(())
    }
}
