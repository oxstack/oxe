//! Greedy MLX and GGUF inference. Persistent GGUF KV is scoped to one authenticated peer.
mod attune;
use crate::{
    codec::Codec,
    coordinator::{GroupLinks, Link, Peer},
    wire::{self, LayerShardBackend, Op, Plan, Worker, DEADLINE},
    Result,
};
pub use attune::AttunedStage;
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
    context: usize,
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
    pub fn hidden_width(&self) -> usize {
        self.width
    }
    pub fn single_pass(&self) -> bool {
        self.passes == 1
    }
    pub fn open(path: &Path, layers: Range<usize>, greedy: bool) -> Result<Self> {
        Self::open_with_context(path, layers, greedy, CONTEXT)
    }
    /// Both peers must select the same context. Keep the small default for existing callers.
    pub fn open_with_context(
        path: &Path,
        layers: Range<usize>,
        greedy: bool,
        context: usize,
    ) -> Result<Self> {
        if !(1..=1_048_576).contains(&context) {
            return Err("invalid mesh context".into());
        }
        let range = LayerRange::new(layers.start, layers.end, layer_count(path)?);
        // Only the driver needs to interpret token IDs. Workers authenticate
        // the original checkpoint bytes without expanding the vocabulary.
        let tokenizer = if range.has_embed {
            tokenizer_identity(path)
        } else {
            Err("edge draft requires an embedding stage".into())
        };
        if is_gguf(path) {
            return Self::gguf(path, range, greedy, tokenizer, context);
        }
        let shard = LayerShard::open(path, range, context)?;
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
            context,
        })
    }
    fn gguf(
        path: &Path,
        range: LayerRange,
        greedy: bool,
        tokenizer: Result<TokenizerIdentity>,
        context: usize,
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
                    let weights = GgufWeights::open(&path, range, context)?;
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
            context,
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
            context: self.context,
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
    context: usize,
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
            let stage = ModelStage::gguf(path, range, false, Ok(draft), target.context)?;
            if stage.vocab != target.vocab {
                return Err("draft vocabulary mismatch".into());
            }
            DraftBackend::Gguf(Box::new(stage))
        } else {
            let model = model::mlx::Model::open(path)?;
            if model.desc.n_vocab != target.vocab {
                return Err("draft vocabulary mismatch".into());
            }
            let cache = model.cache(target.context)?;
            DraftBackend::Mlx(Box::new(model), cache)
        };
        Ok(Self {
            backend,
            context: target.context,
        })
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
        if prompt.is_empty() || prompt.len() > self.context {
            return Err("invalid draft prompt length".into());
        }
        self.rewind(0)?;
        for chunk in prompt.chunks(16) {
            self.forward(chunk)?;
        }
        Ok(())
    }
    pub fn propose(&mut self, base: usize, seed: u32, k: usize) -> Result<Vec<u32>> {
        if self.pos() != base || k > 15 || k >= self.context.saturating_sub(base) {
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

use model::engine::GgufStage;
use wire::KvCodec;

const LEGACY_MAX: usize = 8192;
const PREFIX_VERSION: u8 = 4;

fn diagonal_identity(n: usize) -> (u8, String) {
    if n <= LEGACY_MAX {
        (3, "gguf-cpu-diagonal".into())
    } else {
        (
            5,
            format!("gguf-cpu-diagonal-v2-{}", std::env::consts::ARCH),
        )
    }
}

fn handoff_plan(stage: &GgufStage<'_>, mid: usize, n: usize) -> Result<Plan> {
    let d = stage.desc();
    if !(1..=model::engine::MAX_N_CTX).contains(&n)
        || n > stage.context_capacity()
        || mid >= stage.total()
        || d.num_loops != 1
        || d.n_vocab > wire::LIMIT / 4
    {
        return Err(
            "requires single-pass GGUF stages and 1..1048576 tokens within capacity".into(),
        );
    }
    let mut p = Plan::new(mid..stage.total(), Codec::Fp32Raw);
    (p.version, p.backend) = diagonal_identity(n);
    p.context = n;
    p.model = stage.weights().info.model_sha256.clone();
    p.tokenizer = p.model.clone();
    p.kv_layout = "gguf-f16-vt".into();
    p.memory_budget = GGUF_BUDGET;
    Ok(p)
}

/// Fast explicitly permits different CPU architectures. Both modes
/// require lossless F16 KV and raw FP32 activation lanes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrefixMode {
    Strict,
    Fast,
}

struct Epoch {
    mode: PrefixMode,
    codec: KvCodec,
    hash: blake3::Hasher,
    schedule: blake3::Hash,
    len: usize,
}
impl Epoch {
    fn new(model: &str, mode: PrefixMode, codec: KvCodec) -> Self {
        let mut hash = blake3::Hasher::new_derive_key("oxe mesh prefix v1");
        hash.update(
            format!(
                "{model}:{}:{mode:?}:{codec:?}:f16-vt:fp32:tile16",
                Self::backend(mode)
            )
            .as_bytes(),
        );
        Self {
            mode,
            codec,
            hash,
            schedule: blake3::hash(b"tile16"),
            len: 0,
        }
    }
    fn backend(mode: PrefixMode) -> String {
        let isa = match mode {
            PrefixMode::Strict => std::env::consts::ARCH,
            PrefixMode::Fast => "any",
        };
        format!("gguf-cpu-prefix-v1-{isa}")
    }
    fn append(&mut self, ids: &[u32]) {
        for id in ids {
            self.hash.update(&id.to_le_bytes());
        }
        self.len += ids.len();
    }
    // Distinguish identical tokens processed across different turn
    // boundaries, including partial final tiles and readout calls.
    fn commit(&mut self) {
        let mut h = blake3::Hasher::new();
        h.update(self.schedule.as_bytes());
        h.update(&(self.len as u64).to_le_bytes());
        self.schedule = h.finalize();
    }
    fn bind(&self, p: &mut Plan) {
        p.version = PREFIX_VERSION;
        p.strict = self.mode == PrefixMode::Strict;
        p.backend = Self::backend(self.mode);
        p.kv_layout = format!(
            "gguf-f16-vt:{:?}:{}:{}:{}",
            self.codec,
            self.len,
            self.schedule,
            self.hash.finalize()
        );
    }
}

/// One resident epoch per authenticated session. Appending supersedes
/// its predecessor without duplicating KV. Drop the session to evict it.
/// A failed or cancelled exchange invalidates the session on that side.
pub struct PersistentPrefix<'a> {
    stage: GgufStage<'a>,
    peer: EndpointId,
    epoch: Epoch,
    valid: bool,
}
impl<'a> PersistentPrefix<'a> {
    pub fn new(
        stage: GgufStage<'a>,
        peer: EndpointId,
        mode: PrefixMode,
        codec: KvCodec,
    ) -> Result<Self> {
        if stage.pos() != 0 || stage.layers() != (0..stage.total()) {
            return Err("fresh full stage required".into());
        }
        let epoch = Epoch::new(&stage.weights().info.model_sha256, mode, codec);
        Ok(Self {
            stage,
            peer,
            epoch,
            valid: true,
        })
    }

    /// Check the local token prefix before sending only its extension.
    pub async fn prefill(
        &mut self,
        ep: &Endpoint,
        addr: EndpointAddr,
        h: &Handoff,
        ids: &[u32],
    ) -> Result<(Vec<f32>, HandoffStats)> {
        let base = self.epoch.len;
        if ids.len() <= base {
            return Err("missing delta".into());
        }
        let mut check = Epoch::new(
            &self.stage.weights().info.model_sha256,
            self.epoch.mode,
            self.epoch.codec,
        );
        check.append(&ids[..base]);
        if check.hash.finalize() != self.epoch.hash.finalize() {
            return Err("prefix mismatch".into());
        }
        self.append(ep, addr, h, &ids[base..]).await
    }

    /// Append to this session's committed epoch without rescanning old tokens.
    pub async fn append(
        &mut self,
        ep: &Endpoint,
        addr: EndpointAddr,
        h: &Handoff,
        delta: &[u32],
    ) -> Result<(Vec<f32>, HandoffStats)> {
        let base = self.epoch.len;
        let n = base.checked_add(delta.len()).ok_or("delta overflow")?;
        if !self.valid
            || addr.id != self.peer
            || h.mid != 0
            || !h.streaming_kv
            || !matches!(h.chunk, 64 | 128 | 256)
            || h.codec != self.epoch.codec
            || delta.is_empty()
            || n > self.stage.context_capacity()
            || delta
                .iter()
                .any(|&id| id as usize >= self.stage.desc().n_vocab)
        {
            return Err("invalid delta request".into());
        }
        self.stage.rewind(base)?;
        let mut plan = handoff_plan(&self.stage, 0, n)?;
        self.epoch.bind(&mut plan);
        self.valid = false;
        let result = h
            .run(ep, addr, &mut self.stage, delta, plan, &mut 0, None)
            .await?;
        self.epoch.append(delta);
        self.epoch.commit();
        self.valid = true;
        Ok(result)
    }

    /// Local generation never advances the shared prompt boundary.
    pub fn decode(&mut self, id: u32) -> Result<Vec<f32>> {
        if !self.valid || self.epoch.len == 0 {
            return Err("uncommitted prefix".into());
        }
        Ok(self.stage.tokens(&[id])?)
    }
}

/// Fixed-capacity LRU. Each slot is a caller-admitted full stage, so
/// incoming requests can never allocate additional resident KV arenas.
/// An endpoint belongs to one authenticated peer and one arithmetic mode.
pub struct RemotePrefixes<'a> {
    peer: EndpointId,
    slots: std::collections::VecDeque<PersistentPrefix<'a>>,
}
impl<'a> RemotePrefixes<'a> {
    pub fn new(
        stages: Vec<GgufStage<'a>>,
        peer: EndpointId,
        mode: PrefixMode,
        codec: KvCodec,
    ) -> Result<Self> {
        let first = stages.first().ok_or("empty prefix pool")?;
        if stages.iter().any(|s| {
            s.weights().info.model_sha256 != first.weights().info.model_sha256
                || s.context_capacity() != first.context_capacity()
        }) {
            return Err("inconsistent prefix pool".into());
        }
        let slots = stages
            .into_iter()
            .map(|s| PersistentPrefix::new(s, peer, mode, codec))
            .collect::<Result<_>>()?;
        Ok(Self { peer, slots })
    }

    /// Match PREPARE before disturbing the LRU. A failed or cancelled
    /// exchange leaves its slot invalid until a new cold request resets it.
    pub async fn serve_next(&mut self, ep: &Endpoint) -> Result<usize> {
        let request = IncomingHandoff::accept(ep, self.peer).await?;
        let Op::Prepare(ref p) = request.header.op else {
            return Err("expected prefix plan".into());
        };
        let n = p.context;
        let slot = &self.slots[0];
        let cold = Epoch::new(
            &slot.stage.weights().info.model_sha256,
            slot.epoch.mode,
            slot.epoch.codec,
        );
        let Ok(mut expected) = handoff_plan(&slot.stage, 0, n) else {
            return request.reject_prefix().await;
        };
        cold.bind(&mut expected);
        let fresh = *p == expected;
        let index = if fresh {
            0
        } else {
            let Some(hit) = self.slots.iter().rposition(|s| {
                s.epoch.bind(&mut expected);
                s.valid && s.epoch.len < n && s.epoch.len == s.stage.pos() && *p == expected
            }) else {
                return request.reject_prefix().await;
            };
            hit
        };
        // Keep the in-flight slot first so a failure or cancellation
        // reclaims it before evicting a healthy committed prefix.
        let selected = self.slots.remove(index).unwrap();
        self.slots.push_front(selected);
        let slot = &mut self.slots[0];
        slot.valid = false;
        if fresh {
            slot.stage.rewind(0)?;
            slot.epoch = cold;
        }
        let reused = slot.epoch.len;
        let result = serve_epoch(
            request,
            &mut slot.stage,
            0,
            n,
            None,
            Some(&mut slot.epoch),
            None,
        )
        .await;
        if let Err(e) = result {
            slot.stage.rewind(0)?;
            return Err(e);
        }
        slot.epoch.commit();
        slot.valid = true;
        let committed = self.slots.pop_front().unwrap();
        self.slots.push_back(committed);
        Ok(reused)
    }
}

struct IncomingHandoff {
    conn: iroh::endpoint::Connection,
    tx: iroh::endpoint::SendStream,
    rx: iroh::endpoint::RecvStream,
    header: wire::Header,
}
impl IncomingHandoff {
    async fn reject_prefix(mut self) -> Result<usize> {
        self.header.op = Op::Reject;
        timeout(DEADLINE, wire::write(&mut self.tx, &self.header, &[])).await??;
        self.tx.finish()?;
        let _ = timeout(DEADLINE, self.tx.stopped()).await;
        Err("unknown or incompatible prefix".into())
    }

    async fn accept(ep: &Endpoint, id: EndpointId) -> Result<Self> {
        let incoming = timeout(DEADLINE, ep.accept()).await?.ok_or("closed")?;
        let conn = timeout(DEADLINE, incoming).await??;
        if conn.remote_id() != id || conn.alpn() != wire::ALPN {
            return Err("unauthorized".into());
        }
        let (tx, mut rx) = timeout(DEADLINE, conn.accept_bi()).await??;
        let (header, b, _) = timeout(DEADLINE, wire::read(&mut rx)).await??;
        if header.sequence != 0 || !b.is_empty() {
            return Err("invalid handoff header".into());
        }
        Ok(Self {
            conn,
            tx,
            rx,
            header,
        })
    }
}

/// Single-use worker. The only valid transition after export is CANCEL.
pub async fn serve_handoff(
    ep: &Endpoint,
    id: EndpointId,
    stage: &mut GgufStage<'_>,
    mid: usize,
    n: usize,
) -> Result<()> {
    serve_handoff_with_disconnect(ep, id, stage, mid, n, None).await
}

/// Test harness hook. Close the actual helper connection after a completed
/// chunk, when the driver sends the next activation.
pub async fn serve_handoff_with_disconnect(
    ep: &Endpoint,
    id: EndpointId,
    stage: &mut GgufStage<'_>,
    mid: usize,
    n: usize,
    disconnect_after: Option<usize>,
) -> Result<()> {
    serve_handoff_group(ep, id, stage, mid, n, disconnect_after, None).await
}

/// Supply authenticated direct streams for an optional grouped raw KV return.
pub async fn serve_handoff_group(
    ep: &Endpoint,
    id: EndpointId,
    stage: &mut GgufStage<'_>,
    mid: usize,
    n: usize,
    disconnect_after: Option<usize>,
    links: Option<GroupLinks>,
) -> Result<()> {
    if let Some(g) = &links {
        g.validate()?;
    }
    if stage.pos() != 0 {
        return Err("fresh helper required".into());
    }
    handoff_plan(stage, mid, n)?;
    let request = IncomingHandoff::accept(ep, id).await?;
    let result = serve_epoch(request, stage, mid, n, disconnect_after, None, links).await;
    if result.is_err() {
        stage.rewind(0)?;
    }
    result
}

async fn serve_epoch(
    request: IncomingHandoff,
    stage: &mut GgufStage<'_>,
    mid: usize,
    n: usize,
    disconnect_after: Option<usize>,
    mut epoch: Option<&mut Epoch>,
    mut links: Option<GroupLinks>,
) -> Result<()> {
    let mut chunks = 0;
    let mut plan = handoff_plan(stage, mid, n)?;
    if let Some(e) = epoch.as_ref() {
        e.bind(&mut plan);
    }
    if stage.layers() != plan.layers {
        return Err("wrong worker range".into());
    }
    let width = if mid == 0 { 1 } else { stage.desc().n_embd };
    let IncomingHandoff {
        conn,
        mut tx,
        mut rx,
        header: mut h,
    } = request;
    if h.op != Op::Prepare(plan) || stage.pos() >= n {
        return Err("invalid handoff plan".into());
    }
    h.op = Op::Ready;
    wire::write(&mut tx, &h, &[]).await?;
    let mut stream = None;
    let mut sender: Option<tokio::task::JoinHandle<Result<()>>> = None;
    let mut fetched = false;
    let mut x = vec![];
    let mut pending = None;
    loop {
        let (next, b, _) = timeout(DEADLINE, wire::read_for(&mut rx, Some((256, width)))).await??;
        if next.key() != (h.request_id, h.epoch, h.sequence + 1) {
            return Err("wrong pipeline identity".into());
        }
        h = next;
        let mut reply = vec![];
        let completed;
        match h.op {
            Op::StreamKv { codec }
                if h.sequence == 1 && epoch.as_ref().is_none_or(|e| e.codec == codec) =>
            {
                stream = Some(codec);
                continue;
            }
            Op::Diagonal {
                base,
                rows,
                width: w,
            } if !fetched
                && base == stage.pos()
                && (1..=256).contains(&rows)
                && rows <= n - base
                && width == w
                && (stream.is_some() || (epoch.is_none() && n <= LEGACY_MAX)) =>
            {
                if disconnect_after == Some(chunks) {
                    eprintln!(
                        "Injecting QUIC helper disconnect after {chunks} chunks at position {base}"
                    );
                    conn.close(1u32.into(), b"injected helper disconnect");
                    stage.rewind(0)?;
                    return Ok(());
                }
                if pending.replace(rows).is_some_and(|prev| prev != rows) {
                    return Err("changed tile".into());
                }
                let count = (rows * width - x.len()).min(wire::LIMIT / 4 / width * width);
                x.extend(Codec::Fp32Raw.decode(&b, count, width)?);
                if x.len() != rows * width {
                    continue;
                }
                let t = Instant::now();
                for tile in x.chunks(16 * width) {
                    let len = tile.len() / width;
                    let last = stage.pos() + len == n;
                    let y = if mid == 0 {
                        // The vocabulary cap (2^18) makes every ID exactly
                        // representable in a single FP32 wire lane.
                        let mut tokens = [0; 16];
                        for (id, &v) in tokens.iter_mut().zip(tile) {
                            if v.fract() != 0. || v < 0. || v >= stage.desc().n_vocab as f32 {
                                return Err("invalid remote token".into());
                            }
                            *id = v as u32;
                        }
                        if let Some(e) = epoch.as_mut() {
                            e.append(&tokens[..len]);
                        }
                        stage.prompt_tile(&tokens[..len], &[], last)?
                    } else {
                        stage.prompt_tile(&[0; 16][..len], tile, last)?
                    };
                    if last {
                        let v = stage.desc().n_vocab;
                        reply = Codec::Fp32Raw.encode(&y[y.len() - v..], v)?;
                    }
                }
                chunks += 1;
                completed = stream.map(|codec| (base, rows, codec));
                x.clear();
                pending = None;
                h.op = Op::TileDone {
                    pos: stage.pos(),
                    compute_ns: t.elapsed().as_nanos() as u64,
                };
            }
            Op::FetchGroup { id, lanes }
                if epoch.is_none()
                    && n <= LEGACY_MAX
                    && stream.is_none()
                    && !fetched
                    && stage.pos() == n
                    && pending.is_none() =>
            {
                let group = links.take().ok_or("no grouped transport")?;
                if group.direct.len() != lanes {
                    return Err("stripe count mismatch".into());
                }
                let payload = stage.export_kv_range(n)?;
                timeout(DEADLINE, group.send(&conn, id, &payload.bytes)).await??;
                h.op = Op::GroupDone {
                    id,
                    checksum: payload.checksum,
                };
                h.payload_bytes = 0;
                timeout(DEADLINE, wire::write(&mut tx, &h, &[])).await??;
                fetched = true;
                continue;
            }
            Op::FetchKv { codec }
                if epoch.is_none()
                    && n <= LEGACY_MAX
                    && stream.is_none()
                    && !fetched
                    && stage.pos() == n
                    && pending.is_none() =>
            {
                wire::send_kv(&mut tx, &h, stage.export_kv_range(n)?, codec).await?;
                fetched = true;
                continue;
            }
            Op::Commit { accepted_count }
                if epoch.is_some()
                    && accepted_count == n
                    && stage.pos() == n
                    && pending.is_none()
                    && stream.is_some() =>
            {
                if let Some(task) = sender.take() {
                    task.await??;
                }
                h.op = Op::Ack { pos: n };
                h.payload_bytes = 0;
                wire::write(&mut tx, &h, &[]).await?;
                tx.finish()?;
                let _ = timeout(DEADLINE, tx.stopped()).await;
                return Ok(());
            }
            Op::Cancel if epoch.is_none() => {
                if let Some(task) = sender.take() {
                    task.await??;
                }
                stage.rewind(0)?;
                h.op = Op::Ack { pos: 0 };
                wire::write(&mut tx, &h, &[]).await?;
                tx.finish()?;
                let _ = timeout(DEADLINE, tx.stopped()).await;
                return Ok(());
            }
            _ => return Err("invalid handoff transition".into()),
        }
        h.payload_bytes = reply.len();
        timeout(DEADLINE, wire::write(&mut tx, &h, &reply)).await??;
        if let Some((base, rows, codec)) = completed {
            // At most one background export. Backpressure before copying more KV.
            if let Some(task) = sender.take() {
                task.await??;
            }
            let payload = stage.export_kv_chunk(base, rows)?;
            let conn = conn.clone();
            let header = wire::Header {
                request_id: h.request_id,
                epoch: h.epoch,
                sequence: payload.start_pos as u64,
                op: Op::Ready,
                payload_bytes: 0,
            };
            sender = Some(tokio::spawn(async move {
                let mut kv = timeout(DEADLINE, conn.open_uni()).await??;
                wire::send_kv(&mut kv, &header, payload, codec).await?;
                kv.finish()?;
                Ok(())
            }));
        }
    }
}

#[derive(Default, Serialize)]
pub struct HandoffStats {
    pub fallback: Option<String>,
    pub reused_tokens: usize,
    pub returned_chunks: usize,
    pub tail_tokens: usize,
    pub tiles: Vec<(f64, f64, usize)>,
    pub pipeline_ms: f64,
    pub transfer: crate::coordinator::Transfer,
    pub import_ms: f64,
    pub total_ms: f64,
}
pub struct Handoff {
    /// Calibration only. Run the same tiles sequentially to isolate each stage.
    pub serial: bool,
    pub streaming_kv: bool,
    pub mid: usize,
    pub chunk: usize,
    pub link: Link,
    pub codec: KvCodec,
}
impl Handoff {
    pub async fn prefill_handoff(
        &self,
        ep: &Endpoint,
        addr: EndpointAddr,
        stage: &mut GgufStage<'_>,
        ids: &[u32],
    ) -> Result<(Vec<f32>, HandoffStats)> {
        self.prefill_group(ep, addr, stage, ids, None).await
    }
    pub async fn prefill_group(
        &self,
        ep: &Endpoint,
        addr: EndpointAddr,
        stage: &mut GgufStage<'_>,
        ids: &[u32],
        links: Option<GroupLinks>,
    ) -> Result<(Vec<f32>, HandoffStats)> {
        if let Some(g) = &links {
            g.validate()?;
            if self.streaming_kv || ids.len() > LEGACY_MAX || self.codec != KvCodec::Raw {
                return Err("grouped return requires non-streaming raw KV".into());
            }
        }
        if stage.pos() != 0 {
            return Err("fresh decode stage required".into());
        }
        let plan = handoff_plan(stage, self.mid, ids.len())?;
        if stage.layers() != (0..stage.total())
            || !matches!(self.chunk, 64 | 128 | 256)
            || ids.iter().any(|&i| i as usize >= stage.desc().n_vocab)
        {
            return Err("invalid local stage, chunk or token".into());
        }
        let start = Instant::now();
        let mut returned_chunks = 0;
        let result = self
            .run(ep, addr, stage, ids, plan, &mut returned_chunks, links)
            .await;
        if let Err(ref error) = result {
            stage.rewind(0)?;
            if self.streaming_kv || ids.len() > LEGACY_MAX {
                let mut logits = Vec::new();
                for tile in ids.chunks(16) {
                    let last = stage.pos() + tile.len() == ids.len();
                    let y = stage.prompt_tile(tile, &[], last)?;
                    if last {
                        logits = y[y.len() - stage.desc().n_vocab..].to_vec();
                    }
                }
                return Ok((
                    logits,
                    HandoffStats {
                        fallback: Some(error.to_string()),
                        returned_chunks,
                        total_ms: start.elapsed().as_secs_f64() * 1000.,
                        ..Default::default()
                    },
                ));
            }
        }
        result
    }
    #[allow(clippy::too_many_arguments)]
    async fn run(
        &self,
        ep: &Endpoint,
        addr: EndpointAddr,
        stage: &mut GgufStage<'_>,
        ids: &[u32],
        plan: Plan,
        returned_chunks: &mut usize,
        links: Option<GroupLinks>,
    ) -> Result<(Vec<f32>, HandoffStats)> {
        let d = stage.desc();
        let persistent = plan.version == PREFIX_VERSION;
        let reused_tokens = stage.pos();
        let total = plan.context;
        let streaming = self.streaming_kv || total > LEGACY_MAX;
        let shape = [self.mid, stage.total(), total, d.n_head_kv, d.head_dim];
        let mut peer = Peer::prepare(
            ep,
            addr,
            plan,
            self.link,
            if self.mid == 0 { 1 } else { d.n_embd },
            d.n_vocab,
            (1, 1),
        )
        .await?;
        let start = Instant::now();
        let mut transfer = crate::coordinator::Transfer::default();
        let mut import_ms = 0.;
        let mut pending: Option<crate::coordinator::ChunkJob> = None;
        if streaming {
            peer.stream_kv(self.codec).await?;
        }
        let mut tiles = vec![];
        if self.mid == 0 {
            stage.extend_remote_prefill(total)?;
        }
        let mut parts = ids.chunks(self.chunk);
        let prefix = |stage: &mut GgufStage<'_>, part: &[u32]| -> Result<_> {
            let t = Instant::now();
            if self.mid == 0 {
                return Ok((part.iter().map(|&id| id as f32).collect::<Vec<_>>(), 0.));
            }
            let mut x = vec![];
            for tile in part.chunks(16) {
                x.extend(stage.prefix(tile, self.mid)?)
            }
            Ok((x, t.elapsed().as_secs_f64() * 1000.))
        };
        let mut current = prefix(stage, parts.next().ok_or("empty prompt")?)?;
        let mut base = reused_tokens;
        let logits = loop {
            let (x, ms) = current;
            let part = parts.next();
            let last = part.is_none();
            let job = tokio::spawn(async move {
                let result = peer.diagonal(base, x, last).await;
                (peer, result)
            });
            let next = if !self.serial {
                part.map(|p| prefix(stage, p)).transpose()?
            } else {
                None
            };
            // The suffix of c-1 is disjoint from the local prefix. Only
            // the owning thread mutates the engine, between tile calls.
            if let Some(task) = pending.take() {
                let (payload, stats) = task.await??;
                let t = Instant::now();
                stage.import_kv_chunk(self.mid..stage.total(), base - self.chunk, payload)?;
                import_ms += t.elapsed().as_secs_f64() * 1000.;
                transfer.accumulate(stats);
                *returned_chunks += 1;
            }
            let (p, result) = job.await?;
            let next = if self.serial {
                part.map(|p| prefix(stage, p)).transpose()?
            } else {
                next
            };
            peer = p;
            let (y, remote, bytes) = result?;
            tiles.push((ms, remote, bytes));
            if let Some(tile) = next {
                if streaming {
                    let mut chunk_shape = shape;
                    chunk_shape[2] = self.chunk;
                    pending = Some(peer.receive_chunk(chunk_shape, base, self.codec));
                }
                current = tile;
                base += self.chunk
            } else {
                break y;
            }
        };
        if !logits.iter().all(|v| v.is_finite()) {
            return Err("nonfinite handoff logits".into());
        }
        let pipeline_ms = start.elapsed().as_secs_f64() * 1000.;
        let (payload, stats) = if streaming {
            let mut tail = shape;
            tail[2] = total - base;
            peer.receive_chunk(tail, base, self.codec).await??
        } else if let Some(group) = links {
            peer.fetch_group(shape, group).await?
        } else {
            peer.fetch(shape, self.codec).await?
        };
        transfer.accumulate(stats);
        transfer.fetch_ms = start.elapsed().as_secs_f64() * 1000. - pipeline_ms;
        let t = Instant::now();
        stage.import_kv_chunk(
            self.mid..stage.total(),
            if streaming { base } else { 0 },
            payload,
        )?;
        import_ms += t.elapsed().as_secs_f64() * 1000.;
        *returned_chunks += 1;
        if persistent {
            peer.control(
                Op::Commit {
                    accepted_count: total,
                },
                total,
            )
            .await?;
        } else {
            peer.control(Op::Cancel, 0).await?;
        }
        Ok((
            logits,
            HandoffStats {
                fallback: None,
                reused_tokens,
                returned_chunks: *returned_chunks,
                tail_tokens: if streaming { total - base } else { total },
                tiles,
                pipeline_ms,
                transfer,
                import_ms,
                total_ms: start.elapsed().as_secs_f64() * 1000.,
            },
        ))
    }
}

#[test]
fn prefix_fingerprint_separates_arithmetic_codec_model_and_content() {
    let key = |model, mode, codec, ids: &[u32]| {
        let mut e = Epoch::new(model, mode, codec);
        e.append(ids);
        e.hash.finalize()
    };
    use KvCodec::{ByteShuffleZstd, Raw};
    use PrefixMode::{Fast, Strict};
    let baseline = key("a", Strict, Raw, &[1, 2]);
    assert_ne!(baseline, key("b", Strict, Raw, &[1, 2]));
    assert_ne!(baseline, key("a", Fast, Raw, &[1, 2]));
    assert_ne!(baseline, key("a", Strict, ByteShuffleZstd, &[1, 2]));
    assert_ne!(baseline, key("a", Strict, Raw, &[2, 1]));
}

#[test]
fn diagonal_versions_keep_short_legacy_plans() {
    assert_eq!(
        diagonal_identity(8192),
        (3, "gguf-cpu-diagonal".to_string())
    );
    for n in [8193, 1 << 20] {
        let (version, backend) = diagonal_identity(n);
        assert_eq!(version, 5);
        assert_ne!(version, PREFIX_VERSION);
        assert_eq!(
            backend,
            format!("gguf-cpu-diagonal-v2-{}", std::env::consts::ARCH)
        );
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn prefix_rejects_invalid_context_and_reclaims_failed_warm_slot() -> Result<()> {
    let path = std::env::temp_dir().join(format!("oxe-prefix-retry-{}.gguf", std::process::id()));
    model::testkit::mini_minicpm5_model(&path);
    let weights = GgufWeights::open(&path, LayerRange::new(0, 3, 3), 256)?;
    std::fs::remove_file(path)?;
    let a = wire::handoff_endpoint(&wire::Network::Local).await?;
    let b = wire::handoff_endpoint(&wire::Network::Local).await?;
    let mut helper = RemotePrefixes::new(
        vec![weights.stage()?, weights.stage()?],
        a.id(),
        PrefixMode::Strict,
        KvCodec::Raw,
    )?;
    let mut owner =
        PersistentPrefix::new(weights.stage()?, b.id(), PrefixMode::Strict, KvCodec::Raw)?;
    let h = Handoff {
        streaming_kv: true,
        serial: false,
        mid: 0,
        chunk: 64,
        link: Link::default(),
        codec: KvCodec::Raw,
    };
    let (sent, received) = tokio::join!(
        owner.append(&a, b.addr(), &h, &[1, 2]),
        helper.serve_next(&b)
    );
    sent?;
    assert_eq!(received?, 0);
    let prepare = |p| Peer::prepare(&a, b.addr(), p, Link::default(), 1, 64, (1, 1));
    let mut plan = handoff_plan(&owner.stage, 0, 3)?;
    owner.epoch.bind(&mut plan);
    let mut invalid = plan;
    invalid.context = 257;
    let (client, server) = tokio::join!(prepare(invalid), helper.serve_next(&b));
    assert_eq!(client.err().unwrap().to_string(), "prepare rejected");
    assert!(server.is_err());
    assert_eq!(helper.slots[1].stage.pos(), 2);
    let mut second =
        PersistentPrefix::new(weights.stage()?, b.id(), PrefixMode::Strict, KvCodec::Raw)?;
    let (sent, received) =
        tokio::join!(second.append(&a, b.addr(), &h, &[3]), helper.serve_next(&b));
    sent?;
    received?;
    // Fail the MRU entry after PREPARE and before streaming KV.
    let mut warm = handoff_plan(&second.stage, 0, 2)?;
    second.epoch.bind(&mut warm);
    let cancel = async {
        let mut peer = prepare(warm).await?;
        peer.control(Op::Cancel, 0).await
    };
    let (client, server) = tokio::join!(cancel, helper.serve_next(&b));
    assert!(client.is_err() && server.is_err());
    assert!(!helper.slots[0].valid);
    assert_eq!(helper.slots[0].stage.pos(), 0);
    let mut third =
        PersistentPrefix::new(weights.stage()?, b.id(), PrefixMode::Strict, KvCodec::Raw)?;
    let (sent, received) =
        tokio::join!(third.append(&a, b.addr(), &h, &[4]), helper.serve_next(&b));
    sent?;
    received?;
    let (sent, received) =
        tokio::join!(owner.append(&a, b.addr(), &h, &[5]), helper.serve_next(&b));
    sent?;
    assert_eq!(received?, 2);
    Ok(())
}
