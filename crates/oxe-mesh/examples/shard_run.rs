//! See docs/lab-notes/V080-MESH-REAL-MODEL-SHARDING.md for invocations.
use iroh::{Endpoint, EndpointAddr};
use model::mlx::Model;
use oxe_mesh::{
    adaptive::{Planner, Sam},
    codec::Codec,
    coordinator::Link,
    real::{is_gguf, layer_count, winner, Assignment, Memory, ModelMesh, ModelStage, CONTEXT},
    wire::{self, LayerShardBackend, Network},
    Result,
};
use serde_json::{json, Value};
use std::{
    ops::Range,
    path::Path,
    time::{Duration, Instant},
};
use tokenizer::Tokenizer;

// Preserve integer JSON numbers for legacy millisecond traces.
fn rtt_ms(link: Link) -> Value {
    if link.rtt.subsec_nanos().is_multiple_of(1_000_000) {
        json!(link.rtt.as_millis())
    } else {
        json!(link.rtt.as_secs_f64() * 1000.)
    }
}

type Job = tokio::task::JoinHandle<Result<Memory>>;
struct Local {
    mesh: ModelMesh,
    _ep: Endpoint,
    jobs: Vec<Job>,
}
impl Local {
    async fn new(
        path: &Path,
        count: usize,
        codec: Codec,
        link: Link,
        greedy: bool,
    ) -> Result<Self> {
        let total = layer_count(path)?;
        if count < 2 || count > total {
            return Err("expected 2..=block_count stages".into());
        }
        let ep = wire::endpoint(&Network::Local).await?;
        let local = ModelStage::open(path, 0..total / count, greedy)?;
        let mut workers = vec![];
        let mut jobs = vec![];
        for i in 1..count {
            let layers = i * total / count..(i + 1) * total / count;
            let stage = ModelStage::open(path, layers.clone(), greedy)?;
            let worker = wire::endpoint(&Network::Local).await?;
            workers.push(Assignment {
                addr: worker.addr(),
                layers,
                fingerprint: stage.fingerprint().into(),
            });
            let driver = ep.id();
            jobs.push(tokio::spawn(
                async move { stage.serve(&worker, driver).await },
            ));
        }
        let mesh = ModelMesh::connect(&ep, local, workers, codec, link).await?;
        Ok(Self {
            mesh,
            _ep: ep,
            jobs,
        })
    }
    async fn finish(self) -> Result<Vec<Memory>> {
        let mut memory = vec![self.mesh.cancel().await?];
        for job in self.jobs {
            memory.push(job.await??)
        }
        Ok(memory)
    }
}

fn encode(path: &Path, t: &Tokenizer, text: &str) -> Vec<u32> {
    if is_gguf(path) {
        t.encode(text, true, true)
    } else {
        chat(t, text)
    }
}
fn chat(t: &Tokenizer, text: &str) -> Vec<u32> {
    t.encode(
        &format!("<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"),
        false,
        true,
    )
}
const COPY: &str = "Copy exactly, without commentary:\nred blue green yellow orange purple white black red blue green yellow orange purple white black red blue green yellow orange purple white black red blue green yellow orange purple white black red blue green yellow orange purple white black";
const PROMPTS: [&str; 5] = [
    "What is 17 + 25? Answer with the number only.",
    "Name the capital of France in one sentence.",
    "Write a Python function to square a number.",
    COPY,
    "Replace blue with gold and copy the rest exactly:\nred blue green yellow red blue green yellow red blue green yellow",
];

struct Step {
    ids: Vec<u32>,
    logits: Vec<f32>,
    commit: usize,
}
struct Trace {
    prompt: Vec<u32>,
    prefill: Vec<Vec<f32>>,
    steps: Vec<Step>,
    generated: Vec<u32>,
}
fn exact(a: &[f32], b: &[f32]) -> Result<()> {
    if a.len() != b.len() {
        return Err("logit shape mismatch".into());
    }
    if let Some(i) = a
        .iter()
        .zip(b)
        .position(|(x, y)| x.to_bits() != y.to_bits() || !x.is_finite())
    {
        return Err(format!("logit {i} differs: {} vs {}", a[i], b[i]).into());
    }
    Ok(())
}
fn reference(
    prompt: Vec<u32>,
    v: usize,
    copy: bool,
    mut run: impl FnMut(usize, &[u32], bool) -> Result<Vec<f32>>,
) -> Result<Trace> {
    if prompt.is_empty() || prompt.len() > 128 {
        return Err("unexpected suite prompt length".into());
    }
    let mut pos = 0;
    let mut prefill = vec![];
    let mut sam = Sam::default();
    for &id in &prompt {
        sam.push(id)
    }
    for ids in prompt.chunks(16) {
        prefill.push(run(pos, ids, false)?);
        pos += ids.len();
    }
    let mut seed = winner(prefill.last().unwrap().rchunks_exact(v).next().unwrap());
    let mut generated = vec![seed];
    let mut steps = vec![];
    while steps.len() < 8 || (copy && generated.len() < 33) {
        let k = (steps.len() + 1).min(8);
        sam.push(seed);
        let mut ids = vec![seed];
        ids.extend(sam.draft(k));
        let logits = run(pos, &ids, false)?;
        let mut commit = 0;
        for (i, row) in logits.chunks_exact(v).enumerate() {
            let plain = run(pos, &ids[i..=i], true)?;
            pos += 1;
            exact(row, &plain)?;
            seed = winner(&plain);
            generated.push(seed);
            commit += 1;
            if ids.get(i + 1) != Some(&seed) {
                break;
            }
            sam.push(seed);
        }
        steps.push(Step {
            ids,
            logits,
            commit,
        });
    }
    Ok(Trace {
        prompt,
        prefill,
        steps,
        generated,
    })
}
async fn parity(path: &Path, traces: &[Trace], count: usize, codec: Codec) -> Result<Value> {
    let mut lab = Local::new(path, count, codec, Link::default(), false).await?;
    let m = &mut lab.mesh;
    let v = m.vocab();
    let mut rows = 0;
    let mut tokens = 0;
    for tr in traces {
        m.rewind(0).await?;
        let mut seed = 0;
        for (ids, expected) in tr.prompt.chunks(16).zip(&tr.prefill) {
            let out = m.prefill_chunk(ids).await?;
            exact(&out, expected)?;
            rows += ids.len();
            seed = winner(out.rchunks_exact(v).next().unwrap());
        }
        let mut generated = vec![seed];
        for (i, s) in tr.steps.iter().enumerate() {
            if i == 3 {
                let trial = m.verify_burst(m.pos(), &s.ids).await?;
                exact(&trial, &s.logits)?;
                rows += s.ids.len();
                m.rollback().await?;
            }
            let out = m.verify_burst(m.pos(), &s.ids).await?;
            exact(&out, &s.logits)?;
            rows += s.ids.len();
            let mut n = 0;
            for row in out.chunks_exact(v) {
                let id = winner(row);
                generated.push(id);
                n += 1;
                if s.ids.get(n) != Some(&id) {
                    break;
                }
            }
            if n != s.commit {
                return Err("acceptance mismatch".into());
            }
            m.commit(n).await?;
        }
        if generated != tr.generated {
            return Err("token mismatch".into());
        }
        tokens += generated.len();
    }
    let encoded = m.activation_bytes();
    let raw = rows * m.width() * 4 * m.passes();
    let memory = lab.finish().await?;
    Ok(json!({
        "stages":count, "codec":codec, "logits_compared":rows*v,
        "rows":rows, "max_ulp":0, "identical_ids":tokens,
        "first_boundary_bytes":encoded, "raw_bytes":raw, "memory":memory
    }))
}

async fn decode(
    m: &mut ModelMesh,
    prompt: &[u32],
    limit: usize,
    adaptive: bool,
    link: Link,
    draft_path: Option<&Path>,
) -> Result<Value> {
    if limit == 0 || limit > CONTEXT.saturating_sub(prompt.len()) {
        return Err("invalid generation length".into());
    }
    let mut edge = draft_path.map(|p| m.edge_draft(p)).transpose()?;
    if let Some(edge) = &mut edge {
        edge.prefill(prompt)?;
    }
    let mut sam = Sam::default();
    for &id in prompt {
        sam.push(id)
    }
    let mut seed = 0;
    for chunk in prompt.chunks(16) {
        seed = *m.prefill_chunk(chunk).await?.last().unwrap() as u32
    }
    let first_token = seed;
    let mut planner = Planner {
        rtt: 2. * link.rtt.as_secs_f64() * 1000.,
        stages: m.compute_ms,
        alpha: 0.95,
        draft: 0.001,
        mbps: if link.mbps == 0 {
            f64::INFINITY
        } else {
            link.mbps as f64
        },
        bytes_per_row: m.width() * 4 + 4,
    };
    let before = m.activation_bytes();
    let mut ids = vec![];
    let mut bursts = vec![];
    let mut rows = 0;
    let start = Instant::now();
    while ids.len() < limit {
        let t = Instant::now();
        let mut input = vec![seed];
        if adaptive {
            sam.push(seed);
            // MLX has dedicated 4- and 8-row NEON tiles. After successful
            // copies, prefer a full tile over the generic 2/3-row kernel.
            let mut width = planner.width() + 1;
            if edge.is_none() && planner.alpha >= 0.9 {
                width = if width > 4 || planner.alpha > 0.97 {
                    8
                } else {
                    4
                };
            }
            let k = width.min(8).min(limit - ids.len()) - 1;
            if let Some(edge) = &mut edge {
                input = edge.propose(m.pos(), seed, k)?;
            } else {
                input.extend(sam.draft(k));
            }
        }
        let draft = t.elapsed().as_secs_f64() * 1000.;
        let out = m.verify_burst(m.pos(), &input).await?;
        let mut n = 0;
        for id in out {
            seed = id as u32;
            ids.push(seed);
            n += 1;
            if input.get(n) != Some(&seed) {
                break;
            }
            sam.push(seed);
        }
        if let Some(edge) = &mut edge {
            edge.commit(m.pos(), &input, n)?;
        }
        m.commit(n).await?;
        rows += input.len();
        bursts.push((input.len(), n));
        let elapsed = t.elapsed().as_secs_f64() * 1000.;
        let compute = m.compute_ms.iter().sum::<f64>() * input.len() as f64;
        planner.observe(
            (elapsed
                - compute
                - draft
                - input.len() as f64 * planner.bytes_per_row as f64 * 0.008 / planner.mbps)
                .max(0.),
            m.compute_ms,
            n - 1,
            n.min(input.len() - 1),
            draft,
        );
    }
    let seconds = start.elapsed().as_secs_f64();
    Ok(json!({
        "adaptive":adaptive, "rtt_ms":rtt_ms(link), "mbps":link.mbps,
        "seconds":seconds, "tok_s":ids.len() as f64/seconds,
        "bursts":bursts, "first_token":first_token, "ids":ids,
        "raw_bytes":rows*m.width()*4*m.passes(), "activation_bytes":m.activation_bytes()-before
    }))
}
async fn suite(path: &Path, t: &Tokenizer) -> Result<Value> {
    let mut traces = vec![];
    if is_gguf(path) {
        let mut model = ModelStage::open(path, 0..layer_count(path)?, false)?;
        for p in PROMPTS {
            let prompt = encode(path, t, p);
            traces.push(reference(
                prompt,
                model.vocab(),
                p == COPY,
                |pos, ids, _| {
                    model.rewind(pos)?;
                    model.tokens(ids)
                },
            )?);
            eprintln!("reference {}", traces.len());
        }
    } else {
        let model = Model::open(path)?;
        if model.desc.n_vocab > 200_000 || model.desc.n_layer != 36 {
            return Err("suite expects the 36-layer Qwen checkpoint".into());
        }
        for p in PROMPTS {
            let mut cache = model.cache(CONTEXT)?;
            if cache.uses_metal() {
                return Err("use CPU reference with OXE_METAL=off".into());
            }
            traces.push(reference(
                chat(t, p),
                model.desc.n_vocab,
                p == COPY,
                |pos, ids, plain| {
                    cache.rewind(pos)?;
                    Ok(if plain {
                        model.forward(&mut cache, ids)?
                    } else {
                        model.verify(&mut cache, ids)?
                    })
                },
            )?);
            eprintln!("reference {}", traces.len());
        }
    }
    let mut checks = vec![];
    for count in [2, 3] {
        for codec in [Codec::Fp32Raw, Codec::Fp32ByteShuffleZstd] {
            let result = parity(path, &traces, count, codec).await?;
            eprintln!("{result}");
            checks.push(result);
        }
    }
    let bench = benchmark(path, &traces[3].prompt).await?;
    let expected = &traces[3].generated;
    for run in &bench {
        if run["first_token"] != expected[0]
            || run["ids"] != json!(expected.get(1..33).ok_or("short copy trace")?)
        {
            return Err("benchmark diverged from plain decoding".into());
        }
    }
    let cases: Vec<_> = traces
        .iter()
        .zip(PROMPTS)
        .map(|(tr, p)| {
            let committed: Vec<_> = tr.steps.iter().map(|s| s.commit).collect();
            let inputs:Vec<_>=tr.steps.iter().map(|s|&s.ids).collect();
            json!({"prompt":p,"input":tr.prompt,"output":tr.generated,"committed":committed,"bursts":inputs})
        })
        .collect();
    Ok(json!({"cases":cases,"parity":checks,"benchmark":bench}))
}
async fn benchmark(path: &Path, prompt: &[u32]) -> Result<Vec<Value>> {
    let mut bench: Vec<Value> = vec![];
    for (rtt_ms, mbps) in [(0, 0), (5, 300), (15, 150)] {
        let link = Link {
            rtt: Duration::from_millis(rtt_ms),
            mbps,
        };
        for adaptive in [false, true] {
            let mut lab = Local::new(path, 2, Codec::Fp32ByteShuffleZstd, link, true).await?;
            let result = decode(&mut lab.mesh, prompt, 32, adaptive, link, None).await?;
            lab.finish().await?;
            if bench.first().is_some_and(|b| b["ids"] != result["ids"]) {
                return Err("benchmark output mismatch".into());
            }
            eprintln!("{result}");
            bench.push(result);
        }
    }
    Ok(bench)
}

fn range(s: &str) -> Result<Range<usize>> {
    let (a, b) = s.split_once("..").ok_or("expected start..end")?;
    Ok(a.parse()?..b.parse()?)
}
#[tokio::main(flavor = "multi_thread", worker_threads = 4)]
async fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let opt = |key: &str| args.windows(2).find(|a| a[0] == key).map(|a| a[1].as_str());
    if args.first().is_some_and(|m| m == "prefill-plan") {
        use oxe_mesh::planner::PrefillPlanController;
        let input = std::fs::File::open(
            opt("--input").ok_or("prefill-plan --input measurements.json [--text]")?,
        )?;
        let controller: PrefillPlanController =
            serde_json::from_reader(std::io::Read::take(input, 1 << 20))?;
        let decision = controller.decide();
        if args.iter().any(|s| s == "--text") {
            println!(
                "Selected {:?}   helper {}",
                decision.plan,
                decision.helper.as_deref().unwrap_or("none")
            );
            if let Some(ms) = decision.local_expected_ms {
                println!("Local expected {ms:.3} ms");
            }
            for e in [decision.best_remote, decision.best_diagonal]
                .into_iter()
                .flatten()
            {
                println!("{:?} on {}   p95 {:.3} ms", e.plan, e.helper, e.p95_ttft_ms);
                println!(
                    "  pipeline {:.3} ms (owner {:.3}, helper {:.3}, activation {:.3})",
                    e.pipeline_ms, e.owner_compute_ms, e.helper_compute_ms, e.activation_ms
                );
                println!(
                    "  exposed KV {:.3} ms   recurrent {:.3} ms   setup {:.3} ms   p95 factor {}",
                    e.exposed_kv_ms, e.recurrent_ms, e.setup_ms, e.p95_factor
                );
            }
        } else {
            println!("{}", serde_json::to_string_pretty(&decision)?);
        }
        return Ok(());
    }
    let path = Path::new(opt("--model").ok_or("missing --model")?);
    let mode = args
        .first()
        .ok_or("expected local, suite, bench, memory, fingerprint, driver or worker")?
        .as_str();
    let codec = match opt("--codec").unwrap_or("zstd") {
        "raw" => Codec::Fp32Raw,
        "zstd" => Codec::Fp32ByteShuffleZstd,
        _ => return Err("unknown codec".into()),
    };
    if mode == "memory" {
        let layers = range(opt("--layers").ok_or("missing --layers")?)?;
        let mut stage = ModelStage::open(path, layers, false)?;
        stage.probe()?;
        println!(
            "{}",
            json!({"memory":stage.memory(),"rss_kib":model::load::memory_report(),"fingerprint":stage.fingerprint()})
        );
        return Ok(());
    }
    if mode == "fingerprint" {
        let stage = ModelStage::open(
            path,
            range(opt("--layers").ok_or("missing --layers")?)?,
            true,
        )?;
        println!("{}", stage.fingerprint());
        return Ok(());
    }
    let ms = opt("--rtt-ms").unwrap_or("0").parse::<f64>()?;
    if !(0.0..=u32::MAX as f64).contains(&ms) {
        return Err("invalid --rtt-ms".into());
    }
    let link = Link {
        rtt: Duration::from_secs_f64(ms / 1000.),
        mbps: opt("--mbps").unwrap_or("0").parse()?,
    };
    if mode == "prefill-handoff" {
        return handoff_cli(path, &args, link).await;
    }
    let prompt = opt("--prompt").unwrap_or(COPY);
    let n = opt("--tokens").unwrap_or("32").parse()?;
    let adaptive = !args.iter().any(|s| s == "--naive");
    let draft_path = opt("--draft-model").map(Path::new);
    if draft_path.is_some() && !adaptive {
        return Err("choose --naive or --draft-model".into());
    }
    if matches!(mode, "suite" | "local" | "bench") {
        let t = Tokenizer::from_gguf(path)?;
        let result = if mode == "suite" {
            suite(path, &t).await?
        } else if mode == "bench" {
            json!(benchmark(path, &encode(path, &t, COPY)).await?)
        } else {
            let mut lab = Local::new(
                path,
                opt("--stages").unwrap_or("2").parse()?,
                codec,
                link,
                true,
            )
            .await?;
            let mut result = decode(
                &mut lab.mesh,
                &encode(path, &t, prompt),
                n,
                adaptive,
                link,
                draft_path,
            )
            .await?;
            result["memory"] = json!(lab.finish().await?);
            result
        };
        println!("{}", serde_json::to_string_pretty(&result)?);
        return Ok(());
    }
    let layers = range(opt("--layers").ok_or("missing --layers")?)?;
    let stage = ModelStage::open(path, layers.clone(), true)?;
    let net = match (opt("--bind"), opt("--relay-url")) {
        (Some(addr), None) => Network::Direct(addr.parse()?),
        (None, Some(url)) => Network::Relay(url.into()),
        (None, None) => Network::N0,
        _ => return Err("choose --bind or --relay-url".into()),
    };
    let ep = wire::endpoint(&net).await?;
    if !matches!(net, Network::Direct(_)) {
        tokio::time::timeout(Duration::from_secs(30), ep.online()).await?;
    }
    eprintln!("Endpoint ID {}", ep.id());
    match mode {
        "worker" => {
            stage
                .serve(&ep, opt("--driver").ok_or("missing driver ID")?.parse()?)
                .await?;
        }
        "driver" => {
            let t = Tokenizer::from_gguf(path)?;
            // Repeated fingerprints, boundaries and direct addresses follow
            // physical layer order. Keep the single-worker invocation unchanged.
            let values = |flag: &str| {
                args.windows(2)
                    .filter(|a| a[0] == flag)
                    .map(|a| a[1].as_str())
                    .collect::<Vec<_>>()
            };
            let fingerprints = values("--fingerprint");
            let addresses = values("--peer-addr");
            let mut ends = values("--split")
                .into_iter()
                .map(str::parse)
                .collect::<std::result::Result<Vec<usize>, _>>()?;
            let total = layer_count(path)?;
            ends.push(total);
            let direct = matches!(net, Network::Direct(_));
            if fingerprints.len() != ends.len()
                || (direct && addresses.len() != ends.len())
                || ends[0] <= layers.end
                || ends.windows(2).any(|w| w[0] >= w[1])
            {
                return Err("expected ordered --split boundaries and one --fingerprint (and direct --peer-addr) per worker".into());
            }
            let mut workers = vec![];
            let mut start = layers.end;
            for (i, end) in ends.into_iter().enumerate() {
                eprintln!("Enter trusted worker ID for {start}..{end}");
                let mut id = String::new();
                std::io::stdin().read_line(&mut id)?;
                let mut addr = EndpointAddr::new(id.trim().parse()?);
                if direct {
                    addr = addr.with_ip_addr(addresses[i].parse()?);
                }
                workers.push(Assignment {
                    addr,
                    layers: start..end,
                    fingerprint: fingerprints[i].into(),
                });
                start = end;
            }
            let mut m = ModelMesh::connect(&ep, stage, workers, codec, link).await?;
            println!(
                "{}",
                decode(
                    &mut m,
                    &encode(path, &t, prompt),
                    n,
                    adaptive,
                    link,
                    draft_path
                )
                .await?
            );
            m.cancel().await?;
        }
        _ => return Err("unknown mode".into()),
    }
    ep.close().await;
    Ok(())
}

use model::{
    engine::{GgufStage, GgufWeights},
    mlx::LayerRange,
};
use oxe_mesh::{
    real::{serve_handoff, serve_handoff_with_disconnect, Handoff},
    wire::KvCodec,
};

fn local_trace(stage: &mut GgufStage<'_>, first: Vec<f32>) -> Result<(Vec<Vec<f32>>, f64)> {
    let mut trace = vec![first];
    let t = Instant::now();
    let steps = 32.min(stage.context_capacity() - stage.pos());
    for _ in 0..steps {
        let token = winner(trace.last().unwrap());
        trace.push(stage.tokens(&[token])?);
    }
    Ok((trace, steps as f64 / t.elapsed().as_secs_f64()))
}

async fn handoff_cli(path: &Path, args: &[String], link: Link) -> Result<()> {
    let opt = |key: &str| args.windows(2).find(|a| a[0] == key).map(|a| a[1].as_str());
    let n: usize = opt("--prompt-tokens").unwrap_or("2048").parse()?;
    let chunk: usize = opt("--chunk").unwrap_or("128").parse()?;
    let total = layer_count(path)?;
    let mid = opt("--mid")
        .map(str::parse)
        .transpose()?
        .unwrap_or(total / 2);
    if !(1..=model::engine::MAX_N_CTX).contains(&n)
        || !matches!(chunk, 64 | 128 | 256)
        || mid >= total
    {
        return Err("invalid prompt length, split or chunk".into());
    }
    let codec = match opt("--kv-codec").unwrap_or("raw") {
        "raw" => KvCodec::Raw,
        "zstd" => KvCodec::ByteShuffleZstd,
        _ => return Err("expected raw or zstd".into()),
    };
    let serial = args.iter().any(|s| s == "--serial");
    let capacity = (n + 32).min(model::engine::MAX_N_CTX);
    let streaming_kv = n > 8192 || args.iter().any(|s| s == "--streaming-kv");
    let disconnect_after = opt("--disconnect-after").map(str::parse).transpose()?;
    let role = opt("--role").unwrap_or("local");
    if disconnect_after
        .is_some_and(|k| role != "local" || !streaming_kv || k == 0 || k >= n.div_ceil(chunk))
    {
        return Err("disconnect requires an intermediate loopback streaming chunk".into());
    }
    let net = match role {
        "local" => Network::Local,
        "driver" | "worker" => Network::Direct(opt("--bind").ok_or("missing --bind")?.parse()?),
        _ => return Err("invalid role".into()),
    };
    let worker_range = LayerRange::new(mid, total, total);
    if role == "worker" {
        let weights = GgufWeights::open(path, worker_range, capacity)?;
        let mut stage = weights.stage()?;
        let ep = wire::handoff_endpoint(&net).await?;
        eprintln!("Worker ID {}", ep.id());
        return serve_handoff(
            &ep,
            opt("--driver").ok_or("missing --driver")?.parse()?,
            &mut stage,
            mid,
            n,
        )
        .await;
    }
    let weights = GgufWeights::open(path, LayerRange::new(0, total, total), capacity)?;
    let (ids, reference, baseline_ms, baseline_tps, sha) = {
        let mut stage = weights.stage()?;
        let ids: Vec<u32> = (0..n)
            .map(|i| ((i * 7919 + 37) % stage.desc().n_vocab) as u32)
            .collect();
        let start = Instant::now();
        let mut first = vec![];
        for part in ids.chunks(16) {
            let last = stage.pos() + part.len() == n;
            let y = stage.prompt_tile(part, &[], last)?;
            if last {
                first = y[y.len() - stage.desc().n_vocab..].to_vec()
            }
        }
        let ms = start.elapsed().as_secs_f64() * 1000.;
        eprintln!("Baseline {n} tokens in {ms:.1} ms");
        let (trace, tps) = local_trace(&mut stage, first)?;
        (
            ids,
            trace,
            ms,
            tps,
            stage.weights().info.model_sha256.clone(),
        )
    };
    // Reuse only the unsharded reference. Every link gets fresh stages,
    // endpoints and a full logit comparison.
    let sweep = args.iter().any(|s| s == "--sweep-links");
    if sweep && role != "local" {
        return Err("sweep requires loopback".into());
    }
    let cases = if sweep {
        vec![
            (150, KvCodec::Raw),
            (300, KvCodec::ByteShuffleZstd),
            (1000, KvCodec::ByteShuffleZstd),
        ]
    } else {
        vec![(link.mbps, codec)]
    };
    for (mbps, codec) in cases {
        let link = Link { mbps, ..link };
        let ep = wire::handoff_endpoint(&net).await?;
        let mut job = None;
        let addr = if role == "local" {
            let worker = wire::handoff_endpoint(&Network::Local).await?;
            let addr = worker.addr();
            let id = ep.id();
            let path = path.to_owned();
            let (ready, rx) = tokio::sync::oneshot::channel();
            job = Some(tokio::task::spawn_blocking(move || -> Result<()> {
                let weights =
                    GgufWeights::open_for_pipeline(&path, worker_range, capacity, !serial)?;
                let mut stage = weights.stage()?;
                ready.send(()).map_err(|_| "driver dropped")?;
                tokio::runtime::Handle::current().block_on(serve_handoff_with_disconnect(
                    &worker,
                    id,
                    &mut stage,
                    mid,
                    n,
                    disconnect_after,
                ))
            }));
            if rx.await.is_err() {
                job.take().unwrap().await??;
                return Err("worker failed".into());
            }
            addr
        } else {
            eprintln!("Driver ID {}. Enter trusted worker ID", ep.id());
            let mut id = String::new();
            std::io::stdin().read_line(&mut id)?;
            EndpointAddr::new(id.trim().parse()?)
                .with_ip_addr(opt("--peer-addr").ok_or("missing peer address")?.parse()?)
        };
        let mut stage = weights.stage()?;
        let (first, stats) = Handoff {
            streaming_kv,
            serial,
            mid,
            chunk,
            link,
            codec,
        }
        .prefill_handoff(&ep, addr, &mut stage, &ids)
        .await?;
        if stats.fallback.is_some() {
            ep.close().await;
        }
        if let Some(job) = job {
            let result = job.await?;
            if stats.fallback.is_none() || disconnect_after.is_some() {
                result?;
            }
        }
        if stats.fallback.is_none() {
            ep.close().await;
        }
        if disconnect_after.is_some() && stats.fallback.is_none() {
            return Err("expected helper disconnect".into());
        }
        let (trace, tps) = local_trace(&mut stage, first)?;
        for (i, (a, b)) in reference.iter().zip(&trace).enumerate() {
            exact(a, b).map_err(|e| format!("row {i}: {e}"))?;
            if winner(a) != winner(b) {
                return Err("different token".into());
            }
        }
        println!(
            "{}",
            json!({"streaming_kv":streaming_kv,"disconnect_after":disconnect_after,"serial":serial,"model_sha256":sha,"role":role,"n":n,"chunk":chunk,"mid":mid,"codec":codec,"mbps":link.mbps,"rtt_ms":rtt_ms(link),"baseline_ms":baseline_ms,"baseline_tps":baseline_tps,"decode_tps":tps,"trace_ids":trace.iter().map(|r|winner(r)).collect::<Vec<_>>(),"exact_logits":trace.len()*stage.desc().n_vocab,"max_ulp":0,"handoff":stats,"memory_kib":model::load::memory_report()})
        );
    }
    Ok(())
}
