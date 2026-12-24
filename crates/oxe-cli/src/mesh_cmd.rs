use image_dit::{
    fast_model::FastModel,
    model::{DitBackend, ModelInput},
};
use oxe_mesh::{
    fleet::DraftNode,
    peer::*,
    real::{self, ModelStage},
    wire::LayerShardBackend,
    Result,
};
use std::{net::TcpListener, path::Path, time::Duration};
fn model(path: &str) -> Result<ModelStage> {
    let p = Path::new(path);
    ModelStage::open_with_context(p, 0..real::layer_count(p)?, false, 4160)
}
fn prefill(stage: &mut ModelStage, ids: &[u32]) -> Result<u32> {
    stage.rewind(0)?;
    let mut logits = vec![];
    for chunk in ids.chunks(16) {
        logits = stage.tokens(chunk)?
    }
    winner(stage, &logits)
}
fn winner(stage: &ModelStage, logits: &[f32]) -> Result<u32> {
    let row = logits
        .rchunks_exact(stage.vocab())
        .next()
        .ok_or("missing logits")?;
    if !row.iter().all(|x| x.is_finite()) {
        return Err("invalid logits".into());
    }
    Ok(real::winner(row))
}
#[cfg(test)]
use prefill::cli::Shard;
use prefill::cli::{self, pack, pipeline_tag};
fn pipeline_v2(args: &[String], path: &Path) -> Result<()> {
    use prefill::{Chunk, Shape};
    let get = |key: &str| {
        args.windows(2)
            .find(|p| p[0] == key)
            .map(|p| p[1].as_str())
            .ok_or_else(|| format!("missing {key}"))
    };
    let (tag, _) = pipeline_tag(args)?;
    let secret = std::env::var("OXE_MESH_SECRET")?;
    let total = real::layer_count(path)?;
    let cuts = if args.iter().any(|v| v == "--placement") {
        use std::io::Read;
        if args.iter().any(|v| v == "--bounds") {
            return Err("choose --placement or --bounds".into());
        }
        let mut bytes = Vec::new();
        std::fs::File::open(get("--placement")?)?
            .take(131073)
            .read_to_end(&mut bytes)?;
        if bytes.len() > 131072 {
            return Err("placement exceeds 128 KiB".into());
        }
        let plan: oxe_mesh::partition::Placement = serde_json::from_slice(&bytes)?;
        if plan.layers.len() != total || plan.context != real::CONTEXT as u64 {
            return Err("placement must cover the model and its 512-token stage context".into());
        }
        let cuts = plan.cuts()?;
        eprintln!("mesh boundaries {cuts:?}");
        cuts.to_vec()
    } else {
        get("--bounds")?
            .split(',')
            .take(10)
            .map(str::parse)
            .collect::<std::result::Result<Vec<u32>, _>>()?
    };
    if !(2..=9).contains(&cuts.len()) || cuts.windows(2).any(|w| w[0] >= w[1]) {
        return Err("expected increasing layer cuts".into());
    }
    let end = cuts[cuts.len() - 1] as usize;
    let chunk = get("--chunk").unwrap_or("16").parse::<usize>()?;
    if cuts[0] == 0 || end >= total || !(1..=16).contains(&chunk) {
        return Err("invalid prefill cuts or chunk size".into());
    }
    let ids = get("--tokens")?
        .split(',')
        .take(real::CONTEXT + 1)
        .map(str::parse)
        .collect::<std::result::Result<Vec<u32>, _>>()?;
    let mut first = ModelStage::open(path, 0..cuts[0] as usize, false)?;
    let mut last = ModelStage::open(path, end..total, false)?;
    if !first.single_pass()
        || !last.single_pass()
        || ids.is_empty()
        || ids.len() > real::CONTEXT
        || ids.len() as u64 > tag.fast_taint_pos
        || ids.iter().any(|&t| t as usize >= first.vocab())
    {
        return Err("invalid prefill schedule".into());
    }
    let width = u32::try_from(first.hidden_width())?;
    let peers = get("--peers")?;
    let links = match cli::connect(args, peers, &cuts, secret.as_bytes()) {
        Ok(l) => l,
        Err(e) if e.is::<std::io::Error>() || e.is::<tokio::time::error::Elapsed>() => {
            drop(first);
            drop(last);
            eprintln!("mesh unavailable ({e}), replaying locally");
            let mut local = ModelStage::open(path, 0..total, false)?;
            println!("{}", prefill(&mut local, &ids)?);
            return Ok(());
        }
        Err(e) => return Err(e),
    };
    let stream = links.stream;
    let mut chunks = ids.chunks(chunk);
    let mut next = None;
    let result = stream.run(
        tag,
        &Default::default(),
        || {
            let Some(tokens) = chunks.next() else {
                return Ok(None);
            };
            let shape = Shape {
                position: first.pos() as u64,
                epoch: tag.epoch,
                start: cuts[0],
                end: cuts[1],
                rows: tokens.len() as u32,
                width,
            };
            Ok(Some(Chunk {
                shape,
                values: first.tokens(tokens)?,
            }))
        },
        |c| {
            let logits = last.hidden(c.values)?;
            next = Some(winner(&last, &logits)?);
            Ok(())
        },
    );
    match result {
        Ok(stats) => {
            eprintln!(
                "OXF2 chunks={} framed_bytes={} raw_fp32_bytes={}",
                stats.chunks, stats.bytes, stats.fp32_bytes
            );
            println!("{}", next.ok_or("missing output")?);
        }
        Err(e) => {
            drop(first);
            drop(last);
            eprintln!("OXF2 stopped ({e}), replaying full prompt locally");
            let mut local = ModelStage::open(path, 0..total, false)?;
            println!("{}", prefill(&mut local, &ids)?);
        }
    }
    Ok(())
}
fn pipeline(args: &[String], path: &Path) -> Result<()> {
    let arg = |key: &str| {
        args.windows(2)
            .find(|a| a[0] == key)
            .map(|a| a[1].as_str())
            .ok_or_else(|| format!("missing {key}"))
    };
    let (tag, format) = pipeline_tag(args)?;
    let Some(format) = format else {
        return pipeline_v2(args, path);
    };
    let secret = std::env::var("OXE_MESH_SECRET")?;
    let total = real::layer_count(path)?;
    let bounds: [u32; 4] = arg("--bounds")?
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "expected four layer boundaries")?;
    if bounds[0] == 0 || bounds[3] as usize >= total || !bounds.windows(2).all(|p| p[0] < p[1]) {
        return Err("invalid cuts".into());
    }
    let addrs = arg("--peers")?
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "expected three addresses")?;
    let mut chain = Pipeline::connect(addrs, secret.as_bytes(), Duration::from_secs(10))?;
    let mut first = ModelStage::open(path, 0..bounds[0] as usize, false)?;
    let mut last = ModelStage::open(path, bounds[3] as usize..total, false)?;
    if !first.single_pass() || !last.single_pass() {
        return Err("looped stage unsupported".into());
    }
    let mut next = None;
    for (i, t) in arg("--tokens")?.split(',').enumerate() {
        let id: u32 = t.parse()?;
        if i >= real::CONTEXT || id as usize >= first.vocab() {
            return Err("invalid pipeline input".into());
        }
        let x = pack(format, first.tokens(&[id])?);
        let (y, _) = chain.run(tag, bounds, i as u64, &x, &Default::default(), |_| {
            Err("pipeline unavailable, replay on a fresh target".into())
        })?;
        let logits = last.hidden(y.values().collect())?;
        next = Some(winner(&last, &logits)?);
    }
    println!("{}", next.ok_or("empty prompt")?);
    Ok(())
}
struct Drafter(ModelStage);
impl Worker for Drafter {
    fn draft(&mut self, q: &DraftRequest) -> Result<DraftBatch> {
        let mut token = prefill(&mut self.0, &q.suffix)?;
        let mut nodes = Vec::new();
        for parent in 0..q.budget {
            nodes.push(DraftNode { parent, token });
            if parent + 1 < q.budget {
                let logits = self.0.tokens(&[token])?;
                token = winner(&self.0, &logits)?;
            }
        }
        Ok(DraftBatch { nodes })
    }
}
struct Negative<'a> {
    net: FastModel<'a>,
    id: u64,
    input: ModelInput,
    sigmas: Vec<f32>,
}
impl Worker for Negative<'_> {
    fn negative(&mut self, step: u32, id: u64, x: TensorSlab) -> Result<TensorSlab> {
        if id != self.id || x.words.len() != self.input.n_img * 128 {
            return Err("conditioning mismatch".into());
        }
        self.input.timestep = *self.sigmas.get(step as usize).ok_or("unknown step")?;
        self.input.img = x.values().collect();
        let slab = pack(x.format, self.net.forward(&self.input));
        if !slab.values().all(|v| v.is_finite()) {
            return Err("nonfinite prediction after precision pack".into());
        }
        Ok(slab)
    }
}
fn listen(listener: TcpListener, secret: &[u8], mut worker: impl Worker) -> Result<()> {
    for incoming in listener.incoming() {
        match incoming {
            Ok(stream) => {
                if let Err(e) = serve(stream, secret, &mut worker) {
                    eprintln!("mesh session ended ({e})")
                }
            }
            Err(e) => eprintln!("mesh accept error ({e})"),
        }
    }
    Ok(())
}
fn floats(path: &str, limit: usize) -> Result<Vec<f32>> {
    use std::io::Read;
    let mut b = vec![];
    std::fs::File::open(path)?
        .take((limit * 4 + 1) as u64)
        .read_to_end(&mut b)?;
    if b.is_empty() || !b.len().is_multiple_of(4) {
        return Err("invalid f32 input".into());
    }
    let v: Vec<_> = b
        .as_chunks::<4>()
        .0
        .iter()
        .map(|x| f32::from_le_bytes(*x))
        .collect();
    if !v.iter().all(|x| x.is_finite()) {
        return Err("nonfinite input".into());
    }
    Ok(v)
}

struct IdeogramBranch {
    graph: image_dit::ideogram46::Graph,
    weights: image_flow::ideogram46::Shards,
    negative: image_dit::ideogram46::Context,
    sigmas: Vec<f32>,
    id: u64,
}
impl IdeogramBranch {
    fn evaluate(
        &self,
        ctx: &image_dit::ideogram46::Context,
        step: u32,
        x: &TensorSlab,
    ) -> Result<TensorSlab> {
        let sigma = *self.sigmas.get(step as usize).ok_or("unknown CFG step")?;
        let y = self.graph.velocity(
            &self.weights,
            ctx,
            &x.values().collect::<Vec<_>>(),
            sigma,
            None,
        )?;
        let y = pack(x.format, y);
        if !y.values().all(f32::is_finite) {
            return Err("nonfinite Ideogram prediction".into());
        }
        Ok(y)
    }
}
impl Worker for IdeogramBranch {
    fn negative(&mut self, step: u32, id: u64, x: TensorSlab) -> Result<TensorSlab> {
        if self.id != id {
            return Err("conditioning mismatch".into());
        }
        self.evaluate(&self.negative, step, &x)
    }
}
fn save_prediction(path: &str, result: Vec<f32>, remote: bool) -> Result<()> {
    use std::io::Write;
    let mut output = std::io::BufWriter::new(std::fs::File::create_new(path)?);
    for x in result {
        output.write_all(&x.to_le_bytes())?
    }
    output.flush()?;
    eprintln!("remote negative pass = {remote}");
    Ok(())
}
pub fn run(args: &[String]) -> Result<()> {
    let arg = |name: &str| {
        args.windows(2)
            .find(|v| v[0] == name)
            .map(|v| v[1].as_str())
            .ok_or_else(|| format!("missing {name}"))
    };
    if args.iter().any(|s| s == "--help") {
        println!("oxe mesh [worker|pipeline|verify|cfg] accepts the same options as the commands below.\noxe mesh-pipeline --model PATH --bounds A,B,C,D --peers ADDR,ADDR,ADDR --tokens IDS [identity flags]\noxe mesh-worker --layers A..B --listen ADDR --model PATH [identity flags]\nA8 accepts --placement FILE instead of --bounds for four hosts.\nA8 transport: --transport tcp|quic (QUIC needs --key FILE and worker --pin ID or pipeline --peers ID@ADDR,...)\nIdentity flags: --session N --epoch N --taint N --backend N --kv-layout N --arithmetic N --precision fp16|bf16|a8 (Mesh v3 exact A8 with raw FP32 escapes takes one or more peers, one extra boundary and --chunk 1..16)\noxe mesh-worker --listen ADDR --model PATH\noxe mesh-worker --listen ADDR --cfg-model PATH --conditioning ID --text FILE --pe FILE --sigmas FILE\noxe mesh-verify --model PATH --tokens IDS --budget N\nFor Ideogram 4.6 replace --pe FILE with --ideogram-grid HxW (latent tiles).\noxe mesh-cfg --cfg-model PATH --conditioning ID --text FILE --pe FILE --sigmas FILE --positive FILE --latent FILE --precision fp16|bf16 --step N --guidance G --output FILE");
        return Ok(());
    }
    if cli::quic_requested(args)?
        && (!args.iter().any(|s| s == "--layers") && args[0] != "mesh-pipeline"
            || arg("--precision")? != "a8")
    {
        return Err("QUIC requires an A8 layer worker or pipeline".into());
    }
    if args[0] == "mesh-pipeline" {
        return pipeline(args, Path::new(arg("--model")?));
    }
    if args[0] == "mesh-verify" {
        let mut dispatch = server::mesh_dispatch::MeshDispatch::from_env()?;
        let mut target = model(arg("--model")?)?;
        let ids = arg("--tokens")?
            .split(',')
            .map(str::parse)
            .collect::<std::result::Result<Vec<u32>, _>>()?;
        let q = DraftRequest {
            position: ids.len() as u64,
            suffix: ids,
            budget: arg("--budget")?.parse()?,
        };
        if !(1..=64).contains(&q.budget) || !(1..=4096).contains(&q.position) {
            return Err("invalid shape".into());
        }
        let mut last = None;
        let result = dispatch.greedy(&q, prefix_hash(&q.suffix), || {
            let id = if let Some(token) = last {
                let logits = target.tokens(&[token])?;
                winner(&target, &logits)?
            } else {
                prefill(&mut target, &q.suffix)?
            };
            last = Some(id);
            Ok(id)
        })?;
        println!("{}", serde_json::to_string(&result)?);
        return Ok(());
    }
    let listener = || -> Result<_> {
        let secret = std::env::var("OXE_MESH_SECRET")?;
        if secret.is_empty() {
            return Err("mesh secret required".into());
        }
        Ok((TcpListener::bind(arg("--listen")?)?, secret))
    };
    if let Ok(path) = arg("--cfg-model") {
        if args.iter().any(|v| v == "--ideogram-grid") {
            let (h, w) = arg("--ideogram-grid")?
                .split_once('x')
                .ok_or("expected latent grid HxW")?;
            let grid = (h.parse::<usize>()?, w.parse::<usize>()?);
            if !(1..=128).contains(&grid.0) || !(1..=128).contains(&grid.1) {
                return Err("expected 1..128 tiles per axis".into());
            }
            let graph = image_dit::ideogram46::Graph::native(sched::online_allowed_cpus().len());
            let weights = image_flow::ideogram46::Shards::open(Path::new(path))?;
            let sigmas = floats(arg("--sigmas")?, 64)?;
            if sigmas.iter().any(|s| !(0.0..=1.0).contains(s)) {
                return Err("invalid schedule".into());
            }
            let id = arg("--conditioning")?.parse()?;
            let negative = graph.prepare(
                &weights,
                floats(arg("--text")?, 512 * 53248)?,
                &[],
                &[],
                grid,
            )?;
            let model = IdeogramBranch {
                graph,
                weights,
                negative,
                sigmas,
                id,
            };
            if args[0] == "mesh-worker" {
                let (listener, secret) = listener()?;
                return listen(listener, secret.as_bytes(), model);
            }
            let step = arg("--step")?.parse()?;
            let format = match arg("--precision")? {
                "fp16" => Format::Fp16,
                "bf16" => Format::Bf16,
                _ => return Err("expected fp16 or bf16".into()),
            };
            let len = grid.0 * grid.1 * 128;
            let latent = pack(format, floats(arg("--latent")?, len)?);
            if latent.words.len() != len || !latent.values().all(f32::is_finite) {
                return Err("invalid Ideogram latent".into());
            }
            let positive = model.graph.prepare(
                &model.weights,
                floats(arg("--positive")?, 512 * 53248)?,
                &[],
                &[],
                grid,
            )?;
            let mut dispatch = server::mesh_dispatch::MeshDispatch::from_env()?;
            let (out, used) = try_cfg(
                dispatch.cfg.as_mut(),
                step,
                id,
                &latent,
                arg("--guidance")?.parse()?,
                || model.evaluate(&positive, step, &latent),
                || model.evaluate(&model.negative, step, &latent),
            )?;
            return save_prediction(arg("--output")?, out, used);
        }
        let txt = floats(arg("--text")?, 512 * 7680)?;
        let pe = floats(arg("--pe")?, (512 + 16384) * 256)?;
        let sigmas = floats(arg("--sigmas")?, 1024)?;
        if txt.len() != 512 * 7680
            || !pe.len().is_multiple_of(256)
            || pe.len() / 256 <= 512
            || sigmas.iter().any(|x| !(0.0..=1.0).contains(x))
        {
            return Err("invalid klein conditioning".into());
        }
        let mut input = ModelInput {
            n_img: pe.len() / 256 - 512,
            n_txt: 512,
            img: vec![],
            txt,
            timestep: 0.,
            pe,
        };
        let pool = sched::Pool::new(&sched::online_allowed_cpus(), Duration::ZERO)?;
        let mut net = FastModel::open(Path::new(path), &pool, Default::default())?;
        if args[0] == "mesh-cfg" {
            let mut dispatch = server::mesh_dispatch::MeshDispatch::from_env()?;
            let id = arg("--conditioning")?.parse()?;
            let step: u32 = arg("--step")?.parse()?;
            input.timestep = *sigmas.get(step as usize).ok_or("unknown step")?;
            let guidance: f32 = arg("--guidance")?.parse()?;
            let format = match arg("--precision")? {
                "fp16" => Format::Fp16,
                "bf16" => Format::Bf16,
                _ => return Err("expected fp16 or bf16".into()),
            };
            let latent = pack(format, floats(arg("--latent")?, input.n_img * 128)?);
            input.img = latent.values().collect();
            let mut positive = floats(arg("--positive")?, 512 * 7680)?;
            if input.img.len() != input.n_img * 128
                || !input.img.iter().all(|v| v.is_finite())
                || positive.len() != input.txt.len()
                || !guidance.is_finite()
            {
                return Err("invalid CFG inputs".into());
            }
            let (result, remote) =
                dispatch.parallel_cfg(step, id, &latent, guidance, |conditional| {
                    if conditional {
                        std::mem::swap(&mut input.txt, &mut positive)
                    }
                    let out = pack(format, net.forward(&input));
                    if conditional {
                        std::mem::swap(&mut input.txt, &mut positive)
                    }
                    out
                })?;
            return save_prediction(arg("--output")?, result, remote);
        }
        let (listener, secret) = listener()?;
        listen(
            listener,
            secret.as_bytes(),
            Negative {
                net,
                input,
                id: arg("--conditioning")?.parse()?,
                sigmas,
            },
        )
    } else {
        if args[0] == "mesh-cfg" {
            return Err("missing --cfg-model".into());
        }
        if args.iter().any(|s| s == "--layers") {
            return cli::worker(args);
        }
        let (listener, secret) = listener()?;
        listen(
            listener,
            secret.as_bytes(),
            Drafter(model(arg("--model")?)?),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn shard_chain_matches_local_rounding() -> Result<()> {
        use oxe_mesh::fleet::{BackendIdentity, Tag};
        let dir = tempfile::tempdir()?;
        let path = dir.path();
        model::testkit::mlx_fixture_layers(path, "qwen2", 4, true, false, 5);
        let tag = Tag {
            session: 5,
            epoch: 11,
            identity: BackendIdentity {
                backend: 3,
                kv_layout: 4,
                arithmetic: 6,
            },
            fast_taint_pos: 12,
        };
        for format in [Format::Fp16, Format::Bf16] {
            let mut handles = vec![];
            let mut peers = vec![];
            let mut local = vec![];
            for l in 1..4 {
                let listener = TcpListener::bind("127.0.0.1:0")?;
                peers.push(listener.local_addr()?);
                let stage = ModelStage::open_with_context(path, l..l + 1, false, 64)?;
                local.push(ModelStage::open_with_context(path, l..l + 1, false, 64)?);
                handles.push(std::thread::spawn(move || {
                    let _ = serve(
                        listener.accept().unwrap().0,
                        b"fixture",
                        &mut Shard {
                            stage,
                            tag,
                            format: Some(format),
                        },
                    );
                }));
            }
            let mut chain = Pipeline::connect(
                peers.try_into().unwrap(),
                b"fixture",
                Duration::from_secs(3),
            )?;
            let mut first = ModelStage::open_with_context(path, 0..1, false, 64)?;
            let mut last = ModelStage::open_with_context(path, 4..5, false, 64)?;
            for i in 0..3 {
                let x = pack(format, first.tokens(&[i + 1])?);
                let (y, used) =
                    chain.run(tag, [1, 2, 3, 4], i as u64, &x, &Default::default(), |_| {
                        Err("unexpected fallback".into())
                    })?;
                assert!(used);
                let mut expected = x;
                for stage in &mut local {
                    expected = pack(format, stage.hidden(expected.values().collect())?);
                }
                assert_eq!(expected, y);
                assert_eq!(last.hidden(y.values().collect())?.len(), 64);
            }
            drop(chain);
            for h in handles {
                h.join().unwrap()
            }
        }
        Ok(())
    }
    #[test]
    fn model_round_trip() -> Result<()> {
        let path = std::env::temp_dir().join(format!("mesh-worker-fixture-{}", std::process::id()));
        model::testkit::mlx_fixture(&path, "qwen2", 4, true);
        let l = TcpListener::bind("127.0.0.1:0")?;
        let addr = l.local_addr()?;
        let mut target = ModelStage::open_with_context(&path, 0..2, false, 64)?;
        let worker_path = path.clone();
        let thread = std::thread::spawn(move || {
            let mut worker =
                Drafter(ModelStage::open_with_context(&worker_path, 0..2, false, 64).unwrap());
            let _ = serve(l.accept().unwrap().0, b"fixture", &mut worker);
        });
        let mut peer = MeshDraftPeer::new(addr, b"fixture", Duration::from_secs(3))?;
        for ids in [[7, 2, 1], [1, 4, 9], [7, 2, 1]] {
            let q = DraftRequest {
                suffix: ids.to_vec(),
                position: 3,
                budget: 4,
            };
            let batch = peer.propose(&q, prefix_hash(&ids))?;
            let mut expected = prefill(&mut target, &ids)?;
            assert_eq!(batch.nodes.len(), 4);
            for node in batch.nodes {
                assert_eq!(node.token, expected);
                let row = target.tokens(&[expected])?;
                expected = winner(&target, &row)?;
            }
        }
        drop(peer);
        thread.join().unwrap();
        std::fs::remove_dir_all(path)?;
        Ok(())
    }
}
