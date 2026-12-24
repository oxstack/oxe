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
/// A single session per connection. A dropped link invalidates every
/// tentative row, including a previously successful hop in a failed chain.
struct Shard {
    stage: ModelStage,
    tag: oxe_mesh::fleet::Tag,
    format: Option<Format>,
}
impl Worker for Shard {
    fn prefill_v2(&mut self, tag: oxe_mesh::fleet::Tag, c: prefill::Chunk) -> Result<Vec<f32>> {
        let s = c.shape;
        if self.format.is_some()
            || tag != self.tag
            || s.position != self.stage.pos() as u64
            || s.width as usize != self.stage.hidden_width()
            || self.stage.memory().layers != (s.start as usize..s.end as usize)
        {
            return Err("prefill identity, layer range or position mismatch".into());
        }
        self.stage.hidden(c.values)
    }
    fn on_authenticated(&mut self) -> Result<()> {
        self.stage.rewind(0)
    }

    fn forward(&mut self, tag: oxe_mesh::fleet::Tag, q: &HiddenSlab) -> Result<TensorSlab> {
        let range = self.stage.memory().layers;
        if self.tag != tag
            || self.format != Some(q.hidden.format)
            || range != (q.start as usize..q.end as usize)
            || q.position != self.stage.pos() as u64
            || q.hidden.words.len() != self.stage.hidden_width()
        {
            return Err("pipeline identity, range, width or position mismatch".into());
        }
        let y = self.stage.hidden(q.hidden.values().collect())?;
        Ok(pack(q.hidden.format, y))
    }
}
fn pipeline_tag(args: &[String]) -> Result<(oxe_mesh::fleet::Tag, Option<Format>)> {
    use oxe_mesh::fleet::{BackendIdentity, Tag};
    let get = |key: &str| {
        args.windows(2)
            .find(|a| a[0] == key)
            .map(|a| a[1].as_str())
            .ok_or_else(|| format!("missing {key}"))
    };
    let tag = Tag {
        session: get("--session")?.parse()?,
        epoch: get("--epoch")?.parse()?,
        identity: BackendIdentity {
            backend: get("--backend")?.parse()?,
            kv_layout: get("--kv-layout")?.parse()?,
            arithmetic: get("--arithmetic")?.parse()?,
        },
        fast_taint_pos: get("--taint")?.parse()?,
    };
    let precision = match get("--precision")? {
        "fp16" => Some(Format::Fp16),
        "bf16" => Some(Format::Bf16),
        "a8" => None,
        _ => return Err("invalid precision".into()),
    };
    Ok((tag, precision))
}

fn pipeline_v2(args: &[String], path: &Path) -> Result<()> {
    use prefill::{Chunk, Shape, Stream};
    let get = |key: &str| {
        args.windows(2)
            .find(|p| p[0] == key)
            .map(|p| p[1].as_str())
            .ok_or_else(|| format!("missing {key}"))
    };
    let (tag, _) = pipeline_tag(args)?;
    let secret = std::env::var("OXE_MESH_SECRET")?;
    let cuts = get("--bounds")?
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<Vec<u32>, _>>()?;
    let peers = get("--peers")?
        .split(',')
        .map(str::parse)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let stream = Stream::connect(&peers, &cuts, secret.as_bytes(), Duration::from_secs(10))?;
    let total = real::layer_count(path)?;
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
fn pack(format: Format, values: Vec<f32>) -> TensorSlab {
    let words = values
        .into_iter()
        .map(|v| match format {
            Format::Fp16 => half::f16::from_f32(v).to_bits(),
            Format::Bf16 => half::bf16::from_f32(v).to_bits(),
        })
        .collect();
    TensorSlab { format, words }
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
pub fn run(args: &[String]) -> Result<()> {
    let arg = |name: &str| {
        args.windows(2)
            .find(|v| v[0] == name)
            .map(|v| v[1].as_str())
            .ok_or_else(|| format!("missing {name}"))
    };
    if args.iter().any(|s| s == "--help") {
        println!("oxe mesh-pipeline --model PATH --bounds A,B,C,D --peers ADDR,ADDR,ADDR --tokens IDS [identity flags]\noxe mesh-worker --layers A..B --listen ADDR --model PATH [identity flags]\nIdentity flags: --session N --epoch N --taint N --backend N --kv-layout N --arithmetic N --precision fp16|bf16|a8 (experimental a8 takes one or more peers, one extra boundary and --chunk 1..16)\noxe mesh-worker --listen ADDR --model PATH\noxe mesh-worker --listen ADDR --cfg-model PATH --conditioning ID --text FILE --pe FILE --sigmas FILE\noxe mesh-verify --model PATH --tokens IDS --budget N\noxe mesh-cfg --cfg-model PATH --conditioning ID --text FILE --pe FILE --sigmas FILE --positive FILE --latent FILE --precision fp16|bf16 --step N --guidance G --output FILE");
        return Ok(());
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
            use std::io::Write;
            let mut output = std::io::BufWriter::new(std::fs::File::create_new(arg("--output")?)?);
            for x in result {
                output.write_all(&x.to_le_bytes())?
            }
            output.flush()?;
            eprintln!("remote negative pass = {remote}");
            return Ok(());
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
        let (listener, secret) = listener()?;
        if args.iter().any(|s| s == "--layers") {
            let (start, end) = arg("--layers")?
                .split_once("..")
                .ok_or("expected START..END")?;
            let range = start.parse::<usize>()?..end.parse::<usize>()?;
            let path = Path::new(arg("--model")?);
            if range.start == 0 || range.is_empty() || range.end >= real::layer_count(path)? {
                return Err("expected interior layers".into());
            }
            let (tag, format) = pipeline_tag(args)?;
            let stage = ModelStage::open(path, range, false)?;
            if !stage.single_pass() {
                return Err("looped stage unsupported".into());
            }
            return listen(listener, secret.as_bytes(), Shard { stage, tag, format });
        }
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
