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

#[derive(Clone, Copy)]
enum Architecture {
    Qwen,
    Mini,
    Nano,
}
fn architecture(path: &Path) -> io::Result<Architecture> {
    let info = oxe_control::checkpoint::inspect(path)?
        .ok_or_else(|| io::Error::other("missing FITQ checkpoint"))?;
    match info.architecture.as_str() {
        "qwen4_moe" | "Qwen4MoeForCausalLM" => Ok(Architecture::Qwen),
        "minicpm5_moe" | "MiniCPM5MoEForCausalLM" => Ok(Architecture::Mini),
        "nemotron_h"
        | "nemotron_h_moe"
        | "nemochonk"
        | "nemochonk_nano"
        | "NemotronHForCausalLM" => Ok(Architecture::Nano),
        _ => Err(io::Error::other("unsupported FITQ architecture")),
    }
}
pub fn tokenizer(path: &Path) -> io::Result<(tokenizer::Tokenizer, &'static str)> {
    let (n, kv) = match architecture(path)? {
        Architecture::Qwen => return Ok((qwen4exp::fitq_tokenizer::load(path)?, "q4_0")),
        Architecture::Mini => (130560, "f32"),
        Architecture::Nano => (262144, "tq4"),
    };
    let tok = tokenizer::Tokenizer::from_hf(path).map_err(io::Error::other)?;
    if tok.n_vocab() != n {
        return Err(io::Error::other("FITQ vocabulary mismatch"));
    }
    Ok((tok, kv))
}
fn available() -> io::Result<u64> {
    #[cfg(target_os = "macos")]
    return sched::available_memory();
    #[cfg(target_os = "linux")]
    qwen4exp::pf_plan::mem_available_bytes()
        .and_then(crate::cache::launch_available_memory)
        .ok_or_else(|| io::Error::other("missing FITQ memory budget"))
}
#[cfg(feature = "npu-device")]
fn target_device(kind: Option<&str>) -> io::Result<Option<oxn::device::Device>> {
    match kind {
        Some("auto") => Ok(oxn::device::Device::open(1).ok()),
        Some("device") => oxn::device::Device::open(1)
            .map(Some)
            .map_err(io::Error::other),
        _ => Ok(None),
    }
}
fn target_loop(
    requests: Receiver<Batch>,
    replies: &Replies,
    mut row: impl FnMut(bool, &[u32]) -> io::Result<Vec<f32>>,
) -> io::Result<()> {
    if replies.send(Ok(Output::Ready(false))).is_err() {
        return Ok(());
    }
    for batch in requests {
        let result = match batch.op {
            Op::Prompt | Op::Decode => row(batch.reset, &batch.tokens).map(Output::Row),
            _ => Err(io::Error::other("unsupported FITQ target operation")),
        };
        if replies.send(result).is_err() {
            break;
        }
    }
    Ok(())
}
use crate::batch::qwen4_driver::{BatchEngine, Chain, ChatState};
use qwen4exp::fitq_engine::batch::{Chain as FitqChain, Slot};
enum Op {
    Slabs(Option<usize>),
    Peer(Option<Box<Slot>>),
    Verify(Vec<FitqChain>),
    Rewind(usize, Vec<u32>),
    Prompt,
    Decode,
    Greedy(usize, usize),
    Sample(f64, [f64; 3]),
}
enum Output {
    Slabs(usize),
    Chats(Vec<FitqChain>),
    Ready(bool),
    Row(Vec<f32>),
    Tokens(Vec<u32>),
}
type Replies = SyncSender<io::Result<Output>>;
struct Batch {
    #[cfg(feature = "npu-prefill")]
    turbo: bool,
    op: Op,
    reset: bool,
    tokens: Vec<u32>,
}
pub struct Native {
    multi: bool,
    tx: Option<SyncSender<Batch>>,
    owner: Option<std::thread::JoinHandle<()>>,
    accelerated: bool,
    turbo: bool,
    turbo_opt_in: bool,
    decode_turbo: bool,
    copy_limit: std::cell::Cell<usize>,
    max_depth: usize,
    depth: usize,
    spec_start: usize,
    counters: (u64, u64),
    chunks: Vec<std::ops::Range<usize>>,
    rx: Receiver<io::Result<Output>>,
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
        threads: (Option<usize>, Option<usize>),
        mode: FitqExpertResidency,
        preverified: bool,
        depth: usize,
        backend: Option<&'static str>,
    ) -> io::Result<Self> {
        let arch = architecture(path)?;
        #[cfg(target_os = "macos")]
        if !matches!(arch, Architecture::Qwen)
            || mode != FitqExpertResidency::Resident
            || backend.is_some()
        {
            return Err(io::Error::other(
                "FITQ on macOS requires resident Qwen4 and CPU prefill",
            ));
        }
        if depth > 8 {
            return Err(io::Error::other("FITQ MTP depth exceeds eight"));
        }
        let depth = if matches!(arch, Architecture::Qwen) {
            depth
        } else {
            depth.min(5)
        };
        let path = path.to_owned();
        match arch {
            Architecture::Mini => {
                return Self::launch(ctx, 130560, move |requests, replies| {
                    use model::fitq_minicpm5::{Checkpoint, Engine, Prefill};
                    if mode != FitqExpertResidency::Resident {
                        return Err(io::Error::other("MiniCPM5 requires resident experts"));
                    }
                    let budget = available()?;
                    let checkpoint = Checkpoint::open(&path, budget)?;
                    let bytes = checkpoint.budget(ctx)?.resident;
                    crate::routing::configure_weights(
                        bytes,
                        bytes,
                        true,
                        None,
                        ctx,
                        Default::default(),
                    );
                    let pool =
                        qwen4exp::fitq_experts::quiet_pool(threads.0.unwrap_or_else(|| {
                            sched::online_allowed_cpus()
                                .len()
                                .saturating_sub(1)
                                .clamp(1, 18)
                        }))?;
                    #[cfg(feature = "npu-device")]
                    let mut device = target_device(backend)?;
                    #[cfg(feature = "npu-prefill")]
                    let mut emu = (backend == Some("emu")).then(|| oxn::emu::Emu::new(8 << 20, 1));
                    let mut prefill = match backend {
                        #[cfg(feature = "npu-device")]
                        Some("device" | "auto") if device.is_some() => {
                            Prefill::Device(device.as_mut().unwrap())
                        }
                        #[cfg(feature = "npu-prefill")]
                        Some("emu") => Prefill::Emulator(emu.as_mut().unwrap()),
                        #[cfg(not(feature = "npu-prefill"))]
                        Some("emu") => return Err(io::Error::other("FITQ emulator unavailable")),
                        #[cfg(not(feature = "npu-device"))]
                        Some("device") => {
                            return Err(io::Error::other("FITQ device support unavailable"))
                        }
                        _ => Prefill::Cpu,
                    };
                    #[cfg(feature = "npu-device")]
                    if backend == Some("auto") && matches!(prefill, Prefill::Device(_)) {
                        if let Err(e) = Engine::probe_staging(&mut prefill) {
                            eprintln!("FITQ Mini CPU fallback: {e}");
                            prefill = Prefill::Cpu;
                        }
                    }
                    let reserved = if matches!(prefill, Prefill::Cpu) {
                        0
                    } else {
                        132 << 20
                    };
                    if reserved > 0 {
                        crate::routing::opened(if backend == Some("emu") {
                            "Hexagon emulator"
                        } else {
                            "Hexagon NPU prefill"
                        });
                    }
                    let mut session = Engine::new(
                        &checkpoint,
                        ctx,
                        budget.saturating_sub(reserved),
                        Some(&pool),
                    )?;
                    target_loop(requests, replies, |reset, ids| {
                        if reset {
                            session.rewind(0, None)?
                        }
                        session.prefill(ids, &mut prefill)
                    })
                })
            }
            Architecture::Nano => {
                return Self::launch(ctx, 262144, move |requests, replies| {
                    use nemoexp::fitq_nemo::{NemoFitq, NemoFitqResidency};
                    let residency = match mode {
                        FitqExpertResidency::Resident => NemoFitqResidency::Resident,
                        FitqExpertResidency::Streamed { hot_bytes } => {
                            NemoFitqResidency::Streamed {
                                hot_bytes: usize::try_from(hot_bytes).map_err(io::Error::other)?,
                            }
                        }
                    };
                    let budget = available()?;
                    #[cfg(feature = "npu-device")]
                    let mut device = target_device(backend)?;
                    #[cfg(feature = "npu-prefill")]
                    let mut emu;
                    #[cfg(feature = "npu-prefill")]
                    let mut stage = {
                        use oxn::fitq::{Code, Shape, Staging};
                        let shape = Shape {
                            m: 64,
                            k: 4096,
                            n: 8192,
                            code: Code::Plain8,
                        };
                        let allocation = match backend {
                            Some("emu") => {
                                emu = oxn::emu::Emu::new(8 << 20, 1);
                                Some(Staging::new(&mut emu, shape))
                            }
                            #[cfg(feature = "npu-device")]
                            Some("auto" | "device") => {
                                device.as_mut().map(|d| Staging::new(d, shape))
                            }
                            #[cfg(not(feature = "npu-device"))]
                            Some("device") => {
                                return Err(io::Error::other("FITQ device support unavailable"))
                            }
                            _ => None,
                        }
                        .transpose();
                        match allocation {
                            Err(e) if backend == Some("auto") => {
                                eprintln!("FITQ Nano CPU fallback: {e}");
                                None
                            }
                            other => other.map_err(io::Error::other)?,
                        }
                    };
                    #[cfg(feature = "npu-prefill")]
                    let budget = if stage.is_some() {
                        budget.saturating_sub(68 << 20)
                    } else {
                        budget
                    };
                    let mut session = NemoFitq::open(&path, residency, ctx, budget)?;
                    let bytes = session.budget().mapped;
                    crate::routing::configure_weights(
                        bytes,
                        bytes,
                        true,
                        None,
                        ctx,
                        Default::default(),
                    );
                    #[cfg(feature = "npu-prefill")]
                    if stage.is_some() {
                        crate::routing::opened(if backend == Some("emu") {
                            "Hexagon emulator"
                        } else {
                            "Hexagon NPU prefill"
                        });
                    }
                    target_loop(requests, replies, |reset, ids| {
                        if reset {
                            session.reset()
                        }
                        #[cfg(feature = "npu-prefill")]
                        if let Some(stage) = &mut stage {
                            if ids.len() >= 64 {
                                return session.prefill_hexagon_last(ids, stage);
                            }
                        }
                        session.prefill_last(ids)
                    })
                })
            }
            Architecture::Qwen => (),
        }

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
            // Keep existing depth defaults. Explicitly requested longer
            // bursts include the intermediate GDN slabs in admission.
            let checkpoints = if depth > 5 { depth * (80 << 20) } else { 0 };
            let budget = available()?;
            let weights = model.active_weights()?;
            // Qwen4 selects eight of its 256 experts per token.
            crate::routing::configure_weights(
                weights.fixed.saturating_add(weights.experts),
                weights.fixed.saturating_add(weights.experts / 32),
                true,
                None,
                ctx,
                Default::default(),
            );
            let estimate = |npu| {
                FitqAdmissionEstimate::new(
                    weights,
                    mode,
                    ctx.next_multiple_of(2048) as u64,
                    (2 << 30) + checkpoints as u64 + extra + if mtp { 68 << 20 } else { 0 },
                    npu,
                )
            };
            let requested = estimate(backend.is_some())?;
            // Preserve CPU admission for memory-constrained auto requests.
            // An explicit accelerator must fit before any weights are loaded.
            let (plan, backend) = if backend == Some("auto")
                && requested.total > budget
                && matches!(mode, FitqExpertResidency::Streamed { .. })
            {
                (estimate(false)?, None)
            } else {
                (requested, backend)
            };
            #[cfg(not(feature = "npu-prefill"))]
            let _ = backend;
            plan.admit(budget)?;
            let views = model.load()?;
            let prior = if mode == FitqExpertResidency::Resident {
                None
            } else {
                model.reply_prior()?
            };
            let mut session = FitqQwen4Engine::new(&views, mode, prior.as_deref(), mtp)?;
            session.set_context(ctx, plan.kv + extra)?;
            if checkpoints > 0 {
                session.reserve_verify(depth, checkpoints)?;
            }
            session.set_context_copy(mtp)?;
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let metal = match std::env::var("OXE_FITQ2").as_deref() {
                Err(std::env::VarError::NotPresent) | Ok("off") => false,
                Ok(policy @ ("auto" | "on")) => {
                    let enabled = if budget - plan.total >= 512 << 20 {
                        session.enable_metal()
                    } else {
                        Err(io::Error::other("insufficient FITQ Metal headroom"))
                    };
                    match enabled {
                        Ok(()) => {
                            eprintln!("FITQ Metal output projection enabled");
                            true
                        }
                        Err(e)
                            if policy == "auto"
                                && !std::env::var("OXE_FORBID_FALLBACK")
                                    .is_ok_and(|v| v.trim() == "1") =>
                        {
                            eprintln!("FITQ Metal head unavailable, using CPU ({e})");
                            false
                        }
                        Err(e) => return Err(e),
                    }
                }
                _ => return Err(io::Error::other("OXE_FITQ2 expects off, auto or on")),
            };
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            let metal = false;
            let gpu = if !metal && mtp && budget - plan.total >= 512 << 20 {
                match session.enable_adreno() {
                    Ok(()) => true,
                    Err(e) => {
                        sched::forbid_fallback("FITQ Adreno head");
                        eprintln!("FITQ Adreno head unavailable, using CPU ({e})");
                        false
                    }
                }
            } else {
                false
            };
            eprintln!("FITQ Adreno head={gpu}");
            // The largest supported sidecar and loader scratch fit in
            // 176 MiB. Keep the same headroom for subsequent BF16 staging.
            let room = budget - if gpu || metal { 512 << 20 } else { 0 };
            let head = mtp
                && room - plan.total >= 176 << 20
                && discover_head(&path, |p| match session.load_discovered_head(p) {
                    Ok(()) => true,
                    Err(e) => {
                        eprintln!("FITQ skipping draft head: {e}");
                        false
                    }
                });
            eprintln!("FITQ validated draft head={head}");
            #[cfg(target_os = "linux")]
            let data = sched::placement::read_cpu_tree(Path::new("/sys/devices/system/cpu"))?;
            #[cfg(target_os = "macos")]
            let (decode, prefill) = {
                let cpus = sched::online_allowed_cpus();
                let team = |n: Option<usize>| {
                    cpus.iter()
                        .copied()
                        .take(n.unwrap_or(cpus.len()).clamp(1, 64))
                        .collect::<Vec<_>>()
                };
                (team(threads.0), team(threads.1))
            };
            #[cfg(target_os = "linux")]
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
                        #[cfg(all(target_arch = "aarch64", target_os = "linux"))]
                        let stage = {
                            let mut stage = stage;
                            let room = room - if head { 176 << 20 } else { 0 };
                            let banks = std::env::var("OXE_FITQ_TURBO_PREFILL").as_deref()
                                == Ok("1")
                                || (mtp
                                    && std::env::var("OXE_FITQ_MTP_KEY_EXACT_NPU").as_deref()
                                        == Ok("1"));
                            if kind != "emu" && banks {
                                if let Some(ple) = [true, false].into_iter().find(|&ple| {
                                    plan.with_bf16(ple, mtp).is_ok_and(|p| p.total <= room)
                                }) {
                                    session.stage_turbo(&mut stage, ple)?;
                                    eprintln!("FITQ resident turbo BF16 ple={ple}");
                                }
                            }
                            stage
                        };
                        crate::routing::opened(match (kind, gpu) {
                            ("emu", true) => "Hexagon emulator + Adreno",
                            ("emu", false) => "Hexagon emulator",
                            (_, true) => "Hexagon NPU prefill + Adreno",
                            (_, false) => "Hexagon NPU prefill",
                        });
                        eprintln!("FITQ active prefill backend {kind}");
                        run(
                            requests,
                            replies,
                            &mut session,
                            cpu,
                            prompt,
                            Some((&pt, stage)),
                        );
                        return Ok(());
                    }
                    Err(e) if kind == "auto" => eprintln!("FITQ CPU fallback: {e}"),
                    Err(e) => return Err(io::Error::other(e)),
                }
            }
            if metal {
                crate::routing::opened("CPU + Metal FITQ head");
            } else if gpu {
                crate::routing::opened("CPU + Adreno");
            }
            run(
                requests,
                replies,
                &mut session,
                cpu,
                prompt,
                #[cfg(feature = "npu-prefill")]
                None,
            );
            Ok(())
        })?;
        native.multi = true;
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
            multi: false,
            tx: Some(tx),
            owner: Some(owner),
            accelerated,
            turbo: false,
            turbo_opt_in: std::env::var("OXE_FITQ_TURBO_PREFILL").as_deref() == Ok("1"),
            decode_turbo: false,
            copy_limit: std::cell::Cell::new(0),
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
                #[cfg(feature = "npu-prefill")]
                turbo: self.turbo,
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
    fn replay(&mut self, tokens: &[u32], chunks: &[std::ops::Range<usize>]) -> Result<()> {
        self.reset();
        for chunk in chunks {
            for &token in &tokens[self.tokens.len()..chunk.start] {
                self.decode(token)?;
            }
            self.prefill(&tokens[chunk.clone()])?;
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
fn discover_head(dir: &Path, mut load: impl FnMut(&Path) -> bool) -> bool {
    let regular = |path: &Path| path.symlink_metadata().is_ok_and(|m| m.is_file());
    let canonical = dir.join("lm_head.svd256.fqsv");
    if regular(&canonical) && load(&canonical) {
        return true;
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for path in entries
            .flatten()
            .map(|e| e.path())
            .filter(|path| {
                path.extension().is_some_and(|x| x == "fqsv") && path != &canonical && regular(path)
            })
            .take(16)
        {
            if load(&path) {
                return true;
            }
        }
    }
    false
}

#[test]
fn fitq_head_discovery_stays_in_checkpoint_and_skips_links() {
    use std::{fs, os::unix::fs::symlink};
    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("checkpoint");
    fs::create_dir(&dir).unwrap();
    let outside = root.path().join("lm_head.svd256.fqsv");
    fs::write(&outside, []).unwrap();
    symlink(&outside, dir.join("lm_head.svd256.fqsv")).unwrap();
    symlink(&outside, dir.join("other.fqsv")).unwrap();
    assert!(!discover_head(&dir, |_| panic!("unexpected candidate")));
    let local = dir.join("draft.fqsv");
    fs::write(&local, []).unwrap();
    assert!(discover_head(&dir, |p| p == local));
}

fn run<#[cfg(feature = "npu-prefill")] 'a>(
    requests: Receiver<Batch>,
    replies: &Replies,
    session: &mut FitqQwen4Engine<'_>,
    mut cpu: Executor<'_, '_>,
    mut prompt: Executor<'_, '_>,
    #[cfg(feature = "npu-prefill")] mut npu: Option<(&CpuTeam<'a>, oxn::fitq::Staging<'a>)>,
) {
    #[cfg(feature = "npu-prefill")]
    let active = npu.is_some();
    #[cfg(not(feature = "npu-prefill"))]
    let active = false;
    if replies.send(Ok(Output::Ready(active))).is_err() {
        return;
    }
    // Stop sequences usually end the request. Restore the retained boundary
    // immediately and materialize the bounded suffix only on continuation.
    let mut retained = Vec::new();
    for mut batch in requests {
        if let Op::Slabs(allowance) = batch.op {
            if replies
                .send(Ok(Output::Slabs(session.elastic_slabs(allowance))))
                .is_err()
            {
                break;
            }
            continue;
        }
        if batch.reset {
            retained.clear();
            session.reset();
        }
        let tokens = &batch.tokens;
        let result = (|| {
            #[cfg(feature = "npu-prefill")]
            if batch.reset && active {
                session.configure_prompt_routing(batch.turbo, tokens.len())?;
            }
            #[cfg(feature = "npu-prefill")]
            let mut hybrid = npu.as_mut().map(|(team, stage)| {
                if batch.turbo {
                    Executor::HybridQFloat(team, stage, 512)
                } else {
                    Executor::Hybrid(team, stage)
                }
            });
            if !retained.is_empty() {
                for chunk in retained.chunks(32) {
                    #[cfg(feature = "npu-prefill")]
                    if let Some(replay) = &mut hybrid {
                        session.prefill(replay, chunk)?;
                        continue;
                    }
                    session.prefill(&mut cpu, chunk)?;
                }
                retained.clear();
            }
            let decode = matches!(batch.op, Op::Decode | Op::Sample(..));
            let prefill = matches!(batch.op, Op::Prompt | Op::Peer(_));
            let mut execute = |exec: &mut Executor<'_, '_>| -> io::Result<Output> {
                Ok(match batch.op {
                    Op::Slabs(_) => unreachable!(),
                    Op::Peer(ref mut state) => {
                        let mut slot = state.take().unwrap_or_else(|| session.new_slot());
                        let row = session.prefill_slot(&mut slot, exec, tokens)?;
                        Output::Chats(vec![FitqChain {
                            slot: Some(slot),
                            ids: vec![],
                            neural: 0,
                            rows: vec![row],
                        }])
                    }
                    Op::Verify(ref mut chains) => {
                        session.verify_chats(exec, chains)?;
                        Output::Chats(std::mem::take(chains))
                    }
                    Op::Prompt | Op::Decode => Output::Row(session.prefill(exec, tokens)?),
                    Op::Greedy(k, limit) => {
                        let ids = if session.context_copy_stats().is_some()
                            && matches!(
                                session.identity(),
                                Some(
                                    qwen4exp::fitq_draft::PrefillIdentity::OryonA8_128
                                        | qwen4exp::fitq_draft::PrefillIdentity::HexagonA8_128
                                )
                            ) {
                            session.context_copy_step_with(exec, tokens[0], limit, k)?
                        } else {
                            session.speculative_step_with(exec, tokens[0], k)?
                        };
                        Output::Tokens(ids)
                    }
                    Op::Sample(t, draws) => Output::Tokens(vec![session
                        .sampled_step_with(exec, tokens[0], t, draws)?
                        as u32]),
                    Op::Rewind(start, ref kept) => {
                        session.rewind_to(exec, start, &[])?;
                        retained.clone_from(kept);
                        Output::Tokens(vec![])
                    }
                })
            };
            if decode {
                return execute(&mut cpu);
            }
            #[cfg(feature = "npu-prefill")]
            if let Some(exec) = &mut hybrid {
                return execute(exec);
            }
            if prefill {
                execute(&mut prompt)
            } else {
                execute(&mut cpu)
            }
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

pub(crate) struct Chat {
    slot: Option<Box<Slot>>,
    pos: usize,
    logits: Vec<f32>,
}

impl ChatState for Chat {
    fn pos(&self) -> usize {
        self.pos
    }
    fn logits(&self) -> &[f32] {
        &self.logits
    }
}

impl Native {
    fn dispatch_chats(&self, op: Op, tokens: &[u32]) -> Result<Vec<FitqChain>> {
        self.tx
            .as_ref()
            .ok_or_else(stopped)?
            .send(Batch {
                #[cfg(feature = "npu-prefill")]
                turbo: false,
                op,
                reset: false,
                tokens: tokens.to_vec(),
            })
            .map_err(|_| stopped())?;
        match self
            .rx
            .recv()
            .map_err(|_| stopped())?
            .map_err(|e| EngineError(e.to_string()))?
        {
            Output::Chats(rows) => Ok(rows),
            _ => Err(stopped()),
        }
    }
}

impl BatchEngine for Native {
    type Chat = Chat;
    fn continuous_cpu(&self) -> bool {
        false
    }
    fn continuous_http(&self) -> bool {
        self.multi && !self.turbo && !self.accelerated
    }
    fn neural_depth(&self) -> usize {
        self.max_depth
    }
    fn ragged(&self) -> bool {
        true
    }
    fn chat_fits(&self, count: usize, history: usize, _: usize) -> bool {
        // KV including MTP, two GDN banks, convolution, transient logits
        // and packed workspace. Charge unmaterialized pages on every join.
        let slot = self
            .ctx
            .next_multiple_of(2048)
            .saturating_mul(9856)
            .saturating_add(256 << 20);
        count <= 4
            && available().is_ok_and(|free| {
                free >= slot
                    .saturating_mul(count)
                    .saturating_add(history)
                    .saturating_add(512 << 20) as u64
            })
    }
    fn fork_chats(&self, _: usize, _: usize) -> Result<Vec<Chat>> {
        Err(EngineError("FITQ requires private prefill".into()))
    }
    fn new_chat(&self) -> Result<Chat> {
        Ok(Chat {
            slot: None,
            pos: 0,
            logits: vec![],
        })
    }
    fn chat_prefill(&self, c: &mut Chat, tokens: &[u32], _: bool) -> Result<()> {
        if tokens.is_empty() || tokens.len() > self.ctx - c.pos {
            return Err(EngineError("invalid peer prefill".into()));
        }
        let mut out = self
            .dispatch_chats(Op::Peer(c.slot.take()), tokens)?
            .pop()
            .ok_or_else(stopped)?;
        c.slot = out.slot;
        c.pos += tokens.len();
        c.logits = out.rows.pop().ok_or_else(stopped)?;
        Ok(())
    }
    fn chat_decode<'a>(
        &mut self,
        primary: Option<u32>,
        peers: impl Iterator<Item = (&'a mut Chat, u32)>,
    ) -> Result<&[f32]> {
        let (mut chats, ids): (Vec<_>, Vec<_>) = peers.unzip();
        let mut chains: Vec<_> = primary
            .into_iter()
            .chain(ids)
            .map(|t| Chain {
                tokens: vec![t],
                neural: 0,
            })
            .collect();
        self.chat_step(primary.is_some(), &mut chats, &mut chains)?;
        Ok(&self.logits)
    }
    fn chat_step(
        &mut self,
        primary: bool,
        peers: &mut [&mut Chat],
        chains: &mut [Chain],
    ) -> Result<Vec<Vec<Vec<f32>>>> {
        let offset = usize::from(primary);
        if chains.len() != peers.len() + offset
            || chains.len() > 4
            || peers.iter().any(|p| p.slot.is_none())
        {
            return Err(stopped());
        }
        let work = chains
            .iter_mut()
            .enumerate()
            .map(|(i, c)| FitqChain {
                slot: if i < offset {
                    None
                } else {
                    peers[i - offset].slot.take()
                },
                ids: std::mem::take(&mut c.tokens),
                neural: c.neural.min(self.max_depth),
                rows: vec![],
            })
            .collect();
        let out = self.dispatch_chats(Op::Verify(work), &[])?;
        let mut rows = vec![];
        for (i, c) in out.into_iter().enumerate() {
            let last = c.rows.last().ok_or_else(stopped)?;
            if i < offset {
                self.tokens.extend_from_slice(&c.ids[..c.rows.len()]);
                self.logits.clone_from(last);
            } else {
                let chat = &mut peers[i - offset];
                chat.slot = c.slot;
                chat.pos += c.rows.len();
                chat.logits.clone_from(last);
            }
            chains[i].tokens = c.ids;
            rows.push(c.rows);
        }
        Ok(rows)
    }
}

#[derive(Clone)]
pub struct Snapshot {
    turbo: bool,
    spec_start: usize,
    tokens: Vec<u32>,
    chunks: Vec<std::ops::Range<usize>>,
}
impl Engine for Native {
    type Snapshot = Snapshot;
    fn approximate_prompt(&self, mode: crate::engine::FastMode) -> bool {
        self.accelerated && self.turbo_opt_in && mode.is_turbo()
    }
    fn prepare_request_mode(&mut self, mode: crate::engine::FastMode) -> Result<()> {
        let turbo = self.approximate_prompt(mode);
        if self.turbo != turbo && !self.tokens.is_empty() {
            return Err(EngineError("FITQ mode change requires a reset".into()));
        }
        self.turbo = turbo;
        Ok(())
    }
    fn set_fast_mode(&mut self, mode: crate::engine::FastMode) {
        self.decode_turbo = mode.is_turbo();
    }
    // Turbo prompt arithmetic is a request property. The worker temporarily
    // sets strict decode controls during prompt evaluation.
    fn prepare_fast_experts(&mut self, mode: crate::engine::FastMode) -> Result<bool> {
        Ok(self.turbo && mode.is_turbo())
    }
    fn release_accelerators(&mut self) -> Result<()> {
        // SIGTERM exits the process without running Drop. Disconnect first,
        // then wait for staging and the device to be destroyed by their owner.
        self.stop();
        Ok(())
    }
    fn spec_budget(&self, predict: i64, decoded: usize) -> usize {
        let remaining = usize::try_from(predict)
            .unwrap_or(usize::MAX)
            .saturating_sub(decoded);
        // A suffix hit may verify more rows than recursive MTP can draft.
        self.copy_limit.set(remaining.min(128));
        remaining.saturating_sub(1)
    }
    fn arith_id(&self) -> String {
        if self.turbo {
            "fitq2-hexagon-turbo"
        } else if self.accelerated {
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
        self.copy_limit.set(0);
        self.spec_start = 0;
        self.chunks.clear();
        self.tokens.clear();
        self.logits.clear();
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty() || tokens.len() > 2048 || tokens.len() > self.ctx - self.tokens.len() {
            return Err(EngineError("invalid FITQ batch".into()));
        }
        self.row(Op::Prompt, tokens)?;
        self.chunks
            .push(self.tokens.len() - tokens.len()..self.tokens.len());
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
        if k == 0 || (self.turbo && !self.decode_turbo) {
            return Ok(None);
        }
        self.spec_start = self.tokens.len();
        let limit = self
            .copy_limit
            .replace(0)
            .max(k + 1)
            .min(self.ctx - self.tokens.len());
        let Output::Tokens(ids) = self.request(Op::Greedy(k, limit), &[token])? else {
            return Err(stopped());
        };
        let extra = &ids[..ids.len() - 1];
        self.tokens.extend_from_slice(extra);
        self.counters.0 += k.max(extra.len()) as u64;
        self.counters.1 += extra.len() as u64;
        Ok(Some((extra.to_vec(), ids)))
    }
    fn spec_rewind(&mut self, keep: usize) -> Result<()> {
        let end = self
            .spec_start
            .checked_add(keep)
            .filter(|&n| n <= self.tokens.len() && n >= self.chunks.last().map_or(0, |r| r.end))
            .ok_or_else(|| EngineError("invalid FITQ rewind".into()))?;
        if end < self.tokens.len() {
            if keep > 128 {
                return Err(EngineError("FITQ rewind exceeds verify window".into()));
            }
            let kept = self.tokens[self.spec_start..end].to_vec();
            self.request(Op::Rewind(self.spec_start, kept), &[])?;
            self.tokens.truncate(end);
            self.logits.clear();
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
        Ok(Some((ids, vec![vec![]])))
    }
    fn elastic_growth(&self, rows: usize) -> usize {
        if self.multi {
            rows.saturating_mul(8960 + 896 * usize::from(self.max_depth > 0))
        } else {
            0
        }
    }
    fn elastic_peer_bytes(&self) -> usize {
        self.ctx
            .next_multiple_of(2048)
            .saturating_mul(9856)
            .saturating_add(256 << 20)
    }
    fn elastic_active(&self) -> usize {
        if self.multi {
            self.tokens
                .len()
                .saturating_mul(8960 + 896 * usize::from(self.max_depth > 0))
        } else {
            self.state_size_hint()
        }
    }
    fn elastic_slabs(&mut self, allowance: Option<usize>) -> usize {
        if self.multi {
            if let Ok(Output::Slabs(bytes)) = self.request(Op::Slabs(allowance), &[]) {
                return bytes;
            }
        }
        0
    }
    // Park the replay schedule in RAM. No persistent state_id is advertised.
    fn state_size_hint(&self) -> usize {
        17 + 4 * self.tokens.len() + 16 * self.chunks.len()
    }
    fn save_state(&mut self, w: &mut dyn io::Write) -> Result<()> {
        let mut write = |b: &[u8]| w.write_all(b).map_err(|e| EngineError(e.to_string()));
        write(&[u8::from(self.turbo)])?;
        write(&self.spec_start.to_le_bytes())?;
        write(&self.chunks.len().to_le_bytes())?;
        for c in &self.chunks {
            write(&c.start.to_le_bytes())?;
            write(&c.end.to_le_bytes())?;
        }
        for token in &self.tokens {
            write(&token.to_le_bytes())?;
        }
        Ok(())
    }
    fn load_state(&mut self, r: &mut dyn io::Read, n: usize) -> Result<()> {
        let bad = || EngineError("invalid FITQ replay schedule".into());
        let mut read = |b: &mut [u8]| r.read_exact(b).map_err(|_| bad());
        let mut mode = [0];
        read(&mut mode)?;
        if mode[0] != u8::from(self.turbo) || n > self.ctx {
            return Err(bad());
        }
        let mut word = || -> Result<usize> {
            let mut b = [0; size_of::<usize>()];
            read(&mut b)?;
            Ok(usize::from_le_bytes(b))
        };
        let spec_start = word()?;
        let count = word()?;
        if count > n || spec_start > n {
            return Err(bad());
        }
        let mut chunks = Vec::with_capacity(count);
        let mut end = 0;
        for _ in 0..count {
            let c = word()?..word()?;
            if c.start < end || c.end > n || c.is_empty() || c.len() > 2048 {
                return Err(bad());
            }
            end = c.end;
            chunks.push(c);
        }
        let mut tokens = Vec::with_capacity(n);
        for _ in 0..n {
            let mut b = [0; 4];
            read(&mut b)?;
            let token = u32::from_le_bytes(b);
            if token as usize >= self.vocab {
                return Err(bad());
            }
            tokens.push(token);
        }
        self.replay(&tokens, &chunks)?;
        self.spec_start = spec_start;
        Ok(())
    }
    fn snapshot(&mut self) -> Result<Snapshot> {
        Ok(Snapshot {
            turbo: self.turbo,
            spec_start: self.spec_start,
            tokens: self.tokens.clone(),
            chunks: self.chunks.clone(),
        })
    }
    fn snapshot_bytes(s: &Snapshot) -> usize {
        s.tokens.len() * 4 + s.chunks.len() * size_of::<std::ops::Range<usize>>()
    }
    fn restore(&mut self, s: &Snapshot) -> Result<()> {
        if s.turbo != self.turbo {
            return Err(EngineError("FITQ precision mismatch".into()));
        }
        self.replay(&s.tokens, &s.chunks)?;
        self.spec_start = s.spec_start;
        Ok(())
    }
}

#[test]
fn fitq_verified_bonus_and_rewind() {
    let mut engine = Native::launch(16, 8, |requests, replies| {
        replies.send(Ok(Output::Ready(false))).unwrap();
        for batch in requests {
            let reply = match batch.op {
                Op::Prompt => {
                    assert!(batch.reset);
                    assert_eq!(batch.tokens, [0, 1]);
                    Output::Row(vec![0.; 8])
                }
                Op::Rewind(2, kept) => {
                    assert_eq!(kept, [2, 3]);
                    Output::Tokens(vec![])
                }
                Op::Greedy(3, 4) => {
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
    sampler.p.presence_penalty = 0.5;
    assert!(
        crate::generate::sample_tree(&mut engine, &mut sampler, 4, false)
            .unwrap()
            .is_none()
    );
    sampler.p.presence_penalty = 0.;
    assert_eq!(
        crate::generate::sample_tree(&mut engine, &mut sampler, 4, false)
            .unwrap()
            .unwrap()
            .0,
        [6]
    );
    assert_eq!(engine.tokens, [0, 1, 2, 3, 4]);
    engine.release_accelerators().unwrap();
    assert!(engine.owner.is_none());
}

#[test]
fn parked_replay_preserves_interleaved_prompt_and_decode_boundaries() {
    let mut native = Native::launch(4096, 8, |requests, replies| {
        replies.send(Ok(Output::Ready(true))).unwrap();

        for (step, batch) in requests.into_iter().enumerate() {
            match step % 3 {
                0 => {
                    assert!(batch.reset);
                    assert!(matches!(batch.op, Op::Prompt));
                    assert_eq!(batch.tokens, [1, 2]);
                }
                1 => {
                    assert!(!batch.reset);
                    assert!(matches!(batch.op, Op::Decode));
                    assert_eq!(batch.tokens, [3]);
                }
                _ => {
                    assert!(!batch.reset);
                    assert!(matches!(batch.op, Op::Prompt));
                    assert_eq!(batch.tokens, [4, 5]);
                }
            }
            replies.send(Ok(Output::Row(vec![0.; 8]))).unwrap();
        }
        Ok(())
    })
    .unwrap();
    native.prefill(&[1, 2]).unwrap();
    native.decode(3).unwrap();
    native.prefill(&[4, 5]).unwrap();
    let mut saved = native.save_state_vec().unwrap();
    assert_eq!(saved.len(), native.state_size_hint());
    native.reset();
    native.load_state(&mut &saved[..], 5).unwrap();
    assert_eq!(native.tokens, [1, 2, 3, 4, 5]);
    saved[0] ^= 1;
    assert!(native.load_state(&mut &saved[..], 5).is_err());
    assert!(native.load_state(&mut &[][..], usize::MAX).is_err());
}
#[test]
fn turbo_snapshot_cannot_cross_into_either_exact_prompt_mode() {
    use crate::engine::{FastConfig, FastMode};
    let mut engine = Native::launch(16, 8, |requests, replies| {
        replies.send(Ok(Output::Ready(true))).unwrap();
        for batch in requests {
            assert!(batch.reset);
            replies.send(Ok(Output::Row(vec![0.; 8]))).unwrap();
        }
        Ok(())
    })
    .unwrap();
    let turbo = FastMode::Turbo(FastConfig::default_turbo());
    engine.turbo_opt_in = false;
    assert!(!engine.approximate_prompt(turbo));
    engine.turbo_opt_in = true;
    let mut cache = crate::cache::PrefixCache::new(4);
    cache.park_budget = 1 << 20;
    for next in [
        FastMode::Strict,
        FastMode::NearLossless(FastConfig::default_near_lossless()),
    ] {
        cache.prepare_mode(&mut engine, FastMode::Strict).unwrap();
        if cache.tokens.is_empty() {
            engine.prefill(&[1, 2]).unwrap();
            cache.appended(&[1, 2]);
        }
        cache.record_last_prompt(&[1, 2], &[1.]);
        cache.prepare_mode(&mut engine, turbo).unwrap();
        assert!(cache.cached_prompt_logits(&[1, 2]).is_none());
        cache.record_last_prompt_turbo(&[1, 2], &[2.]);
        assert_eq!(
            cache.cached_prompt_logits_for(&[1, 2], crate::cache::TaintReuse::Turbo),
            Some([2.].as_slice())
        );
        assert!(cache.tokens.is_empty());
        assert_eq!(engine.n_past(), 0);
        engine.set_fast_mode(FastMode::Strict);
        assert!(engine.prepare_fast_experts(turbo).unwrap());
        engine.prefill(&[1, 2]).unwrap();
        let snapshot = engine.snapshot().unwrap();
        cache.appended(&[1, 2]);
        cache.mark_prefill_taint(0);
        cache.prepare_mode(&mut engine, next).unwrap();
        assert!(cache.tokens.is_empty());
        assert_eq!(cache.strict_taint_pos(), None);
        assert_eq!(cache.cached_prompt_logits(&[1, 2]), Some([1.].as_slice()));
        assert_eq!(engine.n_past(), 0);
        assert!(engine.restore(&snapshot).is_err());
        assert!(!engine.prepare_fast_experts(next).unwrap());
        cache
            .prepare_with_taint(
                &mut engine,
                &[1, 2, 3],
                true,
                crate::cache::TaintReuse::Strict,
            )
            .unwrap();
        assert_eq!(cache.tokens, [1, 2]);
        assert_eq!(engine.n_past(), 2);
    }
}
#[test]
fn fitq_modes_keep_exact_prefill_and_recursive_mtp() {
    use crate::engine::{FastConfig, FastMode};
    let mut engine = Native::launch(16, 8, |requests, replies| {
        replies.send(Ok(Output::Ready(false))).unwrap();
        for batch in requests {
            let output = match batch.op {
                Op::Prompt => Output::Row(vec![0.; 8]),
                Op::Greedy(5, 6) => Output::Tokens(vec![3]),
                _ => panic!("unexpected operation"),
            };
            replies.send(Ok(output)).unwrap();
        }
        Ok(())
    })
    .unwrap();
    engine.max_depth = 5;
    engine.spec_set_depth(5);
    for mode in [
        FastMode::NearLossless(FastConfig::default_near_lossless()),
        FastMode::Turbo(FastConfig::default_turbo()),
        FastMode::Strict,
    ] {
        engine.prepare_request_mode(mode).unwrap();
        engine.set_fast_mode(FastMode::Strict);
        assert!(!engine.prepare_fast_experts(mode).unwrap());
        assert_eq!(engine.arith_id(), "fitq2-oryon-a8");
        engine.prefill(&[1]).unwrap();
        engine.select_decode_mode(mode, false).unwrap();
        assert_eq!(
            engine.decode_spec_argmax(2).unwrap(),
            Some((vec![], vec![3]))
        );
    }
    assert_eq!(engine.spec_counters(), (15, 0));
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

    #[cfg(target_arch = "aarch64")]
    #[test]
    fn fitq_ragged_chats_match_independent_targets() {
        let dir = tempfile::tempdir().unwrap();
        testkit::write(dir.path());
        let model = FitqModel::open(dir.path(), false).unwrap();
        let views = model.load().unwrap();
        for b in [2, 4] {
            let path = dir.path().to_owned();
            let mut native = Native::launch(64, 128, move |requests, replies| {
                let model = FitqModel::open(&path, false)?;
                let views = model.load()?;
                let mut target = testkit::mtp_session(&views)?;
                target.set_context_copy(true)?;
                run(
                    requests,
                    replies,
                    &mut target,
                    Executor::Cpu,
                    Executor::Cpu,
                    #[cfg(feature = "npu-prefill")]
                    None,
                );
                Ok(())
            })
            .unwrap();
            native.multi = true;
            native.max_depth = 3;
            let mut solo: Vec<_> = (0..b).map(|_| testkit::session(&views).unwrap()).collect();
            let mut peers: Vec<_> = (1..b).map(|_| native.new_chat().unwrap()).collect();
            for (i, session) in solo.iter_mut().enumerate() {
                let ids = vec![3 + i as u32; i + 2];
                let row = session.prefill(&mut Executor::Cpu, &ids).unwrap();
                if i == 0 {
                    assert_eq!(native.prefill(&ids).unwrap(), row);
                } else {
                    native.chat_prefill(&mut peers[i - 1], &ids, true).unwrap();
                    assert_eq!(peers[i - 1].logits, row);
                }
            }
            for step in 0..5 {
                let mut expected = vec![];
                let mut chains = vec![];
                for (i, e) in solo.iter_mut().enumerate() {
                    let mut ids = vec![7 + i as u32];
                    let mut rows = vec![];
                    if step == 3 {
                        // Saturate all 64 rows at B=4, then check that a
                        // correction in every slot survives another burst.
                        let row = e.step(ids[0]).unwrap();
                        ids.resize(16, (crate::sampling::argmax(&row) + 1) % 128);
                        rows.push(row);
                    } else if step != 2 {
                        for j in 0..=i + 1 {
                            let row = e.step(ids[j]).unwrap();
                            let t = crate::sampling::argmax(&row);
                            rows.push(row);
                            if j == i + 1 {
                                break;
                            }
                            if step == 1 && i % 2 == 0 {
                                ids.push((t + 1) % 128);
                                break;
                            }
                            ids.push(t);
                        }
                    }
                    expected.push(rows);
                    chains.push(Chain {
                        tokens: ids,
                        neural: if step == 2 { 1 } else { 0 },
                    });
                }
                let got = native
                    .chat_step(true, &mut peers.iter_mut().collect::<Vec<_>>(), &mut chains)
                    .unwrap();
                for i in 0..b {
                    if step == 2 {
                        for &id in &chains[i].tokens[..got[i].len()] {
                            expected[i].push(solo[i].step(id).unwrap());
                        }
                    }
                    assert_eq!(got[i], expected[i]);
                    assert_eq!(
                        solo[i].position(),
                        if i == 0 {
                            native.n_past()
                        } else {
                            peers[i - 1].pos
                        }
                    );
                }
            }
        }
    }

    #[test]
    fn rewind_continuation_and_reset_match_plain() {
        let dir = tempfile::tempdir().unwrap();
        testkit::write(dir.path());
        let path = dir.path().to_owned();
        let mut engine = Native::launch(64, 128, move |requests, replies| {
            let model = FitqModel::open(&path, false)?;
            let views = model.load()?;
            let mut session = testkit::mtp_session(&views)?;
            run(
                requests,
                replies,
                &mut session,
                Executor::Cpu,
                Executor::Cpu,
                #[cfg(feature = "npu-prefill")]
                None,
            );
            Ok(())
        })
        .unwrap();
        let model = FitqModel::open(dir.path(), false).unwrap();
        let views = model.load().unwrap();
        let mut plain = testkit::session(&views).unwrap();
        for reset in [false, true] {
            engine.reset();
            plain.reset();
            let prompt = [1, 2, 3];
            engine.prefill(&prompt).unwrap();
            plain.prefill(&mut Executor::Cpu, &prompt).unwrap();
            engine.request(Op::Greedy(5, 6), &[4]).unwrap();
            engine.request(Op::Rewind(3, vec![4]), &[]).unwrap();
            if reset {
                engine.reset();
                plain.reset();
            } else {
                plain.step(4).unwrap();
            }
            assert_eq!(engine.decode(5).unwrap(), plain.step(5).unwrap());
        }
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
