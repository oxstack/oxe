//! One owner thread keeps the model, borrowed views, pinned pool and causal
//! state together. A bounded rendezvous never queues unbounded logits or KV.
mod spec;
use crate::engine::{CascadeCheckpoint, Engine, EngineError, Result};
use fitq::counters::ExpertMonitor;
use fitq::state::{Layout, Transfer};
use oxe_control::status::ExpertResidency;
use qwen4exp::{
    fitq_admission::{FitqAdmissionEstimate, FitqExpertResidency},
    fitq_experts::{CpuTeam, Executor},
    fitq_model::FitqModel,
    FitqQwen4Engine,
};
use sha2::{Digest, Sha256};
use std::sync::Arc;
use std::{
    io,
    path::Path,
    sync::mpsc::{sync_channel, Receiver, SyncSender},
};

use oxe_control::checkpoint::NativeFamily as Architecture;
use qwen4exp::fitq_admission::qwen_depth;
pub use qwen4exp::fitq_admission::DEFAULT_DRAFT_DEPTH;

fn architecture(path: &Path) -> io::Result<Architecture> {
    oxe_control::checkpoint::inspect(path)?
        .and_then(|info| info.native_family())
        .ok_or_else(|| io::Error::other("unsupported FITQ target"))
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
    active: bool,
    layout: Layout,
    experts: ExpertMonitor,
    mut run: impl FnMut(Batch) -> io::Result<Output>,
) -> io::Result<()> {
    if replies
        .send(Ok(Output::Ready(active, layout, "cpu", experts)))
        .is_err()
    {
        return Ok(());
    }
    for batch in requests {
        let result = run(batch);
        if replies.send(result).is_err() {
            break;
        }
    }
    Ok(())
}
use crate::batch::qwen4_driver::{BatchEngine, Chain, ChatState};
use qwen4exp::fitq_engine::batch::{Chain as FitqChain, Slot};
enum Op {
    Save,
    Load(Arc<Vec<u8>>),
    Slabs(Option<usize>),
    Peer(Option<Box<Slot>>),
    Verify(Vec<FitqChain>),
    Rewind(usize, Vec<u32>),
    Prompt,
    Decode,
    Greedy(usize, usize, Vec<u32>),
    Linear(Vec<u32>),
    Score(usize),
    Trim(usize, Vec<u32>),
    Sample(f64, [f64; 3]),
}
impl Op {
    fn is_prefill(&self) -> bool {
        matches!(self, Self::Prompt | Self::Peer(_))
    }
}

#[test]
fn fitq_only_prompts_use_the_prefill_pool() {
    assert!(Op::Prompt.is_prefill());
    assert!(Op::Peer(None).is_prefill());
    for op in [
        Op::Decode,
        Op::Sample(1., [0.; 3]),
        Op::Greedy(3, 4, vec![]),
        Op::Linear(vec![1, 2]),
        Op::Score(3),
        Op::Verify(vec![]),
        Op::Trim(0, vec![]),
        Op::Rewind(0, vec![]),
        Op::Save,
        Op::Load(Arc::default()),
    ] {
        assert!(!op.is_prefill());
    }
}

enum Output {
    Slabs(usize),
    Chats(Vec<FitqChain>),
    Ready(bool, Layout, &'static str, ExpertMonitor),
    Verified {
        ids: Vec<u32>,
        proposed: usize,
        copy: bool,
    },
    Sampled(u32, bool),
    State(Vec<u8>),
    Row(Vec<f32>),
    Tokens(Vec<u32>),
    Points((Vec<u32>, Vec<Vec<f32>>)),
}
type Replies = SyncSender<io::Result<Output>>;
struct Batch {
    op: Op,
    reset: bool,
    tokens: Vec<u32>,
}
struct TargetPlan {
    arch: Architecture,
    depth: usize,
    companion: Option<(std::path::PathBuf, u64)>,
}

pub struct Native {
    kv_layout: &'static str,
    multi: bool,
    tx: Option<SyncSender<Batch>>,
    owner: Option<std::thread::JoinHandle<()>>,
    accelerated: bool,
    emulated: bool,
    experts: ExpertMonitor,
    external: bool,
    cascade: CascadeCheckpoint,
    readout: &'static str,
    layout: Layout,
    model_key: [u8; 32],
    // Length of the contiguous device prefix. None denotes a noncanonical
    // submission (e.g. an explicit checkpoint inside a full device tile).
    device_end: Option<usize>,
    sampled_mtp: bool,
    copies: spec::Copies,
    neural: spec::NeuralDepth,
    copy_limit: std::cell::Cell<usize>,
    max_depth: usize,
    depth: usize,
    spec_start: usize,
    rx: Receiver<io::Result<Output>>,
    ctx: usize,
    vocab: usize,
    tokens: Vec<u32>,
    logits: Vec<f32>,
}
fn residency(monitor: &ExpertMonitor) -> ExpertResidency {
    let total = monitor.total;
    let mut resident = total;
    let mut all_warm = 0;
    for layer in monitor.ready.iter() {
        let ready = layer.load(std::sync::atomic::Ordering::Relaxed);
        resident = resident.min(ready);
        all_warm += usize::from(ready == total);
    }
    ExpertResidency {
        resident,
        total,
        all_warm,
        layers: monitor.ready.len(),
    }
}

fn stopped() -> EngineError {
    EngineError("FITQ inference thread stopped".into())
}
impl Native {
    fn active_backend(&self) -> &'static str {
        match (self.accelerated, self.emulated, self.readout) {
            (false, _, "metal-resident-v1") => "CPU + Metal FITQ projections",
            (false, _, "metal") => "CPU + Metal FITQ head",
            (false, _, "adreno") => "CPU + Adreno",
            (false, _, _) => "CPU",
            (true, true, "adreno") => "Hexagon emulator + Adreno",
            (true, true, "metal-resident-v1") => "Hexagon emulator + Metal FITQ projections",
            (true, true, "metal") => "Hexagon emulator + Metal FITQ head",
            (true, true, _) => "Hexagon emulator",
            (true, false, "adreno") => "Hexagon NPU prefill + Adreno",
            (true, false, _) => "Hexagon NPU prefill",
        }
    }

    pub fn engine_status(&self, streamed: bool) -> serde_json::Value {
        let experts = residency(&self.experts);
        serde_json::json!({
            "format": "fitq2", "precision": "a8_verified", "streamed_experts": streamed,
            "kv": self.kv_layout, "active_backend": self.active_backend(),
            "expert_slots_per_layer": experts.resident, "experts_per_layer": experts.total,
        })
    }

    fn greedy_round(&mut self, token: u32, op: Op) -> Result<(Vec<u32>, Vec<u32>)> {
        self.spec_start = self.tokens.len();
        let depth = match &op {
            Op::Greedy(k, ..) => *k,
            Op::Linear(block) => block.len() - 1,
            _ => return Err(stopped()),
        };
        let (ids, proposed, copy) = match self.request(op, &[token])? {
            Output::Verified {
                ids,
                proposed,
                copy,
            } => (ids, proposed, copy),
            Output::Tokens(ids) => (ids, depth, false),
            _ => return Err(stopped()),
        };
        let extra = &ids[..ids.len() - 1];
        self.tokens.extend_from_slice(extra);
        self.copies.commit(&[token]);
        self.record_drafts(proposed, extra.len(), copy);
        if self.linear_capable() && !copy {
            self.neural.observe(proposed, extra.len());
        }
        Ok((extra.to_vec(), ids))
    }

    fn record_drafts(&mut self, proposed: usize, accepted: usize, copy: bool) {
        let stage = if copy {
            &mut self.cascade.sam
        } else if self.external {
            &mut self.cascade.dflash2
        } else {
            &mut self.cascade.mtp
        };
        stage.0 += proposed as u64;
        stage.1 += accepted as u64;
    }

    pub fn open(
        path: &Path,
        ctx: usize,
        threads: (Option<usize>, Option<usize>),
        mode: FitqExpertResidency,
        preverified: bool,
        depth: usize,
        backend: Option<&'static str>,
    ) -> io::Result<Self> {
        Self::open_with_draft(
            path,
            ctx,
            threads,
            mode,
            preverified,
            (depth, None),
            backend,
        )
    }
    pub fn open_with_draft(
        path: &Path,
        ctx: usize,
        threads: (Option<usize>, Option<usize>),
        mode: FitqExpertResidency,
        preverified: bool,
        spec: (usize, Option<&Path>),
        backend: Option<&'static str>,
    ) -> io::Result<Self> {
        use oxe_control::checkpoint::{inspect, MANIFEST};
        let (depth, draft) = spec;
        let mut identity = Sha256::new();
        let mut record = |dir: &Path| -> io::Result<_> {
            let info = inspect(dir)?
                .filter(|i| i.format == "fitq2")
                .ok_or_else(|| io::Error::other("expected FITQ2 directory"))?;
            std::io::copy(&mut std::fs::File::open(dir.join(MANIFEST))?, &mut identity)?;
            Ok(info)
        };
        let target = record(path)?;
        let arch = target
            .native_family()
            .ok_or_else(|| io::Error::other("unsupported FITQ target"))?;
        let companion = if let Some(dir) = draft {
            let d = record(dir)?;
            if depth == 0 || !target.matches_draft(&d) {
                return Err(io::Error::other(
                    "FITQ DFlash2 target identity or depth mismatch",
                ));
            }
            let limits = fitq::dflash::admission(dir, ctx)?;
            if depth > limits.max_depth {
                return Err(io::Error::other("FITQ draft depth exceeds companion block"));
            }
            let workspace = limits.workspace;
            let charge = d
                .disk_bytes
                .checked_add(workspace)
                .ok_or_else(|| io::Error::other("DFlash2 budget overflow"))?;
            Some((dir.to_owned(), charge))
        } else {
            None
        };
        let external = companion.is_some();
        let mut native = Self::open_target(
            path,
            ctx,
            threads,
            mode,
            preverified,
            TargetPlan {
                arch,
                depth,
                companion,
            },
            backend,
        )?;
        native.emulated = native.accelerated && backend == Some("emu");
        native.external = external;
        crate::routing::opened(native.active_backend());
        native.kv_layout = match arch {
            Architecture::Mini => "f32",
            Architecture::Nano => "tq4",
            Architecture::Qwen => "q4_0",
        };
        identity.update(native.arith_id());
        identity.update([u8::from(native.max_depth > 0)]);
        // External Qwen drafts now persist the copy ladder alongside their KV.
        if arch == Architecture::Qwen && external {
            identity.update(b"copy-v1");
        }
        native.model_key = identity.finalize().into();
        Ok(native)
    }
    fn open_target(
        path: &Path,
        ctx: usize,
        threads: (Option<usize>, Option<usize>),
        mode: FitqExpertResidency,
        preverified: bool,
        plan: TargetPlan,
        backend: Option<&'static str>,
    ) -> io::Result<Self> {
        let TargetPlan {
            arch,
            depth,
            companion,
        } = plan;
        #[cfg(target_os = "macos")]
        if mode != FitqExpertResidency::Resident || matches!(backend, Some("device")) {
            return Err(io::Error::other(
                "FITQ on macOS requires resident weights and CPU or emulated prefill",
            ));
        }
        if depth > 8 {
            return Err(io::Error::other("FITQ draft depth exceeds eight"));
        }
        let external = companion.is_some();
        let budget = available()?
            .checked_sub(companion.as_ref().map_or(0, |d| d.1))
            .ok_or_else(|| io::Error::other("insufficient DFlash2 memory"))?;
        let load_draft = move || {
            companion
                .map(|(dir, charge)| fitq::dflash::DFlash2::open(&dir, ctx, charge))
                .transpose()
        };
        let path = path.to_owned();
        match arch {
            Architecture::Mini => {
                let mut native = Self::launch(ctx, 130560, move |requests, replies| {
                    use model::fitq_minicpm5::{Checkpoint, Engine, Prefill};
                    if mode != FitqExpertResidency::Resident {
                        return Err(io::Error::other("MiniCPM5 requires resident experts"));
                    }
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
                    let hidden = if !external && depth > 0 {
                        ctx as u64 * 2048 * 4
                    } else {
                        0
                    };
                    let mut session = Engine::new(
                        &checkpoint,
                        ctx,
                        budget.saturating_sub(reserved + hidden),
                        Some(&pool),
                    )?;
                    if let Some(d) = load_draft()? {
                        session.attach_dflash(d, depth)?;
                    } else if depth > 0 {
                        session.enable_mtp(hidden)?;
                    }
                    target_loop(
                        requests,
                        replies,
                        reserved > 0,
                        session.state_layout(),
                        session.expert_monitor(),
                        |batch| {
                            if batch.reset {
                                session.rewind(0, None)?;
                            }
                            let ids = &batch.tokens;
                            Ok(match batch.op {
                                Op::Save => {
                                    let mut state = Vec::new();
                                    session.transfer_state(
                                        Transfer::Save(&mut state),
                                        session.position(),
                                    )?;
                                    Output::State(state)
                                }
                                Op::Load(state) => {
                                    session.transfer_state(Transfer::Load(&state), ids.len())?;
                                    Output::Tokens(vec![])
                                }
                                Op::Prompt => Output::Row(session.prefill(ids, &mut prefill)?),
                                Op::Decode => Output::Row(session.decode(ids[0])?),
                                Op::Greedy(k, _, _) => {
                                    Output::Tokens(session.speculative(ids[0], k)?)
                                }
                                Op::Score(k) => Output::Points(session.score_points(ids[0], k)?),
                                Op::Trim(start, keep) | Op::Rewind(start, keep) => {
                                    session.rewind(start + keep.len(), None)?;
                                    Output::Tokens(vec![])
                                }
                                _ => {
                                    return Err(io::Error::other("unsupported MiniCPM5 operation"))
                                }
                            })
                        },
                    )
                })?;
                native.depth = depth;
                native.max_depth = depth;
                return Ok(native);
            }
            Architecture::Nano => {
                let mut native = Self::launch(ctx, 262144, move |requests, replies| {
                    use nemoexp::fitq_nemo::{NemoFitq, NemoFitqResidency};
                    let residency = match mode {
                        FitqExpertResidency::Resident => NemoFitqResidency::Resident,
                        FitqExpertResidency::Streamed { hot_bytes } => {
                            NemoFitqResidency::Streamed {
                                hot_bytes: usize::try_from(hot_bytes).map_err(io::Error::other)?,
                            }
                        }
                    };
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
                    if let Some(d) = load_draft()? {
                        session.attach_dflash(d, depth)?;
                    } else if depth > 0 && !session.has_mtp() {
                        return Err(io::Error::other("missing Nano MTP layer"));
                    }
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
                    let active = stage.is_some();
                    #[cfg(not(feature = "npu-prefill"))]
                    let active = false;
                    target_loop(
                        requests,
                        replies,
                        active,
                        session.state_layout(),
                        session.expert_monitor(),
                        |batch| {
                            if batch.reset {
                                session.reset();
                            }
                            let ids = &batch.tokens;
                            Ok(match batch.op {
                                Op::Save => {
                                    let mut state = Vec::new();
                                    session.transfer_state(
                                        Transfer::Save(&mut state),
                                        session.position(),
                                    )?;
                                    Output::State(state)
                                }
                                Op::Load(state) => {
                                    session.transfer_state(Transfer::Load(&state), ids.len())?;
                                    Output::Tokens(vec![])
                                }
                                Op::Prompt | Op::Decode => {
                                    #[cfg(feature = "npu-prefill")]
                                    if let Some(stage) = &mut stage {
                                        if ids.len() >= 64 {
                                            return session
                                                .prefill_hexagon_last(ids, stage)
                                                .map(Output::Row);
                                        }
                                    }
                                    Output::Row(session.prefill_last(ids)?)
                                }
                                Op::Greedy(k, _, _) => {
                                    Output::Tokens(session.speculative(ids[0], k)?)
                                }
                                Op::Score(k) => Output::Points(session.score_points(ids[0], k)?),
                                Op::Trim(start, keep) => {
                                    session.trim_verified(start, &keep)?;
                                    Output::Tokens(vec![])
                                }
                                Op::Rewind(start, keep) => {
                                    session.rewind_verified(start, &keep)?;
                                    Output::Tokens(vec![])
                                }
                                _ => return Err(io::Error::other("unsupported Nano operation")),
                            })
                        },
                    )
                })?;
                native.depth = depth;
                native.max_depth = depth;
                return Ok(native);
            }
            Architecture::Qwen => (),
        }

        let depth = qwen_depth(depth, external);
        let mtp = depth > 0 && !external;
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
            let checkpoints = qwen4exp::fitq_admission::verify_workspace(depth)?;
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
            let estimate = |npu, pipeline| {
                FitqAdmissionEstimate::new(
                    weights,
                    mode,
                    ctx.next_multiple_of(2048) as u64,
                    (2 << 30)
                        + checkpoints as u64
                        + extra
                        + if mtp { 68 << 20 } else { 0 }
                        + pipeline,
                    npu,
                )
            };
            #[cfg(feature = "npu-device")]
            let (sessions, requested) = if matches!(backend, Some("auto" | "device")) {
                let (sessions, bytes) = oxn::fitq::Staging::pipeline_plan(
                    std::env::var("OXN_DEVICE_SESSIONS").ok().as_deref(),
                    budget.saturating_sub(estimate(true, 0)?.total),
                )
                .map_err(io::Error::other)?;
                (sessions, estimate(true, bytes)?)
            } else {
                (1, estimate(backend.is_some(), 0)?)
            };
            #[cfg(not(feature = "npu-device"))]
            let requested = estimate(backend.is_some(), 0)?;
            // Preserve CPU admission for memory-constrained auto requests.
            // An explicit accelerator must fit before any weights are loaded.
            let (plan, backend) = if backend == Some("auto")
                && requested.total > budget
                && matches!(mode, FitqExpertResidency::Streamed { .. })
            {
                (estimate(false, 0)?, None)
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
            session.set_context_copy(depth > 0)?;
            if let Some(d) = load_draft()? {
                session.attach_dflash(d, depth)?;
            }
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            let metal = match std::env::var("OXE_FITQ2").as_deref() {
                _ if std::env::var("OXE_METAL").is_ok_and(|v| v.trim() == "off") => false,
                Err(std::env::VarError::NotPresent) | Ok("off") => false,
                Ok(policy @ ("auto" | "on")) => {
                    let enabled = if budget - plan.total >= 512 << 20 {
                        session.enable_metal()
                    } else {
                        Err(io::Error::other("insufficient FITQ Metal headroom"))
                    };
                    match enabled {
                        Ok(()) => {
                            eprintln!("FITQ Metal trunk, experts and readout enabled");
                            true
                        }
                        Err(e)
                            if policy == "auto"
                                && !std::env::var("OXE_FORBID_FALLBACK")
                                    .is_ok_and(|v| v.trim() == "1") =>
                        {
                            eprintln!("FITQ Metal unavailable, using CPU ({e})");
                            false
                        }
                        Err(e) => return Err(e),
                    }
                }
                _ => return Err(io::Error::other("OXE_FITQ2 expects off, auto or on")),
            };
            #[cfg(not(all(target_os = "macos", target_arch = "aarch64")))]
            let metal = false;
            let gpu = if !cfg!(target_os = "macos")
                && !metal
                && mtp
                && budget - plan.total >= 512 << 20
            {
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
            let head = depth > 0
                && room - plan.total >= 176 << 20
                && discover_head(&path, metal, |p| match session.load_discovered_head(p) {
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
                    "auto" | "device" => match oxn::device::Device::open(sessions) {
                        Ok(d) => {
                            eprintln!("FITQ pipelined MoE sessions={sessions}");
                            Staging::new_pipelined(device.insert(d), CAPACITY)
                        }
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
                            let banks = mtp
                                && std::env::var("OXE_FITQ_MTP_KEY_EXACT_NPU").as_deref()
                                    == Ok("1");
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
                        eprintln!("FITQ active prefill backend {kind}");
                        let dt = dt.for_hybrid_decode();
                        run(
                            requests,
                            replies,
                            &mut session,
                            Executor::CpuTeam(&dt),
                            prompt,
                            Some((&pt, stage)),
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
                Executor::CpuTeam(&dt),
                prompt,
                #[cfg(feature = "npu-prefill")]
                None,
            );
            Ok(())
        })?;
        native.multi = !external;
        native.sampled_mtp = mtp;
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
        let Output::Ready(accelerated, layout, readout, experts) =
            rx.recv().map_err(io::Error::other)??
        else {
            return Err(io::Error::other("FITQ startup failed"));
        };
        Ok(Self {
            multi: false,
            tx: Some(tx),
            owner: Some(owner),
            accelerated,
            emulated: false,
            experts,
            external: false,
            cascade: CascadeCheckpoint::default(),
            kv_layout: "q4_0",
            readout,
            layout,
            model_key: [0; 32],
            device_end: Some(0),
            sampled_mtp: false,
            copies: Default::default(),
            neural: Default::default(),
            copy_limit: std::cell::Cell::new(0),
            max_depth: 0,
            depth: 0,
            spec_start: 0,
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
                tokens: if matches!(op, Op::Save) {
                    self.tokens.clone()
                } else {
                    tokens.to_vec()
                },
                op,
                reset: self.tokens.is_empty(),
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
fn discover_head(dir: &Path, metal: bool, mut load: impl FnMut(&Path) -> bool) -> bool {
    // A CPU sidecar would take precedence over Metal in greedy_proposal.
    if metal {
        return false;
    }
    let regular = |path: &Path| path.symlink_metadata().is_ok_and(|m| m.is_file());
    let canonical = dir.join("lm_head.svd256.fqsv");
    let draft = dir.join("draft.fqsv");
    for path in [&canonical, &draft] {
        if regular(path) && load(path) {
            return true;
        }
    }
    if let Ok(entries) = std::fs::read_dir(dir) {
        for path in entries
            .flatten()
            .map(|e| e.path())
            .filter(|path| {
                path.extension().is_some_and(|x| x == "fqsv")
                    && path != &canonical
                    && path != &draft
                    && regular(path)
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
    assert!(!discover_head(&dir, false, |_| panic!(
        "unexpected candidate"
    )));
    let local = dir.join("draft.fqsv");
    fs::write(&local, []).unwrap();
    assert!(discover_head(&dir, false, |p| p == local));
    assert!(!discover_head(root.path(), true, |_| panic!(
        "Metal already supplies proposals"
    )));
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
    #[cfg(feature = "npu-prefill")]
    let profile = std::env::var("OXE_QWEN4_PROFILE").as_deref() == Ok("1");
    #[cfg(not(feature = "npu-prefill"))]
    let active = false;
    if replies
        .send(Ok(Output::Ready(
            active,
            session.state_layout(),
            session.readout_id(),
            session.expert_monitor(),
        )))
        .is_err()
    {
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
            // Request aliases affect decode only. Keep every prompt and
            // restored prefix on the same strict executor and routing budget.
            if active && batch.reset {
                session.set_routed_stripes(64)?;
            }
            #[cfg(feature = "npu-prefill")]
            let mut hybrid = npu
                .as_mut()
                .map(|(team, stage)| Executor::Hybrid(team, stage));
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
            let prefill = batch.op.is_prefill();
            let mut execute = |exec: &mut Executor<'_, '_>| -> io::Result<Output> {
                Ok(match batch.op {
                    Op::Save => {
                        let mut state = Vec::new();
                        session.transfer_state(Transfer::Save(&mut state), tokens, exec)?;
                        Output::State(state)
                    }
                    Op::Load(ref state) => {
                        session.transfer_state(Transfer::Load(state), tokens, exec)?;
                        Output::Tokens(vec![])
                    }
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
                    Op::Score(k) => Output::Points(session.score_points(exec, tokens[0], k)?),
                    Op::Trim(_, ref keep) => {
                        session.trim_points(exec, keep)?;
                        Output::Tokens(vec![])
                    }
                    Op::Linear(ref ids) => Output::Verified {
                        ids: session.verify_linear(exec, ids)?,
                        proposed: ids.len() - 1,
                        copy: true,
                    },
                    Op::Greedy(k, limit, ref sam) => {
                        let before = session.context_copy_stats().map(|(bursts, _)| bursts);
                        let ids = if before.is_some() {
                            session.greedy_step_with_sam(exec, tokens[0], limit, k, sam)?
                        } else {
                            session.speculative_step_with(exec, tokens[0], k)?
                        };
                        let copy = before != session.context_copy_stats().map(|(bursts, _)| bursts);
                        Output::Verified {
                            ids,
                            proposed: session.last_proposals(),
                            copy,
                        }
                    }
                    Op::Sample(t, draws) => {
                        let (token, accepted) =
                            session.sampled_step_outcome(exec, tokens[0], t, draws)?;
                        Output::Sampled(token as u32, accepted)
                    }
                    Op::Rewind(start, ref kept) => {
                        session.rewind_to(exec, start, &[])?;
                        retained.clone_from(kept);
                        Output::Tokens(vec![])
                    }
                })
            };
            if !prefill {
                return execute(&mut cpu);
            }
            #[cfg(feature = "npu-prefill")]
            if let Some(exec) = &mut hybrid {
                if profile && tokens.len() >= 64 {
                    qwen4exp::fitq_engine::take_profile();
                    let result = execute(exec);
                    let ms = qwen4exp::fitq_engine::take_profile().map(|ns| ns / 1_000_000);
                    eprintln!(
                        "FITQ rows={} strict hybrid ms(gdn,qsa,bf16,packed,experts,ple,head)={ms:?}",
                        tokens.len()
                    );
                    return result;
                }
                return execute(exec);
            }
            execute(&mut prompt)
        })();
        if replies.send(result).is_err() {
            break;
        }
    }
    #[cfg(feature = "npu-prefill")]
    if active {
        let [calls, experts, rows] = qwen4exp::fitq_experts::take_fused_counts();
        let upload = qwen4exp::fitq_experts::take_upload_ledger();
        eprintln!(
            "FITQ exposed_stage_ms={} overlapped_stage_ms={}",
            upload.storage_only_ns / 1_000_000,
            upload.concurrent_overlap_ns / 1_000_000
        );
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
        self.multi && !self.accelerated
    }
    fn neural_depth(&self) -> usize {
        self.max_depth
    }
    fn ragged(&self) -> bool {
        true
    }
    fn scoped_copies(&self) -> bool {
        self.linear_capable()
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
                tool: false,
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
    device_end: Option<usize>,
    key: [u8; 32],
    tokens: Vec<u32>,
    state: Arc<Vec<u8>>,
}

// HMX groups experts across a whole submission. The same token in a
// partially occupied group can take the host path, with different rounding.
// Keep full ubatches intact and put the short tail on the same path as a
// continuation. A 32-row grid also retains complete 96-row submissions.
fn device_rows(n: usize) -> usize {
    if n < 64 {
        0
    } else {
        n / 32 * 32
    }
}

impl Engine for Native {
    fn hardware_probe(&self) -> Option<crate::engine::HardwareProbe> {
        let monitor = self.experts.clone();
        Some(Box::new(move |runtime| {
            runtime.experts = Some(residency(&monitor));
        }))
    }

    fn cascade_checkpoint(&self) -> CascadeCheckpoint {
        self.cascade
    }

    type Snapshot = Snapshot;
    // Native prompts always run the exact graph, including for relaxed
    // requests. The prefix cache separately fences fast-decoded positions.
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
        let backend = if self.readout == "metal-resident-v1" {
            "metal"
        } else if self.accelerated && self.kv_layout == "q4_0" {
            // Keep the former uncapped Qwen placement out of prefix and disk keys.
            "hybrid-r64"
        } else if self.accelerated {
            "hybrid"
        } else {
            "cpu"
        };
        let kv = self.kv_layout;
        format!("fitq2-{backend}-a8-{kv}-{}", self.readout)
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
    fn can_extend_prefix(&self, prompt_len: usize) -> bool {
        if !self.accelerated || self.kv_layout != "q4_0" {
            return true;
        }
        let n = self.tokens.len();
        let full = prompt_len / self.prefill_limit() * self.prefill_limit();
        let expected = if n <= full && n.is_multiple_of(self.prefill_limit()) {
            n
        } else {
            full + device_rows(prompt_len - full)
        };
        self.device_end == Some(expected) && n >= expected
    }
    fn prefill_limit(&self) -> usize {
        2048
    }
    fn reset(&mut self) {
        self.copies.invalidate();
        self.neural = Default::default();
        self.copy_limit.set(0);
        self.spec_start = 0;
        self.device_end = Some(0);
        self.tokens.clear();
        self.logits.clear();
    }
    fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty() || tokens.len() > 2048 || tokens.len() > self.ctx - self.tokens.len() {
            return Err(EngineError("invalid FITQ batch".into()));
        }
        let device = if self.accelerated && self.kv_layout == "q4_0" {
            device_rows(tokens.len())
        } else {
            0
        };
        if device > 0 {
            let start = self.tokens.len();
            self.row(Op::Prompt, &tokens[..device])?;
            self.device_end = (self.device_end == Some(start)
                && start.is_multiple_of(self.prefill_limit()))
            .then_some(start + device);
        }
        if device < tokens.len() {
            self.row(Op::Prompt, &tokens[device..])?;
        }
        self.spec_start = self.tokens.len();
        self.copies.commit(tokens);
        self.neural = Default::default();
        Ok(&self.logits)
    }
    fn decode(&mut self, token: u32) -> Result<&[f32]> {
        self.spec_start = self.tokens.len() + 1;
        self.row(Op::Decode, &[token])?;
        self.copies.commit(&[token]);
        Ok(&self.logits)
    }
    fn set_sam_scope(&mut self, scope: Option<crate::workspace_sam::WorkspaceSamScope>) {
        self.neural = Default::default();
        if self.linear_capable() {
            self.copies.bind(scope);
        }
    }
    fn consume_spec_token(&mut self, token: u32) {
        self.copies.commit(&[token]);
    }
    fn linear_capable(&self) -> bool {
        self.kv_layout == "q4_0" && self.max_depth > 0
    }
    fn decode_linear(
        &mut self,
        block: &[u32],
        retain: bool,
    ) -> Result<Option<crate::engine::VerifiedBlock>> {
        if retain
            || !self.linear_capable()
            || self.depth == 0
            || !(2..=self.linear_draft_limit() + 1).contains(&block.len())
            || block.len() > self.ctx - self.tokens.len()
            || block.iter().any(|&id| id as usize >= self.vocab)
        {
            return Ok(None);
        }
        let (extra, winners) = self.greedy_round(block[0], Op::Linear(block.to_vec()))?;
        Ok(Some(crate::engine::VerifiedBlock {
            extra,
            winners,
            rows: Vec::new(),
        }))
    }
    fn spec_max_depth(&self) -> usize {
        self.max_depth
    }
    fn spec_set_depth(&mut self, n: usize) {
        self.depth = n.min(self.max_depth)
    }
    fn spec_counters(&self) -> (u64, u64) {
        let CascadeCheckpoint { sam, dflash2, mtp } = self.cascade;
        (sam.0 + dflash2.0 + mtp.0, sam.1 + dflash2.1 + mtp.1)
    }
    fn decode_spec_argmax(&mut self, token: u32) -> Result<Option<(Vec<u32>, Vec<u32>)>> {
        let k = self
            .depth
            .min(self.ctx.saturating_sub(self.tokens.len() + 1));
        if k == 0 {
            return Ok(None);
        }
        let limit = self
            .copy_limit
            .replace(0)
            .max(k + 1)
            .min(self.ctx - self.tokens.len());
        let sam = if self.linear_capable() {
            self.copies.propose(&self.tokens, token, limit - 1)
        } else {
            Vec::new()
        };
        let k = if self.linear_capable() && sam.is_empty() {
            self.neural.next(k)
        } else {
            k
        };
        if k == 0 {
            return Ok(None);
        }
        self.greedy_round(token, Op::Greedy(k, limit, sam))
            .map(Some)
    }
    fn spec_rewind(&mut self, keep: usize) -> Result<()> {
        let end = self
            .spec_start
            .checked_add(keep)
            .filter(|&n| n <= self.tokens.len())
            .ok_or_else(|| EngineError("invalid FITQ rewind".into()))?;
        if end < self.tokens.len() {
            if keep > 128 {
                return Err(EngineError("FITQ rewind exceeds verify window".into()));
            }
            let kept = self.tokens[self.spec_start..end].to_vec();
            self.request(Op::Rewind(self.spec_start, kept), &[])?;
            self.tokens.truncate(end);
            self.copies.invalidate();
            self.logits.clear();
            self.spec_start = end;
        }
        Ok(())
    }
    fn sample_verified_tree(
        &mut self,
        token: u32,
        retain: bool,
        sampler: &mut crate::sampling::Sampler,
    ) -> Result<Option<(Vec<u32>, Vec<Vec<f32>>)>> {
        // Each deterministic proposal has unit mass. The request sampler's
        // Leviathan point decision includes filters, penalties and residual
        // sampling. Stop at the first miss without consuming any more draws.
        if !self.sampled_mtp && self.depth > 0 && sampler.p.temperature > 0. {
            let k = self
                .depth
                .min(self.ctx.saturating_sub(self.tokens.len() + 1));
            if k == 0 {
                return Ok(None);
            }
            self.spec_start = self.tokens.len();
            let Output::Points((ids, mut rows)) = self.request(Op::Score(k), &[token])? else {
                return Err(stopped());
            };
            if ids.len() != rows.len() || ids.first() != Some(&token) || ids.len() > k + 1 {
                return Err(stopped());
            }
            let mut out = Vec::with_capacity(ids.len());
            for (i, row) in rows.iter().enumerate() {
                let point = ids.get(i + 1).copied();
                let chosen = sampler.tree_draw(row, point);
                out.push(chosen);
                if Some(chosen) != point {
                    break;
                }
            }
            let n = out.len();
            if n < ids.len() {
                self.request(Op::Trim(self.spec_start, ids[..n].to_vec()), &[])?;
            }
            self.tokens.extend_from_slice(&ids[1..n]);
            self.record_drafts(ids.len() - 1, n - 1, false);
            rows.truncate(n);
            if !retain {
                rows = vec![vec![]; n];
            }
            return Ok(Some((out, rows)));
        }
        // The native rejection sampler handles full softmax only. Keep the
        // ordinary target row for filters, penalties and logprob consumers.
        let p = &sampler.p;
        if retain
            || !self.sampled_mtp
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
        let Output::Sampled(id, accepted) =
            self.request(Op::Sample(t, sampler.fitq_draws()), &[token])?
        else {
            return Err(stopped());
        };
        self.record_drafts(1, usize::from(accepted), false);
        Ok(Some((vec![id], vec![vec![]])))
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
    fn state_id(&self) -> Option<String> {
        Some(format!(
            "fitq2-v2-{}-{:x}",
            self.arith_id(),
            Sha256::digest(self.model_key)
        ))
    }
    fn snapshot_size_hint(&self) -> usize {
        self.layout
            .bytes(self.tokens.len())
            .saturating_add(4 * self.tokens.len())
    }
    fn state_size_hint(&self) -> usize {
        self.snapshot_size_hint().saturating_add(88)
    }
    fn save_state(&mut self, w: &mut dyn io::Write) -> Result<()> {
        let snap = self.snapshot()?;
        let mut hash = Sha256::new();
        let mut write = |part: &[u8]| -> Result<()> {
            hash.update(part);
            w.write_all(part).map_err(|e| EngineError(e.to_string()))
        };
        write(b"FITQ2ST2")?;
        write(&snap.key)?;
        write(&(snap.tokens.len() as u64).to_le_bytes())?;
        write(&(snap.device_end.map_or(u64::MAX, |n| n as u64)).to_le_bytes())?;
        for token in snap.tokens {
            write(&token.to_le_bytes())?;
        }
        write(&snap.state)?;
        w.write_all(&hash.finalize())
            .map_err(|e| EngineError(e.to_string()))
    }
    fn load_state(&mut self, r: &mut dyn io::Read, n: usize) -> Result<()> {
        let bad = || EngineError("invalid FITQ materialized state".into());
        if n > self.ctx {
            return Err(bad());
        }
        let mut header = [0; 56];
        r.read_exact(&mut header).map_err(|_| bad())?;
        if &header[..8] != b"FITQ2ST2"
            || header[8..40] != self.model_key
            || header[40..48] != (n as u64).to_le_bytes()
        {
            return Err(bad());
        }
        let device_end = match u64::from_le_bytes(header[48..].try_into().unwrap()) {
            u64::MAX => None,
            end if end <= n as u64 => Some(end as usize),
            _ => return Err(bad()),
        };
        let mut hash = Sha256::new();
        hash.update(header);
        let mut tokens = Vec::with_capacity(n);
        for _ in 0..n {
            let mut bytes = [0; 4];
            r.read_exact(&mut bytes).map_err(|_| bad())?;
            let token = u32::from_le_bytes(bytes);
            if token as usize >= self.vocab {
                return Err(bad());
            }
            hash.update(bytes);
            tokens.push(token);
        }
        let len = self.layout.bytes(n);
        self.check_state_memory(len)?;
        let mut state = Vec::new();
        state.try_reserve_exact(len).map_err(|_| bad())?;
        state.resize(len, 0);
        r.read_exact(&mut state).map_err(|_| bad())?;
        hash.update(&state);
        let mut expected = [0; 32];
        r.read_exact(&mut expected).map_err(|_| bad())?;
        if hash.finalize()[..] != expected {
            return Err(bad());
        }
        self.restore(&Snapshot {
            device_end,
            key: self.model_key,
            tokens,
            state: Arc::new(state),
        })
    }
    fn snapshot(&mut self) -> Result<Snapshot> {
        let expected = self.layout.bytes(self.tokens.len());
        self.check_state_memory(expected)?;
        let Output::State(state) = self.request(Op::Save, &[])? else {
            return Err(stopped());
        };
        if state.len() != expected {
            return Err(EngineError("FITQ checkpoint length mismatch".into()));
        }
        Ok(Snapshot {
            device_end: self.device_end,
            key: self.model_key,
            tokens: self.tokens.clone(),
            state: Arc::new(state),
        })
    }
    fn snapshot_bytes(s: &Snapshot) -> usize {
        s.tokens.capacity() * 4 + s.state.capacity()
    }
    fn restore(&mut self, s: &Snapshot) -> Result<()> {
        if s.key != self.model_key
            || s.tokens.len() > self.ctx
            || s.state.len() != self.layout.bytes(s.tokens.len())
        {
            return Err(EngineError("incompatible FITQ checkpoint".into()));
        }
        self.reset();
        self.request(Op::Load(s.state.clone()), &s.tokens)?;
        self.device_end = s.device_end;
        self.spec_start = self.tokens.len();
        Ok(())
    }
}

impl Native {
    fn check_state_memory(&self, bytes: usize) -> Result<()> {
        if bytes > 512 << 20
            && available().map_or(true, |free| bytes as u64 > free.saturating_sub(512 << 20))
        {
            return Err(EngineError(
                "insufficient memory for FITQ checkpoint".into(),
            ));
        }
        Ok(())
    }
}

#[test]
fn fitq_verified_bonus_and_rewind() {
    let mut engine = Native::launch(16, 8, |requests, replies| {
        replies
            .send(Ok(Output::Ready(
                false,
                Layout::default(),
                "cpu",
                ExpertMonitor::default(),
            )))
            .unwrap();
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
                Op::Greedy(3, 4, _) => {
                    assert_eq!(batch.tokens, [2]);
                    Output::Tokens(vec![3, 4, 5])
                }
                Op::Decode => Output::Row(vec![0.; 8]),
                Op::Sample(_, _) => Output::Sampled(6, false),
                _ => panic!("unexpected operation"),
            };
            replies.send(Ok(reply)).unwrap();
        }
        Ok(())
    })
    .unwrap();
    engine.sampled_mtp = true;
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
    assert_eq!(engine.cascade_checkpoint().mtp, (4, 2));
    assert_eq!(engine.cascade_checkpoint().dflash2, (0, 0));
    engine.release_accelerators().unwrap();
    assert!(engine.owner.is_none());
}

#[test]
fn strict_hybrid_reuse_matches_cold_expert_submissions() {
    use crate::engine::{FastConfig, FastMode};
    let mut native = Native::launch(8192, 8, |requests, replies| {
        replies
            .send(Ok(Output::Ready(
                true,
                Layout::default(),
                "cpu",
                ExpertMonitor::default(),
            )))
            .unwrap();
        for batch in requests {
            let out = match batch.op {
                Op::Prompt => Output::Row(vec![batch.tokens.len() as f32]),
                Op::Save => Output::State(vec![]),
                Op::Load(_) => Output::Tokens(vec![]),
                _ => panic!("unexpected request"),
            };
            replies.send(Ok(out)).unwrap();
        }
        Ok(())
    })
    .unwrap();
    assert_eq!(native.active_backend(), "Hexagon NPU prefill");
    let mut cache = crate::cache::PrefixCache::new(2);
    let strict = native.arith_id();
    assert_eq!(strict, "fitq2-hybrid-r64-a8-q4_0-cpu");
    let key = native.state_id().unwrap();
    for mode in [
        FastMode::NearLossless(FastConfig::default_near_lossless()),
        FastMode::Turbo(FastConfig::default_turbo()),
        FastMode::Strict,
    ] {
        cache.prepare_mode(&mut native, mode).unwrap();
        assert!(!cache.approximate_prompt());
        assert!(!native.prepare_fast_experts(mode).unwrap());
        assert_eq!(native.arith_id(), strict);
        assert_eq!(native.state_id().as_ref(), Some(&key));
        native.reset();
        assert_eq!(native.prefill(&[1; 64]).unwrap(), &[64.]);
        let snapshot = native.snapshot().unwrap();
        cache.prepare_mode(&mut native, FastMode::Strict).unwrap();
        native.restore(&snapshot).unwrap();
        assert_eq!(native.n_past(), 64);
    }
    native.reset();
    native.emulated = true;
    assert_eq!(native.active_backend(), "Hexagon emulator");
    native.prefill(&[1; 64]).unwrap();
    assert!(native.can_extend_prefix(68));
    assert!(!native.can_extend_prefix(96));
    let snap = native.save_state_vec().unwrap();
    let tail = native.prefill(&[1; 4]).unwrap().to_vec();
    native.reset();
    assert_eq!(native.prefill(&[1; 68]).unwrap(), tail);
    assert_eq!(tail, [4.]);
    native.load_state(&mut &snap[..], 64).unwrap();
    assert!(native.can_extend_prefix(68));
    native.reset();
    native.prefill(&[1; 2048]).unwrap();
    assert!(native.can_extend_prefix(4097));
    native.prefill(&[1; 96]).unwrap();
    assert!(native.can_extend_prefix(2048 + 97));
    assert!(!native.can_extend_prefix(2048 + 128));
}

#[test]
fn parked_state_never_replays_prompt_or_decode() {
    let mut native = Native::launch(4096, 8, |requests, replies| {
        replies
            .send(Ok(Output::Ready(
                true,
                Layout {
                    row: 1,
                    ..Default::default()
                },
                "cpu",
                ExpertMonitor::default(),
            )))
            .unwrap();
        for (i, b) in requests.into_iter().enumerate() {
            let result = match (i, b.op) {
                (0, Op::Prompt) | (1, Op::Decode) | (2, Op::Prompt) => Output::Row(vec![0.; 8]),
                (3, Op::Save) => Output::State(vec![55; 5]),
                (4, Op::Load(bytes)) => {
                    assert_eq!(bytes.as_slice(), [55; 5]);
                    Output::Tokens(vec![])
                }
                _ => panic!("unexpected replay"),
            };
            replies.send(Ok(result)).unwrap();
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
    for i in [0, 8, 40, 48, 68, saved.len() - 1] {
        saved[i] ^= 1;
        assert!(native.load_state(&mut &saved[..], 5).is_err());
        assert_eq!(native.n_past(), 5);
        saved[i] ^= 1;
    }
    assert!(native.load_state(&mut &[][..], usize::MAX).is_err());
}
#[test]
fn fitq_modes_keep_exact_prefill_and_recursive_mtp() {
    use crate::engine::{FastConfig, FastMode};
    let mut engine = Native::launch(16, 8, |requests, replies| {
        replies
            .send(Ok(Output::Ready(
                false,
                Layout::default(),
                "cpu",
                ExpertMonitor::default(),
            )))
            .unwrap();
        for batch in requests {
            let output = match batch.op {
                Op::Prompt => Output::Row(vec![0.; 8]),
                Op::Greedy(5, 6, _) => Output::Tokens(vec![3]),
                _ => panic!("unexpected operation"),
            };
            replies.send(Ok(output)).unwrap();
        }
        Ok(())
    })
    .unwrap();
    engine.sampled_mtp = true;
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
        assert_eq!(engine.arith_id(), "fitq2-cpu-a8-q4_0-cpu");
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

    #[cfg(all(feature = "npu-prefill", target_arch = "aarch64"))]
    #[test]
    fn fitq_hybrid_speculation_and_chat_verify_join_the_decode_pool() {
        use oxn::fitq::{Code, Shape, Staging};
        let dir = tempfile::tempdir().unwrap();
        testkit::write(dir.path());
        for batched in [false, true] {
            let path = dir.path().to_owned();
            let (counts, observed) = sync_channel(1);
            let mut native = Native::launch(64, 128, move |requests, replies| {
                let model = FitqModel::open(&path, false)?;
                let views = model.load()?;
                let mut session = testkit::mtp_session(&views)?;
                let cpus = sched::online_allowed_cpus();
                let cores = &cpus[..cpus.len().min(2)];
                let dp = sched::Pool::new(cores, Duration::ZERO)?;
                let pp = sched::Pool::new(cores, Duration::ZERO)?;
                let dt = CpuTeam::new(&dp)?.for_hybrid_decode();
                let pt = CpuTeam::new(&pp)?;
                let mut emu = oxn::emu::Emu::new(1 << 20, 1);
                let stage = Staging::new(
                    &mut emu,
                    Shape {
                        m: 64,
                        k: 128,
                        n: 128,
                        code: Code::Fq6,
                    },
                )
                .map_err(io::Error::other)?;
                run(
                    requests,
                    replies,
                    &mut session,
                    Executor::CpuTeam(&dt),
                    Executor::CpuTeam(&pt),
                    Some((&pt, stage)),
                );
                counts
                    .send((pp.barrier_episodes(), dp.barrier_episodes()))
                    .unwrap();
                Ok(())
            })
            .unwrap();
            native.prefill(&[1, 2, 3]).unwrap();
            let state = native.snapshot().unwrap();
            native.restore(&state).unwrap();
            // No plain decode in either case, so only the operation under
            // test can account for joins on the quiet pool.
            if batched {
                let mut peer = native.new_chat().unwrap();
                native.chat_prefill(&mut peer, &[3, 2, 1], true).unwrap();
                native
                    .chat_decode(Some(4), [(&mut peer, 5)].into_iter())
                    .unwrap();
            } else {
                native.request(Op::Greedy(3, 4, vec![]), &[4]).unwrap();
                native.request(Op::Rewind(3, vec![]), &[]).unwrap();
            }
            native.stop();
            let (prompt, decode) = observed.recv().unwrap();
            assert!(
                prompt > 0 && decode > 0,
                "batched={batched} prompt={prompt} decode={decode}"
            );
        }
    }

    #[test]
    fn discovered_fqsv_proposes_for_mtp_and_dflash_only() -> io::Result<()> {
        use qwen4exp::fitq_draft::greedy;
        let dir = tempfile::tempdir()?;
        let root = dir.path();
        testkit::write(root);
        let companion = root.join("companion");
        fitq::pack::draft_fixture(&companion, 128, true, &"a".repeat(64))?;
        let model = FitqModel::open(root, false)?;
        let views = model.load()?;
        let digest = model.manifest()["meta"]["tensor_sha256"]["lm_head.weight"]
            .as_str()
            .unwrap();
        let mut file = b"FQSV2562".to_vec();
        for i in (0..64).step_by(2) {
            file.push(u8::from_str_radix(&digest[i..i + 2], 16).unwrap());
        }
        // A valid but deliberately poor rank-256 projection. Equal
        // approximate scores cannot replace the target's real readout.
        let mut payload = 256u32.to_le_bytes().to_vec();
        payload.resize(4 + 264 * 128 * 4, 0);
        payload.extend(1f32.to_le_bytes().repeat(128));
        payload.resize(payload.len() + 128 * 9 * 2 + 32, 0);
        payload.resize(payload.len() + 128 * 256, 128);
        file.extend(Sha256::digest(&payload));
        file.extend(payload);
        let canonical = root.join("lm_head.svd256.fqsv");
        let alternate = root.join("draft.fqsv");
        std::fs::write(&canonical, &file)?;
        for external in [false, true] {
            let mut target = if external {
                std::fs::rename(&canonical, &alternate)?;
                std::fs::write(&canonical, &file[..72])?;
                let mut target = testkit::session(&views)?;
                target.attach_dflash(fitq::dflash::DFlash2::open(&companion, 64, 1 << 30)?, 3)?;
                target
            } else {
                testkit::mtp_session(&views)?
            };
            let mut tried = 0;
            assert!(discover_head(root, false, |p| {
                tried += 1;
                target.load_discovered_head(p).is_ok()
            }));
            assert_eq!(tried, 1 + usize::from(external));
            let mut plain = testkit::session(&views)?;
            let mut cpu = Executor::Cpu;
            let prompt = [3, 7, 11];
            let initial = plain.prefill(&mut cpu, &prompt)?;
            assert_eq!(target.prefill(&mut cpu, &prompt)?, initial);
            let mut token = greedy(&initial)? as u32;
            let ids = target.speculative_step_with(&mut cpu, token, 3)?;
            assert_eq!(target.last_proposals(), 3);
            for next in ids {
                assert_eq!(next, greedy(&plain.step(token)?)? as u32);
                token = next;
            }
            assert_eq!(target.step(token)?, plain.step(token)?);
        }
        *file.last_mut().unwrap() ^= 1;
        std::fs::write(&alternate, file)?;
        let mut fallback = testkit::mtp_session(&views)?;
        assert!(!discover_head(root, false, |p| fallback
            .load_discovered_head(p)
            .is_ok()));
        fallback.step(3)?;
        fallback.speculative_step_with(&mut Executor::Cpu, 4, 5)?;
        assert_eq!(fallback.last_proposals(), 5);
        Ok(())
    }

    #[test]
    fn dflash_strict_burst_rewind_and_state() -> io::Result<()> {
        let dir = tempfile::tempdir()?;
        testkit::write(dir.path());
        let path = dir.path().join("companion");
        fitq::pack::draft_fixture(&path, 128, true, &"a".repeat(64))?;
        let model = FitqModel::open(dir.path(), false)?;
        let views = model.load()?;
        let mut engine = testkit::session(&views)?;
        let mut plain = testkit::session(&views)?;
        let mut cpu = Executor::Cpu;
        engine.reserve_verify(3, 2 << 20)?;
        engine.set_context_copy(true)?;
        engine.attach_dflash(fitq::dflash::DFlash2::open(&path, 64, 1 << 30)?, 3)?;
        let prompt = [2, 4, 6, 7];
        assert_eq!(
            engine.prefill(&mut cpu, &prompt)?,
            plain.prefill(&mut cpu, &prompt)?
        );
        let mut state = vec![];
        engine.transfer_state(Transfer::Save(&mut state), &prompt, &cpu)?;
        let ids = engine.speculative_step_with(&mut cpu, 5, 3)?;
        let mut id = 5;
        for &next in &ids {
            assert_eq!(
                next as usize,
                qwen4exp::fitq_draft::greedy(&plain.step(id)?)?
            );
            id = next;
        }
        engine.rewind_to(&mut cpu, prompt.len(), &[])?;
        assert_eq!(engine.speculative_step_with(&mut cpu, 5, 3)?, ids);
        engine.transfer_state(Transfer::Load(&state), &prompt, &cpu)?;
        assert_eq!(engine.speculative_step_with(&mut cpu, 5, 3)?, ids);
        Ok(())
    }
    #[test]
    fn dflash_sampled_matches_filtered_target_after_rollback() -> io::Result<()> {
        use crate::sampling::{Sampler, SamplingParams};
        let dir = tempfile::tempdir()?;
        testkit::write(dir.path());
        let root = dir.path().to_owned();
        let path = root.join("companion");
        fitq::pack::draft_fixture(&path, 128, false, &"b".repeat(64))?;
        let mut native = Native::launch(32, 128, move |requests, replies| {
            let model = FitqModel::open(&root, false)?;
            let views = model.load()?;
            let mut engine = testkit::session(&views)?;
            engine.reserve_verify(3, 2 << 20)?;
            engine.set_context_copy(true)?;
            engine.attach_dflash(fitq::dflash::DFlash2::open(&path, 32, 1 << 30)?, 3)?;
            run(
                requests,
                replies,
                &mut engine,
                Executor::Cpu,
                Executor::Cpu,
                #[cfg(feature = "npu-prefill")]
                None,
            );
            Ok(())
        })?;
        native.external = true;
        native.depth = 3;
        native.max_depth = 3;
        let model = FitqModel::open(dir.path(), false)?;
        let views = model.load()?;
        let mut plain = testkit::session(&views)?;
        let prompt = [1, 2, 3, 4];
        let params = SamplingParams {
            temperature: 0.9,
            top_k: 11,
            top_p: 0.8,
            presence_penalty: 0.5,
            seed: 1234,
            ..Default::default()
        };
        let mut sampler = Sampler::new(params.clone());
        let mut reference = Sampler::new(params);
        native.prefill(&prompt).unwrap();
        plain.prefill(&mut Executor::Cpu, &prompt)?;
        let mut pending = 5;
        for _ in 0..4 {
            let (ids, rows) = native
                .sample_verified_tree(pending, true, &mut sampler)
                .unwrap()
                .unwrap();
            for (id, row) in ids.into_iter().zip(rows) {
                let logits = plain.step(pending)?;
                assert_eq!(row, logits);
                assert_eq!(reference.sample(&logits), id);
                reference.accept(id);
                pending = id;
            }
            assert_eq!(native.n_past(), plain.position());
        }
        assert_eq!(native.cascade_checkpoint().dflash2.0, 12);
        assert_eq!(native.cascade_checkpoint().mtp, (0, 0));
        Ok(())
    }
    #[test]
    fn failed_prefill_resets_next_batch() {
        let mut engine = Native::launch(16, 1, |requests, replies| {
            replies
                .send(Ok(Output::Ready(
                    false,
                    Layout::default(),
                    "cpu",
                    ExpertMonitor::default(),
                )))
                .unwrap();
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
            native.sampled_mtp = true;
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
                        tool: false,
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
    fn materialized_state_restores_gdn_qsa_and_mtp_after_rollback() {
        check_materialized(false);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    #[test]
    #[ignore = "requires Apple GPU"]
    fn metal_fitq_materialized_state() {
        check_materialized(true);
    }

    fn check_materialized(_metal: bool) {
        use crate::engine::{FastConfig, FastMode};
        let dir = tempfile::tempdir().unwrap();
        testkit::write(dir.path());
        let path = dir.path().to_owned();
        let mut native = Native::launch(64, 128, move |requests, replies| {
            let model = FitqModel::open(&path, false)?;
            let views = model.load()?;
            let mut session = testkit::mtp_session(&views)?;
            #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
            if _metal {
                session.enable_metal()?;
            }
            session.set_context_copy(true)?;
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
        native.max_depth = 3;
        native.depth = 3;
        let model = FitqModel::open(dir.path(), false).unwrap();
        let views = model.load().unwrap();
        let mut plain = testkit::session(&views).unwrap();
        let prompt = [1, 4, 6, 7, 9, 4, 3];
        let cold = plain.prefill(&mut Executor::Cpu, &prompt).unwrap();
        assert_eq!(native.prefill(&prompt).unwrap(), cold);
        let mut cache = crate::cache::PrefixCache::new(2);
        cache.appended(&prompt);
        let snap = native.snapshot().unwrap();
        assert_eq!(native.snapshot_size_hint(), Native::snapshot_bytes(&snap));
        let mut saved = native.save_state_vec().unwrap();
        assert_eq!(saved.len(), native.state_size_hint());
        assert_eq!(&saved[..8], b"FITQ2ST2");
        let mut reference = testkit::mtp_session(&views).unwrap();
        reference.set_context_copy(true).unwrap();
        reference.prefill(&mut Executor::Cpu, &prompt).unwrap();
        let mut state = Vec::new();
        reference
            .transfer_state(
                fitq::state::Transfer::Save(&mut state),
                &prompt,
                &Executor::Cpu,
            )
            .unwrap();
        assert_eq!(*snap.state, state);
        let next = plain.step(17).unwrap();
        let after = plain.step(23).unwrap();
        let turbo = FastMode::Turbo(FastConfig::default_turbo());
        cache.prepare_mode(&mut native, turbo).unwrap();
        assert!(!native.approximate_prompt(turbo));
        native.set_fast_mode(turbo);
        native.decode(77).unwrap();
        cache.mark_fast_taint(prompt.len());
        cache.appended(&[77]);
        cache.prepare_mode(&mut native, FastMode::Strict).unwrap();
        let mut extended = prompt.to_vec();
        extended.extend([77, 22]);
        let used = cache
            .prepare_with_taint(
                &mut native,
                &extended,
                true,
                crate::cache::TaintReuse::Strict,
            )
            .unwrap();
        assert!(used <= prompt.len());
        for disk in [false, true] {
            native.reset();
            native.prefill(&[5, 6, 7, 8]).unwrap();
            if disk {
                native.load_state(&mut &saved[..], prompt.len()).unwrap();
            } else {
                native.restore(&snap).unwrap();
            }
            let (_, ids) = native.decode_spec_argmax(17).unwrap().unwrap();
            assert_eq!(
                ids[0] as usize,
                qwen4exp::fitq_draft::greedy(&next).unwrap()
            );
            native.spec_rewind(0).unwrap();
            assert_eq!(native.decode(17).unwrap(), next);
            assert_eq!(native.decode(23).unwrap(), after);
        }
        saved[80] ^= 1;
        assert!(native.load_state(&mut &saved[..], prompt.len()).is_err());
        assert_eq!(native.decode(14).unwrap(), plain.step(14).unwrap());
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
            engine.request(Op::Greedy(5, 6, vec![]), &[4]).unwrap();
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
    fn http_engine(dir: &Path, requested: usize) -> Native {
        let depth = qwen_depth(requested, false);
        let path = dir.to_owned();
        let mut eng = Native::launch(1024, 128, move |requests, replies| {
            let model = FitqModel::open(&path, false)?;
            let views = model.load()?;
            let mut session = if depth == 0 {
                testkit::session(&views)?
            } else {
                let mut target = testkit::mtp_session(&views)?;
                target.set_context_copy(true)?;
                if depth >= 2 {
                    target.reserve_verify(
                        depth,
                        qwen4exp::fitq_admission::verify_workspace(depth)?,
                    )?;
                }
                target
            };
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
        eng.depth = depth;
        eng.max_depth = depth;
        eng.sampled_mtp = depth > 0;
        eng
    }

    fn http_state(eng: Native) -> Arc<State<Native>> {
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
            engine_status: Some(eng.engine_status(false)),
        };
        Arc::new(State::new(cfg, tok, Worker::new(eng, 0)).unwrap())
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn linux_default_and_explicit_mtp_five() {
        let dir = tempfile::tempdir().unwrap();
        testkit::write(dir.path());
        for requested in [DEFAULT_DRAFT_DEPTH, 5] {
            let mut native = http_engine(dir.path(), requested);
            let mut plain = http_engine(dir.path(), 0);
            let prompt = [3, 9, 1, 2];
            let mut token = crate::sampling::argmax(plain.prefill(&prompt).unwrap());
            native.prefill(&prompt).unwrap();
            assert_eq!(native.spec_max_depth(), 5);
            let (_, winners) = native.decode_spec_argmax(token).unwrap().unwrap();
            assert_eq!(native.cascade_checkpoint().mtp.0, 5);
            for next in winners {
                assert_eq!(next, plain.decode_argmax(token).unwrap());
                token = next;
            }
            assert_eq!(native.decode(token).unwrap(), plain.decode(token).unwrap());
        }
    }

    #[test]
    fn native_text_and_tool_history() {
        use serde_json::json;
        let template =
            chat::ChatTemplate::new(qwen4exp::fitq_tokenizer::CHAT, "", "<|im_end|>").unwrap();
        let render = |body| {
            let inputs = chat::chat_inputs(&body, &Default::default(), &template).unwrap();
            chat::apply(&template, &inputs).unwrap().prompt
        };
        let prompt = render(json!({"messages":[{"role":"user","content":"Hello"}]}));
        assert_eq!(prompt, "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>");
        let prompt = render(json!({
            "messages":[
                {"role":"user","content":"Read"},
                {"role":"assistant","tool_calls":[{"type":"function","function":{"name":"read","arguments":{"path":"foo","lines":2}}}]},
                {"role":"tool","content":"first"},
                {"role":"tool","content":"second"}
            ],
            "tools":[{"type":"function","function":{"name":"read","parameters":{"type":"object","required":["path"]}}}]
        }));
        assert!(prompt.contains("<tools>") && prompt.contains("required"));
        assert!(prompt.contains("<tool_call>\n<function=read>\n<parameter=path>\nfoo\n</parameter>\n<parameter=lines>\n2\n</parameter>\n</function>\n</tool_call>"), "{prompt}");
        assert!(prompt.contains("<|im_start|>user\n<tool_response>\nfirst\n</tool_response>\n<tool_response>\nsecond\n</tool_response><|im_end|>"));
    }

    async fn json_request(
        st: &Arc<State<Native>>,
        path: &str,
        body: Option<&serde_json::Value>,
    ) -> serde_json::Value {
        use crate::service::{handle, Reply};
        let method = if body.is_some() { "POST" } else { "GET" };
        let data = body.map(serde_json::Value::to_string).unwrap_or_default();
        let Reply::Json(code, reply) = handle(st.clone(), method, path, "", data.as_bytes()).await
        else {
            panic!("unexpected stream");
        };
        assert_eq!(code, 200, "{path} {reply}");
        reply
    }

    #[tokio::test]
    async fn verified_workspace_and_tool_sam_on_all_native_routes() {
        use serde_json::json;
        let dir = tempfile::tempdir().unwrap();
        // The first five schema proposals match, then the target diverges.
        let sequence = br#">{"name1234567890ABCDEF"#;
        testkit::write_sequence(dir.path(), sequence);
        let plain = http_state(http_engine(dir.path(), 0));
        let spec = http_state(http_engine(dir.path(), DEFAULT_DRAFT_DEPTH));
        let schema =
            json!({"type":"object","properties":{"path":{"type":"string"}},"required":["path"]});
        for (route, pointer, tool) in [
            (
                "/v1/chat/completions",
                "/choices/0/message/content",
                json!({"type":"function","function":{"name":"read","parameters":schema}}),
            ),
            (
                "/v1/responses",
                "/output/0/content/0/text",
                json!({"type":"function","name":"read","parameters":schema}),
            ),
            (
                "/v1/messages",
                "/content/0/text",
                json!({"name":"read","input_schema":schema}),
            ),
        ] {
            for stage in ["sam", "tool_sam"] {
                let mut body = json!({"model":"fitq-mini","temperature":0,"chat_template_kwargs":{"enable_thinking":false}});
                let count = if stage == "sam" { 17 } else { 8 };
                if route == "/v1/responses" {
                    body["input"] = json!("Hello");
                    body["max_output_tokens"] = json!(count);
                } else {
                    body["messages"] = json!([{"role":"user","content":"Hello"}]);
                    body["max_tokens"] = json!(count);
                }
                if stage == "tool_sam" {
                    body["tools"] = json!([tool]);
                } else {
                    let scope = spec.sam_scope(0, None, false).unwrap();
                    let history = b"</think"
                        .iter()
                        .chain(sequence)
                        .map(|&id| u32::from(id))
                        .collect::<Vec<_>>();
                    scope.observe_tokens(&history);
                }
                let baseline = json_request(&plain, route, Some(&body)).await;
                let before = json_request(&spec, "/status", None).await;
                let reply = json_request(&spec, route, Some(&body)).await;
                let after = json_request(&spec, "/status", None).await;
                let expected = std::str::from_utf8(&sequence[1..=count]).unwrap();
                // The fixture has exactly one token per ASCII byte.
                assert_eq!(
                    baseline.pointer(pointer).and_then(|v| v.as_str()),
                    Some(expected),
                    "{route} {baseline}"
                );
                assert_eq!(
                    reply.pointer(pointer),
                    baseline.pointer(pointer),
                    "{route} {reply}"
                );
                assert_eq!(
                    spec.lock_worker().engine.tokens,
                    plain.lock_worker().engine.tokens
                );
                let accepted = |status: &serde_json::Value, name: &str| {
                    status["throughput"]["runtime"]["cascade"][name]["accepted"]
                        .as_u64()
                        .unwrap_or(0)
                };
                let gained = accepted(&after, stage) - accepted(&before, stage);
                assert!(
                    gained >= if stage == "sam" { 15 } else { 2 },
                    "{route} {stage} accepted {gained}"
                );
                let other = if stage == "sam" { "tool_sam" } else { "sam" };
                assert_eq!(
                    accepted(&after, other),
                    accepted(&before, other),
                    "{route} {stage} counted twice"
                );
            }
        }
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn native_fitq_http() {
        let dir = tempfile::tempdir().unwrap();
        testkit::write(dir.path());
        let st = http_state(http_engine(dir.path(), 3));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let task = tokio::spawn(crate::http::serve(st, listener));
        let call = |route: &str, body: &str| {
            let mut sock = std::net::TcpStream::connect(addr).unwrap();
            sock.set_read_timeout(Some(Duration::from_secs(30)))
                .unwrap();
            // Keep the JSON response unchunked for the small GET client.
            let (method, version) = if body.is_empty() {
                ("GET", "HTTP/1.0")
            } else {
                ("POST", "HTTP/1.1")
            };
            write!(sock,"{method} {route} {version}\r\nHost: {addr}\r\nContent-Type: application/json\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
            let mut reply = String::new();
            sock.read_to_string(&mut reply).unwrap();
            assert!(reply.starts_with(&format!("{version} 200")), "{reply}");
            reply
        };
        let get = |path| {
            let text = call(path, "");
            serde_json::from_str::<serde_json::Value>(text.split_once("\r\n\r\n").unwrap().1)
                .unwrap()
        };
        let props = get("/props");
        assert_eq!(props["engine_status"]["active_backend"], "CPU");
        for path in ["/health", "/v1/status"] {
            let reply = get(path);
            assert_eq!(reply["active_backend"], "CPU");
            assert_eq!(reply["throughput"]["silicon"]["active_backend"], "CPU");
            assert_eq!(reply["expert_slots_per_layer"], 2);
            assert_eq!(reply["experts_per_layer"], 2);
            assert_eq!(
                reply["throughput"]["runtime"]["experts"],
                serde_json::json!({
                    "resident":2, "total":2, "all_warm":4, "layers":4
                })
            );
        }
        assert!(call("/v1/models", "").contains("fitq-mini"));
        for stream in [false, true] {
            let body = serde_json::json!({"model":"fitq-mini","messages":[{"role":"user","content":"Hello"}],"temperature":0,"max_tokens":5,"stream":stream});
            let reply = call("/v1/chat/completions", &body.to_string());
            assert!(
                reply.contains(if stream { "[DONE]" } else { "\"choices\"" }),
                "{reply}"
            );
        }
        let status = get("/health");
        assert!(
            status["throughput"]["runtime"]["cascade"]["mtp"]["proposed"]
                .as_u64()
                .unwrap()
                > 0
        );
        task.abort();
    }
}
