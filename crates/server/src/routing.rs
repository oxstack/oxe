//! Immutable startup snapshot for the single loaded engine.
use model::desc::{role, ModelDesc, Role};
use oxe_core::Mode;
pub use oxe_ir::router::{AutoRoutePolicy, Geometry, PlanRouter};
use std::sync::{
    atomic::{AtomicU8, Ordering},
    OnceLock,
};

static BACKEND: OnceLock<&'static str> = OnceLock::new();
#[cfg(feature = "flash-npu")]
// Publish both counts together when a new engine wakes.
static W4A8_LAYERS: std::sync::Mutex<Option<(usize, usize)>> = std::sync::Mutex::new(None);

#[cfg(feature = "flash-npu")]
fn routed_layers(mask: u64, streaming: bool) -> Option<(usize, usize)> {
    let layers = mask.count_ones() as usize;
    // Streaming retains native HMX for the other layers.
    let cpu = if streaming {
        0
    } else {
        qwen4exp::qwen4_experts::LAYERS - layers
    };
    (layers > 0).then_some((layers, cpu))
}

#[cfg(feature = "flash-npu")]
pub(crate) fn w4a8_coverage(
    experts: Option<&qwen4exp::qwen4_experts::Qwen4Experts>,
    npu: Option<&qwen4exp::npu_prefill::Qwen4NpuPrefill>,
) {
    *W4A8_LAYERS.lock().unwrap() = experts
        .and_then(|e| routed_layers(e.w4a8_mask(), npu.is_some_and(|n| n.grouped_prefill())));
}

#[cfg(feature = "flash-npu")]
#[test]
fn grouped_coverage_keeps_lut4_native() {
    assert_eq!(routed_layers(0, true), None);
    assert_eq!(routed_layers(0xffffffff00, true), Some((32, 0)));
    assert_eq!(routed_layers(0xffffffff00, false), Some((32, 8)));
}

static MODE: AtomicU8 = AtomicU8::new(Mode::Strict as u8);

pub fn backend(engine: &str, arithmetic: &str) -> &'static str {
    if arithmetic.contains("npu-prefill=")
        || arithmetic.starts_with("fitq2-hybrid")
        || arithmetic.starts_with("fitq2-hexagon")
    {
        "Hexagon NPU prefill"
    } else if arithmetic.contains("prefill=metal-") || arithmetic.starts_with("safetensors-metal-")
    {
        "Metal prefill"
    } else if arithmetic.contains("gpu=vulkan") {
        "Vulkan"
    } else if engine == "stub" {
        "stub"
    } else {
        "CPU"
    }
}

pub fn opened(backend: &'static str) {
    let _ = BACKEND.set(backend);
}
fn quality(mode: crate::engine::FastMode) -> Mode {
    match mode {
        crate::engine::FastMode::Strict => Mode::Strict,
        crate::engine::FastMode::NearLossless(_) if mode.is_turbo() => Mode::Turbo,
        crate::engine::FastMode::NearLossless(_) => Mode::Fast,
    }
}
pub(crate) fn decoding_mode(mode: crate::engine::FastMode) {
    MODE.store(quality(mode) as u8, Ordering::Relaxed);
}

/// Project only public health fields from the coordinator's current snapshot.
/// A standalone worker has no remote sessions.
pub fn mesh_peers<'a>(
    reports: impl IntoIterator<Item = (bool, &'a str)>,
) -> Vec<serde_json::Value> {
    reports
        .into_iter()
        .map(|(healthy, state)| serde_json::json!({"healthy":healthy,"state":state}))
        .collect()
}

/// A handoff may outlive the HTTP request that started it. Count the
/// actual worker operations and release their entries on error or unwind.
static HANDOFFS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[must_use]
pub struct HandoffGuard(());
pub fn begin_handoff() -> HandoffGuard {
    HANDOFFS.fetch_add(1, Ordering::Relaxed);
    HandoffGuard(())
}
impl Drop for HandoffGuard {
    fn drop(&mut self) {
        HANDOFFS.fetch_sub(1, Ordering::Relaxed);
    }
}
pub fn local_peers() -> Vec<serde_json::Value> {
    mesh_peers((0..HANDOFFS.load(Ordering::Relaxed)).map(|_| (true, "prefill")))
}

pub struct Route {
    policies: [Option<AutoRoutePolicy>; 3],
    pub roof: Option<f64>,
    pub bytes: u64,
    pub panel: Option<oxw::oxf3::Tensor>,
    pub forecast: Option<oxe_core::calibrate::PackForecast>,
}
static ROUTE: OnceLock<Route> = OnceLock::new();
pub fn current() -> Option<&'static Route> {
    ROUTE.get()
}
pub fn configure(g: &gguf::Gguf, d: Option<&ModelDesc>, context_len: usize, mode: Mode) {
    let arch = g.header.architecture().unwrap_or_default();
    let count = |key: &str| {
        g.header
            .get(&format!("{arch}.{key}"))
            .and_then(|v| v.as_u64())
            .unwrap_or(0)
    };
    let (used, experts) = d.map_or_else(
        || (count("expert_used_count"), count("expert_count")),
        |d| (d.n_expert_used as u64, d.n_expert as u64),
    );
    let mut active = 0u64;
    let mut total = 0u64;
    let mut panel = None;
    for t in &g.header.tensors {
        let bytes = t.bytes();
        total = total.saturating_add(bytes);
        active = active.saturating_add(
            match d.map_or_else(
                || {
                    if t.name.contains("_exps") {
                        Role::Expert
                    } else if t.name.starts_with("token_embd.") {
                        Role::Embedding
                    } else {
                        Role::Dense
                    }
                },
                |d| role(t, d),
            ) {
                Role::Dense => bytes,
                Role::Embedding => bytes / t.shape.get(1).copied().unwrap_or(1).max(1),
                Role::Mtp => 0,
                Role::Expert => {
                    ((bytes as u128 * used.min(experts) as u128) / experts.max(1) as u128) as u64
                }
            },
        );
        if panel.is_none()
            && t.ty == gguf::GgmlType::Q4_K
            && (2..=3).contains(&t.shape.len())
            && t.shape[0] <= 8192
            && t.shape[1] >= 32
            && t.name.len() <= 256
        {
            panel = g
                .header
                .data_offset
                .checked_add(t.offset)
                .map(|offset| oxw::oxf3::Tensor {
                    name: t.name.clone(),
                    offset,
                    bytes,
                    shape: [t.shape.get(2).copied().unwrap_or(1), t.shape[1], t.shape[0]],
                    dtype: oxw::oxf3::Dtype::Q4K,
                });
        }
    }
    configure_weights(
        total,
        active,
        d.map_or(experts > 0, ModelDesc::has_moe_ffn),
        panel,
        context_len,
        mode,
    );
}

pub fn configure_weights(
    total: u64,
    active: u64,
    is_moe: bool,
    panel: Option<oxw::oxf3::Tensor>,
    context_len: usize,
    mode: Mode,
) {
    let path = oxe_control::settings::config().with_file_name("plan.json");
    let body = std::fs::symlink_metadata(&path)
        .ok()
        .filter(|m| m.file_type().is_file() && m.len() <= 64 * 1024)
        .and_then(|_| std::fs::read_to_string(&path).ok());
    let plan = body.as_deref().and_then(|s| s.parse::<PlanRouter>().ok());
    let forecast = plan.as_ref().and_then(|p| p.profile.forecast);
    let geometry = Geometry {
        total_bytes: total,
        active_bytes: active,
        is_moe,
        context_len,
        batch_size: if crate::batch::explicit_batch_from_env() {
            crate::batch::batch_max_seqs_from_env()
        } else {
            1
        },
        quality_profile: mode,
    };
    let online = sched::online_allowed_cpus().len();
    let allowed = std::thread::available_parallelism().map_or(online, |n| online.min(n.get()));
    let threads = std::env::var("OXE_THREADS")
        .ok()
        .and_then(|v| v.parse().ok());
    let policies = [Mode::Strict, Mode::Fast, Mode::Turbo].map(|quality_profile| {
        plan.as_ref().map(|p| {
            p.route(
                Geometry {
                    quality_profile,
                    ..geometry
                },
                allowed,
                threads,
            )
        })
    });
    MODE.store(mode as u8, Ordering::Relaxed);
    let _ = ROUTE.set(Route {
        policies,
        roof: plan.and_then(|p| p.roof_gbps),
        bytes: active,
        panel,
        forecast,
    });
    let _ = model::engine::DECODE_OBSERVER.set(record);
}
pub fn policy() -> Option<AutoRoutePolicy> {
    current()?.policies[MODE.load(Ordering::Relaxed) as usize]
}

use oxe_core::{receipt::StepPhases, telemetry::TelemetryRing};
static STEPS: TelemetryRing = TelemetryRing::new();
static DETAIL: TelemetryRing = TelemetryRing::new();

pub(crate) fn reset_samples() {
    // A zero duration invalidates the preceding request's last sample.
    for ring in [&STEPS, &DETAIL] {
        ring.record_step(0, 0, StepPhases::default());
    }
}
fn record(wall: u64, detail: Option<&model::engine::Prof>) {
    use model::plan::PhaseKind::*;
    let Some(r) = current() else { return };
    let hz = model::engine::tick_hz().max(1);
    let ns = |ticks: u64| ((u128::from(ticks) * 1_000_000_000) / u128::from(hz)) as u64;
    let mut phases = StepPhases::default();
    if let Some(s) = detail {
        let work = |kind: model::plan::PhaseKind| s.phase_work[kind.index()];
        phases.attn =
            ns(work(AttnQkv) + work(AttnCore) + work(AttnOut) + work(RecMix) + work(RecOut));
        phases.moe_route = ns(work(MoeRouter));
        phases.moe_ffn = ns(work(MoeGateUp) + work(MoeDown) + work(DenseGateUp) + work(DenseDown));
        phases.lm_head = ns(work(Head));
        phases.sync = ns(s.phase_wait.iter().sum());
        DETAIL.record_step(ns(wall), r.bytes, phases);
    }
    STEPS.record_step(ns(wall), r.bytes, phases);
}
pub fn status(decoding: bool) -> serde_json::Value {
    let roof = current().and_then(|r| r.roof);
    let step = decoding.then(|| STEPS.recent(0, roof)).flatten();
    let breakdown = decoding.then(|| DETAIL.recent(0, roof)).flatten().map(|s| {
        let mut v = serde_json::to_value(s.phases).unwrap();
        v["unexplained"] = s.unexplained.into();
        v["wall_ns"] = s.wall_ns.into();
        v
    });
    let mode = MODE.load(Ordering::Relaxed) as usize;
    let plan = current().and_then(|r| r.policies[mode]).map(|p| {
        serde_json::json!({
            "quality_profile":(["strict","fast","turbo"][mode]), "workers":p.workers,
            "prefill":format!("{:?}",p.prefill),
            "gpu_split_pct":p.gpu_split_pct,
            "residency":format!("{:?}",p.residency),
            "verified_speculation":p.verified_speculation
        })
    });
    let status = serde_json::json!({
        "achieved_gbps":step.as_ref().map(|s|s.achieved_gbps),
        "roof_gbps":roof,
        "roof_pct":step.and_then(|s|s.roof_pct),
        "active_backend":BACKEND.get(),
        "critical_path_breakdown":breakdown,
        "oxf3_pack_state":crate::bg_pack::state(),
        "plan_defaults":plan,
        "mesh_peers":local_peers()
    });
    #[cfg(feature = "flash-npu")]
    {
        if let Some((layers, cpu)) = *W4A8_LAYERS.lock().unwrap() {
            let total = qwen4exp::qwen4_experts::LAYERS;
            let mut status = status;
            status["w4a8_layers"] = layers.into();
            status["total_layers"] = total.into();
            status["cpu_tail_layers"] = cpu.into();
            return status;
        }
    }
    status
}

#[test]
fn handoff_health_is_scoped_to_worker_lifetime() {
    let before = local_peers().len();
    let guard = begin_handoff();
    assert_eq!(
        status(false)["mesh_peers"].as_array().unwrap().len(),
        before + 1
    );
    drop(guard);
    assert_eq!(local_peers().len(), before);
}

#[test]
fn backend_follows_opened_graph() {
    assert_eq!(backend("mlx", "safetensors-affine-f32-kv-v1"), "CPU");
    assert_eq!(
        backend("mlx", "safetensors-metal-affine-f32-kv-v1"),
        "Metal prefill"
    );
    assert_eq!(
        backend("oxe", "native npu-prefill=w8"),
        "Hexagon NPU prefill"
    );
    assert_eq!(backend("qwen4", "gpu=vulkan"), "Vulkan");
}

#[test]
fn request_quality_tracks_turbo_inside_near_lossless() {
    use crate::engine::{FastConfig, FastMode};
    assert_eq!(quality(FastMode::Strict), Mode::Strict);
    assert_eq!(
        quality(FastMode::NearLossless(FastConfig::default_near_lossless())),
        Mode::Fast
    );
    assert_eq!(
        quality(FastMode::Turbo(FastConfig::default_turbo())),
        Mode::Turbo
    );
}
