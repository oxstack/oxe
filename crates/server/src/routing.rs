//! Immutable startup snapshot for the single loaded engine.
use model::desc::{role, ModelDesc, Role};
use oxe_ir::router::{AutoRoutePolicy, Geometry, PlanRouter};
use std::sync::OnceLock;

pub struct Route {
    pub policy: Option<AutoRoutePolicy>,
    pub roof: Option<f64>,
    pub bytes: u64,
    pub panel: Option<oxw::oxf3::Tensor>,
    pub forecast: Option<oxw::packer::Forecast>,
}
static ROUTE: OnceLock<Route> = OnceLock::new();
pub fn current() -> Option<&'static Route> {
    ROUTE.get()
}
pub fn configure(g: &gguf::Gguf, d: &ModelDesc, context_len: usize) {
    let mut active = 0u64;
    let mut total = 0u64;
    let mut panel = None;
    for t in &g.header.tensors {
        let bytes = t.bytes();
        total = total.saturating_add(bytes);
        active = active.saturating_add(match role(t, d) {
            Role::Dense => bytes,
            Role::Embedding => bytes / t.shape.get(1).copied().unwrap_or(1).max(1),
            Role::Mtp => 0,
            Role::Expert => {
                ((bytes as u128 * d.n_expert_used.min(d.n_expert) as u128)
                    / d.n_expert.max(1) as u128) as u64
            }
        });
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
    let path = oxe_control::settings::config().with_file_name("plan.json");
    let body = std::fs::symlink_metadata(&path)
        .ok()
        .filter(|m| m.file_type().is_file() && m.len() <= 64 * 1024)
        .and_then(|_| std::fs::read_to_string(&path).ok());
    let plan = body.as_deref().and_then(|s| s.parse::<PlanRouter>().ok());
    let forecast = body.as_deref().and_then(|s| {
        let v: serde_json::Value = serde_json::from_str(s).ok()?;
        Some(oxw::packer::Forecast {
            expected_reuse: v["expected_reuse"].as_u64()?,
            saved_ms_per_run: v["saved_ms_per_run"].as_f64()?,
            pack_ms: v["pack_ms"].as_f64()?,
        })
    });
    let geometry = Geometry {
        total_bytes: total,
        active_bytes: active,
        is_moe: d.has_moe_ffn(),
        context_len,
        batch_size: if crate::batch::explicit_batch_from_env() {
            crate::batch::batch_max_seqs_from_env()
        } else {
            1
        },
        quality_profile: oxe_core::Mode::Strict,
    };
    let online = sched::online_allowed_cpus().len();
    let allowed = std::thread::available_parallelism().map_or(online, |n| online.min(n.get()));
    let policy = plan.as_ref().map(|p| {
        p.route(
            geometry,
            allowed,
            std::env::var("OXE_THREADS")
                .ok()
                .and_then(|v| v.parse().ok()),
        )
    });
    let _ = ROUTE.set(Route {
        policy,
        roof: plan.and_then(|p| p.roof_gbps),
        bytes: active,
        panel,
        forecast,
    });
    let _ = model::engine::DECODE_OBSERVER.set(record);
}
pub fn policy() -> Option<AutoRoutePolicy> {
    current()?.policy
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
    let plan = policy().map(|p| {
        serde_json::json!({
            "workers":p.workers,
            "prefill":format!("{:?}",p.prefill),
            "gpu_split_pct":p.gpu_split_pct,
            "residency":format!("{:?}",p.residency),
            "verified_speculation":p.verified_speculation
        })
    });
    serde_json::json!({
        "achieved_gbps":step.as_ref().map(|s|s.achieved_gbps),
        "roof_gbps":roof,
        "roof_pct":step.and_then(|s|s.roof_pct),
        "active_backend":current().map(|_|"CPU"),
        "critical_path_breakdown":breakdown,
        "oxf3_pack_state":crate::bg_pack::state(),
        "plan_defaults":plan,
        "mesh_peers":[]
    })
}
