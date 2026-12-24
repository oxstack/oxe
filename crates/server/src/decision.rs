//! Bounded local inference telemetry. Never retain a request, generated
//! content, paths, model identifiers, or arbitrary strings from events.
#![forbid(unsafe_code)]
use image_flow::images::Manifest;
use oxe_core::{
    plan::*,
    receipt::{CriticalPathLedger, Fallback, RequestClock, RouteReceipt, Stage},
    Mode,
};
use serde_json::{json, Value};
use std::{
    collections::{hash_map::RandomState, VecDeque},
    fmt::Write,
    hash::BuildHasher,
    sync::{
        atomic::{AtomicU64, Ordering},
        Mutex,
    },
};

struct DecisionRecord<'a> {
    key: PlanKey,
    receipt: RouteReceipt<'a>,
    stages: Vec<Value>,
    explanation: &'static str,
}
impl DecisionRecord<'_> {
    fn metadata(&self) -> Value {
        let mut digest = String::with_capacity(64);
        for b in self.key.0 {
            write!(digest, "{b:02x}").unwrap();
        }
        let r = &self.receipt;
        let complete = r.fallback_reason != Some(Fallback::Incomplete);
        let mode = match r.mode {
            Mode::Strict => "strict",
            Mode::Fast => "fast",
            Mode::Turbo => "turbo",
        };
        json!({
            "version": 1,
            "plan_key": digest,
            "mode": mode,
            "stages": self.stages,
            "explanation": self.explanation,
            "receipt": {
                "kernel_ids": r.kernel_ids.iter().map(|k| k.0.get()).collect::<Vec<_>>(),
                "backend_stages": r.backend_stages.iter().map(|s| format!("{s:?}")).collect::<Vec<_>>(),
                "fallback_reason": r.fallback_reason.map(|f| format!("{f:?}")),
                "useful_rows": complete.then_some(r.useful_rows),
                "padded_rows": complete.then_some(r.padded_rows),
                "tile_count": complete.then_some(r.tile_count),
                "mapped_bytes": complete.then_some(r.mapped_bytes),
                "copied_bytes": complete.then_some(r.copied_bytes),
                "rpc_count": complete.then_some(r.rpc_count),
                "scalar_fallbacks": complete.then_some(r.scalar_fallbacks),
                "compact": complete.then_some(r.compact),
                "available_slots": complete.then_some(r.available_slots),
            }
        })
    }
}

static NEXT_INSTANCE: AtomicU64 = AtomicU64::new(1);

struct Ring {
    instance: u64,
    total: u64,
    entries: VecDeque<Value>,
}

impl Default for Ring {
    fn default() -> Self {
        let seq = NEXT_INSTANCE.fetch_add(1, Ordering::Relaxed);
        let instance = RandomState::new().hash_one((std::process::id(), seq)) | 1;
        Self {
            instance,
            total: 0,
            entries: VecDeque::new(),
        }
    }
}

pub struct DecisionLog(Mutex<Ring>, Option<String>);
impl Default for DecisionLog {
    fn default() -> Self {
        let path = oxe_control::settings::config().with_file_name("plan.json");
        let fingerprint =
            oxe_control::settings::read_calibration::<oxe_core::calibrate::PlanProfile>(&path)
                .ok()
                .map(|p| p.fingerprint());
        Self(Mutex::default(), fingerprint)
    }
}

fn complete(entry: &mut Value, l: CriticalPathLedger, profile: Option<&str>, rate: f64) {
    let image = entry["kind"] == "image";
    let r = &mut entry["receipt"];
    r["ledger"] = json!(l);
    if l.wall_ns == 0 || l.overcounted() {
        r["status"] = "Incomplete".into();
        return;
    }
    r["status"] = "Complete".into();
    r["unexplained_pct"] = l.unexplained_pct().into();
    if let Some(fp) = profile.filter(|x| x.len() == 64 && x.bytes().all(|b| b.is_ascii_hexdigit()))
    {
        r["calibration_fingerprint"] = fp.into();
    }
    if image {
        r["image_ms"] = (l.wall_ns as f64 / 1e6).into()
    } else {
        r["tok_per_s"] = rate.max(0.).into()
    }
}

fn ns(ms: f64) -> u64 {
    (ms * 1e6) as u64
}

impl DecisionLog {
    fn push(&self, mut entry: Value) {
        let mut ring = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if ring.entries.len() == oxe_control::DECISION_CAPACITY {
            ring.entries.pop_front();
        }
        ring.total = ring.total.saturating_add(1);
        entry["seq"] = ring.total.into();
        ring.entries.push_back(entry);
    }

    pub fn snapshot(&self, limit: usize, after: u64) -> Value {
        self.snapshot_for(limit, after, None)
    }

    pub fn snapshot_for(&self, limit: usize, after: u64, instance: Option<u64>) -> Value {
        let ring = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let effective_after = match instance {
            Some(id) if id != ring.instance => 0,
            _ => after,
        };
        let rows: Vec<_> = ring
            .entries
            .iter()
            .rev()
            .take_while(|v| v["seq"].as_u64().is_some_and(|s| s > effective_after))
            .take(limit.clamp(1, oxe_control::DECISION_CAPACITY))
            .collect();
        json!({"version":1,"instance":ring.instance,"capacity":oxe_control::DECISION_CAPACITY,
            "count":rows.len(),"total_recorded":ring.total,"decisions":rows})
    }

    pub(crate) fn query(&self, uri: &hyper::Uri, headers: &hyper::HeaderMap) -> (u16, Value) {
        match oxe_control::decision_limit(uri.query()) {
            Ok(limit) => {
                let after = headers
                    .get("x-oxe-after")
                    .and_then(|v| v.to_str().ok()?.parse().ok())
                    .unwrap_or(0);
                let instance = headers
                    .get("x-oxe-instance")
                    .and_then(|v| v.to_str().ok()?.parse().ok());
                (200, self.snapshot_for(limit, after, instance))
            }
            Err(e) => (400, crate::api::error_json(400, e)),
        }
    }

    // Rebuild from public fields even across the authenticated child boundary.
    pub fn ingest(&self, payload: &Value, cursor: &mut u64) {
        let Some(rows) = payload["decisions"].as_array() else {
            return;
        };
        let mut max_seq = *cursor;
        for row in rows.iter().take(oxe_control::DECISION_CAPACITY).rev() {
            let Some(seq) = row["seq"].as_u64().filter(|s| s > cursor) else {
                continue;
            };
            max_seq = max_seq.max(seq);
            let Some(mode) = row["mode"].as_str().and_then(parse_mode) else {
                continue;
            };
            let mut entry = match row["kind"].as_str() {
                Some("text") => {
                    let r = &row["receipt"];
                    text(
                        mode,
                        row["backend"].as_str(),
                        r["evaluated"].as_u64().unwrap_or(0),
                        r["generated"].as_u64().unwrap_or(0),
                        r["reused"].as_u64().unwrap_or(0),
                    )
                }
                Some("image") => {
                    let Some(key) = row["plan_key"]
                        .as_str()
                        .filter(|k| k.len() == 64 && k.bytes().all(|b| b.is_ascii_hexdigit()))
                    else {
                        continue;
                    };
                    let Some(stages) = row["stages"].as_array() else {
                        continue;
                    };
                    let mut digest = [0; 32];
                    for (i, byte) in digest.iter_mut().enumerate() {
                        *byte = u8::from_str_radix(&key[2 * i..2 * i + 2], 16).unwrap();
                    }
                    image_record(stages, mode, "warm", |_| PlanKey(digest))
                }
                _ => continue,
            };
            let r = &row["receipt"];
            if let Ok(l) = serde_json::from_value::<CriticalPathLedger>(r["ledger"].clone()) {
                if r["status"] == "Complete"
                    || (r["status"] == "Incomplete" && (l.wall_ns == 0 || l.overcounted()))
                {
                    complete(
                        &mut entry,
                        l,
                        r["calibration_fingerprint"].as_str(),
                        r["tok_per_s"].as_f64().unwrap_or_default(),
                    );
                }
            }
            self.push(entry);
        }
        *cursor = max_seq;
    }
}

fn parse_mode(mode: &str) -> Option<Mode> {
    match mode {
        "strict" => Some(Mode::Strict),
        "fast" => Some(Mode::Fast),
        "turbo" => Some(Mode::Turbo),
        _ => None,
    }
}

pub(crate) fn record_text<E: crate::engine::Engine>(
    state: &crate::service::State<E>,
    t: &crate::generate::Timings,
    clock: RequestClock,
    memo: bool,
) {
    state.metrics.record(t, memo);
    let backend = state
        .cfg
        .engine_status
        .as_ref()
        .and_then(|s| s["active_backend"].as_str());
    let mut entry = text(
        parse_mode(t.mode).unwrap_or(Mode::Strict),
        backend,
        t.prompt_n as u64,
        t.predicted_n as u64,
        t.cache_n as u64,
    );
    let mut l = clock.finish();
    // Memo timing fields may describe the original computation.
    if !memo {
        l.sync_bubble_ns = ns(t.queue_ms + t.fair_wait_ms).min(l.wall_ns);
        let prompt = ns(t.prompt_ms).min(l.unexplained_ns());
        match entry["backend"].as_str() {
            Some("cpu") => l.cpu_only_ns = prompt,
            Some("npu") => l.dsp_only_ns = prompt,
            Some("gpu") => l.gpu_only_ns = prompt,
            _ => {}
        }
        if entry["backend"] == "cpu" {
            l.cpu_only_ns += ns(t.predicted_ms).min(l.unexplained_ns());
        }
    }
    let rate = text_rate(
        t.predicted_n as f64,
        if memo { 0. } else { t.predicted_ms },
        l.wall_ns,
    );
    complete(&mut entry, l, state.decisions.1.as_deref(), rate);
    state.decisions.push(entry);
}

fn text_rate(tokens: f64, predicted_ms: f64, wall_ns: u64) -> f64 {
    if predicted_ms > 0. {
        let rate = 1000. * tokens / predicted_ms;
        if rate.is_finite() {
            return rate;
        }
    }
    tokens * 1e9 / wall_ns.max(1) as f64
}

fn text(mode: Mode, backend: Option<&str>, evaluated: u64, generated: u64, reused: u64) -> Value {
    let (name, code, stages): (_, _, &[Stage]) = match backend {
        Some("cpu" | "CPU") => ("cpu", 1, &[Stage::Cpu]),
        Some("npu" | "Hexagon NPU prefill") => ("npu", 2, &[Stage::Npu]),
        Some("gpu" | "Metal prefill" | "Vulkan") => ("gpu", 3, &[Stage::Gpu]),
        Some("Hexagon NPU prefill + Adreno") => ("hybrid", 4, &[Stage::Npu, Stage::Gpu]),
        Some("CPU + Adreno" | "Hexagon emulator + Adreno") => {
            ("hybrid", 4, &[Stage::Cpu, Stage::Gpu])
        }
        // Emulation executes on the host, without a DSP dispatch.
        Some(name) if name.starts_with("Hexagon emulator") => ("cpu", 1, &[Stage::Cpu]),
        Some("hybrid") => ("hybrid", 4, &[]),
        _ => ("unknown", 0, &[]),
    };
    let key = PlanSpec {
        artifact: ArtifactId([0; 32]),
        caps: DeviceCapsDigest([0; 32]),
        driver_ver: "text",
        compiler_ver: "route-v1",
        shape_bucket: 0,
        policy_epoch: 1,
        numerics: NumericsContract {
            mode,
            backend: code,
            kv_layout: 0,
            accumulation: 0,
            prompt_schedule: 0,
        },
    }
    .key();
    let mut entry = DecisionRecord {
        key,
        stages: vec![],
        receipt: incomplete(mode, stages),
        explanation: if reused > 0 {
            "Reused cached context before generating text."
        } else {
            "Generated text without reusing cached context."
        },
    }
    .metadata();
    entry["kind"] = "text".into();
    entry["backend"] = name.into();
    entry["warm"] = (reused > 0).into();
    entry["receipt"]["evaluated"] = evaluated.into();
    entry["receipt"]["generated"] = generated.into();
    entry["receipt"]["reused"] = reused.into();
    entry
}
pub(crate) fn attach(
    clock: RequestClock,
    log: &DecisionLog,
    response: &mut Value,
    manifest: &Manifest,
    shape: u64,
    mode: &str,
) {
    let family = match manifest {
        Manifest::Klein { .. } => 1,
        Manifest::Ideogram { .. } => 2,
        Manifest::ZImageTurbo { .. } => 3,
        Manifest::Schnell { .. } => 4,
        Manifest::Dev { .. } => 5,
        #[cfg(debug_assertions)]
        Manifest::Test => 6,
    };
    let Some(mode) = parse_mode(mode) else { return };
    let Some(meta) = response.get_mut("oxe").and_then(Value::as_object_mut) else {
        return;
    };
    let Some(events) = meta.get("stage_cache").and_then(Value::as_array) else {
        return;
    };
    let prompt_schedule = meta
        .get("steps")
        .and_then(Value::as_u64)
        .and_then(|v| v.try_into().ok())
        .unwrap_or_default();
    // A public route class, intentionally independent of private artifact
    // identity. Never use this telemetry digest as a weight or KV cache key.
    let mut entry = image_record(events, mode, "hit", |mask| {
        PlanSpec {
            artifact: ArtifactId([family; 32]),
            caps: DeviceCapsDigest([0; 32]),
            driver_ver: "image",
            compiler_ver: "stage-v1",
            shape_bucket: shape,
            policy_epoch: 1,
            numerics: NumericsContract {
                mode,
                backend: mask,
                kv_layout: 0,
                accumulation: 0,
                prompt_schedule,
            },
        }
        .key()
    });
    let mut l = clock.finish();
    l.cpu_only_ns = ns(meta
        .get("png_ms")
        .and_then(Value::as_f64)
        .unwrap_or_default())
    .min(l.wall_ns);
    for e in events.iter().take(32) {
        // DiT cache lookup/load duration is independent of sampling.
        let ms = match e["stage"].as_str() {
            Some("encoder") if e["hit"] == false => &e["ms"],
            Some("dit") => &e["sample_ms"],
            Some("vae") => &e["decode_ms"],
            _ => continue,
        };
        let elapsed = ns(ms.as_f64().unwrap_or_default()).min(l.unexplained_ns());
        match e["backend"].as_str() {
            Some("cpu") => l.cpu_only_ns += elapsed,
            Some("gpu") => l.gpu_only_ns += elapsed,
            Some("npu") => l.dsp_only_ns += elapsed,
            _ => {}
        }
    }
    complete(&mut entry, l, log.1.as_deref(), 0.);
    log.push(entry.clone());
    meta.insert("decision".into(), entry);
}

fn image_record(
    events: &[Value],
    mode: Mode,
    hit_field: &str,
    plan: impl FnOnce(u32) -> PlanKey,
) -> Value {
    let mut stages = vec![];
    let mut backends = vec![];
    let mut mask = 0;
    let mut warm = false;
    for event in events.iter().take(32) {
        let Some(hit) = event.get(hit_field).and_then(Value::as_bool) else {
            continue;
        };
        let (name, index) = match event.get("stage").and_then(Value::as_str) {
            Some("encoder") => ("encoder", 0),
            Some("dit") => ("dit", 1),
            Some("vae") => ("vae", 2),
            Some("ideogram_w8") => ("ideogram_w8", 3),
            _ => continue,
        };
        let backend = match (name, hit, event.get("backend").and_then(Value::as_str)) {
            ("encoder", true, _) => "cache",
            (_, _, Some("cpu")) => "cpu",
            (_, _, Some("gpu")) => "gpu",
            ("ideogram_w8", true, _) => "cache",
            (_, _, Some("npu")) => "npu",
            _ => "unknown",
        };
        let code = match backend {
            "cpu" => {
                backends.push(Stage::Cpu);
                1
            }
            "npu" => {
                backends.push(Stage::Npu);
                2
            }
            "gpu" => {
                backends.push(Stage::Gpu);
                16
            }
            "cache" => 4,
            _ => 8,
        };
        mask |= code << (index * 5);
        warm |= hit;
        stages.push(json!({"stage":name,"backend":backend,"warm":hit}));
    }
    let key = plan(mask);
    // Legacy stage events cannot certify kernel-level coverage. Report an
    // incomplete receipt with null counters instead of asserting no fallback.
    let record = DecisionRecord {
        key,
        stages,
        explanation: if warm {
            "Reused matching image stages and loaded any missing stages."
        } else {
            "Loaded image stages because no matching stages were cached."
        },
        receipt: incomplete(mode, &backends),
    };
    let mut entry = record.metadata();
    entry["kind"] = "image".into();
    entry["warm"] = warm.into();
    entry["backend"] = match backends.first() {
        Some(first) if backends.iter().any(|s| s != first) => "hybrid",
        Some(Stage::Cpu) => "cpu",
        Some(Stage::Gpu) => "gpu",
        Some(Stage::Npu) => "npu",
        _ => "unknown",
    }
    .into();
    entry
}

fn incomplete(mode: Mode, backends: &[Stage]) -> RouteReceipt<'_> {
    RouteReceipt {
        kernel_ids: &[],
        useful_rows: 0,
        padded_rows: 0,
        tile_count: 0,
        mapped_bytes: 0,
        copied_bytes: 0,
        rpc_count: 0,
        scalar_fallbacks: 0,
        mode,
        backend_stages: backends,
        fallback_reason: Some(Fallback::Incomplete),
        compact: false,
        available_slots: 0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_survives_allowlisted_ingestion() {
        let mut entry = text(Mode::Strict, Some("cpu"), 5, 3, 0);
        let ledger = CriticalPathLedger {
            wall_ns: 10000,
            cpu_only_ns: 9970,
            page_faults_minor: 4,
            ..Default::default()
        };
        let fingerprint = "a".repeat(64);
        complete(&mut entry, ledger, Some(&fingerprint), 32.);
        entry["seq"] = 1.into();
        entry["receipt"]["ledger"]["private"] = "sensitive".into();
        let log = DecisionLog::default();
        let mut cursor = 0;
        log.ingest(&json!({"decisions":[entry]}), &mut cursor);
        let snapshot = log.snapshot(1, 0);
        let r = &snapshot["decisions"][0]["receipt"];
        assert_eq!(r["ledger"], json!(ledger));
        assert_eq!(r["calibration_fingerprint"], fingerprint);
        assert_eq!(r["tok_per_s"], 32.);
        assert_eq!(r["unexplained_pct"], 0.3);
        assert!(!snapshot.to_string().contains("sensitive"));
    }

    #[test]
    fn subnormal_prediction_uses_wall_rate() {
        assert_eq!(text_rate(3., f64::from_bits(1), 500_000_000), 6.);
    }

    #[test]
    fn invalid_ledgers_cannot_claim_completion() {
        for wall_ns in [0, 1] {
            let mut row = text(Mode::Strict, Some("cpu"), 0, 1, 0);
            row["seq"] = 1.into();
            row["receipt"]["status"] = "Complete".into();
            row["receipt"]["ledger"] = json!(CriticalPathLedger {
                wall_ns,
                cpu_only_ns: 2,
                ..Default::default()
            });
            let log = DecisionLog::default();
            log.ingest(&json!({"decisions":[row]}), &mut 0);
            assert_eq!(
                log.snapshot(1, 0)["decisions"][0]["receipt"]["status"],
                "Incomplete"
            );
        }
    }

    #[test]
    fn concurrent_ring_keeps_newest_entries() {
        let log = DecisionLog::default();
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..64 {
                        log.push(text(Mode::Fast, Some("private"), 1, 2, 3));
                    }
                });
            }
        });
        let snapshot = log.snapshot(usize::MAX, 0);
        assert_eq!(snapshot["total_recorded"], 512);
        assert_eq!(snapshot["count"], 256);
        for (index, row) in snapshot["decisions"].as_array().unwrap().iter().enumerate() {
            assert_eq!(row["seq"], 512 - index);
            assert_eq!(row["backend"], "unknown");
        }
        assert_eq!(log.snapshot(256, 510)["count"], 2);
    }
    #[cfg(debug_assertions)]
    #[test]
    fn decision_tracks_real_cache_hits() {
        use image_flow::images::{parse, ImageStageCache};
        let job = parse(
            "application/json",
            br#"{"model":"art","prompt":"sensitive-input","size":"256x256","seed":17,"steps":1}"#,
            false,
        )
        .unwrap();
        let cache = ImageStageCache::default();
        for expected in [false, true] {
            let mut response = cache
                .run(
                    &job,
                    &Manifest::Test,
                    "fast",
                    &Default::default(),
                    256 << 20,
                )
                .unwrap();
            attach(
                RequestClock::start(),
                &DecisionLog::default(),
                &mut response,
                &Manifest::Test,
                job.shape_bucket(),
                "fast",
            );
            let decision = &response["oxe"]["decision"];
            assert_eq!(decision["stages"][0]["warm"], expected);
            assert!(!decision.to_string().contains("sensitive-input"));
            assert!(decision.get("data").is_none());
        }
    }
    #[test]
    fn decision_is_bounded_and_allowlisted() {
        let manifest = Manifest::Schnell {
            transformer: "secret".into(),
            conditioning: "secret".into(),
            vae: "secret".into(),
        };
        let mut value = json!({"oxe":{"prompt":"secret","stage_cache":[{"stage":"secret","hit":true},{"stage":"encoder","hit":true},{"stage":"dit","backend":"npu","hit":false},{"stage":"vae","backend":"secret","hit":false}]}});
        attach(
            RequestClock::start(),
            &DecisionLog::default(),
            &mut value,
            &manifest,
            32,
            "fast",
        );
        let record = value["oxe"]["decision"].clone();
        assert!(!record.to_string().contains("secret"));
        assert_eq!(record["version"], 1);
        assert_eq!(record["stages"][0]["backend"], "cache");
        assert_eq!(record["stages"][1]["backend"], "npu");
        assert_eq!(record["receipt"]["status"], "Complete");
        assert!(record["receipt"]["image_ms"].is_number());
        assert_eq!(record["receipt"]["fallback_reason"], "Incomplete");
        assert!(record["receipt"]["rpc_count"].is_null());
        assert_eq!(record["plan_key"].as_str().unwrap().len(), 64);
        attach(
            RequestClock::start(),
            &DecisionLog::default(),
            &mut value,
            &manifest,
            32,
            "turbo",
        );
        assert_ne!(record["plan_key"], value["oxe"]["decision"]["plan_key"]);
        value["oxe"]["stage_cache"] = json!(vec![json!({"stage":"dit","hit":false}); 100]);
        attach(
            RequestClock::start(),
            &DecisionLog::default(),
            &mut value,
            &manifest,
            32,
            "fast",
        );
        assert_eq!(
            value["oxe"]["decision"]["stages"].as_array().unwrap().len(),
            32
        );
    }

    #[test]
    fn instance_mismatch_resets_cursor_and_recovers_from_poison() {
        let child_a = DecisionLog::default();
        let child_b = DecisionLog::default();
        child_a.push(text(Mode::Fast, Some("cpu"), 8, 4, 0));
        child_a.push(text(Mode::Fast, Some("cpu"), 8, 4, 0));
        let snap_a = child_a.snapshot(16, 0);
        let inst_a = snap_a["instance"].as_u64().unwrap();
        assert_ne!(inst_a, 0);

        // Even with after=2 from child_a, a restarted child_b with a new instance returns seq=1.
        child_b.push(text(Mode::Strict, Some("npu"), 16, 2, 4));
        let snap_b = child_b.snapshot_for(16, 2, Some(inst_a));
        assert_ne!(snap_b["instance"].as_u64().unwrap(), inst_a);
        assert_eq!(snap_b["count"], 1);
        assert_eq!(snap_b["decisions"][0]["seq"], 1);

        // Malformed rows still advance the ingest cursor cleanly.
        let sup = DecisionLog::default();
        let mut cursor = 0;
        sup.ingest(
            &json!({"decisions":[{"seq":3,"kind":"unknown","mode":"bad"}]}),
            &mut cursor,
        );
        assert_eq!(cursor, 3);
        assert_eq!(sup.snapshot(16, 0)["count"], 0);

        // Poisoning the lock does not panic future pushes or snapshots.
        let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _g = sup.0.lock().unwrap();
            panic!("poison test");
        }));
        sup.push(text(Mode::Turbo, Some("gpu"), 4, 4, 0));
        assert_eq!(sup.snapshot(16, 0)["count"], 1);
    }
}

#[test]
fn runtime_backend_labels_are_accounted_for() {
    for (label, expected) in [
        ("Vulkan", "gpu"),
        ("CPU + Adreno", "hybrid"),
        ("Hexagon NPU prefill + Adreno", "hybrid"),
        ("Hexagon emulator", "cpu"),
        ("Hexagon emulator + Adreno", "hybrid"),
    ] {
        assert_eq!(
            text(Mode::Strict, Some(label), 1, 1, 0)["backend"],
            expected
        );
    }
}
