//! Response-local image telemetry. Never retain a request, generated
//! content, paths, model identifiers, or arbitrary strings from events.
#![forbid(unsafe_code)]
use image_flow::images::Manifest;
use oxe_core::{
    plan::*,
    receipt::{Fallback, RouteReceipt, Stage},
    Mode,
};
use serde_json::{json, Value};
use std::fmt::Write;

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

pub(crate) fn attach(response: &mut Value, manifest: &Manifest, shape: u64, mode: &str) {
    let family = match manifest {
        Manifest::Klein { .. } => 1,
        Manifest::Ideogram { .. } => 2,
        Manifest::ZImageTurbo { .. } => 3,
        Manifest::Schnell { .. } => 4,
        Manifest::Dev { .. } => 5,
        #[cfg(debug_assertions)]
        Manifest::Test => 6,
    };
    let mode = match mode {
        "strict" => Mode::Strict,
        "fast" => Mode::Fast,
        "turbo" => Mode::Turbo,
        _ => return,
    };
    let Some(meta) = response.get_mut("oxe").and_then(Value::as_object_mut) else {
        return;
    };
    let Some(events) = meta.get("stage_cache").and_then(Value::as_array) else {
        return;
    };
    let mut stages = vec![];
    let mut backends = vec![];
    let mut mask = 0;
    let mut warm = false;
    for event in events.iter().take(32) {
        let Some(hit) = event.get("hit").and_then(Value::as_bool) else {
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
    // A public route class, intentionally independent of private artifact
    // identity. Never use this telemetry digest as a weight or KV cache key.
    let key = PlanSpec {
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
            prompt_schedule: meta
                .get("steps")
                .and_then(Value::as_u64)
                .and_then(|v| v.try_into().ok())
                .unwrap_or_default(),
        },
    }
    .key();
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
        receipt: RouteReceipt {
            kernel_ids: &[],
            useful_rows: 0,
            padded_rows: 0,
            tile_count: 0,
            mapped_bytes: 0,
            copied_bytes: 0,
            rpc_count: 0,
            scalar_fallbacks: 0,
            mode,
            backend_stages: &backends,
            fallback_reason: Some(Fallback::Incomplete),
            compact: false,
            available_slots: 0,
        },
    };
    meta.insert("decision".into(), record.metadata());
}

#[cfg(test)]
mod tests {
    use super::*;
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
            attach(&mut response, &Manifest::Test, job.shape_bucket(), "fast");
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
        attach(&mut value, &manifest, 32, "fast");
        let record = value["oxe"]["decision"].clone();
        assert!(!record.to_string().contains("secret"));
        assert_eq!(record["version"], 1);
        assert_eq!(record["stages"][0]["backend"], "cache");
        assert_eq!(record["stages"][1]["backend"], "npu");
        assert_eq!(record["receipt"]["fallback_reason"], "Incomplete");
        assert!(record["receipt"]["rpc_count"].is_null());
        assert_eq!(record["plan_key"].as_str().unwrap().len(), 64);
        attach(&mut value, &manifest, 32, "turbo");
        assert_ne!(record["plan_key"], value["oxe"]["decision"]["plan_key"]);
        value["oxe"]["stage_cache"] = json!(vec![json!({"stage":"dit","hit":false}); 100]);
        attach(&mut value, &manifest, 32, "fast");
        assert_eq!(
            value["oxe"]["decision"]["stages"].as_array().unwrap().len(),
            32
        );
    }
}
