//! Startup policy. Devices still require graph qualification and memory admission.
use crate::plan::BackendKind;
use oxe_core::{calibrate::PlanProfile, Mode};
use std::{io, str::FromStr};

#[derive(Clone, Copy)]
pub struct Geometry {
    pub total_bytes: u64,
    pub active_bytes: u64,
    pub is_moe: bool,
    pub context_len: usize,
    pub batch_size: usize,
    pub quality_profile: Mode,
}
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Residency {
    Resident,
    DualBank,
    Insufficient,
}
#[derive(Debug, Clone, Copy)]
pub struct AutoRoutePolicy {
    pub workers: usize,
    pub prefill: BackendKind,
    pub gpu_split_pct: u8,
    pub residency: Residency,
    pub verified_speculation: bool,
}
pub struct PlanRouter {
    pub profile: PlanProfile,
    pub roof_gbps: Option<f64>,
    budget: Option<u64>,
    nvme_gbps: f64,
    accelerator: BackendKind,
}
impl FromStr for PlanRouter {
    type Err = io::Error;
    fn from_str(s: &str) -> io::Result<Self> {
        let v: serde_json::Value = serde_json::from_str(s)?;
        use oxe_core::calibrate::Accelerator::*;
        let profile = s.parse::<PlanProfile>()?;
        let accelerator = match profile.accelerator {
            Metal | Adreno => BackendKind::Gpu,
            Hexagon | HexagonV73 | HexagonV81 => BackendKind::Npu,
            Cpu => BackendKind::Cpu,
        };
        Ok(Self {
            profile,
            roof_gbps: profile.roof_gbps.or_else(|| {
                v["samples"]
                    .as_array()?
                    .iter()
                    .filter_map(|s| s["read_gb_s"].as_f64())
                    .filter(|n| n.is_finite() && *n > 0.)
                    .max_by(f64::total_cmp)
            }),
            budget: ["available_ram_bytes", "cgroup_free", "memory_bytes"]
                .iter()
                .filter_map(|key| v[*key].as_u64())
                .min(),
            nvme_gbps: v["nvme_gbps"]
                .as_f64()
                .filter(|n| *n > 0.)
                .unwrap_or_default(),
            accelerator,
        })
    }
}
impl PlanRouter {
    pub fn route(&self, g: Geometry, allowed: usize, threads: Option<usize>) -> AutoRoutePolicy {
        let team = threads
            .filter(|n| *n > 0)
            .unwrap_or(self.profile.core_team)
            .min(allowed)
            .max(1);
        let batched = g.batch_size > 1;
        let prefill = if batched || g.context_len >= 128 {
            self.accelerator
        } else {
            BackendKind::Cpu
        };
        let residency = match self.budget {
            Some(limit) if limit < g.total_bytes => {
                if g.is_moe
                    && self.nvme_gbps > 0.
                    && g.active_bytes > 0
                    && g.active_bytes <= limit / 2
                {
                    Residency::DualBank
                } else {
                    Residency::Insufficient
                }
            }
            _ => Residency::Resident,
        };
        // A bandwidth-bound single stream can amortize verified proposals. Avoid
        // extra draft traffic with pressure on both banks or an already full batch.
        let verified_speculation = residency == Residency::Resident
            && !batched
            && (g.quality_profile != Mode::Strict
                || g.active_bytes as f64 >= self.roof_gbps.unwrap_or(1.) * 1e6);
        AutoRoutePolicy {
            workers: team,
            prefill,
            gpu_split_pct: if prefill == BackendKind::Gpu {
                self.profile.gpu_cpu_split_pct
            } else {
                0
            },
            residency,
            verified_speculation,
        }
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    fn geometry() -> Geometry {
        Geometry {
            total_bytes: 20 << 30,
            active_bytes: 3 << 30,
            is_moe: true,
            context_len: 8192,
            batch_size: 1,
            quality_profile: Mode::Strict,
        }
    }
    fn machine(team: usize, roof: u32, device: &str, ram: u64) -> PlanRouter {
        let mut value = json!({"schema":3,"core_team":team,"roof_gbps":roof,"accelerator":device,"available_ram_bytes":ram,"nvme_gbps":3.5,"gpu_cpu_split_pct":35});
        if device == "metal" {
            value["apple"] = json!({
                "performance_cpus": 8,
                "logical_cpus": team.max(12),
                "sme2": true,
                "cpu_read_mb_s": 120000,
                "metal_copy_mb_s": 200000
            });
        }
        value.to_string().parse().unwrap()
    }
    #[test]
    fn unified() {
        let p = machine(10, 273, "metal", 32 << 30);
        let r = p.route(geometry(), 12, None);
        assert_eq!(
            (r.prefill, r.gpu_split_pct, r.residency),
            (BackendKind::Gpu, 35, Residency::Resident)
        );
        assert!(r.verified_speculation);
    }
    #[test]
    fn elite_and_plus() {
        for n in [12, 8] {
            let p = machine(n, 135, "hexagon_v73", 12 << 30);
            let r = p.route(geometry(), n, None);
            assert_eq!(
                (r.workers, r.prefill, r.residency),
                (n, BackendKind::Npu, Residency::DualBank)
            );
            assert!(!r.verified_speculation);
            assert_eq!(p.route(geometry(), n, Some(4)).workers, 4);
        }
    }
    #[test]
    fn host() {
        let p = machine(16, 60, "cpu", 32 << 30);
        let mut g = geometry();
        g.batch_size = 4;
        let r = p.route(g, 16, None);
        assert_eq!((r.prefill, r.workers), (BackendKind::Cpu, 16));
        assert!(!r.verified_speculation);
    }
    #[test]
    fn measured_report_uses_peak_and_honors_cgroup() {
        let p:PlanRouter=r#"{"workers":8,"available_ram_bytes":30000000000,"cgroup_free":1024,"samples":[{"read_gb_s":10},{"read_gb_s":80}]}"#.parse().unwrap();
        assert_eq!(p.roof_gbps, Some(80.));
        assert_eq!(
            p.route(geometry(), 8, None).residency,
            Residency::Insufficient
        );
    }
    #[test]
    fn legacy_split_and_flat_pack_costs() {
        let plan:PlanRouter=r#"{"schema":2,"core_team":6,"gpu_cpu_split_pct":25,"expected_reuse":3,"saved_ms_per_run":2.0,"pack_ms":4.0}"#.parse().unwrap();
        assert_eq!(plan.route(geometry(), 8, None).gpu_split_pct, 25);
        assert_eq!(plan.profile.forecast.unwrap().expected_reuse, 3);
        for schema in [2, 3] {
            let bad=json!({"schema":schema,"core_team":4,"forecast":{"expected_reuse":1,"saved_ms_per_run":1,"pack_ms":-1}}).to_string();
            assert!(bad.parse::<PlanProfile>().is_err());
            assert!(bad.parse::<PlanRouter>().is_err());
        }
    }
    #[test]
    fn limits() {
        let p = machine(12, 135, "hexagon", 5 << 30);
        let mut g = geometry();
        g.context_len = 32;
        let r = p.route(g, 6, Some(128));
        assert_eq!(
            (r.prefill, r.workers, r.residency),
            (BackendKind::Cpu, 6, Residency::Insufficient)
        );
        assert!(r#"{"schema":3,"core_team":0}"#.parse::<PlanRouter>().is_err());
        assert!(r#"{"workers":7}"#.parse::<PlanRouter>().is_ok());
    }
}
