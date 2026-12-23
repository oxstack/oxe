//! Pure admission and cost model. No discovery or synchronous network probes.
//! Speeds are measured full-model tokens/s. RAM is available after weights,
//! scratch and OS reserves. Identity includes model, arithmetic and KV layout.
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct Helper {
    pub id: String,
    pub identity: String,
    pub online: bool,
    pub idle: bool,
    pub prefill_tps: f64,
    pub mbps: f64,
    /// Fractional milliseconds on the wire, including sub-ms LAN measurements.
    pub rtt_ms: f64,
    pub free_bytes: u64,
    /// Observed p95/mean latency ratio, at least one.
    pub p95_factor: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PrefillPlanController {
    pub prompt_tokens: usize,
    pub local_prefix_hit_tokens: usize,
    pub local_tps: f64,
    pub free_bytes: u64,
    pub identity: String,
    pub layers: usize,
    pub kv_bytes_per_token: u64,
    pub activation_bytes_per_token: u64,
    pub recurrent_bytes: u64,
    pub helpers: Vec<Helper>,
}

#[derive(Debug, Clone, Copy, Serialize, PartialEq, Eq)]
pub enum Plan {
    Local,
    RemoteDisaggregated,
    DiagonalStreamingPipeline {
        split_layer: usize,
        chunk_tokens: usize,
    },
}

#[derive(Debug, Serialize)]
pub struct Estimate {
    pub helper: String,
    pub plan: Plan,
    pub owner_compute_ms: f64,
    pub helper_compute_ms: f64,
    pub activation_ms: f64,
    pub pipeline_ms: f64,
    pub exposed_kv_ms: f64,
    pub recurrent_ms: f64,
    pub setup_ms: f64,
    pub p95_factor: f64,
    pub p95_ttft_ms: f64,
}

#[derive(Debug, Serialize)]
pub struct Decision {
    pub plan: Plan,
    pub helper: Option<String>,
    pub local_expected_ms: Option<f64>,
    pub best_remote: Option<Estimate>,
    pub best_diagonal: Option<Estimate>,
}

fn positive(x: f64) -> bool {
    x.is_finite() && x > 0.
}
fn wins(p95: f64, local: f64) -> bool {
    p95 < 0.85 * local
}

impl PrefillPlanController {
    pub fn decide(&self) -> Decision {
        self.decide_with_prefix("", 0)
    }

    /// Only a matching full-model helper can reuse the owner's committed
    /// prefix. Keep memory admission at full context even for a tiny delta.
    pub fn decide_with_prefix(&self, peer: &str, retained: usize) -> Decision {
        let n = self.prompt_tokens;
        let warm = !peer.is_empty()
            && retained > 0
            && retained <= self.local_prefix_hit_tokens
            && retained < n
            && self.recurrent_bytes == 0;
        let cold = n.saturating_sub(self.local_prefix_hit_tokens);
        let local = cold as f64 * 1000. / self.local_tps;
        let mut decision = Decision {
            plan: Plan::Local,
            helper: None,
            local_expected_ms: (positive(self.local_tps) && local.is_finite()).then_some(local),
            best_remote: None,
            best_diagonal: None,
        };
        if cold == 0
            || (!warm && (cold < 1024 || cold <= n / 10))
            || decision.local_expected_ms.is_none()
            || self.identity.is_empty()
            || !(1..=1024).contains(&self.layers)
            || self.activation_bytes_per_token == 0
            || (self.recurrent_bytes == 0 && self.kv_bytes_per_token == 0)
        {
            return decision;
        }
        for h in &self.helpers {
            if !h.idle
                || !h.online
                || h.id.is_empty()
                || h.identity != self.identity
                || !positive(h.mbps)
                || !positive(h.prefill_tps)
                || !h.rtt_ms.is_finite()
                || h.rtt_ms < 0.
                || !h.p95_factor.is_finite()
                || h.p95_factor < 1.
            {
                continue;
            }
            for split in 0..self.layers {
                for chunk in [64, 128, 256] {
                    if split == 0 && chunk != 128 {
                        continue;
                    }
                    let hit = warm && h.id == peer && split == 0;
                    if !hit && (cold < 1024 || cold <= n / 10) {
                        continue;
                    }
                    let rows = if hit { n - retained } else { n };
                    let Some(candidate) = self.estimate(h, split, chunk, rows) else {
                        continue;
                    };
                    let best = if split == 0 {
                        &mut decision.best_remote
                    } else {
                        &mut decision.best_diagonal
                    };
                    if best.as_ref().is_none_or(|old| {
                        (candidate.p95_ttft_ms, &candidate.helper) < (old.p95_ttft_ms, &old.helper)
                    }) {
                        *best = Some(candidate);
                    }
                }
            }
        }
        if let Some(best) = [&decision.best_remote, &decision.best_diagonal]
            .into_iter()
            .flatten()
            .min_by(|a, b| a.p95_ttft_ms.total_cmp(&b.p95_ttft_ms))
            .filter(|b| wins(b.p95_ttft_ms, local))
        {
            decision.plan = best.plan;
            decision.helper = Some(best.helper.clone());
        }
        decision
    }

    fn estimate(&self, h: &Helper, split: usize, chunk: usize, rows: usize) -> Option<Estimate> {
        let n = self.prompt_tokens as u64;
        let kv_state = n.checked_mul(self.kv_bytes_per_token)?;
        let state = kv_state.checked_add(self.recurrent_bytes)?;
        let staging = (chunk as u64)
            .checked_mul(self.kv_bytes_per_token)?
            .checked_mul(2)?;
        let wire_row = if split == 0 {
            4
        } else {
            self.activation_bytes_per_token
        };
        let scratch = staging.checked_add(wire_row.checked_mul(chunk as u64)?.checked_mul(2)?)?;
        let suffix = self.layers - split;
        if state.checked_add(scratch)? > self.free_bytes
            || (kv_state as u128 * suffix as u128).div_ceil(self.layers as u128)
                + self.recurrent_bytes as u128
                + scratch as u128
                > h.free_bytes as u128
        {
            return None;
        }
        let f = suffix as f64 / self.layers as f64;
        let c = chunk as f64;
        let count = rows.div_ceil(chunk) as f64;
        let ms_byte = 0.008 / h.mbps;
        // Conservative complete final chunk. Each round overlaps local work
        // with the preceding activation transfer + helper compute. Return
        // traffic is full duplex and can backpressure subsequent rounds.
        let owner = c * (1. - f) * 1000. / self.local_tps;
        let remote = c * f * 1000. / h.prefill_tps;
        let activation = c * wire_row as f64 * ms_byte + h.rtt_ms;
        let kv = c * f * self.kv_bytes_per_token as f64 * ms_byte;
        let step = owner.max(remote + activation);
        let pipeline_ms = owner + remote + activation + (count - 1.) * step;
        let exposed_kv_ms = kv + (count - 1.) * (kv - step).max(0.);
        // Charge the full constant snapshot once, including for uneven hybrids.
        let recurrent_ms = self.recurrent_bytes as f64 * ms_byte;
        let setup_ms = 3. * h.rtt_ms;
        let p95_ttft_ms = (setup_ms + pipeline_ms + exposed_kv_ms + recurrent_ms) * h.p95_factor;
        positive(p95_ttft_ms).then(|| Estimate {
            helper: h.id.clone(),
            plan: if split == 0 {
                Plan::RemoteDisaggregated
            } else {
                Plan::DiagonalStreamingPipeline {
                    split_layer: split,
                    chunk_tokens: chunk,
                }
            },
            owner_compute_ms: owner * count,
            helper_compute_ms: remote * count,
            activation_ms: activation * count,
            pipeline_ms,
            exposed_kv_ms,
            recurrent_ms,
            setup_ms,
            p95_factor: h.p95_factor,
            p95_ttft_ms,
        })
    }
}

impl Decision {
    /// Savings against the cold remainder on the owner, using the admitted p95 estimate.
    pub fn predicted_ttft_saving_ms(&self) -> Option<f64> {
        let selected = match self.plan {
            Plan::Local => return None,
            Plan::RemoteDisaggregated => self.best_remote.as_ref()?,
            Plan::DiagonalStreamingPipeline { .. } => self.best_diagonal.as_ref()?,
        };
        Some(self.local_expected_ms? - selected.p95_ttft_ms)
    }

    /// Resolve the selected peer only after admission. The transport still
    /// independently validates the model, strict backend and context.
    pub fn handoff(&self, codec: crate::wire::KvCodec) -> Option<(&str, crate::real::Handoff)> {
        let (mid, chunk) = match self.plan {
            Plan::Local => return None,
            Plan::RemoteDisaggregated => (0, 128),
            Plan::DiagonalStreamingPipeline {
                split_layer,
                chunk_tokens,
            } => (split_layer, chunk_tokens),
        };
        Some((
            self.helper.as_deref()?,
            crate::real::Handoff {
                serial: false,
                streaming_kv: true,
                mid,
                chunk,
                link: Default::default(),
                codec,
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn sample() -> PrefillPlanController {
        PrefillPlanController {
            prompt_tokens: 8192,
            local_prefix_hit_tokens: 0,
            local_tps: 100.,
            free_bytes: 1 << 30,
            identity: "strict".into(),
            layers: 28,
            kv_bytes_per_token: 28672,
            activation_bytes_per_token: 8192,
            recurrent_bytes: 0,
            helpers: vec![Helper {
                id: "b".into(),
                identity: "strict".into(),
                idle: true,
                online: true,
                prefill_tps: 500.,
                free_bytes: 1 << 30,
                mbps: 150.,
                rtt_ms: 1.,
                p95_factor: 1.1,
            }],
        }
    }
    #[test]
    fn delta_cost_and_full_residency() {
        let mut p = sample();
        let cold = p.decide().best_remote.unwrap().p95_ttft_ms;
        p.local_prefix_hit_tokens = 7936;
        let warm = p.decide_with_prefix("b", 7936).best_remote.unwrap();
        assert!(warm.p95_ttft_ms * 4.0 < cold);
        assert!(p.decide_with_prefix("other", 7936).best_remote.is_none());
        p.helpers[0].free_bytes = 32 << 20;
        assert!(p.decide_with_prefix("b", 7936).best_remote.is_none());
    }
    #[test]
    fn fractional_rtt_cost() {
        let mut plan = sample();
        for us in [400, 600] {
            plan.helpers[0].rtt_ms = std::time::Duration::from_micros(us).as_secs_f64() * 1000.;
            let h: Helper =
                serde_json::from_value(serde_json::to_value(&plan.helpers[0]).unwrap()).unwrap();
            let cost = plan.estimate(&h, 14, 128, plan.prompt_tokens).unwrap();
            assert!((cost.setup_ms - 3. * us as f64 / 1000.).abs() < 1e-10);
        }
    }
    #[test]
    fn local_first() {
        for (n, hit) in [
            (512, 0),
            (1023, 0),
            (32768, 30000),
            (20000, 18000),
            (8192, 8193),
        ] {
            let d = PrefillPlanController {
                prompt_tokens: n,
                local_prefix_hit_tokens: hit,
                ..sample()
            }
            .decide();
            assert_eq!(d.plan, Plan::Local);
            assert!(d.best_remote.is_none());
        }
        assert!(PrefillPlanController {
            prompt_tokens: 20000,
            local_prefix_hit_tokens: 17999,
            ..sample()
        }
        .decide()
        .best_remote
        .is_some());
        assert!(PrefillPlanController {
            prompt_tokens: 1024,
            ..sample()
        }
        .decide()
        .best_remote
        .is_some());
        for fault in 0..11 {
            let mut c = sample();
            let h = &mut c.helpers[0];
            match fault {
                0 => h.online = false,
                1 => h.idle = false,
                2 => h.identity = "fast".into(),
                3 => h.mbps = 0.,
                4 => h.prefill_tps = f64::NAN,
                5 => h.free_bytes = 0,
                6 => c.free_bytes = 0,
                7 => c.kv_bytes_per_token = u64::MAX,
                8 => c.helpers.clear(),
                9 => h.p95_factor = 5.,
                _ => c.local_tps = 0.,
            }
            assert_eq!(c.decide().plan, Plan::Local, "fault {fault}");
        }
    }
    #[test]
    fn race_and_margin() {
        assert!(!wins(85., 100.));
        assert!(wins(84.999, 100.));
        let mut c = sample();
        let a = c.decide();
        assert_eq!(a.plan, Plan::RemoteDisaggregated);
        assert_eq!(a.handoff(crate::wire::KvCodec::Raw).unwrap().1.mid, 0);
        let mut h = c.helpers[0].clone();
        h.id = "a".into();
        c.helpers.push(h);
        assert_eq!(c.decide().helper.as_deref(), Some("a"));
        for mbps in [300., 1000.] {
            c.helpers[0].mbps = mbps;
            let b = c.decide();
            assert!(
                matches!(b.plan, Plan::DiagonalStreamingPipeline { .. }),
                "{b:?}"
            );
            assert_eq!(b.helper.as_deref(), Some("b"));
        }
    }
    #[test]
    fn constant_hybrid_tail() {
        let mut c = sample();
        c.recurrent_bytes = 15_000_000;
        for n in [2048, 8192] {
            c.prompt_tokens = n;
            assert_eq!(c.decide().best_remote.unwrap().recurrent_ms, 800.);
        }
        c.helpers[0].free_bytes = 14_999_999;
        assert_eq!(c.decide().plan, Plan::Local);
        c.helpers[0].free_bytes = 1 << 30;
        c.recurrent_bytes = 900_000_000;
        assert_eq!(c.decide().plan, Plan::Local);
    }
}
