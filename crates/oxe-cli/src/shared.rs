use super::*;
use crate::fleet::{Greedy, Peer, Split};
use oxe_mesh::planner::{Helper, PrefillPlanController};

pub(super) struct Policy {
    auto: bool,
    state: Mutex<State>,
}
#[derive(Default)]
struct State {
    active: BTreeMap<String, Value>,
    last: Value,
}
impl Policy {
    pub fn new(auto: bool) -> Self {
        Self {
            auto,
            state: Mutex::default(),
        }
    }
    pub fn status(&self, nodes: &[Report]) -> Value {
        let state = self.state.lock().unwrap();
        let mut active = state
            .active
            .iter()
            .filter(|(name, _)| {
                !nodes
                    .iter()
                    .any(|n| n.name.as_str() == name.as_str() && n.mesh_decoding)
            })
            .map(|(_, info)| info);
        let count = active.clone().count();
        let selected = active
            .next()
            .or_else(|| state.active.values().next())
            .unwrap_or(&state.last);
        let enabled = self.auto
            && nodes.iter().any(|a| {
                a.healthy
                    && a.mesh_gguf.as_ref().is_some_and(|c| {
                        nodes.iter().any(|b| {
                            b.healthy
                                && a.name != b.name
                                && b.mesh_gguf
                                    .as_ref()
                                    .is_some_and(|d| d.identity == c.identity && d.model == c.model)
                        })
                    })
            });
        json!({"policy":if self.auto{"auto"}else{"off"},"enabled":enabled||!state.active.is_empty(),"active_transfers":count,"helper_node":selected["helper_node"],"decode_node":selected["decode_node"],"predicted_ttft_saving_ms":selected["predicted_ttft_saving_ms"],"last_decision":selected["decision"]})
    }
}
struct Transfer<'a>(&'a Policy, String);
impl Drop for Transfer<'_> {
    fn drop(&mut self) {
        let mut state = self.0.state.lock().unwrap();
        if let Some(mut info) = state.active.remove(&self.1) {
            info["decision"] = json!("fallback");
            state.last = info;
        }
    }
}

async fn post(node: &Node, path: &str, body: Bytes, deadline: u64) -> Option<Value> {
    timeout(Duration::from_secs(deadline), async {
        let req = Request::post(path)
            .header(header::CONTENT_TYPE, "application/json")
            .body(Full::new(body))
            .ok()?;
        let (r, _driver) = send(node, req).await.ok()?;
        if !r.status().is_success() {
            return None;
        }
        let b = Limited::new(r.into_body(), 256 * 1024)
            .collect()
            .await
            .ok()?
            .to_bytes();
        serde_json::from_slice(&b).ok()
    })
    .await
    .ok()
    .flatten()
}

impl Router {
    pub(super) async fn measure(&self, node: &Node, r: &mut Report) {
        if !self.shared.auto || !r.healthy || r.mesh_gguf.is_none() {
            return;
        }
        if let Some((_, mbps)) = node
            .link_sample
            .lock()
            .unwrap()
            .filter(|(at, _)| at.elapsed() < Duration::from_secs(30))
        {
            r.link_mbps = Some(mbps);
            return;
        }
        if let Some((Value::String(payload), us)) = get(node, "/_local/mesh/probe").await {
            if payload.len() == 65536 && us > 0 {
                let mbps = 8. * payload.len() as f64 / us as f64;
                r.link_mbps = Some(mbps);
                *node.link_sample.lock().unwrap() = Some((Instant::now(), mbps));
            }
        }
    }
    pub(super) async fn greedy(
        &self,
        node: &Arc<Node>,
        m: &str,
        body: &Bytes,
    ) -> Option<Response<Body>> {
        if body.len() > 120 * 1024 {
            return None;
        }
        let reports = self.snapshot();
        let owner = reports.iter().find(|r| {
            r.name == node.name
                && r.healthy
                && r.in_flight == 1
                && r.active_streams == 0
                && r.queued_requests == 0
        })?;
        let c = owner.mesh_gguf.as_ref()?;
        let req: Greedy = serde_json::from_slice(body).ok()?;
        if !req.valid(c) {
            return None;
        }
        let mut info =
            json!({"decision":"local","decode_node":node.name,"predicted_ttft_saving_ms":0});
        let helpers = reports
            .iter()
            .filter_map(|r| {
                let h = r.mesh_gguf.as_ref()?;
                if !self.shared.auto
                    || r.name == node.name
                    || h.driver == c.driver
                    || h.model != m
                    || h.context < req.prompt.len()
                    || h.layers != c.layers
                    || h.kv_bytes_per_token != c.kv_bytes_per_token
                    || h.activation_bytes_per_token != c.activation_bytes_per_token
                    || !r.hosts(m)
                {
                    return None;
                }
                Some(Helper {
                    id: r.name.clone(),
                    identity: h.identity.clone(),
                    online: r.healthy,
                    idle: r.in_flight == 0 && r.active_streams == 0 && r.queued_requests == 0,
                    prefill_tps: h.prefill_tps,
                    mbps: r.link_mbps?.min(owner.link_mbps?),
                    rtt_ms: r.rtt_ms? + owner.rtt_ms?,
                    free_bytes: r.available_memory_bytes?,
                    p95_factor: h.p95_factor.max(c.p95_factor),
                })
            })
            .collect();
        let decision = PrefillPlanController {
            prompt_tokens: req.prompt.len(),
            local_prefix_hit_tokens: 0,
            local_tps: c.prefill_tps,
            free_bytes: owner.available_memory_bytes.unwrap_or_default(),
            identity: c.identity.clone(),
            layers: c.layers,
            kv_bytes_per_token: c.kv_bytes_per_token,
            activation_bytes_per_token: c.activation_bytes_per_token,
            recurrent_bytes: 0,
            helpers,
        }
        .decide();
        let mut transfer = None;
        let mut reservation = None;
        let mut peer = None;
        if let Some((id, handoff)) = decision.handoff(oxe_mesh::wire::KvCodec::Raw) {
            let (mid, chunk) = (handoff.mid, handoff.chunk);
            let saving = decision.predicted_ttft_saving_ms()?;
            let local = decision.local_expected_ms?;
            let helper = {
                let fleet = self.fleet.lock().unwrap();
                fleet
                    .get(id)
                    .filter(|e| {
                        e.hosts(m)
                            && e.pending() == 0
                            && e.report
                                .mesh_gguf
                                .as_ref()
                                .is_some_and(|h| h.identity == c.identity)
                    })
                    .map(|e| {
                        e.node.pending.fetch_add(1, Ordering::Relaxed);
                        Pending(e.node.clone())
                    })
            };
            if let Some(helper) = helper {
                let split = Split {
                    identity: c.identity.clone(),
                    driver: c.driver.clone(),
                    mid,
                    chunk,
                    tokens: req.prompt.len(),
                };
                info = json!({"decision":"preparing","decode_node":node.name,"helper_node":id,"predicted_ttft_saving_ms":saving});
                self.shared
                    .state
                    .lock()
                    .unwrap()
                    .active
                    .insert(node.name.clone(), info.clone());
                transfer = Some(Transfer(&self.shared, node.name.clone()));
                let reply = post(
                    &helper.0,
                    "/_local/mesh/help",
                    serde_json::to_vec(&split).ok()?.into(),
                    3,
                )
                .await;
                peer = reply.and_then(|v| {
                    Some(Peer {
                        addr: serde_json::from_value(v["addr"].clone()).ok()?,
                        id: v["id"]
                            .as_str()?
                            .parse::<iroh::EndpointId>()
                            .ok()?
                            .to_string(),
                        mid,
                        chunk,
                        budget_ms: local.ceil() as u64,
                    })
                });
                if peer.is_some() {
                    reservation = Some(helper);
                    info["decision"] = json!("streaming");
                    self.shared
                        .state
                        .lock()
                        .unwrap()
                        .active
                        .insert(node.name.clone(), info.clone());
                } else {
                    *helper.0.link_sample.lock().unwrap() = None;
                    info["decision"] = json!("fallback");
                    drop(transfer.take());
                }
            }
        }
        let run = |p: Option<&Peer>| {
            post(
                node,
                "/_local/mesh/decode",
                serde_json::to_vec(&(&req, p)).unwrap().into(),
                600,
            )
        };
        let mut result = run(peer.as_ref()).await;
        if peer.is_some() && result.is_none() {
            result = run(None).await;
        }
        drop(reservation);
        drop(transfer);
        let result = result?;
        if peer.is_some() {
            info["decision"] = json!(if result["shared"] == true {
                "shared"
            } else {
                "fallback"
            });
        }
        self.shared.state.lock().unwrap().last = info;
        Some(reply(StatusCode::OK, result.get("response")?.clone()))
    }
}
