//! Only private, authenticated loopback children are eligible. Never send a
//! request through the public listener, mesh or a configured upstream URL.
use super::*;
use image_flow::images::{
    magic::{Expansion, Provider},
    Job, Manifest,
};

const GENERATE: &str = r#"Expand the user's image brief into concise visual details. Keep exact lettering and language. Return only JSON in this order: {"high_level_description":"...","compositional_deconstruction":{"background":"...","elements":[{"type":"obj","desc":"..."},{"type":"text","text":"exact lettering","desc":"..."}]}}. Use only relevant elements."#;
const EDIT: &str = r#"Rewrite the user's edit instruction precisely without inventing changes. Return only JSON in this order: {"instruction_caption":{"high_level_instruction":"...","content_change_instructions":[{"type":"text_replace","desc":"Replace the source text with the target text"}],"content_that_stay_the_same":[],"style_change_instructions":[],"style_that_stay_the_same":[]}}. Each list contains only type and desc string pairs in this order. Use empty lists where appropriate. Preserve all quoted strings, source before target. Use the correct operation for each edit, never object_add for a replacement."#;

struct Local<'a>(&'a Arc<Host>, bool);

pub(super) fn ready(host: &Host) -> bool {
    host.public.iter().any(|route| {
        let m = &host.cfg.models[&route.child];
        !m.image() && m.audio_kind().is_none() && route.mode == "strict" && m.advertised
    })
}
impl Provider for Local<'_> {
    async fn expand(&self, job: &Job) -> Expansion {
        let result = tokio::time::timeout(Duration::from_secs(90), self.complete(job)).await;
        match result {
            Ok(Some((provider, text))) => Expansion {
                provider,
                output: Ok(text),
            },
            Ok(None) => Expansion {
                provider: "none",
                output: Err("unavailable"),
            },
            Err(_) => Expansion {
                provider: "local",
                output: Err("timeout"),
            },
        }
    }
}
impl Local<'_> {
    async fn complete(&self, job: &Job) -> Option<(&'static str, String)> {
        let host = self.0;
        let mut candidates: Vec<_> = host
            .public
            .iter()
            .filter(|route| {
                let m = &host.cfg.models[&route.child];
                !m.image() && m.audio_kind().is_none() && route.mode == "strict" && m.advertised
            })
            .collect();
        candidates.sort_by_key(|r| !r.vision);
        for route in candidates {
            let id = &route.child;
            let Ok(active) = host.acquire(id).await else {
                continue;
            };
            let endpoint = &host.endpoints[id];
            let vision = route.vision
                && Host::child_get(endpoint, "/props", 256 << 10, None)
                    .await
                    .and_then(|b| serde_json::from_slice::<Value>(&b).ok())
                    .is_some_and(|p| p["modalities"]["vision"] == true);
            let (width, height) = job.dimensions();
            let system = if job.is_edit() { EDIT } else { GENERATE };
            let repair = if self.1 {
                " Previous response failed validation. Return one complete valid JSON object only. Copy each quoted literal verbatim in a text element for generation, or use a text_replace change with both source and target for replacement. Preserve layout and exact bbox coordinates."
            } else {
                ""
            };
            let mut content = json!(job.instruction());
            if vision && job.is_edit() {
                let mut parts = vec![];
                for url in tokio::task::block_in_place(|| job.thumbnails()).ok()? {
                    parts.push(json!({"type":"image_url","image_url":{"url":url}}))
                }
                parts.push(json!({"type":"text","text":job.instruction()}));
                content = Value::Array(parts);
            }
            let request = json!({
                "model":route.alias, "stream":false, "seed":job.magic_seed() as i64,
                "temperature":0.3, "max_tokens":host.cfg.models[id].max_output.clamp(1,1536),
                "chat_template_kwargs":{"enable_thinking":false},
                "messages":[
                    {"role":"system","content":format!("{system} Canvas {width}x{height}.{repair}")},
                    {"role":"user","content":content}
                ]
            });
            host.prefix.lock().unwrap().take();
            let response = Host::child_request(
                endpoint,
                "/v1/chat/completions",
                128 << 10,
                None,
                Some(request.to_string().into_bytes()),
            )
            .await;
            if response.is_some() {
                host.sleeping.lock().unwrap().take();
            }
            drop(active);
            if let Some(reply) = response.and_then(|b| serde_json::from_slice::<Value>(&b).ok()) {
                if let Some(text) = reply["choices"][0]["message"]["content"].as_str() {
                    return Some((
                        if vision { "local_vision" } else { "local_text" },
                        text.to_owned(),
                    ));
                }
            }
        }
        None
    }
}

pub(super) async fn prepare(
    host: &Arc<Host>,
    id: &str,
    job: &mut Job,
    preview: bool,
) -> Result<Option<Value>, String> {
    let manifest = tokio::task::block_in_place(|| Manifest::open(&host.cfg.models[id].model))?;
    let mode = host.routes[&job.model].1;
    job.validate(&manifest, mode)?;
    let start = Instant::now();
    // The provider future owns the entire chat lease, including on timeout.
    let mut retried = false;
    let expanded = if job.needs_provider(&manifest) {
        // Reject oversized user input before acquiring a chat lease, even if
        // expansion might shorten it. Resolve checks the final caption as well.
        tokio::task::block_in_place(|| job.check_budget(&manifest))?;
        let first = Local(host, false).expand(job).await;
        if tokio::task::block_in_place(|| job.needs_repair(&manifest, &first)) {
            retried = true;
            Some(Local(host, true).expand(job).await)
        } else {
            Some(first)
        }
    } else {
        None
    };
    tokio::task::block_in_place(|| job.resolve(&manifest, expanded, start, retried))?;
    Ok(preview.then(|| {
        let mut result = job.preview();
        job.settings(&mut result, &manifest, mode);
        result
    }))
}
