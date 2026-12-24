//! Local expansion is completed before image admission. Only the effective
//! prompt and a content-free report cross the worker boundary.
use super::*;
use std::time::Instant;
#[derive(Default, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    #[default]
    Off,
    Auto,
    On,
}

#[derive(Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Report {
    status: String,
    provider: String,
    verified: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    reason: Option<String>,
    ms: f64,
}

pub struct Expansion {
    pub provider: &'static str,
    pub output: std::result::Result<String, &'static str>,
}
pub trait Provider {
    fn expand(&self, job: &Job) -> impl std::future::Future<Output = Expansion> + Send;
}
impl Job {
    pub fn wants_magic(&self) -> bool {
        self.magic_prompt != Mode::Off || self.caption.is_some()
    }
    pub fn is_edit(&self) -> bool {
        !self.refs.is_empty()
    }
    pub fn magic_seed(&self) -> u64 {
        self.magic_seed
    }
    pub fn instruction(&self) -> &str {
        &self.prompt
    }
    pub fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }
    pub fn thumbnails(&self) -> Result<Vec<String>> {
        self.refs
            .iter()
            .map(|r| {
                let mut img = reader(&r.bytes)?
                    .decode()
                    .map_err(|_| "invalid reference")?;
                if img.width().max(img.height()) > 1024 {
                    img = img.thumbnail(1024, 1024)
                }
                let mut buf = Cursor::new(vec![]);
                img.write_to(&mut buf, image::ImageFormat::Png)
                    .map_err(|_| "thumbnail encoding failed")?;
                Ok(format!(
                    "data:image/png;base64,{}",
                    STANDARD.encode(buf.into_inner())
                ))
            })
            .collect()
    }
    /// No provider on a standalone worker. A supplied caption still works.
    pub fn local_only(&mut self, manifest: &Manifest) -> Result<()> {
        self.finish_magic(manifest, None, Instant::now())
    }
    pub fn needs_provider(&self, manifest: &Manifest) -> bool {
        self.magic_prompt != Mode::Off && self.caption.is_none() && supported(manifest)
    }

    /// Resolve once. Both the standalone worker and supervisor use this path.
    pub fn finish_magic(
        &mut self,
        manifest: &Manifest,
        output: Option<Expansion>,
        start: Instant,
    ) -> Result<()> {
        if !self.wants_magic() {
            return Ok(());
        }
        let edit = self.is_edit();
        let explicit = self.caption.is_some();
        let Expansion { provider, output } = match self.caption.take() {
            Some(s) => Expansion {
                provider: "caption",
                output: Ok(s),
            },
            None => output.unwrap_or(Expansion {
                provider: "none",
                output: Err("unavailable"),
            }),
        };
        let checked = if !supported(manifest) {
            Err(("unsupported", "caption requires Ideogram 4.6".to_owned()))
        } else {
            output
                .map_err(|reason| (reason, reason.to_owned()))
                .and_then(|s| {
                    let verified =
                        caption::verify(&s, edit, !explicit).map_err(|e| ("invalid_caption", e))?;
                    if let Manifest::Ideogram { text_encoder, .. } = manifest {
                        qwen3_te::check_framed_token_budget(
                            text_encoder,
                            &verified.canonical,
                            edit,
                        )
                        .map_err(|e| ("token_budget", e))?;
                    }
                    Ok(verified.canonical)
                })
        };
        let (status, reason) = match checked {
            Ok(prompt) => {
                self.prompt = prompt;
                (if explicit { "supplied" } else { "expanded" }, None)
            }
            Err((reason, detail)) => {
                if explicit {
                    self.prompt = self.fallback_prompt.take().ok_or(detail)?;
                }
                ("fallback", Some(reason.into()))
            }
        };
        self.magic_prompt = Mode::Off;
        self.report = Some(Report {
            status: status.into(),
            provider: provider.into(),
            verified: reason.is_none(),
            reason,
            ms: start.elapsed().as_secs_f64() * 1000.,
        });
        Ok(())
    }
    pub fn preview(&self) -> Value {
        let mut result =
            json!({"data":[{"revised_prompt":self.prompt}],"oxe":{"seed":self.seed,"timings":{}}});
        self.annotate(&mut result);
        result
    }
    pub(super) fn annotate(&self, result: &mut Value) {
        let meta = &mut result["oxe"];
        if let Some(report) = &self.report {
            meta["timings"]["magic_prompt_ms"] = json!(report.ms);
            meta["magic_prompt"] = json!(report);
            meta["magic_prompt"].as_object_mut().unwrap().remove("ms");
            if let Some(items) = result["data"].as_array_mut() {
                for item in items {
                    item["revised_prompt"] = json!(self.prompt)
                }
            }
        } else {
            meta["timings"]["magic_prompt_ms"] = json!(0);
            meta["magic_prompt"] = json!({"status":"off","provider":"none","verified":false});
        }
    }
    pub fn worker_report(&self) -> Option<String> {
        self.report
            .as_ref()
            .and_then(|r| serde_json::to_string(r).ok())
    }
    pub fn accept_report(&mut self, raw: &str) {
        if self.report.is_none() {
            self.report = serde_json::from_str(raw).ok()
        }
    }
    pub fn worker_body(&self) -> Vec<u8> {
        let mut request = json!({
            "model":self.model,"prompt":self.prompt,"magic_prompt":"off","oxe_mesh_cfg":self.oxe_mesh_cfg,
            "stream":self.stream,"partial_images":self.partial_images,"oxe_progress":self.oxe_progress,"seed":self.seed,"n":self.n,"steps":self.steps,"size":self.size
        });
        if self.is_edit() {
            request["snapback"] = json!(self.snapback);
            request["image"] = Value::Array(
                self.refs
                    .iter()
                    .map(|r| Value::String(STANDARD.encode(&r.bytes)))
                    .collect(),
            );
            if let Some(mask) = &self.mask {
                request["mask"] = Value::String(STANDARD.encode(mask))
            }
        }
        serde_json::to_vec(&request).expect("image request")
    }
}
fn supported(m: &Manifest) -> bool {
    #[cfg(debug_assertions)]
    if matches!(m, Manifest::Test) {
        return true;
    }
    matches!(m, Manifest::Ideogram { .. })
}

#[cfg(all(test, debug_assertions))]
mod tests {
    use super::*;
    const CAPTION: &str = r#"{"high_level_description":"東京","compositional_deconstruction":{"background":"sky","elements":[]}}"#;
    fn request(mut args: Value) -> Job {
        args["model"] = json!("art");
        args["size"] = json!("256x256");
        args["seed"] = json!(17);
        args["steps"] = json!(1);
        parse(
            "application/json",
            &serde_json::to_vec(&args).unwrap(),
            false,
        )
        .unwrap()
    }
    #[test]
    fn supplied_bypasses_provider_and_invalid_is_actionable() {
        let mut job = request(json!({"caption":CAPTION,"magic_prompt":"on"}));
        assert!(!job.needs_provider(&Manifest::Test));
        job.local_only(&Manifest::Test).unwrap();
        assert_eq!(job.instruction(), CAPTION);
        assert_eq!(job.preview()["oxe"]["magic_prompt"]["status"], "supplied");
        let mut bad = request(json!({"prompt":"sky","caption":"{}"}));
        assert!(bad
            .local_only(&Manifest::Test)
            .unwrap_err()
            .contains("high_level_description"));
        let mut fallback = request(json!({"fallback_prompt":"sunset","caption":"{}"}));
        fallback.local_only(&Manifest::Test).unwrap();
        assert_eq!(fallback.instruction(), "sunset");
    }
    #[test]
    fn edit_keeps_the_full_reference_and_limits_chat_thumbnails() {
        let src = image::RgbImage::new(2048, 1024);
        let mut bytes = Cursor::new(Vec::new());
        src.write_to(&mut bytes, image::ImageFormat::Png).unwrap();
        let body = json!({"model":"art","prompt":"sky","image":STANDARD.encode(bytes.get_ref()),"magic_prompt":"on"});
        let mut job = parse(
            "application/json",
            &serde_json::to_vec(&body).unwrap(),
            true,
        )
        .unwrap();
        let thumb = file(&job.thumbnails().unwrap()[0]).unwrap();
        assert_eq!(
            reader(&thumb).unwrap().into_dimensions().unwrap(),
            (1024, 512)
        );
        job.local_only(&Manifest::Test).unwrap();
        let worker = parse_prepared(&job.worker_body(), true).unwrap();
        assert_eq!(worker.refs[0].bytes, *bytes.get_ref());
        assert_eq!(worker.seed, job.seed);
        assert_eq!(worker.dimensions(), (2048, 1024));
    }
    #[test]
    fn prepared_request_is_terminal_and_replayable() {
        for output in [
            Ok(CAPTION),
            Ok("invalid"),
            Err("timeout"),
            Err("unavailable"),
        ] {
            let mut job =
                request(json!({"prompt":"sky","magic_prompt":"auto","magic_prompt_seed":31}));
            assert!(job.needs_provider(&Manifest::Test));
            assert_eq!(job.magic_seed(), 31);
            job.finish_magic(
                &Manifest::Test,
                Some(Expansion {
                    provider: "local_text",
                    output: output.map(str::to_owned),
                }),
                Instant::now(),
            )
            .unwrap();
            let mut worker = parse_prepared(&job.worker_body(), false).unwrap();
            assert!(!worker.wants_magic());
            let report = job.worker_report().unwrap();
            assert!(!report.contains("sky") && !report.contains("東京"));
            worker.accept_report(&report);
            let result = worker
                .run(&Manifest::Test, "strict", &Default::default())
                .unwrap();
            let valid = output == Ok(CAPTION);
            let prompt = if valid { CAPTION } else { "sky" };
            assert_eq!(result["data"][0]["revised_prompt"], prompt);
            assert_eq!(
                result["oxe"]["magic_prompt"]["status"],
                if valid { "expanded" } else { "fallback" }
            );
            assert_eq!(result["oxe"]["magic_prompt"]["verified"], valid);
            let replay = request(json!({"prompt":prompt,"magic_prompt":"off"}));
            assert!(!replay.needs_provider(&Manifest::Test));
            let replay = replay
                .run(&Manifest::Test, "strict", &Default::default())
                .unwrap();
            assert_eq!(
                first_png(&serde_json::to_vec(&result).unwrap()).unwrap(),
                first_png(&serde_json::to_vec(&replay).unwrap()).unwrap()
            );
        }
    }
}
