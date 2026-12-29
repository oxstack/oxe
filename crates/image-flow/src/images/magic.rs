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
    #[serde(default)]
    repaired: bool,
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

    pub fn needs_repair(&self, manifest: &Manifest, expansion: &Expansion) -> bool {
        self.needs_repair_with_budget(expansion, |prompt, edit| {
            check_prompt_budget(manifest, prompt, edit)
        })
    }
    fn needs_repair_with_budget(
        &self,
        expansion: &Expansion,
        budget: impl Fn(&str, bool) -> Result<()>,
    ) -> bool {
        let edit = self.is_edit();
        expansion.output.as_ref().is_ok_and(|s| {
            caption::checked(s, &self.prompt, edit, true)
                .and_then(|(prompt, _)| budget(&prompt, edit))
                .is_err()
        })
    }
    pub fn check_budget(&self, manifest: &Manifest) -> Result<()> {
        check_prompt_budget(manifest, &self.prompt, self.is_edit())
    }

    /// Resolve once. Both the standalone worker and supervisor use this path.
    pub fn finish_magic(
        &mut self,
        manifest: &Manifest,
        output: Option<Expansion>,
        start: Instant,
    ) -> Result<()> {
        self.resolve(manifest, output, start, false)
    }

    pub fn resolve(
        &mut self,
        manifest: &Manifest,
        output: Option<Expansion>,
        start: Instant,
        retried: bool,
    ) -> Result<()> {
        self.resolve_with_budget(manifest, output, start, retried, |prompt, edit| {
            check_prompt_budget(manifest, prompt, edit)
        })
    }

    fn resolve_with_budget(
        &mut self,
        manifest: &Manifest,
        output: Option<Expansion>,
        start: Instant,
        retried: bool,
        budget: impl Fn(&str, bool) -> Result<()>,
    ) -> Result<()> {
        if !self.wants_magic() {
            return budget(&self.prompt, self.is_edit());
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
                    caption::checked(&s, &self.prompt, edit, !explicit)
                        .map_err(|e| ("invalid_caption", e))
                })
                .and_then(|(prompt, fixed)| {
                    budget(&prompt, edit)
                        .map(|()| (prompt, fixed))
                        .map_err(|e| ("token_budget", e))
                })
        };
        let (status, reason, repaired) = match checked {
            Ok((prompt, fixed)) => {
                self.prompt = prompt;
                (
                    if explicit { "supplied" } else { "expanded" },
                    None,
                    fixed || retried,
                )
            }
            Err((reason, detail)) => {
                if self.magic_strict {
                    return Err(format!("magic_prompt_strict: {detail}"));
                }
                if explicit {
                    self.prompt = self.fallback_prompt.take().ok_or(detail)?;
                }
                ("fallback", Some(reason.into()), false)
            }
        };
        budget(&self.prompt, edit)?;
        self.magic_prompt = Mode::Off;
        self.report = Some(Report {
            status: status.into(),
            provider: provider.into(),
            verified: reason.is_none(),
            repaired,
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
    pub fn settings(&self, result: &mut Value, manifest: &Manifest, mode: &str) {
        let meta = &mut result["oxe"];
        let (w, h) = self.output.delivered;
        meta["output_format"] = json!(self.output_format);
        meta["mask_mode"] = json!(self.mask_mode);
        meta["effective"] = json!({"mode":mode,"steps":self.sample_steps(manifest,mode),
            "size":format!("{w}x{h}"),"seed":self.seed,"prompt_seed":self.magic_seed,"n":self.n,
            "snapback":self.snapback,"mask_mode":self.mask_mode,"magic_prompt_status":meta["magic_prompt_status"],
            "output_format":self.output_format,"timings":meta["timings"]});
        let mut ignored = vec![];
        if self.style.is_some() {
            ignored.push("style");
        }
        if self.quality.is_some()
            && (self.steps.is_some() || mode == "strict" || !supported(manifest))
        {
            ignored.push("quality");
        }
        if !ignored.is_empty() {
            meta["ignored_fields"] = json!(ignored);
        }
    }
    pub(super) fn annotate(&self, result: &mut Value) {
        let meta = &mut result["oxe"];
        meta["prompt_seed"] = json!(self.magic_seed);
        meta["magic_prompt_status"] = json!(match &self.report {
            None => "off",
            Some(r) if r.repaired => "repaired",
            Some(r) if r.verified => "applied",
            Some(r)
                if matches!(
                    r.reason.as_deref(),
                    Some("invalid_caption" | "token_budget")
                ) =>
            {
                "fallback_invalid"
            }
            _ => "fallback_unavailable",
        });
        if let Some(report) = &self.report {
            if report.verified {
                meta["effective_caption"] = json!(self.prompt);
            }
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
            "prompt_seed":self.magic_seed,"output_format":self.output_format,"quality":self.quality,"style":self.style,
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
                request["mask_mode"] = json!(self.mask_mode);
                request["mask"] = Value::String(STANDARD.encode(mask))
            }
        }
        serde_json::to_vec(&request).expect("image request")
    }
}
fn check_prompt_budget(manifest: &Manifest, prompt: &str, edit: bool) -> Result<()> {
    if let Manifest::Ideogram { text_encoder, .. } = manifest {
        qwen3_te::check_framed_token_budget(text_encoder, prompt, edit)?;
    }
    Ok(())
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
    fn caption_object_and_prompt_seed_survive_preparation() {
        let raw = format!(
            r#"{{"model":"art","caption":{CAPTION},"seed":42,"prompt_seed":7,"quality":"high","output_format":"jpeg"}}"#
        );
        let mut job = parse("application/json", raw.as_bytes(), false).unwrap();
        job.local_only(&Manifest::Test).unwrap();
        let mut worker = parse_prepared(&job.worker_body(), false).unwrap();
        worker.accept_report(&job.worker_report().unwrap());
        let result = worker.preview();
        assert_eq!(result["oxe"]["magic_prompt_status"], "applied");
        assert_eq!(result["oxe"]["effective_caption"], CAPTION);
        assert_eq!((worker.seed, worker.magic_seed()), (42, 7));
        assert_eq!(worker.output_format, "jpeg");
        assert_eq!(worker.quality.as_deref(), Some("high"));
        let dup = raw.replace(
            r#""background":"sky""#,
            r#""background":"sea","background":"sky""#,
        );
        let mut bad = parse("application/json", dup.as_bytes(), false).unwrap();
        assert!(bad
            .local_only(&Manifest::Test)
            .unwrap_err()
            .contains("duplicate"));
    }

    #[test]
    fn strict_fallback_and_repair_are_distinct() {
        let args = json!({"prompt":"sky","magic_prompt":"on","magic_prompt_strict":true});
        let mut strict = request(args.clone());
        assert!(strict
            .local_only(&Manifest::Test)
            .unwrap_err()
            .contains("unavailable"));
        let invalid = || Expansion {
            provider: "local_text",
            output: Ok("broken".into()),
        };
        let mut strict = request(args);
        assert!(strict.needs_repair(&Manifest::Test, &invalid()));
        assert!(strict
            .resolve(&Manifest::Test, Some(invalid()), Instant::now(), true)
            .is_err());
        for (output, retry, status) in [
            (None, false, "fallback_unavailable"),
            (Some(invalid()), true, "fallback_invalid"),
            (
                Some(Expansion {
                    provider: "local_text",
                    output: Ok(CAPTION.to_owned()),
                }),
                true,
                "repaired",
            ),
        ] {
            let mut job = request(json!({"prompt":"sky","magic_prompt":"on"}));
            job.resolve(&Manifest::Test, output, Instant::now(), retry)
                .unwrap();
            assert_eq!(job.preview()["oxe"]["magic_prompt_status"], status);
            assert!(!job.needs_provider(&Manifest::Test));
        }
    }

    #[test]
    fn oversized_expansion_triggers_repair_and_falls_back_unless_strict() {
        let cap_budget = |prompt: &str, _edit: bool| -> Result<()> {
            if prompt.len() > 64 {
                Err(format!(
                    "prompt exceeds Ideogram 4.6 limit ({} > 64)",
                    prompt.len()
                ))
            } else {
                Ok(())
            }
        };
        let oversized = || Expansion {
            provider: "local_text",
            output: Ok(CAPTION.to_owned()),
        };

        // Best-effort expansion: oversized valid JSON triggers repair and falls back to user brief.
        let mut best_effort = request(json!({"prompt":"sky","magic_prompt":"on"}));
        assert!(best_effort.needs_repair_with_budget(&oversized(), cap_budget));
        best_effort
            .resolve_with_budget(
                &Manifest::Test,
                Some(oversized()),
                Instant::now(),
                true,
                cap_budget,
            )
            .unwrap();
        assert_eq!(best_effort.instruction(), "sky");
        let preview = best_effort.preview();
        assert_eq!(preview["oxe"]["magic_prompt_status"], "fallback_invalid");
        assert_eq!(preview["oxe"]["magic_prompt"]["reason"], "token_budget");

        // Explicit oversized caption with fallback_prompt falls back when not strict.
        let mut explicit_fb = request(json!({"fallback_prompt":"sunset","caption":CAPTION}));
        explicit_fb
            .resolve_with_budget(&Manifest::Test, None, Instant::now(), false, cap_budget)
            .unwrap();
        assert_eq!(explicit_fb.instruction(), "sunset");
        assert_eq!(
            explicit_fb.preview()["oxe"]["magic_prompt_status"],
            "fallback_invalid"
        );

        // Strict mode still rejects oversized expansion with an actionable error.
        let mut strict =
            request(json!({"prompt":"sky","magic_prompt":"on","magic_prompt_strict":true}));
        let err = strict
            .resolve_with_budget(
                &Manifest::Test,
                Some(oversized()),
                Instant::now(),
                true,
                cap_budget,
            )
            .unwrap_err();
        assert!(err.contains("magic_prompt_strict") && err.contains("exceeds"));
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
