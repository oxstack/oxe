//! Local editor for installed routes. The file is the source of the draft,
//! including when a previous save is waiting for the engine to become idle.
use super::*;
use oxe_control::advertise::*;

fn describe(
    id: &str,
    m: &ModelConfig,
    caps: &HostCapabilities,
    installed: &Value,
) -> Result<AdvertisedModel, String> {
    use PrefillMode::*;
    let hw = profiles::Hardware::inspect(m, caps)?;
    let mut speculate = true;
    let fitq = if let Some(target) = &hw.fitq {
        let report =
            crate::admission_cmd::fitq_profile(&m.model, target, m.context_window, &m.arguments)?;
        speculate = report["speculative"] == true;
        Some(FitqDetails {
            format: target.format.clone(),
            active_bytes: report["model"]["active_bytes"]
                .as_u64()
                .ok_or("missing active bytes")?,
            disk_bytes: target.disk_bytes,
            residency_mode: report["residency_mode"]
                .as_str()
                .ok_or("missing residency mode")?
                .into(),
            default_precision: if target.format == "fitq2" && target.a8_block_size.is_some() {
                "a8_verified"
            } else {
                "a16"
            }
            .into(),
        })
    } else {
        None
    };
    let chat = !m.image() && m.audio_kind().is_none();
    let mut presets: Vec<_> = [8192, 16384, 32768, 65536]
        .into_iter()
        .filter(|&n| n >= m.max_output && n <= hw.trained)
        .collect();
    if fitq.is_some() {
        presets.extend([131072, 262144].into_iter().filter(|&n| n >= m.max_output));
    }
    if chat && !presets.contains(&m.context_window) {
        presets.push(m.context_window);
        presets.sort_unstable();
    }
    let mut prefill = vec![Auto];
    if hw.npu {
        prefill.extend([CpuOnly, StrictHmx]);
        if !hw.qwen4 || fitq.is_some() {
            prefill.push(StrictHybrid);
        }
        if hw.can_pack_w4a8() && caps.w4a8_moe_supported {
            prefill.push(W4a8Hmx);
            if caps.w8a8_supported {
                prefill.push(W4a8W8a8Hmx);
            }
        }
    }
    let mut kv = vec![KvMode::Default];
    if hw.quant && caps.kv_quant_supported {
        kv.extend([KvMode::Q8, KvMode::Q4]);
    }
    let paged = caps.nvme_kv_supported && hw.qwen4 && fitq.is_none();
    if paged {
        kv.push(KvMode::NvmePaged);
    }
    let mut placement = vec![CpuPlacement::Auto];
    if chat
        && fitq.as_ref().is_none_or(|f| f.format == "fitq2")
        && !m.arguments.iter().any(|a| a == "--oxe-cpus")
    {
        if cfg!(all(target_os = "linux", target_arch = "aarch64")) {
            placement.push(CpuPlacement::Quiet);
        }
        placement.push(CpuPlacement::AllCores);
    }
    let base = m.strict_profile.resolve(m.context_window, false);
    let mut variants = BTreeMap::new();
    let image = m.image();
    let turbo_allowed = !image
        || image_flow::images::Manifest::open(&m.model)
            .is_ok_and(|manifest| !manifest.is_declarative());
    if chat || image {
        for (mode, p, enabled, legacy) in [
            (
                "strict",
                &m.strict_profile,
                m.strict_profile.enabled.unwrap_or(true),
                None,
            ),
            (
                "fast",
                &m.fast_profile,
                m.resolved_fast_alias(id).is_some(),
                m.fast_alias.as_ref(),
            ),
            (
                "turbo",
                &m.turbo_profile,
                m.resolved_turbo_alias(id).is_some(),
                m.turbo_alias.as_ref(),
            ),
        ] {
            if (mode != "strict" && !speculate) || (mode == "turbo" && !turbo_allowed) {
                continue;
            }
            let alias = p.alias.as_ref().or(legacy).cloned().unwrap_or_else(|| {
                if mode == "strict" && !image {
                    id.to_owned()
                } else {
                    format!("{id}:{mode}")
                }
            });
            if alias.len() > 128 {
                continue;
            }
            let auto = mode != "strict" && hw.automatic(m, caps);
            let launch = if mode == "turbo" {
                p.resolve_turbo(m.context_window, auto, caps)
            } else {
                p.resolve(m.context_window, auto)
            };
            let row = installed.as_array().and_then(|rows| {
                rows.iter().find(|r| {
                    r["id"] == alias
                        && r["context_window"] == launch.context_window
                        && r["prefill"] == json!(launch.prefill)
                        && r["kv_mode"] == json!(launch.kv_mode)
                })
            });
            variants.insert(
                mode.into(),
                VariantState {
                    enabled: if image && mode == "fast" {
                        m.fast_mode
                    } else {
                        enabled
                    },
                    alias,
                    profile: p.clone(),
                    effective_prefill: launch.prefill,
                    effective_placement: launch.placement,
                    effective_kv_mode: launch.kv_mode,
                    context_window: launch.context_window,
                    reload_on_switch: launch != base,
                    prefill_dma_estimate_bytes: hw.dma(launch, m),
                    required_available_bytes: row
                        .and_then(|r| r["required_available_bytes"].as_u64()),
                    fit: row.and_then(|r| serde_json::from_value(r["fit"].clone()).ok()),
                },
            );
        }
    }
    Ok(AdvertisedModel {
        fitq,
        id: id.to_owned(),
        kind: if chat {
            "chat"
        } else if m.image() {
            "image"
        } else {
            "audio"
        }
        .into(),
        other_routes: if image {
            // The editor uses the Fast toggle for default quality. Keep the
            // independent alias in its route preview when Exact is selected.
            let mut routes = vec![id.to_owned()];
            if !m.fast_mode {
                routes.extend(m.resolved_fast_alias(id));
            }
            routes
        } else if chat {
            Vec::new()
        } else {
            m.routes(id).into_iter().map(|r| r.0).collect()
        },
        advertised: m.advertised,
        is_moe: hw.moe,
        base_context_window: m.context_window,
        context_presets: presets,
        prefill_choices: prefill,
        placement_choices: placement,
        kv_choices: kv,
        variants,
        long_ctx_1m: LongContext {
            supported: (paged && id.len() <= 125) || m.long_ctx_1m,
            enabled: m.long_ctx_1m,
        },
    })
}

fn snapshot(live: &LiveHost) -> Result<AdvertiseConfigResponse, String> {
    let host = live.current.blocking_read();
    let path = &host.cfg.path;
    // A direct model has no backing catalogue. Never expose or edit an
    // unrelated models.toml through a temporary listener.
    let (text, cfg) = if host.direct {
        (host.cfg.to_toml(), host.cfg.clone())
    } else {
        let text = match std::fs::read_to_string(path) {
            Ok(text) => text,
            Err(e) if e.kind() == ErrorKind::NotFound && host.cfg.models.is_empty() => {
                String::new()
            }
            Err(_) => return Err("cannot read catalogue".into()),
        };
        let cfg = Config::parse(path, &text).map_err(|_| "invalid models.toml")?;
        (text, cfg)
    };
    let caps = profiles::capabilities(&cfg);
    let installed = &host.catalog()["installed"];
    let mut models: Vec<_> = cfg
        .models
        .iter()
        .map(|(id, m)| describe(id, m, &caps, installed))
        .collect::<Result<_, _>>()?;
    models.sort_by_key(|m| m.kind != "chat");
    let selectable = |alias: &String| {
        models.iter().any(|m| {
            m.advertised
                && m.kind == "chat"
                && ["strict", "fast"].iter().any(|&mode| {
                    m.variants
                        .get(mode)
                        .is_some_and(|v| v.enabled && v.alias == *alias)
                })
        })
    };
    let recommended_client_model = cfg
        .recommended_model
        .filter(selectable)
        .or_else(|| host.recommended().filter(selectable));
    Ok(AdvertiseConfigResponse {
        needs_reload: live.pending_reload.load(Ordering::Acquire),
        revision: models_cmd::revision(text.as_bytes()),
        host_capabilities: caps,
        models,
        recommended_client_model,
    })
}

#[test]
fn legacy_turbo_default_falls_back_to_the_live_text_route() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("models.toml");
    let file = std::env::current_exe().unwrap();
    let text = format!(
        r#"
binary = {file:?}
recommended_model = "demo:turbo"
[models.demo]
model = {file:?}
arguments = ["--engine", "stub"]
context_window = 4096
max_output = 1024
turbo_mode = true
[models.demo.allocation_budget]
kv_bytes_per_position = 1024
scratch_bytes = 0
mtp_state_bytes = 0
margin_bytes = 1
"#
    );
    std::fs::write(&path, &text).unwrap();
    let host = Host::new(Config::parse(&path, &text).unwrap()).unwrap();
    let expected = host.recommended();
    assert_eq!(expected.as_deref(), Some("demo"));
    let live = LiveHost::new(Arc::new(host));
    assert_eq!(snapshot(&live).unwrap().recommended_client_model, expected);
}

#[test]
fn image_defaults_round_trip_without_text_profiles() {
    let dir = tempfile::tempdir().unwrap();
    let manifest = dir.path().join("image.json");
    let weights = dir.path().join("weights");
    std::fs::write(&weights, b"stub").unwrap();
    let raw = json!({"architecture":"flux2-klein","transformer":weights,"text_encoder":weights,"vae":weights});
    std::fs::write(&manifest, raw.to_string()).unwrap();
    let mut cfg = Config::empty(dir.path().join("models.toml"));
    cfg.models.insert(
        "art".into(),
        models_cmd::image_config(manifest, &serde_json::from_value(raw).unwrap()),
    );
    for enabled in [false, true] {
        let change = ModelPatch {
            id: "art".into(),
            fast: Some(VariantProfile {
                enabled: Some(enabled),
                ..Default::default()
            }),
            turbo: Some(VariantProfile {
                enabled: Some(enabled),
                ..Default::default()
            }),
            ..Default::default()
        };
        edit(
            &mut cfg,
            AdvertisePatch {
                revision: String::new(),
                apply_mode: Default::default(),
                models: vec![change],
                recommended_client_model: None,
            },
        )
        .unwrap();
        cfg = Config::parse(&cfg.path, &cfg.to_toml()).unwrap();
        let model = &cfg.models["art"];
        assert_eq!(model.fast_mode, enabled);
        assert_eq!(model.turbo_mode, enabled);
        assert_eq!(
            model.routes("art")[0].1,
            if enabled { "fast" } else { "strict" }
        );
        assert!(model.routes("art").contains(&("art:fast".into(), "fast")));
        let state = describe("art", model, &profiles::capabilities(&cfg), &Value::Null).unwrap();
        assert_eq!(state.variants["fast"].enabled, enabled);
        assert_eq!(
            state.other_routes.iter().any(|id| id == "art:fast"),
            !enabled
        );
        assert_eq!(model.fast_profile, VariantProfile::default());
    }
}
fn edit(cfg: &mut Config, patch: AdvertisePatch) -> Result<(), String> {
    let caps = profiles::capabilities(cfg);
    let mut seen = BTreeSet::new();
    for change in patch.models {
        let id = change.id;
        if !seen.insert(id.clone()) {
            return Err("duplicate model edit".into());
        }
        let m = cfg.models.get_mut(&id).ok_or("unknown installed model")?;
        let options = describe(&id, m, &caps, &Value::Null)?;
        if let Some(show) = change.advertised {
            m.advertised = show;
        }
        if let Some(long) = change.long_ctx_1m {
            if long && !options.supports_long_memory() {
                return Err("1M context unavailable".into());
            }
            m.long_ctx_1m = long;
        }
        if m.image() {
            if change.strict.is_some() {
                return Err("Image Exact is always available".into());
            }
            for (mode, patch) in [("fast", change.fast), ("turbo", change.turbo)] {
                if let Some(p) = patch {
                    if !options.variants.contains_key(mode)
                        || p != (VariantProfile {
                            enabled: p.enabled,
                            ..Default::default()
                        })
                    {
                        return Err("Unsupported image setting".into());
                    }
                    if let Some(enabled) = p.enabled {
                        if mode == "fast" {
                            m.fast_mode = enabled;
                        } else {
                            m.turbo_mode = enabled;
                            if !enabled {
                                m.turbo_alias = None;
                            }
                        }
                    }
                }
            }
            continue;
        }
        for (mode, profile, target) in [
            ("strict", change.strict, &mut m.strict_profile),
            ("fast", change.fast, &mut m.fast_profile),
            ("turbo", change.turbo, &mut m.turbo_profile),
        ] {
            let Some(p) = profile else {
                continue;
            };
            p.validate(mode == "strict", m.max_output)?;
            if !options.variants.contains_key(mode)
                || p.context_window.is_some_and(|n| {
                    !options.context_presets.contains(&n) && Some(n) != target.context_window
                })
                || p.prefill.is_some_and(|v| {
                    !options.prefill_choices.contains(&v) && Some(v) != target.prefill
                })
                || p.placement.is_some_and(|v| {
                    !options.placement_choices.contains(&v) && Some(v) != target.placement
                })
                || p.kv_mode
                    .is_some_and(|v| !options.kv_choices.contains(&v) && Some(v) != target.kv_mode)
            {
                return Err("unsupported variant choice".into());
            }
            target.enabled = p.enabled.or(target.enabled);
            target.alias = p.alias.or_else(|| target.alias.take());
            target.prefill = p.prefill.or(target.prefill);
            target.placement = p.placement.or(target.placement);
            target.kv_mode = p.kv_mode.or(target.kv_mode);
            target.context_window = p.context_window.or(target.context_window);
        }
    }
    let selectable = |id: &str| {
        cfg.models.iter().any(|(base, m)| {
            m.advertised
                && m.routes(base).iter().any(|(alias, mode)| {
                    alias == id && m.route_metadata(base, mode).selectable_text()
                })
        })
    };
    if let Some(id) = patch.recommended_client_model {
        if !selectable(&id) {
            return Err("Choose a shared Exact or Fast text model as the default".into());
        }
        cfg.recommended_model = Some(id);
    } else if cfg
        .recommended_model
        .as_deref()
        .is_some_and(|id| !selectable(id))
    {
        cfg.recommended_model = None;
    }
    Ok(())
}

fn save(live: &LiveHost, patch: AdvertisePatch) -> Response<ServeBody> {
    let (path, fair) = {
        let h = live.current.blocking_read();
        if h.direct {
            return error_body(
                StatusCode::METHOD_NOT_ALLOWED,
                "direct models are read-only",
            );
        }
        (h.cfg.path.clone(), h.fair_ms)
    };
    let mut prepared = None;
    let mut alias_error = None;
    let expected = patch.revision.clone();
    let result = models_cmd::update_revision(&path, Some(&expected), |cfg| {
        edit(cfg, patch)?;
        if let Err(error) = cfg.validate_aliases() {
            alias_error = Some(error.clone());
            return Err(error);
        }
        // Validate admission before publishing the new inode.
        let checked = Config::parse(&path, &cfg.to_toml())?;
        prepared = Some(Host::with_quantum(checked, fair)?);
        Ok(())
    });
    match result {
        Err(e) if e == models_cmd::STALE => error_body(StatusCode::CONFLICT, models_cmd::STALE),
        Err(_) => error_body(
            StatusCode::BAD_REQUEST,
            alias_error
                .as_deref()
                .unwrap_or("Invalid catalogue edit. Check the selected profiles and aliases."),
        ),
        Ok(_) => reload_host(live, prepared.expect("validated catalogue"), true),
    }
}

pub(super) async fn handle(req: Request<Incoming>, live: Arc<LiveHost>) -> Response<ServeBody> {
    if req
        .headers()
        .get_all("sec-fetch-site")
        .iter()
        .any(|v| !matches!(v.as_bytes(), b"same-origin" | b"none"))
    {
        return error_body(StatusCode::FORBIDDEN, "same-origin requests only");
    }
    if req.method() == Method::GET {
        return tokio::task::spawn_blocking(move || match snapshot(&live) {
            Ok(data) => json_response(StatusCode::OK, json!(data)),
            Err(e) => error_body(StatusCode::BAD_REQUEST, &e),
        })
        .await
        .unwrap_or_else(|_| {
            error_body(StatusCode::INTERNAL_SERVER_ERROR, "catalogue read failed")
        });
    }
    let mut types = req.headers().get_all("content-type").iter();
    if !types.next().and_then(|v| v.to_str().ok()).is_some_and(|v| {
        v.split(';')
            .next()
            .unwrap_or_default()
            .trim()
            .eq_ignore_ascii_case("application/json")
    }) || types.next().is_some()
    {
        return error_body(
            StatusCode::UNSUPPORTED_MEDIA_TYPE,
            "expected application/json",
        );
    }
    let Ok(body) = Limited::new(req.into_body(), 64 << 10).collect().await else {
        return error_body(
            StatusCode::PAYLOAD_TOO_LARGE,
            "catalogue edits must fit in 64 KiB",
        );
    };
    let Ok(patch) = serde_json::from_slice::<AdvertisePatch>(&body.to_bytes()) else {
        return error_body(StatusCode::BAD_REQUEST, "invalid advertise patch");
    };
    let Ok(permit) = live.reload.clone().try_acquire_owned() else {
        return error_body(StatusCode::CONFLICT, "reload or unload already in progress");
    };
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        save(&live, patch)
    })
    .await
    .unwrap_or_else(|_| error_body(StatusCode::INTERNAL_SERVER_ERROR, "catalogue save failed"))
}
