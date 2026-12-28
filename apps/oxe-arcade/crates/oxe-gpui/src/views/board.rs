//! The editor renders only capabilities reported by the connected supervisor.
use super::*;
use oxe_control::admission::Fit;
use oxe_control::advertise::{AdvertisedModel, CpuPlacement, KvMode, PrefillMode, VariantState};
use oxe_control::opt_ins::supports_prefill;

#[derive(Clone, Copy)]
enum Choice {
    Context(u32),
    Prefill(PrefillMode),
    Placement(CpuPlacement),
    Kv(KvMode),
}
impl Choice {
    fn descriptor(self) -> Descriptor {
        match self {
            Self::Context(_) => opt_ins::CONTEXT,
            Self::Prefill(p) => p.descriptor(),
            Self::Placement(p) => p.descriptor(),
            Self::Kv(k) => k.descriptor(),
        }
    }
    fn label(self) -> String {
        match self {
            Self::Context(n) if n.is_multiple_of(1024) => format!("{}K", n / 1024),
            Self::Context(n) => n.to_string(),
            other => other.descriptor().title.to_owned(),
        }
    }

    fn selected(self, v: &VariantState) -> bool {
        match self {
            Self::Context(n) => v.context_window == n,
            Self::Prefill(p) => v.effective_prefill == p,
            Self::Placement(p) => v.effective_placement == p,
            Self::Kv(k) => v.effective_kv_mode == k,
        }
    }

    fn apply(self, m: &mut AdvertisedModel, mode: &str) {
        let Some(v) = m.variants.get_mut(mode) else {
            return;
        };
        if self.selected(v) {
            return;
        }
        match self {
            Self::Context(n) => {
                v.context_window = n;
                v.profile.context_window = Some(n);
            }
            Self::Prefill(p) => {
                v.effective_prefill = p;
                v.profile.prefill = Some(p);
            }
            Self::Placement(p) => {
                v.effective_placement = p;
                v.profile.placement = Some(p);
            }
            Self::Kv(k) => {
                v.effective_kv_mode = k;
                v.profile.kv_mode = Some(k);
            }
        }
        if !matches!(self, Self::Placement(_)) {
            v.fit = None;
            v.required_available_bytes = None;
            v.prefill_dma_estimate_bytes = None;
        }
        let geometry = |v: &VariantState| {
            (
                v.context_window,
                v.effective_prefill,
                v.effective_placement,
                v.effective_kv_mode,
            )
        };
        let Some(base) = m.variants.get("strict").map(geometry) else {
            return;
        };
        for v in m.variants.values_mut() {
            v.reload_on_switch = geometry(v) != base;
        }
    }
}

fn set_image_default(model: &mut AdvertisedModel, fast_default: bool) {
    let fast = model.variants.get_mut("fast").unwrap();
    fast.enabled = fast_default;
    // Preview includes enabled variants automatically. Keep the Fast alias
    // visible exactly once when switching the bare ID to Exact.
    model.other_routes.retain(|id| id != &fast.alias);
    if !fast_default {
        model.other_routes.push(fast.alias.clone());
    }
}

fn weight_sizes(details: &oxe_control::advertise::FitqDetails) -> String {
    let gib = |n: u64| n as f64 / 1_073_741_824.;
    format!(
        "{:.2} GiB active weights · {:.2} GiB on disk",
        gib(details.active_bytes),
        gib(details.disk_bytes)
    )
}

fn fit_label(v: &VariantState) -> String {
    let size = |n: u64, unit: &str| format!("~{:.1} GiB {unit} · ", n as f64 / 1_073_741_824.);
    let memory = v
        .required_available_bytes
        .map(|n| size(n, "RAM needed"))
        .or_else(|| {
            v.prefill_dma_estimate_bytes
                .map(|n| size(n, "chip buffers"))
        })
        .unwrap_or_default();
    let fit = match v.fit {
        Some(Fit::FitsComfortably) => "Fits",
        Some(Fit::SwapActiveModel) => "Unload current model first",
        Some(Fit::ExceedsMemory) => "Needs more RAM",
        Some(Fit::FitsSmallerContext) => "Reduce context",
        Some(Fit::AvailableOnFleet) => "Fleet",
        None => "Check on save",
    };
    format!("{memory}{fit}")
}

impl OxeArcadeView {
    fn variant_row(
        &self,
        i: usize,
        m: &AdvertisedModel,
        mode: &'static str,
        v: &VariantState,
        cx: &Cx,
    ) -> Div {
        let p = self.p;
        let Some(info) = opt_ins::mode(mode) else {
            return div();
        };
        let toggle = format!("{} {}", if v.enabled { "✓" } else { "○" }, info.title);
        let subtitle = v.alias.clone();
        let model_toggle = m.id.clone();
        let mut header = row()
            .flex_wrap()
            .child(key(p, toggle, v.enabled, cx, move |view, _, _| {
                if let Some(d) = &mut view.advertise {
                    let mut disabled = false;
                    d.update(i, |m| {
                        if let Some(v) = m.variants.get_mut(mode) {
                            v.enabled = !v.enabled;
                            disabled = !v.enabled;
                        }
                    });
                    if disabled && view.alias_edit.as_ref() == Some(&(model_toggle.clone(), mode)) {
                        view.alias_edit = None;
                    }
                }
            }))
            .child(label(
                subtitle,
                if v.enabled { p.secondary } else { p.muted },
            ));
        let model = m.id.clone();
        if self.alias_edit.as_ref() == Some(&(model.clone(), mode)) {
            header = header
                .child(field(p, &self.alias_input))
                .child(key_id(
                    p,
                    ("set-name", i),
                    "Use name",
                    true,
                    cx,
                    move |view, _, cx| {
                        let alias = view.alias_input.read(cx).value().trim().to_owned();
                        if !oxe_control::advertise::valid_alias(&alias) {
                            view.note = "Use a short name without spaces or slashes.".into();
                            return;
                        }
                        if let Some(d) = &mut view.advertise
                            && !d.saving
                        {
                            let was_default = d.data.recommended_client_model.as_ref()
                                == Some(&d.data.models[i].variants[mode].alias);
                            d.update(i, |m| {
                                if let Some(v) = m.variants.get_mut(mode) {
                                    v.alias = alias.clone();
                                    v.profile.alias = Some(alias.clone());
                                }
                            });
                            if was_default {
                                d.data.recommended_client_model = Some(alias);
                            }
                            view.alias_edit = None;
                        }
                    },
                ))
                .child(key_id(
                    p,
                    ("cancel-name", i),
                    "Cancel",
                    false,
                    cx,
                    |v, _, _| v.alias_edit = None,
                ));
        } else {
            let name = v.alias.clone();
            header = header.child(key_id(
                p,
                ("edit-name", i),
                "Rename",
                false,
                cx,
                move |view, w, cx| {
                    view.alias_input
                        .update(cx, |s, cx| s.set_value(name.clone(), w, cx));
                    view.alias_edit = Some((model.clone(), mode));
                },
            ));
        }
        header = header.child(badge(
            p,
            if v.reload_on_switch {
                "Reloads model on switch"
            } else {
                opt_ins::switch_label(false)
            },
        ));
        if v.enabled && matches!(mode, "strict" | "fast") {
            let alias = v.alias.clone();
            let selected = self
                .advertise
                .as_ref()
                .and_then(|d| d.data.recommended_client_model.as_ref())
                == Some(&alias);
            header = header.child(
                key_id(
                    p,
                    ("default", i),
                    if selected {
                        "★ Default for clients"
                    } else {
                        "☆ Set default"
                    },
                    selected,
                    cx,
                    move |view, _, _| {
                        if let Some(d) = &mut view.advertise
                            && !d.saving
                        {
                            d.data.recommended_client_model = Some(alias.clone());
                        }
                    },
                )
                .text_size(px(12.))
                .py_1(),
            );
        }
        let mut section = col().gap_2().border_t_1().border_color(rgb(p.line)).pt_3();
        if !v.enabled {
            return section.child(header).child(explanation(p, *info));
        }
        header = header.child(label(
            fit_label(v),
            match v.fit {
                Some(Fit::ExceedsMemory) => p.text,
                Some(Fit::FitsComfortably) => p.accent,
                _ => p.secondary,
            },
        ));
        section = section.child(header).child(explanation(p, *info));
        let mut controls = col().gap_3();
        let groups: [(&str, Vec<Choice>); 4] = [
            (
                opt_ins::CONTEXT.title,
                m.context_presets
                    .iter()
                    .copied()
                    .map(Choice::Context)
                    .collect(),
            ),
            (
                "Read prompts",
                m.prefill_choices
                    .iter()
                    .copied()
                    .filter(|p| {
                        self.advertise
                            .as_ref()
                            .is_some_and(|d| supports_prefill(&d.data.host_capabilities, mode, *p))
                    })
                    .map(Choice::Prefill)
                    .collect(),
            ),
            (
                "CPU and power",
                m.placement_choices
                    .iter()
                    .copied()
                    .map(Choice::Placement)
                    .collect(),
            ),
            (
                "Chat memory",
                m.kv_choices.iter().copied().map(Choice::Kv).collect(),
            ),
        ];
        for (group, options) in groups {
            if options.len() < 2 {
                continue;
            }
            let selected = options
                .iter()
                .find(|choice| choice.selected(v))
                .map(|choice| choice.descriptor());
            let pills = row()
                .id((group, i))
                .gap_1()
                .flex_wrap()
                .child(label(group, p.muted))
                .children(options.into_iter().enumerate().map(|(index, choice)| {
                    pill_id(
                        p,
                        (group, index),
                        choice.label(),
                        choice.selected(v),
                        cx,
                        move |view, _, _| {
                            if let Some(d) = &mut view.advertise {
                                d.update(i, |m| choice.apply(m, mode));
                            }
                        },
                    )
                }));
            controls = controls.child(
                col()
                    .gap_1()
                    .child(pills)
                    .children(selected.map(|d| explanation(p, d))),
            );
        }
        section.child(controls)
    }

    // Keep save and undo reachable even at the bottom of a long catalogue.
    pub(super) fn draft_actions(&self, cx: &Cx) -> Option<Div> {
        let d = self.advertise.as_ref()?;
        let p = self.p;
        if d.saving {
            return Some(muted_key(p, "Saving…"));
        }
        d.dirty().then(|| {
            row()
                .flex_wrap()
                .child(key(p, "Review names", false, cx, |v, _, _| {
                    v.scroll.set_offset(point(px(0.), px(0.)))
                }))
                .child(key(p, "Revert", false, cx, |v, _, _| {
                    if let Some(d) = &mut v.advertise {
                        d.revert();
                    }
                }))
                .child(key(p, "Save & Reload", true, cx, |v, _, cx| {
                    v.save_advertise(cx)
                }))
        })
    }

    pub(super) fn advertise_board(&self, cx: &Cx) -> Option<Div> {
        let p = self.p;
        let Some(d) = self.advertise.as_ref() else {
            return self
                .snapshot
                .as_ref()
                .filter(|s| s.advertise_config)
                .map(|_| {
                    col().child(title("Advertise to Clients")).child(
                        row()
                            .child(warning("Could not load the catalogue."))
                            .child(key(p, "Retry", true, cx, |v, _, cx| v.refresh(cx))),
                    )
                });
        };
        let preview = d.preview();
        let header = row()
            .flex_wrap()
            .child(title("Advertise to Clients").text_size(px(21.)))
            .child(label(format!("{} selected", preview.len()), p.secondary));
        let live: Vec<_> = self
            .snapshot
            .iter()
            .flat_map(|s| &s.models)
            .filter(|r| r["advertised"] != false)
            .filter_map(|r| r["id"].as_str())
            .collect();
        let state = if d.dirty() {
            Some("Preview after saving")
        } else if d.needs_reload {
            Some("Pending reload")
        } else {
            None
        };
        let mut board = col()
            .child(header)
            .child(explanation(p, opt_ins::ADVERTISE))
            .child(
                screen(p)
                    .p_3()
                    .child(route_names("Available now   /v1/models", &live))
                    .children(state.map(|name| route_names(name, &preview))),
            );
        if let Some(error) = &d.error {
            board = board.child(warning(error.clone()));
        }
        if d.needs_reload {
            board = board.child(
                row()
                    .child(warning("Engine busy. Apply when idle."))
                    .child(key(p, "Apply now", true, cx, |v, _, cx| {
                        v.reload_catalog(cx)
                    })),
            );
        }
        if d.data.models.is_empty() {
            board = board.child(label(
                "Add a model below to make it available to clients.",
                p.secondary,
            ));
        }
        for (i, m) in d.data.models.iter().enumerate() {
            let name = CATALOG
                .iter()
                .find(|c| c.id == m.id)
                .map_or_else(|| m.id.clone(), |c| format!("{} · {}", c.name, m.id));
            let tint = if !m.advertised {
                p.muted
            } else if m.variants.values().any(|v| {
                v.enabled && matches!(v.fit, Some(Fit::ExceedsMemory | Fit::SwapActiveModel))
            }) {
                AMBER
            } else {
                GREEN
            };
            let mut card = panel(p).id(("advertise", i)).child(
                row()
                    .flex_wrap()
                    .child(led(tint))
                    .child(title(name).text_size(px(16.)).flex_1())
                    .child(label(opt_ins::ADVERTISE.title, p.secondary))
                    .child(key(
                        p,
                        if m.advertised {
                            "✓ Advertised"
                        } else {
                            "○ Hidden"
                        },
                        m.advertised,
                        cx,
                        move |v, _, _| {
                            if let Some(d) = &mut v.advertise {
                                d.update(i, |m| m.advertised = !m.advertised);
                            }
                        },
                    )),
            );
            if let Some(f) = &m.fitq {
                card = card.child(
                    row()
                        .flex_wrap()
                        .child(badge(
                            p,
                            if f.format == "fitq2" {
                                "FITQ 2.0"
                            } else {
                                opt_ins::COMPACT_FOLDER
                            },
                        ))
                        .child(label(weight_sizes(f), p.secondary)),
                );
                if f.residency_mode == "streamed-experts" {
                    card = card
                        .child(row().child(badge(p, opt_ins::STREAM.title)))
                        .child(explanation(p, opt_ins::STREAM));
                }
                if f.default_precision == opt_ins::PROMPT.id {
                    card = card
                        .child(row().child(badge(p, opt_ins::PROMPT.title)))
                        .child(explanation(p, opt_ins::PROMPT));
                }
            }
            if let Some(record) = self
                .snapshot
                .iter()
                .flat_map(|s| &s.models)
                .find(|r| r["base_id"] == m.id || r["id"] == m.id)
                && m.fitq.is_none()
                && let Some(format) = format_name(record)
            {
                card = card.child(
                    row().child(badge(p, format)).children(
                        opt_ins::FORMAT_EXPLANATIONS
                            .iter()
                            .find(|d| d.id.eq_ignore_ascii_case(format))
                            .map(|d| label(d.summary, p.secondary)),
                    ),
                );
            }
            if d.changed(&m.id)
                && self.local()["active_model"]
                    .as_str()
                    .is_some_and(|a| a == m.id || m.variants.values().any(|v| v.alias == a))
            {
                card = card.child(warning(
                    "Saving may reload this model after the current response finishes.",
                ));
            }
            if m.advertised {
                if m.kind == "image" && m.variants.contains_key("fast") {
                    let fast = m.variants["fast"].enabled;
                    let mut bar = row()
                        .flex_wrap()
                        .child(label("Default image quality", p.secondary));
                    for (id, name, on) in [
                        ("image-exact", opt_ins::IMAGE_MODES[0].title, false),
                        ("image-fast", opt_ins::IMAGE_MODES[1].title, true),
                    ] {
                        bar = bar.child(pill_id(
                            p,
                            (id, i),
                            name.into(),
                            fast == on,
                            cx,
                            move |view, _, _| {
                                if let Some(d) = &mut view.advertise {
                                    d.update(i, |m| set_image_default(m, on))
                                }
                            },
                        ));
                    }
                    if let Some(turbo) = m.variants.get("turbo") {
                        bar = bar.child(pill_id(
                            p,
                            ("image-turbo", i),
                            "Offer Turbo".into(),
                            turbo.enabled,
                            cx,
                            move |view, _, _| {
                                if let Some(d) = &mut view.advertise {
                                    d.update(i, |m| {
                                        if let Some(t) = m.variants.get_mut("turbo") {
                                            t.enabled = !t.enabled
                                        }
                                    })
                                }
                            },
                        ));
                    }
                    card = card
                        .child(bar)
                        .child(explanation(p, opt_ins::IMAGE_MODES[usize::from(fast)]));
                } else if m.kind == "chat" {
                    let modes = || {
                        opt_ins::MODES
                            .iter()
                            .filter(|info| m.variants.contains_key(info.id))
                    };
                    let focus = self
                        .focused
                        .get(&m.id)
                        .copied()
                        .filter(|id| m.variants.contains_key(*id))
                        .or_else(|| modes().next().map(|d| d.id));
                    card = card.child(row().children(modes().map(|info| {
                        let id = m.id.clone();
                        let mode = info.id;
                        pill_id(
                            p,
                            (mode, i),
                            info.title.into(),
                            focus == Some(mode),
                            cx,
                            move |v, _, _| {
                                v.focused.insert(id.clone(), mode);
                                v.alias_edit = None;
                            },
                        )
                    })));
                    if let Some(mode) = focus {
                        card = card.child(div().id(("tier", i)).child(self.variant_row(
                            i,
                            m,
                            mode,
                            &m.variants[mode],
                            cx,
                        )));
                    }
                }
                if m.supports_long_memory()
                    && let Some(info) = opt_ins::mode("1m")
                {
                    let enabled = m.long_ctx_1m.enabled;
                    card = card
                        .child(
                            row()
                                .child(key(
                                    p,
                                    format!("{} {}", if enabled { "✓" } else { "○" }, info.title),
                                    enabled,
                                    cx,
                                    move |v, _, _| {
                                        if let Some(d) = &mut v.advertise {
                                            d.update(i, |m| {
                                                m.long_ctx_1m.enabled = !m.long_ctx_1m.enabled
                                            });
                                        }
                                    },
                                ))
                                .child(label(format!("{}:1m", m.id), p.secondary))
                                .child(badge(p, "Reloads model on switch")),
                        )
                        .child(explanation(p, *info));
                }
            }
            board = board.child(card);
        }
        Some(board)
    }

    pub(super) fn client_routes(&self, cx: &Cx) -> Div {
        let p = self.p;
        let mut section = col();
        if let Some(s) = &self.snapshot {
            section = section.child(
                row().flex_wrap().children(
                    s.models
                        .iter()
                        .filter(|r| r["advertised"] != false)
                        .filter_map(|r| {
                            let id = r["id"].as_str()?;
                            Some(
                                label(format!("{id} · {}", route_badge(r)), p.accent)
                                    .px_2()
                                    .py_1()
                                    .rounded_full()
                                    .bg(rgb(p.raised)),
                            )
                        }),
                ),
            );
            if s.advertise_config {
                section = section.child(key(
                    p,
                    "Manage advertised models →",
                    true,
                    cx,
                    |v, _, cx| v.open(Page::Models, cx),
                ));
            }
            for (tool, name) in [
                ("claude", "Copy Claude command"),
                ("codex", "Copy Codex command"),
            ] {
                if let Some(line) = s.integrations[tool]["command"].as_str() {
                    section = section.child(copy(p, name, line.into(), cx));
                }
            }
        }
        section
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> AdvertisedModel {
        let variant = json!({
            "enabled":true, "alias":"custom", "profile":{},
            "effective_prefill":"auto", "effective_placement":"auto", "effective_kv_mode":"default",
            "context_window":8192, "reload_on_switch":false,"required_available_bytes":4096
        });
        serde_json::from_value(json!({
            "id":"demo","kind":"chat","advertised":true,"is_moe":true,
            "base_context_window":8192,"context_presets":[8192,16384],
            "prefill_choices":["auto","cpu_only"],"placement_choices":["auto","quiet"],
            "kv_choices":["default","q8"],"variants":{"strict":variant},
            "long_ctx_1m":{"supported":true,"enabled":true}
        }))
        .unwrap()
    }

    #[test]
    fn fitq2_weight_sizes_are_distinct_from_ram_and_long_memory_is_unavailable() {
        let mut data = json!(fixture());
        data.as_object_mut().unwrap().extend(
            json!({
                "format":"fitq2","active_bytes":3_u64<<30,"disk_bytes":5_u64<<30,
                "residency_mode":"streamed-experts","default_precision":"a8_verified"
            })
            .as_object()
            .unwrap()
            .clone(),
        );
        let m: AdvertisedModel = serde_json::from_value(data.clone()).unwrap();
        assert_eq!(format_name(&data), Some("FITQ2"));
        assert_eq!(format_name(&json!({"format":"mlx"})), Some("MLX"));
        assert_eq!(format_name(&json!({"format":"gguf"})), Some("GGUF"));
        assert!(format_name(&json!({"id":"fitq2"})).is_none());
        assert!(!m.supports_long_memory());
        assert_eq!(
            weight_sizes(m.fitq.as_ref().unwrap()),
            "3.00 GiB active weights · 5.00 GiB on disk"
        );
    }

    #[test]
    fn changes_invalidate_estimates_and_mark_only_different_launches() {
        let mut m = fixture();
        m.variants
            .insert("fast".into(), m.variants["strict"].clone());
        Choice::Placement(CpuPlacement::Quiet).apply(&mut m, "fast");
        assert!(m.variants["fast"].reload_on_switch);
        assert_eq!(m.variants["fast"].required_available_bytes, Some(4096));
        Choice::Placement(CpuPlacement::Quiet).apply(&mut m, "strict");
        assert!(!m.variants["fast"].reload_on_switch);
        Choice::Context(16384).apply(&mut m, "fast");
        assert_eq!(m.variants["fast"].required_available_bytes, None);
        assert!(m.variants["fast"].reload_on_switch);
        assert_eq!(m.variants["fast"].profile.context_window, Some(16384));
        assert_eq!(Choice::Kv(KvMode::Q8).label(), "Compact (8-bit)");
    }

    #[test]
    fn image_default_keeps_custom_fast_route_in_preview() {
        let mut image = fixture();
        image.kind = "image".into();
        image.long_ctx_1m.enabled = false;
        image.other_routes.push(image.id.clone());
        image
            .variants
            .insert("fast".into(), image.variants["strict"].clone());
        image.variants.get_mut("strict").unwrap().alias = "demo:strict".into();
        let mut draft = AdvertiseDraft::new(oxe_control::advertise::AdvertiseConfigResponse {
            needs_reload: false,
            revision: "one".into(),
            host_capabilities: Default::default(),
            models: vec![image],
            recommended_client_model: None,
        });
        for fast in [false, false, true] {
            draft.update(0, |m| set_image_default(m, fast));
            assert_eq!(draft.dirty(), !fast);
            let mut routes = draft.preview();
            routes.sort();
            assert_eq!(routes, ["custom", "demo", "demo:strict"]);
        }
    }

    #[test]
    fn draft_preserves_aliases_and_freezes_during_save() {
        let mut draft = AdvertiseDraft::new(oxe_control::advertise::AdvertiseConfigResponse {
            needs_reload: false,
            revision: "one".into(),
            host_capabilities: Default::default(),
            models: vec![fixture()],
            recommended_client_model: Some("custom".into()),
        });
        assert_eq!(draft.preview(), ["custom", "demo:1m"]);
        draft.update(0, |m| m.variants.get_mut("strict").unwrap().enabled = false);
        assert!(draft.data.recommended_client_model.is_none());
        assert_eq!(draft.preview(), ["demo:1m"]);
        draft.saving = true;
        draft.update(0, |m| m.advertised = false);
        draft.revert();
        assert_eq!(draft.preview(), ["demo:1m"]);
        draft.saving = false;
        draft.revert();
        assert!(!draft.dirty());
        assert_eq!(
            draft.data.recommended_client_model.as_deref(),
            Some("custom")
        );
    }

    #[test]
    fn strict_and_incompatible_hardware_hide_quantized_prefill() {
        use PrefillMode::*;
        let mut caps = oxe_control::advertise::HostCapabilities::default();
        assert!(!supports_prefill(&caps, "fast", StrictHybrid));
        caps.npu_available = true;
        assert!(supports_prefill(&caps, "strict", StrictHmx));
        assert!(!supports_prefill(&caps, "fast", W4a8Hmx));
        caps.w4a8_moe_supported = true;
        assert!(supports_prefill(&caps, "fast", W4a8Hmx));
        assert!(!supports_prefill(&caps, "turbo", W4a8W8a8Hmx));
        caps.w8a8_supported = true;
        assert!(supports_prefill(&caps, "turbo", W4a8W8a8Hmx));
        assert!(!supports_prefill(&caps, "strict", W4a8Hmx));
        assert!(!supports_prefill(&caps, "strict", W4a8W8a8Hmx));
    }
}
