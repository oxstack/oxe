//! The editor renders only capabilities reported by the connected supervisor.
use super::*;
use oxe_control::admission::Fit;
use oxe_control::advertise::{
    AdvertisedModel, CpuPlacement, HostCapabilities, KvMode, PrefillMode, VariantState,
};

#[derive(Clone, Copy)]
enum Choice {
    Context(u32),
    Prefill(PrefillMode),
    Placement(CpuPlacement),
    Kv(KvMode),
}
impl Choice {
    fn label(self) -> String {
        use PrefillMode::*;
        match self {
            Self::Context(n) if n.is_multiple_of(1024) => return format!("{}K", n / 1024),
            Self::Context(n) => return n.to_string(),
            Self::Prefill(Auto) | Self::Placement(CpuPlacement::Auto) => "Auto",
            Self::Prefill(CpuOnly) => "CPU",
            Self::Prefill(StrictHmx) => "Strict HMX",
            Self::Prefill(StrictHybrid) => "Hybrid",
            Self::Prefill(W4a8Hmx) => "W4A8",
            Self::Prefill(W4a8W8a8Hmx) => "W4A8 + W8A8",
            Self::Placement(CpuPlacement::Quiet) => "Quiet",
            Self::Placement(CpuPlacement::AllCores) => "All",
            Self::Kv(KvMode::Default) => "Default",
            Self::Kv(KvMode::Q8) => "Q8",
            Self::Kv(KvMode::Q4) => "Q4",
            Self::Kv(KvMode::NvmePaged) => "SSD",
        }
        .into()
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

fn supports_prefill(caps: &HostCapabilities, mode: &str, prefill: PrefillMode) -> bool {
    use PrefillMode::*;
    match prefill {
        Auto | CpuOnly => true,
        StrictHmx | StrictHybrid => caps.npu_available,
        W4a8Hmx | W4a8W8a8Hmx => {
            mode != "strict"
                && caps.npu_available
                && caps.w4a8_moe_supported
                && (prefill != W4a8W8a8Hmx || caps.w8a8_supported)
        }
    }
}

fn fit_label(v: &VariantState) -> String {
    let size = |n: u64, unit: &str| format!("~{:.1} GiB {unit} · ", n as f64 / 1_073_741_824.);
    let memory = v
        .prefill_dma_estimate_bytes
        .map(|n| size(n, "DMA"))
        .or_else(|| v.required_available_bytes.map(|n| size(n, "RAM")))
        .unwrap_or_default();
    let fit = match v.fit {
        Some(Fit::FitsComfortably) => "Fits",
        Some(Fit::SwapActiveModel) => "Swap model",
        Some(Fit::ExceedsMemory) => "Over budget",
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
        let toggle = format!("{} :{mode}", if v.enabled { "✓" } else { "○" });
        let subtitle = match mode {
            "strict" => "Lossless reference",
            "fast" if v.effective_prefill.w4a8() => "W4A8 NPU prefill · relaxed verification",
            "fast" => "Faster replies · relaxed verification",
            _ => "Aggressive speed · lower fidelity",
        };
        let mut header = row()
            .flex_wrap()
            .child(key(p, toggle, v.enabled, cx, move |view, _, _| {
                if let Some(d) = &mut view.advertise {
                    d.update(i, |m| {
                        if let Some(v) = m.variants.get_mut(mode) {
                            v.enabled = !v.enabled;
                        }
                    });
                }
            }))
            .child(label(
                subtitle,
                if v.enabled { p.secondary } else { p.muted },
            ));
        if v.reload_on_switch {
            header = header.child(label("↻ Reload", AMBER));
        }
        if v.enabled && mode != "turbo" {
            let alias = v.alias.clone();
            let selected = self
                .advertise
                .as_ref()
                .and_then(|d| d.data.recommended_client_model.as_ref())
                == Some(&alias);
            header = header.child(
                key(
                    p,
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
            return section.child(header);
        }
        header = header.child(label(
            fit_label(v),
            match v.fit {
                Some(Fit::ExceedsMemory) => RED,
                Some(Fit::FitsComfortably) => p.accent,
                _ => p.secondary,
            },
        ));
        section = section.child(header);
        let mut controls = row().flex_wrap().gap_3();
        let groups: [(&str, Vec<Choice>); 4] = [
            (
                "Context",
                m.context_presets
                    .iter()
                    .copied()
                    .map(Choice::Context)
                    .collect(),
            ),
            (
                "Prefill",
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
                "Cores",
                m.placement_choices
                    .iter()
                    .copied()
                    .map(Choice::Placement)
                    .collect(),
            ),
            ("KV", m.kv_choices.iter().copied().map(Choice::Kv).collect()),
        ];
        for (group, options) in groups {
            if options.len() < 2 {
                continue;
            }
            let pills = row()
                .id(group)
                .gap_1()
                .flex_wrap()
                .child(label(group, p.muted))
                .children(options.into_iter().map(|choice| {
                    key(
                        p,
                        choice.label(),
                        choice.selected(v),
                        cx,
                        move |view, _, _| {
                            if let Some(d) = &mut view.advertise {
                                d.update(i, |m| choice.apply(m, mode));
                            }
                        },
                    )
                    .px_2()
                    .py_1()
                    .text_size(px(12.))
                    .rounded_full()
                }));
            controls = controls.child(pills);
        }
        section.child(controls)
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
                            .child(label("Could not load the catalogue.", AMBER))
                            .child(key(p, "Retry", true, cx, |v, _, cx| v.refresh(cx))),
                    )
                });
        };
        let preview = d.preview();
        let mut header = row()
            .flex_wrap()
            .child(title("Advertise to Clients").text_size(px(21.)))
            .child(
                label(
                    format!("{} routes on /v1/models", preview.len()),
                    p.secondary,
                )
                .flex_1(),
            );
        header = if d.saving {
            header.child(muted_key(p, "Saving…"))
        } else if d.dirty() {
            header
                .child(key(p, "Revert", false, cx, |v, _, _| {
                    if let Some(d) = &mut v.advertise {
                        d.data = d.original.clone();
                        d.error = None;
                    }
                }))
                .child(key(p, "Save & Reload", true, cx, |v, _, cx| {
                    v.save_advertise(cx)
                }))
        } else {
            header.child(muted_key(p, "Save & Reload"))
        };
        let ids = if preview.is_empty() {
            "No routes advertised".into()
        } else {
            preview.join("  ·  ")
        };
        let mut board = col().child(header).child(
            screen(p)
                .p_3()
                .child(label(format!("/v1/models  →  {ids}"), GREEN).font_family("monospace")),
        );
        if let Some(error) = &d.error {
            board = board.child(label(error.clone(), AMBER));
        }
        if d.needs_reload {
            board = board.child(
                row()
                    .child(label("Engine busy — Apply when idle", AMBER))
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
            let name = PRESETS
                .iter()
                .find(|(_, id, _, _)| *id == m.id)
                .map_or_else(
                    || m.id.clone(),
                    |(name, _, _, _)| format!("{name} · {}", m.id),
                );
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
                    .child(label("Advertise on /v1/models", p.secondary))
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
            if d.changed(&m.id)
                && self.local()["active_model"]
                    .as_str()
                    .is_some_and(|a| a == m.id || m.variants.values().any(|v| v.alias == a))
            {
                card = card.child(label(
                    "Saving may reload this model after the current response finishes.",
                    AMBER,
                ));
            }
            if m.advertised {
                for mode in ["strict", "fast", "turbo"] {
                    if let Some(v) = m.variants.get(mode) {
                        card =
                            card.child(div().id(mode).child(self.variant_row(i, m, mode, v, cx)));
                    }
                }
                if m.long_ctx_1m.supported {
                    let enabled = m.long_ctx_1m.enabled;
                    card = card.child(
                        row()
                            .child(key(
                                p,
                                if enabled { "✓ :1m" } else { "○ :1m" },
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
                            .child(label("1M-token context · cache on SSD", p.secondary))
                            .child(label("↻ Reload", AMBER)),
                    );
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

    #[test]
    fn strict_and_incompatible_hardware_hide_quantized_prefill() {
        use PrefillMode::*;
        let mut caps = HostCapabilities::default();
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
