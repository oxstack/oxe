use super::*;

impl OxeArcadeView {
    pub(super) fn home(&self, cx: &Cx) -> Div {
        let p = self.p;
        let (state, color) = self.status();
        let local = self.local();
        let live = self.cockpit.as_ref().map_or(local, |c| &c.status);
        let (ram, ratio) = memory(local);
        let hero = if self.model.is_empty() {
            if self.busy == Some("Connecting") {
                "Connecting…"
            } else if self.models().next().is_some() {
                "Select a model"
            } else if self.snapshot.is_some() {
                "No models configured"
            } else {
                "Start oxe serve"
            }
        } else {
            CATALOG
                .iter()
                .find(|c| c.id == self.base_id(&self.model))
                .map(|c| c.name)
                .unwrap_or(&self.model)
        };
        let silicon = silicon_name(local);
        let backend = backend(local);
        let active = local["active_model"].as_str().unwrap_or("None");
        let coding_model = self.coding_model();
        let coding_mode = self
            .snapshot
            .iter()
            .flat_map(|s| &s.models)
            .find(|row| row["id"].as_str() == coding_model)
            .and_then(|row| row["mode"].as_str());
        let mut keys = row().items_stretch();
        for (claude, name, tint, copy_name) in [
            (true, "▶   Use in Claude Code", AMBER, "Copy Claude command"),
            (false, "▶   Use in Codex", CYAN, "Copy Codex command"),
        ] {
            let integration = if claude { "claude" } else { "codex" };
            let line = self.snapshot.as_ref().and_then(|s| {
                let addr = control::address(&self.settings.endpoint)?;
                if s.integrations[integration]["supported"] != true
                    && s.integrations[integration]["reason"] != "no eligible text model"
                {
                    return None;
                }
                Some(terminal::command(
                    s.launcher.as_deref(),
                    claude,
                    addr,
                    coding_model?,
                ))
            });
            let mut card = panel(p).flex_1().child(led(tint)).child(
                key(p, name, false, cx, {
                    let line = line.clone();
                    move |v, _, cx| {
                        let Some(command) = line.clone() else {
                            v.note =
                                "Choose a local text model on an engine without an API key.".into();
                            return;
                        };
                        let index = v.settings.terminal;
                        cx.spawn(async move |this, cx| {
                            let result = cx
                                .background_executor()
                                .spawn(async move { terminal::launch(index, &command) })
                                .await;
                            if let Err(e) = result {
                                let _ = this.update(cx, |v, cx| {
                                    v.note = format!("Cannot launch terminal. Check Settings. {e}");
                                    cx.notify();
                                });
                            }
                        })
                        .detach();
                    }
                })
                .py_4()
                .border_b_4()
                .border_color(rgb(tint)),
            );
            if self
                .snapshot
                .as_ref()
                .is_some_and(|s| s.integrations[integration]["available"] == false)
            {
                card = card.child(label(
                    if claude {
                        "claude missing from PATH · Install Claude Code at claude.com/code"
                    } else {
                        "codex missing from PATH · npm install -g @openai/codex"
                    },
                    p.secondary,
                ));
            }
            if let Some(line) = line {
                card = card
                    .child(copy(p, copy_name, line, cx).text_size(px(12.)))
                    .children(
                        match coding_mode {
                            Some("fast") => Some("Fast · relaxed decoding"),
                            Some("turbo") => Some("Turbo · maximum speed with relaxed decoding"),
                            Some("1m") => Some(
                                "1M Context · SSD-backed context with slower access to older turns",
                            ),
                            _ => None,
                        }
                        .map(|note| label(note, p.secondary)),
                    );
            } else {
                let reason = if self.snapshot.as_ref().is_some_and(|s| {
                    s.integrations[integration]["reason"] == "keyless loopback required"
                }) {
                    "Requires an engine without an API key"
                } else {
                    "Requires a local text model"
                };
                card = card.child(label(reason, p.muted))
            }
            keys = keys.child(card)
        }
        keys = keys.child(
            panel(p)
                .flex_1()
                .child(led(GREEN))
                .child(
                    key(p, "◉   Open Oxa Playground", false, cx, |v, _, cx| {
                        v.open(Page::Playground, cx)
                    })
                    .py_4()
                    .border_b_4()
                    .border_color(rgb(GREEN)),
                )
                .child(label("Chat    /    Talk    /    Create", p.muted)),
        );
        let mut home = col()
            .gap_4()
            .children(self.start_local_button(cx))
            .children(self.engine_lifetime().map(|text| label(text, p.secondary)))
            .children(
                self.desktop
                    .as_ref()
                    .and_then(|d| d.engine_service.address_warning(&self.settings.endpoint))
                    .map(|text| label(text, AMBER)),
            );
        if let Some(d) = &self.desktop {
            if let Some(offer) = &d.offer {
                home = home.child(
                    row()
                        .justify_between()
                        .child(label(d.update.clone(), p.accent))
                        .child(self.install_key(offer, cx)),
                );
            }
            if !d.background
                && !self.settings.login_hint_dismissed
                && !d.engine_service.installer_managed
            {
                home = home.child(
                    row()
                        .child(label(
                            "Keep the local engine running after Arcade quits",
                            p.secondary,
                        ))
                        .child(key(p, "Enable at login", true, cx, |v, _, cx| {
                            v.toggle_login(Item::Engine, cx)
                        }))
                        .child(key(p, "Dismiss", false, cx, |v, _, cx| {
                            v.save(cx, |s| s.login_hint_dismissed = true, |_, _| {});
                        })),
                );
            }
        }
        home.child(
            panel(p).bg(rgb(p.chassis)).p_2().child(
                screen(p)
                    .gap_5()
                    .child(
                        row()
                            .child(div().flex_1())
                            .child(led(color))
                            .child(label(state, color)),
                    )
                    .child(
                        row()
                            .flex_wrap()
                            .justify_between()
                            .child(label(
                                format!("{silicon} · {backend} · Resident {active}"),
                                NIGHT.secondary,
                            ))
                            .children(self.unload_button("Unload from RAM", cx)),
                    )
                    .child(
                        row()
                            .flex_wrap()
                            .justify_between()
                            .child(
                                title(hero.to_owned())
                                    .text_size(px(36.))
                                    .text_color(rgb(p.phosphor)),
                            )
                            .child(self.selector(cx)),
                    )
                    .child(label(
                        if self.model.is_empty() {
                            "Choose a model in Models."
                        } else {
                            match self.mode {
                                Mode::Chat => route_badge(self.selected()),
                                Mode::Talk => "SPEECH",
                                Mode::Create => "IMAGE STUDIO",
                            }
                        },
                        WHITE,
                    ))
                    .child(meter(ratio, p.phosphor))
                    .child(label(ram, NIGHT.secondary))
                    .children(throughput_status(live).map(|text| {
                        let color = match throughput(live)["phase"].as_str() {
                            Some("prefill") => CYAN,
                            Some("decode") => AMBER,
                            _ => NIGHT.secondary,
                        };
                        label(text, color)
                    }))
                    .child(key(
                        p,
                        if self.technical_telemetry {
                            "Technical telemetry ▴"
                        } else {
                            "Technical telemetry ▾"
                        },
                        false,
                        cx,
                        |v, _, _| v.technical_telemetry = !v.technical_telemetry,
                    ))
                    .children(self.technical_telemetry.then(|| {
                        col()
                            .child(label(residency(local), NIGHT.secondary))
                            .children(accelerator_status(local).map(|s| label(s, NIGHT.secondary)))
                            .children(hexagon_status(local).map(|s| label(s, NIGHT.secondary)))
                            .children(self.cockpit.as_ref().map(|c| label(c.load.clone(), CYAN)))
                            .children(
                                runtime_lines(live, local)
                                    .into_iter()
                                    .map(|line| label(line, NIGHT.secondary)),
                            )
                            .children(roof_gauge(live).map(|(text, ratio)| {
                                col().child(label(text, CYAN)).child(meter(ratio, CYAN))
                            }))
                    }))
                    .children(prefill_progress(live).map(|progress| meter(progress, CYAN))),
            ),
        )
        .child(keys)
        .child(
            row()
                .flex_wrap()
                .rounded_full()
                .border_1()
                .border_color(rgb(p.line))
                .p_2()
                .pl_5()
                .child(label("LOCAL API", p.muted))
                .child(self.settings.endpoint.clone())
                .child(div().flex_1())
                .child(copy(p, "Copy URL", self.settings.endpoint.clone(), cx))
                .child(key(p, "Integrations", false, cx, |v, _, _| {
                    v.overlay = Some(Overlay::Integrations)
                })),
        )
        .child(
            row()
                .justify_between()
                .p_3()
                .child(label(
                    format!(
                        "HOME FLEET     /     {} nodes    ·    {} models",
                        self.nodes().len(),
                        self.models().count()
                    ),
                    p.secondary,
                ))
                .child(key(p, "View fleet  →", false, cx, |v, _, cx| {
                    v.open(Page::Fleet, cx)
                })),
        )
    }
}
