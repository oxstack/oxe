use super::*;

impl OxeArcadeView {
    pub(super) fn chat(&self, height: Pixels, cx: &Cx) -> Div {
        let p = self.p;
        let mut transcript = col()
            .id("transcript")
            .track_scroll(&self.chat_scroll)
            .overflow_y_scroll()
            .h((height - px(428.)).clamp(px(145.), px(360.)))
            .p_3();
        if self.chat.turns.is_empty() {
            transcript = transcript
                .items_center()
                .justify_center()
                .child(title("What are you exploring?"))
                .child(label("Conversations stay in this window.", p.muted));
        }
        for turn in &self.chat.turns {
            let user = turn["role"] == "user";
            transcript = transcript.child(
                col()
                    .gap_1()
                    .flex_shrink_0()
                    .child(label(
                        if user { "YOU" } else { "OXA" },
                        if user { p.muted } else { p.accent },
                    ))
                    .child(turn["content"].as_str().unwrap_or_default().to_owned()),
            )
        }
        if let Some(prompt) = &self.chat.retry {
            let prompt = prompt.clone();
            transcript = transcript.child(
                row()
                    .child(label("Response interrupted", p.muted))
                    .child(key(p, "Retry", true, cx, move |v, _, cx| {
                        if v.busy.is_none() {
                            v.submit_prompt(prompt.clone(), None, cx);
                        }
                    })),
            );
        }
        let t = &self.chat.timings;
        let speed = t["predicted_per_second"]
            .as_f64()
            .map(|n| format!("{n:.1}"))
            .unwrap_or("—".into());
        let ttft = self
            .chat
            .ttft
            .map(|n| format!("{n} ms"))
            .unwrap_or("—".into());
        let cached = t["cache_n"].as_u64().unwrap_or_default();
        let total = cached.saturating_add(t["prompt_n"].as_u64().unwrap_or_default());
        col()
            .child(panel(p).p_1().child(transcript))
            .child(
                screen(p).p_3().child(
                    row()
                        .flex_wrap()
                        .justify_between()
                        .child(label(format!("TOK/S   {speed}"), p.phosphor))
                        .child(label(format!("TTFT   {ttft}"), CYAN))
                        .child(
                            col()
                                .w(px(180.))
                                .gap_1()
                                .child(label(
                                    format!("KV CACHE   {cached} / {total}"),
                                    NIGHT.secondary,
                                ))
                                .child(meter(cached as f32 / total.max(1) as f32, p.phosphor)),
                        )
                        .child(label(
                            self.chat.timings["mode"]
                                .as_str()
                                .and_then(opt_ins::mode)
                                .map_or_else(|| route_badge(self.selected()), |d| d.title),
                            GREEN,
                        ))
                        .child(key(p, "Explain Speedup", false, cx, |v, _, _| {
                            v.overlay = Some(Overlay::Explain)
                        })),
                ),
            )
            .child(
                row()
                    .child(key(p, "−", false, cx, |v, _, _| {
                        v.temperature = v.temperature.saturating_sub(1)
                    }))
                    .child(format!("T = {:.1}", self.temperature as f32 / 10.))
                    .child(key(p, "+", false, cx, |v, _, _| {
                        v.temperature = (v.temperature + 1).min(20)
                    }))
                    .child(div().flex_1())
                    .child(key(p, "New chat", false, cx, |v, _, _| {
                        if v.busy.is_none() {
                            v.clear_chat()
                        }
                    })),
            )
    }
    pub(crate) fn clear_chat(&mut self) {
        self.chat.clear(&mut self.busy);
    }
    pub(super) fn studio(&self, cx: &Cx) -> Div {
        let p = self.p;
        let sizes = image_resolutions(self.selected());
        let resolution = self.resolution.min(sizes.len() - 1);
        let side = sizes[resolution];
        let preview = screen(p).h(px(270.)).items_center().justify_center();
        let preview = if let Some(png) = &self.png {
            preview.child(img(png.clone()).size_full().object_fit(ObjectFit::Contain))
        } else {
            preview.child(label("IMAGE STUDIO    /    DARKROOM", NIGHT.muted))
        };
        col()
            .child(preview)
            .child(
                row()
                    .flex_wrap()
                    .children(
                        QUALITY
                            .iter()
                            .enumerate()
                            .filter(|(_, mode)| {
                                self.snapshot.as_ref().is_some_and(|s| {
                                    image_route(&s.models, &self.model, mode).is_some()
                                })
                            })
                            .map(|(i, mode)| {
                                key(
                                    p,
                                    opt_ins::mode(mode).map_or(*mode, |d| d.title),
                                    self.quality == i,
                                    cx,
                                    move |v, _, _| v.quality = i,
                                )
                            }),
                    )
                    .child(div().flex_1())
                    .children(sizes.iter().enumerate().map(|(i, s)| {
                        key(p, format!("{s}²"), resolution == i, cx, move |v, _, _| {
                            v.resolution = i
                        })
                    })),
            )
            .child(label(
                format!(
                    "{} MiB per RGBA output buffer · model and working RAM additional{}",
                    side * side * 4 / (1 << 20),
                    if side == 4096 {
                        "   /   Experimental 4K · peak RAM unverified, may take hours"
                    } else {
                        ""
                    }
                ),
                p.secondary,
            ))
            .child(
                row()
                    .child(field(p, &self.source))
                    .child(key(
                        p,
                        self.seed
                            .map(|n| format!("Seed locked · {n}"))
                            .unwrap_or("Lock seed".into()),
                        self.seed.is_some(),
                        cx,
                        |v, _, _| {
                            v.seed = if v.seed.is_some() {
                                None
                            } else {
                                Some(
                                    std::time::SystemTime::now()
                                        .duration_since(std::time::UNIX_EPOCH)
                                        .unwrap_or_default()
                                        .subsec_nanos(),
                                )
                            }
                        },
                    ))
                    .child(key(p, "Export PNG", self.png.is_some(), cx, |v, _, cx| {
                        v.export(cx)
                    })),
            )
    }
    pub(super) fn playground(&self, height: Pixels, cx: &Cx) -> Div {
        let p = self.p;
        let mut page = col().child(
            row()
                .flex_wrap()
                .children(
                    [
                        ("Chat", Mode::Chat),
                        ("Talk", Mode::Talk),
                        ("Create", Mode::Create),
                    ]
                    .map(|(name, mode)| {
                        key(p, name, self.mode == mode, cx, move |v, _, _| {
                            v.select_mode(mode)
                        })
                    }),
                )
                .child(div().flex_1())
                .children(
                    (self.mode == Mode::Chat && self.fleet.master.is_some()).then(|| {
                        key(
                            p,
                            if self.fleet.route_chat {
                                "Chat via Fleet"
                            } else {
                                "Chat via Local"
                            },
                            self.fleet.route_chat,
                            cx,
                            |v, _, _| {
                                if v.busy.is_none() {
                                    v.clear_chat();
                                    v.fleet.route_chat = !v.fleet.route_chat;
                                }
                            },
                        )
                    }),
                )
                .child(self.selector(cx)),
        );
        if self.mode == Mode::Create && self.model.is_empty() {
            let card = panel(p)
                .border_color(rgb(p.accent))
                .child(label("IMAGE STUDIO   /   GET STARTED", p.accent))
                .child(title("Create with FLUX.2 Klein"))
                .child(label(
                    "Generate images locally · 4B Q8_0 · 8.92 GB disk · ~13 GiB RAM",
                    p.secondary,
                ));
            if let Some(t) = &self.transfer
                && t.spec == "flux2-klein"
                && (t.active() || t.phase == Phase::NeedsReload)
            {
                return page.child(card.child(self.transfer_panel(t, false, cx)));
            }
            return page
                .child(card.child(self.pull_button(
                    "Download FLUX.2 Klein".into(),
                    "flux2-klein",
                    cx,
                )))
                .children(
                    self.transfer
                        .as_ref()
                        .filter(|t| t.spec == "flux2-klein")
                        .map(|t| self.transfer_panel(t, false, cx)),
                );
        }
        if self.model.is_empty() {
            page = page.child(label(
                "No compatible model available. Add one in Models, then refresh.",
                p.secondary,
            ))
        }
        let speech_label = if self.selected()["oxe_hints"]["synthetic"] == true {
            "FIXTURE   /   SYNTHETIC SPEECH"
        } else {
            "S2-PRO   /   READ ALOUD"
        };
        let (body, name) = match self.mode {
            Mode::Chat => (self.chat(height, cx), "Send  ↑"),
            Mode::Talk => (
                screen(p)
                    .child(ScopeRing(self.wave.clone()).render())
                    .child(
                        row()
                            .justify_between()
                            .child(label(speech_label, GREEN))
                            .child(label(
                                "Live Talk   ·   Coming with local ASR",
                                NIGHT.secondary,
                            )),
                    ),
                "Read Aloud",
            ),
            Mode::Create => (self.studio(cx), "Develop"),
        };
        page.child(body)
            .child(
                row()
                    .child(field(p, &self.prompt))
                    .child(if self.model.is_empty() {
                        div().child(key(p, "Browse models", true, cx, |v, _, cx| {
                            v.open(Page::Models, cx)
                        }))
                    } else if self.busy.is_some() {
                        muted_key(p, name)
                    } else {
                        div().child(key(p, name, true, cx, |v, w, cx| v.submit(w, cx)))
                    }),
            )
    }
}
