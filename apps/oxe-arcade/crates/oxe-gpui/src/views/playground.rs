use super::*;

fn copy_text(turn: &Json) -> Option<&str> {
    ["content", "reasoning_content"]
        .into_iter()
        .find_map(|key| turn[key].as_str().filter(|s| !s.is_empty()))
}

#[cfg(test)]
#[test]
fn copy_prefers_the_answer_and_preserves_reasoning_only_turns() {
    assert_eq!(
        copy_text(&json!({"content":"", "reasoning_content":""})),
        None
    );
    assert_eq!(
        copy_text(&json!({"content":"", "reasoning_content":"why"})),
        Some("why")
    );
    assert_eq!(
        copy_text(&json!({"content":"yes", "reasoning_content":"why"})),
        Some("yes")
    );
}

impl OxeArcadeView {
    pub(super) fn chat(&self, height: Pixels, cx: &Cx) -> Div {
        let p = self.p;
        let mut transcript = col()
            .id("transcript")
            .track_scroll(&self.chat_scroll)
            .overflow_y_scroll()
            .flex_1()
            .min_h(px(160.))
            .p_3();
        if self.chat.turns.is_empty() {
            transcript = transcript
                .items_center()
                .justify_center()
                .child(title("What are you exploring?"))
                .child(label("Conversations stay in this window.", p.muted));
        }
        for (index, turn) in self.chat.turns.iter().enumerate() {
            let user = turn["role"] == "user";
            transcript = transcript.child(
                col()
                    .gap_1()
                    .flex_shrink_0()
                    .child(
                        row()
                            .justify_between()
                            .child(label(
                                if user { "YOU" } else { "OXA" },
                                if user { p.muted } else { p.accent },
                            ))
                            .children(
                                (turn["interrupted"] == true).then(|| label("Interrupted", AMBER)),
                            )
                            .children(copy_text(turn).map(|_| {
                                key_id(
                                    p,
                                    ("copy-turn", index),
                                    "Copy",
                                    false,
                                    cx,
                                    move |v, _, cx| {
                                        if let Some(text) =
                                            v.chat.turns.get(index).and_then(copy_text)
                                        {
                                            cx.write_to_clipboard(ClipboardItem::new_string(
                                                text.to_owned(),
                                            ));
                                            v.note = "Copied".into();
                                        }
                                    },
                                )
                                .py_1()
                                .text_size(px(12.))
                            })),
                    )
                    .children(
                        turn["reasoning_content"]
                            .as_str()
                            .filter(|s| !s.is_empty())
                            .map(|s| {
                                col()
                                    .text_color(rgb(p.muted))
                                    .child(label("Thinking", p.muted))
                                    .child(s.to_owned())
                            }),
                    )
                    .child(turn["content"].as_str().unwrap_or_default().to_owned()),
            )
        }
        if self.chat.retry.is_some() {
            transcript = transcript.child(row().child(label("Response interrupted", AMBER)).child(
                if self.can_submit() {
                    div().child(key(p, "Retry", true, cx, |v, _, cx| {
                        if v.can_submit()
                            && let Some(prompt) = v.chat.take_retry()
                        {
                            v.submit_prompt(prompt, None, cx);
                        }
                    }))
                } else {
                    muted_key(p, "Retry")
                },
            ));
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
        let base = self.base_id(&self.model);
        let tiers = row()
            .flex_wrap()
            .children(opt_ins::MODES.iter().filter_map(|d| {
                let route = self.snapshot.as_ref()?.models.iter().find(|r| {
                    r["kind"] == "text"
                        && r["advertised"] != false
                        && r["base_id"] == base
                        && r["mode"] == d.id
                })?;
                let id = route["id"].as_str()?.to_owned();
                Some(
                    row()
                        .child(pill_id(
                            p,
                            d.id,
                            d.title.to_owned(),
                            id == self.model,
                            cx,
                            move |v, _, _| v.switch_model(id.clone(), Mode::Chat),
                        ))
                        .children(
                            (route["reload_on_switch"] == true)
                                .then(|| label(opt_ins::switch_label(true), p.muted)),
                        ),
                )
            }))
            .child(div().flex_1())
            .child(label(
                format!("{} / 32 turns", self.chat.turns.len() / 2),
                p.muted,
            ))
            .child(pill(p, "Thinking".into(), self.thinking, cx, |v, _, _| {
                v.thinking = !v.thinking
            }));
        col()
            .gap_2()
            .child(tiers)
            .children(self.cockpit.as_ref().map(|c| {
                col()
                    .child(label(c.verification.clone(), p.secondary))
                    .children(c.acceptance.map(|v| meter(v, CYAN)))
            }))
            .children(
                self.selected()["mode"]
                    .as_str()
                    .and_then(opt_ins::mode)
                    .map(|d| label(format!("{} · {}", d.benefit, d.downside), p.secondary)),
            )
            .child(
                panel(p)
                    .p_1()
                    .h((height - px(460.)).max(px(170.)))
                    .child(transcript),
            )
            .child(
                screen(p).p_3().child(
                    row()
                        .flex_wrap()
                        .justify_between()
                        .child(label(format!("Speed   {speed} tokens/s"), p.phosphor))
                        .child(label(format!("First token   {ttft}"), CYAN))
                        .child(
                            col()
                                .w(px(180.))
                                .gap_1()
                                .child(label(
                                    format!("Reused   {cached} / {total} tokens"),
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
                    .child(format!("Creativity   {:.1}", self.temperature as f32 / 10.))
                    .child(key(p, "+", false, cx, |v, _, _| {
                        v.temperature = (v.temperature + 1).min(20)
                    }))
                    .child(div().flex_1())
                    .child(key(p, "New chat", false, cx, |v, _, _| {
                        if !v.generating() {
                            v.clear_chat();
                            v.reset_composer = true;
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
        let preview = if let Some(png) = self.studio_state.preview.as_ref().or(self.png.as_ref()) {
            preview.child(img(png.clone()).size_full().object_fit(ObjectFit::Contain))
        } else {
            preview.child(label("Your image will appear here", NIGHT.muted))
        };
        let studio = &self.studio_state;
        let editing = !studio.sources.is_empty();
        let masked = studio.mask.is_some();
        let mode = self.image_mode;
        let caps = &self.selected()["capabilities"];
        let size = self.image_size();
        let steps = image_steps(self.selected(), mode, editing, &size, studio.sampling);
        let mut page = col()
            .child(preview)
            .children(
                (!self.render_info.is_empty())
                    .then(|| label(self.render_info.clone(), p.secondary)),
            )
            .child(
                row()
                    .flex_wrap()
                    .children(
                        IMAGE_MODES
                            .into_iter()
                            .filter(|mode| {
                                self.snapshot.as_ref().is_some_and(|s| {
                                    image_route(&s.models, &self.model, mode).is_some()
                                })
                            })
                            .map(|mode| {
                                key(
                                    p,
                                    image_mode_title(mode),
                                    self.image_mode == mode,
                                    cx,
                                    move |v, _, _| {
                                        v.image_mode = mode;
                                    },
                                )
                            }),
                    )
                    .children(steps.map(|steps| label(format!("{steps} steps"), p.secondary))),
            )
            .children(
                (mode != "strict" && caps["quality_steps"].is_object()).then(|| {
                    row()
                        .flex_wrap()
                        .child(label("Quality", p.secondary))
                        .children(
                            ["Auto", "Low (6)", "Medium (8)", "High (12)"]
                                .into_iter()
                                .enumerate()
                                .map(|(i, name)| {
                                    key(p, name, studio.sampling == i, cx, move |v, _, _| {
                                        v.studio_state.sampling = i;
                                    })
                                }),
                        )
                }),
            )
            .child({
                let row = row().flex_wrap().child(label("Image size", p.secondary));
                if masked {
                    row.child(label("Match Canvas size", p.text))
                } else {
                    row.children(editing.then(|| {
                        key(p, "Match Canvas size", self.aspect == 0, cx, |v, _, _| {
                            v.aspect = 0
                        })
                    }))
                    .children(
                        sizes
                            .iter()
                            .enumerate()
                            .filter(|_| !editing)
                            .map(|(i, side)| {
                                key(
                                    p,
                                    format!("{side} × {side} px"),
                                    self.aspect == 0 && resolution == i,
                                    cx,
                                    move |v, _, _| {
                                        v.aspect = 0;
                                        v.resolution = i;
                                    },
                                )
                            }),
                    )
                    .children(
                        ASPECTS
                            .into_iter()
                            .enumerate()
                            .skip(if editing { 1 } else { 2 })
                            .filter(|(_, ratio)| {
                                caps["presets"]
                                    .as_array()
                                    .is_none_or(|list| list.iter().any(|v| v == *ratio))
                            })
                            .map(|(i, ratio)| {
                                key(p, ratio, self.aspect == i, cx, move |v, _, _| v.aspect = i)
                            }),
                    )
                }
            })
            .children((self.aspect == 0 && !editing && side == 4096).then(|| {
                label(
                    "Experimental 4K · peak RAM unverified, may take hours",
                    p.secondary,
                )
            }))
            .child({
                let row = row().flex_wrap().child(label("Output format", p.secondary));
                if masked {
                    row.child(label("PNG required with a mask", p.text))
                } else {
                    row.children([("PNG", false), ("JPEG", true)].map(|(name, jpeg)| {
                        key(p, name, studio.jpeg == jpeg, cx, move |v, _, _| {
                            v.studio_state.jpeg = jpeg
                        })
                    }))
                }
            })
            .child(
                row()
                    .flex_wrap()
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
                    .children(
                        self.png
                            .is_some()
                            .then(|| key(p, "Export image", false, cx, |v, _, cx| v.export(cx))),
                    )
                    .child(if self.generating() {
                        muted_key(p, "Clear studio")
                    } else {
                        div().child(key(p, "Clear studio", false, cx, |v, _, _| {
                            v.png = None;
                            v.studio_state = Studio::default();
                            v.seed = None;
                            v.aspect = 0;
                            v.resolution = 0;
                            v.render_info.clear();
                            v.reset_composer = true;
                        }))
                    }),
            );
        if let Some(d) = opt_ins::IMAGE_MODES
            .iter()
            .find(|d| d.id == self.image_mode)
        {
            page = page.child(label(
                format!("{} · {}", d.benefit, d.downside),
                p.secondary,
            ));
        }
        if self.busy == Some("Developing")
            && let Some((k, n)) = studio.progress
        {
            page = page
                .child(label(format!("Denoising {k}/{n}"), p.accent))
                .child(
                    div().w_full().h(px(5.)).bg(rgb(p.line)).child(
                        div()
                            .h_full()
                            .w(relative(k as f32 / n as f32))
                            .bg(rgb(p.accent)),
                    ),
                );
        }
        if let Some(caption) = &studio.caption {
            page = page.child(key(p, "Expanded prompt", studio.expanded, cx, |v, _, _| {
                v.studio_state.expanded = !v.studio_state.expanded
            }));
            if studio.expanded {
                page = page.child(
                    div()
                        .text_sm()
                        .text_color(rgb(p.secondary))
                        .child(caption.clone()),
                )
            }
        }
        if self.supports_magic() {
            let ready = self.magic_ready();
            page =
                page.child(
                    row()
                        .flex_wrap()
                        .child(label("Magic Prompt", p.secondary))
                        .children(["Off", "Auto", "On"].into_iter().enumerate().map(
                            |(i, name)| {
                                if !ready && i != 0 {
                                    muted_key(p, name)
                                } else {
                                    div().child(key(
                                        p,
                                        name,
                                        i == if ready { studio.magic } else { 0 },
                                        cx,
                                        move |v, _, _| {
                                            v.studio_state.magic = i;
                                        },
                                    ))
                                }
                            },
                        )),
                );
            if !ready {
                page = page.child(
                    row().flex_wrap()
                        .child(label("Magic Prompt needs an advertised local Exact text model to expand prompts.", p.secondary))
                        .child(key(p, "Models", false, cx, |v, _, cx| v.open(Page::Models, cx))),
                );
            }
        }
        if !self.supports_edit() && self.selected()["kind"] == "image" {
            let name = if self.model.starts_with("flux2-klein") {
                "FLUX.2 Klein"
            } else {
                "This model"
            };
            page = page.child(label(
                format!("{name} generates new images from text. Add Ideogram 4.6 in Models to edit or inpaint existing images."),
                p.secondary,
            ));
        }
        if self.supports_edit() || editing {
            let mut strip = row().flex_wrap();
            for (i, source) in studio.sources.iter().enumerate() {
                let mut cell = row().child(label(
                    if i == 0 {
                        "Canvas (Image 1)".into()
                    } else {
                        format!("Reference {}", i + 1)
                    },
                    p.secondary,
                ));
                cell = match source {
                    Source::File(file) => cell.child(label(
                        file.file_name()
                            .unwrap_or_default()
                            .to_string_lossy()
                            .chars()
                            .take(20)
                            .collect::<String>(),
                        p.secondary,
                    )),
                    Source::Generated(image) => cell.child(
                        img(image.clone())
                            .size(px(40.))
                            .object_fit(ObjectFit::Contain),
                    ),
                };
                if i > 0 {
                    cell = cell.child(key_id(
                        p,
                        ("earlier", i),
                        "←",
                        false,
                        cx,
                        move |v, _, _| v.studio_state.earlier(i),
                    ))
                }
                strip = strip.child(cell.child(key_id(
                    p,
                    ("remove", i),
                    "×",
                    false,
                    cx,
                    move |v, _, _| {
                        v.studio_state.remove(i);
                        if v.studio_state.sources.is_empty() && v.aspect == 1 {
                            v.aspect = 0;
                        }
                    },
                )));
            }
            if studio.sources.len() < reference_limit(self.selected()) {
                strip = strip.child(key(
                    p,
                    if editing {
                        "+ Add Style/Subject Reference"
                    } else {
                        "+ Edit or Reference Image"
                    },
                    false,
                    cx,
                    |v, _, cx| {
                        let model = v.model.clone();
                        let paths = cx.prompt_for_paths(PathPromptOptions {
                            files: true,
                            directories: false,
                            multiple: false,
                            prompt: Some("Choose PNG or JPEG".into()),
                        });
                        cx.spawn(async move |this, cx| {
                            if let Ok(Ok(Some(paths))) = paths.await
                                && let Some(file) = paths.into_iter().next()
                            {
                                let _ = this.update(cx, |v, cx| {
                                    if v.model == model
                                        && v.studio_state.sources.len()
                                            < reference_limit(v.selected())
                                    {
                                        if v.studio_state.sources.is_empty() {
                                            v.aspect = 0
                                        }
                                        v.studio_state.sources.push(Source::File(file));
                                        cx.notify();
                                    }
                                });
                            }
                        })
                        .detach();
                    },
                ));
            }
            page = page.child(strip);
            if editing && (self.supports_edit() || masked) {
                let mut tools = row().flex_wrap().child(key(
                    p,
                    if studio.mask.is_some() {
                        "Replace mask"
                    } else {
                        "+ PNG mask"
                    },
                    false,
                    cx,
                    |v, _, cx| {
                        let model = v.model.clone();
                        let paths = cx.prompt_for_paths(PathPromptOptions {
                            files: true,
                            directories: false,
                            multiple: false,
                            prompt: Some("Choose a PNG mask for Canvas (Image 1)".into()),
                        });
                        cx.spawn(async move |this, cx| {
                            if let Ok(Ok(Some(paths))) = paths.await
                                && let Some(file) = paths.into_iter().next()
                            {
                                let _ = this.update(cx, |v, cx| {
                                    if v.model == model && !v.studio_state.sources.is_empty() {
                                        v.studio_state.mask = Some(file);
                                        v.aspect = 0;
                                        cx.notify();
                                    }
                                });
                            }
                        })
                        .detach();
                    },
                ));
                if let Some(mask) = &studio.mask {
                    tools = tools
                        .child(
                            img(mask.clone())
                                .size(px(64.))
                                .bg(rgb(CYAN))
                                .object_fit(ObjectFit::Contain),
                        )
                        .child(label(
                            if studio.luma {
                                "White pixels edit the canvas"
                            } else {
                                "Transparent pixels edit the canvas"
                            },
                            p.secondary,
                        ))
                        .child(label(
                            mask.file_name()
                                .unwrap_or_default()
                                .to_string_lossy()
                                .into_owned(),
                            p.secondary,
                        ))
                        .child(key(p, "Remove mask", false, cx, |v, _, _| {
                            v.studio_state.mask = None
                        }));
                }
                page = page.child(tools).children(masked.then(|| {
                    row()
                        .flex_wrap()
                        .child(label("Mask mode", p.secondary))
                        .children(
                            [
                                ("Transparent hole (Alpha)", false),
                                ("Black & White (Luma)", true),
                            ]
                            .map(|(name, luma)| {
                                key(p, name, studio.luma == luma, cx, move |v, _, _| {
                                    v.studio_state.luma = luma
                                })
                            }),
                        )
                }));
            }
            if self.supports_edit() && !studio.history.is_empty() {
                page = page
                    .child(label("Edit history · newest first", p.secondary))
                    .child(
                        row()
                            .flex_wrap()
                            .children(studio.history.iter().enumerate().map(|(i, image)| {
                                col()
                                    .items_center()
                                    .child(
                                        img(image.clone())
                                            .size(px(64.))
                                            .object_fit(ObjectFit::Contain),
                                    )
                                    .child(key_id(
                                        p,
                                        ("reuse", i),
                                        "Use as Canvas (Image 1)",
                                        false,
                                        cx,
                                        move |v, _, _| {
                                            v.studio_state.reuse(i);
                                            v.aspect = 0;
                                        },
                                    ))
                            })),
                    );
            }
        }
        page
    }
    pub(super) fn playground(&self, height: Pixels, cx: &Cx) -> Div {
        let p = self.p;
        let mut page = col().children(self.start_local_button(cx)).child(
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
        if self.mode == Mode::Create
            && self.model.is_empty()
            && self.png.is_none()
            && self.studio_state.sources.is_empty()
        {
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
            Mode::Create => (
                self.studio(cx),
                if self.studio_state.sources.is_empty() {
                    "Generate image"
                } else {
                    "Apply edit"
                },
            ),
        };
        page.child(body).child(
            row()
                .child(
                    div()
                        .flex_1()
                        .min_w_0()
                        .child(gpui_component::input::Textarea::new(&self.prompt)),
                )
                .child(if self.model.is_empty() {
                    div().child(key(p, "Browse models", true, cx, |v, _, cx| {
                        v.open(Page::Models, cx)
                    }))
                } else if self.generating() {
                    div().child(
                        key_id(p, "stop-composer", "Stop", true, cx, |v, _, _| v.stop())
                            .border_color(rgb(RED)),
                    )
                } else if !self.can_submit() {
                    muted_key(p, name)
                } else {
                    div().child(key(p, name, true, cx, |v, w, cx| v.submit(w, cx)))
                }),
        )
    }
}
