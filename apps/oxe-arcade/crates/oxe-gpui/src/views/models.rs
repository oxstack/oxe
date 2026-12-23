use super::*;

impl OxeArcadeView {
    pub(super) fn cartridge(&self, i: usize, spec: &Json, cx: &Cx) -> Div {
        let p = self.p;
        let Some(id) = spec["id"].as_str() else {
            return div();
        };
        let name = spec["name"].as_str().unwrap_or(id).to_owned();
        let ram = spec["estimate"]["resident_mib"]
            .as_u64()
            .unwrap_or_default()
            .div_ceil(1024);
        let color = if spec["kind"] == "image" {
            MAGENTA
        } else if ram >= 16 {
            CYAN
        } else {
            GREEN
        };

        let found = self
            .models()
            .find(|(s, mode)| {
                if id == "flux2-klein" {
                    *mode == Mode::Create
                        && oxe_control::catalog::cartridge(s).is_some_and(|c| c.id == id)
                } else if spec["kind"] == "image" {
                    *mode == Mode::Create && s.to_lowercase().contains(id)
                } else {
                    *mode == Mode::Chat && self.base_id(s).eq_ignore_ascii_case(id)
                }
            })
            .map(|(s, m)| (s.to_owned(), m));
        let available = self.local()["available_memory_bytes"]
            .as_u64()
            .map(|b| b as f32 / 1073741824.);
        let fit = match available {
            _ if ram == 0 => ("Image model", color),
            _ if self.snapshot.as_ref().is_some_and(|s| s.control.is_some()) => {
                let fit = self
                    .snapshot
                    .iter()
                    .flat_map(|s| s.models.iter().chain(&s.curated))
                    .find(|row| row["id"] == id || row["base_id"] == id)
                    .and_then(|row| row["fit"].as_str());
                match fit {
                    Some("FitsComfortably") => ("Fits available RAM", GREEN),
                    Some("FitsSmallerContext") => ("Fits with shorter context", AMBER),
                    Some("SwapActiveModel") => ("Unload active model first", AMBER),
                    Some("ExceedsMemory") => ("Full residency exceeds RAM", AMBER),
                    _ => ("Check available RAM", p.muted),
                }
            }
            _ if id == "qwen4-gsq-q3-k-xxs" => ("Check available RAM", p.muted),
            Some(g) if g >= ram as f32 => ("Fits available RAM", GREEN),
            Some(_) => ("Check available RAM", AMBER),
            None => ("Fit unknown", NIGHT.muted),
        };
        let active = self
            .transfer
            .as_ref()
            .filter(|t| t.active() && t.spec == id);
        let mut cart = panel(p)
            .min_w_0()
            .flex_1()
            .border_t_4()
            .border_color(rgb(if active.is_some() { p.accent } else { color }))
            .child(
                row()
                    .justify_between()
                    .child(label(format!("MODEL   /   0{}", i + 1), p.muted))
                    .child(row().gap_1().children(
                        (0..8).map(|_| div().w(px(3.)).h(px(14.)).bg(rgb(p.line)).rounded_sm()),
                    ))
                    .child(div().w(px(26.)).h(px(9.)).bg(rgb(p.canvas)).rounded_sm()),
            )
            .child(title(name.clone()).text_size(px(18.)))
            .child(row().child(led(fit.1)).child(label(fit.0, p.secondary)))
            .children(
                self.snapshot
                    .iter()
                    .flat_map(|s| &s.models)
                    .find(|r| r["id"] == id || r["base_id"] == id)
                    .and_then(stq_badge)
                    .map(|s| label(s, p.secondary)),
            );
        if ram > 0 {
            cart = cart
                .child(
                    row()
                        .rounded_md()
                        .bg(rgb(p.raised))
                        .px_2()
                        .py_1()
                        .child(label(
                            spec["summary"].as_str().unwrap_or("Local model").to_owned(),
                            p.secondary,
                        )),
                )
                .child(meter(available.unwrap_or_default() / ram as f32, color))
                .child(label(
                    format!("Estimated model memory · {ram} GiB"),
                    p.muted,
                ))
        }
        if let Some(t) = active {
            return cart.child(self.transfer_panel(t, true, cx));
        }
        if let Some((model, mode)) = found {
            cart.child(key(p, format!("Open {name}"), true, cx, move |v, _, cx| {
                v.switch_model(model.clone(), mode);
                v.open(Page::Playground, cx)
            }))
        } else if self
            .transfer
            .as_ref()
            .is_some_and(|t| t.spec == id && t.phase == Phase::NeedsReload)
        {
            cart.child(label("Installed locally · Reload catalog", p.secondary))
        } else if let Some(pull) = spec["pull_spec"].as_str() {
            cart.child(self.pull_button(format!("Download {name}"), pull, cx))
        } else {
            cart.child(label(
                if spec["kind"] == "image" {
                    "Inspect the local folder below to add it."
                } else {
                    "Register a local model folder in Terminal."
                },
                p.muted,
            ))
        }
    }
    pub(super) fn image_card(&self, cx: &Cx) -> Div {
        let p = self.p;
        let busy = self.transfer.as_ref().is_some_and(ActivePull::active);
        let inspect = if busy || self.image_pending {
            muted_key(p, "Inspect Image")
        } else {
            div().child(key(p, "Inspect Image", false, cx, |v, _, cx| {
                v.image_setup(false, cx)
            }))
        };
        let mut card = panel(p)
            .child(title("Add / Inspect Image Model").text_size(px(17.)))
            .child(row().child(field(p, &self.image_pointer)).child(inspect));
        if self.image_pending {
            return card.child(label("Working…", p.secondary));
        }
        let Some((source, report)) = self
            .image_result
            .as_ref()
            .filter(|(source, _)| source == self.image_pointer.read(cx).value().trim())
        else {
            return card.child(label(
                "Local checkpoint or Hugging Face repository · headers only",
                p.muted,
            ));
        };
        if let Some(family) = report["family"].as_str() {
            let badge = |text: String| {
                label(text, p.accent)
                    .px_2()
                    .py_1()
                    .rounded_md()
                    .bg(rgb(p.raised))
            };
            let mut info = row()
                .child(badge(
                    match report["variant"].as_str().unwrap_or(family) {
                        "Klein4B" | "Flux2Klein" => "FLUX.2 Klein",
                        "Ideogram46" | "Ideogram" => "Ideogram 4.6",
                        "ZImageTurbo" => "Z-Image Turbo",
                        "ZImage" => "Z-Image",
                        "QwenImage" => "Qwen Image",
                        "QwenImageEdit" => "Qwen Image Edit",
                        "Flux1" => "FLUX.1",
                        "Schnell" => "FLUX.1 Schnell",
                        "Dev" => "FLUX.1 Dev",
                        "Kontext" => "FLUX.1 Kontext",
                        "FLUX.2 Dev" => "FLUX.2 Dev",
                        "Chroma1-HD" => "Chroma HD",
                        _ => "Check model version",
                    }
                    .into(),
                ))
                .child(badge(
                    opt_ins::image_readiness_label(
                        report["readiness"].as_str().unwrap_or_default(),
                    )
                    .into(),
                ))
                .child(label(
                    format!("~{} GiB RAM", report["recommended_ram_gib"]),
                    p.text,
                ));
            if !busy && report["local"] == true && report["readiness"] == "RunnableNow" {
                info = info.child(key(p, "Register", true, cx, |v, _, cx| {
                    v.image_setup(true, cx)
                }));
            }
            card = card.child(info);
        }
        if report["local"] != true
            && (report["family"] == "Flux2Klein" || source.contains("unsloth/FLUX.2-klein-4B-GGUF"))
        {
            if self
                .models()
                .any(|(id, m)| m == Mode::Create && id == "flux2-klein")
            {
                return card.child(key(p, "Open in Image Studio", true, cx, |v, _, cx| {
                    v.switch_model("flux2-klein".into(), Mode::Create);
                    v.open(Page::Playground, cx);
                }));
            }
            return card
                .child(label(
                    "Download the model and its required files · 8.92 GB",
                    p.secondary,
                ))
                .child(div().id("inspect-klein").child(self.pull_button(
                    "Download FLUX.2 Klein".into(),
                    "flux2-klein",
                    cx,
                )));
        }
        if report["local"] == false && report["readiness"] == "NeedsSetup" {
            card=card.child(label("Download this checkpoint and its companions locally, then inspect the local path to register.",p.secondary));
        }
        card.child(label(
            report["next_step"].as_str().unwrap_or_default().to_owned(),
            p.secondary,
        ))
    }
    pub(super) fn cartridges(&self, cx: &Cx) -> Div {
        let p = self.p;
        let mut grid = col();
        let offline;
        let specs = if let Some(s) = self
            .snapshot
            .as_ref()
            .filter(|s| s.curated.iter().any(|r| r["summary"].is_string()))
        {
            &s.curated
        } else {
            offline = CATALOG.iter().map(|c| json!(c)).collect::<Vec<_>>();
            &offline
        };
        for (i, chunk) in specs.chunks(2).enumerate() {
            grid = grid.child(row().items_stretch().flex_wrap().children(
                chunk.iter().enumerate().map(|(n, spec)| {
                    div()
                        .id(("cartridge", 2 * i + n))
                        .min_w(px(275.))
                        .flex_1()
                        .child(self.cartridge(2 * i + n, spec, cx))
                }),
            ));
        }
        col()
            .children(self.advertise_board(cx))
            .children(self.unload_button("Unload", cx).map(|button| {
                panel(p).child(
                    row()
                        .justify_between()
                        .child(label(
                            self.local()["active_model"]
                                .as_str()
                                .unwrap_or("Model")
                                .to_owned(),
                            p.text,
                        ))
                        .child(button),
                )
            }))
            .children(
                self.transfer
                    .as_ref()
                    .map(|t| self.transfer_panel(t, false, cx)),
            )
            .child(self.image_card(cx))
            .child(
                panel(p)
                    .child(
                        row()
                            .child(title("Download a model").text_size(px(17.)))
                            .child(field(p, &self.hub))
                            .children([("Inspect", true), ("Download", false)].map(
                                |(name, dry)| {
                                    if self.busy.is_some() {
                                        let active = self.transfer.as_ref().filter(|t| {
                                            t.active() && t.spec.starts_with("hf:") && t.dry == dry
                                        });
                                        return muted_key(
                                            p,
                                            active.map_or(name, ActivePull::label),
                                        );
                                    }
                                    div().child(key(p, name, false, cx, move |v, _, cx| {
                                        if let Some(spec) = client::hf_spec(&v.hub.read(cx).value())
                                        {
                                            v.pull(spec, dry, cx)
                                        } else {
                                            v.note =
                                                "Enter a Hugging Face repository or main file URL."
                                                    .into()
                                        }
                                    }))
                                },
                            )),
                    )
                    .children(
                        self.transfer
                            .as_ref()
                            .filter(|t| t.active() && t.spec.starts_with("hf:"))
                            .map(|t| self.transfer_panel(t, true, cx)),
                    )
                    .children(
                        self.snapshot
                            .iter()
                            .filter_map(|s| s.jobs.as_array())
                            .flatten()
                            .take(32)
                            .map(|j| {
                                label(
                                    format!(
                                        "Engine download · {} · {} · {} MiB",
                                        j["model"].as_str().unwrap_or("—"),
                                        j["state"].as_str().unwrap_or("—"),
                                        j["downloaded"].as_u64().unwrap_or_default() >> 20
                                    ),
                                    p.secondary,
                                )
                            }),
                    ),
            )
            .child(grid)
    }
}
