use super::*;

// Installed checkpoints can have any configured alias. Group the variants
// by base ID, and keep the route selection in the normal Playground picker.
fn installed_cards(rows: &[Json], curated: &[Json]) -> Vec<Json> {
    let mut cards = Vec::new();
    for row in rows {
        let Some(id) = row["base_id"].as_str().or_else(|| row["id"].as_str()) else {
            continue;
        };
        if curated.iter().chain(&cards).any(|c| c["id"] == id) {
            continue;
        }
        let resident = row["resident_weight_bytes"]
            .as_u64()
            .map(|b| b.div_ceil(1 << 20));
        cards.push(json!({"id":id,"name":id,"format":row["format"],"kind":row["kind"],
            "estimate":{"resident_mib":resident},
            "summary":if row["residency_mode"] == "streamed-experts" {"Streamed experts"} else {"Resident weights"}
        }));
    }
    cards
}

#[::core::prelude::v1::test]
fn installed_cards_preserve_base_ids_and_include_hidden_routes() {
    let rows = json!([
        {"id":"custom:strict","base_id":"custom","format":"fitq2","resident_weight_bytes":5<<20,"residency_mode":"streamed-experts"},
        {"id":"custom:fast","base_id":"custom","format":"fitq2"},
        {"id":"qwen4-fitq2","format":"fitq2"},
        {"id":"offline","format":"fitq2","advertised":false},
        {"id":"fitq2-gguf"}
    ]);
    let cards = installed_cards(rows.as_array().unwrap(), &[json!({"id":"qwen4-fitq2"})]);
    assert_eq!(cards.len(), 3);
    assert_eq!(cards[1]["id"], "offline");
    assert_eq!(cards[0]["id"], "custom");
    assert_eq!(cards[0]["summary"], "Streamed experts");
    assert_eq!(cards[0]["estimate"]["resident_mib"], 5);
}

impl OxeArcadeView {
    pub(super) fn cartridge(&self, spec: &Json, cx: &Cx) -> Div {
        let p = self.p;
        let Some(id) = spec["id"].as_str() else {
            return div();
        };
        let name = spec["name"].as_str().unwrap_or(id).to_owned();
        let ram = spec["estimate"]["resident_mib"]
            .as_u64()
            .unwrap_or_default()
            .div_ceil(1024);
        let recommended = self.local()["total_memory_bytes"]
            .as_u64()
            .and_then(|bytes| oxe_control::catalog::recommended(bytes >> 30))
            .is_some_and(|preset| preset.id == id);
        let color = if spec["kind"] == "image" {
            MAGENTA
        } else if ram >= 16 {
            CYAN
        } else {
            GREEN
        };

        let matches_base = |base: &str| {
            base.eq_ignore_ascii_case(id)
                || oxe_control::catalog::cartridge(base).is_some_and(|c| c.id == id)
        };
        let installed = self.snapshot.iter().flat_map(|s| &s.models).find(|r| {
            r["base_id"]
                .as_str()
                .or_else(|| r["id"].as_str())
                .is_some_and(matches_base)
        });
        let found = self
            .models()
            .find(|(route, _)| matches_base(self.base_id(route)))
            .map(|(id, mode)| (id.to_owned(), mode));
        let available = self.local()["available_memory_bytes"]
            .as_u64()
            .map(|b| b as f32 / 1073741824.);
        let native = spec["format"] == "fitq2"
            || self
                .snapshot
                .iter()
                .flat_map(|s| &s.models)
                .any(|r| r["format"] == "fitq2" && (r["id"] == id || r["base_id"] == id));
        let fit = match available {
            _ if native && ram == 0 => ("Local text model", color),
            _ if ram == 0 => (
                match kind(spec) {
                    Mode::Create => "Image model",
                    Mode::Talk => "Speech model",
                    Mode::Chat => "Text model",
                },
                color,
            ),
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
            .child(title(name.clone()).text_size(px(18.)))
            .children(recommended.then(|| badge(p, "★ Recommended for your RAM")))
            .children(native.then(|| badge(p, "FITQ 2.0")))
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
                    if spec["format"] == "fitq2" {
                        format!("Resident weights · ≤ {ram} GiB")
                    } else {
                        format!("Estimated model memory · {ram} GiB")
                    },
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
        } else if let Some(row) = installed {
            let base = row["base_id"].as_str().unwrap_or(id);
            let index = self.advertise.as_ref().and_then(|draft| {
                draft
                    .data
                    .models
                    .iter()
                    .position(|m| m.id == base && !m.advertised)
            });
            cart.child(label("Installed locally", p.secondary))
                .children(index.map(|i| {
                    key(p, "Show to clients", true, cx, move |v, _, cx| {
                        if let Some(d) = &mut v.advertise {
                            d.update(i, |m| m.advertised = true);
                        }
                        v.save_advertise(cx);
                    })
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
            muted_key(p, "Inspect")
        } else {
            div().child(key(p, "Inspect", false, cx, |v, _, cx| {
                v.local_setup(false, cx)
            }))
        };
        let mut card = panel(p)
            .child(title("Add a FITQ 2.0 or image model").text_size(px(17.)))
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
                "Local FITQ 2.0 folder, image checkpoint or image repository",
                p.muted,
            ));
        };
        if report["model"]["format"] == "fitq2" {
            let mut info = row().child(badge(p, "FITQ 2.0")).child(label(
                format!(
                    "{} · {} MiB required",
                    report["model"]["architecture"]
                        .as_str()
                        .unwrap_or("Text model"),
                    report["required_bytes"]
                        .as_u64()
                        .unwrap_or_default()
                        .div_ceil(1 << 20)
                ),
                p.secondary,
            ));
            if !busy && self.can_edit_catalog() {
                let action = if report["residency_mode"] == "streamed-experts" {
                    "Register streamed"
                } else {
                    "Register"
                };
                info = info.child(key(p, action, true, cx, |v, _, cx| v.local_setup(true, cx)));
            }
            return card.child(info);
        }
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
            if !busy
                && self.can_edit_catalog()
                && report["local"] == true
                && report["readiness"] == "RunnableNow"
            {
                info = info.child(key(p, "Register", true, cx, |v, _, cx| {
                    v.local_setup(true, cx)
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
        let installed = self
            .snapshot
            .as_ref()
            .map_or(&[][..], |s| s.models.as_slice());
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
        let mut local = installed_cards(installed, specs);
        local.extend_from_slice(specs);
        if installed.is_empty() {
            grid = grid.child(title("Starter Models").text_size(px(18.)));
            let recommended = self.local()["total_memory_bytes"]
                .as_u64()
                .and_then(|bytes| oxe_control::catalog::recommended(bytes >> 30));
            local.sort_by_key(|spec| !recommended.is_some_and(|preset| spec["id"] == preset.id));
        }
        for (i, chunk) in local.chunks(2).enumerate() {
            grid = grid.child(row().items_stretch().flex_wrap().children(
                chunk.iter().enumerate().map(|(n, spec)| {
                    div()
                        .id(("cartridge", 2 * i + n))
                        .min_w(px(275.))
                        .flex_1()
                        .child(self.cartridge(spec, cx))
                }),
            ));
        }
        let mut page = col()
            .children(self.start_local_button(cx))
            .children(self.catalog_notice().map(|text| label(text, AMBER)));
        let grid = if installed.is_empty() {
            page = page.child(grid);
            if self.snapshot.as_ref().is_some_and(|s| s.advertise_config) {
                page = page.child(key(
                    p,
                    if self.advertise_open {
                        "Advertise to Clients ▴"
                    } else {
                        "Advertise to Clients ▾"
                    },
                    false,
                    cx,
                    |v, _, _| {
                        v.advertise_open = !v.advertise_open;
                    },
                ));
            }
            None
        } else {
            Some(grid)
        };
        page = page
            .children(
                (!installed.is_empty() || self.advertise_open)
                    .then(|| self.advertise_board(cx))
                    .flatten(),
            )
            .children(self.unload_button("Release memory", cx).map(|button| {
                panel(p).child(
                    row()
                        .justify_between()
                        .child(label(
                            self.local()["active_model"]
                                .as_str()
                                .unwrap_or("Parked workers")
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
                                    if self.busy.is_some()
                                        || self.downloads_active()
                                        || (!dry && !self.can_edit_catalog())
                                    {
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
            );
        page.children(grid)
    }
}
