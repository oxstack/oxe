use super::*;

impl OxeArcadeView {
    pub(super) fn pair(&self, cx: &Cx) -> Div {
        let p = self.p;
        let f = &self.fleet;
        let mut modal = col().child(title("Pair Computer"));
        if f.agent.is_none() && !f.stopping {
            modal = modal.child(
                row()
                    .child(key(p, "Host a Fleet", !f.joining, cx, |v, _, _| {
                        v.fleet.joining = false;
                        v.fleet.status = "";
                    }))
                    .child(key(p, "Join a Fleet", f.joining, cx, |v, _, _| {
                        v.fleet.joining = true;
                        v.fleet.status = "";
                    })),
            );
            if f.joining {
                modal = modal
                    .child(label("MASTER ADDRESS", p.secondary))
                    .child(row().child(field(p, &self.mesh)));
                if self.mesh.read(cx).value().trim().starts_with("http://") {
                    modal = modal
                        .child(label(
                            "HTTP sends the key in clear text. Use a trusted network.",
                            p.secondary,
                        ))
                        .child(label("MASTER MESH ID", p.secondary))
                        .child(row().child(field(p, &self.peer)));
                }
                modal = modal
                    .child(label("JOIN KEY", p.secondary))
                    .child(row().child(field(p, &self.join_key)))
                    .child(key(p, "▶ Connect to Fleet", true, cx, |v, w, cx| {
                        v.start_fleet(true, w, cx)
                    }));
            } else {
                modal = modal
                    .child("Share this computer’s address and Join Key privately with your other computer.")
                    .child(key(p, "Start as Fleet Master", true, cx, |v,w,cx| {
                        v.start_fleet(false,w,cx)
                    }));
            }
        } else if let Some(addr) = &f.address {
            modal = modal
                .child(title("Copy Pairing Details").text_size(px(18.)))
                .child(key(
                    p,
                    "Copy Private Invite (includes Join Key)",
                    true,
                    cx,
                    |v, _, cx| {
                        if let Some(addr) = &v.fleet.address {
                            v.fleet.status = match crate::fleet::copy_key() {
                                Ok(key) => {
                                    cx.write_to_clipboard(ClipboardItem::new_string(format!(
                                        "oxe-pair-v1 {addr} {key}"
                                    )));
                                    "Invite copied · Share privately"
                                }
                                Err(e) => e,
                            };
                        }
                    },
                ))
                .child(label("1   MASTER ADDRESS", p.secondary))
                .child(label(addr.clone(), p.text))
                .child(key(p, "Copy Address", false, cx, |v, _, cx| {
                    if let Some(addr) = &v.fleet.address {
                        cx.write_to_clipboard(ClipboardItem::new_string(addr.clone()));
                        v.fleet.status = "Address copied";
                    }
                }))
                .child(label("2   JOIN KEY", p.secondary))
                .child(row().child("•••• •••• •••• ••••").child(key(
                    p,
                    "Copy Join Key",
                    false,
                    cx,
                    |v, _, cx| {
                        v.fleet.status = match crate::fleet::copy_key() {
                            Ok(secret) => {
                                cx.write_to_clipboard(ClipboardItem::new_string(secret));
                                "Join Key copied · Share privately"
                            }
                            Err(e) => e,
                        };
                    },
                )));
        }
        if f.agent.is_some() {
            modal = modal.child(key(p, "Disconnect", false, cx, |v, _, cx| v.disconnect(cx)));
        }
        modal.child(label(f.status, p.secondary))
    }
    pub(super) fn model_list(&self, cx: &Cx) -> Div {
        let mut list = col().child(title("Select model"));
        let mut count = 0;
        for (id, mode) in self.models() {
            if self.page == Page::Playground && self.mode != mode {
                continue;
            }
            count += 1;
            let name = id.to_owned();
            list = list.child(key_id(
                self.p,
                ("model-selector", count as usize),
                if mode == Mode::Chat {
                    let row = self
                        .snapshot
                        .iter()
                        .flat_map(|s| &s.models)
                        .find(|r| r["id"] == id)
                        .unwrap_or(&Json::Null);
                    let mut text = format!("{name}  ·  {}", route_badge(row));
                    let format = format_name(row).map(str::to_owned).or_else(|| {
                        self.advertise
                            .as_ref()?
                            .original
                            .models
                            .iter()
                            .find(|m| row["base_id"] == m.id || m.id == id)?
                            .fitq
                            .as_ref()
                            .map(|f| f.format.to_ascii_uppercase())
                    });
                    if let Some(f) = format {
                        text.push_str(&format!("  ·  {f}"));
                    }
                    if let Some(n) = row["required_available_bytes"].as_u64() {
                        text.push_str(&format!("  ·  {:.1} GiB RAM", n as f64 / 1_073_741_824.));
                    }
                    if let Some(badge) = stq_badge(row) {
                        text.push_str("  ·  ");
                        text.push_str(&badge);
                    }
                    text
                } else {
                    name.clone()
                },
                id == self.model,
                cx,
                move |v, _, _| {
                    v.switch_model(name.clone(), mode);
                    v.overlay = None;
                },
            ))
        }
        if count == 0 {
            list = list.child("No compatible models in the current catalog.")
        }
        list
    }
    pub(super) fn overlay(&self, which: Overlay, cx: &Cx) -> Div {
        let p = self.p;
        let content = match which {
            Overlay::Settings=>self.settings(cx),
            Overlay::Pair=>self.pair(cx),
            Overlay::Integrations=>col()
                .child(title("Local API"))
                .child(self.client_routes(cx))
                .child(self.settings.endpoint.clone())
                .child("Claude Code    /    POST /v1/messages")
                .child("Codex    /    POST /v1/responses")
                .child("Oxa    /    POST /v1/chat/completions")
                .child("Launch keys apply only to the new terminal process. Your shell profile stays unchanged."),
            Overlay::Explain=>col()
                .child(title("Explain Speedup"))
                .child("Exact checks each guess against the full model. Higher Creativity adds variety.")
                .child("Speed shows how fast words appear. First word is the wait before the reply starts.")
                .child("Reused shows how much of your prompt the engine remembered from earlier turns."),
            Overlay::Selector=>self.model_list(cx),
        };
        let scroll_id = match which {
            Overlay::Settings => "settings-content",
            Overlay::Pair => "pair-content",
            Overlay::Integrations => "integrations-content",
            Overlay::Explain => "explain-content",
            Overlay::Selector => "selector-content",
        };
        let drawer = which == Overlay::Settings;
        let mut backdrop = div()
            .absolute()
            .inset_0()
            .occlude()
            .bg(rgba(0x00000088))
            .flex();
        backdrop = if drawer {
            backdrop.justify_end()
        } else {
            backdrop.items_center().justify_center()
        };
        backdrop.child(
            panel(p)
                .w(px(if drawer { 435. } else { 580. }))
                .max_w_full()
                .max_h_full()
                .id("overlay")
                .child(
                    row()
                        .flex_shrink_0()
                        .justify_end()
                        .children(drawer.then(|| title("Settings").flex_1()))
                        .children(self.transfer.as_ref().filter(|t| drawer && t.active()).map(
                            |t| {
                                let status = t.progress().map_or_else(
                                    || t.label().to_owned(),
                                    |n| format!("{:.0}%", 100. * n),
                                );
                                key(p, format!("Models · {status}"), true, cx, |v, _, cx| {
                                    v.open(Page::Models, cx)
                                })
                                .id("settings-transfer")
                            },
                        ))
                        .child(key(p, "Close  ×", false, cx, |v, w, cx| {
                            if v.overlay == Some(Overlay::Pair) {
                                v.join_key.update(cx, |s, cx| s.set_value("", w, cx));
                            }
                            v.overlay = None;
                        })),
                )
                .children((drawer && !self.note.is_empty()).then(|| {
                    div()
                        .id("settings-notice")
                        .max_h(px(64.))
                        .overflow_y_scroll()
                        .child(label(self.note.clone(), p.secondary))
                }))
                .child(
                    div()
                        .min_h_0()
                        .id(scroll_id)
                        .overflow_y_scroll()
                        .child(content),
                ),
        )
    }
}
