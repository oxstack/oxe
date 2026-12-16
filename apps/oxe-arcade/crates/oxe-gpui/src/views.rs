use super::*;
use crate::{instruments::*, theme::*};
#[cfg(test)]
use core::prelude::v1::test;
use gpui::*;
use gpui_component::input::Input;

type Cx<'a> = Context<'a, OxeArcadeView>;
fn col() -> Div {
    div().flex().flex_col().gap_3()
}
fn row() -> Div {
    div().flex().items_center().gap_2()
}
fn label(text: impl Into<SharedString>, color: u32) -> Div {
    div()
        .text_size(px(12.))
        .font_weight(FontWeight::MEDIUM)
        .text_color(rgb(color))
        .child(text.into())
}
fn field(p: Palette, state: &Entity<InputState>) -> Div {
    div()
        .flex_1()
        .min_w_0()
        .px_2()
        .py_1()
        .bg(rgb(p.canvas))
        .border_1()
        .border_color(rgb(p.line))
        .rounded_md()
        .text_color(rgb(p.text))
        .child(Input::new(state).appearance(false))
}
fn led(color: u32) -> Div {
    div().size(px(8.)).rounded_full().bg(rgb(color))
}
fn panel(p: Palette) -> Div {
    col()
        .p_4()
        .bg(rgb(p.surface))
        .border_1()
        .border_color(rgb(p.line))
        .rounded_xl()
}
fn screen(p: Palette) -> Div {
    panel(p)
        .bg(rgb(p.display))
        .text_color(rgb(NIGHT.text))
        .p_5()
        .border_2()
}
fn title(s: impl Into<SharedString>) -> Div {
    div()
        .text_size(px(26.))
        .font_weight(FontWeight::SEMIBOLD)
        .child(s.into())
}
fn key(
    p: Palette,
    text: impl Into<SharedString>,
    active: bool,
    cx: &Cx,
    run: impl Fn(&mut OxeArcadeView, &mut Window, &mut Cx) + 'static,
) -> Stateful<Div> {
    let name = text.into();
    let border = if active { p.accent } else { p.line };
    row()
        .id(name.clone())
        .cursor_pointer()
        .rounded_md()
        .border_1()
        .border_b_2()
        .border_color(rgb(border))
        .bg(rgb(if active { p.raised } else { p.surface }))
        .text_color(rgb(if active { p.accent } else { p.text }))
        .hover(move |s| s.bg(rgb(p.raised)).border_color(rgb(p.accent)))
        .active(move |s| s.bg(rgb(p.line)))
        .px_3()
        .py_2()
        .text_size(px(14.))
        .font_weight(FontWeight::MEDIUM)
        .child(name)
        .on_click(cx.listener(move |v, _, w, cx| {
            run(v, w, cx);
            cx.notify()
        }))
}
fn copy(p: Palette, name: &'static str, value: String, cx: &Cx) -> Stateful<Div> {
    key(p, name, false, cx, move |v, _, cx| {
        cx.write_to_clipboard(ClipboardItem::new_string(value.clone()));
        v.note = "Copied".into()
    })
}
fn backend(local: &Json) -> &str {
    local["hardware"]["active_backend"]
        .as_str()
        .filter(|b| !b.trim().is_empty())
        .unwrap_or("Backend unreported")
}
fn memory(node: &Json) -> (String, f32) {
    let Some(free) = node["available_memory_bytes"].as_u64() else {
        return ("Memory unavailable".into(), 0.);
    };
    let gib = free as f32 / 1073741824.;
    let capacity = node["total_memory_bytes"]
        .as_u64()
        .map(|n| n as f32 / 1073741824.)
        .unwrap_or_else(|| 2_f32.powf(gib.max(32.).log2().ceil()));
    (
        format!("{gib:.1} GiB available   /   {capacity:.0} GiB scale"),
        gib / capacity,
    )
}
fn link(node: &Json) -> Link {
    if node["streaming_kv"] == true {
        return Link::Streaming;
    }
    match node["transport"].as_str() {
        Some("direct" | "p2p") => Link::Direct,
        Some("helsinki" | "relay-hel1") => Link::Relay,
        _ => Link::Unknown,
    }
}
impl OxeArcadeView {
    fn titlebar(&self, window: &Window) -> Div {
        let p = self.p;
        let (state, color) = self.status();
        let chip = match self.local()["silicon"].as_str() {
            Some(name) => format!("{name}   ·   {state}"),
            None => state.to_owned(),
        };
        let drag = row()
            .id("arcade-drag")
            .flex_1()
            .h_full()
            .justify_end()
            .px_3()
            .window_control_area(WindowControlArea::Drag)
            .on_mouse_down(MouseButton::Left, |e, w, _| {
                if e.click_count == 2 {
                    if cfg!(target_os = "macos") {
                        w.titlebar_double_click()
                    } else {
                        w.zoom_window()
                    }
                } else {
                    w.start_window_move()
                }
            })
            .child(
                row()
                    .rounded_full()
                    .bg(rgb(p.raised))
                    .px_3()
                    .py_1()
                    .child(led(color))
                    .child(label(chip, p.secondary)),
            );
        let mut bar = row()
            .h(px(38.))
            .flex_shrink_0()
            .bg(rgb(p.nav))
            .border_b_1()
            .border_color(rgb(p.line))
            .child(drag);
        if cfg!(target_os = "linux")
            && !window.is_fullscreen()
            && let Decorations::Client { tiling } = window.window_decorations()
            && (window.is_maximized()
                || !(tiling.top && tiling.bottom && tiling.left && tiling.right))
        {
            let controls = window.window_controls();
            for (show, glyph) in [
                (controls.minimize, "−"),
                (controls.maximize, "□"),
                (true, "×"),
            ] {
                if show {
                    bar = bar.child(
                        div()
                            .id(glyph)
                            .flex()
                            .items_center()
                            .justify_center()
                            .size(px(34.))
                            .text_color(rgb(p.text))
                            .hover(move |s| s.bg(rgb(if glyph == "×" { RED } else { p.raised })))
                            .on_click(move |_, w, _| match glyph {
                                "−" => w.minimize_window(),
                                "□" => w.zoom_window(),
                                _ => w.remove_window(),
                            }),
                    )
                }
            }
        }
        bar
    }
    fn status(&self) -> (&'static str, u32) {
        if matches!(self.busy, Some("Connecting" | "Starting")) {
            return ("LOADING", AMBER);
        }
        if matches!(
            self.busy,
            Some("Generating" | "Reading aloud" | "Developing")
        ) {
            return ("BUSY", AMBER);
        }
        match self.local()["state"]
            .as_str()
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "empty" => ("EMPTY", NIGHT.muted),
            "offline" => ("OFFLINE", RED),
            "loading" | "starting" => ("LOADING", AMBER),
            "ready" => ("READY", self.p.phosphor),
            "busy" => ("BUSY", AMBER),
            "hibernated" => ("HIBERNATED", CYAN),
            _ if self.snapshot.is_none() => ("OFFLINE", RED),
            _ => ("UNKNOWN", NIGHT.muted),
        }
    }
    fn open(&mut self, page: Page, cx: &mut Cx) {
        self.overlay = None;
        self.page = page;
        if page == Page::Home && self.model.is_empty() {
            self.select_mode(Mode::Chat)
        }
        self.scroll.set_offset(point(px(0.), px(0.)));
        if matches!(page, Page::Fleet | Page::Home) || self.snapshot.is_none() {
            self.refresh(cx)
        }
    }
    fn nav(&self, cx: &Cx) -> Div {
        let p = self.p;
        let (state, color) = self.status();
        col()
            .w(px(158.))
            .flex_shrink_0()
            .h_full()
            .p_3()
            .pt_6()
            .bg(rgb(p.nav))
            .border_r_1()
            .border_color(rgb(p.line))
            .child(
                row()
                    .mb_5()
                    .px_2()
                    .child(
                        div()
                            .size(px(23.))
                            .border_2()
                            .border_color(rgb(p.accent))
                            .rounded_sm()
                            .flex()
                            .items_end()
                            .justify_end()
                            .gap(px(2.))
                            .children(
                                [6., 10., 15.].map(|n| div().w(px(3.)).h(px(n)).bg(rgb(p.accent))),
                            ),
                    )
                    .child(title("OXE").text_color(rgb(p.accent))),
            )
            .children(
                [
                    ("Home", Page::Home),
                    ("Models", Page::Models),
                    ("Playground", Page::Playground),
                    ("Fleet", Page::Fleet),
                ]
                .map(|(s, page)| {
                    key(p, s, page == self.page, cx, move |v, _, cx| {
                        v.open(page, cx)
                    })
                }),
            )
            .child(div().flex_1())
            .child(key(
                p,
                "Settings",
                self.overlay == Some(Overlay::Settings),
                cx,
                |v, _, _| {
                    v.sync_desktop();
                    v.overlay = Some(Overlay::Settings)
                },
            ))
            .child(row().p_2().child(led(color)).child(label(state, p.muted)))
    }
    fn selector(&self, cx: &Cx) -> Stateful<Div> {
        let text = if self.model.is_empty() {
            "Select model"
        } else {
            &self.model
        };
        key(self.p, format!("{text}   ▾"), false, cx, |v, _, _| {
            v.overlay = Some(Overlay::Selector)
        })
    }
    fn home(&self, cx: &Cx) -> Div {
        let p = self.p;
        let (state, color) = self.status();
        let local = self.local();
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
            PRESETS
                .iter()
                .find(|(_, id, _, _)| *id == self.model)
                .map(|p| p.0)
                .unwrap_or(&self.model)
        };
        let silicon = local["silicon"].as_str().unwrap_or("Silicon unavailable");
        let backend = backend(local);
        let active = local["active_model"].as_str().unwrap_or("None");
        let mut keys = row().items_stretch();
        for (claude, name, tint, copy_name) in [
            (true, "▶   Use in Claude Code", AMBER, "Copy Claude command"),
            (false, "▶   Use in Codex", CYAN, "Copy Codex command"),
        ] {
            let integration = if claude { "claude" } else { "codex" };
            let line = self.snapshot.as_ref().and_then(|s| {
                let addr = control::address(&self.settings.endpoint)?;
                if self.mode != Mode::Chat
                    || self.selected()["mode"] != "strict"
                    || s.integrations[integration]["reason"] == "keyless loopback required"
                {
                    return None;
                }
                Some(terminal::command(
                    s.launcher.as_deref(),
                    claude,
                    addr,
                    &self.model,
                ))
            });
            let mut card = panel(p).flex_1().child(led(tint)).child(
                key(p, name, false, cx, {
                    let line = line.clone();
                    move |v, _, cx| {
                        let Some(command) = line.clone() else {
                            v.note =
                                "Select a confirmed strict text route on a local keyless listener."
                                    .into();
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
                card = card.child(copy(p, copy_name, line, cx).text_size(px(12.)))
            } else {
                card = card.child(label("Requires a local strict route", p.muted))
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
        let mut home = col().gap_4();
        if let Some(d) = &self.desktop {
            if d.offer.is_some() {
                home = home.child(
                    row()
                        .justify_between()
                        .child(label(d.update.clone(), p.accent))
                        .child(self.install_key(cx)),
                );
            }
            if !d.background && !self.settings.login_hint_dismissed {
                home = home.child(
                    row()
                        .child(label(
                            "Keep the local engine running after Arcade quits",
                            p.secondary,
                        ))
                        .child(key(p, "Enable at login", true, cx, |v, _, cx| {
                            v.toggle_login(Item::Engine, cx)
                        }))
                        .child(key(p, "Dismiss", false, cx, |v, _, _| {
                            v.settings.login_hint_dismissed = true;
                            v.save()
                        })),
                );
            }
        }
        if self.snapshot.is_none()
            && self.busy.is_none()
            && control::address(&self.settings.endpoint).is_some()
        {
            home = home.child(
                key(p, "▶ Start local engine", true, cx, |v, _, cx| {
                    v.start_engine(cx)
                })
                .py_4(),
            );
        }
        home.child(
            panel(p).bg(rgb(p.chassis)).p_2().child(
                screen(p)
                    .gap_5()
                    .child(
                        row()
                            .child(label("OXE   /   01", NIGHT.muted))
                            .child(div().flex_1())
                            .child(led(color))
                            .child(label(state, color)),
                    )
                    .child(label(
                        format!("{silicon}   /   {backend}      ·      Resident   {active}"),
                        NIGHT.secondary,
                    ))
                    .child(
                        row()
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
                            "Choose a cartridge in Models, then refresh."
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
                    .child(label(ram, NIGHT.secondary)),
            ),
        )
        .child(keys)
        .child(
            row()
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
    fn cartridge(&self, i: usize, cx: &Cx) -> Div {
        let p = self.p;
        let (name, id, color, ram) = PRESETS[i];
        let found = self
            .models()
            .find(|(s, _)| s.to_lowercase().contains(id))
            .map(|(s, m)| (s.to_owned(), m));
        let available = self.local()["available_memory_bytes"]
            .as_u64()
            .map(|b| b as f32 / 1073741824.);
        let fit = match available {
            _ if ram == 0 => ("Image model", color),
            Some(g) if g >= ram as f32 => ("Fits available RAM", GREEN),
            Some(_) => ("Check available RAM", AMBER),
            None => ("Fit unknown", NIGHT.muted),
        };
        let mut cart = panel(p)
            .flex_1()
            .border_t_4()
            .border_color(rgb(color))
            .child(
                row()
                    .justify_between()
                    .child(label(format!("ROM   /   0{}", i + 1), p.muted))
                    .child(row().gap_1().children(
                        (0..8).map(|_| div().w(px(3.)).h(px(14.)).bg(rgb(p.line)).rounded_sm()),
                    ))
                    .child(div().w(px(26.)).h(px(9.)).bg(rgb(p.canvas)).rounded_sm()),
            )
            .child(title(name).text_size(px(if i == 0 { 26. } else { 18. })))
            .child(row().child(led(fit.1)).child(label(fit.0, p.secondary)));
        if ram > 0 {
            cart = cart
                .child(
                    row()
                        .rounded_md()
                        .bg(rgb(p.raised))
                        .px_2()
                        .py_1()
                        .child(label(layout(self.snapshot.as_ref(), id), p.secondary)),
                )
                .child(meter(available.unwrap_or_default() / ram as f32, color))
                .child(label(format!("{ram} GiB recommended minimum"), p.muted))
        }
        if let Some((model, mode)) = found {
            cart.child(key(p, format!("Open {id}"), true, cx, move |v, _, cx| {
                v.model = model.clone();
                v.select_mode(mode);
                v.open(Page::Playground, cx)
            }))
        } else if ram > 0 {
            cart.child(key(p, format!("Pull {id}"), false, cx, move |v, _, cx| {
                v.pull(id.into(), false, cx)
            }))
        } else {
            cart.child(label("Register with oxe models add", p.muted))
        }
    }
    fn cartridges(&self, cx: &Cx) -> Div {
        let p = self.p;
        let mut grid = col().child(self.cartridge(0, cx));
        for indices in [1, 2, 3, 4].chunks(3) {
            let mut r = row().items_stretch();
            for i in indices {
                r = r.child(self.cartridge(*i, cx))
            }
            grid = grid.child(r.children((indices.len()..3).map(|_| div().flex_1())))
        }
        col()
            .child(
                panel(p)
                    .child(
                        row()
                            .child(title("Load Custom ROM").text_size(px(17.)))
                            .child(field(p, &self.hub))
                            .children([("Inspect", true), ("Pull ROM", false)].map(
                                |(name, dry)| {
                                    key(p, name, false, cx, move |v, _, cx| {
                                        if let Some(spec) = client::hf_spec(&v.hub.read(cx).value())
                                        {
                                            v.pull(spec, dry, cx)
                                        } else {
                                            v.note =
                                                "Enter a Hugging Face repository or main file URL."
                                                    .into()
                                        }
                                    })
                                },
                            )),
                    )
                    .child(label("Local download · oxe pull", p.muted))
                    .child(meter(self.progress, p.accent))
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
    fn chat(&self, cx: &Cx) -> Div {
        let p = self.p;
        let mut transcript = col()
            .id("transcript")
            .track_scroll(&self.chat_scroll)
            .overflow_y_scroll()
            .h(px(294.))
            .p_3();
        if self.turns.is_empty() {
            transcript = transcript
                .items_center()
                .justify_center()
                .child(title("What are you exploring?"))
                .child(label("Conversations stay in this window.", p.muted));
        }
        for turn in &self.turns {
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
        if let Some(prompt) = &self.retry {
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
        let t = &self.timings;
        let speed = t["predicted_per_second"]
            .as_f64()
            .map(|n| format!("{n:.1}"))
            .unwrap_or("—".into());
        let ttft = self.ttft.map(|n| format!("{n} ms")).unwrap_or("—".into());
        let cached = t["cache_n"].as_u64().unwrap_or_default();
        let total = cached.saturating_add(t["prompt_n"].as_u64().unwrap_or_default());
        col()
            .child(panel(p).p_1().child(transcript))
            .child(
                screen(p).p_3().child(
                    row()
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
                            match self.timings["mode"].as_str() {
                                Some("fast") => "FAST",
                                Some("turbo") => "TURBO",
                                _ => route_badge(self.selected()),
                            },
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
    fn clear_chat(&mut self) {
        self.turns.clear();
        self.retry = None;
        self.timings = Json::Null;
        self.ttft = None
    }
    fn studio(&self, cx: &Cx) -> Div {
        let p = self.p;
        let side = RESOLUTIONS[self.resolution];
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
                                    mode.to_uppercase(),
                                    self.quality == i,
                                    cx,
                                    move |v, _, _| v.quality = i,
                                )
                            }),
                    )
                    .child(div().flex_1())
                    .children(RESOLUTIONS.iter().enumerate().map(|(i, s)| {
                        key(
                            p,
                            format!("{s}²"),
                            self.resolution == i,
                            cx,
                            move |v, _, _| v.resolution = i,
                        )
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
    fn playground(&self, cx: &Cx) -> Div {
        let p = self.p;
        let mut page = col().child(
            row()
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
        if self.model.is_empty() {
            page = page.child(label(
                "No compatible model available. Configure one in oxe serve, then refresh.",
                p.secondary,
            ))
        }
        let speech_label = if self.selected()["oxe_hints"]["synthetic"] == true {
            "FIXTURE   /   SYNTHETIC SPEECH"
        } else {
            "S2-PRO   /   READ ALOUD"
        };
        let (body, name) = match self.mode {
            Mode::Chat => (self.chat(cx), "Send  ↑"),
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
                    .child(key(p, name, true, cx, |v, w, cx| v.submit(w, cx))),
            )
    }
    fn fleet(&self, cx: &Cx) -> Div {
        let p = self.p;
        let nodes = self.nodes();
        let selected = nodes.get(self.node).unwrap_or(&Json::Null);
        let (ram, value) = memory(selected);
        let cluster = self.fleet.topology["nodes"].is_array()
            || self
                .snapshot
                .as_ref()
                .is_some_and(|s| s.cluster["nodes"].is_array());
        let links = if cluster {
            nodes.iter().map(link).collect()
        } else {
            vec![]
        };
        let mut list = col();
        for (i, n) in nodes.iter().enumerate() {
            let name = n["name"].as_str().unwrap_or("Local");
            let route = if n["healthy"] == false {
                "OFFLINE"
            } else if cluster {
                link(n).label()
            } else if self.fleet.agent.is_some() {
                "Local engine"
            } else {
                "Standalone"
            };
            list = list.child(key(
                p,
                format!("{}   {name}    /    {route}", i + 1),
                i == self.node,
                cx,
                move |v, _, _| v.node = i,
            ))
        }
        let addr = selected["iroh_origin"].as_str().unwrap_or(if cluster {
            "Mesh address unavailable"
        } else {
            &self.settings.endpoint
        });
        let pairing = if self.fleet.address.is_some() {
            "Copy Pairing Details"
        } else {
            "+ Pair Computer"
        };
        let mut actions = row().child(key(p, pairing, true, cx, |v, _, _| {
            v.fleet.show_qr = false;
            v.overlay = Some(Overlay::Pair)
        }));
        if self.fleet.agent.is_some() {
            actions = actions.child(key(p, "Disconnect", false, cx, |v, _, cx| v.disconnect(cx)));
        } else if !self.fleet.stopping {
            actions = actions.child(key(p, "Start as Fleet Master", false, cx, |v, w, cx| {
                v.start_fleet(false, w, cx)
            }));
        }
        col()
            .child(actions.child(label(self.fleet.status, p.secondary)))
            .child(
                row()
                    .items_stretch()
                    .child(
                        screen(p)
                            .flex_1()
                            .child(label(
                                if self.fleet.address.is_some() {
                                    "LOCAL   /   FLEET MASTER"
                                } else if self.fleet.agent.is_some() && self.fleet.joining {
                                    "LOCAL   /   FLEET WORKER"
                                } else if nodes.is_empty() {
                                    "NO NODES"
                                } else if cluster {
                                    "MESH   /   TOPOLOGY"
                                } else {
                                    "LOCAL   /   STANDALONE"
                                },
                                p.phosphor,
                            ))
                            .child(radar(links, self.node)),
                    )
                    .child(
                        panel(p)
                            .w(px(315.))
                            .child(title("Selected Node").text_size(px(18.)))
                            .child(list)
                            .child(label(addr.to_owned(), p.secondary))
                            .child(label(
                                format!(
                                    "Resident   {}",
                                    selected["active_model"].as_str().unwrap_or("None")
                                ),
                                p.muted,
                            ))
                            .child(label(
                                selected["silicon"].as_str().unwrap_or("—").to_owned(),
                                p.secondary,
                            ))
                            .child(meter(value, p.accent))
                            .child(label(ram, p.muted)),
                    ),
            )
    }
    fn install_key(&self, cx: &Cx) -> Stateful<Div> {
        key(
            self.p,
            if cfg!(target_os = "macos") {
                "Install & Restart"
            } else {
                "Update engine"
            },
            true,
            cx,
            |v, _, cx| v.install_update(cx),
        )
    }
    fn tools(&self, cx: &Cx) -> Div {
        let p = self.p;
        let tools = col().child(title("Command Line & Tools").text_size(px(18.)));
        #[cfg(target_os = "macos")]
        let tools = tools.children(self.desktop.as_ref().map(|d| {
            let installed = d.terminal_installed;
            col()
                .child(key(
                    p,
                    if installed {
                        "Remove from Terminal"
                    } else {
                        "Install 'oxe' in Terminal"
                    },
                    false,
                    cx,
                    |v, _, cx| v.toggle_terminal(cx),
                ))
                .child(label(
                    if installed {
                        "Installed · open a new terminal to run oxe"
                    } else {
                        "Not installed"
                    },
                    p.secondary,
                ))
        }));
        tools
            .child(col().p_3().bg(rgb(p.canvas)).rounded_lg()
                .child(label("Local MCP tools  ·  oxe mcp  ·  stdio", p.accent))
                .child(label("Models, images, speech and strict chat via 127.0.0.1:8090. Run in a writable workspace.", p.secondary))
                .child(row().children(["claude", "codex"].map(|client| {
                    copy(p, if client == "claude" {"Copy Claude setup command"} else {"Copy Codex setup command"},
                         format!("oxe mcp print-config --client {client}"), cx)
                }))))
            .child(label(
                "Default terminal app for Claude Code and Codex",
                p.secondary,
            ))
            .child(
                row().flex_wrap().children(
                    terminal::TERMINALS
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| *i != 1 || cfg!(target_os = "macos"))
                        .map(|(i, name)| {
                            key(p, *name, self.settings.terminal == i, cx, move |v, _, _| {
                                v.settings.terminal = i;
                                v.save()
                            })
                        }),
                ),
            )
    }
    fn settings(&self, cx: &Cx) -> Div {
        let p = self.p;
        let toggle = |name: &str, on: bool| format!("{}   {name}", if on { "✓" } else { "○" });
        col().child(title("Settings"))
            .children(self.desktop.as_ref().map(|d| {
                col().child(title("Startup & Background").text_size(px(18.)))
                    .child(key(p, toggle(Item::Engine.title(), d.background), d.background, cx, |v, _, cx| v.toggle_login(Item::Engine, cx)))
                    .child(label("Keeps local AI ready in the background at 0% idle CPU when you close this window.", p.secondary))
                    .child(key(p, toggle(Item::Arcade.title(), d.login), d.login, cx, |v, _, cx| v.toggle_login(Item::Arcade, cx)))
            }))
            .child(self.tools(cx))
            .children(self.desktop.as_ref().map(|d| {
                col().child(title("Updates").text_size(px(18.)))
                    .child(key(p, toggle("Automatic update checks", self.settings.auto_check), self.settings.auto_check, cx, |v, _, _| {
                        v.settings.auto_check = !v.settings.auto_check;
                        v.save()
                    }))
                    .child(label("Release channel", p.secondary))
                    .child(row().children([("Stable (Recommended)", false), ("Dev", true)].map(|(name, dev)| {
                        key(p, name, self.settings.dev == dev, cx, move |v, _, cx| {
                            if v.desktop.as_ref().is_some_and(|d| !d.checking) {
                                match updater::save_channel(dev) {
                                    Ok(()) => { v.sync_desktop(); v.check_updates(cx); }
                                    Err(e) => v.note = e.to_string(),
                                }
                            }
                        })
                    })))
                    .child(key(p, "Check for updates", false, cx, |v, _, cx| { v.sync_desktop(); v.check_updates(cx) }))
                    .child(label(if cfg!(target_os = "macos") { "Stable updates the app. Dev checks the engine only." } else { "Updates apply to the engine." }, p.muted))
                    .child(label(d.update.clone(), p.secondary))
                    .children(d.offer.as_ref().map(|_| self.install_key(cx)))
            }))
            .child(title("Appearance & Connection").text_size(px(18.)))
            .child(label("Theme", p.secondary))
            .children(THEMES.iter().enumerate().map(|(i, name)| {
                key(p, *name, i == self.settings.theme, cx, move |v, _, _| {
                    v.settings.theme = i;
                    v.p = v.settings.palette();
                    v.save()
                })
            }))
            .child(label("Engine address", p.secondary)).child(label("Local only (127.0.0.1:8090) by default", p.muted))
            .child(row().child(field(p, &self.endpoint)).child(key(
                p,
                "Apply",
                true,
                cx,
                |v, _, cx| {
                    if v.busy.is_some() {
                        v.note = "Wait for the current job to finish.".into();
                        return;
                    }
                    match client::endpoint(&v.endpoint.read(cx).value()) {
                        Ok(url) => {
                            if v.settings.endpoint != url {
                                v.clear_chat();
                                v.snapshot = None;
                                v.model.clear();
                                v.png = None
                            }
                            v.settings.endpoint = url;
                            v.save();
                            v.overlay = None;
                            v.refresh(cx)
                        }
                        Err(e) => v.note = e.to_string(),
                    }
                },
            )))
    }
    pub(super) fn save(&mut self) {
        if let Err(e) = self.settings.save() {
            self.note = e.to_string()
        }
    }
    fn pair(&self, cx: &Cx) -> Div {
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
                        v.fleet.status = match fleet::copy_key() {
                            Ok(secret) => {
                                cx.write_to_clipboard(ClipboardItem::new_string(secret));
                                "Join Key copied · Share privately"
                            }
                            Err(e) => e,
                        };
                    },
                )))
                .child(
                    key(
                        p,
                        if f.show_qr {
                            "Hide QR"
                        } else {
                            "Show QR for OX Mobile (address only)"
                        },
                        false,
                        cx,
                        |v, _, _| v.fleet.show_qr = !v.fleet.show_qr,
                    )
                    .text_size(px(12.)),
                );
            if f.show_qr {
                modal = modal.child(qr(addr));
            }
        }
        if f.agent.is_some() {
            modal = modal.child(key(p, "Disconnect", false, cx, |v, _, cx| v.disconnect(cx)));
        }
        modal.child(label(f.status, p.secondary))
    }
    fn model_list(&self, cx: &Cx) -> Div {
        let mut list = col().child(title("Select model"));
        let mut count = 0;
        for (id, mode) in self.models() {
            if self.page == Page::Playground && self.mode != mode {
                continue;
            }
            count += 1;
            let name = id.to_owned();
            list = list.child(key(
                self.p,
                if mode == Mode::Chat {
                    let row = self
                        .snapshot
                        .iter()
                        .flat_map(|s| &s.models)
                        .find(|r| r["id"] == id)
                        .unwrap_or(&Json::Null);
                    format!("{name}  ·  {}", route_badge(row))
                } else {
                    name.clone()
                },
                id == self.model,
                cx,
                move |v, _, _| {
                    v.model = name.clone();
                    v.select_mode(mode);
                    v.overlay = None;
                },
            ))
        }
        if count == 0 {
            list = list.child("No compatible models in the current catalog.")
        }
        list
    }
    fn overlay(&self, which: Overlay, cx: &Cx) -> Div {
        let p = self.p;
        let mut content = match which {
            Overlay::Settings=>self.settings(cx),
            Overlay::Pair=>self.pair(cx),
            Overlay::Integrations=>col()
                .child(title("Local API"))
                .child(self.settings.endpoint.clone())
                .child("Claude Code    /    POST /v1/messages")
                .child("Codex    /    POST /v1/responses")
                .child("Oxa    /    POST /v1/chat/completions")
                .child("Launch keys apply only to the new terminal process. Your shell profile stays unchanged."),
            Overlay::Explain=>col()
                .child(title("Explain Speedup"))
                .child("Strict verification checks draft tokens against the target model. Temperature controls sampling independently.")
                .child("TOK/S measures server decode. TTFT runs from request to first visible text.")
                .child("KV CACHE shows reused prompt tokens over total prompt tokens. More reuse can shorten prefill."),
            Overlay::Selector=>self.model_list(cx),
        };
        if !self.note.is_empty() && which == Overlay::Settings {
            content = content.child(self.note.clone())
        }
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
                .max_h_full()
                .id("overlay")
                .overflow_y_scroll()
                .child(
                    row()
                        .justify_end()
                        .child(key(p, "Close  ×", false, cx, |v, w, cx| {
                            if v.overlay == Some(Overlay::Pair) {
                                v.join_key.update(cx, |s, cx| s.set_value("", w, cx));
                            }
                            v.overlay = None;
                        })),
                )
                .child(content),
        )
    }
}
impl Render for OxeArcadeView {
    fn render(&mut self, window: &mut Window, cx: &mut Cx) -> impl IntoElement {
        let p = self.p;
        let (name, page) = match self.page {
            Page::Home => ("Ready  /  Start", self.home(cx)),
            Page::Models => ("Model Cartridges", self.cartridges(cx)),
            Page::Playground => ("Oxa Playground", self.playground(cx)),
            Page::Fleet => ("Home Fleet", self.fleet(cx)),
        };
        let mut main = col().flex_1().min_w_0().h_full().p_6().gap_4().child(
            row().justify_between().child(title(name)).child(
                row()
                    .child(label(self.busy.unwrap_or("OXE   /   ARCADE"), p.muted))
                    .children(
                        (matches!(self.page, Page::Home | Page::Models)
                            && control::address(&self.settings.endpoint).is_some())
                        .then(|| {
                            key(p, "Reload catalog", false, cx, |v, _, cx| {
                                v.reload_catalog(cx)
                            })
                        }),
                    )
                    .child(key(p, "↻   Refresh", false, cx, |v, _, cx| v.refresh(cx))),
            ),
        );
        if !self.note.is_empty() {
            main = main.child(
                div()
                    .id("notice")
                    .overflow_y_scroll()
                    .max_h(px(100.))
                    .child(label(self.note.clone(), p.secondary)),
            )
        }
        main = main.child(
            div()
                .id("page")
                .track_scroll(&self.scroll)
                .flex_1()
                .overflow_y_scroll()
                .child(page),
        );
        let mut root = div()
            .relative()
            .size_full()
            .flex()
            .text_size(px(15.))
            .bg(rgb(p.canvas))
            .text_color(rgb(p.text))
            .child(self.nav(cx))
            .child(main);
        if let Some(which) = self.overlay {
            root = root.child(self.overlay(which, cx))
        }
        if self.desktop.is_none() {
            return root;
        }
        div()
            .size_full()
            .flex()
            .flex_col()
            .child(self.titlebar(window))
            .child(root.flex_1().min_h_0())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn pairing_only_encodes_public_origins() {
        use crate::fleet::mesh_address;
        let id = "f".repeat(64);
        assert!(mesh_address(&format!("oxe://{id}")));
        assert!(mesh_address(&format!("iroh://{id}")));
        assert!(!mesh_address(&format!("oxe://{id}?token=example")));
        assert!(!mesh_address("http://localhost:8090"));
    }
    #[test]
    fn no_assumed_route_or_capacity() {
        assert!(matches!(
            link(&json!({"iroh_origin":"oxe://abc"})),
            Link::Unknown
        ));
        assert_eq!(memory(&Json::Null).1, 0.);
        assert_eq!(
            memory(&json!({"available_memory_bytes":12,"total_memory_bytes":16})).1,
            0.75
        );
    }
    #[test]
    fn backend_requires_authoritative_telemetry() {
        assert_eq!(
            backend(
                &json!({"platform":"macOS","backend":"old","hardware":{"active_backend":null}})
            ),
            "Backend unreported"
        );
        assert_eq!(
            backend(&json!({"hardware":{"active_backend":"Metal"}})),
            "Metal"
        );
    }
}
