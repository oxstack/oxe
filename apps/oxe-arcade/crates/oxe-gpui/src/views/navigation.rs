use super::*;

impl OxeArcadeView {
    pub(super) fn titlebar(&self, window: &Window) -> Div {
        let p = self.p;
        let (state, color) = self.status();
        let chip = match self.local()["silicon"].as_str() {
            Some(_) => format!("{}   ·   {state}", silicon_name(self.local())),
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
    pub(super) fn status(&self) -> (&'static str, u32) {
        if matches!(self.busy, Some("Connecting" | "Starting")) {
            return ("LOADING", AMBER);
        }
        if self.snapshot.is_none() {
            return ("OFFLINE", RED);
        }
        if self.generating() {
            return ("BUSY", AMBER);
        }
        match self.local()["state"]
            .as_str()
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str()
        {
            "empty" | "idle" => ("IDLE", NIGHT.muted),
            "stopped" => ("OFFLINE", RED),
            "offline" | "backoff" | "failed" => ("OFFLINE", RED),
            "loading" | "starting" | "stopping" => ("LOADING", AMBER),
            "ready" => ("READY", self.p.phosphor),
            "busy" => ("BUSY", AMBER),
            "hibernated" => ("HIBERNATED", CYAN),

            _ => ("UNKNOWN", NIGHT.muted),
        }
    }
    pub(crate) fn show_settings(&mut self, cx: &mut Cx) {
        self.refresh_cli(cx);
        self.sync_desktop(cx);
        self.overlay = Some(Overlay::Settings);
    }
    pub(crate) fn open(&mut self, page: Page, cx: &mut Cx) {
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
    pub(super) fn nav(&self, cx: &Cx) -> Div {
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
                    ("Home Fleet", Page::Fleet),
                ]
                .map(|(s, page)| {
                    let text = match &self.transfer {
                        Some(t) if page == Page::Models && t.active() => t.progress().map_or_else(
                            || "Models · …".into(),
                            |n| format!("Models · {:.0}%", 100. * n),
                        ),
                        Some(t) if page == Page::Models && t.phase == Phase::Ready => {
                            "Models · ✓".into()
                        }
                        Some(_) if page == Page::Models => "Models · ●".into(),
                        _ => s.to_owned(),
                    };
                    key(p, text, page == self.page, cx, move |v, _, cx| {
                        v.open(page, cx)
                    })
                    .id(s)
                }),
            )
            .child(div().flex_1())
            .child(key(
                p,
                "Settings",
                self.overlay == Some(Overlay::Settings),
                cx,
                |v, _, cx| v.show_settings(cx),
            ))
            .child(
                col()
                    .gap_1()
                    .p_2()
                    .child(row().child(led(color)).child(label(state, p.muted)))
                    .children(throughput_nav_badge(self.local()).map(|text| {
                        let color = if throughput(self.local())["phase"] == "prefill" {
                            CYAN
                        } else {
                            AMBER
                        };
                        label(text, color)
                            .bg(rgb(p.display))
                            .rounded_md()
                            .px_2()
                            .py_1()
                    })),
            )
    }
    pub(super) fn selector(&self, cx: &Cx) -> Stateful<Div> {
        let text = if self.model.is_empty() {
            "Select model"
        } else {
            &self.model
        };
        key(self.p, format!("{text}   ▾"), false, cx, |v, _, _| {
            v.overlay = Some(Overlay::Selector)
        })
    }
    pub(super) fn start_local_button(&self, cx: &Cx) -> Option<Div> {
        (self.snapshot.is_none() && control::address(&self.settings.endpoint).is_some()).then(
            || {
                if self.busy.is_some() {
                    muted_key(self.p, "▶ Start local engine")
                } else {
                    div().child(key(
                        self.p,
                        "▶ Start local engine",
                        true,
                        cx,
                        |v, _, cx| v.start_engine(cx),
                    ))
                }
            },
        )
    }

    pub(super) fn unload_button(&self, name: &'static str, cx: &Cx) -> Option<Div> {
        if self.busy == Some("Unloading…") {
            return Some(muted_key(self.p, "Unloading…"));
        }
        (self.busy.is_none()
            && self.snapshot.as_ref().is_some_and(|s| s.control.is_some())
            && can_unload(self.local()))
        .then(|| div().child(key(self.p, name, false, cx, |v, _, cx| v.unload_model(cx))))
    }
}
