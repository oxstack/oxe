use super::*;
#[path = "board.rs"]
mod board;
use oxe_control::agent_setup as setup;
#[derive(Clone, Copy, Debug)]
enum AgentAction {
    Connect,
    Check,
    Remove,
}
use crate::{instruments::*, theme::*};
#[cfg(test)]
use core::prelude::v1::test;
use gpui::*;
use gpui_component::input::Input;

fn agent_model<'a>(
    models: impl Iterator<Item = (&'a str, Mode)>,
    selected: &str,
    active: Option<&str>,
) -> Option<&'a str> {
    models
        .filter(|(_, mode)| *mode == Mode::Chat)
        .map(|(id, _)| id)
        .min_by_key(|&id| (id != selected, Some(id) != active))
}

fn commit_settings(
    current: &mut Settings,
    edit: impl FnOnce(&mut Settings),
    persist: impl FnOnce(&Settings, &Settings) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut next = current.clone();
    edit(&mut next);
    persist(current, &next)?;
    *current = next;
    Ok(())
}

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
fn muted_key(p: Palette, name: impl Into<SharedString>) -> Div {
    label(name, p.muted)
        .text_size(px(14.))
        .bg(rgb(p.raised))
        .border_1()
        .border_color(rgb(p.line))
        .px_3()
        .py_2()
        .rounded_md()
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
fn silicon_name(node: &Json) -> String {
    let chip = node["silicon"]
        .as_str()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or("Silicon unavailable");
    let family = if chip.starts_with("qcom,x1") || chip.starts_with("qcom,x2") {
        format!("Snapdragon X · {chip}")
    } else if chip.starts_with("apple,t") {
        format!("Apple Silicon · {chip}")
    } else {
        chip.to_owned()
    };
    match node["platform"].as_str() {
        Some("linux") => format!("{family} · Linux"),
        Some("macos") => format!("{family} · macOS"),
        _ => family,
    }
}

fn latin_status(local: &Json) -> Option<String> {
    let switches = &local["latin_vocab_only"];
    let state = |on| if on { "On" } else { "Off" };
    Some(format!(
        "Server settings · Qwen4 {} · Nemo {}",
        state(switches["qwen4"].as_bool()?),
        state(switches["nemo"].as_bool()?),
    ))
}

fn hexagon_status(local: &Json) -> Option<String> {
    let caps = &local["hardware"]["hexagon_v73"];
    let support = |yes| if yes { "yes" } else { "no" };
    Some(format!(
        "Hexagon v73 · HMX W4A8 {} · DSA {} · VTCM draft {}",
        support(caps["hmx_w4a8"].as_bool()?),
        support(caps["dsa"].as_bool()?),
        support(caps["vtcm_draft"].as_bool()?),
    ))
}

fn throughput(local: &Json) -> &Json {
    let hardware = &local["hardware"]["throughput"];
    if hardware.is_object() {
        hardware
    } else {
        &local["throughput"]
    }
}

fn throughput_status(local: &Json) -> Option<String> {
    let live = throughput(local);
    let rate = |rate: &Json| {
        rate.as_f64()
            .map_or_else(|| "—".into(), |value| format!("{value:.1} tok/s"))
    };
    Some(match live["phase"].as_str()? {
        "prefill" => {
            let done = live["prompt_tokens"].as_u64()?;
            let total = live["prompt_total"].as_u64()?;
            let cached = match live["cached_tokens"].as_u64() {
                Some(n) if n > 0 => format!("  ·  {n} cached"),
                _ => String::new(),
            };
            format!(
                "PREFILL {}  ·  {done}/{total} tok{cached}",
                rate(&live["prefill_tok_s"])
            )
        }
        "decode" => {
            let generated = live["generated_tokens"].as_u64()?;
            let prefill = live["prefill_tok_s"]
                .as_f64()
                .map_or_else(String::new, |value| {
                    format!("  ·  prefill {value:.1} tok/s")
                });
            format!(
                "DECODE {}  ·  {generated} tok{prefill}",
                rate(&live["decode_tok_s"])
            )
        }
        "idle" if live["last"].is_object() => format!(
            "Last turn  ·  prefill {}  ·  decode {}",
            rate(&live["last"]["prefill_tok_s"]),
            rate(&live["last"]["decode_tok_s"]),
        ),
        _ => return None,
    })
}

fn throughput_nav_badge(local: &Json) -> Option<String> {
    let live = throughput(local);
    match live["phase"].as_str()? {
        "prefill" => Some(
            live["prefill_tok_s"]
                .as_f64()
                .map_or_else(|| "PF —".into(), |rate| format!("PF {rate:.0} t/s")),
        ),
        "decode" => Some(
            live["decode_tok_s"]
                .as_f64()
                .map_or_else(|| "— t/s".into(), |rate| format!("{rate:.1} t/s")),
        ),
        _ => None,
    }
}

fn prefill_progress(local: &Json) -> Option<f32> {
    let live = throughput(local);
    if live["phase"] != "prefill" {
        return None;
    }
    let total = live["prompt_total"].as_u64()?;
    let done = live["prompt_tokens"].as_u64()?;
    (total > 0).then(|| done.min(total) as f32 / total as f32)
}

fn stq_badge(row: &Json) -> Option<String> {
    let bytes = row["stq_sidecar_bytes"].as_u64()?;
    Some(format!("STQ :fast file · {:.2} GB", bytes as f64 / 1e9))
}

fn residency(local: &Json) -> String {
    let hw = &local["hardware"];
    let swap = match hw["process_swap_bytes"].as_u64() {
        Some(n) => format!("{n} B"),
        None => "unreported".into(),
    };
    let experts = match (
        hw["expert_slots_per_layer"].as_u64(),
        hw["experts_per_layer"].as_u64(),
    ) {
        (Some(n), Some(total)) if n <= total && total > 0 => format!("{n}/{total} slots per layer"),
        _ => "unreported".into(),
    };
    let mut line = format!("Engine swap {swap}   ·   Experts {experts}");
    if let Some(tokens) = local["warm_kv_tokens"].as_u64() {
        line.push_str(&format!("   ·   Warm KV {tokens} tokens"));
    }
    line
}

fn node_metrics(node: &Json) -> Vec<String> {
    let mut lines = Vec::new();
    if node["healthy"] != true {
        return lines;
    }
    if let Some(ms) = node["rtt_ms"].as_f64().filter(|n| *n >= 0.) {
        lines.push(format!("RTT {ms:.2} ms"));
    }
    if let Some(rate) = node["link_mbps"].as_f64().filter(|n| *n > 0.) {
        lines.push(format!("Link probe {rate:.1} Mbps"));
    }
    let prefix = &node["prefix"];
    if let Some(model) = prefix["model"].as_str()
        && prefix["epoch"].is_u64()
        && prefix["epoch"] == node["cache_epoch"]
        && prefix["ttl_ms"].as_u64().is_some_and(|ttl| ttl > 0)
        && prefix["blocks"].as_array().is_some_and(|b| !b.is_empty())
    {
        lines.push(format!("Warm prefix hint · {model}"));
    }
    lines
}

fn prefill(plan: &Json) -> Vec<String> {
    let Some(policy) = plan["policy"].as_str() else {
        return vec![];
    };
    let decision = match plan["last_decision"].as_str() {
        Some("fallback") => "fallback to local decode",
        Some(d) => d,
        None if plan["enabled"] == true => "ready",
        None => "inactive",
    };
    let mut lines = vec![format!("Shared prefill · {policy} · {decision}")];
    if let Some(helper) = plan["helper_node"].as_str() {
        let decode = plan["decode_node"].as_str().unwrap_or("—");
        lines.push(format!("Helper {helper} → decode {decode}"));
    }
    if let Some(ms) = plan["predicted_ttft_saving_ms"]
        .as_f64()
        .filter(|n| *n > 0.)
    {
        lines.push(format!("Predicted TTFT saving {ms:.0} ms"));
    }
    if let Some(n) = plan["active_transfers"].as_u64() {
        lines.push(format!("Active transfers {n}"));
    }
    lines
}

fn mcp_config(claude: bool, binary: &str, endpoint: &str) -> String {
    let args = ["mcp", "--endpoint", endpoint];
    if claude {
        json!({"mcpServers":{"oxe":{"command":binary,"args":args}}}).to_string()
    } else {
        format!(
            "[mcp_servers.oxe]\ncommand = {}\nargs = {}\ntool_timeout_sec = 900",
            toml::Value::String(binary.into()),
            toml::Value::Array(
                args.into_iter()
                    .map(|s| toml::Value::String(s.into()))
                    .collect()
            )
        )
    }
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
    let Some(total) = node["total_memory_bytes"]
        .as_u64()
        .filter(|n| *n > 0 && *n >= free)
    else {
        return (format!("{gib:.1} GiB available"), 0.);
    };
    let capacity = total as f32 / 1073741824.;
    (
        format!("{gib:.1} GiB available of {capacity:.1} GiB"),
        gib / capacity,
    )
}
fn link(node: &Json, plan: &Json) -> Link {
    if node["healthy"] == false {
        return Link::Unknown;
    }
    if node["name"].is_string()
        && plan["last_decision"] == "streaming"
        && (node["name"] == plan["helper_node"] || node["name"] == plan["decode_node"])
    {
        return Link::Streaming;
    }
    match node["transport"].as_str() {
        Some("direct" | "p2p") => Link::Direct,
        Some("helsinki" | "relay-hel1") => Link::Relay,
        _ if node["healthy"] == true => Link::Online,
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
            "empty" | "stopped" => ("EMPTY", NIGHT.muted),
            "offline" | "backoff" | "failed" => ("OFFLINE", RED),
            "loading" | "starting" | "stopping" => ("LOADING", AMBER),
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
                |v, _, cx| {
                    v.agent_action(None, cx);
                    v.sync_desktop();
                    v.cli_on_path = terminal::on_path();
                    v.cli_binary = terminal::resolve_sibling_oxe();
                    v.overlay = Some(Overlay::Settings)
                },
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
                    })),
            )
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
    fn unload_button(&self, name: &'static str, cx: &Cx) -> Option<Div> {
        if self.busy == Some("Unloading…") {
            return Some(muted_key(self.p, "Unloading…"));
        }
        (self.busy.is_none()
            && self.snapshot.as_ref().is_some_and(|s| s.control.is_some())
            && can_unload(self.local()))
        .then(|| div().child(key(self.p, name, false, cx, |v, _, cx| v.unload_model(cx))))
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
        let silicon = silicon_name(local);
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
                    || !matches!(self.selected()["mode"].as_str(), Some("strict" | "fast"))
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
                                "Select a strict or fast text route on a local keyless listener."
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
                            let _ = v.save(|s| s.login_hint_dismissed = true);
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
                    .child(
                        row()
                            .justify_between()
                            .child(label(
                                format!(
                                    "{silicon}   /   {backend}      ·      Resident   {active}"
                                ),
                                NIGHT.secondary,
                            ))
                            .children(self.unload_button("Unload from RAM", cx)),
                    )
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
                    .child(label(ram, NIGHT.secondary))
                    .child(label(residency(local), NIGHT.secondary))
                    .children(hexagon_status(local).map(|s| label(s, NIGHT.secondary)))
                    .children(throughput_status(local).map(|text| {
                        let color = match throughput(local)["phase"].as_str() {
                            Some("prefill") => CYAN,
                            Some("decode") => AMBER,
                            _ => NIGHT.secondary,
                        };
                        label(text, color)
                    }))
                    .children(prefill_progress(local).map(|progress| meter(progress, CYAN))),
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
    fn transfer_panel(&self, t: &ActivePull, compact: bool, cx: &Cx) -> Div {
        let p = self.p;
        let mut content = if compact {
            col().gap_2()
        } else {
            panel(p).border_color(rgb(if t.phase == Phase::Failed {
                p.line
            } else {
                p.accent
            }))
        };
        let mut header = row();
        if !compact {
            let heading = if t.phase == Phase::Ready {
                format!("{} is ready", t.title)
            } else {
                t.title.clone()
            };
            header = header.child(title(heading).text_size(px(17.)).min_w_0().truncate());
        }
        if t.phase != Phase::Ready {
            header = header.child(
                label(t.label(), p.accent)
                    .rounded_md()
                    .bg(rgb(p.raised))
                    .px_2()
                    .py_1(),
            );
        }
        header = header.child(div().flex_1());
        if t.cancellable() && !t.cancelling() {
            header = header.child(
                key(p, "Cancel", false, cx, |v, _, _| {
                    if let Some(t) = &v.transfer
                        && t.cancellable()
                    {
                        t.cancel.store(true, std::sync::atomic::Ordering::Release);
                    }
                })
                .id(if compact {
                    "cancel-inline"
                } else {
                    "cancel-transfer"
                }),
            );
        }
        if t.phase == Phase::Ready
            && let Some((id, mode)) = self.models().find(|(id, _)| *id == t.route)
        {
            let id = id.to_owned();
            header = header.child(key(p, "Open in Playground", true, cx, move |v, _, cx| {
                v.model = id.clone();
                v.select_mode(mode);
                v.open(Page::Playground, cx);
            }));
        }
        if t.phase == Phase::NeedsReload
            && control::address(&self.settings.endpoint).is_some()
            && self.busy.is_none()
        {
            header = header.child(key(p, "Retry reload", true, cx, |v, _, cx| {
                if v.busy.is_none() {
                    if let Some(p) = &mut v.transfer {
                        p.phase = Phase::Reloading;
                    }
                    v.reload_catalog(cx);
                    v.check_reload_started();
                }
            }));
        }
        if !t.active() {
            header = header.child(key(p, "Dismiss", false, cx, |v, _, _| v.transfer = None));
        }
        content = content.child(header);
        if !t.active() {
            if !t.message.is_empty() {
                content = content.child(
                    div()
                        .id("pull-result")
                        .max_h(px(120.))
                        .overflow_y_scroll()
                        .child(label(t.message.clone(), p.secondary)),
                );
            }
            return content;
        }
        if !t.filename.is_empty() {
            content = content.child(label(t.file_label(), p.secondary).truncate());
        }
        if let Some(n) = t.progress() {
            content = content.child(meter(n, p.accent));
        } else {
            content = content.child(
                div()
                    .rounded_md()
                    .h(px(5.))
                    .bg(rgb(p.accent))
                    .with_animation(
                        if compact {
                            "pulse-inline"
                        } else {
                            "pulse-transfer"
                        },
                        Animation::new(std::time::Duration::from_millis(1400))
                            .repeat()
                            .with_easing(pulsating_between(0.18, 0.8)),
                        |bar, alpha| bar.opacity(alpha),
                    ),
            );
        }
        if compact && t.progress().is_none() {
            return content;
        }
        let mut stats = row();
        if let Some(n) = t.progress() {
            stats = stats.child(label(format!("{:.0}%", 100. * n), p.accent));
        }
        if !compact {
            stats = stats.child(label(t.stats(), p.secondary));
        }
        content.child(stats)
    }

    fn pull_button(&self, name: String, id: &'static str, cx: &Cx) -> Div {
        if self.busy.is_some() {
            return muted_key(self.p, name);
        }
        div().child(key(self.p, name, false, cx, move |v, _, cx| {
            v.pull(id.into(), false, cx)
        }))
    }

    fn cartridge(&self, i: usize, cx: &Cx) -> Div {
        let p = self.p;
        let (name, id, color, ram) = PRESETS[i];
        let found = self
            .models()
            .find(|(s, mode)| {
                if id == "flux2-klein" {
                    *mode == Mode::Create && matches!(*s, "flux2-klein" | "flux" | "flux-klein")
                } else if ram == 0 {
                    *mode == Mode::Create && s.to_lowercase().contains(id)
                } else {
                    *mode == Mode::Chat && s.eq_ignore_ascii_case(id)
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
                    .find(|row| row["id"] == id)
                    .and_then(|row| row["fit"].as_str());
                match fit {
                    Some("FitsComfortably") => ("Fits available RAM", GREEN),
                    Some("FitsSmallerContext") => ("Fits with shorter context", AMBER),
                    Some("SwapActiveModel") => ("Unload active model first", AMBER),
                    Some("ExceedsMemory") => ("Full residency exceeds RAM", AMBER),
                    _ => ("Check runtime headroom", p.muted),
                }
            }
            _ if id == "qwen4-gsq-q3-k-xxs" => ("Check runtime headroom", p.muted),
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
                    .child(label(format!("ROM   /   0{}", i + 1), p.muted))
                    .child(row().gap_1().children(
                        (0..8).map(|_| div().w(px(3.)).h(px(14.)).bg(rgb(p.line)).rounded_sm()),
                    ))
                    .child(div().w(px(26.)).h(px(9.)).bg(rgb(p.canvas)).rounded_sm()),
            )
            .child(title(name).text_size(px(18.)))
            .child(row().child(led(fit.1)).child(label(fit.0, p.secondary)))
            .children(
                self.snapshot
                    .iter()
                    .flat_map(|s| &s.models)
                    .find(|r| r["id"] == id)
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
                        .child(label(layout(self.snapshot.as_ref(), id), p.secondary)),
                )
                .child(meter(available.unwrap_or_default() / ram as f32, color))
                .child(label(
                    match id {
                        "flux2-klein" => "8.92 GB disk · ~13 GiB RAM".to_owned(),
                        "qwen4" => "34.18 GB · 32 GiB+ recommended".to_owned(),
                        "qwen4-gsq-q3-k-xxs" => "16 GiB streamed · Preview".to_owned(),
                        _ => format!("{ram} GiB recommended minimum"),
                    },
                    p.muted,
                ))
        }
        if id == "qwen4-gsq-q3-k-xxs" {
            cart = cart.child(label("14.46 GB + 40.96 GB shared PLE", p.secondary));
        }
        if let Some(t) = active {
            return cart.child(self.transfer_panel(t, true, cx));
        }
        if let Some((model, mode)) = found {
            cart.child(key(p, format!("Open {name}"), true, cx, move |v, _, cx| {
                v.model = model.clone();
                v.select_mode(mode);
                v.open(Page::Playground, cx)
            }))
        } else if self
            .transfer
            .as_ref()
            .is_some_and(|t| t.spec == id && t.phase == Phase::NeedsReload)
        {
            cart.child(label("Installed locally · Reload catalog", p.secondary))
        } else if ram > 0 {
            cart.child(self.pull_button(format!("Pull {name}"), id, cx))
        } else {
            cart.child(label("Register with oxe models add", p.muted))
        }
    }
    fn image_card(&self, cx: &Cx) -> Div {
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
                .child(badge(format!(
                    "{} · {}",
                    family,
                    report["variant"].as_str().unwrap_or("variant ambiguous")
                )))
                .child(badge(
                    report["readiness"].as_str().unwrap_or("Unknown").into(),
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
                    v.model = "flux2-klein".into();
                    v.select_mode(Mode::Create);
                    v.open(Page::Playground, cx);
                }));
            }
            return card
                .child(label(
                    "Get the verified Q8_0 bundle with Qwen3 and VAE · 8.92 GB",
                    p.secondary,
                ))
                .child(div().id("inspect-klein").child(self.pull_button(
                    "Pull FLUX.2 Klein".into(),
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
    fn cartridges(&self, cx: &Cx) -> Div {
        let p = self.p;
        let mut grid = col();
        for first in (0..PRESETS.len()).step_by(2) {
            let mut cards = row().items_stretch().child(self.cartridge(first, cx));
            if first + 1 < PRESETS.len() {
                cards = cards.child(self.cartridge(first + 1, cx));
            }
            grid = grid.child(cards);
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
                            .child(title("Load Custom ROM").text_size(px(17.)))
                            .child(field(p, &self.hub))
                            .children([("Inspect", true), ("Pull ROM", false)].map(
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
    fn chat(&self, cx: &Cx) -> Div {
        let p = self.p;
        let mut transcript = col()
            .id("transcript")
            .track_scroll(&self.chat_scroll)
            .overflow_y_scroll()
            .h(px(294.))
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
                            match self.chat.timings["mode"].as_str() {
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
    pub(super) fn clear_chat(&mut self) {
        self.chat.clear(&mut self.busy);
    }
    fn studio(&self, cx: &Cx) -> Div {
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
        let plan = if self.fleet.topology["nodes"].is_array() {
            &self.fleet.topology["shared_prefill"]
        } else {
            self.snapshot
                .as_ref()
                .map_or(&Json::Null, |s| &s.cluster["shared_prefill"])
        };
        let links = if cluster {
            nodes.iter().map(|n| link(n, plan)).collect()
        } else {
            vec![]
        };
        let mut list = col();
        for (i, n) in nodes.iter().enumerate() {
            let name = n["name"].as_str().unwrap_or("Local");
            let route = if n["healthy"] == false {
                "OFFLINE"
            } else if cluster {
                link(n, plan).label()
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
                            .child(radar(links, self.node))
                            .children(prefill(plan).into_iter().map(|s| label(s, NIGHT.secondary))),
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
                            .child(label(silicon_name(selected), p.secondary))
                            .child(meter(value, p.accent))
                            .child(label(ram, p.muted))
                            .children(
                                node_metrics(selected)
                                    .into_iter()
                                    .map(|s| label(s, p.secondary)),
                            ),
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
        let binary = &self.cli_binary;
        let local = self.settings.local_endpoint();
        let path_status = if self.cli_on_path {
            "oxe available on Arcade’s PATH"
        } else {
            "oxe missing from Arcade’s PATH"
        };
        tools
            .child(label(path_status, p.secondary))
            .child(
                col()
                    .p_3()
                    .bg(rgb(p.canvas))
                    .rounded_lg()
                    .child(label(format!("Local MCP · {local}"), p.accent))
                    .child(label("oxe_generate_image · oxe_edit_image", p.secondary))
                    .child(label(
                        "oxe_speak · oxe_list_models · oxe_local_chat",
                        p.secondary,
                    ))
                    .child(label(
                        "Merge into .mcp.json or Codex config.toml. Use a writable workspace.",
                        p.muted,
                    ))
                    .child(row().flex_wrap().children([true, false].map(|claude| {
                        copy(
                            p,
                            if claude {
                                "Copy Claude Code JSON"
                            } else {
                                "Copy Codex TOML"
                            },
                            mcp_config(claude, &binary.to_string_lossy(), &local),
                            cx,
                        )
                    }))),
            )
            .child(label(
                "Default terminal app for Claude Code and Codex",
                p.secondary,
            ))
            .child(
                row().flex_wrap().children(
                    terminal::TERMINALS
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| oxe_control::settings::TERMINALS.contains(i))
                        .map(|(i, name)| {
                            key(p, *name, self.settings.terminal == i, cx, move |v, _, _| {
                                let _ = v.save(|s| s.terminal = i);
                            })
                        }),
                ),
            )
    }
    fn agent_action(&mut self, action: Option<(setup::Agent, AgentAction)>, cx: &mut Cx) {
        if self.agent_busy {
            return;
        }
        self.agent_busy = true;
        self.agent_note = "Reading agent settings…".into();
        let mut opts = setup::Options {
            url: self.settings.endpoint.clone(),
            ..Default::default()
        };
        if matches!(action, Some((_, AgentAction::Connect))) {
            let Some(model) = agent_model(
                self.models(),
                self.client_default(),
                self.local()["active_model"].as_str(),
            ) else {
                self.agent_busy = false;
                self.agent_note = "Connect requires a local text model.".into();
                return;
            };
            opts.model = model.to_owned();
            opts.mcp_command = self
                .cli_binary
                .to_str()
                .filter(|_| self.cli_binary.is_absolute())
                .map(str::to_owned);
            opts.mcp = opts.mcp_command.is_some();
        }
        cx.spawn(async move |this, cx| {
            let (entries, note) = cx
                .background_executor()
                .spawn(async move {
                    let mut note = String::new();
                    if let Some((a, op)) = action {
                        let result = match op {
                            AgentAction::Connect => setup::apply(a, &opts),
                            AgentAction::Check => setup::check(a, None, true),
                            AgentAction::Remove => setup::uninstall(a),
                        };
                        note = match result {
                            Ok(r) => format!("{} · {} OK. {}", a.name(), r.action, r.note),
                            Err(e) => format!("{} · {e}", a.name()),
                        };
                    }
                    (setup::list(), note)
                })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.agent_busy = false;
                match entries {
                    Ok(entries) => {
                        v.agents = entries;
                        v.agent_note = note;
                    }
                    Err(e) => v.agent_note = e,
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn client_default(&self) -> &str {
        self.snapshot
            .as_ref()
            .and_then(|s| s.integrations["model"].as_str())
            .unwrap_or(&self.model)
    }
    fn agent_settings(&self, cx: &Cx) -> Div {
        let p = self.p;
        let model = self.client_default();
        col()
            .child(title("Connect Coding Agents").text_size(px(18.)))
            .child(self.client_routes(cx))
            .child(label(
                format!("{model} · {} · MCP enabled", self.settings.endpoint),
                p.secondary,
            ))
            .child(label(
                "Cursor supports local MCP only. Set its model URL manually.",
                p.muted,
            ))
            .children(self.agents.iter().map(|entry| {
                let a = entry.agent;
                let (status, color) = match entry.status {
                    setup::Status::ConfiguredByOxe => ("Connected", p.accent),
                    setup::Status::NotConfigured => ("Not configured", p.muted),
                    setup::Status::Conflict => ("Conflict", p.text),
                };
                let action = if entry.status == setup::Status::ConfiguredByOxe {
                    AgentAction::Remove
                } else {
                    AgentAction::Connect
                };
                row()
                    .id(a.id())
                    .flex_wrap()
                    .child(label(a.name(), p.text).flex_1())
                    .child(
                        label(status, color)
                            .rounded_full()
                            .bg(rgb(p.raised))
                            .px_2()
                            .py_1(),
                    )
                    .children([AgentAction::Check, action].into_iter().map(|op| {
                        key(p, format!("{op:?}"), false, cx, move |v, _, cx| {
                            v.agent_action(Some((a, op)), cx)
                        })
                    }))
            }))
            .child(label(self.agent_note.clone(), p.secondary))
    }
    fn settings(&self, cx: &Cx) -> Div {
        let p = self.p;
        let toggle = |name: &str, on: bool| format!("{}   {name}", if on { "✓" } else { "○" });
        col().child(title("Settings"))
            .children(self.desktop.as_ref().map(|d| {
                col().child(title("Startup & Background").text_size(px(18.)))
                    .child(key(p, toggle(Item::Engine.title(), d.background), d.background, cx, |v, _, cx| v.toggle_login(Item::Engine, cx)))
                    .child(label("Run in background after closing Arcade. Starts the engine now and at login.", p.secondary))
                    .child(key(p, toggle(Item::Arcade.title(), d.login), d.login, cx, |v, _, cx| v.toggle_login(Item::Arcade, cx)))
            }))
            .child(key(p, toggle("Multi-stream concurrency", self.settings.multi_stream), self.settings.multi_stream, cx, |v, _, cx| {
                if v.save(|s| s.multi_stream = !s.multi_stream).is_ok() {v.apply_server_settings(cx);}
            }))
            .child(label("Let local chats and agents take turns.", p.secondary))
            .child(key(p, toggle("Latin-Only Fast Vocab", self.settings.latin_vocab_only), self.settings.latin_vocab_only, cx, |v, _, cx| {
                if v.save(|s| s.latin_vocab_only = !s.latin_vocab_only).is_ok() {v.apply_server_settings(cx);}
            }))
            .child(label("Skip non-Latin tokens for faster Qwen4 and Nemo CPU decode and lower RAM use. Restricts output even in strict mode.", p.secondary))
            .children(latin_status(self.local()).map(|s| label(s, p.secondary)))
            .child(label("Self-training drafter · NemoChonk and Qwen4", p.secondary))
            .child(row().children([("Auto (fast only)", None), ("On", Some(true)), ("Off", Some(false))].map(|(name, choice)| {
                key(p, name, self.settings.online_distill == choice, cx, move |v, _, cx| {
                    if v.save(|s| s.online_distill = choice).is_ok() {v.apply_server_settings(cx);}
                })
            })))
            .child(label("Requires a VTCM pack. Stop serving before reset.", p.secondary))
            .child(key(p, "Reset learned drafter", false, cx, |v, _, _| {
                v.note = match oxe_control::settings::reset_drafter() {
                    Ok(n) => format!("Removed {n} cached drafter packs."),
                    Err(e) => format!("Could not reset learned drafter. {e}"),
                };
            }))
            .child(self.tools(cx))
            .child(self.agent_settings(cx))
            .children(self.desktop.as_ref().map(|d| {
                col().child(title("Updates").text_size(px(18.)))
                    .child(key(p, toggle("Automatic update checks", self.settings.auto_check), self.settings.auto_check, cx, |v, _, _| {
                        let _ = v.save(|s| s.auto_check = !s.auto_check);
                    }))
                    .child(label("Release channel", p.secondary))
                    .child(row().children([("Stable (Recommended)", false), ("Dev", true)].map(|(name, dev)| {
                        key(p, name, d.channel_valid && self.settings.dev == dev, cx, move |v, _, cx| {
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
            .children(THEMES.iter().enumerate().filter(|(i,_)| oxe_control::settings::THEMES.contains(i)).map(|(i, name)| {
                key(p, *name, i == self.settings.theme, cx, move |v, _, _| {
                    if v.save(|s| s.theme = i).is_ok() {
                        v.p = v.settings.palette();
                    }
                })
            }))
            .child(label("Engine address", p.secondary)).child(label("CLI and MCP share local addresses. Remote addresses apply only to Arcade.", p.muted))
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
                            let changed = v.settings.endpoint != url;
                            if v.save(|s| s.endpoint = url).is_err() { return; }
                            if changed {
                                v.events = None;
                                v.clear_chat();
                                v.snapshot = None;
                                v.model.clear();
                                v.png = None
                            }
                            v.overlay = None;
                            v.refresh(cx)
                        }
                        Err(e) => v.note = e.to_string(),
                    }
                },
            )))
    }
    fn apply_server_settings(&mut self, cx: &mut Cx) {
        if self.busy.is_none() && self.snapshot.as_ref().is_some_and(|s| s.control.is_some()) {
            self.reload_catalog(cx);
        } else {
            self.note = "Saved. Reload the local catalogue when idle to apply.".into();
        }
    }

    pub(super) fn save(&mut self, edit: impl FnOnce(&mut Settings)) -> std::io::Result<()> {
        commit_settings(&mut self.settings, edit, preferences::save)
            .inspect_err(|e| self.note = e.to_string())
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
                )));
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
                    let mut text = format!("{name}  ·  {}", route_badge(row));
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
                .child(self.client_routes(cx))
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
    fn capability_labels_require_reported_data() {
        assert_eq!(latin_status(&Json::Null), None);
        assert_eq!(
            latin_status(&json!({"latin_vocab_only":{"qwen4":false,"nemo":true}})).unwrap(),
            "Server settings · Qwen4 Off · Nemo On"
        );
        assert_eq!(hexagon_status(&Json::Null), None);
        assert_eq!(stq_badge(&Json::Null), None);
        assert_eq!(
            stq_badge(&json!({"stq_sidecar_bytes": 1250000000})).unwrap(),
            "STQ :fast file · 1.25 GB"
        );
        let local =
            json!({"hardware":{"hexagon_v73":{"hmx_w4a8":true,"dsa":false,"vtcm_draft":true}}});
        assert_eq!(
            hexagon_status(&local).unwrap(),
            "Hexagon v73 · HMX W4A8 yes · DSA no · VTCM draft yes"
        );
    }

    #[test]
    fn live_prefill_shows_fresh_and_cached_tokens() {
        let mut local = json!({"hardware":{"throughput":{
            "phase":"prefill","prompt_tokens":2048,"prompt_total":4096,
            "cached_tokens":256,"prefill_tok_s":391.4
        }}});
        assert_eq!(
            throughput_status(&local).as_deref(),
            Some("PREFILL 391.4 tok/s  ·  2048/4096 tok  ·  256 cached")
        );
        assert_eq!(throughput_nav_badge(&local).as_deref(), Some("PF 391 t/s"));
        assert_eq!(prefill_progress(&local), Some(0.5));

        let live = &mut local["hardware"]["throughput"];
        live["prompt_tokens"] = json!(0);
        live["prompt_total"] = json!(0);
        live["cached_tokens"] = json!(4096);
        live["prefill_tok_s"] = Json::Null;
        assert_eq!(
            throughput_status(&local).as_deref(),
            Some("PREFILL —  ·  0/0 tok  ·  4096 cached")
        );
        assert_eq!(throughput_nav_badge(&local).as_deref(), Some("PF —"));
        assert_eq!(prefill_progress(&local), None);
    }

    #[test]
    fn live_decode_uses_flat_fallback_and_optional_prefill_rate() {
        let mut local = json!({"hardware": {}, "throughput":{
            "phase":"decode","generated_tokens":128,"decode_tok_s":42.3,"prefill_tok_s":391.4
        }});
        assert_eq!(
            throughput_status(&local).as_deref(),
            Some("DECODE 42.3 tok/s  ·  128 tok  ·  prefill 391.4 tok/s")
        );
        assert_eq!(throughput_nav_badge(&local).as_deref(), Some("42.3 t/s"));
        assert_eq!(prefill_progress(&local), None);
        local["throughput"]["prefill_tok_s"] = Json::Null;
        assert_eq!(
            throughput_status(&local).as_deref(),
            Some("DECODE 42.3 tok/s  ·  128 tok")
        );
    }

    #[test]
    fn idle_shows_last_turn_only_on_home() {
        let local = json!({"hardware":{"throughput":{"phase":"idle","last":{
            "prompt_tokens":4096,"cached_tokens":256,"generated_tokens":128,
            "prefill_tok_s":391.4,"decode_tok_s":42.3
        }}}});
        assert_eq!(
            throughput_status(&local).as_deref(),
            Some("Last turn  ·  prefill 391.4 tok/s  ·  decode 42.3 tok/s")
        );
        assert_eq!(throughput_nav_badge(&local), None);
        assert_eq!(prefill_progress(&local), None);
    }

    #[test]
    fn throughput_fields_are_optional_for_legacy_status() {
        for local in [
            Json::Null,
            json!({"hardware":{"active_backend":"CPU"},"state":"Busy"}),
            json!({"throughput":{"phase":"idle"}}),
        ] {
            assert_eq!(throughput_status(&local), None);
            assert_eq!(throughput_nav_badge(&local), None);
            assert_eq!(prefill_progress(&local), None);
        }
    }

    #[test]
    fn latin_vocab_toggle_commits_to_shared_preferences() {
        let mut settings = Settings::default();
        assert!(!settings.latin_vocab_only);
        commit_settings(
            &mut settings,
            |s| s.latin_vocab_only = !s.latin_vocab_only,
            |_, next| {
                assert_eq!(
                    serde_json::to_value(next).unwrap()["latin_vocab_only"],
                    true
                );
                Ok(())
            },
        )
        .unwrap();
        assert!(settings.latin_vocab_only);
    }

    #[test]
    fn concurrency_toggle_commits_to_shared_preferences() {
        let mut settings = Settings::default();
        commit_settings(
            &mut settings,
            |s| s.multi_stream = !s.multi_stream,
            |old, next| {
                assert!(old.multi_stream);
                assert_eq!(serde_json::to_value(next).unwrap()["multi_stream"], false);
                Ok(())
            },
        )
        .unwrap();
        assert!(!settings.multi_stream);
        commit_settings(
            &mut settings,
            |s| s.online_distill = Some(true),
            |old, next| {
                assert_eq!(old.online_distill, None);
                assert_eq!(serde_json::to_value(next).unwrap()["online_distill"], true);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(settings.online_distill, Some(true));
    }

    #[test]
    fn failed_save_keeps_live_endpoint() {
        let mut settings = Settings::default();
        let edit = |s: &mut Settings| s.endpoint = "http://[::1]:8123".into();
        assert!(
            commit_settings(&mut settings, edit, |_, _| Err(std::io::Error::other(
                "read-only"
            )))
            .is_err()
        );
        assert_eq!(settings, Settings::default());
        commit_settings(&mut settings, edit, |_, _| Ok(())).unwrap();
        assert_eq!(settings.endpoint, "http://[::1]:8123");
    }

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
            link(&json!({"iroh_origin":"oxe://abc"}), &Json::Null),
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

#[cfg(test)]
mod alignment {
    use super::*;

    #[test]
    fn unload_requires_an_idle_resident_model() {
        for (state, allowed) in [
            ("Ready", true),
            ("Hibernated", true),
            ("Busy", false),
            ("Empty", false),
            ("Loading", false),
            ("Offline", false),
        ] {
            assert_eq!(
                can_unload(&json!({"state": state, "active_model": "demo"})),
                allowed
            );
            assert!(!can_unload(&json!({"state": state})));
        }
        assert!(!can_unload(
            &json!({"state":"Hibernated","active_model":"demo","active_requests":1})
        ));
        assert!(!can_unload(
            &json!({"state":"Ready","active_model":"demo","queued_requests":1})
        ));
    }

    #[test]
    fn agent_connect_uses_only_catalog_text_models() {
        let rows = [
            json!({"id":"flux:strict","kind":"image","base_id":"flux","mode":"strict"}),
            json!({"id":"voice","kind":"speech"}),
            json!({"id":"first","kind":"text","mode":"strict"}),
            json!({"id":"active","kind":"text","mode":"strict"}),
        ];
        for selected in ["flux", "voice"] {
            assert_eq!(
                agent_model(choices(&rows), selected, Some("active")),
                Some("active")
            );
            assert_eq!(
                agent_model(choices(&rows), selected, Some("voice")),
                Some("first")
            );
            assert_eq!(agent_model(choices(&rows[..2]), selected, None), None);
        }
        assert_eq!(
            agent_model(choices(&rows), "first", Some("active")),
            Some("first")
        );
    }

    #[test]
    fn status_and_child_health_keep_zero_distinct_from_missing() {
        assert_eq!(
            silicon_name(&json!({"platform":"linux","silicon":"apple,t8103"})),
            "Apple Silicon · apple,t8103 · Linux"
        );
        assert!(silicon_name(&json!({"silicon":"qcom,x1e80100"})).starts_with("Snapdragon X"));
        let child: oxe_control::status::EngineTelemetry =
            serde_json::from_str(r#"{"status":"ok"}"#).unwrap();
        assert_eq!(child.process_swap_bytes, None);
        let status = json!({"hardware":{"silicon":"Apple M4","os":"macos","active_backend":"Metal prefill",
            "available_accelerators":["Metal"], "process_swap_bytes":0,"expert_slots_per_layer":86,"experts_per_layer":256},
            "state":"Ready","model":"qwen4","active_requests":0,"queued_requests":0});
        let dto: oxe_control::status::ControlStatus = serde_json::from_value(status).unwrap();
        let local = control::status(&json!(dto));
        assert_eq!(backend(&local), "Metal prefill");
        assert_eq!(local["active_model"], "qwen4");
        assert!(residency(&local).contains("0 B"));
        assert!(residency(&local).contains("86/256"));
        assert!(!residency(&Json::Null).contains("0 B"));
        assert_eq!(
            memory(&json!({"total_memory_bytes":0,"available_memory_bytes":1})).1,
            0.
        );
    }

    #[test]
    fn fleet_shows_measured_links_and_fallback_without_fingerprints() {
        let fleet: Json = serde_json::from_str(r#"{"nodes":[{"healthy":true,"rtt_ms":2.25,"link_mbps":726.4,"cache_epoch":3,"prefix":{"epoch":3,"blocks":["digest"],"model":"demo","ttl_ms":60000}}],"shared_prefill":{"policy":"auto","enabled":true,"last_decision":"fallback","helper_node":"helper","decode_node":"local","active_transfers":0}}"#).unwrap();
        let node = &fleet["nodes"][0];
        assert_eq!(
            node_metrics(node),
            [
                "RTT 2.25 ms",
                "Link probe 726.4 Mbps",
                "Warm prefix hint · demo"
            ]
        );
        let plan = prefill(&fleet["shared_prefill"]).join(" ");
        assert!(
            plan.contains("auto") && plan.contains("fallback") && plan.contains("Helper helper")
        );
        let helper = json!({"name":"worker","healthy":true});
        let streaming = json!({"last_decision":"streaming","helper_node":"worker"});
        assert!(matches!(link(&helper, &streaming), Link::Streaming));
        assert!(matches!(
            link(&helper, &fleet["shared_prefill"]),
            Link::Online
        ));
        assert!(node_metrics(&Json::Null).is_empty() && prefill(&Json::Null).is_empty());
    }

    #[test]
    fn mcp_setup_is_parseable_for_both_clients() {
        let binary = "/Applications/OXE Arcade.app/Contents/MacOS/oxe";
        let endpoint = "http://127.0.0.1:9010";
        let claude: Json = serde_json::from_str(&mcp_config(true, binary, endpoint)).unwrap();
        let codex: toml::Table = toml::from_str(&mcp_config(false, binary, endpoint)).unwrap();
        for entry in [
            &claude["mcpServers"]["oxe"],
            &json!(codex)["mcp_servers"]["oxe"],
        ] {
            assert_eq!(entry["command"], binary);
            assert_eq!(entry["args"], json!(["mcp", "--endpoint", endpoint]));
        }
        assert_eq!(
            codex["mcp_servers"]["oxe"]["tool_timeout_sec"].as_integer(),
            Some(900)
        );
    }
}
