//! Mount inside a gpui_component::Root after gpui_component::init.
mod client;
mod control;
mod instruments;
mod terminal;
pub mod theme;
mod views;

use client::{Event, Snapshot};
use gpui::{AppContext, Context, Entity, Image, ImageFormat, ScrollHandle, Window};
use gpui_component::input::{InputEvent, InputState};
use serde_json::{Value as Json, json};
use std::sync::Arc;
use theme::{Palette, Settings};

#[derive(Clone, Copy, PartialEq, Eq)]
enum Page {
    Home,
    Models,
    Playground,
    Fleet,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Overlay {
    Settings,
    Pair,
    Integrations,
    Explain,
    Selector,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    Chat,
    Talk,
    Create,
}
const RESOLUTIONS: [usize; 4] = [512, 1024, 2048, 4096];
const QUALITY: [&str; 3] = ["fast", "turbo", "strict"];
const PRESETS: [(&str, &str, u32, u64); 5] = [
    ("Qwen4 35B A3B", "qwen4", theme::GREEN, 30),
    ("MiniCPM5 15B", "minicpm5", theme::CYAN, 15),
    ("Nanbeige 3B", "nanbeige", theme::GREEN, 8),
    ("FLUX.2 Klein", "flux", theme::MAGENTA, 0),
    ("Ideogram 4.6", "ideogram", theme::MAGENTA, 0),
];
fn kind(row: &Json) -> Mode {
    match row["kind"].as_str() {
        Some("image") => Mode::Create,
        Some("speech" | "audio" | "realtime" | "tts") => Mode::Talk,
        _ if row["oxe_hints"]["speech"] == true => Mode::Talk,
        _ => Mode::Chat,
    }
}
fn image_base_id(id: &str) -> &str {
    [":fast", ":turbo", ":strict"]
        .into_iter()
        .find_map(|s| id.strip_suffix(s))
        .unwrap_or(id)
}

struct Engine(std::process::Child);
impl Drop for Engine {
    fn drop(&mut self) {
        if matches!(self.0.try_wait(), Ok(None)) {
            let result = std::process::Command::new("/bin/kill")
                .arg("-TERM")
                .arg(self.0.id().to_string())
                .status();
            if result.is_ok_and(|s| s.success()) {
                let _ = self.0.wait();
            }
        }
    }
}

fn route_badge(row: &Json) -> &'static str {
    match row["mode"].as_str() {
        Some("strict") => "STRICT ✓",
        Some("fast") => "FAST",
        Some("turbo") => "TURBO",
        _ => "CUSTOM ROUTE",
    }
}

pub struct OxeArcadeView {
    engine: Option<Engine>,
    events: Option<gpui::Task<()>>,
    retry: Option<String>,
    settings: Settings,
    p: Palette,
    page: Page,
    overlay: Option<Overlay>,
    mode: Mode,
    snapshot: Option<Snapshot>,
    model: String,
    node: usize,
    busy: Option<&'static str>,
    note: String,
    endpoint: Entity<InputState>,
    prompt: Entity<InputState>,
    hub: Entity<InputState>,
    mesh: Entity<InputState>,
    source: Entity<InputState>,
    turns: Vec<Json>,
    temperature: u8,
    timings: Json,
    ttft: Option<u128>,
    wave: Vec<f32>,
    png: Option<Arc<Image>>,
    resolution: usize,
    quality: usize,
    seed: Option<u32>,
    progress: f32,
    scroll: ScrollHandle,
    chat_scroll: ScrollHandle,
}
impl OxeArcadeView {
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let settings = Settings::load();
        let mut input = |hint: &'static str, value: String| {
            cx.new(|cx| {
                InputState::new(window, cx)
                    .placeholder(hint)
                    .default_value(value)
            })
        };
        let mut view = Self {
            endpoint: input("API origin", settings.endpoint.clone()),
            prompt: input("Type a message or prompt…", String::new()),
            mesh: input("oxe://…", String::new()),
            hub: input("https://huggingface.co/owner/repository", String::new()),
            source: input("Optional edit source · local PNG path", String::new()),
            p: settings.palette(),
            settings,
            page: Page::Home,
            overlay: None,
            mode: Mode::Chat,
            engine: None,
            events: None,
            retry: None,
            snapshot: None,
            model: String::new(),
            node: 0,
            busy: None,
            note: String::new(),
            turns: vec![],
            temperature: 6,
            timings: Json::Null,
            ttft: None,
            wave: vec![],
            png: None,
            resolution: 0,
            quality: 2,
            seed: None,
            progress: 0.,
            scroll: ScrollHandle::new(),
            chat_scroll: ScrollHandle::new(),
        };
        cx.subscribe(&view.mesh, |_, _, event: &InputEvent, cx| {
            if matches!(event, InputEvent::Change) {
                cx.notify()
            }
        })
        .detach();
        cx.subscribe_in(&view.prompt, window, |v, _, event: &InputEvent, w, cx| {
            if matches!(event, InputEvent::PressEnter { .. })
                && v.page == Page::Playground
                && v.overlay.is_none()
            {
                v.submit(w, cx);
                cx.notify();
            }
        })
        .detach();
        cx.observe_window_activation(window, |v, w, cx| {
            if w.is_window_active()
                && v.overlay.is_none()
                && matches!(v.page, Page::Home | Page::Fleet)
            {
                v.refresh(cx);
                cx.notify();
            }
        })
        .detach();
        cx.on_app_quit(|v, _| {
            v.events = None;
            v.engine = None;
            async {}
        })
        .detach();
        view.refresh(cx);
        view
    }
    fn models(&self) -> impl Iterator<Item = (&str, Mode)> {
        self.snapshot
            .iter()
            .flat_map(|s| &s.models)
            .filter_map(|row| {
                let id = row["id"].as_str()?;
                (!id.is_empty() && (kind(row) != Mode::Create || image_base_id(id) == id))
                    .then_some((id, kind(row)))
            })
    }
    fn select_mode(&mut self, mode: Mode) {
        self.mode = mode;
        if !self.models().any(|(id, m)| m == mode && id == self.model) {
            let id = self
                .models()
                .find(|(_, m)| *m == mode)
                .map(|(id, _)| id.to_owned())
                .unwrap_or_default();
            self.model = id;
        }
    }
    fn start_engine(&mut self, cx: &mut Context<Self>) {
        if self.busy.is_some() || self.snapshot.is_some() {
            return;
        }
        let Some(addr) = control::address(&self.settings.endpoint) else {
            return;
        };
        if let Some(engine) = &mut self.engine {
            match engine.0.try_wait() {
                Ok(Some(_)) => self.engine = None,
                _ => {
                    self.note =
                        "Arcade already started an engine. Check the endpoint and refresh.".into();
                    return;
                }
            }
        }
        match std::process::Command::new(terminal::resolve_sibling_oxe())
            .arg("serve")
            .arg("--listen")
            .arg(addr.to_string())
            .spawn()
        {
            Ok(child) => self.engine = Some(Engine(child)),
            Err(e) => {
                self.note = format!("Cannot start oxe serve: {e}");
                return;
            }
        }
        let url = self.settings.endpoint.clone();
        self.work("Starting", cx, move |tx| {
            for _ in 0..50 {
                if std::net::TcpStream::connect_timeout(
                    &addr,
                    std::time::Duration::from_millis(100),
                )
                .is_ok()
                {
                    tx.send_blocking(Event::Snapshot(Box::new(client::discover(&url)?)))?;
                    return Ok(());
                }
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            Err("Engine unavailable. Pull a model in Models, then start again or refresh.".into())
        });
    }

    fn listen(&mut self, addr: std::net::SocketAddr, cx: &mut Context<Self>) {
        let sub = control::subscribe(addr);
        self.events = Some(cx.spawn(async move |this, cx| {
            while let Ok(update) = sub.updates.recv().await {
                if this
                    .update(cx, |v, cx| {
                        let Some(s) = &mut v.snapshot else {
                            return;
                        };
                        match update {
                            control::Update::Snapshot(local, jobs) => {
                                s.local = local;
                                s.jobs = jobs;
                            }
                            control::Update::Status(local) => s.local = local,
                            control::Update::Jobs(jobs) => s.jobs = jobs,
                            control::Update::Disconnected(e) => {
                                v.snapshot = None;
                                v.model.clear();
                                v.note = format!(
                                    "Control stream disconnected ({e}). Refresh to reconnect."
                                );
                            }
                        }
                        cx.notify()
                    })
                    .is_err()
                {
                    break;
                }
            }
            drop(sub);
        }));
    }
    fn refresh(&mut self, cx: &mut Context<Self>) {
        if self.busy.is_some() {
            return;
        }
        self.events = None;
        let url = self.settings.endpoint.clone();
        self.work("Connecting", cx, move |tx| {
            tx.send_blocking(Event::Snapshot(Box::new(client::discover(&url)?)))?;
            Ok(())
        })
    }
    fn work(
        &mut self,
        label: &'static str,
        cx: &mut Context<Self>,
        f: impl FnOnce(&async_channel::Sender<Event>) -> client::Result<()> + Send + 'static,
    ) {
        if self.busy.is_some() {
            return;
        }
        self.busy = Some(label);
        self.note.clear();
        let (tx, rx) = async_channel::bounded(32);
        std::thread::spawn(move || {
            if let Err(e) = f(&tx) {
                let _ = tx.send_blocking(Event::Failed(e.to_string()));
            }
        });
        cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this
                    .update(cx, |view, cx| {
                        view.receive(event, cx);
                        cx.notify()
                    })
                    .is_err()
                {
                    return;
                }
            }
            let _ = this.update(cx, |v, cx| {
                v.busy = None;
                v.wave.clear();
                cx.notify()
            });
        })
        .detach();
    }
    fn receive(&mut self, event: Event, cx: &mut Context<Self>) {
        match event {
            Event::Snapshot(data) => {
                if let Some(addr) = data.control {
                    self.listen(addr, cx);
                }
                self.snapshot = Some(*data);
                if self.model.is_empty() && self.page != Page::Playground {
                    self.model = self.local()["active_model"]
                        .as_str()
                        .unwrap_or_default()
                        .to_owned();
                    let mode = self
                        .models()
                        .find(|(id, _)| *id == self.model)
                        .or_else(|| self.models().next())
                        .map(|(_, m)| m);
                    if let Some(mode) = mode {
                        self.mode = mode
                    }
                }
                self.select_mode(self.mode);
                if self.model.is_empty() && self.page == Page::Home {
                    let fallback = self.models().next().map(|(_, mode)| mode);
                    if let Some(mode) = fallback {
                        self.select_mode(mode)
                    }
                }
                if self.node >= self.nodes().len() {
                    self.node = 0
                }
            }
            Event::Failed(msg) => {
                if self.busy == Some("Generating") {
                    self.turns.pop();
                    self.retry = self
                        .turns
                        .pop()
                        .and_then(|t| t["content"].as_str().map(str::to_owned));
                }
                if self.busy == Some("Connecting") {
                    self.snapshot = None;
                    self.model.clear()
                }
                self.note = if self.busy == Some("Connecting") && msg.contains("Connection refused")
                {
                    format!(
                        "Cannot reach {}. Start the engine or choose Refresh.",
                        self.settings.endpoint
                    )
                } else {
                    msg
                };
            }
            Event::Note(msg) => {
                if self.busy == Some("Downloading") {
                    self.progress = 1.;
                }
                self.note = msg
            }
            Event::Progress(msg) => {
                if let Some(n) = client::progress(&msg) {
                    self.progress = n
                }
                self.note = msg
            }
            Event::Delta(text, ms) => {
                self.ttft.get_or_insert(ms);
                if let Some(Json::String(s)) =
                    self.turns.last_mut().and_then(|t| t.get_mut("content"))
                {
                    s.push_str(&text)
                }
                self.chat_scroll.scroll_to_bottom();
            }
            Event::Timings(t) => self.timings = t,
            Event::Wave(samples) => self.wave = samples,
            Event::Image(png) => {
                self.png = Some(Arc::new(Image::from_bytes(ImageFormat::Png, png)))
            }
        }
    }
    fn selected(&self) -> &Json {
        self.snapshot
            .iter()
            .flat_map(|s| &s.models)
            .find(|r| r["id"] == self.model)
            .unwrap_or(&Json::Null)
    }
    fn local(&self) -> &Json {
        self.snapshot
            .as_ref()
            .map(|s| &s.local)
            .unwrap_or(&Json::Null)
    }
    fn nodes(&self) -> &[Json] {
        self.snapshot
            .as_ref()
            .map(|s| {
                s.cluster["nodes"]
                    .as_array()
                    .map(Vec::as_slice)
                    .unwrap_or_else(|| std::slice::from_ref(&s.local))
            })
            .unwrap_or_default()
    }
    fn pull(&mut self, spec: String, dry: bool, cx: &mut Context<Self>) {
        self.progress = 0.;
        self.work(
            if dry { "Inspecting" } else { "Downloading" },
            cx,
            move |tx| client::pull(&spec, dry, tx),
        )
    }
    fn submit(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.busy.is_some() {
            return;
        }
        let prompt = self.prompt.read(cx).value().trim().to_owned();
        self.submit_prompt(prompt, Some(window), cx);
    }
    fn submit_prompt(
        &mut self,
        prompt: String,
        composer: Option<&mut Window>,
        cx: &mut Context<Self>,
    ) {
        if prompt.is_empty() || prompt.len() > 16384 {
            self.note = "Enter a prompt of 1–16384 bytes.".into();
            return;
        }
        if self.model.is_empty() {
            self.note = "Select a configured model first.".into();
            return;
        }
        let model = &self.model;
        let (path, payload, label) = match self.mode {
            Mode::Chat => {
                self.ttft = None;
                self.timings = Json::Null;
                if self.turns.len() >= 64 {
                    self.note = "Start a new chat after 32 turns.".into();
                    return;
                }
                self.retry = None;
                self.turns.push(json!({"role":"user","content":prompt}));
                let mut body = json!({
                    "model":model,"messages":self.turns,"temperature":self.temperature as f32/10.,
                    "stream":true,"stream_options":{"include_usage":true}
                });
                if self.selected()["mode"] == "strict" {
                    body["oxe_mode"] = json!("strict");
                }
                self.turns.push(json!({"role":"assistant","content":""}));
                if let Some(window) = composer {
                    self.prompt.update(cx, |s, cx| s.set_value("", window, cx));
                }
                ("chat/completions", body, "Generating")
            }
            Mode::Talk => {
                let voice = self.selected()["oxe_hints"]["voice"]
                    .as_str()
                    .unwrap_or("fish");
                (
                    "audio/speech",
                    json!({"model":model,"input":prompt,"voice":voice,"response_format":"wav"}),
                    "Reading aloud",
                )
            }
            Mode::Create => {
                let side = RESOLUTIONS[self.resolution];
                let route = format!("{model}:{}", QUALITY[self.quality]);
                if !self
                    .snapshot
                    .iter()
                    .flat_map(|s| &s.models)
                    .any(|r| r["id"] == route)
                {
                    self.note = format!(
                        "{route} is unavailable. Check the image model aliases in oxe serve."
                    );
                    return;
                }
                let mut body = json!({
                    "model":route,"prompt":prompt,"size":format!("{side}x{side}"),
                    "response_format":"b64_json","output_format":"png"
                });
                if let Some(seed) = self.seed {
                    body["seed"] = json!(seed)
                }
                let source = self.source.read(cx).value();
                let path = if source.trim().is_empty() {
                    "images/generations"
                } else {
                    body["source_path"] = json!(source.trim());
                    "images/edits"
                };
                (path, body, "Developing")
            }
        };
        let base = self.settings.endpoint.clone();
        self.work(label, cx, move |tx| {
            client::submit(&base, path, payload, tx)
        });
    }
    fn export(&mut self, cx: &mut Context<Self>) {
        let Some(image) = self.png.clone() else {
            return;
        };
        let path = cx.prompt_for_new_path(
            &std::env::home_dir().unwrap_or_default(),
            Some("OXE Arcade.png"),
        );
        cx.spawn(async move |this, cx| {
            if let Ok(Ok(Some(path))) = path.await {
                let result = cx
                    .background_executor()
                    .spawn(async move { std::fs::write(path, &image.bytes) })
                    .await;
                let _ = this.update(cx, |v, cx| {
                    v.note = result.map_or_else(|e| e.to_string(), |_| "PNG exported".into());
                    cx.notify()
                });
            }
        })
        .detach()
    }
}

#[test]
fn catalog_modalities_and_aliases() {
    assert_eq!(image_base_id("qwen4:1m:turbo"), "qwen4:1m");
    assert_eq!(image_base_id("qwen4:fast"), "qwen4");
    assert_eq!(image_base_id("ideogram:strict"), "ideogram");
    assert!(kind(&json!({"kind":"audio"})) == Mode::Talk);
    assert!(kind(&json!({"kind":"image"})) == Mode::Create);
    assert!(kind(&json!({"id":"qwen4"})) == Mode::Chat);
}

#[test]
fn mode_is_never_inferred_from_id() {
    assert_eq!(route_badge(&json!({"id":"qwen4:strict"})), "CUSTOM ROUTE");
    assert_eq!(route_badge(&json!({"id":"qwen4","mode":"turbo"})), "TURBO");
    assert_eq!(
        route_badge(&json!({"id":"alias","mode":"strict"})),
        "STRICT ✓"
    );
}

#[test]
fn owned_listener_receives_term_on_drop() {
    use std::io::BufRead;
    let mut child = std::process::Command::new("/bin/sh")
        .args([
            "-c",
            "trap 'echo stopped; exit 0' TERM; echo started; while :; do sleep 0.1; done",
        ])
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    assert_eq!(lines.next().unwrap().unwrap(), "started");
    drop(Engine(child));
    assert_eq!(lines.next().unwrap().unwrap(), "stopped");
}
