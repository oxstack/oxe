//! Mount inside a gpui_component::Root after gpui_component::init.
mod advertise;
use advertise::AdvertiseDraft;
mod autostart;
#[cfg(target_os = "macos")]
mod cli_path;
mod client;
mod control;
mod fleet;
mod instruments;
mod pull;
mod terminal;
pub mod theme;
mod updater;
mod views;

use autostart::Item;
use pull::{ActivePull, Phase};

use client::{Event, Snapshot};
use gpui::{AppContext, Context, Entity, Image, ImageFormat, ScrollHandle, Window};
use gpui_component::input::{InputEvent, InputState};
use serde_json::{Value as Json, json};
use std::sync::Arc;
use theme::{Appearance, Palette, Settings};
#[path = "../../../../../crates/oxe-cli/src/preferences.rs"]
mod preferences;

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
const PRESETS: [(&str, &str, u32, u64); 6] = [
    ("Qwen4 35B A3B · UD-Q4_K_S", "qwen4", theme::GREEN, 32),
    (
        "Qwen4 35B A3B · Q3_K_XXS",
        "qwen4-gsq-q3-k-xxs",
        theme::CYAN,
        16,
    ),
    ("MiniCPM5 15B", "minicpm5", theme::CYAN, 15),
    ("Nanbeige 3B", "nanbeige", theme::GREEN, 8),
    ("FLUX.2 Klein", "flux2-klein", theme::MAGENTA, 13),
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
fn can_unload(local: &Json) -> bool {
    local["state"].as_str().is_some_and(|state| {
        state.eq_ignore_ascii_case("ready") || state.eq_ignore_ascii_case("hibernated")
    }) && local["active_model"]
        .as_str()
        .is_some_and(|id| !id.is_empty())
        && local["active_requests"].as_u64().unwrap_or_default() == 0
        && local["queued_requests"].as_u64().unwrap_or_default() == 0
        && local["busy"].as_bool() != Some(true)
}

fn image_resolutions(model: &Json) -> &'static [usize] {
    let max = model["max_image_side"].as_u64().unwrap_or(u64::MAX);
    &RESOLUTIONS[..RESOLUTIONS
        .partition_point(|&side| side as u64 <= max)
        .max(1)]
}

#[test]
fn image_resolution_limit() {
    assert_eq!(
        image_resolutions(&json!({"max_image_side":1024})),
        &[512, 1024]
    );
    assert_eq!(image_resolutions(&json!({})), &RESOLUTIONS);
}

fn image_route<'a>(rows: &'a [Json], base: &str, mode: &str) -> Option<&'a str> {
    rows.iter().find_map(|row| {
        (row["kind"] == "image" && row["base_id"] == base && row["mode"] == mode)
            .then(|| row["id"].as_str())
            .flatten()
            .filter(|id| !id.is_empty())
    })
}

fn image_quality(rows: &[Json], base: &str, current: usize) -> usize {
    if image_route(rows, base, QUALITY[current]).is_some() {
        return current;
    }
    QUALITY
        .iter()
        .position(|mode| image_route(rows, base, mode).is_some())
        .unwrap_or(current)
}

fn choices(rows: &[Json]) -> impl Iterator<Item = (&str, Mode)> {
    let mut images = std::collections::HashSet::new();
    rows.iter().filter_map(move |row| {
        let id = row["id"].as_str().filter(|id| !id.is_empty())?;
        let mode = kind(row);
        if row["advertised"] == false {
            return None;
        }
        if mode == Mode::Chat
            && !match row["mode"].as_str() {
                Some(mode) if row["base_id"].is_string() => oxe_control::catalog::ModelRoute {
                    base_id: row["base_id"].as_str().unwrap_or(id),
                    mode,
                    kind: row["kind"].as_str().unwrap_or("text"),
                }
                .selectable_text(),
                legacy => oxe_control::catalog::visible_text(id, legacy),
            }
        {
            return None;
        }
        if mode != Mode::Create {
            return Some((id, mode));
        }
        let base = row["base_id"].as_str()?;
        (!base.is_empty() && QUALITY.contains(&row["mode"].as_str()?) && images.insert(base))
            .then_some((base, mode))
    })
}

fn layout(snapshot: Option<&Snapshot>, preset: &str) -> &'static str {
    if preset == "flux2-klein" {
        return "4B Q8_0 · Qwen3 encoder + VAE";
    }
    let draft = snapshot
        .and_then(|s| {
            s.curated
                .iter()
                .find(|r| r["id"] == preset && r["kind"] == "text")
        })
        .and_then(|r| r["draft"].as_str());
    match draft {
        Some("single-file built-in blk.40 MTP + SAM")
            if preset == "qwen4" && snapshot.is_some_and(|s| s.single_file_qwen4_mtp) =>
        {
            "Single file · blk.40 MTP + SAM"
        }
        Some("built-in MTP + SAM, shared BF16 PLE") => "MTP + SAM · shared BF16 PLE",
        Some("DSpark") => "Companion · DSpark",
        Some("DFlash2") => "Companion · DFlash2",
        _ => "Layout unreported",
    }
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

#[derive(Default)]
struct Desktop {
    background: bool,
    login: bool,
    #[cfg(target_os = "macos")]
    terminal_installed: bool,
    channel_valid: bool,
    checking: bool,
    update: String,
    offer: Option<updater::Offer>,
}
#[derive(Default)]
struct Fleet {
    master: Option<Arc<fleet::Master>>,
    topology: Json,
    polling: Option<gpui::Task<()>>,
    route_chat: bool,
    agent: Option<Engine>,
    events: Option<gpui::Task<()>>,
    address: Option<String>,
    status: &'static str,
    joining: bool,
    stopping: bool,
}

#[derive(Default)]
struct Chat {
    turns: Vec<Json>,
    retry: Option<String>,
    timings: Json,
    ttft: Option<u128>,
    // Dropping the task closes the callback receiver, including queued failures.
    generation: Option<gpui::Task<()>>,
}

impl Chat {
    fn leave_fleet(&mut self, fleet: &mut Fleet, busy: &mut Option<&'static str>) {
        if std::mem::take(&mut fleet.route_chat) {
            self.clear(busy);
        }
    }

    fn clear(&mut self, busy: &mut Option<&'static str>) {
        *self = Self::default();
        if *busy == Some("Generating") {
            *busy = None;
        }
    }
}

pub struct OxeArcadeView {
    fleet: Fleet,
    join_key: Entity<InputState>,
    peer: Entity<InputState>,
    desktop: Option<Desktop>,
    engine: Option<Engine>,
    events: Option<gpui::Task<()>>,
    chat: Chat,
    cli_binary: std::path::PathBuf,
    cli_on_path: bool,
    settings: Settings,
    p: Palette,
    page: Page,
    overlay: Option<Overlay>,
    mode: Mode,
    snapshot: Option<Snapshot>,
    advertise: Option<AdvertiseDraft>,
    status_revision: u64,
    model: String,
    node: usize,
    busy: Option<&'static str>,
    note: String,
    agents: Vec<oxe_control::agent_setup::Entry>,
    agent_busy: bool,
    agent_note: String,
    endpoint: Entity<InputState>,
    prompt: Entity<InputState>,
    image_pointer: Entity<InputState>,
    image_result: Option<(String, Json)>,
    image_pending: bool,
    hub: Entity<InputState>,
    mesh: Entity<InputState>,
    source: Entity<InputState>,
    temperature: u8,
    wave: Vec<f32>,
    png: Option<Arc<Image>>,
    resolution: usize,
    quality: usize,
    seed: Option<u32>,
    transfer: Option<ActivePull>,
    scroll: ScrollHandle,
    chat_scroll: ScrollHandle,
}
impl OxeArcadeView {
    pub fn standalone(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mut view = Self::new(window, cx);
        view.desktop = Some(Desktop::default());
        view.sync_desktop();
        if view.settings.auto_check {
            view.check_updates(cx);
        }
        view
    }
    fn sync_desktop(&mut self) {
        let Some(d) = &mut self.desktop else { return };
        d.background = Item::Engine.enabled();
        d.login = Item::Arcade.enabled();
        #[cfg(target_os = "macos")]
        {
            d.terminal_installed = cli_path::installed();
        }
        let channel = updater::channel();
        d.channel_valid = channel.is_ok();
        match channel {
            Ok(dev) if self.settings.dev != dev => {
                self.settings.dev = dev;
                d.offer = None;
                d.update.clear();
            }
            Err(e) => {
                d.offer = None;
                d.update = e.to_string();
            }
            _ => {}
        }
    }

    #[cfg(target_os = "macos")]
    fn toggle_terminal(&mut self, cx: &mut Context<Self>) {
        if self.busy.is_some() {
            return;
        }
        self.busy = Some("Changing Terminal settings");
        let enable = !cli_path::installed();
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { cli_path::change(enable) })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.busy = None;
                v.sync_desktop();
                v.note = result.err().map(|e| e.to_string()).unwrap_or_default();
                cx.notify();
            });
        })
        .detach();
    }

    fn check_updates(&mut self, cx: &mut Context<Self>) {
        let Some(desktop) = &mut self.desktop else {
            return;
        };
        if desktop.checking || !desktop.channel_valid {
            return;
        }
        desktop.checking = true;
        desktop.offer = None;
        desktop.update = "Checking for updates…".into();
        let dev = self.settings.dev;
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { updater::check(dev) })
                .await;
            let _ = this.update(cx, |v, cx| {
                let Some(d) = &mut v.desktop else { return };
                d.checking = false;
                if !d.channel_valid || v.settings.dev != dev {
                    cx.notify();
                    return;
                }
                match result {
                    Ok(check) => {
                        d.update = check.message;
                        d.offer = check.offer;
                    }
                    Err(e) => d.update = format!("Update check failed: {e}"),
                }
                cx.notify()
            });
        })
        .detach();
    }
    fn install_update(&mut self, cx: &mut Context<Self>) {
        if self.busy.is_some() {
            self.note = "Wait for the current job to finish.".into();
            return;
        }
        let Some(d) = &mut self.desktop else { return };
        if !d.channel_valid || updater::channel().ok() != Some(self.settings.dev) {
            d.offer = None;
            d.update = "Release channel changed. Check for updates again.".into();
            return;
        }
        let Some(offer) = d.offer.take() else { return };
        d.checking = true;
        d.update = "Installing update…".into();
        self.busy = Some("Updating");
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { updater::install(offer) })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.busy = None;
                let Some(d) = &mut v.desktop else { return };
                d.checking = false;
                d.update = match result {
                    Ok(message) => {
                        #[cfg(target_os = "macos")]
                        cx.quit();
                        message
                    }
                    Err(e) => format!("Update failed: {e}"),
                };
                v.note = d.update.clone();
                cx.notify()
            });
        })
        .detach();
    }
    fn toggle_login(&mut self, item: Item, cx: &mut Context<Self>) {
        if self.busy.is_some() {
            self.note = "Wait for the current job to finish.".into();
            return;
        }
        if self.desktop.is_none() {
            return;
        }
        let addr = control::address(&self.settings.endpoint);
        let enable = !item.enabled();
        self.busy = Some("Changing login settings");
        let mut child = if item == Item::Engine && enable {
            self.engine.take()
        } else {
            None
        };
        cx.spawn(async move |this, cx| {
            let (result, child) = cx
                .background_executor()
                .spawn(async move {
                    let result = autostart::change(item, enable, addr, &mut child);
                    (result, child)
                })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.busy = None;
                if child.is_some() {
                    v.engine = child;
                }
                let Some(d) = &mut v.desktop else { return };
                match result {
                    Ok(()) => {
                        v.note.clear();
                        match item {
                            Item::Arcade => d.login = enable,
                            Item::Engine => {
                                d.background = enable;
                                let _ = v.save(|s| s.login_hint_dismissed = true);
                                if enable && let Some(addr) = addr {
                                    v.snapshot = None;
                                    v.wait_for_engine(addr, false, cx);
                                } else {
                                    v.refresh(cx);
                                }
                            }
                        }
                    }
                    Err(e) => v.note = format!("Login settings: {e}"),
                }
                cx.notify()
            });
        })
        .detach();
    }
    pub fn new(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let settings = preferences::load().unwrap_or_default();
        let mut input = |hint: &'static str, value: String| {
            cx.new(|cx| {
                InputState::new(window, cx)
                    .placeholder(hint)
                    .default_value(value)
            })
        };
        let mut view = Self {
            desktop: None,
            endpoint: input("API origin", settings.endpoint.clone()),
            prompt: input("Type a message or prompt…", String::new()),
            fleet: Fleet::default(),
            mesh: input("oxe://… or http://IP:port", String::new()),
            peer: input("Master oxe:// ID", String::new()),
            image_pointer: input("Path or owner/repository", String::new()),
            image_result: None,
            image_pending: false,
            hub: input("https://huggingface.co/owner/repository", String::new()),
            source: input("Optional edit source · local PNG path", String::new()),
            join_key: cx.new(|cx| {
                InputState::new(window, cx)
                    .masked(true)
                    .placeholder("Paste Join Key")
            }),
            cli_binary: terminal::resolve_sibling_oxe(),
            cli_on_path: terminal::on_path(),
            p: settings.palette(),
            settings,
            page: Page::Home,
            overlay: None,
            mode: Mode::Chat,
            engine: None,
            events: None,
            chat: Chat::default(),
            snapshot: None,
            advertise: None,
            status_revision: 0,
            model: String::new(),
            node: 0,
            busy: None,
            note: String::new(),
            agents: Vec::new(),
            agent_busy: false,
            agent_note: String::new(),
            temperature: 6,
            wave: vec![],
            png: None,
            resolution: 0,
            quality: 0,
            seed: None,
            transfer: None,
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
            if !w.is_window_active() {
                v.fleet.polling = None;
                return;
            }
            v.sync_desktop();
            cx.notify();
            if v.overlay.is_none() && matches!(v.page, Page::Home | Page::Fleet) {
                v.refresh(cx);
                cx.notify();
            }
        })
        .detach();
        cx.on_app_quit(|v, _| {
            v.events = None;
            v.fleet = Fleet::default();
            v.engine = None;
            v.transfer = None;
            async {}
        })
        .detach();
        view.refresh(cx);
        view
    }
    fn models(&self) -> impl Iterator<Item = (&str, Mode)> {
        choices(self.snapshot.as_ref().map_or(&[], |s| s.models.as_slice()))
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
        if mode == Mode::Create
            && let Some(s) = &self.snapshot
        {
            self.resolution = self
                .resolution
                .min(image_resolutions(self.selected()).len() - 1);
            self.quality = image_quality(&s.models, &self.model, self.quality);
        }
    }
    // Discovery of the managed master is independent of local control/SSE.
    // Refresh membership while the radar is open without reconnecting SSE.
    fn discover_master(&mut self, cx: &mut Context<Self>) {
        let Some(master) = self.fleet.master.clone() else {
            return;
        };
        self.fleet.polling = Some(cx.spawn(async move |this, cx| {
            loop {
                let source = master.clone();
                let topology = cx
                    .background_executor()
                    .spawn(async move { client::topology(&source).unwrap_or_default() })
                    .await;
                let Ok(visible) = this.update(cx, |v, cx| {
                    if v.fleet.topology != topology {
                        v.fleet.topology = topology;
                        if v.node >= v.nodes().len() {
                            v.node = 0;
                        }
                        cx.notify();
                    }
                    v.page == Page::Fleet
                }) else {
                    break;
                };
                if !visible {
                    break;
                }
                cx.background_executor()
                    .timer(std::time::Duration::from_secs(2))
                    .await;
            }
        }));
    }

    fn clear_master(&mut self) {
        self.fleet.polling = None;
        self.fleet.master = None;
        self.fleet.topology = Json::Null;
        self.chat.leave_fleet(&mut self.fleet, &mut self.busy);
        self.node = 0;
    }

    fn start_fleet(&mut self, join: bool, window: &mut Window, cx: &mut Context<Self>) {
        if self.fleet.agent.is_some() || self.fleet.stopping {
            return;
        }
        self.fleet.joining = join;
        self.overlay = Some(Overlay::Pair);
        let addr = self.mesh.read(cx).value();
        let pin = self.peer.read(cx).value();
        let secret = self.join_key.read(cx).value();
        let result = fleet::start(
            &self.settings.endpoint,
            join.then_some((addr.trim(), pin.trim(), secret.trim())),
        );
        let (agent, rx) = match result {
            Ok(pair) => pair,
            Err(e) => {
                self.fleet.status = e;
                return;
            }
        };
        self.join_key
            .update(cx, |s, cx| s.set_value("", window, cx));
        self.fleet.agent = Some(agent);
        self.fleet.status = if join {
            "Joining…"
        } else {
            "Starting master…"
        };
        self.fleet.events = Some(cx.spawn(async move |this, cx| {
            while let Ok(event) = rx.recv().await {
                if this
                    .update(cx, |v, cx| {
                        match event {
                            fleet::Event::Ready(master) => {
                                v.fleet.master = Some(Arc::new(master));
                                v.discover_master(cx);
                            }
                            fleet::Event::Address(addr) => {
                                v.fleet.address = Some(addr);
                                v.fleet.status = "Hosting · Fleet Master";
                            }
                            fleet::Event::Status(status) => v.fleet.status = status,
                        }
                        cx.notify();
                    })
                    .is_err()
                {
                    return;
                }
            }
            let _ = this.update(cx, |v, cx| {
                v.clear_master();
                v.fleet.agent = None;
                v.fleet.address = None;
                v.fleet.status =
                    "Error · Fleet agent stopped. Check the local engine, address and port.";
                cx.notify();
            });
        }));
    }

    fn disconnect(&mut self, cx: &mut Context<Self>) {
        self.clear_master();
        self.fleet.events = None;
        self.fleet.address = None;
        self.fleet.stopping = true;
        self.fleet.status = "Disconnecting…";
        let agent = self.fleet.agent.take();
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .spawn(async move { drop(agent) })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.fleet.stopping = false;
                v.fleet.status = "Disconnected";
                cx.notify();
            });
        })
        .detach();
    }

    fn start_engine(&mut self, cx: &mut Context<Self>) {
        if self.busy.is_some() || self.snapshot.is_some() {
            return;
        }
        let Some(addr) = control::address(&self.settings.endpoint) else {
            return;
        };
        if self.desktop.is_some() && Item::Engine.enabled() && autostart::configured(addr) {
            self.wait_for_engine(addr, true, cx);
            return;
        }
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
            .args(autostart::engine_args(addr))
            .spawn()
        {
            Ok(child) => self.engine = Some(Engine(child)),
            Err(e) => {
                self.note = format!("Cannot start oxe serve: {e}");
                return;
            }
        }
        self.wait_for_engine(addr, false, cx);
    }
    fn wait_for_engine(
        &mut self,
        addr: std::net::SocketAddr,
        background: bool,
        cx: &mut Context<Self>,
    ) {
        self.events = None;
        let url = self.settings.endpoint.clone();
        self.work("Starting", cx, move |tx| {
            if background {
                autostart::start_background(addr)?;
            }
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
            Err("Engine unavailable. Check the local service and refresh.".into())
        });
    }

    fn listen(&mut self, addr: std::net::SocketAddr, cx: &mut Context<Self>) {
        let sub = control::subscribe(addr);
        self.events = Some(cx.spawn(async move |this, cx| {
            while let Ok(update) = sub.updates.recv().await {
                // Serialize refreshes with this subscription. Switching endpoints
                // drops the task, so an old response cannot replace the new catalog.
                if matches!(update, control::Update::Catalog) {
                    let refresh = this
                        .read_with(cx, |v, _| {
                            v.snapshot.as_ref().is_some_and(|s| s.advertise_config)
                                && v.advertise.as_ref().is_none_or(AdvertiseDraft::can_refresh)
                        })
                        .unwrap_or(false);
                    let (result, editor) = cx
                        .background_executor()
                        .spawn(async move {
                            (
                                client::catalog(addr),
                                refresh.then(|| client::get_advertise(addr).ok()).flatten(),
                            )
                        })
                        .await;
                    if this
                        .update(cx, |v, cx| {
                            let Some(s) = &mut v.snapshot else {
                                return;
                            };
                            match result {
                                Ok((models, integrations)) => {
                                    if let Some(p) = &mut v.transfer
                                        && !p.active()
                                    {
                                        p.catalog_loaded(&models);
                                    }
                                    if let Some(editor) = editor {
                                        AdvertiseDraft::refresh(&mut v.advertise, editor);
                                    }
                                    s.models = models;
                                    s.integrations = integrations;
                                    let previous = v.model.clone();
                                    v.select_mode(v.mode);
                                    if v.model != previous {
                                        v.clear_chat();
                                    }
                                }
                                Err(e) => v.note = format!("Catalog refresh failed: {e}"),
                            }
                            cx.notify();
                        })
                        .is_err()
                    {
                        break;
                    }
                    continue;
                }
                if this
                    .update(cx, |v, cx| {
                        let Some(s) = &mut v.snapshot else {
                            return;
                        };
                        match update {
                            control::Update::Snapshot(local, jobs) => {
                                v.status_revision = v.status_revision.wrapping_add(1);
                                s.local = local;
                                s.jobs = jobs;
                            }
                            control::Update::Catalog => unreachable!(),
                            control::Update::Status(local) => {
                                v.status_revision = v.status_revision.wrapping_add(1);
                                s.local = local;
                            }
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
    fn unload_model(&mut self, cx: &mut Context<Self>) {
        if !can_unload(self.local()) {
            return;
        }
        let Some(addr) = self.snapshot.as_ref().and_then(|s| s.control) else {
            return;
        };
        let revision = self.status_revision;
        self.work("Unloading…", cx, move |tx| {
            tx.send_blocking(Event::Unloaded(
                revision,
                client::unload(addr).map_err(|e| e.to_string()),
            ))?;
            Ok(())
        });
    }

    fn reload_catalog(&mut self, cx: &mut Context<Self>) {
        let Some(addr) = control::address(&self.settings.endpoint) else {
            self.note = "Registered locally. Choose a loopback engine to load the catalog.".into();
            return;
        };
        let url = self.settings.endpoint.clone();
        self.work("Reloading", cx, move |tx| {
            if let Err(e) =
                std::net::TcpStream::connect_timeout(&addr, std::time::Duration::from_secs(1))
            {
                if e.kind() == std::io::ErrorKind::ConnectionRefused {
                    tx.send_blocking(Event::Offline)?;
                    return Ok(());
                }
                return Err(e.into());
            }
            client::reload(addr)?;
            tx.send_blocking(Event::Snapshot(Box::new(client::discover(&url)?)))?;
            tx.send_blocking(Event::Note("Catalog reloaded.".into()))?;
            Ok(())
        });
    }

    fn refresh(&mut self, cx: &mut Context<Self>) {
        self.discover_master(cx);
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
        let callbacks = cx.spawn(async move |this, cx| {
            let mut follow_up = None;
            while let Ok(event) = rx.recv().await {
                if matches!(event, Event::Registered | Event::Offline) {
                    follow_up = Some(event);
                    continue;
                }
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
                if let Some(event) = follow_up {
                    v.receive(event, cx);
                }
                cx.notify()
            });
        });
        if label == "Generating" {
            self.chat.generation = Some(callbacks);
        } else {
            callbacks.detach();
        }
    }
    fn receive(&mut self, event: Event, cx: &mut Context<Self>) {
        match event {
            Event::Registered => {
                if let Some(p) = &mut self.transfer {
                    p.phase = Phase::Reloading;
                }
                self.reload_catalog(cx);
                self.check_reload_started();
            }
            Event::Offline => {
                self.events = None;
                self.snapshot = None;
                self.start_engine(cx);
                self.check_reload_started();
            }
            Event::Snapshot(mut data) => {
                if self.snapshot.as_ref().and_then(|s| s.control) != data.control
                    || !data.advertise_config
                {
                    self.advertise = None;
                }
                if let Some(editor) = data.advertise.take() {
                    AdvertiseDraft::refresh(&mut self.advertise, editor);
                }
                if let Some(addr) = data.control {
                    self.listen(addr, cx);
                }
                if let Some(p) = &mut self.transfer {
                    p.catalog_loaded(&data.models);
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
            Event::Unloaded(revision, Ok(result)) => {
                // A subsequent load can already have published a newer SSE status.
                if revision == self.status_revision
                    && let Some(snapshot) = &mut self.snapshot
                {
                    snapshot.local = control::status(&result["status"]);
                }
                self.note = oxe_control::unload_message(&result);
            }
            Event::Unloaded(_, Err(message)) => self.note = message,
            Event::Failed(msg) => {
                if let Some(p) = &mut self.transfer
                    && p.active()
                {
                    p.phase = if p.phase == Phase::Reloading {
                        Phase::NeedsReload
                    } else {
                        Phase::Failed
                    };
                    p.message = msg;
                    return;
                }
                if self.busy == Some("Generating") {
                    self.chat.turns.pop();
                    self.chat.retry = self
                        .chat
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
            Event::Note(msg) => self.note = msg,
            Event::Cancelled => {
                if let Some(p) = &mut self.transfer {
                    p.phase = Phase::Paused;
                }
            }
            Event::Inspected(plan) => {
                if let Some(p) = &mut self.transfer {
                    p.phase = Phase::Inspected;
                    p.message = plan;
                }
            }
            Event::Progress(msg) => {
                if let Some(p) = &mut self.transfer {
                    p.update(&msg, std::time::Instant::now());
                }
            }
            Event::Delta(text, ms) => {
                self.chat.ttft.get_or_insert(ms);
                if let Some(Json::String(s)) = self
                    .chat
                    .turns
                    .last_mut()
                    .and_then(|t| t.get_mut("content"))
                {
                    s.push_str(&text)
                }
                self.chat_scroll.scroll_to_bottom();
            }
            Event::Timings(t) => self.chat.timings = t,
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
        if let Some(nodes) = self.fleet.topology["nodes"].as_array() {
            return nodes;
        }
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
    fn check_reload_started(&mut self) {
        if self.busy.is_none()
            && let Some(p) = &mut self.transfer
            && p.phase == Phase::Reloading
        {
            p.phase = Phase::NeedsReload;
            p.message = std::mem::take(&mut self.note);
        }
    }
    fn pull(&mut self, spec: String, dry: bool, cx: &mut Context<Self>) {
        if self.busy.is_some() || self.transfer.as_ref().is_some_and(ActivePull::active) {
            return;
        }
        let transfer = ActivePull::new(spec.clone(), dry);
        let cancel = transfer.cancel.clone();
        self.transfer = Some(transfer);
        self.work(
            if dry { "Inspecting" } else { "Downloading" },
            cx,
            move |tx| client::pull(&spec, dry, cancel, tx),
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
                self.chat.ttft = None;
                self.chat.timings = Json::Null;
                if self.chat.turns.len() >= 64 {
                    self.note = "Start a new chat after 32 turns.".into();
                    return;
                }
                self.chat.retry = None;
                self.chat
                    .turns
                    .push(json!({"role":"user","content":prompt}));
                let mut body = json!({
                    "model":model,"messages":self.chat.turns,"temperature":self.temperature as f32/10.,
                    "stream":true,"stream_options":{"include_usage":true}
                });
                if self.selected()["mode"] == "strict" {
                    body["oxe_mode"] = json!("strict");
                }
                self.chat
                    .turns
                    .push(json!({"role":"assistant","content":""}));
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
                let sizes = image_resolutions(self.selected());
                let side = sizes[self.resolution.min(sizes.len() - 1)];
                let Some(route) = self
                    .snapshot
                    .as_ref()
                    .and_then(|s| image_route(&s.models, model, QUALITY[self.quality]))
                else {
                    self.note = format!(
                        "No {} image route advertised for {model}.",
                        QUALITY[self.quality]
                    );
                    return;
                };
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
        let master = self
            .fleet
            .master
            .clone()
            .filter(|_| self.mode == Mode::Chat && self.fleet.route_chat);
        self.work(label, cx, move |tx| {
            client::submit(&base, master.as_deref(), path, payload, tx)
        });
    }
    fn image_setup(&mut self, register: bool, cx: &mut Context<Self>) {
        let input = self.image_pointer.read(cx).value().trim().to_owned();
        if self.transfer.as_ref().is_some_and(ActivePull::active)
            || self.image_pending
            || input.is_empty()
        {
            return;
        }
        if register
            && !self.image_result.as_ref().is_some_and(|(source, r)| {
                source == &input && r["local"] == true && r["readiness"] == "RunnableNow"
            })
        {
            return;
        }
        self.image_pending = true;
        self.image_result = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let source = input.clone();
            let result = cx
                .background_executor()
                .spawn(async move { client::image_setup(&input, register) })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.image_pending = false;
                v.image_result = Some((source, result.unwrap_or_else(|e| json!({"next_step": e}))));
                cx.notify()
            });
        })
        .detach()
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
fn chat_reset_invalidates_generation_and_retry() {
    let mut chat = Chat {
        turns: vec![json!("private")],
        retry: Some("private".into()),
        generation: Some(gpui::Task::ready(())),
        ..Default::default()
    };
    let mut busy = Some("Generating");
    let mut fleet = Fleet::default();
    chat.leave_fleet(&mut fleet, &mut busy);
    assert!(chat.generation.is_some() && !chat.turns.is_empty());
    fleet.route_chat = true;
    chat.leave_fleet(&mut fleet, &mut busy);
    assert!(!fleet.route_chat);
    assert!(chat.turns.is_empty() && chat.retry.is_none() && chat.generation.is_none());
    assert!(busy.is_none());
    busy = Some("Connecting");
    chat.clear(&mut busy);
    assert_eq!(busy, Some("Connecting"));
}

#[test]
fn catalog_modalities_and_aliases() {
    let rows = [
        json!({"id":"draw:strict","kind":"text","base_id":"draw","mode":"strict"}),
        json!({"id":"my:fast","kind":"image","base_id":"draw:fast","mode":"strict"}),
        json!({"id":"other","kind":"image","base_id":"draw:fast","mode":"turbo"}),
        json!({"id":"orphan","kind":"image","mode":"fast"}),
    ];
    assert_eq!(
        choices(&rows)
            .filter(|(_, m)| *m == Mode::Create)
            .map(|(id, _)| id)
            .collect::<Vec<_>>(),
        ["draw:fast"]
    );
    assert_eq!(image_route(&rows, "draw:fast", "strict"), Some("my:fast"));
    assert_eq!(image_route(&rows, "draw", "strict"), None);
    assert_eq!(image_route(&rows, "draw:fast", "fast"), None);
    assert_eq!(image_quality(&rows, "draw:fast", 0), 1);
    assert_eq!(image_quality(&rows, "draw:fast", 2), 2);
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

#[test]
fn layouts_need_catalog_evidence() {
    let mut s = Snapshot {
        curated: vec![
            json!({"id":"qwen4","kind":"text","draft":"single-file built-in blk.40 MTP + SAM"}),
            json!({"id":"minicpm5","kind":"text","draft":"DSpark"}),
        ],
        ..Default::default()
    };
    assert_eq!(layout(Some(&s), "qwen4"), "Layout unreported");
    s.single_file_qwen4_mtp = true;
    assert!(layout(Some(&s), "qwen4").contains("blk.40"));
    assert!(layout(Some(&s), "minicpm5").contains("DSpark"));
    assert_eq!(layout(Some(&s), "custom"), "Layout unreported");
}

#[test]
fn text_choices_hide_legacy_aliases_and_image_modes_stay_addressable() {
    let mut rows = vec![
        json!({"id":"qwen4","kind":"text","mode":"strict"}),
        json!({"id":"qwen4:fast"}),
        json!({"id":"qwen4:turbo"}),
        json!({"id":"custom","kind":"text","mode":"fast"}),
        json!({"id":"quick","base_id":"qwen4","kind":"text","mode":"fast"}),
        json!({"id":"hidden","kind":"text","advertised":false}),
    ];
    for mode in QUALITY {
        rows.push(json!({"id":format!("art:{mode}"),"base_id":"art","kind":"image","mode":mode}));
    }
    assert_eq!(
        choices(&rows).map(|(s, _)| s).collect::<Vec<_>>(),
        ["qwen4", "quick", "art"]
    );
    for mode in QUALITY {
        assert_eq!(
            image_route(&rows, "art", mode).unwrap(),
            format!("art:{mode}")
        );
    }
    assert_eq!(QUALITY[image_quality(&rows, "art", 0)], "fast");
}
