//! Mount inside a gpui_component::Root after gpui_component::init.
mod advertise;
use advertise::AdvertiseDraft;
mod autostart;
mod cli_path;
mod client;
mod control;
mod desktop;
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
use std::sync::{
    Arc, Condvar, Mutex,
    atomic::{AtomicBool, Ordering},
};
use std::time::{Duration, Instant};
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
use oxe_control::catalog::CATALOG;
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
    let caps = &model["capabilities"];
    let max = model["max_image_side"]
        .as_u64()
        .or_else(|| caps["max_side"].as_u64())
        .unwrap_or(u64::MAX);
    let pixels = caps["max_pixels"].as_u64().unwrap_or(u64::MAX);
    &RESOLUTIONS[..RESOLUTIONS
        .partition_point(|&side| side as u64 <= max && (side * side) as u64 <= pixels)
        .max(1)]
}

#[test]
fn image_resolution_limit() {
    assert_eq!(
        image_resolutions(&json!({"max_image_side":1024})),
        &[512, 1024]
    );
    assert_eq!(image_resolutions(&json!({})), &RESOLUTIONS);
    assert_eq!(
        image_resolutions(&json!({"capabilities":{"max_side":4096,"max_pixels":1048576}})),
        &[512, 1024]
    );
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
                .playground_text(),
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

#[derive(Clone, Default)]
struct ShutdownWaiter(Arc<(Mutex<bool>, Condvar)>);

impl ShutdownWaiter {
    fn wait(&self) {
        let (done, ready) = &*self.0;
        let done = done.lock().unwrap_or_else(|e| e.into_inner());
        let _done = ready
            .wait_while(done, |done| !*done)
            .unwrap_or_else(|e| e.into_inner());
    }

    fn is_done(&self) -> bool {
        *self.0.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

struct SignalOnDrop(ShutdownWaiter);

impl Drop for SignalOnDrop {
    fn drop(&mut self) {
        let (done, ready) = &*self.0.0;
        *done.lock().unwrap_or_else(|e| e.into_inner()) = true;
        ready.notify_all();
    }
}

// GPUI drops pending quit futures after 200 ms. At that point the windows
// are gone, but process exit must still wait for the independent OS threads.
struct QuitGuard(Vec<ShutdownWaiter>);

impl Drop for QuitGuard {
    fn drop(&mut self) {
        for waiter in &self.0 {
            waiter.wait();
        }
    }
}

fn endpoints_match(a: &str, b: &str) -> bool {
    a == b || control::address(a).is_some_and(|addr| Some(addr) == control::address(b))
}

#[derive(Clone)]
struct PendingShutdown {
    endpoint: Option<String>,
    waiter: ShutdownWaiter,
}

impl PendingShutdown {
    fn matches(&self, endpoint: &str) -> bool {
        self.endpoint
            .as_deref()
            .is_some_and(|e| endpoints_match(e, endpoint))
    }
}

fn pending_shutdowns_for(
    shutdowns: &mut Vec<PendingShutdown>,
    endpoint: &str,
) -> Vec<ShutdownWaiter> {
    shutdowns.retain(|p| !p.waiter.is_done());
    shutdowns
        .iter()
        .filter(|p| p.matches(endpoint))
        .map(|p| p.waiter.clone())
        .collect()
}

#[derive(Default)]
struct HandoffState {
    quitting: bool,
    returned: Option<Engine>,
}

#[derive(Clone, Default)]
struct QuitCoordinator {
    quitting: Arc<AtomicBool>,
    handoff: Arc<Mutex<HandoffState>>,
}

impl QuitCoordinator {
    fn is_quitting(&self) -> bool {
        self.quitting.load(Ordering::Acquire)
    }

    fn begin_handoff(
        &self,
        endpoint: Option<&str>,
        child: Option<Engine>,
        shutdowns: &mut Vec<PendingShutdown>,
    ) -> HandoffRun {
        let waiter = ShutdownWaiter::default();
        let signal = SignalOnDrop(waiter.clone());
        shutdowns.retain(|p| !p.waiter.is_done());
        shutdowns.push(PendingShutdown {
            endpoint: endpoint.map(str::to_owned),
            waiter,
        });
        HandoffRun {
            child,
            coordinator: self.clone(),
            _signal: signal,
        }
    }

    fn take_returned(&self) -> Option<Engine> {
        let mut state = self.handoff.lock().unwrap_or_else(|e| e.into_inner());
        if state.quitting {
            None
        } else {
            state.returned.take()
        }
    }

    fn begin_quit(
        &self,
        shutdowns: &mut Vec<PendingShutdown>,
        fleet: &mut Fleet,
        engine: &mut Option<Engine>,
    ) -> Vec<ShutdownWaiter> {
        self.quitting.store(true, Ordering::Release);
        let returned = {
            let mut state = self.handoff.lock().unwrap_or_else(|e| e.into_inner());
            state.quitting = true;
            state.returned.take()
        };
        let mut waiters: Vec<ShutdownWaiter> = std::mem::take(shutdowns)
            .into_iter()
            .map(|p| p.waiter)
            .collect();
        waiters.extend(returned.and_then(Engine::shutdown));
        waiters.extend(fleet.agent.take().and_then(Engine::shutdown));
        *fleet = Fleet::default();
        waiters.extend(engine.take().and_then(Engine::shutdown));
        waiters
    }
}

struct HandoffRun {
    child: Option<Engine>,
    coordinator: QuitCoordinator,
    _signal: SignalOnDrop,
}

impl HandoffRun {
    fn parts_mut(&mut self) -> (&mut Option<Engine>, &AtomicBool) {
        (&mut self.child, &self.coordinator.quitting)
    }

    fn finish(mut self) {
        let mut state = self
            .coordinator
            .handoff
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        if !state.quitting
            && let Some(child) = self.child.take()
        {
            state.returned = Some(child);
        }
        drop(state);
        // If quitting (or if this method is never called due to panic), Drop terminates
        // any remaining `self.child` before `_signal` notifies `QuitGuard`.
    }
}

impl Drop for HandoffRun {
    fn drop(&mut self) {
        if let Some(waiter) = self.child.take().and_then(Engine::shutdown) {
            waiter.wait();
        }
    }
}

struct Engine {
    child: Option<std::process::Child>,
    endpoint: String,
}

impl Engine {
    fn new(child: std::process::Child, endpoint: &str) -> Self {
        Self {
            child: Some(child),
            endpoint: endpoint.into(),
        }
    }

    fn matches(&self, endpoint: &str) -> bool {
        endpoints_match(&self.endpoint, endpoint)
    }

    fn terminate(mut child: std::process::Child) {
        use std::time::{Duration, Instant};
        if !matches!(child.try_wait(), Ok(None)) {
            return;
        }
        // Keep supervising even if the TERM command fails.
        let _ = std::process::Command::new("/bin/kill")
            .arg("-TERM")
            .arg(child.id().to_string())
            .status();
        // Allow pending reload and media teardown plus the full 10s child grace.
        let deadline = Instant::now() + Duration::from_secs(25);
        while Instant::now() < deadline {
            if !matches!(child.try_wait(), Ok(None)) {
                return;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        let _ = child.kill();
        let _ = child.wait();
    }

    fn spawn_terminate(child: std::process::Child) -> ShutdownWaiter {
        let waiter = ShutdownWaiter::default();
        let signal = SignalOnDrop(waiter.clone());
        std::thread::spawn(move || {
            let _signal = signal;
            Self::terminate(child);
        });
        waiter
    }

    fn shutdown(mut self) -> Option<ShutdownWaiter> {
        self.child.take().map(Self::spawn_terminate)
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        let _ = self.child.take().map(Self::spawn_terminate);
    }
}

fn route_badge(row: &Json) -> &'static str {
    row["mode"]
        .as_str()
        .and_then(oxe_control::opt_ins::mode)
        .map_or("CUSTOM ROUTE", |d| d.title)
}

#[derive(Default)]
struct Desktop {
    revision: u64,
    background: bool,
    login: bool,
    terminal: cli_path::Status,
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

fn retire_incompatible(
    endpoint: &str,
    engine: &mut Option<Engine>,
    fleet: &mut Fleet,
    cockpit: &mut Option<client::Cockpit>,
    shutdowns: &mut Vec<PendingShutdown>,
) -> Option<ShutdownWaiter> {
    *cockpit = None;
    shutdowns.retain(|p| !p.waiter.is_done());
    if engine.as_ref().is_some_and(|e| !e.matches(endpoint))
        && let Some(old) = engine.take()
    {
        let old_endpoint = old.endpoint.clone();
        if let Some(waiter) = old.shutdown() {
            shutdowns.push(PendingShutdown {
                endpoint: Some(old_endpoint),
                waiter,
            });
        }
    }
    if fleet.agent.as_ref().is_some_and(|a| !a.matches(endpoint)) {
        // Drop both callback tasks and the master credentials before rediscovery.
        return std::mem::take(fleet).agent.and_then(Engine::shutdown);
    }
    None
}

const MAX_CATALOG_RETRIES: u32 = 5;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct CatalogRetry {
    applied: u64,
    pending: Option<u64>,
    attempts: u32,
}

impl CatalogRetry {
    fn note_revision(&mut self, revision: u64) {
        self.pending = Some(revision);
        self.attempts = 0;
    }

    fn record_success(&mut self, revision: u64) {
        self.applied = revision;
        if self.pending == Some(revision) {
            self.pending = None;
        }
        self.attempts = 0;
    }

    fn record_failure(&mut self, revision: u64) -> Option<Duration> {
        self.pending = Some(revision);
        if self.attempts < MAX_CATALOG_RETRIES {
            let delay = Duration::from_millis(250u64 << self.attempts);
            self.attempts += 1;
            Some(delay)
        } else {
            self.pending = None;
            None
        }
    }

    fn clear_pending(&mut self) {
        self.pending = None;
        self.attempts = 0;
    }
}

#[derive(Default)]
struct Chat {
    turns: Vec<Json>,
    retry: Option<String>,
    timings: Json,
    ttft: Option<u128>,
    // Dropping the task closes the callback receiver, including queued failures.
    generation: Option<gpui::Task<()>>,
    request: Option<Generation>,
}
struct Generation(ureq::Agent);
impl Drop for Generation {
    fn drop(&mut self) {
        self.0.clone().shutdown();
    }
}

impl Chat {
    fn append_delta(&mut self, field: &str, text: &str, ms: u128) {
        if let Some(turn) = self.turns.last_mut() {
            self.ttft.get_or_insert(ms);
            let value = &mut turn[field];
            if let Json::String(s) = value {
                s.push_str(text);
            } else {
                *value = json!(text);
            }
        }
    }

    fn empty_response(&self) -> bool {
        self.turns.last().is_some_and(|row| {
            row["content"] == "" && row["reasoning_content"].as_str().is_none_or(str::is_empty)
        })
    }

    fn leave_fleet(&mut self, fleet: &mut Fleet, busy: &mut Option<&'static str>) {
        if std::mem::take(&mut fleet.route_chat) {
            self.clear(busy);
        }
    }

    fn clear(&mut self, busy: &mut Option<&'static str>) {
        // Create and Talk share the transport but never route through Fleet.
        self.turns.clear();
        self.retry = None;
        self.timings = Json::Null;
        self.ttft = None;
        if !matches!(*busy, Some("Developing" | "Reading aloud")) {
            self.generation = None;
            self.request = None;
        }
        if *busy == Some("Generating") {
            *busy = None;
        }
    }
}

#[derive(Clone)]
enum Source {
    File(std::path::PathBuf),
    Generated(Arc<Image>),
}
const ASPECTS: [&str; 8] = ["auto", "1:1", "16:9", "9:16", "4:5", "5:4", "3:2", "21:9"];
const MAGIC: [&str; 3] = ["off", "auto", "on"];

fn reference_limit(model: &Json) -> usize {
    let caps = &model["capabilities"];
    if !caps["edit"]
        .as_bool()
        .or_else(|| model["supports_edit"].as_bool())
        .unwrap_or(false)
    {
        return 0;
    }
    caps["max_references"].as_u64().unwrap_or(1).min(4) as usize
}
#[derive(Default)]
struct Studio {
    preview: Option<Arc<Image>>,
    sources: Vec<Source>,
    mask: Option<std::path::PathBuf>,
    history: Vec<Arc<Image>>,
    magic: usize,
    progress: Option<(u64, u64)>,
    caption: Option<String>,
    expanded: bool,
}
impl Studio {
    fn record(&mut self, image: Arc<Image>) {
        self.history.insert(0, image);
        self.history.truncate(6);
    }
    fn reuse(&mut self, index: usize) {
        if let Some(image) = self.history.get(index) {
            self.mask = None;
            let input = Source::Generated(image.clone());
            if self.sources.is_empty() {
                self.sources.push(input)
            } else {
                self.sources[0] = input
            }
        }
    }
    fn remove(&mut self, i: usize) {
        if i < self.sources.len() {
            if i == 0 {
                self.mask = None;
            }
            self.sources.remove(i);
        }
    }
    fn earlier(&mut self, i: usize) {
        if i > 0 && i < self.sources.len() {
            if i == 1 {
                self.mask = None;
            }
            self.sources.swap(i - 1, i)
        }
    }
}
#[test]
fn reference_chain_and_limits() {
    assert_eq!(
        reference_limit(&json!({"capabilities":{"edit":false,"max_references":4}})),
        0
    );
    assert_eq!(
        reference_limit(&json!({"capabilities":{"edit":true,"max_references":8}})),
        4
    );
    assert_eq!(reference_limit(&json!({"supports_edit":true})), 1);
    let mut studio = Studio::default();
    studio.sources.push(Source::File("canvas.png".into()));
    studio.sources.push(Source::File("ref.png".into()));
    studio.mask = Some("mask.png".into());
    studio.earlier(1);
    assert!(studio.mask.is_none());
    assert!(matches!(&studio.sources[0],Source::File(p) if p.ends_with("ref.png")));
    studio.remove(0);
    for i in 0..=5 {
        let image = Arc::new(Image::from_bytes(ImageFormat::Png, vec![i]));
        studio.record(image.clone());
        studio.reuse(0);
        assert!(matches!(&studio.sources[0],Source::Generated(p) if Arc::ptr_eq(p,&image)));
    }
    assert_eq!(studio.history.len(), 6);
    studio.reuse(5);
    assert!(matches!(&studio.sources[0],Source::Generated(p) if p.bytes==[0]));
}
pub struct OxeArcadeView {
    fleet: Fleet,
    join_key: Entity<InputState>,
    peer: Entity<InputState>,
    desktop: Option<Desktop>,
    engine: Option<Engine>,
    quit: QuitCoordinator,
    shutdowns: Vec<PendingShutdown>,
    events: Option<gpui::Task<()>>,
    chat: Chat,
    cli_binary: std::path::PathBuf,
    cli_on_path: bool,
    settings: Settings,
    p: Palette,
    page: Page,
    overlay: Option<Overlay>,
    mode: Mode,
    cockpit: Option<client::Cockpit>,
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
    prompt: Entity<gpui_component::input::TextareaState>,
    alias_input: Entity<InputState>,
    alias_edit: Option<(String, &'static str)>,
    focused: std::collections::HashMap<String, &'static str>,
    thinking: bool,
    aspect: usize,
    render_info: String,
    saving: bool,
    reset_composer: bool,

    image_pointer: Entity<InputState>,
    image_result: Option<(String, Json)>,
    image_pending: bool,
    hub: Entity<InputState>,
    mesh: Entity<InputState>,
    studio_state: Studio,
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
            alias_input: input("Custom name", String::new()),
            alias_edit: None,
            focused: Default::default(),
            thinking: false,
            aspect: 0,
            render_info: String::new(),
            saving: false,
            reset_composer: false,
            fleet: Fleet::default(),
            mesh: input("oxe://… or http://IP:port", String::new()),
            peer: input("Master oxe:// ID", String::new()),
            image_pointer: input("Path or owner/repository", String::new()),
            image_result: None,
            image_pending: false,
            hub: input("https://huggingface.co/owner/repository", String::new()),
            studio_state: Studio::default(),
            prompt: cx.new(|cx| {
                gpui_component::input::TextareaState::new(window, cx)
                    .auto_grow(1, 5)
                    .submit_on_enter(true)
                    .placeholder("Enter to send · Shift+Enter for a new line")
            }),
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
            quit: QuitCoordinator::default(),
            shutdowns: Vec::new(),
            events: None,
            chat: Chat::default(),
            cockpit: None,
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
            if matches!(event, InputEvent::PressEnter { shift: false, .. })
                && v.page == Page::Playground
                && v.overlay.is_none()
            {
                v.submit(w, cx);
                cx.notify();
            }
        })
        .detach();
        let handle = window.window_handle();
        cx.observe_keystrokes(move |v, event, w, cx| {
            if w.window_handle() != handle {
                return;
            }
            let key = &event.keystroke;
            if key.key == "escape" {
                if v.overlay == Some(Overlay::Pair) {
                    v.join_key.update(cx, |s, cx| s.set_value("", w, cx));
                }
                v.overlay = None;
                v.alias_edit = None;
            } else if (key.modifiers.platform || key.modifiers.control)
                && !key.modifiers.alt
                && !key.modifiers.shift
            {
                if v.overlay == Some(Overlay::Pair)
                    && matches!(key.key.as_str(), "1" | "2" | "3" | "4" | ",")
                {
                    v.join_key.update(cx, |s, cx| s.set_value("", w, cx));
                }
                match key.key.as_str() {
                    "1" => v.open(Page::Home, cx),
                    "2" => v.open(Page::Models, cx),
                    "3" => v.open(Page::Playground, cx),
                    "4" => v.open(Page::Fleet, cx),
                    "," => v.show_settings(cx),
                    "r" => v.refresh(cx),
                    _ => return,
                }
            } else {
                return;
            }
            cx.notify();
        })
        .detach();
        cx.observe_window_activation(window, |v, w, cx| {
            if !w.is_window_active() {
                if v.overlay != Some(Overlay::Pair) {
                    v.fleet.polling = None;
                }
                return;
            }
            v.sync_desktop(cx);
            if v.overlay == Some(Overlay::Pair) {
                v.discover_master(cx);
            }
            cx.notify();
            if v.overlay.is_none() && matches!(v.page, Page::Home | Page::Fleet) {
                v.refresh(cx);
                cx.notify();
            }
        })
        .detach();
        cx.on_app_quit(|v, cx| {
            v.events = None;
            v.transfer = None;
            let waiters = v
                .quit
                .begin_quit(&mut v.shutdowns, &mut v.fleet, &mut v.engine);
            let guard = QuitGuard(waiters.clone());
            let task = cx.background_executor().spawn(async move {
                for waiter in waiters {
                    waiter.wait();
                }
            });
            async move {
                task.await;
                drop(guard);
            }
        })
        .detach();
        cx.spawn(async move |this, cx| {
            loop {
                cx.background_executor()
                    .timer(std::time::Duration::from_secs(2))
                    .await;
                let Ok(url) = this.update(cx, |v, _| {
                    (v.snapshot.is_some() && matches!(v.page, Page::Home | Page::Playground))
                        .then(|| v.settings.endpoint.clone())
                }) else {
                    break;
                };
                let Some(url) = url else { continue };
                let base = url.clone();
                let data = cx
                    .background_executor()
                    .spawn(async move { client::cockpit(&base).ok() })
                    .await;
                if this
                    .update(cx, |v, cx| {
                        if v.settings.endpoint == url && v.cockpit != data {
                            v.cockpit = data;
                            cx.notify();
                        }
                    })
                    .is_err()
                {
                    break;
                }
            }
        })
        .detach();
        view.refresh(cx);
        view
    }
    fn models(&self) -> impl Iterator<Item = (&str, Mode)> {
        choices(self.snapshot.as_ref().map_or(&[], |s| s.models.as_slice()))
    }
    fn select_mode(&mut self, mode: Mode) {
        let id = self
            .models()
            .filter(|(_, m)| *m == mode)
            .min_by_key(|(id, _)| *id != self.model)
            .map(|(id, _)| id.to_owned())
            .unwrap_or_default();
        self.switch_model(id, mode);
    }
    fn base_id<'b>(&'b self, id: &'b str) -> &'b str {
        self.snapshot
            .iter()
            .flat_map(|s| &s.models)
            .find(|r| r["id"] == id)
            .and_then(|r| r["base_id"].as_str())
            .unwrap_or(id)
    }
    fn switch_model(&mut self, id: String, mode: Mode) {
        if self.model != id || self.mode != mode {
            self.stop();
            self.note.clear();
            if self.mode != mode || self.base_id(&id) != self.base_id(&self.model) {
                self.clear_chat();
                self.png = None;
                self.studio_state = Studio::default();
                self.seed = None;
                self.aspect = 0;
                self.resolution = 0;
                self.render_info.clear();
                self.reset_composer = true;
                self.quality = self
                    .snapshot
                    .iter()
                    .flat_map(|s| &s.models)
                    .find(|r| r["id"] == id)
                    .and_then(|r| QUALITY.iter().position(|q| r["mode"] == *q))
                    .unwrap_or(0);
            }
            self.mode = mode;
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
    fn generating(&self) -> bool {
        matches!(
            self.busy,
            Some("Generating" | "Developing" | "Reading aloud")
        )
    }
    fn stop(&mut self) {
        if !self.generating() {
            return;
        }
        if self.busy == Some("Generating") && self.chat.empty_response() {
            self.chat.turns.pop();
            self.chat.retry = self
                .chat
                .turns
                .pop()
                .and_then(|r| r["content"].as_str().map(str::to_owned));
        }
        self.chat.generation = None;
        self.chat.request = None;
        self.busy = None;
        self.wave.clear();
        self.studio_state.preview = None;
        self.studio_state.progress = None;
        self.note = "Stopped".into();
    }
    fn supports_edit(&self) -> bool {
        reference_limit(self.selected()) > 0
    }
    fn supports_magic(&self) -> bool {
        self.selected()["capabilities"]["magic_prompt"] == true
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
                    v.page == Page::Fleet || v.overlay == Some(Overlay::Pair)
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
        self.join_key
            .update(cx, |s, cx| s.set_value("", window, cx));
        let (agent, rx) = match result {
            Ok(pair) => pair,
            Err(e) => {
                self.fleet.status = e;
                return;
            }
        };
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
        let waiter = self.fleet.agent.take().and_then(Engine::shutdown);
        self.finish_disconnect(waiter, cx);
    }

    fn finish_disconnect(&mut self, waiter: Option<ShutdownWaiter>, cx: &mut Context<Self>) {
        self.fleet.stopping = true;
        self.fleet.status = "Disconnecting…";
        self.shutdowns.retain(|p| !p.waiter.is_done());
        if let Some(waiter) = waiter.clone() {
            self.shutdowns.push(PendingShutdown {
                endpoint: None,
                waiter,
            });
        }
        cx.spawn(async move |this, cx| {
            cx.background_executor()
                .spawn(async move {
                    if let Some(w) = waiter {
                        w.wait();
                    }
                })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.shutdowns.retain(|p| !p.waiter.is_done());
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
        if self.desktop.as_ref().is_some_and(|d| d.background) && autostart::configured(addr) {
            self.wait_for_engine(addr, true, cx);
            return;
        }
        if let Some(engine) = self.engine.as_mut().and_then(|e| e.child.as_mut()) {
            match engine.try_wait() {
                Ok(Some(_)) => self.engine = None,
                _ => {
                    self.note =
                        "Arcade already started an engine. Check the endpoint and refresh.".into();
                    return;
                }
            }
        }
        let url = self.settings.endpoint.clone();
        let wait = pending_shutdowns_for(&mut self.shutdowns, &url);
        if !wait.is_empty() {
            self.busy = Some("Starting");
            self.events = None;
            self.note.clear();
            cx.spawn(async move |this, cx| {
                cx.background_executor()
                    .spawn(async move {
                        for waiter in wait {
                            waiter.wait();
                        }
                    })
                    .await;
                let _ = this.update(cx, |v, cx| {
                    if v.busy == Some("Starting") {
                        v.busy = None;
                    }
                    v.shutdowns.retain(|p| !p.waiter.is_done());
                    if v.quit.is_quitting() || v.settings.endpoint != url || v.snapshot.is_some() {
                        cx.notify();
                        return;
                    }
                    v.launch_foreground_engine(addr, cx);
                    cx.notify();
                });
            })
            .detach();
            return;
        }
        self.launch_foreground_engine(addr, cx);
    }

    fn launch_foreground_engine(&mut self, addr: std::net::SocketAddr, cx: &mut Context<Self>) {
        match std::process::Command::new(terminal::resolve_sibling_oxe())
            .args(autostart::engine_args(addr))
            .spawn()
        {
            Ok(child) => self.engine = Some(Engine::new(child, &self.settings.endpoint)),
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
        let wait = pending_shutdowns_for(&mut self.shutdowns, &url);
        self.work("Starting", cx, move |tx| {
            for waiter in wait {
                waiter.wait();
            }
            if background {
                autostart::start_background(addr)?;
            }
            let snapshot = client::discover_when_ready(&url)?;
            tx.send_blocking(Event::Snapshot(Box::new(snapshot)))?;
            Ok(())
        });
    }

    fn listen(&mut self, addr: std::net::SocketAddr, cx: &mut Context<Self>) {
        let sub = control::subscribe(addr);
        self.events = Some(cx.spawn(async move |this, cx| {
            let mut reconnecting = false;
            let mut retry = CatalogRetry::default();
            let mut retry_at: Option<Instant> = None;
            loop {
                enum Wake {
                    Update(control::Update),
                    Retry,
                    Closed,
                }
                let wake = if let Some(deadline) = retry_at {
                    let remaining = deadline.saturating_duration_since(Instant::now());
                    if remaining.is_zero() {
                        Wake::Retry
                    } else {
                        futures_lite::future::or(
                            async {
                                match sub.updates.recv().await {
                                    Ok(update) => Wake::Update(update),
                                    Err(_) => Wake::Closed,
                                }
                            },
                            async {
                                cx.background_executor().timer(remaining).await;
                                Wake::Retry
                            },
                        )
                        .await
                    }
                } else {
                    match sub.updates.recv().await {
                        Ok(update) => Wake::Update(update),
                        Err(_) => Wake::Closed,
                    }
                };

                let (update, refresh_rev) = match wake {
                    Wake::Closed => break,
                    Wake::Retry => {
                        retry_at = None;
                        let Some(rev) = retry.pending else {
                            continue;
                        };
                        (None, Some(rev))
                    }
                    Wake::Update(update) => {
                        let restored =
                            reconnecting && matches!(update, control::Update::Snapshot(..));
                        reconnecting = matches!(update, control::Update::Disconnected(_))
                            || (reconnecting && !restored);
                        if matches!(update, control::Update::Disconnected(_)) {
                            retry.clear_pending();
                            retry_at = None;
                        }
                        let rev = update.refresh_revision(retry.applied, restored);
                        if let Some(rev) = rev {
                            retry.note_revision(rev);
                            retry_at = None;
                        }
                        (Some((update, restored)), rev)
                    }
                };

                // Serialize refreshes with this subscription. Switching endpoints
                // drops the task, so an old response or scheduled retry is cancelled.
                if let Some(revision) = refresh_rev {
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
                    if result.is_ok() {
                        retry.record_success(revision);
                        retry_at = None;
                    } else {
                        retry_at = retry.record_failure(revision).map(|d| Instant::now() + d);
                    }
                    if this
                        .update(cx, |v, cx| {
                            let Some(s) = &mut v.snapshot else {
                                return;
                            };
                            match result {
                                Ok(live) => {
                                    if let Some(p) = &mut v.transfer
                                        && !p.active()
                                    {
                                        p.catalog_loaded(&live.models);
                                    }
                                    if let Some(editor) = editor {
                                        AdvertiseDraft::refresh(&mut v.advertise, editor);
                                    }
                                    s.models = live.models;
                                    s.curated = live.curated;
                                    s.integrations = live.integrations;
                                    if v.note.starts_with("Catalog refresh failed:") {
                                        v.note.clear();
                                    }
                                    v.select_mode(v.mode);
                                }
                                Err(e) => v.note = format!("Catalog refresh failed: {e}"),
                            }
                            cx.notify();
                        })
                        .is_err()
                    {
                        break;
                    }
                }
                let Some((update, restored)) = update else {
                    continue;
                };
                if matches!(update, control::Update::Catalog(_)) {
                    continue;
                }
                if this
                    .update(cx, |v, cx| {
                        let Some(s) = &mut v.snapshot else {
                            return;
                        };
                        match update {
                            control::Update::Snapshot(local, jobs, _) => {
                                if restored && v.note.starts_with("Control stream disconnected") {
                                    v.note.clear();
                                }
                                v.status_revision = v.status_revision.wrapping_add(1);
                                s.local = local;
                                s.jobs = jobs;
                            }
                            control::Update::Catalog(_) => unreachable!(),
                            control::Update::Status(local) => {
                                v.status_revision = v.status_revision.wrapping_add(1);
                                s.local = local;
                            }
                            control::Update::Jobs(jobs) => s.jobs = jobs,
                            control::Update::Disconnected(e) => {
                                s.local = Json::Null;
                                v.note =
                                    format!("Control stream disconnected ({e}). Reconnecting…");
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
        let wait = pending_shutdowns_for(&mut self.shutdowns, &url);
        self.work("Reloading", cx, move |tx| {
            for waiter in wait {
                waiter.wait();
            }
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
        let wait = pending_shutdowns_for(&mut self.shutdowns, &url);
        self.work("Connecting", cx, move |tx| {
            for waiter in wait {
                waiter.wait();
            }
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
        self.start_job(Some(label), cx, f)
    }
    fn start_job(
        &mut self,
        label: Option<&'static str>,
        cx: &mut Context<Self>,
        f: impl FnOnce(&async_channel::Sender<Event>) -> client::Result<()> + Send + 'static,
    ) {
        if self.busy.is_some() {
            return;
        }
        let pulling = label.is_none();
        self.busy = label;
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
                        if pulling && let Event::Failed(msg) = event {
                            if let Some(p) = &mut view.transfer {
                                p.phase = Phase::Failed;
                                p.message = msg;
                            }
                        } else {
                            view.receive(event, cx);
                        }
                        cx.notify()
                    })
                    .is_err()
                {
                    return;
                }
            }
            let _ = this.update(cx, |v, cx| {
                if pulling {
                    if let Some(event) = follow_up {
                        if v.busy.is_some() {
                            if let Some(p) = &mut v.transfer {
                                p.phase = Phase::NeedsReload;
                                p.message = "Registered. Reload when idle.".into();
                            }
                        } else {
                            v.receive(event, cx);
                        }
                    }
                    cx.notify();
                    return;
                }
                v.studio_state.preview = None;
                v.studio_state.progress = None;
                v.busy = None;
                v.chat.request = None;
                v.wave.clear();
                if let Some(event) = follow_up {
                    v.receive(event, cx);
                }
                cx.notify()
            });
        });
        if !pulling && self.generating() {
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
                    let recommended = self
                        .advertise
                        .as_ref()
                        .and_then(|draft| draft.original.recommended_client_model.as_deref())
                        .or_else(|| self.local()["active_model"].as_str());
                    let selection = self
                        .models()
                        .min_by_key(|(id, _)| Some(*id) != recommended)
                        .map(|(id, mode)| (id.to_owned(), mode));
                    if let Some((id, mode)) = selection {
                        self.switch_model(id, mode);
                    }
                }
                self.select_mode(self.mode);
                let limit = reference_limit(self.selected());
                self.studio_state.sources.truncate(limit);
                if limit == 0 {
                    self.studio_state.mask = None;
                }
                if !self.supports_magic() {
                    self.studio_state.magic = 0
                }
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
                    && p.phase == Phase::Reloading
                {
                    p.phase = Phase::NeedsReload;
                    p.message = msg;
                    return;
                }
                if self.busy == Some("Generating") && self.chat.empty_response() {
                    self.chat.turns.pop();
                    self.chat.retry = self
                        .chat
                        .turns
                        .pop()
                        .and_then(|t| t["content"].as_str().map(str::to_owned));
                }
                if self.busy == Some("Connecting") {
                    self.snapshot = None;
                    self.advertise = None;
                    self.switch_model(String::new(), self.mode)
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
                self.chat.append_delta("content", &text, ms);
                self.chat_scroll.scroll_to_bottom();
            }
            Event::ReasoningDelta(text, ms) => {
                self.chat.append_delta("reasoning_content", &text, ms);
                self.chat_scroll.scroll_to_bottom();
            }
            Event::Timings(t) => self.chat.timings = t,
            Event::Wave(samples) => self.wave = samples,
            Event::Preview(png) => {
                self.studio_state.preview = Some(Arc::new(Image::from_bytes(ImageFormat::Png, png)))
            }
            Event::Denoising(k, n) => self.studio_state.progress = Some((k, n)),
            Event::Image(png, summary, caption) => {
                self.studio_state.preview = None;
                self.studio_state.caption = caption;
                self.studio_state.expanded = false;
                self.studio_state.progress = None;
                self.render_info = summary;
                let image = Arc::new(Image::from_bytes(ImageFormat::Png, png));
                if self.supports_edit() {
                    self.studio_state.record(image.clone())
                }
                self.png = Some(image)
            }
        }
    }
    fn selected(&self) -> &Json {
        self.snapshot
            .iter()
            .flat_map(|s| &s.models)
            .find(|r| {
                if self.mode == Mode::Create {
                    r["base_id"] == self.model && r["mode"] == QUALITY[self.quality]
                } else {
                    r["id"] == self.model
                }
            })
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
        self.start_job(None, cx, move |tx| client::pull(&spec, dry, cancel, tx))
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
                    "model":model,"messages":self.chat.turns,"chat_template_kwargs":{"enable_thinking":self.thinking},"temperature":self.temperature as f32/10.,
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
                let size = if self.aspect == 0 && self.studio_state.sources.is_empty() {
                    format!("{side}x{side}")
                } else {
                    ASPECTS[self.aspect].into()
                };
                let mut body = json!({"model":route,"prompt":prompt,"size":size,"stream":true,"partial_images":3,"oxe_progress":true,"response_format":"b64_json","output_format":"png"});
                if self.supports_magic() {
                    body["magic_prompt"] = json!(MAGIC[self.studio_state.magic])
                }
                if let Some(seed) = self.seed {
                    body["seed"] = json!(seed)
                }
                if self.studio_state.sources.len() > reference_limit(self.selected()) {
                    self.note = "Too many references for this route.".into();
                    return;
                }
                self.studio_state.progress = None;
                let path = if self.studio_state.sources.is_empty() {
                    "images/generations"
                } else {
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
        let http = client::generation_agent();
        self.chat.request = Some(Generation(http.clone()));
        let sources = self.studio_state.sources.clone();
        let mask = self.studio_state.mask.clone();
        self.work(label, cx, move |tx| {
            let mut payload = payload;
            if path == "images/edits" {
                payload["image"] = client::references(&sources)?;
                if let Some(path) = mask {
                    payload["mask"] = client::mask_png(&path)?;
                }
            }
            client::submit_with_agent(&http, &base, master.as_deref(), path, payload, tx)
        });
    }
    fn local_setup(&mut self, register: bool, cx: &mut Context<Self>) {
        let input = self.image_pointer.read(cx).value().trim().to_owned();
        if self.transfer.as_ref().is_some_and(ActivePull::active)
            || self.image_pending
            || input.is_empty()
        {
            return;
        }
        let action = if register {
            let Some((_, report)) = self.image_result.as_ref().filter(|(source, r)| {
                source == &input && r["local"] == true && r["readiness"] == "RunnableNow"
            }) else {
                return;
            };
            if report["model"]["format"] == "fitq2" {
                client::LocalAction::RegisterFitq {
                    streamed: report["residency_mode"] == "streamed-experts",
                }
            } else {
                client::LocalAction::RegisterImage
            }
        } else {
            client::LocalAction::Inspect
        };
        self.image_pending = true;
        let endpoint = self.settings.endpoint.clone();
        self.image_result = None;
        cx.notify();
        cx.spawn(async move |this, cx| {
            let source = input.clone();
            let result = cx
                .background_executor()
                .spawn(async move { client::local_setup(&input, action) })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.image_pending = false;
                if endpoint != v.settings.endpoint {
                    cx.notify();
                    return;
                }
                if register && result.is_ok() {
                    if v.busy.is_none() {
                        v.reload_catalog(cx);
                    } else {
                        v.note = "Registered. Reload the catalog when idle.".into();
                    }
                }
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
fn endpoint_switch_retires_owned_processes_and_fleet_routing() {
    let owned = || {
        Engine::new(
            std::process::Command::new("sleep")
                .arg("60")
                .spawn()
                .unwrap(),
            "http://127.0.0.1:8090",
        )
    };
    let mut engine = Some(owned());
    let mut fleet = Fleet {
        agent: Some(owned()),
        route_chat: true,
        master: Some(Arc::new(fleet::Master {
            origin: "http://127.0.0.1:8095".into(),
            key: "test".into(),
        })),
        topology: json!({"nodes":[{}]}),
        events: Some(gpui::Task::ready(())),
        polling: Some(gpui::Task::ready(())),
        ..Default::default()
    };
    let mut shutdowns = Vec::new();
    let alias = retire_incompatible(
        "http://localhost:8090",
        &mut engine,
        &mut fleet,
        &mut None,
        &mut shutdowns,
    );
    assert!(alias.is_none() && shutdowns.is_empty() && fleet.route_chat && engine.is_some());
    let mut cockpit = Some(client::Cockpit {
        status: json!({}),
        load: String::new(),
        verification: String::new(),
        acceptance: None,
    });
    let agent = retire_incompatible(
        "http://127.0.0.1:8091",
        &mut engine,
        &mut fleet,
        &mut cockpit,
        &mut shutdowns,
    );
    assert!(engine.is_none() && cockpit.is_none());
    assert!(fleet.agent.is_none() && fleet.master.is_none() && !fleet.route_chat);
    assert!(fleet.events.is_none() && fleet.polling.is_none() && fleet.topology.is_null());
    if let Some(waiter) = agent {
        shutdowns.push(PendingShutdown {
            endpoint: None,
            waiter,
        });
    }
    assert_eq!(shutdowns.len(), 2);
    // Returning to the original endpoint (including localhost alias) sees the retiring engine;
    // unrelated endpoints do not wait on it.
    assert_eq!(
        pending_shutdowns_for(&mut shutdowns, "http://localhost:8090").len(),
        1
    );
    assert!(pending_shutdowns_for(&mut shutdowns, "http://127.0.0.1:8091").is_empty());
    for pending in shutdowns {
        pending.waiter.wait();
    }
}

#[test]
fn catalog_retry_backoff_is_bounded_and_superseded_by_newer_revision() {
    let mut retry = CatalogRetry::default();
    retry.note_revision(2);
    let expected = [250, 500, 1000, 2000, 4000];
    for ms in expected {
        assert_eq!(retry.record_failure(2), Some(Duration::from_millis(ms)));
        assert_eq!(retry.pending, Some(2));
    }
    // Bounded: after MAX_CATALOG_RETRIES failures, stop scheduling automatic retries.
    assert_eq!(retry.record_failure(2), None);
    assert_eq!(retry.pending, None);
    assert_eq!(retry.applied, 0);

    // Newer revision supersedes an older pending retry and resets backoff.
    retry.note_revision(3);
    assert_eq!(retry.record_failure(3), Some(Duration::from_millis(250)));
    assert_eq!(retry.record_failure(3), Some(Duration::from_millis(500)));
    retry.note_revision(4);
    assert_eq!(retry.pending, Some(4));
    assert_eq!(retry.record_failure(4), Some(Duration::from_millis(250)));

    // Success advances applied revision and clears pending state.
    retry.record_success(4);
    assert_eq!(retry.applied, 4);
    assert_eq!(retry.pending, None);

    // Disconnect clears pending retry until fresh snapshot arrives.
    retry.note_revision(5);
    let _ = retry.record_failure(5);
    retry.clear_pending();
    assert_eq!(retry.pending, None);
}

#[test]
fn quit_during_handoff_supervises_all_stages() {
    use std::{
        io::{BufRead, BufReader},
        process::{Command, Stdio},
        sync::Barrier,
    };

    let spawn_slow = || {
        let mut child = Command::new("/bin/sh")
            .args([
                "-c",
                "trap 'sleep 0.25; exit 0' TERM; echo ready; while :; do sleep 0.05; done",
            ])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let pid = child.id();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        assert_eq!(lines.next().unwrap().unwrap(), "ready");
        (Engine::new(child, "http://127.0.0.1:8090"), pid)
    };
    let alive = |pid: u32| {
        Command::new("/bin/kill")
            .arg("-0")
            .arg(pid.to_string())
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success()
    };

    // Stage 1: Quit before termination starts -> child is still terminated before QuitGuard exits,
    // and replacement service is never started.
    {
        let (engine, pid) = spawn_slow();
        let quit = QuitCoordinator::default();
        let mut shutdowns = Vec::new();
        let mut fleet = Fleet::default();
        let mut slot = Some(engine);
        let entered = Arc::new(Barrier::new(2));
        let proceed = Arc::new(Barrier::new(2));
        let started = Arc::new(AtomicBool::new(false));
        let handoff =
            quit.begin_handoff(Some("http://127.0.0.1:8090"), slot.take(), &mut shutdowns);
        let (e2, p2, s2) = (entered.clone(), proceed.clone(), started.clone());
        let worker = std::thread::spawn(move || {
            let mut handoff = handoff;
            e2.wait();
            p2.wait();
            {
                let (child, cancelled) = handoff.parts_mut();
                let _ = autostart::handoff_with_cancel(child, cancelled, || {
                    s2.store(true, Ordering::Release);
                    Ok(())
                });
            }
            handoff.finish();
        });
        entered.wait();
        let waiters = quit.begin_quit(&mut shutdowns, &mut fleet, &mut slot);
        assert_eq!(waiters.len(), 1);
        proceed.wait();
        drop(QuitGuard(waiters));
        assert!(!alive(pid));
        assert!(!started.load(Ordering::Acquire));
        worker.join().unwrap();
    }

    // Stage 2: Quit while foreground child is draining -> QuitGuard blocks until child exits,
    // and replacement service is never started.
    {
        let (engine, pid) = spawn_slow();
        let quit = QuitCoordinator::default();
        let mut shutdowns = Vec::new();
        let mut fleet = Fleet::default();
        let mut slot = Some(engine);
        let started = Arc::new(AtomicBool::new(false));
        let handoff =
            quit.begin_handoff(Some("http://127.0.0.1:8090"), slot.take(), &mut shutdowns);
        let s2 = started.clone();
        let worker = std::thread::spawn(move || {
            let mut handoff = handoff;
            {
                let (child, cancelled) = handoff.parts_mut();
                let _ = autostart::handoff_with_cancel(child, cancelled, || {
                    s2.store(true, Ordering::Release);
                    Ok(())
                });
            }
            handoff.finish();
        });
        std::thread::sleep(Duration::from_millis(60));
        let start = Instant::now();
        let waiters = quit.begin_quit(&mut shutdowns, &mut fleet, &mut slot);
        drop(QuitGuard(waiters));
        assert!(start.elapsed() >= Duration::from_millis(120));
        assert!(!alive(pid));
        assert!(!started.load(Ordering::Acquire));
        worker.join().unwrap();
    }

    // Stage 3: Quit right before replacement service start (after foreground drained) ->
    // replacement service is not started and QuitGuard exits cleanly.
    {
        let (engine, pid) = spawn_slow();
        let quit = QuitCoordinator::default();
        let mut shutdowns = Vec::new();
        let mut fleet = Fleet::default();
        let mut slot = Some(engine);
        let drained = Arc::new(Barrier::new(2));
        let resume = Arc::new(Barrier::new(2));
        let started = Arc::new(AtomicBool::new(false));
        let handoff =
            quit.begin_handoff(Some("http://127.0.0.1:8090"), slot.take(), &mut shutdowns);
        let (d2, r2, s2) = (drained.clone(), resume.clone(), started.clone());
        let worker = std::thread::spawn(move || {
            let mut handoff = handoff;
            {
                let (child, _) = handoff.parts_mut();
                if let Some(w) = child.take().and_then(Engine::shutdown) {
                    w.wait();
                }
            }
            d2.wait();
            r2.wait();
            {
                let (child, cancelled) = handoff.parts_mut();
                let _ = autostart::handoff_with_cancel(child, cancelled, || {
                    s2.store(true, Ordering::Release);
                    Ok(())
                });
            }
            handoff.finish();
        });
        drained.wait();
        assert!(!alive(pid));
        let waiters = quit.begin_quit(&mut shutdowns, &mut fleet, &mut slot);
        resume.wait();
        drop(QuitGuard(waiters));
        assert!(!started.load(Ordering::Acquire));
        worker.join().unwrap();
    }

    // Stage 4: Quit after service start failure (and panic safety) -> child is terminated,
    // waiter always signals on error or panic so QuitGuard never deadlocks.
    {
        let (engine, pid) = spawn_slow();
        let quit = QuitCoordinator::default();
        let mut shutdowns = Vec::new();
        let mut fleet = Fleet::default();
        let mut slot = Some(engine);
        let failed = Arc::new(Barrier::new(2));
        let release = Arc::new(Barrier::new(2));
        let handoff =
            quit.begin_handoff(Some("http://127.0.0.1:8090"), slot.take(), &mut shutdowns);
        let (f2, r2) = (failed.clone(), release.clone());
        let worker = std::thread::spawn(move || {
            let mut handoff = handoff;
            let err = {
                let (child, cancelled) = handoff.parts_mut();
                autostart::handoff_with_cancel(child, cancelled, || {
                    Err("systemctl enable failed".into())
                })
                .unwrap_err()
            };
            assert!(err.to_string().contains("systemctl enable failed"));
            f2.wait();
            r2.wait();
            handoff.finish();
        });
        failed.wait();
        let waiters = quit.begin_quit(&mut shutdowns, &mut fleet, &mut slot);
        release.wait();
        drop(QuitGuard(waiters));
        assert!(!alive(pid));
        worker.join().unwrap();
    }

    // Panic inside handoff worker still terminates unconsumed child and signals QuitGuard.
    {
        let (engine, pid) = spawn_slow();
        let quit = QuitCoordinator::default();
        let mut shutdowns = Vec::new();
        let mut fleet = Fleet::default();
        let mut slot = Some(engine);
        let handoff =
            quit.begin_handoff(Some("http://127.0.0.1:8090"), slot.take(), &mut shutdowns);
        let worker = std::thread::spawn(move || {
            let _handoff = handoff;
            panic!("simulated handoff panic");
        });
        let waiters = quit.begin_quit(&mut shutdowns, &mut fleet, &mut slot);
        drop(QuitGuard(waiters));
        assert!(!alive(pid));
        assert!(worker.join().is_err());
    }
}

#[test]
fn leaving_fleet_keeps_local_media_callbacks_alive() {
    for label in ["Developing", "Reading aloud"] {
        let mut chat = Chat {
            turns: vec![json!("old fleet chat")],
            generation: Some(gpui::Task::ready(())),
            request: Some(Generation(client::generation_agent())),
            ..Default::default()
        };
        let mut busy = Some(label);
        let mut fleet = Fleet {
            route_chat: true,
            ..Default::default()
        };
        chat.leave_fleet(&mut fleet, &mut busy);
        assert!(chat.turns.is_empty() && !fleet.route_chat);
        assert_eq!(busy, Some(label));
        assert!(chat.generation.is_some() && chat.request.is_some());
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
    assert_eq!(route_badge(&json!({"id":"qwen4","mode":"turbo"})), "Turbo");
    assert_eq!(route_badge(&json!({"id":"alias","mode":"strict"})), "Exact");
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
    drop(Engine::new(child, "http://127.0.0.1:8090"));
    assert_eq!(lines.next().unwrap().unwrap(), "stopped");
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

#[test]
fn generation_labels_match_the_control_registry() {
    for (mode, title) in [("strict", "Exact"), ("fast", "Fast"), ("turbo", "Turbo")] {
        assert_eq!(route_badge(&json!({"id":"demo","mode":mode})), title);
    }
}

#[test]
fn reasoning_counts_as_the_first_token_and_keeps_the_turn() {
    let mut chat = Chat::default();
    chat.turns.push(json!({"role":"assistant","content":""}));
    assert!(chat.empty_response());
    chat.append_delta("reasoning_content", "why", 12);
    assert!(!chat.empty_response());
    chat.append_delta("reasoning_content", "?", 15);
    chat.append_delta("content", "answer", 27);
    assert_eq!(chat.ttft, Some(12));
    assert_eq!(chat.turns[0]["reasoning_content"], "why?");
    assert_eq!(chat.turns[0]["content"], "answer");
}

#[test]
fn shutdown_waits_for_slow_listener_exit_off_thread() {
    use std::{
        io::BufRead,
        process::{Command, Stdio},
        time::{Duration, Instant},
    };
    let mut child = Command::new("/bin/sh")
        .args([
            "-c",
            "trap 'sleep 0.3; echo stopped; exit 0' TERM; echo ready; while :; do sleep 0.05; done",
        ])
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let pid = child.id();
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    assert_eq!(lines.next().unwrap().unwrap(), "ready");
    let start = Instant::now();
    let waiter = Engine::new(child, "http://127.0.0.1:8090")
        .shutdown()
        .unwrap();
    assert!(start.elapsed() < Duration::from_millis(300));
    assert!(!waiter.is_done());
    waiter.wait();
    assert!(start.elapsed() >= Duration::from_millis(300));
    assert!(waiter.is_done());
    assert!(
        !Command::new("/bin/kill")
            .arg("-0")
            .arg(pid.to_string())
            .stderr(Stdio::null())
            .status()
            .unwrap()
            .success()
    );
    assert_eq!(lines.next().unwrap().unwrap(), "stopped");
}

#[test]
fn unresponsive_listener_gets_a_bounded_shutdown_grace() {
    use std::{
        io::BufRead,
        time::{Duration, Instant},
    };
    let mut child = std::process::Command::new("/bin/sh")
        .args(["-c", "trap '' TERM; echo ready; exec sleep 60"])
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut lines = std::io::BufReader::new(child.stdout.take().unwrap()).lines();
    assert_eq!(lines.next().unwrap().unwrap(), "ready");
    let start = Instant::now();
    drop(Engine::new(child, "http://127.0.0.1:8090"));
    assert!(start.elapsed() < Duration::from_secs(2));
    assert!(lines.next().is_none());
    assert!(start.elapsed() >= Duration::from_secs(25));
    assert!(start.elapsed() < Duration::from_secs(35));
}
