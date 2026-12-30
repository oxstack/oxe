//! Desktop-only lifecycle, startup registration and updates.
use super::*;

impl OxeArcadeView {
    pub fn standalone(window: &mut Window, cx: &mut Context<Self>) -> Self {
        let mut view = Self::new(window, cx);
        view.desktop = Some(Desktop::default());
        view.sync_desktop(cx);
        if view.settings.auto_check {
            view.check_updates(cx);
        }
        view
    }
    pub(super) fn sync_desktop(&mut self, cx: &mut Context<Self>) {
        let Some(d) = &mut self.desktop else { return };
        d.revision = d.revision.wrapping_add(1);
        let revision = d.revision;
        cx.spawn(async move |this, cx| {
            let (background, running, service, login, terminal) = cx
                .background_executor()
                .spawn(async {
                    (
                        Item::Engine.enabled(),
                        autostart::running(),
                        autostart::engine_service(),
                        Item::Arcade.enabled(),
                        cli_path::status(),
                    )
                })
                .await;
            let _ = this.update(cx, |v, cx| {
                if let Some(d) = &mut v.desktop
                    && d.revision == revision
                {
                    d.background = background;
                    d.background_running = running;
                    d.engine_service = service;
                    d.login = login;
                    d.terminal = terminal;
                    cx.notify();
                }
            });
        })
        .detach();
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

    pub(super) fn set_terminal(&mut self, enable: bool, cx: &mut Context<Self>) {
        if self.busy.is_some() {
            return;
        }
        self.busy = Some("Changing Terminal settings");
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move { cli_path::change(enable) })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.busy = None;
                v.sync_desktop(cx);
                v.refresh_cli(cx);
                v.note = result.err().map(|e| e.to_string()).unwrap_or_default();
                cx.notify();
            });
        })
        .detach();
    }

    pub(super) fn check_updates(&mut self, cx: &mut Context<Self>) {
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
    pub(super) fn install_update(&mut self, cx: &mut Context<Self>) {
        if self.busy.is_some() || self.downloads_active() {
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
    pub(super) fn toggle_login(&mut self, item: Item, cx: &mut Context<Self>) {
        if item == Item::Engine && autostart::installer_managed() {
            self.note = "The background engine is managed by the OXE installer.".into();
            return;
        }
        if self.busy.is_some() {
            self.note = "Wait for the current job to finish.".into();
            return;
        }
        if self.desktop.is_none() {
            return;
        }
        let addr = control::address(&self.settings.endpoint);
        let d = self.desktop.as_mut().unwrap();
        d.revision = d.revision.wrapping_add(1);
        let enable = !match item {
            Item::Engine => d.background,
            Item::Arcade => d.login,
        };
        self.busy = Some("Changing login settings");
        let endpoint = self.settings.endpoint.clone();
        let child = if item == Item::Engine && enable {
            self.engine.take()
        } else {
            None
        };
        let had_child = child.is_some();
        let handoff = self.quit.begin_handoff(
            (item == Item::Engine).then_some(endpoint.as_str()),
            child,
            &mut self.shutdowns,
        );
        let rx = spawn_login_worker(handoff, move |child, cancelled| {
            autostart::change_with_cancel(item, enable, addr, child, cancelled)
                .map_err(|e| e.to_string())
        });
        cx.spawn(async move |this, cx| {
            let received = rx.recv().await;
            let _ = this.update(cx, |v, cx| {
                let follow_up = apply_login_result(
                    LoginViewState {
                        busy: &mut v.busy,
                        shutdowns: &mut v.shutdowns,
                        quit: &v.quit,
                        engine: &mut v.engine,
                        desktop: &mut v.desktop,
                        events: &mut v.events,
                        snapshot: &mut v.snapshot,
                        cockpit: &mut v.cockpit,
                        advertise: &mut v.advertise,
                        model: &mut v.model,
                        note: &mut v.note,
                    },
                    item,
                    enable,
                    addr,
                    had_child,
                    received,
                );
                match follow_up {
                    LoginFollowUp::None => {}
                    LoginFollowUp::WaitForEngine(addr) => {
                        v.sync_desktop(cx);
                        v.save(cx, |s| s.login_hint_dismissed = true, |_, _| {});
                        v.wait_for_engine(addr, false, cx);
                    }
                    LoginFollowUp::Refresh => {
                        v.sync_desktop(cx);
                        v.save(cx, |s| s.login_hint_dismissed = true, |_, _| {});
                        v.refresh(cx);
                    }
                    LoginFollowUp::SyncDesktop => v.sync_desktop(cx),
                }
                cx.notify()
            });
        })
        .detach();
    }
}

#[derive(Debug, PartialEq, Eq)]
enum LoginFollowUp {
    None,
    WaitForEngine(std::net::SocketAddr),
    Refresh,
    SyncDesktop,
}

struct LoginViewState<'a> {
    busy: &'a mut Option<&'static str>,
    shutdowns: &'a mut Vec<PendingShutdown>,
    quit: &'a QuitCoordinator,
    engine: &'a mut Option<Engine>,
    desktop: &'a mut Option<Desktop>,
    events: &'a mut Option<gpui::Task<()>>,
    snapshot: &'a mut Option<Snapshot>,
    cockpit: &'a mut Option<client::Cockpit>,
    advertise: &'a mut Option<AdvertiseDraft>,
    model: &'a mut String,
    note: &'a mut String,
}

fn spawn_login_worker(
    handoff: HandoffRun,
    f: impl FnOnce(&mut Option<Engine>, &AtomicBool) -> std::result::Result<(), String> + Send + 'static,
) -> async_channel::Receiver<std::result::Result<(), String>> {
    let (tx, rx) = async_channel::bounded(1);
    std::thread::spawn(move || {
        // Declare `result_tx` before `handoff` so unwinding drops `handoff`
        // (stopping any child and signaling its waiter) before closing `rx`.
        let result_tx = tx;
        let mut handoff = handoff;
        let result = {
            let (child, cancelled) = handoff.parts_mut();
            f(child, cancelled)
        };
        handoff.finish();
        let _ = result_tx.send_blocking(result);
    });
    rx
}

fn apply_login_result(
    state: LoginViewState<'_>,
    item: Item,
    enable: bool,
    addr: Option<std::net::SocketAddr>,
    had_child: bool,
    received: std::result::Result<std::result::Result<(), String>, async_channel::RecvError>,
) -> LoginFollowUp {
    *state.busy = None;
    state.shutdowns.retain(|p| !p.waiter.is_done());
    if let Some(child) = state.quit.take_returned() {
        *state.engine = Some(child);
    }
    let consumed_child = had_child && state.engine.is_none();
    let Some(d) = state.desktop.as_mut() else {
        return LoginFollowUp::None;
    };
    let result = match received {
        Ok(result) => result,
        Err(_) => Err("Worker exited unexpectedly.".into()),
    };
    match result {
        Ok(()) => {
            state.note.clear();
            match item {
                Item::Arcade => {
                    d.login = enable;
                    LoginFollowUp::None
                }
                Item::Engine => {
                    d.background = enable;
                    if enable && let Some(addr) = addr {
                        *state.snapshot = None;
                        LoginFollowUp::WaitForEngine(addr)
                    } else {
                        LoginFollowUp::Refresh
                    }
                }
            }
        }
        Err(e) => {
            if item == Item::Engine && consumed_child {
                *state.events = None;
                *state.snapshot = None;
                *state.cockpit = None;
                *state.advertise = None;
                state.model.clear();
                d.background = false;
            }
            *state.note = format!("Login settings: {e}");
            LoginFollowUp::SyncDesktop
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn spawn_test_engine() -> (Engine, u32) {
        use std::{
            io::{BufRead, BufReader},
            process::{Command, Stdio},
        };
        let mut child = Command::new("/bin/sh")
            .args([
                "-c",
                "trap 'exit 0' TERM; echo ready; while :; do sleep 0.05; done",
            ])
            .stdout(Stdio::piped())
            .spawn()
            .unwrap();
        let pid = child.id();
        let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
        assert_eq!(lines.next().unwrap().unwrap(), "ready");
        (Engine::new(child, "http://127.0.0.1:8090"), pid)
    }

    fn pid_alive(pid: u32) -> bool {
        std::process::Command::new("/bin/kill")
            .arg("-0")
            .arg(pid.to_string())
            .stderr(std::process::Stdio::null())
            .status()
            .unwrap()
            .success()
    }

    #[test]
    fn toggle_login_worker_panic_clears_busy_and_recovers_state() {
        // Case 1: Engine handoff worker panics while holding foreground child ->
        // busy clears, child is terminated, snapshot/subscription state invalidates,
        // finished handoff waiter is pruned while unrelated unfinished shutdowns remain.
        let (engine, pid) = spawn_test_engine();
        let quit = QuitCoordinator::default();
        let pending_waiter = ShutdownWaiter::default();
        let mut shutdowns = vec![PendingShutdown {
            endpoint: Some("http://127.0.0.1:8091".into()),
            waiter: pending_waiter.clone(),
        }];
        let mut engine_slot = Some(engine);
        let child = engine_slot.take();
        let had_child = child.is_some();
        let handoff = quit.begin_handoff(Some("http://127.0.0.1:8090"), child, &mut shutdowns);
        let rx = spawn_login_worker(handoff, |_, _| panic!("simulated login worker panic"));
        let received = rx.recv_blocking();
        assert!(received.is_err());

        let mut busy = Some("Changing login settings");
        let mut desktop = Some(Desktop {
            background: true,
            ..Default::default()
        });
        let mut events = Some(gpui::Task::ready(()));
        let mut snapshot = Some(Snapshot::default());
        let mut cockpit = None;
        let mut advertise = None;
        let mut model = String::from("qwen4");
        let mut note = String::new();

        let follow_up = apply_login_result(
            LoginViewState {
                busy: &mut busy,
                shutdowns: &mut shutdowns,
                quit: &quit,
                engine: &mut engine_slot,
                desktop: &mut desktop,
                events: &mut events,
                snapshot: &mut snapshot,
                cockpit: &mut cockpit,
                advertise: &mut advertise,
                model: &mut model,
                note: &mut note,
            },
            Item::Engine,
            true,
            control::address("http://127.0.0.1:8090"),
            had_child,
            received,
        );

        assert_eq!(follow_up, LoginFollowUp::SyncDesktop);
        assert!(busy.is_none());
        assert_eq!(shutdowns.len(), 1);
        assert_eq!(
            shutdowns[0].endpoint.as_deref(),
            Some("http://127.0.0.1:8091")
        );
        assert!(engine_slot.is_none());
        assert!(!pid_alive(pid));
        assert!(events.is_none());
        assert!(snapshot.is_none());
        assert!(cockpit.is_none());
        assert!(advertise.is_none());
        assert!(model.is_empty());
        assert!(!desktop.as_ref().unwrap().background);
        assert!(note.contains("Login settings:"));

        // Case 2: If a child was returned before channel disconnect (and not quitting),
        // it is restored instead of invalidating the live session.
        let (engine2, pid2) = spawn_test_engine();
        let quit2 = QuitCoordinator::default();
        let mut shutdowns2 = vec![PendingShutdown {
            endpoint: Some("http://127.0.0.1:8092".into()),
            waiter: pending_waiter.clone(),
        }];
        let mut engine_slot2 = Some(engine2);
        let handoff2 = quit2.begin_handoff(
            Some("http://127.0.0.1:8090"),
            engine_slot2.take(),
            &mut shutdowns2,
        );
        handoff2.finish();
        let mut busy2 = Some("Changing login settings");
        let mut desktop2 = Some(Desktop::default());
        let mut events2 = Some(gpui::Task::ready(()));
        let mut snapshot2 = Some(Snapshot::default());
        let mut cockpit2 = None;
        let mut advertise2 = None;
        let mut model2 = String::from("qwen4");
        let mut note2 = String::new();

        let follow_up2 = apply_login_result(
            LoginViewState {
                busy: &mut busy2,
                shutdowns: &mut shutdowns2,
                quit: &quit2,
                engine: &mut engine_slot2,
                desktop: &mut desktop2,
                events: &mut events2,
                snapshot: &mut snapshot2,
                cockpit: &mut cockpit2,
                advertise: &mut advertise2,
                model: &mut model2,
                note: &mut note2,
            },
            Item::Engine,
            true,
            control::address("http://127.0.0.1:8090"),
            true,
            Err(async_channel::RecvError),
        );

        assert_eq!(follow_up2, LoginFollowUp::SyncDesktop);
        assert!(busy2.is_none());
        assert_eq!(shutdowns2.len(), 1);
        assert!(engine_slot2.is_some());
        assert!(pid_alive(pid2));
        assert!(events2.is_some());
        assert!(snapshot2.is_some());
        assert_eq!(model2, "qwen4");
        assert!(note2.contains("Login settings:"));
        drop(engine_slot2);

        // Case 3: Arcade login item panic clears busy, retains pending shutdowns,
        // requests desktop sync, and reports a clean note.
        let quit3 = QuitCoordinator::default();
        let mut shutdowns3 = vec![PendingShutdown {
            endpoint: None,
            waiter: pending_waiter,
        }];
        let handoff3 = quit3.begin_handoff(None, None, &mut shutdowns3);
        let rx3 = spawn_login_worker(handoff3, |_, _| panic!("simulated arcade panic"));
        let received3 = rx3.recv_blocking();
        assert!(received3.is_err());

        let mut busy3 = Some("Changing login settings");
        let mut engine_slot3 = None;
        let mut desktop3 = Some(Desktop::default());
        let mut events3 = Some(gpui::Task::ready(()));
        let mut snapshot3 = Some(Snapshot::default());
        let mut cockpit3 = None;
        let mut advertise3 = None;
        let mut model3 = String::from("qwen4");
        let mut note3 = String::new();

        let follow_up3 = apply_login_result(
            LoginViewState {
                busy: &mut busy3,
                shutdowns: &mut shutdowns3,
                quit: &quit3,
                engine: &mut engine_slot3,
                desktop: &mut desktop3,
                events: &mut events3,
                snapshot: &mut snapshot3,
                cockpit: &mut cockpit3,
                advertise: &mut advertise3,
                model: &mut model3,
                note: &mut note3,
            },
            Item::Arcade,
            true,
            None,
            false,
            received3,
        );

        assert_eq!(follow_up3, LoginFollowUp::SyncDesktop);
        assert!(busy3.is_none());
        assert_eq!(shutdowns3.len(), 1);
        assert!(events3.is_some());
        assert!(snapshot3.is_some());
        assert_eq!(model3, "qwen4");
        assert!(note3.contains("Login settings:"));
    }
}
