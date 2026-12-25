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
            let (background, login, terminal) = cx
                .background_executor()
                .spawn(async {
                    (
                        Item::Engine.enabled(),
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
    pub(super) fn toggle_login(&mut self, item: Item, cx: &mut Context<Self>) {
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
        let (tx, rx) = async_channel::bounded(1);
        std::thread::spawn(move || {
            let mut handoff = handoff;
            let result = {
                let (child, cancelled) = handoff.parts_mut();
                autostart::change_with_cancel(item, enable, addr, child, cancelled)
                    .map_err(|e| e.to_string())
            };
            handoff.finish();
            let _ = tx.send_blocking(result);
        });
        cx.spawn(async move |this, cx| {
            let Ok(result) = rx.recv().await else {
                return;
            };
            let _ = this.update(cx, |v, cx| {
                v.busy = None;
                v.shutdowns.retain(|p| !p.waiter.is_done());
                if let Some(child) = v.quit.take_returned() {
                    v.engine = Some(child);
                }
                let consumed_child = had_child && v.engine.is_none();
                let Some(d) = &mut v.desktop else { return };
                match result {
                    Ok(()) => {
                        v.note.clear();
                        match item {
                            Item::Arcade => d.login = enable,
                            Item::Engine => {
                                d.background = enable;
                                v.save(cx, |s| s.login_hint_dismissed = true, |_, _| {});
                                if enable && let Some(addr) = addr {
                                    v.snapshot = None;
                                    v.wait_for_engine(addr, false, cx);
                                } else {
                                    v.refresh(cx);
                                }
                            }
                        }
                    }
                    Err(e) => {
                        if item == Item::Engine && consumed_child {
                            v.events = None;
                            v.snapshot = None;
                            v.cockpit = None;
                            v.advertise = None;
                            v.model.clear();
                            d.background = false;
                            v.sync_desktop(cx);
                        } else if item == Item::Engine {
                            v.sync_desktop(cx);
                        }
                        v.note = format!("Login settings: {e}");
                    }
                }
                cx.notify()
            });
        })
        .detach();
    }
}
