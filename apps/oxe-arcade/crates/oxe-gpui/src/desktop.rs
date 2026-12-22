//! Desktop-only lifecycle, startup registration and updates.
use super::*;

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
    pub(super) fn sync_desktop(&mut self) {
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
    pub(super) fn toggle_terminal(&mut self, cx: &mut Context<Self>) {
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
}
