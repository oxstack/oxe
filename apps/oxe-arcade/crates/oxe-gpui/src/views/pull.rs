use super::*;

impl OxeArcadeView {
    pub(super) fn transfer_panel(&self, t: &ActivePull, compact: bool, cx: &Cx) -> Div {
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
        let mut header = row().flex_wrap();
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
                key(p, "Cancel download", false, cx, |v, _, _| {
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
                v.switch_model(id.clone(), mode);
                v.open(Page::Playground, cx);
            }));
        }
        if t.phase == Phase::NeedsReload
            && (self.can_reload() || (self.snapshot.is_none() && self.can_edit_catalog()))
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

    pub(super) fn pull_button(&self, name: String, id: &str, cx: &Cx) -> Div {
        if self.busy.is_some() || self.downloads_active() || !self.can_edit_catalog() {
            return muted_key(self.p, name);
        }
        let id = id.to_owned();
        div().child(key(self.p, name, false, cx, move |v, _, cx| {
            v.pull(id.clone(), false, cx)
        }))
    }
}
