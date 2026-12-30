//! Screen composition and navigation. State lives on OxeArcadeView.
use super::*;
use crate::{instruments::*, theme::*};
#[cfg(test)]
use core::prelude::v1::test;
use gpui::*;
use gpui_component::input::Input;

use oxe_control::opt_ins::{self, Descriptor};
mod agents;
mod board;
mod components;
mod fleet;
mod home;
mod models;
mod navigation;
mod overlays;
mod playground;
mod pull;
mod settings;
mod telemetry;
use components::*;
use telemetry::*;

type Cx<'a> = Context<'a, OxeArcadeView>;
impl Render for OxeArcadeView {
    fn render(&mut self, window: &mut Window, cx: &mut Cx) -> impl IntoElement {
        if std::mem::take(&mut self.reset_composer) {
            self.prompt
                .update(cx, |state, cx| state.set_value("", window, cx));
        }
        let p = self.p;
        let (name, page) = match self.page {
            Page::Home => ("Home", self.home(cx)),
            Page::Models => ("Models", self.cartridges(cx)),
            Page::Playground => (
                "Playground",
                self.playground(window.viewport_size().height, cx),
            ),
            Page::Fleet => ("Home Fleet", self.fleet(cx)),
        };
        let draft = if self.page == Page::Models {
            self.draft_actions(cx)
        } else {
            None
        };
        let actions = draft.unwrap_or_else(|| {
            let reload = matches!(self.page, Page::Home | Page::Models) && self.can_reload();
            let mut actions = row().flex_wrap();
            if let Some(job) = self.busy {
                if self.generating() {
                    return actions.child(
                        key_id(
                            p,
                            "stop-generation",
                            "Stop generation",
                            true,
                            cx,
                            |v, _, _| v.stop(),
                        )
                        .bg(rgb(AMBER))
                        .text_color(rgb(NIGHT.canvas))
                        .hover(|s| s.bg(rgb(WHITE))),
                    );
                }
                return actions.child(muted_key(p, job));
            }
            if reload {
                actions = actions.child(key(p, "Reload catalog", false, cx, |v, _, cx| {
                    v.reload_catalog(cx)
                }));
            }
            actions.child(key(p, "↻   Refresh", false, cx, |v, _, cx| v.refresh(cx)))
        });
        let mut main = col().flex_1().min_w_0().h_full().p_6().gap_4().child(
            row()
                .flex_wrap()
                .justify_between()
                .child(title(name))
                .child(actions),
        );
        main = main
            .children(self.note_banner("notice", cx))
            .children(self.reload_banner(cx));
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

impl OxeArcadeView {
    fn note_banner(&self, id: &'static str, cx: &Cx) -> Option<Div> {
        (!self.note.is_empty()).then(|| {
            let p = self.p;
            row()
                .p_2()
                .rounded_md()
                .bg(rgb(p.surface))
                .border_1()
                .border_color(rgb(AMBER))
                .child(
                    div()
                        .id(id)
                        .max_h(px(100.))
                        .overflow_y_scroll()
                        .flex_1()
                        .min_w_0()
                        .child(label(self.note.clone(), p.text)),
                )
                .child(key_id(
                    p,
                    format!("dismiss-{id}"),
                    "Dismiss",
                    false,
                    cx,
                    |v, _, _| v.note.clear(),
                ))
        })
    }

    fn reload_banner(&self, cx: &Cx) -> Option<Div> {
        self.reload_needed.then(|| {
            let p = self.p;
            row()
                .flex_wrap()
                .p_2()
                .rounded_md()
                .bg(rgb(p.surface))
                .border_1()
                .border_color(rgb(AMBER))
                .child(label("Reload needed", AMBER))
                .child(label(
                    "Apply saved changes after current requests finish.",
                    p.text,
                ))
                .child(
                    if self.busy.is_none() && !engine_busy(self.local()) && self.can_reload() {
                        div().child(key(p, "Reload now", true, cx, |v, _, cx| {
                            v.reload_catalog(cx)
                        }))
                    } else {
                        muted_key(p, "Reload now")
                    },
                )
        })
    }
}

#[cfg(test)]
mod tests;
