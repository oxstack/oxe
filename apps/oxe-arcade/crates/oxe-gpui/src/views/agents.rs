use super::*;
use oxe_control::agent_setup as setup;
#[derive(Clone, Copy, Debug)]
pub(super) enum AgentAction {
    Connect,
    Check,
    Remove,
}

pub(super) fn agent_model<'a>(
    models: impl Iterator<Item = (&'a str, Mode)>,
    selected: &str,
    active: Option<&str>,
) -> Option<&'a str> {
    models
        .filter(|(_, mode)| *mode == Mode::Chat)
        .map(|(id, _)| id)
        .min_by_key(|&id| (id != selected, Some(id) != active))
}

impl OxeArcadeView {
    fn agent_models(&self) -> impl Iterator<Item = (&str, Mode)> {
        self.models().filter(|(id, _)| {
            self.snapshot
                .iter()
                .flat_map(|s| &s.models)
                .any(|r| r["id"] == *id && r["mode"] != "turbo")
        })
    }

    pub(super) fn agent_action(
        &mut self,
        action: Option<(setup::Agent, AgentAction)>,
        cx: &mut Cx,
    ) {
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
                self.agent_models(),
                self.client_default(),
                self.local()["active_model"].as_str(),
            ) else {
                self.agent_busy = false;
                self.agent_note = "Connect requires a local text model.".into();
                return;
            };
            opts.model = model.to_owned();
            if matches!(
                action,
                Some((setup::Agent::Opencode | setup::Agent::Continue, _))
            ) {
                opts.fast_model = setup::resolve_catalog_fast_alias(
                    model,
                    self.snapshot
                        .iter()
                        .flat_map(|s| &s.models)
                        .filter(|r| r["kind"] == "text" && r["advertised"] != false)
                        .filter_map(|r| {
                            Some((
                                r["base_id"].as_str()?,
                                r["id"].as_str()?.to_owned(),
                                r["mode"].as_str()?,
                            ))
                        }),
                );
            }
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

    pub(super) fn client_default(&self) -> &str {
        self.snapshot
            .as_ref()
            .and_then(|s| s.integrations["model"].as_str())
            .unwrap_or(&self.model)
    }
    pub(super) fn agent_settings(&self, cx: &Cx) -> Div {
        let p = self.p;
        let model = agent_model(
            self.agent_models(),
            self.client_default(),
            self.local()["active_model"].as_str(),
        )
        .unwrap_or("No text model available");
        let helper = if self.cli_binary.is_absolute() && self.cli_binary.to_str().is_some() {
            "MCP available"
        } else {
            "MCP needs the local CLI"
        };
        col()
            .child(title("Connect Coding Agents").text_size(px(18.)))
            .child(self.client_routes(cx))
            .child(label(
                format!("{model} · {} · {helper}", self.settings.endpoint),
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
                    setup::Status::Conflict => ("Existing settings need review", p.text),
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
                        let label = match op {
                            AgentAction::Check => "Test connection",
                            AgentAction::Connect => "Connect",
                            AgentAction::Remove => "Disconnect",
                        };
                        if self.agent_busy {
                            return muted_key(p, label);
                        }
                        div().child(key_id(
                            p,
                            (a.id(), op as usize),
                            label,
                            false,
                            cx,
                            move |v, _, cx| v.agent_action(Some((a, op)), cx),
                        ))
                    }))
            }))
            .child(label(self.agent_note.clone(), p.secondary))
    }
}
