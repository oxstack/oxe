use super::*;
use oxe_control::agent_setup as setup;
#[derive(Clone, Copy, Debug)]
pub(super) enum AgentAction {
    Connect,
    Update,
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
    pub(super) fn coding_model(&self) -> Option<&str> {
        agent_model(
            self.models(),
            self.coding_selection(),
            self.local()["active_model"].as_str(),
        )
    }

    fn coding_selection(&self) -> &str {
        let last = &self.mode_models[Mode::Chat as usize];
        if self
            .models()
            .any(|(id, mode)| mode == Mode::Chat && id == last)
        {
            last
        } else {
            self.client_default()
        }
    }

    fn tools_only(&self) -> bool {
        self.coding_model().is_none() || self.agent_mcp_only.unwrap_or(false)
    }

    fn agent_options(&self, agent: setup::Agent) -> Option<setup::Options> {
        let mcp_only = agent == setup::Agent::Cursor || self.tools_only();
        let command = terminal::agent_binary(&self.cli_binary)?;
        let mut opts = setup::Options {
            url: self.settings.endpoint.clone(),
            mcp_only,
            mcp_command: Some(command.to_str()?.into()),
            ..Default::default()
        };
        if !mcp_only {
            let model = self.coding_model()?;
            opts.model = model.to_owned();
            if matches!(agent, setup::Agent::Opencode | setup::Agent::Continue) {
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
        }
        Some(opts)
    }

    pub(crate) fn refresh_cli(&mut self, cx: &mut Cx) {
        self.cli_on_path = terminal::on_path();
        self.cli_binary = terminal::resolve_sibling_oxe();
        self.agent_action(None, cx);
    }

    pub(super) fn agent_action(
        &mut self,
        action: Option<(setup::Agent, AgentAction)>,
        cx: &mut Cx,
    ) {
        if self.agent_busy {
            return;
        }
        let opts = match action {
            Some((agent, AgentAction::Connect | AgentAction::Update)) => self.agent_options(agent),
            _ => None,
        };
        if matches!(
            action,
            Some((_, AgentAction::Connect | AgentAction::Update))
        ) {
            if control::address(&self.settings.endpoint).is_none() {
                self.agent_note = "Choose a local engine address in Settings.".into();
                return;
            }
            if opts.is_none() {
                self.agent_note = "Install the OXE command line to connect or test MCP.".into();
                return;
            }
        }
        self.agent_busy = true;
        self.agent_note = "Reading agent settings…".into();
        cx.spawn(async move |this, cx| {
            let (entries, note) = cx
                .background_executor()
                .spawn(async move {
                    let mut note = String::new();
                    if let Some((a, op)) = action {
                        let result = match op {
                            AgentAction::Connect | AgentAction::Update => {
                                setup::apply(a, opts.as_ref().expect("validated options"))
                            }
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
        let model = self.coding_model();
        let tools_only = self.tools_only();
        let cli_ready = terminal::agent_binary(&self.cli_binary).is_some();
        let local = control::address(&self.settings.endpoint).is_some();
        col()
            .child(title("Connect Coding Agents").text_size(px(18.)))
            .child(row().flex_wrap().child(
                pill(p, "Tools only (MCP)".into(), tools_only, cx, |v, _, _| v.agent_mcp_only = Some(true))
            ).child(if model.is_some() {
                div().child(pill(p, "Local chat + MCP tools".into(), !tools_only, cx, |v, _, _| v.agent_mcp_only = Some(false)))
            } else {
                muted_key(p, "Local chat + MCP tools")
            }))
            .child(label(if tools_only {
                "Adds local image, speech, and model tools without changing your current Claude or OpenAI chat model."
            } else {
                "Switches the agent's default coding model to OXE locally and adds MCP tools."
            }, p.secondary))
            .children((!tools_only).then(|| self.client_routes(cx)))
            .children(model.filter(|_| !tools_only).map(|name| label(format!("Coding model · {name}"), p.secondary)))
            .child(label(self.settings.endpoint.clone(), p.secondary))
            .children(self.start_local_button(cx))
            .children((!cli_ready).then(|| label("Install the OXE command line to use MCP.", AMBER)))
            .child(label("Cursor uses Tools only (MCP).", p.muted))
            .children(self.agents.iter().map(|entry| {
                let a = entry.agent;
                let (status, color) = match entry.status {
                    setup::Status::ConfiguredByOxe => ("Connected", p.accent),
                    setup::Status::NotConfigured => ("Not configured", p.muted),
                    setup::Status::Conflict => ("Existing settings need review", p.text),
                };
                let connected = entry.status == setup::Status::ConfiguredByOxe;
                let conflict = entry.status == setup::Status::Conflict;
                let actions: &[AgentAction] = if connected {
                    &[AgentAction::Check, AgentAction::Update, AgentAction::Remove]
                } else if conflict {
                    &[AgentAction::Check]
                } else {
                    &[AgentAction::Connect]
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
                    .children(conflict.then(|| label(entry.path.display().to_string(), AMBER)))
                    .children(actions.iter().copied().map(|op| {
                        let label = match op {
                            AgentAction::Check => "Test connection",
                            AgentAction::Connect => "Connect",
                            AgentAction::Update => "Update",
                            AgentAction::Remove => "Disconnect",
                        };
                        if self.agent_busy
                            || (matches!(op, AgentAction::Connect | AgentAction::Update)
                                && (!cli_ready || !local))
                        {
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
