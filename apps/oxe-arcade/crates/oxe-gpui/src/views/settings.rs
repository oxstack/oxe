use super::*;

pub(super) fn commit_settings(
    current: &mut Settings,
    edit: impl FnOnce(&mut Settings),
    persist: impl FnOnce(&Settings, &Settings) -> std::io::Result<()>,
) -> std::io::Result<()> {
    let mut next = current.clone();
    edit(&mut next);
    persist(current, &next)?;
    *current = next;
    Ok(())
}

pub(super) fn mcp_config(claude: bool, binary: &str, endpoint: &str) -> String {
    let args = ["mcp", "--endpoint", endpoint];
    if claude {
        json!({"mcpServers":{"oxe":{"command":binary,"args":args}}}).to_string()
    } else {
        format!(
            "[mcp_servers.oxe]\ncommand = {}\nargs = {}\ntool_timeout_sec = 1800",
            toml::Value::String(binary.into()),
            toml::Value::Array(
                args.into_iter()
                    .map(|s| toml::Value::String(s.into()))
                    .collect()
            )
        )
    }
}

impl OxeArcadeView {
    pub(super) fn install_key(&self, offer: &updater::Offer, cx: &Cx) -> Div {
        let text = match offer {
            #[cfg(target_os = "macos")]
            updater::Offer::Desktop(_) => "Install & Restart",
            #[cfg(target_os = "linux")]
            updater::Offer::Desktop(_) => "Install Update",
            #[cfg(not(target_os = "macos"))]
            updater::Offer::Engine(_) => "Update engine",
        };
        if self.downloads_active() || self.busy.is_some() {
            return muted_key(self.p, text);
        }
        div().child(key(self.p, text, true, cx, |v, _, cx| v.install_update(cx)))
    }
    fn tools(&self, cx: &Cx) -> Div {
        let p = self.p;
        let tools = col().child(title("Command Line & Tools").text_size(px(18.)));
        let tools = tools.children(self.desktop.as_ref().map(|d| {
            let controls = match d.terminal {
                cli_path::Status::NotInstalled => row().child(key(
                    p,
                    "Install 'oxe' in Terminal",
                    false,
                    cx,
                    |v, _, cx| v.set_terminal(true, cx),
                )),
                cli_path::Status::LinkedNeedsPath => row()
                    .flex_wrap()
                    .child(if cfg!(target_os = "linux") {
                        copy(
                            p,
                            "Copy PATH command",
                            r#"export PATH="$HOME/.local/bin:$PATH""#.into(),
                            cx,
                        )
                    } else {
                        key(p, "Complete PATH setup", true, cx, |v, _, cx| {
                            v.set_terminal(true, cx)
                        })
                    })
                    .child(key(p, "Remove from Terminal", false, cx, |v, _, cx| {
                        v.set_terminal(false, cx)
                    })),
                cli_path::Status::Installed => {
                    row().child(key(p, "Remove from Terminal", false, cx, |v, _, cx| {
                        v.set_terminal(false, cx)
                    }))
                }
            };
            let status_text = match d.terminal {
                cli_path::Status::NotInstalled => "Not installed",
                cli_path::Status::LinkedNeedsPath => {
                    "Linked in ~/.local/bin · shell PATH setup still needed"
                }
                cli_path::Status::Installed => {
                    if cfg!(target_os = "linux") {
                        "Installed in ~/.local/bin"
                    } else {
                        "Installed · open a new terminal to run oxe"
                    }
                }
            };
            col().child(controls).child(label(status_text, p.secondary))
        }));
        let binary =
            terminal::agent_binary(&self.cli_binary).unwrap_or_else(|| self.cli_binary.clone());
        let local = self.settings.local_endpoint();
        let path_status = if self.cli_on_path {
            "oxe found on inherited PATH"
        } else {
            "oxe missing from inherited PATH"
        };
        tools
            .child(label(path_status, p.secondary))
            .children(
                (cfg!(target_os = "linux")
                    && self
                        .desktop
                        .as_ref()
                        .is_none_or(|d| d.terminal != cli_path::Status::LinkedNeedsPath)
                    && std::env::home_dir().is_some_and(|dir| {
                        !terminal::shell_path().any(|p| p == dir.join(".local/bin"))
                    }))
                .then(|| {
                    copy(
                        p,
                        "Copy PATH command",
                        r#"export PATH="$HOME/.local/bin:$PATH""#.into(),
                        cx,
                    )
                }),
            )
            .child(copy(
                p,
                "Copy background engine log command",
                if cfg!(target_os = "macos") {
                    "tail -n 100 ~/Library/Logs/oxe/serve.err.log"
                } else {
                    "journalctl --user -u oxe.service -n 100 --no-pager"
                }
                .into(),
                cx,
            ))
            .child(
                col()
                    .p_3()
                    .bg(rgb(p.canvas))
                    .rounded_lg()
                    .child(label(format!("Local MCP · {local}"), p.accent))
                    .child(label(
                        "oxe_list_image_models · oxe_magic_prompt",
                        p.secondary,
                    ))
                    .child(label(
                        "oxe_generate_image · oxe_edit_image · edit_image · inpaint",
                        p.secondary,
                    ))
                    .child(label(
                        "Streaming previews · notifications/oxe/image_preview",
                        p.secondary,
                    ))
                    .child(label("oxe_speak · oxe_list_models · oxe_chat", p.secondary))
                    .child(label(
                        "Merge into .mcp.json or Codex config.toml. Use a writable workspace.",
                        p.muted,
                    ))
                    .child(row().flex_wrap().children([true, false].map(|claude| {
                        copy(
                            p,
                            if claude {
                                "Copy Claude Code JSON"
                            } else {
                                "Copy Codex TOML"
                            },
                            mcp_config(claude, &binary.to_string_lossy(), &local),
                            cx,
                        )
                    }))),
            )
            .child(label(
                "Default terminal app for Claude Code and Codex",
                p.secondary,
            ))
            .child(
                row().flex_wrap().children(
                    terminal::TERMINALS
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| {
                            (*i != 1 || cfg!(target_os = "macos"))
                                && oxe_control::settings::TERMINALS.contains(i)
                        })
                        .map(|(i, name)| {
                            key(
                                p,
                                *name,
                                self.settings.terminal == i,
                                cx,
                                move |v, _, cx| {
                                    v.save(cx, |s| s.terminal = i, |_, _| {});
                                },
                            )
                        }),
                ),
            )
    }
    fn preference(&self, switch: &'static opt_ins::Switch, cx: &Cx) -> Div {
        let p = self.p;
        let on = (switch.read)(&self.settings);
        panel(p)
            .p_3()
            .gap_2()
            .child(key(
                p,
                format!("{}   {}", if on { "✓" } else { "○" }, switch.info.title),
                on,
                cx,
                move |v, _, cx| {
                    v.save(
                        cx,
                        |s| (switch.write)(s, !on),
                        move |v, cx| {
                            if switch.reload {
                                v.apply_server_settings(cx);
                            }
                        },
                    );
                },
            ))
            .children(
                (switch.reload && model_resident(self.local()))
                    .then(|| badge(p, "Reloads active model")),
            )
            .child(explanation(p, switch.info))
    }

    fn startup(&self, d: &Desktop, cx: &Cx) -> Div {
        let p = self.p;
        let mut section = col()
            .child(title("Startup & Background").text_size(px(18.)))
            .children(self.engine_lifetime().map(|text| label(text, p.secondary)))
            .children(
                d.engine_service
                    .address_warning(&self.settings.endpoint)
                    .map(|text| label(text, AMBER)),
            );
        for (item, on) in [(Item::Engine, d.background), (Item::Arcade, d.login)] {
            let text = format!(
                "{}   {}",
                if on { "✓" } else { "○" },
                item.descriptor().title
            );
            section = section
                .child(
                    if item == Item::Engine && d.engine_service.installer_managed {
                        label(
                            "Background engine managed by the OXE installer",
                            p.secondary,
                        )
                    } else {
                        div().child(key(p, text, on, cx, move |v, _, cx| {
                            v.toggle_login(item, cx)
                        }))
                    },
                )
                .child(explanation(p, item.descriptor()));
        }
        section
    }

    fn learning(&self, cx: &Cx) -> Div {
        let p = self.p;
        let modes = [
            ("Auto (Fast only)", None),
            ("On", Some(true)),
            ("Off", Some(false)),
        ];
        let controls = row().flex_wrap().children(modes.map(|(name, choice)| {
            pill(
                p,
                name.into(),
                self.settings.online_distill == choice,
                cx,
                move |v, _, cx| {
                    v.save(
                        cx,
                        |s| s.online_distill = choice,
                        Self::apply_server_settings,
                    );
                },
            )
        }));
        panel(p)
            .p_3()
            .child(title(opt_ins::LEARN.title).text_size(px(15.)))
            .child(controls)
            .children(model_resident(self.local()).then(|| badge(p, "Reloads active model")))
            .child(explanation(p, opt_ins::LEARN))
            .child(
                if self.generating()
                    || engine_busy(self.local())
                    || self.busy == Some("Resetting local learning")
                {
                    muted_key(p, "Reset local learning")
                } else {
                    div().child(key(p, "Reset local learning", false, cx, |v, _, cx| {
                        v.reset_learning(cx);
                    }))
                },
            )
    }

    fn reset_learning(&mut self, cx: &mut Cx) {
        if self.busy.is_some() || engine_busy(self.local()) {
            self.note = "Finish the current operation before resetting local learning.".into();
            return;
        }
        let control = self.snapshot.as_ref().and_then(|s| s.control);
        let unload = model_resident(self.local()) || can_unload(self.local());
        if unload && control.is_none() {
            self.note = "Connect to the local engine's control endpoint to release its model before resetting learning.".into();
            return;
        }
        let revision = self.status_revision;
        self.work("Resetting local learning", cx, move |tx| {
            if unload && let Some(addr) = control {
                tx.send_blocking(Event::Unloaded(revision, Ok(client::unload(addr)?)))?;
            }
            let n = oxe_control::settings::reset_drafter()?;
            tx.send_blocking(Event::Note(format!("Removed {n} local learning files.")))?;
            Ok(())
        });
    }

    fn updates(&self, d: &Desktop, cx: &Cx) -> Div {
        let p = self.p;
        let channels = [(opt_ins::STABLE.title, false), (opt_ins::DEV.title, true)];
        let picker = row().flex_wrap().children(channels.map(|(name, dev)| {
            if d.checking {
                return muted_key(p, name);
            }
            div().child(key(
                p,
                name,
                d.channel_valid && self.settings.dev == dev,
                cx,
                move |v, _, cx| match updater::save_channel(dev) {
                    Ok(()) => {
                        v.sync_desktop(cx);
                        v.check_updates(cx);
                    }
                    Err(e) => v.note = e.to_string(),
                },
            ))
        }));
        col()
            .child(title("Desktop preferences").text_size(px(18.)))
            .children(
                opt_ins::SWITCHES
                    .iter()
                    .filter(|s| !s.reload)
                    .map(|s| self.preference(s, cx)),
            )
            .child(label("Release channel", p.secondary))
            .child(picker)
            .children(d.channel_valid.then(|| {
                explanation(
                    p,
                    if self.settings.dev {
                        opt_ins::DEV
                    } else {
                        opt_ins::STABLE
                    },
                )
            }))
            .children((!d.checking).then(|| {
                key(p, "Check for updates", false, cx, |v, _, cx| {
                    v.sync_desktop(cx);
                    v.check_updates(cx)
                })
            }))
            .child(label(
                if cfg!(target_os = "macos") {
                    "Stable updates the app. Dev checks the engine only."
                } else {
                    "Stable updates the desktop bundle when installed."
                },
                p.muted,
            ))
            .child(label(d.update.clone(), p.secondary))
            .children(d.offer.as_ref().map(|offer| self.install_key(offer, cx)))
    }

    pub(super) fn settings(&self, cx: &Cx) -> Div {
        col()
            .children(self.desktop.as_ref().map(|d| self.startup(d, cx)))
            .children(self.catalog_notice().map(|text| label(text, AMBER)))
            .child(title("Replies").text_size(px(18.)))
            .children(
                opt_ins::SWITCHES
                    .iter()
                    .filter(|s| s.reload)
                    .map(|s| self.preference(s, cx)),
            )
            .children(latin_status(self.local()).map(|s| label(s, self.p.secondary)))
            .children(["qwen4", "nemo"].iter().any(|key| self.local()["latin_vocab_only"][key]
                .as_bool().is_some_and(|effective| effective != self.settings.latin_vocab_only))
                .then(|| label("The engine reports a different setting. Environment variables or models.toml can override this preference.", self.p.secondary)))
            .child(self.learning(cx))
            .child(self.tools(cx))
            .child(self.agent_settings(cx))
            .children(self.desktop.as_ref().map(|d| self.updates(d, cx)))
            .child(self.appearance(cx))
    }

    fn appearance(&self, cx: &Cx) -> Div {
        let p = self.p;
        col()
            .child(title("Appearance & Connection").text_size(px(18.)))
            .child(label("Theme", p.secondary))
            .children(
                THEMES
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| oxe_control::settings::THEMES.contains(i))
                    .map(|(i, name)| {
                        key(p, *name, i == self.settings.theme, cx, move |v, _, cx| {
                            v.save(cx, |s| s.theme = i, |v, _| v.p = v.settings.palette());
                        })
                    }),
            )
            .child(label("Engine address", p.secondary))
            .child(label(
                "CLI and MCP share local addresses. Remote addresses apply only to Arcade.",
                p.muted,
            ))
            .child(row().child(field(p, &self.endpoint)).child(key(
                p,
                "Apply",
                true,
                cx,
                |v, _, cx| {
                    if v.busy.is_some() || v.transfer.as_ref().is_some_and(ActivePull::active) {
                        v.note = "Wait for the current job to finish.".into();
                        return;
                    }
                    match client::endpoint(&v.endpoint.read(cx).value()) {
                        Ok(url) => {
                            let changed = v.settings.endpoint != url;
                            v.save(
                                cx,
                                |s| s.endpoint = url,
                                move |v, cx| {
                                    if changed {
                                        if let Some(waiter) = retire_incompatible(
                                            &v.settings.endpoint,
                                            &mut v.engine,
                                            &mut v.fleet,
                                            &mut v.cockpit,
                                            &mut v.shutdowns,
                                        ) {
                                            v.finish_disconnect(Some(waiter), cx);
                                        }
                                        v.node = 0;
                                        v.reset_composer = true;
                                        v.render_info.clear();
                                        v.seed = None;
                                        v.events = None;
                                        v.clear_chat();
                                        v.snapshot = None;
                                        v.last_models.clear();
                                        v.catalog_access = None;
                                        v.reload_needed = false;
                                        v.advertise_open = false;
                                        v.advertise = None;
                                        v.model.clear();
                                        v.mode_models = Default::default();
                                        v.image_result = None;
                                        v.studio_state = Studio::default();
                                        v.png = None
                                    }
                                    v.overlay = None;
                                    v.refresh(cx)
                                },
                            );
                        }
                        Err(e) => v.note = e.to_string(),
                    }
                },
            )))
    }
    fn apply_server_settings(&mut self, cx: &mut Cx) {
        if self.can_reload() {
            self.reload_needed = true;
            if self.busy.is_none() {
                self.reload_catalog(cx);
            }
        } else {
            self.note = self
                .catalog_notice()
                .unwrap_or("Saved. The local engine reads this setting on startup.")
                .into();
        }
    }

    pub(crate) fn save(
        &mut self,
        cx: &mut Cx,
        edit: impl FnOnce(&mut Settings),
        done: impl FnOnce(&mut Self, &mut Cx) + 'static,
    ) {
        if self.saving {
            self.note = "Saving settings. Try again shortly.".into();
            return;
        }
        self.saving = true;
        let mut previous = self.settings.clone();
        let mut next = previous.clone();
        edit(&mut next);
        let switching = next.endpoint != previous.endpoint;
        if switching {
            self.busy = Some("Changing endpoint");
        }
        cx.spawn(async move |this, cx| {
            let result = cx
                .background_executor()
                .spawn(async move {
                    commit_settings(&mut previous, |s| *s = next, preferences::save)
                        .map(|()| previous)
                })
                .await;
            let _ = this.update(cx, |v, cx| {
                v.saving = false;
                if switching {
                    v.busy = None;
                }
                match result {
                    Ok(mut next) => {
                        next.dev = v.settings.dev;
                        v.settings = next;
                        done(v, cx);
                    }
                    Err(e) => v.note = e.to_string(),
                }
                cx.notify();
            });
        })
        .detach();
    }
}
