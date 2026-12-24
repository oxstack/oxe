//! An edit belongs to one loopback catalogue revision, even across live refreshes.
use super::*;
use oxe_control::advertise::*;

pub(super) struct AdvertiseDraft {
    pub original: AdvertiseConfigResponse,
    pub data: AdvertiseConfigResponse,
    pub saving: bool,
    conflict: Option<AdvertiseConfigResponse>,
    pub needs_reload: bool,
    pub error: Option<String>,
}

impl AdvertiseDraft {
    pub(crate) fn new(data: AdvertiseConfigResponse) -> Self {
        Self {
            needs_reload: data.needs_reload,
            original: data.clone(),
            data,
            saving: false,
            conflict: None,
            error: None,
        }
    }

    pub fn refresh(draft: &mut Option<Self>, data: AdvertiseConfigResponse) {
        if draft.as_ref().is_none_or(Self::can_refresh) {
            *draft = Some(Self::new(data));
        }
    }

    pub fn revert(&mut self) {
        if !self.saving {
            if let Some(latest) = self.conflict.take() {
                *self = Self::new(latest);
                return;
            }
            self.data = self.original.clone();
            self.error = None;
        }
    }

    pub fn can_refresh(&self) -> bool {
        !self.saving && !self.dirty()
    }

    pub fn dirty(&self) -> bool {
        self.data.recommended_client_model != self.original.recommended_client_model
            || self.changes().next().is_some()
    }

    fn changes(&self) -> impl Iterator<Item = ModelPatch> + '_ {
        self.data
            .models
            .iter()
            .zip(&self.original.models)
            .filter_map(|(m, old)| {
                let change = |mode: &str| {
                    let state = m.variants.get(mode)?;
                    let before = old.variants.get(mode)?;
                    if state.enabled == before.enabled && state.profile == before.profile {
                        return None;
                    }
                    let mut profile = state.profile.clone();
                    profile.enabled = Some(state.enabled);
                    Some(profile)
                };
                let patch = ModelPatch {
                    id: m.id.clone(),
                    advertised: (m.advertised != old.advertised).then_some(m.advertised),
                    strict: change("strict"),
                    fast: change("fast"),
                    turbo: change("turbo"),
                    long_ctx_1m: (m.long_ctx_1m.enabled != old.long_ctx_1m.enabled)
                        .then_some(m.long_ctx_1m.enabled),
                };
                (patch.advertised.is_some()
                    || patch.strict.is_some()
                    || patch.fast.is_some()
                    || patch.turbo.is_some()
                    || patch.long_ctx_1m.is_some())
                .then_some(patch)
            })
    }

    pub fn changed(&self, id: &str) -> bool {
        self.changes().any(|m| m.id == id)
    }

    pub fn preview(&self) -> Vec<String> {
        let mut ids = Vec::new();
        for m in self.data.models.iter().filter(|m| m.advertised) {
            ids.extend(m.other_routes.iter().cloned());
            for mode in oxe_control::opt_ins::MODES.iter().map(|d| d.id) {
                if let Some(v) = m.variants.get(mode).filter(|v| v.enabled) {
                    ids.push(v.alias.clone());
                }
            }
            if m.supports_long_memory() && m.long_ctx_1m.enabled {
                ids.push(format!("{}:1m", m.id));
            }
        }
        ids
    }

    pub fn update(&mut self, index: usize, edit: impl FnOnce(&mut AdvertisedModel)) {
        if self.saving {
            return;
        }
        let Some(model) = self.data.models.get_mut(index) else {
            return;
        };
        edit(model);
        self.error = None;
        if let Some(id) = &self.data.recommended_client_model
            && !self.preview().contains(id)
        {
            self.data.recommended_client_model = None;
        }
    }
}

impl OxeArcadeView {
    pub(super) fn save_advertise(&mut self, cx: &mut Context<Self>) {
        let Some(addr) = self.snapshot.as_ref().and_then(|s| s.control) else {
            return;
        };
        let Some(d) = self.advertise.as_mut().filter(|d| !d.saving && d.dirty()) else {
            return;
        };
        let patch = AdvertisePatch {
            revision: d.data.revision.clone(),
            apply_mode: ApplyMode::default(),
            models: d.changes().collect(),
            recommended_client_model: d.data.recommended_client_model.clone(),
        };
        d.saving = true;
        d.error = None;
        cx.spawn(async move |this, cx| {
            let (result, latest) = cx
                .background_executor()
                .spawn(async move {
                    let result = client::save_advertise(addr, &patch);
                    let conflict = result
                        .as_ref()
                        .is_err_and(|e| e.to_string().starts_with("HTTP 409 "));
                    let latest = if result.is_ok() || conflict {
                        client::get_advertise(addr).ok()
                    } else {
                        None
                    };
                    (result.map_err(|e| e.to_string()), latest)
                })
                .await;
            let _ = this.update(cx, |v, cx| {
                if v.snapshot.as_ref().and_then(|s| s.control) != Some(addr) {
                    return;
                }
                let Some(d) = v.advertise.as_mut().filter(|d| d.saving) else {
                    return;
                };
                d.saving = false;
                match (result, latest) {
                    (Ok(_), Some(data)) => *d = AdvertiseDraft::new(data),
                    (Err(e), Some(data)) => {
                        d.conflict = Some(data);
                        d.error = Some(format!(
                            "{e}. Your draft is intact. Revert to load the latest settings."
                        ));
                    }
                    (Err(e), None) => d.error = Some(format!("Could not save. {e}")),
                    (Ok(reply), None) => {
                        d.needs_reload = reply.needs_reload;
                        d.original = d.data.clone();
                        d.error = Some("Saved. Refresh to get the latest catalogue.".into());
                    }
                }
                cx.notify();
            });
        })
        .detach();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn preview_and_dirty_refresh() {
        let data = AdvertiseConfigResponse {
            needs_reload: false,
            revision: "first".into(),
            host_capabilities: HostCapabilities::default(),
            recommended_client_model: None,
            models: vec![AdvertisedModel {
                fitq: None,
                id: "voice".into(),
                kind: "audio".into(),
                advertised: true,
                other_routes: vec!["voice".into()],
                is_moe: false,
                base_context_window: 1,
                context_presets: vec![],
                prefill_choices: vec![],
                kv_choices: vec![],
                placement_choices: vec![],
                variants: Default::default(),
                long_ctx_1m: LongContext {
                    supported: false,
                    enabled: false,
                },
            }],
        };
        let mut draft = Some(AdvertiseDraft::new(data.clone()));
        let d = draft.as_mut().unwrap();
        assert_eq!(d.preview(), ["voice"]);
        d.update(0, |m| m.advertised = false);
        assert!(d.dirty() && d.preview().is_empty());
        AdvertiseDraft::refresh(&mut draft, data);
        assert!(draft.unwrap().preview().is_empty());
    }
}
