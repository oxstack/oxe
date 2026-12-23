use super::*;
use gpui::prelude::FluentBuilder;

impl OxeArcadeView {
    pub(super) fn fleet(&self, cx: &Cx) -> Div {
        let p = self.p;
        let nodes = self.nodes();
        let selected = nodes.get(self.node).unwrap_or(&Json::Null);
        let (ram, value) = memory(selected);
        let cluster = self.fleet.topology["nodes"].is_array()
            || self
                .snapshot
                .as_ref()
                .is_some_and(|s| s.cluster["nodes"].is_array());
        let plan = if self.fleet.topology["nodes"].is_array() {
            &self.fleet.topology["shared_prefill"]
        } else {
            self.snapshot
                .as_ref()
                .map_or(&Json::Null, |s| &s.cluster["shared_prefill"])
        };
        let links = if cluster {
            nodes.iter().map(|n| link(n, plan)).collect()
        } else {
            vec![]
        };
        let mut list = col();
        for (i, n) in nodes.iter().enumerate() {
            let name = n["name"].as_str().unwrap_or("Local");
            let route = if n["healthy"] == false {
                "OFFLINE"
            } else if cluster {
                link(n, plan).label()
            } else if self.fleet.agent.is_some() {
                "Local engine"
            } else {
                "Standalone"
            };
            list = list.child(key(
                p,
                format!("{}   {name}    /    {route}", i + 1),
                i == self.node,
                cx,
                move |v, _, _| v.node = i,
            ))
        }
        let addr = selected["iroh_origin"].as_str().unwrap_or(if cluster {
            "Mesh address unavailable"
        } else {
            &self.settings.endpoint
        });
        let pairing = if self.fleet.address.is_some() {
            "Copy Pairing Details"
        } else {
            "+ Pair Computer"
        };
        let mut actions = row()
            .flex_wrap()
            .child(key(p, pairing, true, cx, |v, _, _| {
                v.overlay = Some(Overlay::Pair)
            }));
        if self.fleet.agent.is_some() {
            actions = actions.child(key(p, "Disconnect", false, cx, |v, _, cx| v.disconnect(cx)));
        } else if !self.fleet.stopping {
            actions = actions.child(key(p, "Join from Private Invite", true, cx, |v, w, cx| {
                let item = cx.read_from_clipboard().and_then(|item| item.text());
                let Some((addr, secret)) = item.as_deref().and_then(crate::fleet::invitation)
                else {
                    v.fleet.status = "Copy a private Mesh invite first";
                    return;
                };
                v.mesh
                    .update(cx, |s, cx| s.set_value(addr.to_owned(), w, cx));
                v.join_key
                    .update(cx, |s, cx| s.set_value(secret.to_owned(), w, cx));
                v.start_fleet(true, w, cx);
            }));
            actions = actions.child(key(p, "Start as Fleet Master", false, cx, |v, w, cx| {
                v.start_fleet(false, w, cx)
            }));
        }
        col()
            .child(actions.child(label(self.fleet.status, p.secondary)))
            .when(cluster, |v| {
                v.child(label(
                    format!(
                        "Mesh · {} of {} nodes online",
                        nodes.iter().filter(|n| n["healthy"] == true).count(),
                        nodes.len()
                    ),
                    p.secondary,
                ))
            })
            .child(
                row()
                    .items_stretch()
                    .child(
                        screen(p)
                            .flex_1()
                            .child(label(
                                if self.fleet.address.is_some() {
                                    "LOCAL   /   FLEET MASTER"
                                } else if self.fleet.agent.is_some() && self.fleet.joining {
                                    "LOCAL   /   FLEET WORKER"
                                } else if nodes.is_empty() {
                                    "NO NODES"
                                } else if cluster {
                                    "MESH   /   TOPOLOGY"
                                } else {
                                    "LOCAL   /   STANDALONE"
                                },
                                p.phosphor,
                            ))
                            .child(radar(links, self.node))
                            .children(prefill(plan).into_iter().map(|s| label(s, NIGHT.secondary))),
                    )
                    .child(
                        panel(p)
                            .w(px(315.))
                            .child(title("Selected Node").text_size(px(18.)))
                            .child(list)
                            .child(label(addr.to_owned(), p.secondary))
                            .child(label(
                                format!(
                                    "Resident   {}",
                                    selected["active_model"].as_str().unwrap_or("None")
                                ),
                                p.muted,
                            ))
                            .child(label(silicon_name(selected), p.secondary))
                            .child(meter(value, p.accent))
                            .child(label(ram, p.muted))
                            .children(
                                node_metrics(selected)
                                    .into_iter()
                                    .map(|s| label(s, p.secondary)),
                            ),
                    ),
            )
    }
}
