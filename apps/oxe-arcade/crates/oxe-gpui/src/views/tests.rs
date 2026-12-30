use super::agents::agent_model;
use super::settings::{commit_settings, mcp_config};
use super::*;
#[cfg(test)]
mod rendering {
    use super::*;
    #[test]
    fn roof_is_live_and_clamps_bar_only() {
        let mut local = json!({"hardware":{"throughput":{"phase":"decode","silicon":{"achieved_gbps":150,"roof_gbps":135,"active_backend":"CPU"}}}});
        let (text, bar) = roof_gauge(&local).unwrap();
        assert!(text.contains("CPU") && text.contains("111%"));
        assert_eq!(bar, 1.);
        local["hardware"]["throughput"]["phase"] = "idle".into();
        assert!(roof_gauge(&local).is_none());
        assert!(roof_gauge(&Json::Null).is_none());
    }
    #[test]
    fn capability_labels_require_reported_data() {
        assert_eq!(latin_status(&Json::Null), None);
        assert_eq!(
            latin_status(&json!({"latin_vocab_only":{"qwen4":false,"nemo":true}})).unwrap(),
            "English-only boost on server · Qwen4 Off · Mistral Nano On"
        );
        assert_eq!(hexagon_status(&Json::Null), None);
        assert_eq!(accelerator_status(&Json::Null), None);
        let idle = json!({"hardware":{"available_accelerators":["Metal", "Apple Neural Engine"]}});
        assert_eq!(
            accelerator_status(&idle).as_deref(),
            Some("Available accelerators · Metal, Apple Neural Engine")
        );
        let status = json!({"hardware":{"adreno_vulkan":"Adreno","hexagon_v73":{"fitq_hmx":true,"w8a8":false}}});
        assert_eq!(
            accelerator_status(&status).unwrap(),
            "Compact prompt acceleration available · 8-bit compute unavailable · GPU compute · Adreno (Vulkan)"
        );
        assert_eq!(stq_badge(&Json::Null), None);
        assert_eq!(
            stq_badge(&json!({"stq_sidecar_bytes": 1250000000})).unwrap(),
            "Fast-mode helper file · 1.25 GB"
        );
        let local =
            json!({"hardware":{"hexagon_v73":{"hmx_w4a8":true,"dsa":false,"vtcm_draft":true}}});
        assert_eq!(
            hexagon_status(&local).unwrap(),
            "AI chip · fast prompts yes · attention no · local guesses yes"
        );
    }

    #[test]
    fn live_prefill_shows_fresh_and_cached_tokens() {
        let mut local = json!({"hardware":{"throughput":{
            "phase":"prefill","prompt_tokens":2048,"prompt_total":4096,
            "cached_tokens":256,"prefill_tok_s":391.4
        }}});
        assert_eq!(
            throughput_status(&local).as_deref(),
            Some("PREFILL 391.4 tok/s  ·  2048/4096 tok  ·  256 cached")
        );
        assert_eq!(throughput_nav_badge(&local).as_deref(), Some("PF 391 t/s"));
        assert_eq!(prefill_progress(&local), Some(0.5));

        let live = &mut local["hardware"]["throughput"];
        live["prompt_tokens"] = json!(0);
        live["prompt_total"] = json!(0);
        live["cached_tokens"] = json!(4096);
        live["prefill_tok_s"] = Json::Null;
        assert_eq!(
            throughput_status(&local).as_deref(),
            Some("PREFILL —  ·  0/0 tok  ·  4096 cached")
        );
        assert_eq!(throughput_nav_badge(&local).as_deref(), Some("PF —"));
        assert_eq!(prefill_progress(&local), None);
    }

    #[test]
    fn live_decode_uses_flat_fallback_and_optional_prefill_rate() {
        let mut local = json!({"hardware": {}, "throughput":{
            "phase":"decode","generated_tokens":128,"decode_tok_s":42.3,"prefill_tok_s":391.4
        }});
        assert_eq!(
            throughput_status(&local).as_deref(),
            Some("DECODE 42.3 tok/s  ·  128 tok  ·  prefill 391.4 tok/s")
        );
        assert_eq!(throughput_nav_badge(&local).as_deref(), Some("42.3 t/s"));
        assert_eq!(prefill_progress(&local), None);
        local["throughput"]["prefill_tok_s"] = Json::Null;
        assert_eq!(
            throughput_status(&local).as_deref(),
            Some("DECODE 42.3 tok/s  ·  128 tok")
        );
    }

    #[test]
    fn idle_shows_last_turn_only_on_home() {
        let local = json!({"hardware":{"throughput":{"phase":"idle","last":{
            "prompt_tokens":4096,"cached_tokens":256,"generated_tokens":128,
            "prefill_tok_s":391.4,"decode_tok_s":42.3
        }}}});
        assert_eq!(
            throughput_status(&local).as_deref(),
            Some("Last turn  ·  prefill 391.4 tok/s  ·  decode 42.3 tok/s")
        );
        assert_eq!(throughput_nav_badge(&local), None);
        assert_eq!(prefill_progress(&local), None);
    }

    #[test]
    fn hardware_readings_survive_cockpit_and_control_status() {
        let runtime = json!({
            "experts":{"resident":227,"total":256,"all_warm":0,"layers":40},
            "moe":{"w4a8_layers":12,"native_cpu_layers":28},
            "cascade":{"sam":{"accepted":3,"proposed":4}, "tool_sam":{"accepted":0,"proposed":2},
                "dflash2":{"accepted":4,"proposed":8},"mtp":{"accepted":2,"proposed":2}},
            "batch":{"active":2,"peak":4},
            "ttft":{"last_ms":128,"ema_ms":110},
            "first_tool_call":{"last_ms":400,"ema_ms":350}
        });
        let local = json!({"hardware":{"throughput":{"runtime":runtime},"desktop_reclaim":{
            "freed_mib":3000,"before_mib":23000,"after_mib":26000,"elapsed_ms":801,"oxe_swap_bytes":0
        }}});
        let lines = runtime_lines(&local, &local);
        assert_eq!(
            lines,
            runtime_lines(&json!({"throughput":{"runtime":runtime}}), &local)
        );
        let text = lines.join("\n");
        for reading in [
            "227/256",
            "0/40",
            "12 W4A8",
            "28 native/CPU",
            "SAM  3/4",
            "ToolSam  0/2",
            "DFlash2  4/8",
            "MTP  2/2",
            "75.0%",
            "B=2",
            "peak 4",
            "128 ms",
            "EMA 110 ms",
            "400 ms",
            "EMA 350 ms",
            "+3000 MiB",
            "23000 → 26000",
            "801 ms",
            "swap=0",
        ] {
            assert!(text.contains(reading), "{reading} missing from {text}");
        }
        assert!(runtime_lines(&json!({}), &json!({})).is_empty());
    }

    #[test]
    fn throughput_fields_are_optional_for_legacy_status() {
        for local in [
            Json::Null,
            json!({"hardware":{"active_backend":"CPU"},"state":"Busy"}),
            json!({"throughput":{"phase":"idle"}}),
        ] {
            assert_eq!(throughput_status(&local), None);
            assert_eq!(throughput_nav_badge(&local), None);
            assert_eq!(prefill_progress(&local), None);
        }
    }

    #[test]
    fn latin_vocab_toggle_commits_to_shared_preferences() {
        let mut settings = Settings::default();
        assert!(!settings.latin_vocab_only);
        commit_settings(
            &mut settings,
            |s| s.latin_vocab_only = !s.latin_vocab_only,
            |_, next| {
                assert_eq!(
                    serde_json::to_value(next).unwrap()["latin_vocab_only"],
                    true
                );
                Ok(())
            },
        )
        .unwrap();
        assert!(settings.latin_vocab_only);
    }

    #[test]
    fn concurrency_toggle_commits_to_shared_preferences() {
        let mut settings = Settings::default();
        commit_settings(
            &mut settings,
            |s| s.multi_stream = !s.multi_stream,
            |old, next| {
                assert!(old.multi_stream);
                assert_eq!(serde_json::to_value(next).unwrap()["multi_stream"], false);
                Ok(())
            },
        )
        .unwrap();
        assert!(!settings.multi_stream);
        commit_settings(
            &mut settings,
            |s| s.online_distill = Some(true),
            |old, next| {
                assert_eq!(old.online_distill, None);
                assert_eq!(serde_json::to_value(next).unwrap()["online_distill"], true);
                Ok(())
            },
        )
        .unwrap();
        assert_eq!(settings.online_distill, Some(true));
    }

    #[test]
    fn failed_save_keeps_live_endpoint() {
        let mut settings = Settings::default();
        let edit = |s: &mut Settings| s.endpoint = "http://[::1]:8123".into();
        assert!(
            commit_settings(&mut settings, edit, |_, _| Err(std::io::Error::other(
                "read-only"
            )))
            .is_err()
        );
        assert_eq!(settings, Settings::default());
        commit_settings(&mut settings, edit, |_, _| Ok(())).unwrap();
        assert_eq!(settings.endpoint, "http://[::1]:8123");
    }

    #[test]
    fn pairing_only_encodes_public_origins() {
        use crate::fleet::mesh_address;
        let id = "f".repeat(64);
        assert!(mesh_address(&format!("oxe://{id}")));
        assert!(mesh_address(&format!("iroh://{id}")));
        assert!(!mesh_address(&format!("oxe://{id}?token=example")));
        assert!(!mesh_address("http://localhost:8090"));
    }
    #[test]
    fn no_assumed_route_or_capacity() {
        assert!(matches!(
            link(&json!({"iroh_origin":"oxe://abc"}), &Json::Null),
            Link::Unknown
        ));
        assert_eq!(memory(&Json::Null).1, 0.);
        assert_eq!(
            memory(&json!({"available_memory_bytes":12,"total_memory_bytes":16})).1,
            0.75
        );
    }
    #[test]
    fn backend_requires_authoritative_telemetry() {
        assert_eq!(
            backend(
                &json!({"platform":"macOS","backend":"old","hardware":{"active_backend":null}})
            ),
            "Backend unreported"
        );
        assert_eq!(
            backend(&json!({"hardware":{"active_backend":"Metal"}})),
            "Metal"
        );
    }
}

#[cfg(test)]
mod alignment {
    use super::*;

    #[test]
    fn unload_requires_an_idle_resident_model() {
        for (state, allowed) in [
            ("Ready", true),
            ("Hibernated", true),
            ("Busy", false),
            ("Empty", false),
            ("Loading", false),
            ("Offline", false),
        ] {
            assert_eq!(
                can_unload(&json!({"state": state, "active_model": "demo"})),
                allowed
            );
            assert!(!can_unload(&json!({"state": state})));
        }
        assert!(!can_unload(
            &json!({"state":"Hibernated","active_model":"demo","active_requests":1})
        ));
        assert!(!can_unload(
            &json!({"state":"Ready","active_model":"demo","queued_requests":1})
        ));
        assert!(can_unload(&json!({
            "state":"Empty",
            "parked_workers":[{"model":"image"}],
            "has_unloadable_workers":true
        })));
        assert!(!can_unload(&json!({
            "state":"Busy",
            "parked_workers":[{"model":"image"}],
            "has_unloadable_workers":true
        })));
    }

    #[test]
    fn agent_connect_uses_only_catalog_text_models() {
        let rows = [
            json!({"id":"flux:strict","kind":"image","base_id":"flux","mode":"strict"}),
            json!({"id":"voice","kind":"speech"}),
            json!({"id":"first","kind":"text","mode":"strict"}),
            json!({"id":"active","kind":"text","mode":"strict"}),
        ];
        for selected in ["flux", "voice"] {
            assert_eq!(
                agent_model(choices(&rows), selected, Some("active")),
                Some("active")
            );
            assert_eq!(
                agent_model(choices(&rows), selected, Some("voice")),
                Some("first")
            );
            assert_eq!(agent_model(choices(&rows[..2]), selected, None), None);
        }
        assert_eq!(
            agent_model(choices(&rows), "first", Some("active")),
            Some("first")
        );
    }

    #[test]
    fn status_and_child_health_keep_zero_distinct_from_missing() {
        assert_eq!(
            silicon_name(&json!({"platform":"linux","silicon":"apple,t8103"})),
            "Apple silicon · Linux"
        );
        assert!(silicon_name(&json!({"silicon":"qcom,x1e80100"})).starts_with("Snapdragon X"));
        let child: oxe_control::status::EngineTelemetry =
            serde_json::from_str(r#"{"status":"ok"}"#).unwrap();
        assert_eq!(child.process_swap_bytes, None);
        let status = json!({"hardware":{"silicon":"Apple M4","os":"macos","active_backend":"Metal prefill",
            "available_accelerators":["Metal"], "process_swap_bytes":0,"expert_slots_per_layer":86,"experts_per_layer":256},
            "state":"Ready","model":"qwen4","active_requests":0,"queued_requests":0});
        let dto: oxe_control::status::ControlStatus = serde_json::from_value(status).unwrap();
        let local = control::status(&json!(dto));
        assert_eq!(backend(&local), "Metal prefill");
        assert_eq!(local["active_model"], "qwen4");
        assert!(residency(&local).contains("0 B"));
        assert!(residency(&local).contains("86/256"));
        assert!(!residency(&Json::Null).contains("0 B"));
        assert_eq!(
            memory(&json!({"total_memory_bytes":0,"available_memory_bytes":1})).1,
            0.
        );
    }

    #[test]
    fn fleet_shows_measured_links_and_fallback_without_fingerprints() {
        let fleet: Json = serde_json::from_str(r#"{"nodes":[{"healthy":true,"rtt_ms":2.25,"link_mbps":726.4,"cache_epoch":3,"prefix":{"epoch":3,"blocks":["digest"],"model":"demo","ttl_ms":60000}}],"shared_prefill":{"policy":"auto","enabled":true,"last_decision":"fallback","helper_node":"helper","decode_node":"local","active_transfers":0}}"#).unwrap();
        let node = &fleet["nodes"][0];
        assert_eq!(
            node_metrics(node),
            [
                "RTT 2.25 ms",
                "Link probe 726.4 Mbps",
                "Warm prefix hint · demo"
            ]
        );
        let plan = prefill(&fleet["shared_prefill"]).join(" ");
        assert!(
            plan.contains("auto") && plan.contains("fallback") && plan.contains("Helper helper")
        );
        assert!(matches!(
            link(&json!({"transport":"relay"}), &Json::Null),
            Link::Relay
        ));
        assert!(matches!(
            link(&json!({"transport":"direct"}), &Json::Null),
            Link::Direct
        ));
        let helper = json!({"name":"worker","healthy":true});
        let streaming = json!({"last_decision":"streaming","helper_node":"worker"});
        assert!(matches!(link(&helper, &streaming), Link::Streaming));
        assert!(matches!(
            link(&helper, &fleet["shared_prefill"]),
            Link::Online
        ));
        assert!(node_metrics(&Json::Null).is_empty() && prefill(&Json::Null).is_empty());
    }

    #[test]
    fn mcp_setup_is_parseable_for_both_clients() {
        let binary = "/Applications/OXE Arcade.app/Contents/MacOS/oxe";
        let endpoint = "http://127.0.0.1:9010";
        let claude: Json = serde_json::from_str(&mcp_config(true, binary, endpoint)).unwrap();
        let codex: toml::Table = toml::from_str(&mcp_config(false, binary, endpoint)).unwrap();
        for entry in [
            &claude["mcpServers"]["oxe"],
            &json!(codex)["mcp_servers"]["oxe"],
        ] {
            assert_eq!(entry["command"], binary);
            assert_eq!(entry["args"], json!(["mcp", "--endpoint", endpoint]));
        }
        assert_eq!(
            codex["mcp_servers"]["oxe"]["tool_timeout_sec"].as_integer(),
            Some(1800)
        );
    }
}
