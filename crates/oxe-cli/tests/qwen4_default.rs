//! Exercise registration through the actual Qwen4 header and budget checks.
use gguf::GgmlType;
use model::testkit::GgufWriter;
use std::path::Path;
use std::process::Command;

fn writer() -> GgufWriter {
    GgufWriter {
        kv: vec![],
        n_kv: 0,
        tensors: vec![],
    }
}

fn target(path: &Path) {
    let mut w = writer();
    w.str("general.architecture", "qwen4exp");
    for (key, value) in [
        ("embedding_length", 2048),
        ("expert_count", 256),
        ("expert_used_count", 8),
        ("expert_feed_forward_length", 512),
        ("expert_shared_feed_forward_length", 512),
        ("hyper_connection.count", 4),
        ("hyper_connection.low_rank", 256),
        ("attention.head_count", 16),
        ("attention.head_count_kv", 2),
        ("ssm.inner_size", 4096),
        ("ssm.time_step_rank", 32),
        ("ssm.group_count", 16),
        ("ssm.conv_kernel", 4),
        ("ssm.state_size", 128),
        ("attention.key_length", 256),
        ("attention.value_length", 256),
        ("rope.dimension_count", 64),
        ("full_attention_interval", 4),
        ("embedding_length_per_layer_input", 128),
        ("attention.indexer.head_count", 4),
        ("attention.indexer.key_length", 128),
        ("attention.indexer.top_k", 2048),
        ("ple.ngram_size", 3),
        ("ple.heads_per_ngram", 8),
        ("ple.conv_kernel", 4),
    ] {
        w.u32(&format!("qwen4exp.{key}"), value);
    }
    w.u32("qwen4exp.block_count", 41);
    w.u32("qwen4exp.nextn_predict_layers", 1);
    w.arr_i32("qwen4exp.rope.dimension_sections", &[11, 11, 10, 0]);
    w.arr_i32("qwen4exp.ple.layers", &[1]);
    w.arr_i32("qwen4exp.ple.layer_multipliers", &[1; 3]);
    w.arr_i32("qwen4exp.ple.head_offsets", &[0; 16]);
    w.arr_i32("qwen4exp.ple.head_vocab_sizes", &[1; 16]);
    w.u32("qwen4exp.ple.eos_token_id", 0);
    w.f32("qwen4exp.rope.freq_base", 10_000_000.);
    w.f32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6);

    // Only headers are read. All F32 views share one sparse payload sized
    // for the largest tensor, so the test never allocates model weights.
    let mut group = |prefix: &str, tensors: &[(&str, &[u64])]| {
        for (name, shape) in tensors {
            w.tensors.push((
                format!("{prefix}{name}"),
                shape.to_vec(),
                GgmlType::F32,
                vec![],
            ));
        }
    };
    group(
        "",
        &[
            ("token_embd.weight", &[2048, 248320]),
            ("output.weight", &[2048, 248320]),
            ("output_hc_norm.weight", &[8192]),
            ("output_hc_down.weight", &[8192, 256]),
            ("output_hc_up.weight", &[256, 8192]),
            ("per_layer_token_embd.weight", &[128, 1]),
        ],
    );
    for i in 0..=40 {
        let prefix = format!("blk.{i}.");
        for kind in ["attn", "ffn"] {
            group(
                &format!("{prefix}hc_{kind}_"),
                &[
                    ("down_inject.weight", &[8192, 260]),
                    ("norm.weight", &[8192]),
                    ("up.weight", &[256, 8192]),
                ],
            );
        }
        group(
            &prefix,
            &[
                ("ffn_gate_inp.weight", &[2048, 256]),
                ("ffn_gate_inp_shexp.weight", &[2048]),
                ("ffn_gate_exps.weight", &[2048, 512, 256]),
                ("ffn_up_exps.weight", &[2048, 512, 256]),
                ("ffn_down_exps.weight", &[512, 2048, 256]),
                ("ffn_gate_shexp.weight", &[2048, 512]),
                ("ffn_up_shexp.weight", &[2048, 512]),
                ("ffn_down_shexp.weight", &[512, 2048]),
            ],
        );
        if i % 4 == 3 || i == 40 {
            group(
                &prefix,
                &[
                    ("attn_q.weight", &[2048, 8192]),
                    ("attn_k.weight", &[2048, 512]),
                    ("attn_v.weight", &[2048, 512]),
                    ("attn_output.weight", &[4096, 2048]),
                    ("attn_q_norm.weight", &[256]),
                    ("attn_k_norm.weight", &[256]),
                    ("indexer.q_proj.weight", &[2048, 512]),
                    ("indexer.k_proj.weight", &[2048, 128]),
                    ("indexer.q_norm.weight", &[128]),
                    ("indexer.k_norm.weight", &[128]),
                ],
            );
        } else {
            group(
                &prefix,
                &[
                    ("attn_qkv_gate.weight", &[2048, 12288]),
                    ("ssm_beta_alpha.weight", &[2048, 64]),
                    ("ssm_conv1d.weight", &[4, 8192]),
                    ("ssm_dt.bias", &[32]),
                    ("ssm_a", &[32]),
                    ("ssm_norm.weight", &[128]),
                    ("ssm_out.weight", &[4096, 2048]),
                ],
            );
        }
    }
    group(
        "blk.1.",
        &[
            ("ple_key.weight", &[2048, 8192]),
            ("ple_value.weight", &[2048, 2048]),
            ("ple_norm_key.weight", &[8192]),
            ("ple_norm_query.weight", &[8192]),
            ("ple_norm_conv.weight", &[8192]),
            ("ple_conv1d.weight", &[4, 8192]),
        ],
    );
    group(
        "blk.40.nextn.",
        &[
            ("eh_proj.weight", &[4096, 2048]),
            ("enorm.weight", &[2048]),
            ("hnorm.weight", &[8192]),
            ("hc_head_norm.weight", &[8192]),
            ("hc_head_down.weight", &[8192, 256]),
            ("hc_head_up.weight", &[256, 8192]),
        ],
    );
    w.write(path);
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(2 << 30)
        .unwrap();
}

#[test]
fn qwen4_native_default_and_explicit_dflash2() {
    let temp = tempfile::tempdir().unwrap();
    let dir = temp.path();
    let model = dir.join("target.gguf");
    target(&model);
    let draft = dir.join("dflash2.gguf");
    let mut w = writer();
    w.str("general.architecture", "dflash");
    w.u32("dflash.embedding_length", 2048);
    for name in ["blk.0.attn_conv_base", "selector_hidden.weight"] {
        w.tensor(name, &[32], GgmlType::F32, 1);
    }
    w.write(&draft);
    let add = |id: &str, extra: &[&str]| {
        let out = Command::new(env!("CARGO_BIN_EXE_oxe"))
            .env("XDG_CONFIG_HOME", dir)
            .args(["models", "add"])
            .arg(&model)
            .args(["--id", id])
            .args(extra)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    };
    add("native", &[]);
    add("external", &["--draft-model", draft.to_str().unwrap()]);
    add("plain", &["--spec-type", "none"]);
    let catalog = std::fs::read_to_string(dir.join("oxe/models.toml")).unwrap();
    let doc = catalog.parse::<toml_edit::DocumentMut>().unwrap();
    let models = &doc["models"];
    let arg = |id: &str, key: &str| {
        let mut args = models[id]["arguments"].as_array().unwrap().iter();
        args.find(|a| a.as_str() == Some(key))?;
        args.next()?.as_str()
    };
    assert_eq!(arg("native", "--spec-type"), Some("mtp"));
    assert_eq!(arg("native", "--draft"), Some("3"));
    assert_eq!(arg("native", "--draft-model"), None);
    assert_eq!(arg("external", "--draft-model"), draft.to_str());
    assert_eq!(arg("external", "--spec-type"), Some("draft-dflash2"));
    assert_eq!(arg("external", "--draft"), None);
    assert_eq!(arg("plain", "--spec-type"), Some("none"));
    let scratch = |id: &str| {
        models[id]["allocation_budget"]["scratch_bytes"]
            .as_integer()
            .unwrap()
    };
    assert_eq!(scratch("native") - scratch("external"), 433 << 20);
}
