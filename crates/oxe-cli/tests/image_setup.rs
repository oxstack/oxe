use std::{fs, process::Command};

#[test]
fn inspect_json_and_pending_dry_run_are_read_only() {
    let root = tempfile::tempdir().unwrap();
    let config = root.path().join("config");
    let file = root.path().join("model.safetensors");
    let header = br#"{"noise_refiner.test":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend(header);
    bytes.extend([0; 4]);
    fs::write(&file, bytes).unwrap();
    let run = |op: &str, flags: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_oxe"))
            .env("XDG_CONFIG_HOME", &config)
            .args(["image", op])
            .arg(&file)
            .args(flags)
            .output()
            .unwrap()
    };
    let output = run("inspect", &["--json"]);
    assert!(output.status.success(), "{:?}", output);
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["family"], "ZImage");
    assert_eq!(report["readiness"], "RecognizedPending");
    let human = run("inspect", &[]);
    assert!(human.status.success());
    let output = String::from_utf8(human.stdout).unwrap();
    assert!(output.contains("Support in progress") && !output.contains("RecognizedPending"));
    let dry = run("add", &["--alias", "art", "--dry-run"]);
    assert!(dry.status.success());
    assert!(String::from_utf8_lossy(&dry.stdout).contains("registration unavailable"));
    assert!(!run("add", &[]).status.success());
    assert!(!config.exists());
}

// Sparse files keep this integration test independent of model downloads.
fn gguf(path: &std::path::Path, arch: &str, tensors: Vec<(String, Vec<u64>)>) {
    use std::io::Write;
    fn string(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u64).to_le_bytes());
        out.extend(s.as_bytes());
    }
    let mut bytes = b"GGUF".to_vec();
    bytes.extend(3u32.to_le_bytes());
    bytes.extend((tensors.len() as u64).to_le_bytes());
    let mut metadata = vec![];
    let with_tok = arch == "qwen3";
    if arch == "qwen3" {
        metadata = vec![
            ("embedding_length", 2560u32),
            ("block_count", 36),
            ("attention.head_count", 32),
            ("attention.head_count_kv", 8),
            ("attention.key_length", 128),
            ("feed_forward_length", 9728),
        ];
    }
    let tok_entries = if with_tok { 3u64 } else { 0 };
    bytes.extend((1 + metadata.len() as u64 + tok_entries).to_le_bytes());
    string(&mut bytes, "general.architecture");
    bytes.extend(8u32.to_le_bytes());
    string(&mut bytes, arch);
    if with_tok {
        for (key, value) in [
            ("tokenizer.ggml.model", "gpt2"),
            ("tokenizer.ggml.pre", "qwen2"),
        ] {
            string(&mut bytes, key);
            bytes.extend(8u32.to_le_bytes());
            string(&mut bytes, value);
        }
        string(&mut bytes, "tokenizer.ggml.tokens");
        bytes.extend(9u32.to_le_bytes()); // array
        bytes.extend(8u32.to_le_bytes()); // string
        bytes.extend(1u64.to_le_bytes());
        string(&mut bytes, "<|endoftext|>");
    }
    for (key, n) in metadata {
        string(&mut bytes, &format!("qwen3.{key}"));
        bytes.extend(4u32.to_le_bytes());
        bytes.extend(n.to_le_bytes());
    }
    let mut offset = 0u64;
    for (name, shape) in tensors {
        string(&mut bytes, &name);
        bytes.extend((shape.len() as u32).to_le_bytes());
        for n in shape.iter().rev() {
            bytes.extend(n.to_le_bytes());
        }
        let elements = shape.iter().product::<u64>();
        let (ty, size) = if shape.len() == 1 {
            (0u32, elements * 4)
        } else if arch == "flux"
            && !name.starts_with("double_blocks.")
            && !name.starts_with("single_blocks.")
        {
            (1, elements * 2) // F16 embeddings, modulation and output
        } else if arch == "qwen3" && name.ends_with("attn_q.weight") {
            (12, elements / 256 * 144) // Q4_K
        } else if arch == "qwen3" && name.ends_with("attn_v.weight") {
            (14, elements / 256 * 210) // Q6_K
        } else {
            (8, elements / 32 * 34)
        };
        bytes.extend(ty.to_le_bytes());
        bytes.extend(offset.to_le_bytes());
        offset += size.next_multiple_of(32);
    }
    let mut file = fs::File::create(path).unwrap();
    file.write_all(&bytes).unwrap();
    file.set_len((bytes.len() as u64).next_multiple_of(32) + offset)
        .unwrap();
}
#[test]
fn klein_dry_run_register_remove_and_register_again() {
    use image_spec::{families, Variant};
    use std::io::Write;
    let root = tempfile::tempdir().unwrap();
    let dir = root.path();
    let config = dir.join("config");
    let catalog = dir.join("alternate/models.toml");
    let dit = dir.join("dit.gguf");
    gguf(
        &dit,
        "flux",
        families::spec(Variant::Klein4B)
            .tensors
            .into_iter()
            .map(|t| (t.primary.name, t.primary.shape))
            .collect(),
    );
    let run = |dry: bool| {
        let mut cmd = Command::new(env!("CARGO_BIN_EXE_oxe"));
        cmd.env("XDG_CONFIG_HOME", &config)
            .current_dir(dir)
            .args(["image", "add"])
            .arg(&dit)
            .args(["--config", "alternate/models.toml"]);
        if dry {
            cmd.arg("--dry-run");
        }
        cmd.output().unwrap()
    };
    let missing = run(false);
    assert!(!missing.status.success());
    assert!(
        String::from_utf8_lossy(&missing.stdout).contains("missing companions"),
        "{missing:?}"
    );
    let mut text = vec![("token_embd.weight".to_owned(), vec![151936, 2560])];
    for i in 0..36 {
        for (name, shape) in [
            ("attn_q", vec![4096, 2560]),
            ("attn_k", vec![1024, 2560]),
            ("attn_v", vec![1024, 2560]),
            ("attn_output", vec![2560, 4096]),
            ("attn_q_norm", vec![128]),
            ("attn_k_norm", vec![128]),
            ("attn_norm", vec![2560]),
            ("ffn_norm", vec![2560]),
            ("ffn_gate", vec![9728, 2560]),
            ("ffn_up", vec![9728, 2560]),
            ("ffn_down", vec![2560, 9728]),
        ] {
            text.push((format!("blk.{i}.{name}.weight"), shape));
        }
    }
    gguf(&dir.join("qwen3.gguf"), "qwen3", text);
    let mut header = serde_json::json!({});
    let mut offset = 0u64;
    let mut pair = |name: &str, shape: &[u64]| {
        for (suffix, dims) in [("weight", shape), ("bias", &shape[..1])] {
            let end = offset + 2 * dims.iter().product::<u64>();
            header[format!("{name}.{suffix}")] =
                serde_json::json!({"dtype":"F16","shape":dims,"data_offsets":[offset,end]});
            offset = end;
        }
    };
    pair("post_quant_conv", &[32, 32, 1, 1]);
    pair("decoder.conv_in", &[32, 32, 3, 3]);
    pair("decoder.conv_out", &[3, 64, 3, 3]);
    pair("decoder.norm_out", &[64]);
    pair("decoder.mid.attn_1.norm", &[32]);
    for key in ["q", "k", "v", "proj_out"] {
        pair(&format!("decoder.mid.attn_1.{key}"), &[32, 32, 1, 1]);
    }
    let mut blocks = vec![
        "decoder.mid.block_1".to_owned(),
        "decoder.mid.block_2".to_owned(),
    ];
    for i in 0..4 {
        if i > 0 {
            pair(&format!("decoder.up.{i}.upsample.conv"), &[32, 32, 3, 3]);
        }
        for j in 0..3 {
            blocks.push(format!("decoder.up.{i}.block.{j}"));
        }
    }
    for block in blocks {
        let out = if block == "decoder.up.0.block.2" {
            64
        } else {
            32
        };
        let mut input = 32;
        for n in 1..=2 {
            pair(&format!("{block}.norm{n}"), &[input]);
            pair(&format!("{block}.conv{n}"), &[out, input, 3, 3]);
            input = out;
        }
    }
    pair("decoder.up.0.block.2.nin_shortcut", &[64, 32, 1, 1]);
    let write_vae = |header: &str| {
        let mut vae = fs::File::create(dir.join("vae.safetensors")).unwrap();
        vae.write_all(&(header.len() as u64).to_le_bytes()).unwrap();
        vae.write_all(header.as_bytes()).unwrap();
        vae.set_len(8 + header.len() as u64 + offset).unwrap();
    };
    let header = header.to_string();
    write_vae(&header.replace("nin_shortcut", "unused"));
    let incomplete = run(false);
    assert!(!incomplete.status.success());
    assert!(String::from_utf8_lossy(&incomplete.stdout).contains("Needs additional files"));
    assert!(!config.exists());
    write_vae(&header);
    let dry = run(true);
    assert!(
        String::from_utf8_lossy(&dry.stdout).contains("would register flux2-klein"),
        "{dry:?}"
    );
    assert!(!config.exists());
    let add = run(false);
    assert!(add.status.success(), "{add:?}");
    assert!(String::from_utf8_lossy(&add.stdout).contains("Ready to add"));
    assert!(!config.exists());
    let saved = fs::read_to_string(&catalog).unwrap();
    assert!(saved.contains("turbo_mode = true"));
    assert!(saved.contains("flux2-klein") && saved.contains("manifest.json"));
    assert!(!run(false).status.success());
    assert_eq!(saved, fs::read_to_string(&catalog).unwrap());
    let removed = Command::new(env!("CARGO_BIN_EXE_oxe"))
        .env("XDG_CONFIG_HOME", &config)
        .args(["models", "rm", "flux2-klein", "--config"])
        .arg(&catalog)
        .output()
        .unwrap();
    assert!(removed.status.success(), "{removed:?}");
    let manifest = dir.join("alternate/images/flux2-klein/manifest.json");
    let generated = fs::read(&manifest).unwrap();
    fs::write(&manifest, b"unrelated file").unwrap();
    assert!(!run(false).status.success());
    assert_eq!(fs::read(&manifest).unwrap(), b"unrelated file");
    fs::write(&manifest, generated).unwrap();
    let again = run(false);
    assert!(again.status.success(), "{again:?}");
    assert_eq!(saved, fs::read_to_string(&catalog).unwrap());
    let add_manifest = Command::new(env!("CARGO_BIN_EXE_oxe"))
        .env("XDG_CONFIG_HOME", &config)
        .args([
            "models", "add", "--kind", "image", "--id", "another", "--config",
        ])
        .arg(&catalog)
        .arg(&manifest)
        .output()
        .unwrap();
    assert!(add_manifest.status.success(), "{add_manifest:?}");
    assert!(fs::read_to_string(&catalog)
        .unwrap()
        .contains("[models.another]"));
}
