//! Local HTTP only. Never override the production preset digests, even on a mirror.
#[path = "../src/download.rs"]
mod download;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::process::{Command, Stdio};
use std::{fs, path::PathBuf, thread};

struct Home(PathBuf);
impl Home {
    fn new() -> Self {
        let path = std::env::temp_dir().join(format!(
            "oxe-pull-{}-{:?}",
            std::process::id(),
            thread::current().id()
        ));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn cli(&self) -> Command {
        let mut c = Command::new(env!("CARGO_BIN_EXE_oxe"));
        c.env_clear()
            .env("HOME", &self.0)
            .env("OXE_MODELS_DIR", self.0.join("models"));
        c
    }
}
impl Drop for Home {
    fn drop(&mut self) {
        fs::remove_dir_all(&self.0).unwrap();
    }
}

fn mock(
    count: usize,
    handler: impl Fn(usize, String, Vec<u8>, TcpStream) + Send + 'static,
) -> (String, thread::JoinHandle<()>) {
    mock_on(TcpListener::bind("127.0.0.1:0").unwrap(), count, handler)
}

fn mock_on(
    listener: TcpListener,
    count: usize,
    handler: impl Fn(usize, String, Vec<u8>, TcpStream) + Send + 'static,
) -> (String, thread::JoinHandle<()>) {
    let base = format!("http://{}", listener.local_addr().unwrap());
    let task = thread::spawn(move || {
        for i in 0..count {
            let (mut socket, _) = listener.accept().unwrap();
            let mut input = BufReader::new(&mut socket);
            let mut head = String::new();
            while !head.ends_with("\r\n\r\n") {
                assert!(input.read_line(&mut head).unwrap() > 0)
            }
            let len = head
                .to_lowercase()
                .lines()
                .find_map(|l| l.strip_prefix("content-length: ")?.parse().ok())
                .unwrap_or(0);
            let mut body = vec![0; len];
            input.read_exact(&mut body).unwrap();
            handler(i, head, body, socket);
        }
    });
    (base, task)
}
fn reply(mut s: TcpStream, body: &[u8]) {
    write!(
        s,
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    )
    .unwrap();
    s.write_all(body).unwrap();
}
fn sha(data: &[u8]) -> String {
    format!("{:x}", Sha256::digest(data))
}

#[test]
fn dry_run_lists_pinned_urls_without_writes() {
    let home = Home::new();
    for args in [vec!["pull", "--list"], vec!["pull", "qwen4", "--dry-run"]] {
        let out = home.cli().args(&args).output().unwrap();
        assert!(out.status.success());
        let plan = String::from_utf8(out.stdout).unwrap();
        assert!(
            plan.contains("00002-of-00002.gguf")
                && plan.contains("00001-of-00002.gguf")
                && plan.contains("built-in blk.40 MTP + SAM")
                && plan.contains("~32 GiB")
                && !plan.contains("DFlash2-BF16.gguf")
                && plan.contains("30 GiB")
        );
        if args.contains(&"qwen4") {
            assert_eq!(plan.matches("https://").count(), 2);
            assert!(!plan.contains("DFlash"));
        } else {
            assert!(plan.contains("DSpark.gguf"));
            assert!(plan.contains("Dflash2-Q4_K_M.gguf"));
        }
        assert_eq!(fs::read_dir(&home.0).unwrap().count(), 0);
    }
}

#[test]
fn hf_resumes_all_shards_retries_corruption_then_registers_first() {
    let home = Home::new();
    let dir = home.0.join("models/acme--test");
    fs::create_dir_all(&dir).unwrap();
    model::testkit::mini_model(&home.0.join("mini"));
    let data = fs::read(home.0.join("mini")).unwrap();
    let first = "m-Q4_K_M-00001-of-00002.gguf";
    let second = "m-Q4_K_M-00002-of-00002.gguf";
    fs::write(dir.join(format!("{first}.part")), &data[..17]).unwrap();
    let (base, task) = mock(4, move |i, h, _, mut s| match i {
        0 => {
            assert!(h.starts_with("GET /api/models/acme/test/tree/main"));
            reply(s,json!([{"path":"other-Q6_K.gguf"},{"path":second,"size":4,"lfs":{"oid":sha(b"good")}},{"path":first,"size":data.len(),"lfs":{"oid":sha(&data)}}]).to_string().as_bytes());
        }
        1 => {
            assert!(h.contains(first) && h.to_lowercase().contains("range: bytes=17-"));
            write!(s,"HTTP/1.1 206 Partial Content\r\nContent-Length: {}\r\nContent-Range: bytes 17-{}/{}\r\nConnection: close\r\n\r\n",data.len()-17,data.len()-1,data.len()).unwrap();
            s.write_all(&data[17..]).unwrap();
        }
        _ => {
            assert!(h.contains(second));
            reply(s, if i == 2 { b"bad!" } else { b"good" })
        }
    });
    let out = home
        .cli()
        .args(["pull", "hf:acme/test", "--base-url", &base])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    task.join().unwrap();
    let cfg = fs::read_to_string(home.0.join(".config/oxe/models.toml")).unwrap();
    let progress = String::from_utf8(out.stderr).unwrap();
    for expected in [
        format!("File 1/2 · {first}"),
        format!("File 2/2 · {second}"),
        "17 / ".into(),
        "4 / 4 bytes".into(),
        format!("Verifying SHA-256 {second}"),
        "Registering acme--test".into(),
    ] {
        assert!(progress.contains(&expected), "{progress}");
    }
    assert!(cfg.contains("[models.acme--test]") && cfg.contains(first));
    assert_eq!(fs::read(dir.join(second)).unwrap(), b"good");
    assert!(!dir.join(format!("{first}.part")).exists());
}

#[test]
fn paired_download_recovers_truncation_and_keeps_draft_separate() {
    let home = Home::new();
    let (base, task) = mock(4, |i, h, _, mut s| match i {
        0 => write!(
            s,
            "HTTP/1.1 200 OK\r\nContent-Length: 6\r\nConnection: close\r\n\r\nabc"
        )
        .unwrap(),
        1 => {
            assert!(h.to_lowercase().contains("range: bytes=3-"));
            reply(s, b"abcdef"); // mirror ignored Range
        }
        2 => reply(s, b"second"),
        _ => reply(s, b"draft"),
    });
    let files = ["abcdef", "second", "draft"]
        .iter()
        .map(|name| download::Weight {
            url: format!("{base}/{name}.gguf"),
            size: None,
            sha: Some(sha(name.as_bytes())),
        })
        .collect::<Vec<_>>();
    let agent = ureq::Agent::config_builder().proxy(None).build().into();
    let (target, draft) = download::fetch_set(&agent, &home.0, &files, true).unwrap();
    task.join().unwrap();
    assert_eq!(fs::read(target).unwrap(), b"abcdef");
    assert_eq!(fs::read(draft.unwrap()).unwrap(), b"draft");
    assert_eq!(fs::read(home.0.join("second.gguf")).unwrap(), b"second");
}

#[test]
fn run_reuses_default_server_with_empty_local_catalog() {
    let home = Home::new();
    // Make installation fail before any network access if run tries to pull.
    fs::write(home.0.join("models"), b"").unwrap();
    let listener = match TcpListener::bind("127.0.0.1:8090") {
        Ok(listener) => listener,
        Err(e) if e.kind() == std::io::ErrorKind::AddrInUse => {
            eprintln!("Skipping default endpoint test because port 8090 is already occupied");
            return;
        }
        Err(e) => panic!("cannot bind default endpoint: {e}"),
    };
    let (_, task) = mock_on(listener, 1, |_, head, body, socket| {
        assert!(head.starts_with("POST /v1/chat/completions "));
        let req: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(req["model"], "qwen4");
        reply(socket, b"data: [DONE]\n\n");
    });
    let out = home.cli().args(["run", "qwen4", "hello"]).output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    task.join().unwrap();
    assert!(!home.0.join(".config/oxe/models.toml").exists());
}

#[test]
fn run_streams_and_repl_clears_history() {
    let home = Home::new();
    let (base, task) = mock(4, |i, h, b, s| {
        assert!(h.starts_with("POST /v1/chat/completions "));
        let req: Value = serde_json::from_slice(&b).unwrap();
        assert_eq!(req["model"], "demo");
        assert_eq!(req["stream"], true);
        assert_eq!(
            req["messages"].as_array().unwrap().len(),
            if i == 2 { 3 } else { 1 }
        );
        reply(s,b": queued\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\n\ndata: {\"choices\":[{\"delta\":{\"content\":\"!\"}}],\"timings\":{\"prompt_per_second\":120,\"predicted_per_second\":17}}\n\ndata: [DONE]\n\n");
    });
    let out = home
        .cli()
        .args(["run", "demo", "hello", "--endpoint", &base])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"Hi!\n");
    let mut child = home
        .cli()
        .args(["run", "demo", "--endpoint", &base])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"/model\none\n/stats\ntwo\n/clear\nthree\n/exit\n")
        .unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert!(String::from_utf8_lossy(&out.stderr).contains("120.0 tok/s  decode 17.0 tok/s"));
    assert_eq!(out.stdout, b"Hi!\nHi!\nHi!\n");
    task.join().unwrap();
}

#[test]
fn incomplete_shards_and_wrong_mirror_data_never_register() {
    let home = Home::new();
    let (base, task) = mock(1, |_, _, _, s| {
        reply(s, br#"[{"path":"nested/demo-Q4_K_S-00002-of-00002.gguf"}]"#)
    });
    let out = home
        .cli()
        .args(["pull", "hf:a/b:Q4_K_S", "--base-url", &base])
        .output()
        .unwrap();
    task.join().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("incomplete shard set"));
    let (base, task) = mock(3, |_, _, _, s| reply(s, b"wrong"));
    let out = home
        .cli()
        .args(["pull", "nanbeige", "--base-url", &base, "--dir"])
        .arg(&home.0)
        .output()
        .unwrap();
    task.join().unwrap();
    assert!(!out.status.success());
    assert!(!home.0.join(".config/oxe/models.toml").exists());
    assert!(!home.0.join("models").exists());
    assert!(home
        .0
        .join("nanbeige/Nanbeige4.3-3B-Q6_K.gguf.part")
        .exists());
    assert!(!home.0.join("nanbeige/Nanbeige4.3-3B-Q6_K.gguf").exists());
}

#[test]
fn stream_errors_and_early_eof_fail_the_command() {
    let home = Home::new();
    let (base, task) = mock(2, |i, _, _, s| {
        if i == 0 {
            reply(
                s,
                b"event: error\ndata: {\"error\":{\"message\":\"failed\"}}\n\n",
            )
        } else {
            reply(s, b": prefill\n\n")
        }
    });
    for expected in ["failed", "before [DONE]"] {
        let out = home
            .cli()
            .args(["run", "demo", "hello", "--endpoint", &base])
            .output()
            .unwrap();
        assert!(!out.status.success());
        assert!(String::from_utf8_lossy(&out.stderr).contains(expected));
    }
    task.join().unwrap();
}

#[test]
fn hf_checkpoint_plans_and_registers_exact_files() {
    for split in [false, true] {
        let home = Home::new();
        let source = home.0.join("source");
        model::testkit::mlx_fixture(&source, "qwen2", 4, split);
        fs::write(source.join("tokenizer_config.json"), "{}").unwrap();
        let files: std::collections::HashMap<_, _> = fs::read_dir(&source)
            .unwrap()
            .map(|item| {
                let path = item.unwrap().path();
                (
                    path.file_name().unwrap().to_str().unwrap().to_string(),
                    fs::read(path).unwrap(),
                )
            })
            .collect();
        let mut siblings: Vec<_> = files.iter().map(|(name,data)| {
            json!({"rfilename":name,"size":data.len(),"lfs":{"sha256":sha(data)}})
        }).collect();
        siblings.push(json!({"rfilename":"unrelated.safetensors","size":3}));
        let rev = "a".repeat(40);
        let manifest = json!({"sha":rev,"siblings":siblings}).to_string();
        let spec = if split {
            "hf:acme/test:mlx"
        } else {
            "hf:acme/test"
        };
        let expected = files.clone();
        let (base, task) = mock(4 + files.len(), move |_, head, _, s| {
            let path = head.split_whitespace().nth(1).unwrap();
            match path {
                "/api/models/acme/test/tree/main?recursive=true" => {
                    reply(s, br#"[{"path":"model.safetensors"}]"#)
                }
                "/api/models/acme/test?blobs=true" => reply(s, manifest.as_bytes()),
                _ => {
                    let name = path
                        .strip_prefix(&format!("/acme/test/resolve/{rev}/"))
                        .unwrap();
                    reply(s, &files[name])
                }
            }
        });
        for dry in [true, false] {
            let mut cmd = home.cli();
            cmd.args(["pull", spec, "--base-url", &base]);
            if dry {
                cmd.arg("--dry-run");
            }
            let out = cmd.output().unwrap();
            assert!(
                out.status.success(),
                "{}",
                String::from_utf8_lossy(&out.stderr)
            );
            let dir = home.0.join("models/acme--test");
            if dry {
                assert!(!dir.exists());
                let plan = String::from_utf8(out.stdout).unwrap();
                for (name, data) in &expected {
                    assert!(plan.contains(&format!("{name} ({} bytes)", data.len())));
                }
                assert!(!plan.contains("unrelated"));
            } else {
                assert_eq!(fs::read_dir(&dir).unwrap().count(), expected.len());
                for (name, data) in &expected {
                    assert_eq!(&fs::read(dir.join(name)).unwrap(), data);
                }
                let cfg = fs::read_to_string(home.0.join(".config/oxe/models.toml")).unwrap();
                assert!(cfg.contains(spec) && cfg.contains("acme--test\""), "{cfg}");
            }
        }
        task.join().unwrap();
    }
}

#[test]
fn mixed_repo_prefers_gguf_and_explicit_mlx_rejects_incomplete_index() {
    let home = Home::new();
    let (base, task) = mock(3, |i, head, _, s| match i {
        0 => reply(
            s,
            br#"[{"path":"model.safetensors.index.json"},{"path":"m-Q4_K_M.gguf","size":99}]"#,
        ),
        1 => {
            assert!(head.contains("/api/models/a/b?blobs=true"));
            reply(
                s,
                json!({"sha":"b".repeat(40),"siblings":[
                    {"rfilename":"config.json"},{"rfilename":"tokenizer.json"},
                    {"rfilename":"model.safetensors.index.json"},
                    {"rfilename":"unrelated.safetensors"}
                ]})
                .to_string()
                .as_bytes(),
            );
        }
        _ => reply(s, br#"{"weight_map":{"norm":"missing.safetensors"}}"#),
    });
    let dry = |id: &str| {
        home.cli()
            .args(["pull", id, "--dry-run", "--base-url", &base])
            .output()
            .unwrap()
    };
    let out = dry("hf:a/b");
    assert!(out.status.success());
    assert!(String::from_utf8_lossy(&out.stdout).contains("m-Q4_K_M.gguf (99 bytes)"));
    let out = dry("hf:a/b:mlx");
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("missing shard missing.safetensors"));
    assert!(!home.0.join("models").exists());
    task.join().unwrap();
}

#[test]
fn klein_is_an_explicit_offline_plan() {
    let home = Home::new();
    for spec in ["--list", "flux", "flux-klein", "flux2-klein"] {
        let out = home
            .cli()
            .args(["pull", spec, "--dry-run"])
            .output()
            .unwrap();
        assert!(out.status.success());
        let plan = String::from_utf8(out.stdout).unwrap();
        for name in [
            "flux-2-klein-4b-Q8_0.gguf",
            "Qwen3-4B-Q8_0.gguf",
            "flux2-vae.safetensors",
        ] {
            assert!(plan.contains(name));
        }
    }
    assert!(!home.0.join("models").exists());
    let auto = home
        .cli()
        .args(["pull", "auto", "--dry-run"])
        .output()
        .unwrap();
    assert!(!String::from_utf8_lossy(&auto.stdout).contains("klein"));
}

#[test]
fn klein_rejects_a_corrupt_cached_transformer_before_registration() {
    let home = Home::new();
    let config = home.0.join("custom.toml");
    let model = home.0.join("models/flux2-klein");
    fs::create_dir_all(&model).unwrap();
    let target = model.join("flux-2-klein-4b-Q8_0.gguf");
    fs::write(&target, b"invalid cached transformer").unwrap();
    let out = home
        .cli()
        .args(["pull", "flux", "--config"])
        .arg(&config)
        .output()
        .unwrap();
    assert!(!out.status.success());
    let error = String::from_utf8(out.stderr).unwrap();
    assert!(error.contains("File 1/3 · flux-2-klein-4b-Q8_0.gguf"));
    assert!(error.contains("size or SHA-256 mismatch"));
    assert!(!config.exists());
    assert!(!home.0.join("images").exists());
}

#[path = "support/fitq.rs"]
mod fitq;

#[test]
fn fitq_native_sniffing_and_pair_identity() {
    use oxe_control::checkpoint::{inspect, MANIFEST};
    let home = Home::new();
    let path = home.0.join("model.fitq");
    fs::write(&path, fitq::v1()).unwrap();
    let mut target = inspect(&path).unwrap().unwrap();
    assert_eq!(target.format, "fitq1");
    assert_eq!(
        inspect(&home.0).unwrap().unwrap().disk_bytes,
        fitq::v1().len() as u64
    );
    fs::write(&path, b"FITQ\x02").unwrap();
    assert!(inspect(&path).is_err());
    let (manifest, data) = fitq::v2("dflash2");
    fs::write(home.0.join(MANIFEST), manifest).unwrap();
    assert!(inspect(&home.0).is_err());
    fs::write(home.0.join("core.safetensors"), data).unwrap();
    let draft = inspect(&home.0).unwrap().unwrap();
    assert_eq!(draft.format, "fitq2");
    assert_eq!(draft.a8_block_size, Some(128));
    assert_eq!(draft.architecture, "qwen4_moe");
    assert!(target.matches_draft(&draft));
    target.config_sha256 = Some("f".repeat(64));
    assert!(!target.matches_draft(&draft));
}

#[test]
fn fitq_pull_pins_manifest_and_checks_non_lfs_shard() {
    for corrupt in [false, true] {
        let home = Home::new();
        let (manifest, mut data) = fitq::v2("dflash2");
        if corrupt {
            data[1024] ^= 1;
        }
        let files = std::collections::BTreeMap::from([
            ("fitq_manifest.json", manifest),
            ("config.json", b"{}".to_vec()),
            ("tokenizer.json", b"{}".to_vec()),
            ("core.safetensors", data),
        ]);
        let siblings: Vec<_> = files
            .iter()
            .map(|(k, v)| json!({"rfilename":k,"size":v.len()}))
            .collect();
        let rev = "b".repeat(40);
        let repo = json!({"sha":rev,"siblings":siblings}).to_string();
        let (base, task) = mock(if corrupt { 9 } else { 7 }, move |_, head, _, s| match head
            .split_whitespace()
            .nth(1)
            .unwrap()
        {
            "/api/models/org/fitq/tree/main?recursive=true" => {
                reply(s, br#"[{"path":"fitq_manifest.json"}]"#)
            }
            "/api/models/org/fitq?blobs=true" => reply(s, repo.as_bytes()),
            path => reply(
                s,
                &files[path
                    .strip_prefix(&format!("/org/fitq/resolve/{rev}/"))
                    .unwrap()],
            ),
        });
        let out = home
            .cli()
            .args(["pull", "hf:org/fitq", "--base-url", &base])
            .output()
            .unwrap();
        let err = String::from_utf8_lossy(&out.stderr);
        assert_eq!(out.status.success(), !corrupt, "{err}");
        assert_eq!(
            home.0.join("models/org--fitq/core.safetensors").exists(),
            !corrupt
        );
        if corrupt {
            assert!(err.contains("mismatch"), "{err}");
        }
        task.join().unwrap();
    }
}

// These tiny containers exercise format handling, with no parked sessions.
const FIXTURE_ADMISSION: &[&str] = &[
    "admission",
    "--ctx",
    "4096",
    "--session-ram-bytes",
    "0",
    "--margin-bytes",
    "67108864",
    "--model",
];

#[test]
fn fitq1_pull_checks_lfs_before_registration() {
    let home = Home::new();
    let data = fitq::v1();
    let rev = "a".repeat(40);
    let repo = json!({"sha":rev,"siblings":[{"rfilename":"model.fitq","size":data.len(),"lfs":{"sha256":sha(&data)}}]}).to_string();
    let (base, task) = mock(3, move |i, head, _, s| {
        if i == 0 {
            assert!(head.contains("/api/models/org/v1?blobs=true"));
            reply(s, repo.as_bytes());
        } else {
            assert!(head.contains(&format!("/org/v1/resolve/{rev}/model.fitq")));
            if i == 1 {
                // A same-size response with the wrong digest must be retried.
                reply(s, &vec![0; data.len()]);
            } else {
                reply(s, &data);
            }
        }
    });
    let out = home
        .cli()
        .args(["pull", "hf:org/v1:fitq1", "--base-url", &base])
        .output()
        .unwrap();
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("SHA-256 mismatch"), "{err}");
    task.join().unwrap();
    let path = home.0.join("models/org--v1/model.fitq");
    assert_eq!(fs::read(&path).unwrap(), fitq::v1());
    let config = home.0.join(".config/oxe/models.toml");
    if out.status.success() {
        let cfg = fs::read_to_string(config).unwrap();
        assert!(cfg.contains("model.fitq"));
        assert!(!cfg.contains(".gguf"));
    } else {
        // Pull always registers with the full production budget. On a busy
        // runner verify the downloaded target under the fixture budget.
        assert!(err.contains("FITQ resident requires"), "{err}");
        assert!(!config.exists());
        let check = home
            .cli()
            .args(FIXTURE_ADMISSION)
            .arg(path)
            .output()
            .unwrap();
        assert!(
            check.status.success(),
            "{}",
            String::from_utf8_lossy(&check.stderr)
        );
    }
}

#[test]
fn fitq2_uses_native_mtp_unless_disabled_and_ignores_external_draft() {
    let home = Home::new();
    let target = home.0.join("target");
    for (name, kind, group) in [
        ("target", "target", "mtp"),
        ("companion", "dflash2", "core"),
    ] {
        let dir = home.0.join(name);
        fs::create_dir(&dir).unwrap();
        let (manifest, shard) = fitq::grouped(kind, group);
        fs::write(dir.join("fitq_manifest.json"), manifest).unwrap();
        fs::write(dir.join("core.safetensors"), shard).unwrap();
    }
    for disabled in [false, true] {
        let mut cmd = home.cli();
        cmd.args(FIXTURE_ADMISSION).arg(&target);
        if disabled {
            cmd.args(["--spec-type", "none"]);
        }
        let output = cmd.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let report: Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(
            report["model"]["active_bytes"],
            if disabled { 0 } else { 16384 }
        );
        assert_eq!(report["model"]["draft_bytes"], 0);
        assert_eq!(report["speculative"], !disabled);
        let args = report["arguments"].as_array().unwrap();
        assert!(args.windows(2).any(|a| a
            == [
                json!("--spec-type"),
                json!(if disabled { "none" } else { "mtp" })
            ]));
        assert!(args
            .windows(2)
            .any(|a| a == [json!("--oxe-kv-quant"), json!("q4_0")]));
    }
}

#[test]
fn fitq2_explicit_companion_is_paired_and_budgeted() {
    let home = Home::new();
    let target = home.0.join("target");
    fs::create_dir(&target).unwrap();
    let (manifest, shard) = fitq::grouped("target", "core");
    fs::write(target.join("fitq_manifest.json"), manifest).unwrap();
    fs::write(target.join("core.safetensors"), shard).unwrap();
    let draft = home.0.join("draft");
    let hash = format!("{:x}", Sha256::digest(b"{}"));
    ::fitq::pack::draft_fixture(&draft, 128, false, &hash).unwrap();
    let result = home
        .cli()
        .args(FIXTURE_ADMISSION)
        .arg(&target)
        .arg("--draft-model")
        .arg(&draft)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let report: Value = serde_json::from_slice(&result.stdout).unwrap();
    assert_eq!(report["speculative"], true);
    assert!(report["model"]["draft_bytes"].as_u64().unwrap() > 0);
    let args = report["arguments"].as_array().unwrap();
    assert!(args
        .windows(2)
        .any(|a| a == [json!("--draft-model"), json!(draft.canonicalize().unwrap())]));
    assert!(args
        .windows(2)
        .any(|a| a == [json!("--spec-type"), json!("draft-dflash2")]));
    let wrong = home.0.join("wrong");
    ::fitq::pack::draft_fixture(&wrong, 128, false, &"b".repeat(64)).unwrap();
    let result = home
        .cli()
        .args(FIXTURE_ADMISSION)
        .arg(&target)
        .arg("--draft-model")
        .arg(&wrong)
        .output()
        .unwrap();
    assert!(!result.status.success());
}

#[test]
fn fitq_published_model_identity_and_tables_are_not_resident() {
    let home = Home::new();
    let (manifest, shard) = fitq::grouped("target", "tables");
    let mut doc: Value = serde_json::from_slice(&manifest).unwrap();
    let meta = &mut doc["meta"];
    let arch = meta
        .as_object_mut()
        .unwrap()
        .remove("architecture")
        .unwrap();
    let hash = meta
        .as_object_mut()
        .unwrap()
        .remove("config_sha256")
        .unwrap();
    meta["model"] = json!({"model_type":arch,"config_sha256":hash});
    meta["signature"] = json!("0".repeat(64));
    doc.sort_all_objects();
    doc["meta"]["signature"] = json!(sha(doc.to_string().as_bytes()));
    fs::write(home.0.join("fitq_manifest.json"), doc.to_string()).unwrap();
    fs::write(home.0.join("core.safetensors"), shard).unwrap();
    let out = home
        .cli()
        .args(FIXTURE_ADMISSION)
        .arg(&home.0)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(report["model"]["architecture"], "qwen4_moe");
    assert_eq!(report["model"]["config_sha256"], hash);
    assert_eq!(report["model"]["ple_disk_bytes"], 16384);
    assert_eq!(report["model"]["active_bytes"], 0);
    assert_eq!(report["speculative"], false);
    assert!(report["arguments"]
        .as_array()
        .unwrap()
        .contains(&json!("q4_0")));
}
