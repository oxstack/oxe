//! `oxe serve` end-to-end tests. The engine child is a Python fake: no weights, no inference,
//! no real oxe-server and no host cgroup dependency (`OXE_SERVE_FAKE_MEMORY=1`).
use serde_json::{json, Value};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::os::unix::fs::PermissionsExt;
#[cfg(target_os = "linux")]
use std::os::unix::process::ExitStatusExt;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use nix::sys::signal::{kill, Signal};
use nix::unistd::Pid;

const OXE: &str = env!("CARGO_BIN_EXE_oxe");

#[test]
fn owned_child_requires_supervisor_release() {
    let result = Command::new(OXE)
        .args([oxe_supervisor::platform::CHILD_GATE, OXE, "--version"])
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert_eq!(result.stdout, [0x6b]);
    assert!(!result.status.success());
}

const FAKE: &str = r#"#!/usr/bin/env python3
import json, os, signal, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

args = sys.argv[1:]
port = 0
alias = "model"
for i, a in enumerate(args):
    if a == "--port" and i + 1 < len(args):
        port = int(args[i + 1])
    if a == "--alias" and i + 1 < len(args):
        alias = args[i + 1]
if alias == "broken":
    sys.exit("Qwen4 needs --features flash")
run = os.environ.get("FAKE_RUN_DIR", ".")
open(os.path.join(run, alias + ".pid"), "w").write(str(os.getpid()))
with open(os.path.join(run, alias + ".latin"), "w") as f:
    json.dump([os.environ.get("OXE_QWEN4_LATIN_VOCAB_ONLY"), os.environ.get("OXE_NEMO_LATIN_VOCAB_ONLY")], f)
with open(os.path.join(run, alias + ".args"), "w") as f:
    with open(os.path.join(run, alias + ".qwen"), "w") as q:
        json.dump([os.environ.get("OXE_QWEN4_ONLINE_DISTILL"),os.environ.get("OXE_QWEN4_ONLINE_DISTILL_SAVE")],q)
    json.dump([args, os.environ.get("OXE_FAIR_QUANTUM_MS"), os.environ.get("OXE_NEMO_ONLINE_DISTILL"), os.environ.get("OXE_NEMO_ONLINE_DISTILL_SAVE")], f)
mode = "endless" if "endless" in alias else ("slow" if "slow" in alias else "stream")

def mark(suffix):
    open(os.path.join(run, alias + suffix), "w").write("1")

def terminate(signum, frame):
    mark(".term")
    sys.exit(0)

signal.signal(signal.SIGTERM, terminate)

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a):
        pass
    def reply(self, code, body):
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True
    def do_GET(self):
        if self.path == "/health":
            self.reply(200, b'{"status":"ok","active_backend":"fixture-backend","hexagon_v73":{"hmx_w4a8":true,"dsa":false,"vtcm_draft":true}}')
        elif self.path in ("/status","/slots","/metrics"):
            key = open(os.environ["OXE_API_KEY_FILE"]).read().strip()
            if self.headers.get("Authorization") != "Bearer " + key:
                return self.reply(401, b'{}')
            self.reply(200, {"/status": b'{"shadow_strict":{"enabled":true},"elastic_memory":{"mode":"on"}}',"/slots": b'[{"id":0}]',"/metrics":b'oxe_requests_total 1\n'}[self.path])
        elif self.path.startswith("/_control/v1/decisions?") and alias == "routes":
            key = open(os.environ["OXE_API_KEY_FILE"]).read().strip()
            if self.headers.get("Authorization") != "Bearer " + key:
                return self.reply(401, b'{}')
            self.reply(200, json.dumps({"decisions":[
                {"seq":2,"kind":"text","mode":"fast","backend":"cpu","receipt":{"reused":5,"extra":"private"},"explanation":"private"},
                {"seq":1,"kind":"image","mode":"strict","plan_key":"a"*64,"stages":[{"stage":"dit","backend":"gpu","warm":False,"prompt":"private"}]}
            ]}).encode())
        elif self.path == "/props" and alias == "zvision":
            self.reply(200, b'{"modalities":{"vision":true}}')
        elif self.path == "/props":
            self.reply(200, json.dumps({"build_info": "oxe-test"}).encode())
        else:
            self.reply(404, b'{}')
    def chunk(self, data):
        if not data:
            return
        self.wfile.write(("%x\r\n" % len(data)).encode() + data + b"\r\n")
        self.wfile.flush()
    def do_POST(self):
        key = open(os.environ["OXE_API_KEY_FILE"]).read().strip()
        if key == "local-only" or self.headers.get_all("Authorization") != ["Bearer " + key]:
            return self.reply(401, b'{}')
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n)
        if alias == "zvision" and self.path == "/v1/chat/completions":
            caption = {"aspect_ratio":"1:1","high_level_description":"sky",
                       "compositional_deconstruction":{"background":"blue","elements":[]}}
            return self.reply(200, json.dumps({"choices":[{"message":{"content":json.dumps(caption)}}]}).encode())
        if alias == "writer" and self.path == "/v1/chat/completions":
            assert not os.path.exists(os.path.join(run, "art.pid"))
            assert json.loads(body)["seed"] == 31
            with open(os.path.join(run, "writer.calls"),"a") as calls:
                calls.write("1")
            mark(".completed")
            return self.reply(200, b'{"choices":[{"message":{"content":"invalid"}}]}')
        if self.headers.get("X-Oxe-Image-Report"):
            assert os.path.exists(os.path.join(run, "writer.completed"))
            assert json.loads(body)["magic_prompt"] == "off"
            assert json.loads(body)["seed"] == 17
            return self.reply(200, self.headers["X-Oxe-Image-Report"].encode())
        with open(os.path.join(run, alias + ".log"), "ab") as f:
            f.write(self.path.encode() + b"\n" + body + b"\n")
        with open(os.path.join(run, alias + ".headers"), "a") as f:
            f.write(json.dumps({
                "x-oxe-mode": self.headers.get("X-Oxe-Mode"),
                "x-oxe-session": self.headers.get("X-Oxe-Session"),
            }) + "\n")
        if self.path.startswith("/v1/messages"):
            req = json.loads(body)
            if self.headers.get("x-api-key"):
                return self.reply(400, b'{}')
            if self.path == "/v1/messages/count_tokens":
                return self.reply(200, b'{"input_tokens":12}')
            if "max_tokens" not in req:
                return self.reply(400, b'{"type":"error","error":{"type":"invalid_request_error","message":"missing max_tokens"}}')
            if not req.get("stream"):
                return self.reply(200, json.dumps({"type":"message","model":alias,"content":req["messages"][-1]["content"]}).encode())
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            for event in ("message_start", "content_block_start", "content_block_delta", "content_block_stop", "message_delta", "message_stop"):
                self.chunk(("event: " + event + "\ndata: " + json.dumps({"type":event}) + "\n\n").encode())
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            return
        if self.path == "/v1/images/generations":
            return self.reply(200, body)
        if self.path == "/v1/responses":
            req = json.loads(body)
            return self.reply(200, json.dumps({
                "id": "resp_fake",
                "object": "response",
                "status": "completed",
                "model": req.get("model", alias),
                "output": [],
            }).encode())
        if self.path not in ("/v1/chat/completions", "/v1/completions"):
            return self.reply(404, b'{}')
        req = json.loads(body)
        if req.get("stream") is False:
            text = "" if alias == "empty" else "Hello from " + alias + "."
            return self.reply(200, json.dumps({
                "choices": [{"message": {"content": text}}],
                "timings": {"prompt_per_second": 123.5, "predicted_per_second": 34.25}
            }).encode())
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Transfer-Encoding", "chunked")
        self.end_headers()
        try:
            if alias == "held":
                tag = req["messages"][0]["content"]
                self.chunk(b": held\n\n")
                mark("." + tag)
                while not os.path.exists(os.path.join(run, "release." + tag)):
                    time.sleep(0.01)
            if mode == "endless":
                while True:
                    self.chunk(b": queued wait_s=1\n\n")
                    time.sleep(0.1)
            if mode == "slow":
                time.sleep(1.0)
            self.chunk(b": prefill 3/3 0s\n\n")
            if "error" in alias:
                self.chunk(b'event: error\ndata: {"error":{"message":"synthetic stream failure","type":"server_error","code":500}}\n\n')
                self.chunk(b": after error\n\n")
                self.wfile.write(b"0\r\n\r\n")
                self.wfile.flush()
                self.close_connection = True
                return
            text = "hello from " + alias
            first = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": alias,
                     "choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}
            self.chunk(("data: " + json.dumps(first, separators=(",", ":")) + "\n\n").encode())
            fin = {"id": "chatcmpl-fake", "object": "chat.completion.chunk", "model": alias,
                   "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                   "usage": {"prompt_tokens": 3, "completion_tokens": 3, "total_tokens": 6}}
            self.chunk(("data: " + json.dumps(fin, separators=(",", ":")) + "\n\n").encode())
            self.chunk(b"data: [DONE]\n\n")
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()
            self.close_connection = True
        except (BrokenPipeError, ConnectionResetError):
            mark(".cancel")

ThreadingHTTPServer.allow_reuse_address = True
ThreadingHTTPServer(("127.0.0.1", port), Handler).serve_forever()
"#;

struct Fixture {
    root: PathBuf,
    config: PathBuf,
    run: PathBuf,
    listen: u16,
}

impl Fixture {
    fn new(models: &[(&str, &str)]) -> Fixture {
        let root = std::env::temp_dir().canonicalize().unwrap().join(format!(
            "oxe-serve-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .subsec_nanos()
        ));
        let run = root.join("run");
        std::fs::create_dir_all(&run).unwrap();
        let fake = root.join("fake-engine.py");
        std::fs::write(&fake, FAKE).unwrap();
        std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
        let weights = root.join("synthetic.gguf");
        std::fs::write(&weights, b"synthetic weights placeholder; never opened").unwrap();
        let listen = free_port();
        let mut text = format!(
            "binary = \"{}\"\nlisten = \"127.0.0.1:{listen}\"\nidle_unload_seconds = 600\nstartup_timeout_seconds = 30\nmax_waiters = 8\n\n[environment]\nPATH = \"/usr/bin:/bin\"\nFAKE_RUN_DIR = \"{}\"\n",
            fake.display(),
            run.display()
        );
        for (id, extra) in models {
            text.push_str(&format!(
                "\n[models.{id}]\nmodel = \"{}\"\narguments = [\"--engine\", \"stub\"{}]\ncontext_window = 4096\nmax_output = 64\n\n[models.{id}.allocation_budget]\nkv_bytes_per_position = 1\nscratch_bytes = 0\nmtp_state_bytes = 0\nmargin_bytes = 1048576\n",
                weights.display(),
                extra
            ));
        }
        let config = root.join("models.toml");
        std::fs::write(&config, text).unwrap();
        Fixture {
            root,
            config,
            run,
            listen,
        }
    }

    fn command(&self) -> Command {
        self.router_command("serve")
    }

    fn router_command(&self, command: &str) -> Command {
        let mut cmd = Command::new(OXE);
        cmd.env_clear()
            .env("HOME", &self.root)
            .env("PATH", "/usr/bin:/bin")
            .env("OXE_SERVE_FAKE_MEMORY", "1")
            .args([command, "--config"])
            .arg(&self.config);
        cmd
    }

    fn start(&self) -> Serve {
        self.start_command(self.command())
    }

    fn start_command(&self, mut cmd: Command) -> Serve {
        // Keep the guard live even if a startup assertion fails.
        let mut serve = Serve {
            child: cmd
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        };
        let deadline = Instant::now() + Duration::from_secs(15);
        while Instant::now() < deadline {
            if let Ok(mut response) = agent()
                .get(format!("http://127.0.0.1:{}/health", self.listen))
                .header("Authorization", "Bearer local-only")
                .call()
            {
                let text = response.body_mut().read_to_string().unwrap_or_default();
                if text.contains("\"status\":\"ok\"") {
                    return serve;
                }
            }
            if serve.child.try_wait().unwrap().is_some() {
                let mut stderr = String::new();
                if let Some(mut pipe) = serve.child.stderr.take() {
                    let _ = pipe.read_to_string(&mut stderr);
                }
                panic!("oxe serve exited during startup: {stderr}");
            }
            std::thread::sleep(Duration::from_millis(25));
        }
        panic!("oxe serve did not become healthy");
    }

    fn pid(&self, id: &str) -> Option<u32> {
        std::fs::read_to_string(self.run.join(format!("{id}.pid")))
            .ok()
            .and_then(|text| text.trim().parse().ok())
    }

    fn marker(&self, id: &str, suffix: &str) -> PathBuf {
        self.run.join(format!("{id}{suffix}"))
    }
}

impl Drop for Fixture {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.root);
    }
}

struct Serve {
    child: Child,
}

impl Serve {
    /// The graceful signal every stop path uses: `oxe serve` must stop the engine and exit 0.
    fn terminate(&mut self) {
        let _ = kill(Pid::from_raw(self.child.id() as i32), Signal::SIGTERM);
    }

    /// SIGKILL: no handler, no destructor, no shutdown path — only the parent-death tie.
    #[cfg(target_os = "linux")]
    fn kill_now(&mut self) {
        kill(Pid::from_raw(self.child.id() as i32), Signal::SIGKILL).unwrap();
    }

    fn wait_exit(&mut self, timeout: Duration) -> Option<ExitStatus> {
        let deadline = Instant::now() + timeout;
        loop {
            match self.child.try_wait().unwrap() {
                Some(status) => return Some(status),
                None if Instant::now() >= deadline => return None,
                None => std::thread::sleep(Duration::from_millis(20)),
            }
        }
    }
}

impl Drop for Serve {
    fn drop(&mut self) {
        // SIGTERM, bounded wait, then SIGKILL: never leave an `oxe serve` behind.
        self.terminate();
        if self.wait_exit(Duration::from_secs(10)).is_none() {
            let _ = self.child.kill();
            let _ = self.child.wait();
        }
    }
}

fn reaped(pid: u32) -> bool {
    #[cfg(target_os = "linux")]
    {
        !Path::new(&format!("/proc/{pid}")).exists()
    }
    #[cfg(target_os = "macos")]
    {
        exited(pid)
    }
}

/// True once `pid` is gone or a zombie: a killed child keeps a `/proc` entry until it is reaped.
#[cfg(target_os = "macos")]
fn exited(pid: u32) -> bool {
    nix::sys::signal::kill(nix::unistd::Pid::from_raw(pid as i32), None)
        == Err(nix::errno::Errno::ESRCH)
}
#[cfg(target_os = "linux")]
fn exited(pid: u32) -> bool {
    match std::fs::read_to_string(format!("/proc/{pid}/stat")) {
        Err(_) => true,
        Ok(stat) => stat
            .rsplit_once(')')
            .map(|(_, rest)| rest.trim_start().starts_with('Z'))
            .unwrap_or(false),
    }
}

fn wait_exit_of(pid: u32, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if exited(pid) {
            return true;
        }
        std::thread::sleep(Duration::from_millis(20));
    }
    exited(pid)
}

fn agent() -> ureq::Agent {
    ureq::Agent::config_builder()
        .proxy(None)
        .max_redirects(0)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(20)))
        .build()
        .new_agent()
}

fn free_port() -> u16 {
    // The router and child are separate processes. Keep fixture listeners out of
    // the usual ephemeral range used by children between reservation and bind.
    use std::sync::atomic::{AtomicU32, Ordering};
    static NEXT: AtomicU32 = AtomicU32::new(0);
    for _ in 0..12000 {
        let offset = std::process::id()
            .wrapping_mul(97)
            .wrapping_add(NEXT.fetch_add(1, Ordering::Relaxed));
        let port = 18000 + (offset % 12000) as u16;
        if TcpListener::bind(("127.0.0.1", port)).is_ok() {
            return port;
        }
    }
    panic!("no free fixture port")
}

fn chat(listen: u16, model: &str) -> (u16, String) {
    chat_message(listen, model, "hi")
}

fn chat_message(listen: u16, model: &str, message: &str) -> (u16, String) {
    let body =
        json!({"model": model, "messages": [{"role": "user", "content": message}], "stream": true});
    let mut response = agent()
        .post(format!("http://127.0.0.1:{listen}/v1/chat/completions"))
        .header("Authorization", "Bearer local-only")
        .header("Content-Type", "application/json")
        .send(body.to_string())
        .unwrap();
    let status = response.status().as_u16();
    let text = response.body_mut().read_to_string().unwrap();
    (status, text)
}

fn wait_for(path: &Path, timeout: Duration) -> bool {
    let deadline = Instant::now() + timeout;
    while Instant::now() < deadline {
        if path.exists() {
            return true;
        }
        std::thread::sleep(Duration::from_millis(25));
    }
    false
}

#[test]
fn default_catalogue_is_only_migrated_after_bind() {
    let mut f = Fixture::new(&[("tiny", "")]);
    let text = std::fs::read_to_string(&f.config)
        .unwrap()
        .replace("[models.tiny]", "[models.tiny]\nmode='fast'");
    f.config = f.root.join(".config/oxe/models.toml");
    std::fs::create_dir_all(f.config.parent().unwrap()).unwrap();
    std::fs::write(&f.config, &text).unwrap();
    let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
    let output = f
        .command()
        .arg("--listen")
        .arg(occupied.local_addr().unwrap().to_string())
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert_eq!(std::fs::read_to_string(&f.config).unwrap(), text);
    let _serve = f.start();
    assert!(std::fs::read_to_string(&f.config)
        .unwrap()
        .contains("strict"));
}

#[test]
fn allow_empty_without_config() {
    let f = Fixture::new(&[]);
    std::fs::remove_file(&f.config).unwrap();
    let mut cmd = f.command();
    cmd.args([
        "--allow-empty",
        "--listen",
        &format!("127.0.0.1:{}", f.listen),
    ]);
    let _serve = f.start_command(cmd);
    for (path, key, expected) in [
        ("_control/v1/status", "state", json!("Empty")),
        ("v1/models", "data", json!([])),
    ] {
        let mut response = agent()
            .get(format!("http://127.0.0.1:{}/{path}", f.listen))
            .call()
            .unwrap();
        assert_eq!(response.status(), 200);
        let body: Value =
            serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(body[key], expected);
    }
}

#[test]
fn unload_stops_idle_child_and_allows_another_request() {
    let fixture = Fixture::new(&[("held", "")]);
    let _serve = fixture.start();
    let port = fixture.listen;
    let base = format!("http://127.0.0.1:{port}");
    let unload_url = format!("{base}/_control/v1/unload");
    let unload = || agent().post(&unload_url).send_empty().unwrap();
    let read_json = |mut reply: ureq::http::Response<ureq::Body>| -> Value {
        assert_eq!(reply.status(), 200);
        serde_json::from_str(&reply.body_mut().read_to_string().unwrap()).unwrap()
    };

    for (host, extra) in [
        ("example.org".to_owned(), ""),
        (
            format!("127.0.0.1:{port}"),
            "Origin: https://example.org\r\n",
        ),
    ] {
        assert!(
            headers_only(port, "POST", "/_control/v1/unload", &host, extra)
                .starts_with("HTTP/1.1 403")
        );
    }
    for _ in 0..2 {
        let result = read_json(unload());
        assert!(result["unloaded"].is_null());
        assert_eq!(result["status"]["state"], "Empty");
    }

    let turn = std::thread::spawn(move || chat_message(port, "held", "first"));
    assert!(wait_for(
        &fixture.marker("held", ".first"),
        Duration::from_secs(5)
    ));
    let pid = fixture.pid("held").unwrap();
    let mut conflict = unload();
    assert_eq!(conflict.status(), 409);
    assert_eq!(
        conflict.body_mut().read_to_string().unwrap(),
        "engine busy, wait for active requests to finish before unloading"
    );
    assert!(!exited(pid));

    std::fs::write(fixture.marker("release.", "first"), "").unwrap();
    let (code, text) = turn.join().unwrap();
    assert_eq!(code, 200);
    assert!(text.contains("data: [DONE]"));

    let mut events = agent()
        .get(format!("{base}/_control/v1/events"))
        .call()
        .unwrap();
    use std::io::{BufRead, BufReader};
    let mut reader = BufReader::new(events.body_mut().as_reader());
    let mut frame = String::new();
    let mut next_event = || {
        frame.clear();
        let mut line = String::new();
        while reader.read_line(&mut line).unwrap() != 0 && !line.trim().is_empty() {
            frame.push_str(&line);
            line.clear();
        }
        assert!(!frame.is_empty(), "control stream closed");
        frame.clone()
    };
    let snapshot = next_event();
    assert!(snapshot.starts_with("event: snapshot\n"));
    assert!(snapshot.contains(r#""state":"Ready""#));

    let cli = Command::new(OXE)
        .args(["unload", "--endpoint", &base, "--json"])
        .output()
        .unwrap();
    assert!(
        cli.status.success(),
        "{}",
        String::from_utf8_lossy(&cli.stderr)
    );
    let result: Value = serde_json::from_slice(&cli.stdout).unwrap();
    assert_eq!(result["unloaded"], "held");
    assert_eq!(result["status"]["state"], "Empty");
    assert!(result["status"]["model"].is_null());
    assert!(reaped(pid));
    assert!(fixture.marker("held", ".term").exists());
    loop {
        let frame = next_event();
        if frame.starts_with("event: status\n") && frame.contains(r#""state":"Empty""#) {
            break;
        }
    }
    assert_eq!(chat_message(port, "held", "first").0, 200);
    assert_ne!(fixture.pid("held"), Some(pid));
}

#[test]
fn reload_empty_catalog_in_place() {
    let f = Fixture::new(&[("tiny", "")]);
    let config = std::fs::read_to_string(&f.config).unwrap();
    std::fs::write(&f.config, config.split("[models.tiny]").next().unwrap()).unwrap();
    let mut cmd = f.command();
    cmd.arg("--allow-empty");
    let _serve = f.start_command(cmd);
    let base = format!("http://127.0.0.1:{}", f.listen);
    let reload = || {
        agent()
            .post(format!("{base}/_control/v1/reload"))
            .send_empty()
            .unwrap()
    };
    std::fs::write(&f.config, &config).unwrap();
    for (host, extra) in [
        ("example.org".to_owned(), ""),
        (
            format!("127.0.0.1:{}", f.listen),
            "Origin: https://example.org\r\n",
        ),
    ] {
        assert!(
            headers_only(f.listen, "POST", "/_control/v1/reload", &host, extra)
                .starts_with("HTTP/1.1 403")
        );
    }
    let mut reply = reload();
    assert_eq!(reply.status(), 200);
    let summary: Value = serde_json::from_str(&reply.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(summary["installed"][0]["id"], "tiny");
    std::fs::write(&f.config, "[").unwrap();
    assert_eq!(reload().status(), 400);
    for (path, key) in [("v1/models", "data"), ("_control/v1/models", "installed")] {
        let mut response = agent().get(format!("{base}/{path}")).call().unwrap();
        let body: Value =
            serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(body[key][0]["id"], "tiny");
    }
    assert_eq!(chat(f.listen, "tiny").0, 200);
    let pid = f.pid("tiny").unwrap();
    std::fs::write(&f.config, &config).unwrap();
    assert_eq!(reload().status(), 200);
    assert_eq!(chat(f.listen, "tiny").0, 200);
    assert_eq!(f.pid("tiny"), Some(pid));
    std::fs::write(&f.config, "").unwrap();
    assert_eq!(reload().status(), 200);
    assert!(wait_exit_of(pid, Duration::from_secs(5)));
}

#[test]
fn health_and_models_list_every_configured_model() {
    let fixture = Fixture::new(&[("tiny", ""), ("other", "")]);
    let _serve = fixture.start();
    let mut models = agent()
        .get(format!("http://127.0.0.1:{}/v1/models", fixture.listen))
        .call()
        .unwrap();
    let value: Value = serde_json::from_str(&models.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(value["object"], "list");
    let rows = value["data"].as_array().unwrap();
    let ids: Vec<_> = rows.iter().map(|row| row["id"].as_str().unwrap()).collect();
    assert_eq!(ids, ["other", "other:fast", "tiny", "tiny:fast"]);
    assert_eq!(read_local(fixture.listen, "/v1/models/tiny:fast"), rows[3]);
    for row in rows {
        // `context_length` is the OpenRouter-style spelling clients like ox and Claude Code read;
        // without it they assume a 1M window. `context_window` and `max_output` stay as well.
        assert_eq!(row["context_length"], 4096, "{row}");
        assert_eq!(row["context_window"], 4096, "{row}");
        assert_eq!(row["max_output"], 64, "{row}");
    }
    assert!(value.get("models").is_none());
}

#[test]
fn router_discovery_before_and_after_chat() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let _serve = fixture.start();
    let get = |path: &str| {
        let mut response = agent()
            .get(format!("http://127.0.0.1:{}{}", fixture.listen, path))
            .call()
            .unwrap();
        assert_eq!(response.status(), 200);
        serde_json::from_str::<Value>(&response.body_mut().read_to_string().unwrap()).unwrap()
    };
    let props = get("/props");
    assert_eq!(props["active_requests"], 0);
    assert_eq!(props["oxe_hints"]["protocol_version"], 1);
    assert_eq!(props["oxe_hints"]["prefill_only"], true);
    assert_eq!(props["oxe_hints"]["snapshot_keep"], server::cache::MAX_SNAP);
    assert!(get("/_local/status")["active_model"].is_null());
    assert_eq!(chat(fixture.listen, "tiny").0, 200);
    let status = get("/_local/status");
    assert_eq!(status["active_model"], "tiny");
    assert_eq!(get("/status")["shadow_strict"]["enabled"], true);
    assert_eq!(get("/v1/status")["elastic_memory"]["mode"], "on");
    assert_eq!(get("/slots")[0]["id"], 0);
    assert_eq!(
        agent()
            .get(format!("http://127.0.0.1:{}/metrics", fixture.listen))
            .call()
            .unwrap()
            .body_mut()
            .read_to_string()
            .unwrap(),
        "oxe_requests_total 1\n"
    );
    assert!(status["model_limits"].get("tiny:fast").is_some());
    assert!(status["model_limits"].get("tiny:turbo").is_none());
    assert_eq!(
        status["model_limits"]["tiny"]["capabilities"]["snapshot_hint"],
        props["oxe_hints"]["snapshot_keep"]
    );
    let secret = "private-turn".repeat(1024);
    assert_eq!(chat_message(fixture.listen, "tiny", &secret).0, 200);
    let warm = get("/_local/status");
    assert_eq!(warm["prefix"]["blocks"].as_array().unwrap().len(), 3);
    assert_eq!(warm["prefix"]["epoch"], warm["cache_epoch"]);
    assert!(!warm.to_string().contains("private-turn"));
    assert_eq!(chat(fixture.listen, "tiny").0, 200);
    assert!(get("/_local/status")["prefix"].is_null());
}

#[test]
fn routing_by_model_streams_comments_and_switches_the_child() {
    let fixture = Fixture::new(&[("tiny", ""), ("other", "")]);
    let _serve = fixture.start();
    let (status, body) = chat(fixture.listen, "tiny");
    assert_eq!(status, 200, "{body}");
    assert!(body.contains(": prefill 3/3 0s"), "comment dropped: {body}");
    assert!(
        body.contains("\"content\":\"hello from tiny\""),
        "text missing: {body}"
    );
    assert!(body.contains("data: [DONE]"), "{body}");
    let first = fixture.pid("tiny").expect("first child pid");
    let (status, body) = chat(fixture.listen, "other");
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("hello from other"), "{body}");
    assert!(
        reaped(first),
        "the old child must be stopped before the new one is admitted"
    );
}

#[test]
fn unknown_model_is_an_openai_style_404() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let _serve = fixture.start();
    let mut response = agent()
        .post(format!(
            "http://127.0.0.1:{}/v1/chat/completions",
            fixture.listen
        ))
        .header("Content-Type", "application/json")
        .send(json!({"model": "nope", "messages": []}).to_string())
        .unwrap();
    assert_eq!(response.status().as_u16(), 404);
    let value: Value =
        serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(value["error"]["code"], "model_not_found");
    assert_eq!(value["error"]["type"], "invalid_request_error");
    assert!(value["error"]["message"].as_str().unwrap().contains("nope"));
}

#[test]
fn stream_error_events_pass_through_unchanged() {
    let fixture = Fixture::new(&[("tiny-error", "")]);
    let _serve = fixture.start();
    let (status, body) = chat(fixture.listen, "tiny-error");
    assert_eq!(status, 200);
    assert!(body.contains("event: error\n"), "{body}");
    assert!(body.contains("synthetic stream failure"), "{body}");
    assert!(body.contains(": after error"), "{body}");
    assert!(!body.contains("data: [DONE]"), "{body}");
}

#[test]
fn idle_unload_stops_the_child_and_health_keeps_answering() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let _serve = fixture.start();
    let (status, _) = chat(fixture.listen, "tiny");
    assert_eq!(status, 200);
    let pid = fixture.pid("tiny").expect("child pid");
    // idle_unload_seconds is 600 in this fixture; use the shipped default check instead: the
    // short-idle case runs below with its own config.
    assert!(!reaped(pid));
    let mut health = agent()
        .get(format!("http://127.0.0.1:{}/health", fixture.listen))
        .call()
        .unwrap();
    assert!(health
        .body_mut()
        .read_to_string()
        .unwrap()
        .contains("\"status\":\"ok\""));
}

#[test]
fn idle_unload_after_the_configured_seconds() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let mut text = std::fs::read_to_string(&fixture.config).unwrap();
    text = text.replace("idle_unload_seconds = 600", "idle_unload_seconds = 1");
    std::fs::write(&fixture.config, text).unwrap();
    let _serve = fixture.start();
    assert_eq!(chat(fixture.listen, "tiny").0, 200);
    let pid = fixture.pid("tiny").expect("child pid");
    let deadline = Instant::now() + Duration::from_secs(8);
    while Instant::now() < deadline && !reaped(pid) {
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(reaped(pid), "idle unload did not stop the child");
    let mut health = agent()
        .get(format!("http://127.0.0.1:{}/health", fixture.listen))
        .call()
        .unwrap();
    assert!(health
        .body_mut()
        .read_to_string()
        .unwrap()
        .contains("\"status\":\"ok\""));
}

#[test]
fn startup_stderr_reaches_503_and_log() {
    let fixture = Fixture::new(&[("broken", "")]);
    let mut serve = fixture.start();
    let (code, body) = chat(fixture.listen, "broken");
    assert_eq!(code, 503);
    assert!(body.contains("Qwen4 needs --features flash"), "{body}");
    let mut stderr = serve.child.stderr.take().unwrap();
    drop(serve);
    let mut log = String::new();
    stderr.read_to_string(&mut log).unwrap();
    assert!(log.contains("Qwen4 needs --features flash"), "{log}");
}

#[test]
fn a_full_queue_answers_503_with_retry_after() {
    let fixture = Fixture::new(&[("slow", "")]);
    let mut text = std::fs::read_to_string(&fixture.config).unwrap();
    text = text
        .replace("max_waiters = 8", "max_waiters = 0")
        .replace("[models.slow]", "[models.slow]\nmax_concurrent = 1");
    std::fs::write(&fixture.config, text).unwrap();
    let _serve = fixture.start();
    let listen = fixture.listen;
    let first = std::thread::spawn(move || chat(listen, "slow"));
    // Let the first request take the only lease (the child sleeps 1 s before replying).
    std::thread::sleep(Duration::from_millis(300));
    let mut status = agent()
        .get(format!("http://127.0.0.1:{listen}/_local/status"))
        .call()
        .unwrap();
    let body: Value = serde_json::from_str(&status.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(body["active_requests"], 1);
    let mut response = agent()
        .post(format!(
            "http://127.0.0.1:{}/v1/chat/completions",
            fixture.listen
        ))
        .header("Content-Type", "application/json")
        .send(json!({"model": "slow", "messages": []}).to_string())
        .unwrap();
    assert_eq!(response.status().as_u16(), 503);
    assert_eq!(
        response
            .headers()
            .get("retry-after")
            .map(|v| v.to_str().unwrap()),
        Some("1")
    );
    let value: Value =
        serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(value["error"]["code"], "queue_full");
    assert_eq!(first.join().unwrap().0, 200);
}

#[test]
fn client_disconnect_cancels_the_upstream_request() {
    let fixture = Fixture::new(&[("endless", "")]);
    let _serve = fixture.start();
    let mut stream = TcpStream::connect(("127.0.0.1", fixture.listen)).unwrap();
    let body = br#"{"model":"endless","messages":[],"stream":true}"#;
    let head = format!(
        "POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        fixture.listen, body.len()
    );
    stream.write_all(head.as_bytes()).unwrap();
    stream.write_all(body).unwrap();
    let mut buf = [0u8; 1024];
    let n = stream.read(&mut buf).unwrap();
    assert!(n > 0, "no response bytes before the disconnect");
    drop(stream);
    assert!(
        wait_for(
            &fixture.marker("endless", ".cancel"),
            Duration::from_secs(5)
        ),
        "the fake child never saw the upstream cancellation"
    );
}

#[test]
fn non_loopback_requires_opt_in_and_nonempty_keys() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let file = fixture.root.join("keys");
    std::fs::write(&file, "local-only").unwrap();
    let remote = || {
        let mut cmd = fixture.command();
        cmd.args(["--listen", "0.0.0.0:0"]);
        cmd
    };
    let refused = |cmd: &mut Command, reason: &str| {
        let output = cmd.output().unwrap();
        assert_eq!(output.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains(reason), "{stderr}");
    };
    refused(remote().arg("--api-key-file").arg(&file), "--allow-remote");
    refused(remote().arg("--allow-remote"), "--api-key-file");
    std::fs::write(&file, "  \n\t").unwrap();
    refused(
        remote().arg("--allow-remote").env("OXE_API_KEY_FILE", file),
        "holds no key",
    );
}

fn headers_only(port: u16, method: &str, path: &str, host: &str, extra: &str) -> String {
    let mut stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(3)))
        .unwrap();
    // Withhold the promised body. Polling it would send 100 Continue or time out.
    let body = if method == "POST" {
        "Expect: 100-continue\r\nContent-Length: 100\r\n"
    } else {
        ""
    };
    write!(
        stream,
        "{method} {path} HTTP/1.1\r\nHost: {host}\r\n{extra}{body}Connection: close\r\n\r\n"
    )
    .unwrap();
    let mut reply = String::new();
    stream.read_to_string(&mut reply).unwrap();
    reply
}

#[test]
fn authentication_precedes_body_and_child_launch() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let file = fixture.root.join("keys");
    std::fs::write(&file, "first-key\r\n  local-only  \n").unwrap();
    let mut cmd = fixture.command();
    cmd.env("OXE_API_KEY_FILE", fixture.root.join("missing"))
        .arg("--api-key-file")
        .arg(file);
    let _serve = fixture.start_command(cmd);
    let port = fixture.listen;
    let host = format!("localhost:{port}");
    for (method, path) in [
        ("POST", "/v1/images/generations"),
        ("POST", "/v1/images/edits"),
        ("POST", "/v1/chat/completions"),
        ("POST", "/v1/completions"),
        ("GET", "/props"),
        ("GET", "/_local/status"),
        ("GET", "/v1/models"),
        ("GET", "/models"),
        ("GET", "/health"),
    ] {
        for auth in ["", "Authorization: Bearer wrong\r\n"] {
            let reply = headers_only(port, method, path, &host, auth);
            assert!(reply.starts_with("HTTP/1.1 401 "), "{path}: {reply}");
            let error: Value =
                serde_json::from_str(reply.split_once("\r\n\r\n").unwrap().1).unwrap();
            assert_eq!(error["error"]["code"], "invalid_api_key");
        }
    }
    assert!(!fixture.marker("tiny", ".pid").exists());
    assert!(headers_only(
        port,
        "GET",
        "/models",
        &host,
        "Authorization: bEaReR first-key\r\n"
    )
    .starts_with("HTTP/1.1 200 "));
    assert_eq!(chat(port, "tiny").0, 200);
}

#[test]
fn keyed_loopback_clients_use_shared_endpoint_and_bearer() {
    let f = Fixture::new(&[("tiny", "")]);
    let key = f.root.join("keys");
    std::fs::write(&key, "local-only\n").unwrap();
    let mut serve = f.command();
    serve.env("OXE_API_KEY_FILE", &key);
    let _serve = f.start_command(serve);
    let endpoint = format!("http://127.0.0.1:{}", f.listen);
    let settings = f.root.join(".config/oxe");
    std::fs::create_dir_all(&settings).unwrap();
    std::fs::write(
        settings.join("arcade.json"),
        json!({"endpoint":endpoint}).to_string(),
    )
    .unwrap();
    let cli = |args: &[&str]| {
        let out = Command::new(OXE)
            .env_clear()
            .env("HOME", &f.root)
            .env("OXE_API_KEY_FILE", &key)
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{args:?}: {out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    assert!(cli(&["status", "--json"]).contains("parked_workers"));
    assert!(cli(&["decisions", "--json"]).contains("decisions"));
    assert!(cli(&["use", "--list"]).contains("tiny"));
    std::fs::copy(&f.config, settings.join("models.toml")).unwrap();
    let doctor: Value = serde_json::from_str(&cli(&["doctor", "--json"])).unwrap();
    assert_eq!(doctor["health"], true);
    assert_eq!(doctor["models"][0]["id"], "tiny");
    cli(&["setup", "codex", "--apply", "--model", "tiny"]);
    let bin = f.root.join(".local/bin");
    std::fs::create_dir_all(&bin).unwrap();
    std::os::unix::fs::symlink(OXE, bin.join("oxe")).unwrap();
    cli(&["setup", "codex", "--check", "--live"]);
}

#[test]
fn keyless_loopback_checks_host_and_bound_port() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let _serve = fixture.start();
    let port = fixture.listen;
    for host in [
        format!("foreign.example:{port}"),
        "localhost:1".into(),
        format!("localhost:{port}\r\nHost: localhost:{port}"),
    ] {
        assert!(
            headers_only(port, "POST", "/v1/images/generations", &host, "")
                .starts_with("HTTP/1.1 403 ")
        );
    }
    assert!(
        headers_only(port, "GET", "/models", &format!("[::1]:{port}"), "")
            .starts_with("HTTP/1.1 200 ")
    );
}

#[test]
fn local_only_bearer_is_accepted_without_a_key() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let _serve = fixture.start();
    let (status, body) = chat(fixture.listen, "tiny");
    assert_eq!(status, 200, "{body}");
}

/// Regression: a plain `kill` (SIGTERM) must stop the engine through the supervisor's own stop
/// path and exit 0, not leave a ~20 GB engine behind with no owner.
#[test]
fn sigterm_stops_the_engine_child_and_exits_clean() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let mut serve = fixture.start();
    assert_eq!(chat(fixture.listen, "tiny").0, 200);
    let engine = fixture.pid("tiny").expect("the fake engine wrote its pid");
    assert!(!exited(engine), "the fake child must be running first");
    serve.terminate();
    let status = serve
        .wait_exit(Duration::from_secs(10))
        .expect("oxe serve must exit on SIGTERM");
    assert_eq!(
        status.code(),
        Some(0),
        "SIGTERM is a clean shutdown, not a failure: {status:?}"
    );
    assert!(
        wait_exit_of(engine, Duration::from_secs(5)),
        "the engine child outlived the SIGTERM shutdown"
    );
}

/// Regression: if `oxe serve` dies abruptly (SIGKILL: no handler, no destructor), the engine child
/// must die with it through PR_SET_PDEATHSIG instead of running on forever.
#[test]
#[cfg(target_os = "linux")]
fn sigkilled_serve_takes_the_engine_child_with_it() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let mut serve = fixture.start();
    assert_eq!(chat(fixture.listen, "tiny").0, 200);
    let engine = fixture.pid("tiny").expect("the fake engine wrote its pid");
    assert!(!exited(engine), "the fake child must be running first");
    serve.kill_now();
    let status = serve
        .wait_exit(Duration::from_secs(10))
        .expect("the killed oxe serve must be reaped");
    assert_eq!(status.signal(), Some(Signal::SIGKILL as i32));
    assert!(
        wait_exit_of(engine, Duration::from_secs(5)),
        "the engine child outlived a SIGKILLed oxe serve"
    );
}

#[test]
fn turbo_alias_routes_to_same_child_with_zero_restart_and_forwards_oxe_headers() {
    let fixture = Fixture::new(&[("tiny", "")]);
    let catalog = std::fs::read_to_string(&fixture.config).unwrap();
    std::fs::write(
        &fixture.config,
        catalog.replace(
            "[models.tiny]",
            "[models.tiny]\nfast_mode = true\nturbo_mode = true",
        ),
    )
    .unwrap();
    let _serve = fixture.start();

    let mut models = agent()
        .get(format!("http://127.0.0.1:{}/v1/models", fixture.listen))
        .call()
        .unwrap();
    let list: Value = serde_json::from_str(&models.body_mut().read_to_string().unwrap()).unwrap();
    let ids: Vec<_> = list["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect();
    assert_eq!(ids, ["tiny", "tiny:fast", "tiny:turbo"]);

    // 1. Base model with X-Oxe-Session header.
    let mut r1 = agent()
        .post(format!(
            "http://127.0.0.1:{}/v1/chat/completions",
            fixture.listen
        ))
        .header("Content-Type", "application/json")
        .header("X-Oxe-Session", "sess-1")
        .send(json!({"model": "tiny", "messages": [], "stream": true}).to_string())
        .unwrap();
    assert_eq!(r1.status().as_u16(), 200);
    let _ = r1.body_mut().read_to_string().unwrap();
    let pid_base = fixture.pid("tiny").expect("base child pid");

    // 2. `:turbo` alias must hit the same child PID with zero restart and inject X-Oxe-Mode: turbo.
    let mut r2 = agent()
        .post(format!(
            "http://127.0.0.1:{}/v1/chat/completions",
            fixture.listen
        ))
        .header("Content-Type", "application/json")
        .header("X-Oxe-Session", "sess-2")
        .send(json!({"model": "tiny:turbo", "messages": [], "stream": true}).to_string())
        .unwrap();
    assert_eq!(r2.status().as_u16(), 200);
    let _ = r2.body_mut().read_to_string().unwrap();
    assert_eq!(
        fixture.pid("tiny"),
        Some(pid_base),
        ":turbo must reuse the resident base child without restarting"
    );

    let header_log = std::fs::read_to_string(fixture.marker("tiny", ".headers")).unwrap();
    let lines: Vec<Value> = header_log
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    assert_eq!(lines.len(), 2);
    assert_eq!(lines[0]["x-oxe-session"], "sess-1");
    assert_eq!(lines[0]["x-oxe-mode"], Value::Null);
    assert_eq!(lines[1]["x-oxe-session"], "sess-2");
    assert_eq!(lines[1]["x-oxe-mode"], "turbo");
}

#[test]
fn shared_streams_fill_slots_then_drain_before_switch() {
    let fixture = Fixture::new(&[("held", ""), ("other", "")]);
    let config = std::fs::read_to_string(&fixture.config)
        .unwrap()
        .replace("[models.other]", "[models.other]\nmax_concurrent = 1")
        .replace("idle_unload_seconds = 600", "idle_unload_seconds = 1");
    std::fs::write(&fixture.config, config).unwrap();
    let _serve = fixture.start();
    let port = fixture.listen;
    let send = |tag: &'static str| std::thread::spawn(move || chat_message(port, "held", tag));
    let started = |tag: &str| {
        assert!(
            wait_for(&fixture.marker("held.", tag), Duration::from_secs(5)),
            "worker never received {tag}"
        )
    };
    let release = |tag: &str| std::fs::write(fixture.marker("release.", tag), "").unwrap();
    let counts = |active: u64, queued: u64| {
        for path in ["/props", "/_local/status"] {
            let deadline = Instant::now() + Duration::from_secs(4);
            loop {
                let mut response = agent()
                    .get(format!("http://127.0.0.1:{port}{path}"))
                    .call()
                    .unwrap();
                let v: Value =
                    serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap();
                if v["active_requests"] == active && v["queued_requests"] == queued {
                    assert_eq!(v["max_concurrent"], 2);
                    assert_eq!(v["model_limits"]["other"]["max_concurrent"], 1);
                    break;
                }
                assert!(
                    Instant::now() < deadline,
                    "{path} expected {active} active, {queued} queued: {v}"
                );
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    };
    let first = send("first");
    started("first");
    let pid = fixture.pid("held").unwrap();
    let second = send("second");
    started("second");
    counts(2, 0);
    let third = send("third");
    counts(2, 1);
    assert!(!fixture.marker("held.", "third").exists());
    release("first");
    assert!(first.join().unwrap().1.contains("[DONE]"));
    started("third");
    counts(2, 0);
    let switch = std::thread::spawn(move || chat(port, "other"));
    counts(2, 1);
    release("second");
    assert!(second.join().unwrap().1.contains("[DONE]"));
    counts(1, 1);
    // A later reader cannot pass a queued switch, even with one free slot.
    let last = send("last");
    counts(1, 2);
    assert!(!exited(pid));
    assert!(fixture.pid("other").is_none());
    release("third");
    assert!(third.join().unwrap().1.contains("[DONE]"));
    assert!(switch.join().unwrap().1.contains("hello from other"));
    assert!(reaped(pid));
    started("last");
    let restarted = fixture.pid("held").unwrap();
    // Keep a single shared reader past the idle deadline, then let it go.
    assert!(!wait_exit_of(restarted, Duration::from_millis(2200)));
    release("last");
    assert!(last.join().unwrap().1.contains("[DONE]"));
    assert!(wait_exit_of(restarted, Duration::from_secs(8)));
}

fn check(f: &Fixture, args: &[&str]) -> std::process::Output {
    f.router_command("start")
        .arg("--check")
        .args(args)
        .output()
        .unwrap()
}

#[test]
fn start_check_uses_running_router_and_selected_model() {
    let f = Fixture::new(&[("alpha", ""), ("beta", "")]);
    let _serve = f.start_command(f.router_command("start"));
    for (id, args) in [("alpha", vec![]), ("beta", vec!["--model", "beta"])] {
        let out = check(&f, &args);
        assert!(out.status.success(), "{out:?}");
        let text = String::from_utf8(out.stdout).unwrap();
        for expected in [
            format!("Model  {id} (Exact)"),
            format!("Other routes  {id}:fast (Fast)"),
            format!("Hello from {id}."),
            "123.50 tok/s".into(),
            "34.25 tok/s".into(),
        ] {
            assert!(text.contains(&expected), "{text}");
        }
        let log = std::fs::read_to_string(f.marker(id, ".log")).unwrap();
        let body: Value = serde_json::from_str(log.lines().nth(1).unwrap()).unwrap();
        assert_eq!(body["model"], id);
        assert_eq!(body["temperature"], 0);
        assert_eq!(body["max_tokens"], 32);
        assert_eq!(body["stream"], false);
        assert!(!exited(f.pid(id).unwrap()));
    }
}

#[test]
fn start_check_reaps_temporary_worker_on_success_and_failure() {
    for id in ["tiny", "empty"] {
        let f = Fixture::new(&[(id, "")]);
        let out = check(
            &f,
            if id == "tiny" {
                &[]
            } else {
                &["--listen", "127.0.0.1:0"]
            },
        );
        assert_eq!(out.status.success(), id == "tiny", "{out:?}");
        assert!(reaped(f.pid(id).unwrap()));
    }
}

#[test]
fn start_check_explains_empty_catalog() {
    let f = Fixture::new(&[]);
    let out = check(&f, &[]);
    assert!(!out.status.success());
    let text = String::from_utf8(out.stderr).unwrap();
    assert!(
        text.contains("install.sh --with-model auto") && text.contains("oxe models add"),
        "{text}"
    );
}

#[test]
fn run_starts_streams_and_reaps_a_temporary_engine() {
    let f = Fixture::new(&[("demo", "")]);
    let out = Command::new(OXE)
        .env_clear()
        .env("HOME", &f.root)
        .env("PATH", "/usr/bin:/bin")
        .env("OXE_SERVE_FAKE_MEMORY", "1")
        .args([
            "run",
            "demo",
            "Hello",
            "--endpoint",
            "127.0.0.1:0",
            "--config",
        ])
        .arg(&f.config)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(out.stdout, b"hello from demo\n");
    assert!(reaped(f.pid("demo").unwrap()));
}

#[test]
fn run_interrupt_during_stream_reaps_the_temporary_engine() {
    let f = Fixture::new(&[("endless", "")]);
    let mut run = Serve {
        child: Command::new(OXE)
            .env_clear()
            .env("HOME", &f.root)
            .env("PATH", "/usr/bin:/bin")
            .env("OXE_SERVE_FAKE_MEMORY", "1")
            .args([
                "run",
                "endless",
                "Hello",
                "--endpoint",
                "127.0.0.1:0",
                "--config",
            ])
            .arg(&f.config)
            .spawn()
            .unwrap(),
    };
    assert!(wait_for(
        &f.marker("endless", ".log"),
        Duration::from_secs(15)
    ));
    let pid = f.pid("endless").unwrap();
    kill(Pid::from_raw(run.child.id() as i32), Signal::SIGINT).unwrap();
    assert!(run.wait_exit(Duration::from_secs(15)).unwrap().success());
    assert!(reaped(pid));
}

#[test]
fn anthropic_routes_preserve_body_and_worker_events() {
    let fixture = Fixture::new(&[("tiny", ""), ("other", "")]);
    let file = fixture.root.join("keys");
    std::fs::write(&file, "local-only\n").unwrap();
    let mut cmd = fixture.command();
    cmd.arg("--api-key-file").arg(file);
    let _serve = fixture.start_command(cmd);
    let post = |suffix: &str, body: &Value, status: u16| {
        let mut r = agent()
            .post(format!(
                "http://127.0.0.1:{}/v1/messages{suffix}",
                fixture.listen
            ))
            .header("x-api-key", "local-only")
            .header("anthropic-version", "2023-06-01")
            .header("anthropic-beta", "prompt-caching-2024-07-31")
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .unwrap();
        assert_eq!(r.status().as_u16(), status);
        r.body_mut().read_to_string().unwrap()
    };
    let parse = |s: String| serde_json::from_str::<Value>(&s).unwrap();
    assert_eq!(
        parse(post("", &json!({}), 400))["error"]["type"],
        "invalid_request_error"
    );
    assert_eq!(
        parse(post("", &json!({"model":"missing","max_tokens":2}), 404))["error"]["type"],
        "not_found_error"
    );
    let mut body = json!({"model":"other","messages":[{"role":"user","content":"hi"},{"role":"assistant","content":[{"type":"thinking","thinking":"plan"},{"type":"text","text":"ok"},{"type":"tool_use","name":"lookup","id":"one","input":{}}]},{"role":"user","content":[{"type":"tool_result","tool_use_id":"one","content":"done"}]}]});
    assert_eq!(
        parse(post("/count_tokens", &body, 200)),
        json!({"input_tokens":12})
    );
    assert_eq!(
        parse(post("", &body, 400))["error"]["type"],
        "invalid_request_error"
    );
    body["max_tokens"] = 10.into();
    let reply = parse(post("", &body, 200));
    assert_eq!(reply["model"], "other");
    assert_eq!(reply["content"], body["messages"][2]["content"]);
    let log = std::fs::read_to_string(fixture.marker("other", ".log")).unwrap();
    assert!(log.contains("/v1/messages/count_tokens\n"));
    assert!(log.contains(&body.to_string()));
    body["model"] = "tiny".into();
    body["stream"] = true.into();
    let s = post("", &body, 200);
    assert_eq!(
        s.lines()
            .filter_map(|l| l.strip_prefix("event: "))
            .collect::<Vec<_>>(),
        [
            "message_start",
            "content_block_start",
            "content_block_delta",
            "content_block_stop",
            "message_delta",
            "message_stop"
        ]
    );
    assert!(std::fs::read_to_string(fixture.marker("tiny", ".log"))
        .unwrap()
        .contains(&body.to_string()));
}

#[test]
fn local_control_and_use_match_ready_text_model() {
    let fixture = Fixture::new(&[("aaa", ""), ("tiny", "")]);
    let catalog = std::fs::read_to_string(&fixture.config).unwrap();
    std::fs::write(
        &fixture.config,
        catalog.replace(
            "[models.tiny]",
            "[models.tiny]\nfast_alias = \"accelerated\"\nturbo_alias = \"sprint\"\nlong_ctx_1m = true",
        ),
    )
    .unwrap();
    let _serve = fixture.start();
    let base = format!("http://127.0.0.1:{}", fixture.listen);
    let get = |route: &str| -> Value {
        let mut r = agent()
            .get(format!("{base}/_control/v1/{route}"))
            .call()
            .unwrap();
        serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap()
    };
    assert_eq!(get("capabilities")["protocol"], 1);
    assert_eq!(get("status")["state"], "Empty");
    std::fs::write(fixture.root.join("synthetic.oxstq"), b"fixture").unwrap();
    let catalog = get("models");
    let curated = catalog["curated"].as_array().unwrap();
    assert_eq!(curated.len(), oxe_control::catalog::CATALOG.len());
    for id in [
        "qwen4",
        "qwen4-gsq-q3-k",
        "qwen4-gsq-q3-k-xxs",
        "qwen4-gsq-q4-k-s",
    ] {
        assert!(curated.iter().any(|c| c["id"] == id && c["kind"] == "text"));
    }
    for (id, mode) in [
        ("tiny", "strict"),
        ("accelerated", "fast"),
        ("sprint", "turbo"),
    ] {
        let row = catalog["installed"]
            .as_array()
            .unwrap()
            .iter()
            .find(|r| r["id"] == id)
            .unwrap();
        assert_eq!(row["mode"], mode);
        assert_eq!(row["base_id"], "tiny");
        assert_eq!(row["stq_sidecar_bytes"], 7);
        assert_eq!(row["stq_sidecar_extension"], "oxstq");
        assert_eq!(row["kind"], "text");
    }
    assert_eq!(chat(fixture.listen, "tiny").0, 200);
    let status = get("status");
    assert_eq!(status["model"], "tiny");
    assert_eq!(status["model_mode"], "strict");
    assert_eq!(status["hardware"]["active_backend"], "fixture-backend");
    let public = read_local(fixture.listen, "/status");
    assert_eq!(
        public["active_backend"],
        status["hardware"]["active_backend"]
    );
    assert_eq!(public["mesh_peers"], json!([]));
    assert_eq!(public["mesh_peers"], status["mesh_peers"]);
    assert_eq!(
        status["hardware"]["hexagon_v73"],
        json!({"hmx_w4a8":true,"dsa":false,"vtcm_draft":true})
    );
    let cli_status = |args: &[&str]| {
        let out = Command::new(OXE)
            .env_clear()
            .env("HOME", &fixture.root)
            .args(["status", "--endpoint", &base])
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{out:?}");
        String::from_utf8(out.stdout).unwrap()
    };
    let text = cli_status(&[]);
    for route in [
        "Ready  tiny  (Exact)",
        "Available routes",
        "accelerated · Fast · Instant switch",
        "sprint · Turbo · Instant switch",
        "tiny:1m · 1M Context · Reloads on switch",
    ] {
        assert!(text.contains(route), "{text}");
    }
    assert!(
        text.contains("English-only boost  Qwen4 off  Nano off"),
        "{text}"
    );
    assert!(text.contains("AI chip detected"));
    assert!(text.contains("tiny  Speed helper attached"));
    for tag in ["W4A8", "VTCM", ".oxstq"] {
        assert!(!text.contains(tag), "{text}");
    }
    let text = cli_status(&["--verbose"]);
    assert!(text.contains("Hexagon v73  HMX W4A8=true  DSA=false  VTCM Draft=true"));
    assert!(text.contains("tiny  [.oxstq sibling, 7 bytes]"));
    std::fs::write(fixture.root.join("synthetic.oxqstq"), b"qwen").unwrap();
    let text = cli_status(&["--verbose"]);
    assert!(text.contains("tiny  [.oxqstq sibling, 4 bytes]"), "{text}");
    assert!(!text.contains("accelerated  [.oxqstq"));
    let live: Value = serde_json::from_str(&cli_status(&["--json"])).unwrap();
    assert_eq!(
        live["hardware"]["hexagon_v73"],
        status["hardware"]["hexagon_v73"]
    );
    assert_eq!(live["model"], "tiny");
    assert_eq!(live["model_mode"], "strict");
    for row in live["installed"].as_array().unwrap() {
        assert_eq!(row["stq_sidecar_extension"], "oxqstq");
        assert_eq!(row["stq_sidecar_bytes"], 4);
    }
    let integrations = get("integrations");
    let launch = |tool: &str| {
        let mut cmd = Command::new(OXE);
        cmd.env_clear()
            .env("PATH", &fixture.root)
            .env("HOME", &fixture.root)
            .env("ANTHROPIC_AUTH_TOKEN", "secret")
            .env("ANTHROPIC_API_KEY", "secret")
            .args(["use", tool, "--endpoint", &format!("{base}/v1")]);
        cmd
    };
    for name in ["claude", "codex"] {
        let out = launch(name).arg("--print-command").output().unwrap();
        assert!(out.status.success(), "{out:?}");
        let command = String::from_utf8(out.stdout).unwrap();
        assert!(!command.contains("secret"));
        assert!(command.trim().ends_with(" tiny"));
        assert_eq!(integrations[name]["supported"], true);
        assert_eq!(command.trim(), integrations[name]["command"]);
        for alias in ["accelerated", "aaa:fast", "sprint", "tiny:1m"] {
            let fast_out = launch(name)
                .args(["--model", alias, "--print-command"])
                .output()
                .unwrap();
            assert!(fast_out.status.success(), "{name} {alias}: {fast_out:?}");
            assert!(String::from_utf8(fast_out.stdout)
                .unwrap()
                .trim()
                .ends_with(&format!(" {alias}")));
        }
        let list = launch(name).arg("--list").output().unwrap();
        assert!(list.status.success());
        let listing = String::from_utf8(list.stdout).unwrap();
        for route in ["sprint (Turbo)", "tiny:1m (1M Context)"] {
            assert!(listing.contains(route), "{listing}");
        }
        let missing = launch(name)
            .args(["--model", "missing", "--print-command"])
            .output()
            .unwrap();
        assert!(!missing.status.success());
        assert!(String::from_utf8_lossy(&missing.stderr).contains(listing.trim()));
    }
    let fake = fixture.root.join("claude");
    std::fs::write(&fake,"#!/bin/sh\necho \"$ANTHROPIC_BASE_URL $ANTHROPIC_API_KEY ${ANTHROPIC_AUTH_TOKEN-unset} $*\"\n").unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = launch("claude").args(["--model", "aaa"]).output().unwrap();
    assert_eq!(
        String::from_utf8(out.stdout).unwrap().trim(),
        format!("{base} oxe-local unset --model aaa")
    );
    let fake = fixture.root.join("codex");
    std::fs::write(&fake, "#!/bin/sh\nprintf '%s\\n' \"$@\"\n").unwrap();
    std::fs::set_permissions(&fake, std::fs::Permissions::from_mode(0o755)).unwrap();
    let out = launch("codex").output().unwrap();
    let argv = String::from_utf8(out.stdout).unwrap();
    assert_eq!(
        serde_json::json!(argv.lines().collect::<Vec<_>>()),
        integrations["codex"]["argv"]
    );
    assert!(!fixture.root.join(".claude").exists());
    assert!(!fixture.root.join(".codex").exists());
}

#[test]
fn use_fails_closed_without_local_server() {
    let out = Command::new(OXE)
        .env_clear()
        .args([
            "use",
            "codex",
            "--endpoint",
            &format!("http://127.0.0.1:{}", free_port()),
            "--print-command",
        ])
        .output()
        .unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("oxe serve"));
    assert!(out.stdout.is_empty());
}

#[test]
fn default_auto_reaches_configured_servers_and_reset_preserves_base() {
    let f = Fixture::new(&[("demo", "")]);
    let base = f.root.join("base.oxvd01");
    let saved = f.root.join(".cache/oxe/vdraft/qwen4-35b-a3b.oxvd01");
    std::fs::create_dir_all(saved.parent().unwrap()).unwrap();
    std::fs::write(&base, []).unwrap();
    std::fs::write(&saved, []).unwrap();
    let settings = |args: &[&str]| {
        let out = Command::new(OXE)
            .env_clear()
            .env("HOME", &f.root)
            .arg("settings")
            .args(args)
            .output()
            .unwrap();
        assert!(out.status.success(), "{:?}", out.stderr);
    };
    settings(&["reset-drafter"]);
    assert!(!saved.exists() && base.exists());
    settings(&["set", "online_distill", "off"]);
    settings(&["set", "online_distill", "auto"]);
    let mut cmd = f.command();
    cmd.env("OXE_QWEN4_VTCM_DRAFTER", &base)
        .env("OXE_NEMO_VTCM_DRAFTER", &base);
    let _serve = f.start_command(cmd);
    assert_eq!(chat(f.listen, "demo").0, 200);
    let read = |suffix| {
        serde_json::from_slice::<Value>(&std::fs::read(f.marker("demo", suffix)).unwrap()).unwrap()
    };
    assert_eq!(read(".qwen"), json!(["auto", saved]));
    assert_eq!(read(".args")[2], "auto");
}

#[test]
fn reload_applies_latin_preference_and_respects_each_override() {
    let f = Fixture::new(&[("demo", "")]);
    let catalog = std::fs::read_to_string(&f.config).unwrap();
    std::fs::write(
        &f.config,
        catalog.replace(
            "[environment]",
            "[environment]\nOXE_NEMO_LATIN_VOCAB_ONLY = \"1\"",
        ),
    )
    .unwrap();
    let mut cmd = f.command();
    cmd.env("OXE_NEMO_LATIN_VOCAB_ONLY", "0");
    let _serve = f.start_command(cmd);
    let base = format!("http://127.0.0.1:{}/_control/v1", f.listen);
    let check = |qwen: Option<&str>| {
        assert_eq!(chat(f.listen, "demo").0, 200);
        let latin: Value =
            serde_json::from_slice(&std::fs::read(f.marker("demo", ".latin")).unwrap()).unwrap();
        assert_eq!(latin, json!([qwen, "0"]));
        let mut reply = agent().get(format!("{base}/status")).call().unwrap();
        let status: Value =
            serde_json::from_str(&reply.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(
            status["latin_vocab_only"],
            json!({"qwen4": qwen.is_some(), "nemo": false})
        );
    };
    check(None);
    for (setting, expected) in [("on", Some("1")), ("off", None)] {
        assert!(Command::new(OXE)
            .env_clear()
            .env("HOME", &f.root)
            .args(["settings", "set", "latin_vocab_only", setting])
            .output()
            .unwrap()
            .status
            .success());
        assert_eq!(
            agent()
                .post(format!("{base}/reload"))
                .send_empty()
                .unwrap()
                .status(),
            200
        );
        check(expected);
    }
}

#[test]
fn shared_settings_and_explicit_overrides_reach_the_child() {
    for (setting, env, flag, expected, limit) in [
        ("off", None, None, Some("0"), 1),
        ("on", None, None, None, 2),
        ("false", Some("75"), None, None, 2),
        ("true", Some("0"), None, None, 1),
        ("off", Some("0"), Some("45"), Some("45"), 2),
        ("on", Some("50"), Some("0"), Some("0"), 1),
    ] {
        let f = Fixture::new(&[("demo", "")]);
        let settings = |args: &[&str]| {
            let out = Command::new(OXE)
                .env_clear()
                .env("HOME", &f.root)
                .arg("settings")
                .args(args)
                .output()
                .unwrap();
            assert!(out.status.success(), "{:?}", out.stderr);
            serde_json::from_slice::<Value>(&out.stdout).unwrap()
        };
        assert_eq!(settings(&[])["online_distill"], Value::Null);
        assert_eq!(settings(&[])["latin_vocab_only"], false);
        settings(&["set", "latin_vocab_only", "on"]);
        assert_eq!(
            settings(&["unset", "latin_vocab_only"])["latin_vocab_only"],
            false
        );
        settings(&["set", "latin_vocab_only", setting]);
        settings(&["set", "online_distill", setting]);
        let enabled = matches!(setting, "true" | "on");
        assert_eq!(settings(&[])["online_distill"], enabled);
        assert_eq!(settings(&[])["latin_vocab_only"], enabled);
        assert_eq!(settings(&[])["multi_stream"], true);
        settings(&["set", "multi_stream", "off"]);
        assert_eq!(settings(&[])["multi_stream"], false);
        settings(&["set", "multi_stream", setting]);
        assert_eq!(
            settings(&[])["multi_stream"],
            matches!(setting, "true" | "on")
        );
        let mut cmd = f.command();
        if let Some(ms) = env {
            cmd.env("OXE_FAIR_QUANTUM_MS", ms)
                .env("OXE_QWEN4_LATIN_VOCAB_ONLY", "0")
                .env("OXE_NEMO_LATIN_VOCAB_ONLY", "1")
                .env("OXE_NEMO_ONLINE_DISTILL", "0")
                .env("OXE_QWEN4_ONLINE_DISTILL", "0");
        }
        if let Some(ms) = flag {
            cmd.args(["--fair-quantum-ms", ms]);
        }
        let _serve = f.start_command(cmd);
        assert_eq!(chat(f.listen, "demo").0, 200);
        let latin: Value =
            serde_json::from_slice(&std::fs::read(f.marker("demo", ".latin")).unwrap()).unwrap();
        let default = enabled.then_some("1");
        assert_eq!(
            latin,
            if env.is_some() {
                json!(["0", "1"])
            } else {
                json!([default, default])
            }
        );
        let (args, forwarded, online, save): (
            Vec<String>,
            Option<String>,
            Option<String>,
            Option<String>,
        ) = serde_json::from_slice(&std::fs::read(f.marker("demo", ".args")).unwrap()).unwrap();
        assert_eq!(
            online.as_deref(),
            env.map(|_| "0").or(enabled.then_some("1"))
        );
        assert_eq!(
            save.map(PathBuf::from),
            (enabled && env.is_none()).then(|| f.root.join(".cache/oxe/nemo/drafter.oxvd01"))
        );
        let (mode, path): (Option<String>, Option<PathBuf>) =
            serde_json::from_slice(&std::fs::read(f.marker("demo", ".qwen")).unwrap()).unwrap();
        assert_eq!(mode.as_deref(), env.map(|_| "0").or(enabled.then_some("1")));
        assert_eq!(
            path,
            (enabled && env.is_none())
                .then(|| f.root.join(".cache/oxe/vdraft/qwen4-35b-a3b.oxvd01"))
        );
        assert_eq!(forwarded.as_deref(), env);
        assert_eq!(
            args.windows(2)
                .find(|a| a[0] == "--fair-quantum-ms")
                .map(|a| a[1].as_str()),
            expected
        );
        let mut status = agent()
            .get(format!("http://127.0.0.1:{}/props", f.listen))
            .call()
            .unwrap();
        let body: Value =
            serde_json::from_str(&status.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(body["max_concurrent"], limit);
    }
}

#[test]
fn image_quality_changes_only_the_base_route() {
    for fast in [true, false] {
        let f = Fixture::new(&[]);
        let weights = f.root.join("synthetic.gguf");
        let manifest = f.root.join("art.json");
        std::fs::write(&manifest, json!({
            "architecture":"flux2-klein", "transformer":weights, "text_encoder":weights, "vae":weights
        }).to_string()).unwrap();
        let mut cfg = std::fs::OpenOptions::new()
            .append(true)
            .open(&f.config)
            .unwrap();
        writeln!(
            cfg,
            "[models.art]\nkind='image'\nmodel='{}'\nfast_mode={fast}\nturbo_mode=false",
            manifest.display()
        )
        .unwrap();
        let _serve = f.start();
        let catalog = read_local(f.listen, "/v1/models");
        assert_eq!(
            catalog["data"][0]["capabilities"]["step_defaults"],
            json!({"strict":4,"fast":4,"turbo":3})
        );
        for (id, mode) in [
            ("art", if fast { "fast" } else { "strict" }),
            ("art:strict", "strict"),
            ("art:fast", "fast"),
        ] {
            assert!(
                catalog["data"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|r| r["id"] == id && r["mode"] == mode),
                "{catalog}"
            );
            let mut response = agent()
                .post(format!(
                    "http://127.0.0.1:{}/v1/images/generations",
                    f.listen
                ))
                .header("Content-Type", "application/json")
                .send(json!({"model":id, "prompt":"a lake","size":"16:9"}).to_string())
                .unwrap();
            let body: Value =
                serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap();
            assert_eq!(body["model"], id, "{body}");
            assert_eq!(body["size"], "16:9");
        }
        let deadline = Instant::now() + Duration::from_secs(2);
        loop {
            let status = read_local(f.listen, "/_control/v1/status");
            if status["has_unloadable_workers"] == true {
                assert_eq!(status["state"], "Empty");
                assert_eq!(
                    status["parked_workers"],
                    json!([{"model":"art","kind":"image"}])
                );
                break;
            }
            assert!(Instant::now() < deadline, "{status}");
            std::thread::sleep(Duration::from_millis(10));
        }
        let unloaded = agent()
            .post(format!("http://127.0.0.1:{}/_control/v1/unload", f.listen))
            .send_empty()
            .unwrap()
            .body_mut()
            .read_to_string()
            .unwrap();
        let unloaded: Value = serde_json::from_str(&unloaded).unwrap();
        assert_eq!(unloaded["unloaded"], "art");
        assert_eq!(unloaded["status"]["has_unloadable_workers"], false);
        let (args, _, _, _): (Vec<String>, Option<String>, Option<String>, Option<String>) =
            serde_json::from_slice(&std::fs::read(f.marker("art", ".args")).unwrap()).unwrap();
        assert_eq!(args.iter().any(|a| a == "--image-strict-default"), !fast);
        assert!(args.windows(2).any(|a| a == ["--fast-alias", "art:fast"]));
    }
}

#[test]
fn codex_models_discovery_and_responses_fast_hot_switch_zero_reload() {
    let fixture = Fixture::new(&[("nano", "")]);
    let _serve = fixture.start();

    // 1. Codex discovery probe (`?client_version=`) returns both OpenAI `data` and Codex `models`.
    let mut resp = agent()
        .get(format!(
            "http://127.0.0.1:{}/v1/models?client_version=0.177.4",
            fixture.listen
        ))
        .call()
        .unwrap();
    assert_eq!(resp.status(), 200);
    let body: Value = serde_json::from_str(&resp.body_mut().read_to_string().unwrap()).unwrap();
    let data_ids: Vec<_> = body["data"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| (row["id"].as_str().unwrap(), row["mode"].as_str().unwrap()))
        .collect();
    assert_eq!(data_ids, [("nano", "strict"), ("nano:fast", "fast")]);
    let codex_models = body["models"].as_array().unwrap();
    assert_eq!(codex_models.len(), 2);
    assert_eq!(codex_models[0]["slug"], "nano");
    assert_eq!(codex_models[0]["visibility"], "list");
    assert_eq!(codex_models[0]["supported_in_api"], true);
    assert_eq!(codex_models[0]["context_window"], 4096);
    assert_eq!(codex_models[0]["additional_speed_tiers"], json!(["fast"]));
    assert_eq!(codex_models[0]["service_tiers"][0]["id"], "priority");
    assert_eq!(codex_models[1]["slug"], "nano:fast");
    assert_eq!(codex_models[1]["display_name"], "nano:fast (Fast)");
    assert_eq!(codex_models[1]["visibility"], "list");
    assert_eq!(codex_models[1]["priority"], 1);

    // 2. POST /v1/responses switches strict -> :fast -> strict on the same child PID with zero reload.
    let post_resp = |model: &str| -> Value {
        let mut r = agent()
            .post(format!("http://127.0.0.1:{}/v1/responses", fixture.listen))
            .header("Content-Type", "application/json")
            .send(json!({"model": model, "input": "hello"}).to_string())
            .unwrap();
        assert_eq!(r.status(), 200);
        serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap()
    };

    let r1 = post_resp("nano");
    assert_eq!(r1["model"], "nano");
    let pid_base = fixture.pid("nano").expect("base child pid");

    let r2 = post_resp("nano:fast");
    assert_eq!(r2["model"], "nano:fast");
    assert_eq!(
        fixture.pid("nano"),
        Some(pid_base),
        ":fast on /v1/responses must reuse the resident child with zero reload"
    );

    let r3 = post_resp("nano");
    assert_eq!(r3["model"], "nano");
    assert_eq!(fixture.pid("nano"), Some(pid_base));

    // Verify child was launched with `--fast-alias nano:fast`.
    let (args, _, _, _): (Vec<String>, Option<String>, Option<String>, Option<String>) =
        serde_json::from_slice(&std::fs::read(fixture.marker("nano", ".args")).unwrap()).unwrap();
    assert!(
        args.windows(2)
            .any(|w| w[0] == "--fast-alias" && w[1] == "nano:fast"),
        "expected --fast-alias nano:fast in {args:?}"
    );
}

fn read_local(port: u16, path: &str) -> Value {
    let mut r = agent()
        .get(format!("http://127.0.0.1:{port}{path}"))
        .call()
        .unwrap();
    assert_eq!(r.status(), 200);
    serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap()
}

fn put_editor(port: u16, body: &Value) -> (u16, Value) {
    let mut r = agent()
        .put(format!("http://127.0.0.1:{port}/_control/v1/advertise"))
        .header("Content-Type", "application/json")
        .send(body.to_string())
        .unwrap();
    let status = r.status().as_u16();
    let raw = r.body_mut().read_to_string().unwrap();
    (
        status,
        serde_json::from_str(&raw).unwrap_or(Value::String(raw)),
    )
}

#[test]
fn advertise_recalculates_admission_with_runtime_options_in_toml_and_editor() {
    let f = Fixture::new(&[(
        "tiny",
        r#", "--chat-template-kwargs", '{"enable_thinking":false}', "--reasoning-format", "auto", "--session-ram-bytes", "0""#,
    )]);
    model::testkit::mini_model_ctx(&f.root.join("synthetic.gguf"), false, 8192);
    let mut text = std::fs::read_to_string(&f.config)
        .unwrap()
        .replace("\"stub\"", "\"oxe\"");
    text.push_str("\n[models.tiny.fast]\ncontext_window = 8192\nkv_mode = 'q8'\n");
    std::fs::write(&f.config, text).unwrap();
    let _serve = f.start();
    let editor = "/_control/v1/advertise";
    let before = read_local(f.listen, editor);
    let fast = &before["models"][0]["variants"]["fast"];
    assert_eq!(fast["context_window"], 8192);
    let q8_bytes = fast["required_available_bytes"].as_u64().unwrap();
    let patch =
        json!({"revision":before["revision"], "models":[{"id":"tiny","fast":{"kv_mode":"q4"}}]});
    let (code, result) = put_editor(f.listen, &patch);
    assert_eq!(code, 200, "{result}");
    assert_eq!(result["reloaded"], true);
    let after = read_local(f.listen, editor);
    let fast = &after["models"][0]["variants"]["fast"];
    assert!(fast["required_available_bytes"].as_u64().unwrap() < q8_bytes);
    assert_eq!(chat(f.listen, "tiny:fast").0, 200);
    let launch: Value =
        serde_json::from_slice(&std::fs::read(f.marker("tiny:fast", ".args")).unwrap()).unwrap();
    let args = launch[0].as_array().unwrap();
    for (flag, value) in [
        ("--chat-template-kwargs", r#"{"enable_thinking":false}"#),
        ("--reasoning-format", "auto"),
        ("--oxe-kv-quant", "q4_0"),
        ("--ctx-size", "8192"),
    ] {
        assert!(
            args.windows(2).any(|p| p[0] == flag && p[1] == value),
            "{flag}"
        );
    }
}

#[test]
fn advertise_transaction_sisters_and_hidden_routes() {
    let f = Fixture::new(&[("tiny", ""), ("other", "")]);
    let _serve = f.start();
    let port = f.listen;
    let editor = "/_control/v1/advertise";
    let state = read_local(port, editor);
    assert!(state.get("binary").is_none());
    let rev = &state["revision"];
    assert_eq!(rev.as_str().unwrap().len(), 71);
    let file = std::fs::read(&f.config).unwrap();
    for edit in [
        json!({"id":"tiny","fast":{"alias":"other"}}),
        json!({"id":"tiny","fast":{"alias":"-bad"}}),
        json!({"id":"tiny","strict":{"context_window":1}}),
        json!({"id":"tiny","strict":{"prefill":"w4a8_hmx"}}),
        json!({"id":"tiny","fast":{"prefill":"w4a8_hmx"}}),
        json!({"id":"tiny","fast":{"arguments":[]}}),
        json!({"id":"tiny","environment":{}}),
        json!({"id":"unknown","advertised":true}),
    ] {
        let bad = json!({"revision":rev,"models":[edit]});
        assert_eq!(put_editor(port, &bad).0, 400, "{bad}");
    }
    for id in ["tiny:strict", "other:strict"] {
        for context in [4096, 8192] {
            let patch = json!({"revision":rev,"models":[{"id":"tiny",
                "turbo":{"enabled":true,"alias":id,"context_window":context}}]});
            let (code, body) = put_editor(port, &patch);
            assert_eq!(code, 400, "{body}");
            assert!(
                body.as_str()
                    .is_some_and(|message| message.contains("reserved for Exact")),
                "{body}"
            );
        }
    }
    assert_eq!(std::fs::read(&f.config).unwrap(), file);
    let body = json!({"revision":rev,"recommended_client_model":"quick","models":[
        {"id":"tiny","fast":{"enabled":true,"context_window":8192,"alias":"quick"},
         "turbo":{"enabled":true,"placement":"all_cores"}},
        {"id":"other","advertised":false}]});
    let (code, result) = put_editor(port, &body);
    assert_eq!(code, 200, "{result}");
    assert_eq!(result["reloaded"], true);
    assert_eq!(put_editor(port, &body).0, 409);
    let rows = read_local(port, "/v1/models");
    assert_eq!(rows["data"].as_array().unwrap().len(), 3);
    assert_eq!(rows["data"][1]["context_length"], 8192);
    assert_eq!(rows["data"][1]["reload_on_switch"], true);
    assert_eq!(
        read_local(port, "/_control/v1/integrations")["model"],
        "quick"
    );
    assert_eq!(read_local(port, editor)["models"][0]["advertised"], false);
    assert_eq!(chat(port, "other").0, 404);
    assert_eq!(chat(port, "other:fast").0, 404);
    assert_eq!(chat(port, "tiny").0, 200);
    let pid = f.pid("tiny").unwrap();
    for (id, mode) in [("quick", "fast"), ("tiny:turbo", "turbo")] {
        assert_eq!(chat(port, id).0, 200);
        let header = std::fs::read_to_string(f.marker(id, ".headers")).unwrap();
        assert_eq!(
            serde_json::from_str::<Value>(&header).unwrap()["x-oxe-mode"],
            mode
        );
    }
    assert!(exited(pid));
    assert_eq!(chat(port, "tiny").0, 200);
    assert_ne!(pid, f.pid("tiny").unwrap());
}

#[test]
fn renamed_exact_route_is_recommended_before_and_after_load() {
    let f = Fixture::new(&[("tiny", "")]);
    let mut cfg = std::fs::OpenOptions::new()
        .append(true)
        .open(&f.config)
        .unwrap();
    writeln!(cfg, "[models.tiny.strict]\nalias='exact'").unwrap();
    let _serve = f.start();
    for _ in 0..2 {
        let catalog = read_local(f.listen, "/v1/models");
        assert_eq!(catalog["recommended"], "exact");
        assert!(catalog["data"]
            .as_array()
            .unwrap()
            .iter()
            .any(|row| row["id"] == "exact" && row["mode"] == "strict"));
        assert_eq!(chat(f.listen, "tiny:strict").0, 200);
    }
}

#[test]
fn advertise_busy_save_finishes_stream_before_apply() {
    let f = Fixture::new(&[("held", "")]);
    let _serve = f.start();
    let port = f.listen;
    let state = read_local(port, "/_control/v1/advertise");
    let active = std::thread::spawn(move || chat_message(port, "held", "edit"));
    assert!(wait_for(&f.marker("held", ".edit"), Duration::from_secs(8)));
    let (code, saved) = put_editor(
        port,
        &json!({"revision":state["revision"],"models":[{"id":"held","advertised":false}]}),
    );
    std::fs::write(f.marker("release.", "edit"), "").unwrap();
    assert!(active.join().unwrap().1.contains("[DONE]"));
    assert_eq!(code, 200);
    assert_eq!(saved["needs_reload"], true);
    assert_eq!(saved["saved"], true);
    assert_eq!(saved["reloaded"], false);
    let pending = read_local(port, "/_control/v1/advertise");
    assert_eq!(pending["needs_reload"], true);
    assert!(pending["recommended_client_model"].is_null());
    assert_eq!(read_local(port, "/v1/models")["data"][0]["id"], "held");
    let r = agent()
        .post(format!("http://127.0.0.1:{port}/_control/v1/reload"))
        .send_empty()
        .unwrap();
    assert_eq!(r.status(), 200);
    assert_eq!(chat(port, "held").0, 404);
    assert_eq!(
        read_local(port, "/_control/v1/advertise")["needs_reload"],
        false
    );
}

#[test]
fn advertise_editor_rejects_cross_site_and_unbounded_input() {
    let f = Fixture::new(&[("tiny", "")]);
    let _serve = f.start();
    let url = format!("http://127.0.0.1:{}/_control/v1/advertise", f.listen);
    for (key, value) in [
        ("Origin", "https://example.invalid"),
        ("Sec-Fetch-Site", "cross-site"),
    ] {
        let r = agent()
            .put(&url)
            .header(key, value)
            .header("Content-Type", "application/json")
            .send("{}")
            .unwrap();
        assert_eq!(r.status(), 403);
    }
    assert_eq!(
        agent()
            .put(&url)
            .header("Content-Type", "text/plain")
            .send("{}")
            .unwrap()
            .status(),
        415
    );
    assert_eq!(
        agent()
            .put(&url)
            .header("Content-Type", "application/json")
            .send(vec![b' '; 65537])
            .unwrap()
            .status(),
        413
    );
}

#[path = "support/fitq.rs"]
mod fitq;

#[test]
fn turbo_is_available_only_as_an_explicit_route() {
    let f = Fixture::new(&[("tiny", "")]);
    let _serve = f.start();
    let editor = "/_control/v1/advertise";
    let state = read_local(f.listen, editor);
    let (code, result) = put_editor(
        f.listen,
        &json!({"revision":state["revision"],"recommended_client_model":"sprint","models":[{"id":"tiny","turbo":{"enabled":true,"alias":"sprint"}}]}),
    );
    assert_eq!(code, 400, "{result}");
    let (code, result) = put_editor(
        f.listen,
        &json!({"revision":state["revision"],"models":[{"id":"tiny","turbo":{"enabled":true,"alias":"sprint"}}]}),
    );
    assert_eq!(code, 200, "{result}");
    assert_ne!(
        read_local(f.listen, editor)["recommended_client_model"],
        "sprint"
    );
    assert_ne!(read_local(f.listen, "/v1/models")["recommended"], "sprint");
    assert_ne!(
        read_local(f.listen, "/_control/v1/integrations")["model"],
        "sprint"
    );
}
#[test]
fn fitq_advertise_round_trip_preserves_legacy_fields() {
    let f = Fixture::new(&[("fitq", "")]);
    let (manifest, shard) = fitq::v2("target");
    std::fs::write(f.root.join("fitq_manifest.json"), manifest).unwrap();
    std::fs::write(f.root.join("core.safetensors"), shard).unwrap();
    std::fs::write(f.root.join("draft.fitq"), fitq::v1()).unwrap();
    let cfg = std::fs::read_to_string(&f.config)
        .unwrap()
        .replace("/synthetic.gguf", "")
        .replace("\"stub\"", "\"qwen4\"");
    std::fs::write(&f.config, cfg).unwrap();
    let _serve = f.start();
    let editor = "/_control/v1/advertise";
    let state = read_local(f.listen, editor);
    let row = &state["models"][0];
    assert_eq!(row["format"], "fitq2");
    for (uri, key) in [("/v1/models", "data"), ("/_control/v1/models", "installed")] {
        let route = &read_local(f.listen, uri)[key][0];
        assert_eq!(route["format"], "fitq2");
        assert_eq!(route["residency_mode"], "resident");
        assert_eq!(route["resident_weight_bytes"], 16384);
    }
    assert_eq!(row["active_bytes"], 16384);
    assert_eq!(row["disk_bytes"], 16384);
    assert_eq!(row["residency_mode"], "resident");
    assert_eq!(row["default_precision"], "a8_verified");
    assert!(row["placement_choices"]
        .as_array()
        .unwrap()
        .contains(&json!("all_cores")));
    let (code, result) = put_editor(
        f.listen,
        &json!({"revision":state["revision"],"models":[{"id":"fitq","strict":{"placement":"all_cores"}}]}),
    );
    assert_eq!(code, 200, "{result}");
    let state = read_local(f.listen, editor);
    assert_eq!(
        state["models"][0]["variants"]["strict"]["effective_placement"],
        "all_cores"
    );
    assert!(state["host_capabilities"]["npu_fitq_supported"].is_boolean());
    assert_eq!(row["variants"]["strict"]["enabled"], true);
    assert!(row["variants"].get("fast").is_none());
    let (code, result) = put_editor(
        f.listen,
        &json!({"revision":state["revision"],"models":[{"id":"fitq","advertised":false}]}),
    );
    assert_eq!(code, 200, "{result}");
    let after = read_local(f.listen, editor);
    assert_eq!(after["models"][0]["format"], "fitq2");
    assert_eq!(after["models"][0]["advertised"], false);
}

#[test]
fn decisions_command_reads_the_live_control_log() {
    let fixture = Fixture::new(&[("routes", "")]);
    let _serve = fixture.start();
    let base = format!("http://127.0.0.1:{}", fixture.listen);
    let run = |args: &[&str]| {
        let out = Command::new(OXE)
            .env_clear()
            .env("HOME", &fixture.root)
            .args(["decisions", "--endpoint", &base])
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        String::from_utf8(out.stdout).unwrap()
    };
    assert!(run(&[]).contains("No decisions"));
    for _ in 0..2 {
        assert_eq!(chat(fixture.listen, "routes").0, 200);
    }
    let lines = run(&[]);
    assert!(lines.starts_with("#2 text fast cpu warm"), "{lines}");
    assert!(lines.contains("#1 image strict gpu cold"));
    assert!(lines.contains("Reused cached context"));
    assert!(!lines.contains("private"));
    let raw = run(&["--json", "--limit", "1"]);
    assert!(!raw.contains("private"));
    let data: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(data["total_recorded"], 2);
    assert_eq!(data["count"], 1);
    assert_eq!(data["decisions"][0]["seq"], 2);
    let response = agent()
        .get(format!("{base}/_control/v1/decisions?limit=x"))
        .call()
        .unwrap();
    assert_eq!(response.status(), 400);
}

#[cfg(debug_assertions)]
fn magic_fixture(models: &[(&str, &str)]) -> Fixture {
    let f = Fixture::new(models);
    let manifest = f.root.join("art.json");
    std::fs::write(&manifest, r#"{"architecture":"test-fixture"}"#).unwrap();
    let mut cfg = std::fs::OpenOptions::new()
        .append(true)
        .open(&f.config)
        .unwrap();
    writeln!(
        cfg,
        "[models.art]\nkind='image'\nmodel='{}'",
        manifest.display()
    )
    .unwrap();
    f
}

#[cfg(debug_assertions)]
#[test]
fn magic_prompt_prefers_local_vision_and_normalizes_its_reply() {
    let f = magic_fixture(&[("writer", ""), ("zvision", r#", "--multimodal""#)]);
    let _serve = f.start();
    let mut response = agent()
        .post(format!("http://127.0.0.1:{}/v1/images/prompt", f.listen))
        .header("Content-Type", "application/json")
        .send(json!({"model":"art","prompt":"sky","magic_prompt":"on"}).to_string())
        .unwrap();
    let result: Value =
        serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(result["oxe"]["magic_prompt"]["provider"], "local_vision");
    assert_eq!(result["oxe"]["magic_prompt"]["status"], "expanded");
    assert_eq!(
        result["data"][0]["revised_prompt"],
        r#"{"high_level_description":"sky","compositional_deconstruction":{"background":"blue","elements":[]}}"#
    );
    assert!(!f.marker("writer", ".pid").exists());
    assert!(!f.marker("art", ".pid").exists());
}

#[cfg(debug_assertions)]
#[test]
fn magic_prompt_releases_chat_before_image_admission() {
    let f = magic_fixture(&[("writer", "")]);
    let _serve = f.start();
    let addr = format!("127.0.0.1:{}", f.listen);
    let preview = Command::new(OXE)
        .args([
            "image",
            "prompt",
            "art",
            "--listen",
            &addr,
            "--prompt",
            "sky",
            "--magic-prompt-seed",
            "31",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        preview.status.success(),
        "{}",
        String::from_utf8_lossy(&preview.stderr)
    );
    let value: Value = serde_json::from_slice(&preview.stdout).unwrap();
    assert_eq!(value["oxe"]["magic_prompt"]["provider"], "local_text");
    assert_eq!(value["oxe"]["magic_prompt_status"], "fallback_invalid");
    assert_eq!(
        std::fs::read_to_string(f.marker("writer", ".calls")).unwrap(),
        "11"
    );
    assert_eq!(value["data"][0]["revised_prompt"], "sky");
    assert!(!f.marker("art", ".pid").exists());
    std::fs::remove_file(f.marker("writer", ".completed")).unwrap();
    let body = json!({
        "model":"art","prompt":"sky","seed":17,
        "magic_prompt_seed":31,"magic_prompt":"auto"
    });
    let mut response = agent()
        .post(format!("http://{addr}/v1/images/generations"))
        .header("Content-Type", "application/json")
        .send(body.to_string())
        .unwrap();
    assert_eq!(response.status(), 200);
    let report: Value =
        serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(report["status"], "fallback");
    assert_eq!(report["reason"], "invalid_caption");
    assert_eq!(
        std::fs::read_to_string(f.marker("writer", ".calls")).unwrap(),
        "1111"
    );
    assert!(!report.to_string().contains("sky"));
}
#[test]
fn standalone_pack_survives_source_removal_and_admission() -> Result<(), Box<dyn std::error::Error>>
{
    let dir = tempfile::tempdir()?;
    let source = dir.path().join("source");
    std::fs::create_dir(&source)?;
    let model = source.join("model.safetensors");
    let header = br#"{"model.layers.0.q_proj.weight":{"shape":[16,128],"dtype":"F32","data_offsets":[0,8192]}}"#;
    let mut data = (header.len() as u64).to_le_bytes().to_vec();
    data.extend(header);
    data.extend(1f32.to_le_bytes().repeat(2048));
    std::fs::write(&model, data)?;
    std::fs::write(source.join("config.json"), br#"{"model_type":"qwen4_moe"}"#)?;
    for name in ["tokenizer.json", "tokenizer_config.json", "tiktoken.model"] {
        std::fs::write(source.join(name), "{}")?;
    }
    let out = dir.path().join("packed");
    let fixture = Fixture::new(&[("stub", "")]);
    let packed = Command::new(OXE)
        .arg("pack-fitq2")
        .arg(&model)
        .arg("--out")
        .arg(&out)
        .output()?;
    assert!(
        packed.status.success(),
        "{}",
        String::from_utf8_lossy(&packed.stderr)
    );
    std::fs::remove_dir_all(source)?;
    let checkpoint = oxe_control::checkpoint::inspect(&out)?.unwrap();
    assert_eq!(checkpoint.architecture, "qwen4_moe");
    for name in ["config.json", "tokenizer.json", "tokenizer_config.json"] {
        assert!(out.join(name).is_file());
    }
    assert!(out.join("tiktoken.model").is_file());
    let added = Command::new(OXE)
        .args(["models", "add"])
        .arg(&out)
        .args(["--id", "packed", "--ctx", "4096", "--config"])
        .arg(&fixture.config)
        .output()?;
    assert!(
        added.status.success(),
        "{}",
        String::from_utf8_lossy(&added.stderr)
    );
    let file = fixture.root.join("keys");
    std::fs::write(&file, "local-only\n")?;
    let mut cmd = fixture.command();
    cmd.arg("--api-key-file").arg(&file);
    let _serve = fixture.start_command(cmd);
    let run = Command::new(OXE)
        .args([
            "run",
            "packed:strict",
            "hi",
            "--endpoint",
            &format!("http://localhost:{}", fixture.listen),
        ])
        .env("OXE_API_KEY_FILE", &file)
        .output()?;
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    assert!(String::from_utf8(run.stdout)?.contains("hello from packed"));
    Ok(())
}
