//! Exercise the installed command surface against independent loopback nodes.
use nix::{
    sys::signal::{kill, Signal},
    unistd::Pid,
};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read},
    net::TcpListener,
    process::{Child, Command, Stdio},
    time::{Duration, Instant},
};
const OXE: &str = env!("CARGO_BIN_EXE_oxe");
const MOCK: &str = r#"
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import json,sys,pathlib,time
name=sys.argv[1]
class Node(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def reply(self,obj,code=200):
        if self.path=="/health" and code==403:
            pathlib.Path("forbidden").write_text(self.headers.get("Host",""))
        data=json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Length",str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def valid_host(self):
        port = 8090 if name=="a" else self.server.server_port
        if self.headers.get_all("Host") == [f"127.0.0.1:{port}"]: return True
        self.reply({},403)
        return False
    def authorized(self):
        if pathlib.Path("keyless").exists(): return True
        return self.headers.get("Authorization")=="Bearer "+name and not self.headers.get("x-api-key")
    def do_GET(self):
        if not self.valid_host(): return
        if not self.authorized(): return self.reply({},401)
        if self.path=="/health" and name=="b" and pathlib.Path("sick").exists(): return self.reply({},503)
        if self.path=="/health": return self.reply(dict(status="ok"))
        if self.path=="/props": return self.reply(dict(platform="linux",silicon="test",total_memory_bytes=1024))
        if self.path=="/_local/mesh/probe":
            if pathlib.Path("slow").exists(): time.sleep(.2)
            return self.reply("0"*65536)
        if self.path=="/_local/status":
            if pathlib.Path("prefix").exists():
                import hashlib,struct
                h=hashlib.sha256()
                for field in [b"oxe-prefix-v1",b"/v1/messages",b"qwen4",b"",b"",b"",b""]:
                    h.update(struct.pack("<Q",len(field)))
                    h.update(field)
                blocks=[]
                raw=b'[{"content":"'+b"x"*18000
                for i in range(1 if name=="a" else 4):
                    h.update(raw[i*4096:i*4096+4096])
                    blocks.append(hashlib.sha256(struct.pack("<Q",1)+h.hexdigest()[:32].encode()).hexdigest()[:32])
                return self.reply(dict(active_model="qwen4",cache_epoch=1,queued_requests=int(name=="b" and pathlib.Path("queue").exists()),prefix=dict(model="qwen4",epoch=2 if name=="b" and pathlib.Path("evict").exists() else 1,blocks=blocks,ttl_ms=60000)))
            if pathlib.Path("mesh").exists():
                cap=dict(model="qwen4",driver=name,identity="a"*64,layers=32,kv_bytes_per_token=32768,activation_bytes_per_token=4096,prefill_tps=200,p95_factor=1.05,context=8192)
                return self.reply(dict(active_model="qwen4" if name=="a" else None,mesh_gguf=cap,available_memory_bytes=2**32))
            warm = (name=="a") != pathlib.Path("flip").exists()
            return self.reply(dict(active_model="qwen4" if warm else None,active_requests=0,queued_requests=0,available_memory_bytes=800))
        if self.path=="/v1/models":
            window, output = (8192, 2048) if name=="a" else (32768, 1024)
            models = [dict(id="qwen4", kind="text", mode="strict", base_id="qwen4", context_window=window, context_length=window, max_output=output)]
            models.append(dict(id="conflict",kind="text",base_id="qwen4",mode="strict" if name=="a" else "fast"))
            models.append("partial" if name=="a" else dict(id="partial", context_length=4096))
            if name=="b": models.append(dict(id="minicpm5"))
            return self.reply(dict(data=models))
        self.reply({},404)
    def do_POST(self):
        if not self.valid_host(): return
        if not self.authorized(): return self.reply({},401)
        body=json.loads(self.rfile.read(int(self.headers["content-length"])))
        if self.path=="/_local/mesh/help":
            assert name=="b" and 0<body["mid"]<32
            if pathlib.Path("drop").exists():
                self.close_connection=True
                return
            return self.reply(dict(id="d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a",addr="127.0.0.1:5555"))
        if self.path=="/_local/mesh/decode":
            if body[1]:
                for i in range(400):
                    if pathlib.Path("release").exists(): break
                    time.sleep(.01)
            return self.reply(dict(shared=bool(body[1]),response=dict(node=name,token=42)))
        if name=="a" and pathlib.Path("busy").exists():
            pathlib.Path("retried").touch()
            return self.reply({},503)
        if not body.get("stream"): return self.reply(dict(node=name,path=self.path,body=body))
        self.send_response(200)
        self.send_header("Content-Type","text/event-stream")
        self.end_headers()
        self.wfile.write(b": ready\n\n")
        self.wfile.flush()
        if body.get("pause"):
            for i in range(500):
                if pathlib.Path("finish").exists(): break
                time.sleep(.01)
            self.wfile.write(b"data: second\n\n")
        if body.get("hold"):
            self.connection.settimeout(6)
            try:
                if self.connection.recv(1)==b"": pathlib.Path("closed").touch()
            except ConnectionResetError: pathlib.Path("closed").touch()
            return
        if self.path=="/v1/messages":
            self.wfile.write(b"event: message_stop\ndata: {}\n\n")
        else: self.wfile.write(b"data: [DONE]\n\n")
server=ThreadingHTTPServer(("127.0.0.1",0),Node)
print(server.server_port,flush=True)
server.serve_forever()
"#;

struct Process(Child);
impl Process {
    fn stop(&mut self) {
        if self.0.try_wait().unwrap().is_none() {
            let pid = Pid::from_raw(self.0.id() as i32);
            let _ = kill(pid, Signal::SIGCONT); // May be suspended by the sleep test.
            let _ = kill(pid, Signal::SIGTERM);
            self.0.wait().unwrap();
        }
    }
}
impl Drop for Process {
    fn drop(&mut self) {
        self.stop()
    }
}
struct Fleet {
    a: Process,
    a_port: u16,
    b_port: u16,
    _b: Process,
    dir: tempfile::TempDir,
}
impl Fleet {
    fn new() -> Self {
        let dir = tempfile::tempdir().unwrap();
        let node = |name: &str| {
            let mut p = Process(
                Command::new("python3")
                    .args(["-I", "-c", MOCK, name])
                    .current_dir(dir.path())
                    .stdout(Stdio::piped())
                    .spawn()
                    .unwrap(),
            );
            let mut port = String::new();
            BufReader::new(p.0.stdout.take().unwrap())
                .read_line(&mut port)
                .unwrap();
            (p, port.trim().parse::<u16>().unwrap())
        };
        let (a, x) = node("a");
        let (b, y) = node("b");
        fs::write(dir.path().join("node.key"), "b\n").unwrap();
        fs::write(dir.path().join("client.key"), "client\n").unwrap();
        fs::write(
            dir.path().join("cluster.toml"),
            format!(
                r#"
[nodes.a]
url = "http://127.0.0.1:{x}"
host = "127.0.0.1:8090"
api_key = "a"
priority = 4
tags = ["test"]
[nodes.b]
url = "http://127.0.0.1:{y}"
api_key_file = "node.key"
[models.large]
required_bytes = 1200
layers = 12
"#
            ),
        )
        .unwrap();
        Self {
            a,
            a_port: x,
            b_port: y,
            _b: b,
            dir,
        }
    }
    fn cmd(&self, args: &[&str]) -> Command {
        let mut c = Command::new(OXE);
        c.current_dir(self.dir.path())
            .arg("cluster")
            .args(args)
            .args(["--config", "cluster.toml"])
            .env_remove("OXE_API_KEY_FILE")
            .env_remove("OXE_CLUSTER_JOIN_KEY_FILE");
        c
    }
    fn report(&self, args: &[&str]) -> Value {
        let out = self.cmd(args).arg("--json").output().unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice(&out.stdout).unwrap()
    }
    fn router(&self) -> (Process, String, ureq::Agent) {
        let addr = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        self.router_at(addr)
    }
    fn router_at(&self, addr: std::net::SocketAddr) -> (Process, String, ureq::Agent) {
        let mut cmd = self.cmd(&[
            "serve",
            "--listen",
            &addr.to_string(),
            "--api-key-file",
            "client.key",
        ]);
        if self.dir.path().join("off").exists() {
            cmd.args(["--shared-prefill", "off"]);
        }
        if self.dir.path().join("join.key").exists() {
            cmd.args(["--join-key-file", "join.key"]);
        }
        let p = Process(cmd.spawn().unwrap());
        let url = format!("http://{addr}");
        let agent = ureq::Agent::config_builder()
            .proxy(None)
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(3)))
            .build()
            .new_agent();
        wait(|| {
            agent
                .get(format!("{url}/health"))
                .header("authorization", "Bearer client")
                .call()
                .is_ok_and(|r| r.status() == 200)
        });
        (p, url, agent)
    }
}
fn wait(mut ready: impl FnMut() -> bool) {
    let start = Instant::now();
    while !ready() {
        assert!(start.elapsed() < Duration::from_secs(5), "timed out");
        std::thread::sleep(Duration::from_millis(25));
    }
}
#[test]
fn tunnel_requires_worker_host() {
    let f = Fleet::new();
    let path = f.dir.path().join("cluster.toml");
    let config = fs::read_to_string(&path).unwrap();
    let authority = format!("127.0.0.1:{}", f.a_port);
    fs::write(&path, config.replace("host = \"127.0.0.1:8090\"", "")).unwrap();
    let failed = f.report(&["probe"]);
    assert_eq!(failed["nodes"][0]["reachable"], true);
    assert_eq!(failed["nodes"][0]["healthy"], false);
    assert_eq!(
        fs::read_to_string(f.dir.path().join("forbidden")).unwrap(),
        authority
    );

    fs::write(&path, "").unwrap();
    let keyless = f.dir.path().join("keyless");
    fs::write(&keyless, "").unwrap();
    let cli = f.report(&[
        "probe",
        "--nodes",
        &format!("http://{authority}=127.0.0.1:8090"),
    ]);
    assert_eq!(cli["healthy"], 1);
    fs::remove_file(keyless).unwrap();

    fs::write(&path, config).unwrap();
    for cmd in ["probe", "status"] {
        assert_eq!(f.report(&[cmd])["nodes"][0]["healthy"], true);
    }
    let (_router, base, agent) = f.router();
    let catalog = get_json(&agent, &base, "/v1/models");
    assert!(catalog["data"]
        .as_array()
        .unwrap()
        .iter()
        .any(|m| m["nodes"] == json!(["a", "b"])));
    for path in ["chat/completions", "messages"] {
        let mut response = agent
            .post(format!("{base}/v1/{path}"))
            .header("authorization", "Bearer client")
            .send(br#"{"model":"qwen4"}"#.as_slice())
            .unwrap();
        assert_eq!(response.status(), 200);
        let body: Value =
            serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap();
        assert_eq!(body["node"], "a");
    }
}

#[test]
fn invalid_worker_hosts_rejected_before_discovery() {
    let dir = tempfile::tempdir().unwrap();
    let config = dir.path().join("cluster.toml");
    let url = "http://127.0.0.1:18090";
    for host in [
        "",
        " ",
        " localhost",
        "localhost ",
        "a\tb",
        "a\r\nX: injected",
    ] {
        fs::write(
            &config,
            format!("[nodes.a]\nurl = {url:?}\nhost = {host:?}\n"),
        )
        .unwrap();
        for args in [
            ["--config", config.to_str().unwrap()],
            ["--nodes", &format!("{url}={host}")],
        ] {
            let out = Command::new(OXE)
                .args(["cluster", "probe"])
                .args(args)
                .output()
                .unwrap();
            assert!(!out.status.success());
            assert!(
                String::from_utf8_lossy(&out.stderr).contains("invalid node host"),
                "{host:?}"
            );
        }
    }
}

#[test]
fn discovery_and_capacity() {
    let f = Fleet::new();
    let probe = f.report(&["probe"]);
    assert_eq!(probe["nodes"][0]["silicon"], "test");
    assert_eq!(probe["nodes"][0]["loaded_models"], json!(["qwen4"]));
    assert!(probe["nodes"][0]["rtt_ms"].is_number());
    assert_eq!(probe["available_memory_bytes"], 1600);
    assert_eq!(probe["nodes"][0]["total_memory_bytes"], 1024);
    assert!(probe["nodes"][0]["transport"].is_null());
    let plan = f.report(&["plan", "qwen4"]);
    assert_eq!(plan["plan"]["primary"], "a");
    assert_eq!(plan["plan"]["replicas"], json!(["b"]));
    let split = f.report(&["plan", "large"]);
    assert_eq!(split["plan"]["split"][0]["end"], 6);
    assert_eq!(split["plan"]["split"][1]["end"], 12);
    let dead = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let status = f.report(&["status", "--nodes", &format!("http://{dead}")]);
    assert_eq!(status["healthy"], 2);
    assert_eq!(status["nodes"][2]["reachable"], false);
    let table = f.cmd(&["probe"]).output().unwrap();
    assert!(String::from_utf8(table.stdout)
        .unwrap()
        .contains("minicpm5"));
    assert!(!f
        .cmd(&["serve", "--listen", "0.0.0.0:8095"])
        .output()
        .unwrap()
        .status
        .success());
}

fn get_json(agent: &ureq::Agent, url: &str, path: &str) -> Value {
    let mut response = agent
        .get(format!("{url}{path}"))
        .header("authorization", "Bearer client")
        .call()
        .unwrap();
    assert_eq!(response.status(), 200);
    serde_json::from_str(&response.body_mut().read_to_string().unwrap()).unwrap()
}

#[test]
fn catalog_uses_smallest_advertised_limits() {
    let f = Fleet::new();
    let (_router, url, agent) = f.router();
    let models = get_json(&agent, &url, "/v1/models");
    let data = models["data"].as_array().unwrap();
    assert_eq!(data.len(), 3);
    let shared = data.iter().find(|m| m["id"] == "qwen4").unwrap();
    assert_eq!(shared["nodes"], json!(["a", "b"]));
    assert_eq!(shared["kind"], "text");
    assert_eq!(shared["mode"], "strict");
    assert_eq!(shared["base_id"], "qwen4");
    assert!(!data.iter().any(|m| m["id"] == "conflict"));
    assert_eq!(shared["context_window"], 8192);
    assert_eq!(shared["context_length"], 8192);
    assert_eq!(shared["max_output"], 1024);
    let partial = data.iter().find(|m| m["id"] == "partial").unwrap();
    assert_eq!(partial["nodes"], json!(["a", "b"]));
    assert_eq!(partial["context_length"], 4096);
    assert!(partial.get("context_window").is_none());
    assert!(partial.get("max_output").is_none());
}

#[test]
fn aggregation_affinity_and_failover() {
    let mut f = Fleet::new();
    let (_router, url, agent) = f.router();
    assert_eq!(
        agent.get(format!("{url}/health")).call().unwrap().status(),
        401
    );
    let get = |path: &str| get_json(&agent, &url, path);
    let post = |path: &str, session: &str, model: &str| -> Value {
        serde_json::from_str(
            &agent
                .post(format!("{url}/v1/{path}"))
                .header("authorization", "Bearer client")
                .header("x-oxe-session", session)
                .send(json!({"model":model}).to_string().as_bytes())
                .unwrap()
                .body_mut()
                .read_to_string()
                .unwrap(),
        )
        .unwrap()
    };
    let chat = |s: &str| post("chat/completions", s, "qwen4")["node"].clone();
    assert_eq!(chat("first"), "a");
    fs::write(f.dir.path().join("flip"), "").unwrap();
    // Nodes refresh independently. Wait for both sides of the handoff.
    wait(|| {
        let status = get("/_cluster/status");
        let nodes = &status["nodes"];
        nodes[1]["active_model"] == "qwen4" && nodes[0]["active_model"].is_null()
    });
    assert_eq!(chat("new"), "b");
    assert_eq!(chat("first"), "a");
    fs::write(f.dir.path().join("busy"), "").unwrap();
    assert_eq!(chat("first"), "b");
    assert!(f.dir.path().join("retried").exists());
    fs::remove_file(f.dir.path().join("busy")).unwrap();
    fs::remove_file(f.dir.path().join("flip")).unwrap();
    // Nodes refresh independently. Wait for both sides of the handoff.
    wait(|| {
        let status = get("/_cluster/status");
        let nodes = &status["nodes"];
        nodes[0]["active_model"] == "qwen4" && nodes[1]["active_model"].is_null()
    });
    assert_eq!(chat("another"), "a");
    f.a.stop();
    assert_eq!(chat("another"), "b");
    for path in [
        "completions",
        "responses",
        "images/generations",
        "messages/count_tokens",
    ] {
        let v = post(path, "unique", "minicpm5");
        assert_eq!(v["node"], "b");
        assert_eq!(v["path"], format!("/v1/{path}"));
    }
}
#[test]
fn stream_events_and_cancel_on_disconnect() {
    let f = Fleet::new();
    let (_router, url, agent) = f.router();
    let stream = |path: &str, hold: bool| {
        let r = agent.post(format!("{url}/v1/{path}"));
        let r = if path == "messages" {
            r.header("x-api-key", "client")
        } else {
            r.header("authorization", "Bearer client")
        };
        let r = r
            .send(
                json!({"model":"qwen4","stream":true,"hold":hold})
                    .to_string()
                    .as_bytes(),
            )
            .unwrap();
        assert_eq!(r.headers()["content-type"], "text/event-stream");
        r.into_body()
    };
    assert_eq!(
        stream("messages", false).read_to_string().unwrap(),
        ": ready\n\nevent: message_stop\ndata: {}\n\n"
    );
    assert_eq!(
        stream("chat/completions", false).read_to_string().unwrap(),
        ": ready\n\ndata: [DONE]\n\n"
    );
    let mut ready = [0; 9];
    stream("chat/completions", true)
        .into_reader()
        .read_exact(&mut ready)
        .unwrap();
    assert_eq!(&ready, b": ready\n\n");
    wait(|| f.dir.path().join("closed").exists());
}

impl Fleet {
    fn elastic(&self, extra: &str) {
        fs::write(self.dir.path().join("join.key"), "membership\n").unwrap();
        fs::write(
            self.dir.path().join("cluster.toml"),
            format!(
                r#"
 [nodes.a]
 role="master"
 url="http://127.0.0.1:{}"
 host="127.0.0.1:8090"
 api_key="a"
 {extra}
 "#,
                self.a_port
            ),
        )
        .unwrap();
    }
    fn join(&self, url: &str) -> Process {
        let worker = format!("http://127.0.0.1:{}", self.b_port);
        Process(
            Command::new(OXE)
                .current_dir(self.dir.path())
                .args([
                    "cluster",
                    "join",
                    "--master",
                    url,
                    "--master-host",
                    url.strip_prefix("http://").unwrap(),
                    "--join-key-file",
                    "join.key",
                    "--name",
                    "laptop",
                    "--advertise",
                    &worker,
                    "--local",
                    &worker,
                    "--worker-key-file",
                    "node.key",
                    "--priority",
                    "10",
                    "--throughput",
                    "3",
                    "--tags",
                    "linux,test",
                    "--lease-secs",
                    "10",
                    "--heartbeat-secs",
                    "1",
                ])
                .spawn()
                .unwrap(),
        )
    }
}
fn post_json(
    agent: &ureq::Agent,
    url: &str,
    path: &str,
    key: &str,
    v: Value,
) -> hyper::Response<ureq::Body> {
    agent
        .post(format!("{url}{path}"))
        .header("Authorization", format!("Bearer {key}"))
        .header("content-type", "application/json")
        .send(v.to_string().as_bytes())
        .unwrap()
}
fn data(mut r: hyper::Response<ureq::Body>) -> Value {
    assert_eq!(r.status(), 200);
    serde_json::from_str(&r.body_mut().read_to_string().unwrap()).unwrap()
}
const CHAT: &str = "/v1/chat/completions";
const STATUS: &str = "/_cluster/status";
#[test]
fn control_plane_is_separate_and_bounded() {
    let f = Fleet::new();
    let path = "/_cluster/nodes/register";
    let (_disabled, base, a) = f.router();
    assert_eq!(
        post_json(&a, &base, path, "client", json!({})).status(),
        404
    );
    f.elastic("");
    let (_master, url, a) = f.router();
    let register = |key: &str, v| post_json(&a, &url, path, key, v).status();
    let worker = format!("http://127.0.0.1:{}", f.b_port);
    let node = json!({"name":"laptop","url":worker,"api_key":"b"});
    for token in ["wrong", "client"] {
        assert_eq!(register(token, node.clone()), 401)
    }
    let add = |v| register("membership", v);
    assert_eq!(add(json!({"name":"a","url":worker})), 409);
    for (field, bad) in [
        ("url", "http://user@localhost"),
        ("url", "http://localhost/path"),
        ("url", "http://localhost\r\nx:1"),
        ("host", "localhost:0"),
        ("host", "localhost\r\nx:1"),
        ("name", "x\ny"),
        ("api_key", "b\r\nX: evil"),
        ("api_key_file", "test"),
    ] {
        let mut v = node.clone();
        v[field] = json!(bad);
        assert_eq!(add(v), 400, "{field}");
    }
    for ttl in [9, 301] {
        let mut v = node.clone();
        v["lease_ttl_secs"] = json!(ttl);
        assert_eq!(add(v), 400);
    }
    assert_eq!(add(json!({"name":"a".repeat(16384)})), 413);
    assert_eq!(add(node), 200);
    assert_eq!(add(json!({"name":"laptop","url":"http://localhost"})), 409);
    for op in ["heartbeat", "drain", "leave"] {
        let path = format!("/_cluster/nodes/{op}");
        assert_eq!(
            post_json(&a, &url, &path, "client", json!({"name":"laptop"})).status(),
            401
        );
        assert_eq!(
            post_json(&a, &url, &path, "membership", json!({"name":"a"})).status(),
            409
        );
    }
    let status = get_json(&a, &url, STATUS);
    assert_eq!(status["nodes"][1]["lease_ttl_secs"], 30);
    assert_eq!(status["nodes"][1]["state"], "online");
    for i in 0..30 {
        assert_eq!(
            add(json!({"name":format!("extra-{i}"),"url":worker,"api_key":"b"})),
            200
        );
    }
    assert_eq!(add(json!({"name":"excess","url":worker})), 409);
    assert_eq!(get_json(&a, &url, STATUS)["total"], 32);
}
#[test]
fn control_plane_remains_available_at_inference_capacity() {
    let f = Fleet::new();
    f.elastic("");
    let (_master, url, a) = f.router();
    let control = |op: &str, body| {
        data(post_json(
            &a,
            &url,
            &format!("/_cluster/nodes/{op}"),
            "membership",
            body,
        ))
    };
    let worker = format!("http://127.0.0.1:{}", f.b_port);
    control(
        "register",
        json!({"name":"laptop","url":worker,"api_key":"b"}),
    );

    // Only the dynamic worker serves minicpm5. Wait for each stream to start.
    let mut streams = Vec::new();
    for _ in 0..32 {
        let response = post_json(
            &a,
            &url,
            CHAT,
            "client",
            json!({"model":"minicpm5","stream":true,"hold":true}),
        );
        assert_eq!(response.status(), 200);
        let mut stream = response.into_body().into_reader();
        let mut ready = [0; 9];
        stream.read_exact(&mut ready).unwrap();
        assert_eq!(&ready, b": ready\n\n");
        streams.push(stream);
    }

    let start = Instant::now();
    let mut busy = post_json(&a, &url, CHAT, "client", json!({"model":"minicpm5"}));
    assert_eq!(busy.status(), 503);
    let error: Value = serde_json::from_str(&busy.body_mut().read_to_string().unwrap()).unwrap();
    assert_eq!(error["error"]["type"], "overloaded_error");
    assert_eq!(
        control("heartbeat", json!({"name":"laptop"}))["in_flight"],
        32
    );
    for path in ["/health", STATUS, "/v1/models"] {
        get_json(&a, &url, path);
    }
    let drain = control("drain", json!({"name":"laptop"}));
    assert_eq!(drain["state"], "draining");
    assert_eq!(drain["in_flight"], 32);
    assert!(start.elapsed() < Duration::from_secs(3));
    drop(streams);
}

#[test]
fn elastic_agent_drains_during_sse() {
    let f = Fleet::new();
    f.elastic("");
    let (_master, url, a) = f.router();
    let chat = |v| post_json(&a, &url, CHAT, "client", v);
    let route = || data(chat(json!({"model":"qwen4","prompt":"same"})))["node"].clone();
    assert_eq!(route(), "a");
    let mut agent = f.join(&url);
    let status = || get_json(&a, &url, STATUS);
    wait(|| status()["nodes"][1]["state"] == "online");
    assert_eq!(route(), "b");
    let models = || {
        get_json(&a, &url, "/v1/models")
            .to_string()
            .contains("minicpm5")
    };
    assert!(models());
    let live = |cmd: &[&str]| {
        let o = Command::new(OXE)
            .current_dir(f.dir.path())
            .arg("cluster")
            .args(cmd)
            .args(["--master", &url, "--api-key-file", "client.key", "--json"])
            .output()
            .unwrap();
        assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
        serde_json::from_slice::<Value>(&o.stdout).unwrap()
    };
    assert_eq!(live(&["status"])["nodes"][1]["origin"], "dynamic");
    let mut stream = chat(json!({"model":"minicpm5","stream":true,"pause":true}))
        .into_body()
        .into_reader();
    let mut ready = [0; 9];
    stream.read_exact(&mut ready).unwrap();
    assert_eq!(&ready, b": ready\n\n");
    kill(Pid::from_raw(agent.0.id() as i32), Signal::SIGTERM).unwrap();
    wait(|| status()["nodes"][1]["state"] == "draining");
    assert_eq!(status()["nodes"][1]["in_flight"], 1);
    assert_eq!(route(), "a");
    assert!(!models());
    assert_eq!(
        live(&["plan", "minicpm5"])["plan"]["when_awake"][0]["name"],
        "laptop"
    );
    assert_eq!(chat(json!({"model":"minicpm5"})).status(), 503);
    fs::write(f.dir.path().join("finish"), "").unwrap();
    let mut rest = String::new();
    stream.read_to_string(&mut rest).unwrap();
    assert_eq!(rest, "data: second\n\ndata: [DONE]\n\n");
    wait(|| agent.0.try_wait().unwrap().is_some());
    assert!(agent.0.wait().unwrap().success());
    assert_eq!(status()["total"], 1);
}
#[test]
fn sleep_expiry_wake_and_local_health() {
    let f = Fleet::new();
    f.elastic("");
    let (_master, url, a) = f.router();
    let status = || get_json(&a, &url, STATUS);
    let chat = |m: &str| post_json(&a, &url, CHAT, "client", json!({"model":m}));
    let route = || data(chat("qwen4"))["node"].clone();
    let mut agent = f.join(&url);
    wait(|| status()["nodes"][1]["state"] == "online");
    assert_eq!(route(), "b");
    // Stop only the agent. A reachable HTTP worker must still lose its lease.
    let pid = Pid::from_raw(agent.0.id() as i32);
    kill(pid, Signal::SIGSTOP).unwrap();
    std::thread::sleep(Duration::from_secs(11));
    let expired = status();
    let failed_over = route();
    let unavailable = chat("minicpm5").status();
    kill(pid, Signal::SIGCONT).unwrap();
    assert_eq!(expired["nodes"][1]["state"], "expired");
    assert_eq!(failed_over, "a");
    assert_eq!(unavailable, 503);
    wait(|| status()["nodes"][1]["state"] == "online");
    assert_eq!(route(), "b");
    let sick = f.dir.path().join("sick");
    fs::write(&sick, "").unwrap();
    wait(|| status()["total"] == 1);
    assert_eq!(route(), "a");
    fs::remove_file(sick).unwrap();
    wait(|| route() == "b");
    agent.stop();
}
#[test]
fn explicit_fallback_and_strict_unavailability() {
    let f = Fleet::new();
    for enabled in [false, true] {
        f.elastic(if enabled {
            "[fallbacks]\nminicpm5=['missing','qwen4']\nlarge='qwen4'"
        } else {
            ""
        });
        let (_master, url, a) = f.router();
        let _agent = f.join(&url);
        wait(|| get_json(&a, &url, STATUS)["nodes"][1]["state"] == "online");
        let request = |model: &str| {
            post_json(
                &a,
                &url,
                CHAT,
                "client",
                json!({"model":model,"prompt":{"model":"minicpm5"}}),
            )
        };
        assert_eq!(data(request("minicpm5"))["node"], "b");
        data(post_json(
            &a,
            &url,
            "/_cluster/nodes/drain",
            "membership",
            json!({"name":"laptop"}),
        ));
        let mut r = request("minicpm5");
        if enabled {
            assert_eq!(r.headers()["x-oxe-fallback-from"], "minicpm5");
            assert_eq!(r.headers()["x-oxe-fallback-model"], "qwen4");
            assert_eq!(
                data(r)["body"],
                json!({"model":"qwen4","prompt":{"model":"minicpm5"}})
            );
            assert_eq!(data(request("large"))["node"], "a");
        } else {
            assert_eq!(r.status(), 503);
            assert!(r.body_mut().read_to_string().unwrap().contains("laptop"));
        }
    }
}

#[test]
fn master_restart_and_static_wake() {
    let f = Fleet::new();
    let sick = f.dir.path().join("sick");
    fs::write(&sick, "").unwrap();
    let (mut master, url, a) = f.router();
    assert_eq!(get_json(&a, &url, STATUS)["nodes"][1]["state"], "offline");
    fs::remove_file(&sick).unwrap();
    wait(|| get_json(&a, &url, STATUS)["nodes"][1]["state"] == "online");
    master.stop();

    f.elastic("");
    let (mut master, url, a) = f.router();
    let mut agent = f.join(&url);
    wait(|| get_json(&a, &url, STATUS)["nodes"][1]["state"] == "online");
    master.stop();
    let (_new_master, url, a) = f.router_at(url.strip_prefix("http://").unwrap().parse().unwrap());
    wait(|| get_json(&a, &url, STATUS)["nodes"][1]["state"] == "online");
    kill(Pid::from_raw(agent.0.id() as i32), Signal::SIGINT).unwrap();
    wait(|| agent.0.try_wait().unwrap().is_some());
    assert!(agent.0.wait().unwrap().success());
    assert_eq!(get_json(&a, &url, STATUS)["total"], 1);
}

fn mesh_command(dir: &std::path::Path, key: &str) -> Command {
    let mut cmd = Command::new(OXE);
    cmd.current_dir(dir)
        .env("XDG_CONFIG_HOME", dir)
        .env("OXE_CLUSTER_IROH_LOCAL", "1")
        .env_remove("OXE_CLUSTER_GATE_URL")
        .env_remove("OXE_CLUSTER_RELAY_URL")
        .env_remove("OXE_CLUSTER_JOIN_KEY_FILE")
        .arg("cluster")
        .env("OXE_CLUSTER_IROH_KEY", key);
    cmd
}

fn mesh_id(dir: &std::path::Path, key: &str) -> String {
    let out = mesh_command(dir, key).arg("id").output().unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap().trim().to_string()
}

#[test]
fn iroh_identity_is_private_and_stable() {
    use std::os::unix::fs::{symlink, PermissionsExt};
    let dir = tempfile::tempdir().unwrap();
    let dir = dir.path();
    let ids = std::thread::scope(|scope| {
        let children: Vec<_> = (0..6)
            .map(|_| scope.spawn(|| mesh_id(dir, "identity")))
            .collect();
        children
            .into_iter()
            .map(|c| c.join().unwrap())
            .collect::<Vec<_>>()
    });
    let path = dir.join("identity");
    assert_eq!(
        fs::metadata(&path).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let key = iroh::SecretKey::from_bytes(&fs::read(&path).unwrap().try_into().unwrap());
    assert!(ids.iter().all(|s| *s == format!("oxe://{}", key.public())));
    assert_eq!(mesh_id(dir, "identity"), ids[0]);
    for (flags, scheme) in [
        (["--relay", "ox"], "oxe"),
        (["--relay", "public"], "iroh"),
        (["--relay-url", "https://relay-hel1.oxstack.eu/"], "oxe"),
        (["--relay-url", "https://relay.example.org"], "iroh"),
    ] {
        let result = mesh_command(dir, "identity")
            .arg("id")
            .args(flags)
            .output()
            .unwrap();
        assert_eq!(
            String::from_utf8(result.stdout).unwrap().trim(),
            format!("{scheme}://{}", key.public())
        );
    }
    for flags in [
        ["--relay", "unknown"],
        ["--relay-url", "http://relay.example.org"],
    ] {
        assert!(!mesh_command(dir, "identity")
            .arg("id")
            .args(flags)
            .output()
            .unwrap()
            .status
            .success());
    }
    let from_env = mesh_command(dir, "identity")
        .env("OXE_CLUSTER_RELAY_URL", "https://custom.example.org")
        .arg("id")
        .output()
        .unwrap();
    assert_eq!(
        String::from_utf8(from_env.stdout).unwrap().trim(),
        format!("iroh://{}", key.public())
    );
    symlink(&path, dir.join("link")).unwrap();
    assert!(!mesh_command(dir, "link")
        .arg("id")
        .output()
        .unwrap()
        .status
        .success());
    fs::set_permissions(path, fs::Permissions::from_mode(0o644)).unwrap();
    assert!(!mesh_command(dir, "identity")
        .arg("id")
        .output()
        .unwrap()
        .status
        .success());
}

#[test]
fn iroh_membership_routing_and_drain() {
    use std::os::unix::fs::PermissionsExt;
    let f = Fleet::new();
    f.elastic("");
    let dir = f.dir.path();
    let master = mesh_id(dir, "master.id");
    let worker = mesh_id(dir, "worker.id");
    let addr = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let _router = Process(
        mesh_command(dir, "master.id")
            .args([
                "serve",
                "--iroh",
                "--listen",
                &addr.to_string(),
                "--api-key-file",
                "client.key",
                "--join-key-file",
                "join.key",
                "--config",
                "cluster.toml",
            ])
            .spawn()
            .unwrap(),
    );
    let url = format!("http://{addr}");
    let a = ureq::Agent::config_builder()
        .proxy(None)
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(5)))
        .build()
        .new_agent();
    wait(|| {
        a.get(format!("{url}/health"))
            .header("authorization", "Bearer client")
            .call()
            .is_ok_and(|r| r.status() == 200)
    });
    let status = || get_json(&a, &url, STATUS);
    assert_eq!(status()["iroh_origin"], master);
    let mut agent = Process(
        mesh_command(dir, "worker.id")
            .args([
                "join",
                "--iroh",
                "--master",
                &master,
                "--local",
                &format!("http://127.0.0.1:{}", f.b_port),
                "--worker-key-file",
                "node.key",
                "--join-key-file",
                "join.key",
                "--name",
                "laptop",
                "--heartbeat-secs",
                "1",
            ])
            .spawn()
            .unwrap(),
    );
    wait(|| status()["nodes"][1]["state"] == "online");
    let out = mesh_command(dir, "client.id")
        .args([
            "status",
            "--master",
            &master,
            "--api-key-file",
            "client.key",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report = serde_json::from_slice::<Value>(&out.stdout).unwrap();
    assert_eq!(report["nodes"][1]["iroh_origin"], worker);
    assert_eq!(report["nodes"][1]["transport"], "direct");
    assert!(report["nodes"][1]["models"]
        .to_string()
        .contains("minicpm5"));
    let legacy = master.replace("oxe://", "iroh://");
    assert!(mesh_command(dir, "client.id")
        .args([
            "status",
            "--master",
            &legacy,
            "--relay",
            "public",
            "--api-key-file",
            "client.key"
        ])
        .output()
        .unwrap()
        .status
        .success());
    let file = dir.join("oxe/iroh-addrs.json");
    assert_eq!(
        fs::metadata(&file).unwrap().permissions().mode() & 0o777,
        0o600
    );
    let hints: Vec<iroh::EndpointAddr> = serde_json::from_slice(&fs::read(file).unwrap()).unwrap();
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    rt.block_on(check_quic_peers(&hints, &worker, &master, addr));
    let chat = |v| {
        post_json(&a, &url, CHAT, "client", v)
            .into_body()
            .into_reader()
    };
    let mut stream = chat(json!({"model":"minicpm5","stream":true,"hold":true}));
    let mut ready = [0; 9];
    stream.read_exact(&mut ready).unwrap();
    drop(stream);
    wait(|| dir.join("closed").exists());
    let mut stream = chat(json!({"model":"minicpm5","stream":true,"pause":true}));
    stream.read_exact(&mut ready).unwrap();
    assert_eq!(&ready, b": ready\n\n");
    kill(Pid::from_raw(agent.0.id() as i32), Signal::SIGTERM).unwrap();
    wait(|| status()["nodes"][1]["state"] == "draining");
    assert_eq!(status()["nodes"][1]["in_flight"], 1);
    fs::write(dir.join("finish"), "").unwrap();
    let mut rest = String::new();
    stream.read_to_string(&mut rest).unwrap();
    assert_eq!(rest, "data: second\n\ndata: [DONE]\n\n");
    wait(|| agent.0.try_wait().unwrap().is_some());
    assert!(agent.0.wait().unwrap().success());
    assert_eq!(status()["total"], 1);
}

#[test]
fn iroh_worker_with_http_registration_and_static_probe() {
    let f = Fleet::new();
    f.elastic("");
    let dir = f.dir.path();
    fs::write(dir.join("keyless"), "").unwrap();
    let master = mesh_id(dir, "router.id");
    let worker = mesh_id(dir, "worker.id");
    let http = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    let _router = Process(
        mesh_command(dir, "router.id")
            .args([
                "serve",
                "--listen",
                &http.to_string(),
                "--config",
                "cluster.toml",
                "--join-key-file",
                "join.key",
            ])
            .env_remove("OXE_API_KEY_FILE")
            .spawn()
            .unwrap(),
    );
    let url = format!("http://{http}");
    let a = ureq::Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(Duration::from_secs(3)))
        .build()
        .new_agent();
    wait(|| a.get(format!("{url}/health")).call().is_ok());
    let host = format!("127.0.0.1:{}", f.b_port);
    let mut join = mesh_command(dir, "worker.id");
    join.args([
        "join",
        "--master",
        &url,
        "--iroh",
        "--join-key-file",
        "join.key",
        "--local",
        &format!("http://{host}"),
    ]);
    assert!(!join.output().unwrap().status.success());
    join.args(["--allow-peer", &master]);
    let mut agent = Process(join.spawn().unwrap());
    let online = |expected: &str| {
        get_json(&a, &url, STATUS)["nodes"]
            .as_array()
            .unwrap()
            .iter()
            .any(|r| r["iroh_origin"] == expected && r["healthy"] == true)
    };
    wait(|| online(&worker));
    let report = |args: &[&str]| {
        let out = mesh_command(dir, "router.id")
            .args(args)
            .arg("--json")
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
        serde_json::from_slice::<Value>(&out.stdout).unwrap()
    };
    assert_eq!(
        report(&["probe", "--nodes", &format!("{worker}={host}")])["healthy"],
        1
    );
    fs::write(
        dir.join("static.toml"),
        format!("[nodes.roamer]\nurl='{worker}'\nhost='{host}'\n"),
    )
    .unwrap();
    assert_eq!(
        report(&["plan", "minicpm5", "--config", "static.toml"])["plan"]["primary"],
        "roamer"
    );
    let legacy = worker.replace("oxe://", "iroh://");
    assert_eq!(
        report(&["probe", "--nodes", &format!("{legacy}={host}")])["healthy"],
        1
    );
    agent.stop();
    assert!(!online(&worker));
    // Rejoin with the same key while the gate is down.
    let offline = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap();
    join.env("OXE_CLUSTER_GATE_URL", format!("http://{offline}"));
    let _agent = Process(join.spawn().unwrap());
    wait(|| online(&legacy));
}

async fn check_quic_peers(
    hints: &[iroh::EndpointAddr],
    worker: &str,
    master: &str,
    addr: std::net::SocketAddr,
) {
    let ep = iroh::Endpoint::builder(iroh::endpoint::presets::Minimal)
        .relay_mode(iroh::RelayMode::Disabled)
        .clear_ip_transports()
        .bind_addr("127.0.0.1:0")
        .unwrap()
        .bind()
        .await
        .unwrap();
    let hint = |origin: &str| {
        hints
            .iter()
            .find(|a| origin.split_once("://").unwrap().1 == a.id.to_string())
            .unwrap()
            .clone()
    };
    let conn = ep.connect(hint(worker), b"oxe/cluster/1").await.unwrap();
    let reason = tokio::time::timeout(Duration::from_secs(2), conn.closed())
        .await
        .unwrap();
    assert!(reason.to_string().contains("UNPAIRED"), "{reason}");

    let conn = ep.connect(hint(master), b"oxe/cluster/1").await.unwrap();
    for (path, stream) in [
        (CHAT, false),
        ("/v1/messages", false),
        (CHAT, true),
        ("/v1/messages", true),
    ] {
        let (mut send, mut recv) = conn.open_bi().await.unwrap();
        let body = json!({"model":"minicpm5","stream":stream}).to_string();
        let size = body.len();
        let request = format!(
                "POST {path} HTTP/1.1\r\nHost: {addr}\r\nAuthorization: Bearer client\r\nContent-Length: {size}\r\n\r\n{body}"
            );
        send.write_all(request.as_bytes()).await.unwrap();
        send.finish().unwrap();
        let reply = tokio::time::timeout(Duration::from_secs(4), recv.read_to_end(16384))
            .await
            .unwrap()
            .unwrap();
        let reply = String::from_utf8(reply).unwrap();
        if stream {
            let end = if path == CHAT {
                "data: [DONE]"
            } else {
                "event: message_stop"
            };
            assert!(reply.contains(": ready") && reply.contains(end), "{reply}");
        } else {
            assert!(
                reply.contains(r#""node": "b""#) && reply.contains(path),
                "{reply}"
            );
        }
    }
}

#[test]
fn helsinki_gate_enrollment_cache_renewal_and_fallback() {
    const GATE: &str = r#"
from http.server import HTTPServer, BaseHTTPRequestHandler
import base64, json, pathlib, time
class Gate(BaseHTTPRequestHandler):
    def log_message(self,*args): pass
    def do_POST(self):
        assert self.path == "/v1/enroll"
        assert self.headers.get_content_type() == "application/json"
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        assert set(body) == {"app","endpointId","issuedAt","signature"}
        assert body["app"] == "oxe"
        assert abs(body["issuedAt"] - time.time_ns() // 1000000) < 10000
        sig = base64.urlsafe_b64decode(body["signature"] + "==")
        assert base64.urlsafe_b64encode(sig).decode().rstrip("=") == body["signature"]
        body["decoded"] = list(sig)
        with open("requests", "a") as log: print(json.dumps(body), file=log)
        code = int(pathlib.Path("code").read_text())
        self.send_response(code)
        self.end_headers()
        self.wfile.write(json.dumps(dict(status="admitted", admittedUntil=body["issuedAt"]+2592000000)).encode())
server = HTTPServer(("127.0.0.1",0), Gate)
print(server.server_port,flush=True)
server.serve_forever()
"#;
    let f = Fleet::new();
    let dir = f.dir.path();
    let mut gate = Process(
        Command::new("python3")
            .args(["-I", "-c", GATE])
            .current_dir(dir)
            .stdout(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    let mut port = String::new();
    BufReader::new(gate.0.stdout.take().unwrap())
        .read_line(&mut port)
        .unwrap();
    let gate_url = format!("http://127.0.0.1:{}", port.trim());
    let agent = ureq::Agent::config_builder()
        .proxy(None)
        .timeout_global(Some(Duration::from_secs(1)))
        .build()
        .new_agent();
    let start = |key: &str, flags: &[&str]| {
        let addr = TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap();
        let router = Process(
            mesh_command(dir, key)
                .env("OXE_CLUSTER_GATE_URL", &gate_url)
                .args([
                    "serve",
                    "--iroh",
                    "--listen",
                    &addr.to_string(),
                    "--api-key-file",
                    "client.key",
                    "--config",
                    "cluster.toml",
                ])
                .args(flags)
                .spawn()
                .unwrap(),
        );
        let url = format!("http://{addr}");
        wait(|| {
            agent
                .get(format!("{url}/health"))
                .header("authorization", "Bearer client")
                .call()
                .is_ok()
        });
        (
            router,
            get_json(&agent, &url, STATUS)["iroh_origin"]
                .as_str()
                .unwrap()
                .to_owned(),
        )
    };
    let requests = || {
        fs::read_to_string(dir.join("requests"))
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str::<Value>(line).unwrap())
            .collect::<Vec<_>>()
    };
    fs::write(dir.join("code"), "200").unwrap();
    let origin = mesh_id(dir, "listener");
    let (router, advertised) = start("listener", &[]);
    assert_eq!(advertised, origin);
    let req = &requests()[0];
    let id = origin.strip_prefix("oxe://").unwrap();
    assert_eq!(req["endpointId"], id);
    let issued = req["issuedAt"].as_i64().unwrap();
    let signature: Vec<u8> = serde_json::from_value(req["decoded"].clone()).unwrap();
    id.parse::<iroh::EndpointId>()
        .unwrap()
        .verify(
            format!("ox-relay-gate/enroll/1\noxe\n{id}\n{issued}").as_bytes(),
            &iroh::Signature::from_bytes(&signature.try_into().unwrap()),
        )
        .unwrap();
    let cache = dir.join(format!("oxe/iroh-admission-{id}.json"));
    let mut state: Value = serde_json::from_slice(&fs::read(&cache).unwrap()).unwrap();
    assert_eq!(state["admittedUntil"], issued + 2_592_000_000);
    let status = |master: &str| {
        assert!(mesh_command(dir, "client")
            .env("OXE_CLUSTER_GATE_URL", &gate_url)
            .args([
                "status",
                "--master",
                master,
                "--api-key-file",
                "client.key",
                "--json"
            ])
            .output()
            .unwrap()
            .status
            .success());
    };
    status(&origin.replace("oxe://", "iroh://"));
    assert_eq!(requests().len(), 1);
    status(&origin);
    status(&origin);
    assert_eq!(requests().len(), 2);
    drop(router);
    assert_eq!(start("listener", &["--relay", "ox"]).1, origin);
    assert_eq!(requests().len(), 2);
    state["admittedUntil"] = json!(issued + 3_600_000);
    fs::write(cache, state.to_string()).unwrap();
    assert_eq!(
        start(
            "listener",
            &["--relay-url", "https://relay-hel1.oxstack.eu"]
        )
        .1,
        origin
    );
    assert_eq!(requests().len(), 3);
    assert!(start("public", &["--relay", "public"])
        .1
        .starts_with("iroh://"));
    assert_eq!(requests().len(), 3);
    for code in ["429", "500"] {
        fs::write(dir.join("code"), code).unwrap();
        assert!(start(code, &[]).1.starts_with("iroh://"));
    }
    assert_eq!(requests().len(), 5);
    gate.stop();
    assert!(start("offline", &[]).1.starts_with("iroh://"));
}

fn fleet_post(agent: &ureq::Agent, url: &str, path: &str, body: Value) -> Value {
    serde_json::from_str(
        &agent
            .post(format!("{url}/v1/{path}"))
            .header("authorization", "Bearer client")
            .send(body.to_string().as_bytes())
            .unwrap()
            .body_mut()
            .read_to_string()
            .unwrap(),
    )
    .unwrap()
}

#[test]
fn longer_prefix_beats_priority_until_busy_or_evicted() {
    let f = Fleet::new();
    let touch = |file: &str| fs::write(f.dir.path().join(file), "").unwrap();
    touch("prefix");
    let (_router, url, agent) = f.router();
    let status = || get_json(&agent, &url, "/_cluster/status");
    let route = || {
        fleet_post(
            &agent,
            &url,
            "messages",
            json!({"model":"qwen4","messages":[{"content":"x".repeat(18000)}]}),
        )["node"]
            .clone()
    };
    assert_eq!(route(), "b");
    assert!(!status().to_string().contains("xxxxxxxxxx"));
    touch("queue");
    wait(|| status()["nodes"][1]["queued_requests"] == 1);
    assert_eq!(route(), "a");
    touch("evict");
    fs::remove_file(f.dir.path().join("queue")).unwrap();
    wait(|| {
        status()["nodes"][1]["prefix"].is_null() && status()["nodes"][1]["queued_requests"] == 0
    });
    assert_eq!(route(), "a");
}

#[test]
fn measured_mesh_status_and_helper_failure() {
    let f = Fleet::new();
    let touch = |file: &str| fs::write(f.dir.path().join(file), "").unwrap();
    touch("mesh");
    let (_router, url, agent) = f.router();
    let status = || get_json(&agent, &url, "/_cluster/status")["shared_prefill"].clone();
    let run = |n: usize| {
        fleet_post(
            &agent,
            &url,
            "completions",
            json!({"model":"qwen4","prompt":vec![1;n],"temperature":0,"max_tokens":1}),
        )
    };
    assert_eq!(run(32)["token"], 42);
    assert_eq!(status()["last_decision"], "local");
    std::thread::scope(|s| {
        let request = s.spawn(|| run(4096));
        wait(|| status()["last_decision"] == "streaming");
        let live = status();
        assert_eq!(live["active_transfers"], 1);
        assert_eq!(live["helper_node"], "b");
        assert_eq!(live["decode_node"], "a");
        assert!(live["predicted_ttft_saving_ms"].as_f64().unwrap() > 0.);
        touch("release");
        assert_eq!(request.join().unwrap()["token"], 42);
    });
    assert_eq!(status()["last_decision"], "shared");
    touch("drop");
    assert_eq!(run(4096), json!({"node":"a","token":42}));
    assert_eq!(status()["last_decision"], "fallback");
    assert_eq!(status()["active_transfers"], 0);
    touch("slow");
    wait(|| {
        get_json(&agent, &url, "/_cluster/status")["nodes"][1]["link_mbps"]
            .as_f64()
            .is_some_and(|v| v < 3.)
    });
    assert_eq!(run(4096)["token"], 42);
    assert_eq!(status()["last_decision"], "local");
}

#[test]
fn off_skips_probes_and_transfer() {
    let f = Fleet::new();
    for file in ["mesh", "off"] {
        fs::write(f.dir.path().join(file), "").unwrap();
    }
    let (_router, url, agent) = f.router();
    let result = fleet_post(
        &agent,
        &url,
        "completions",
        json!({"model":"qwen4","prompt":vec![1;4096],"temperature":0,"max_tokens":1}),
    );
    assert_eq!(result["token"], 42);
    let status = get_json(&agent, &url, "/_cluster/status");
    assert_eq!(status["shared_prefill"]["policy"], "off");
    assert_eq!(status["shared_prefill"]["enabled"], false);
    assert_eq!(status["shared_prefill"]["last_decision"], "local");
    assert!(status["nodes"][1]["link_mbps"].is_null());
}
