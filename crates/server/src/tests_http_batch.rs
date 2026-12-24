//! Exercise the real Hyper listener and chunked SSE body, including socket loss.
use crate::{
    engine::{Engine, StubEngine},
    generate::Worker,
    http::{self, Access},
    service::{Config, State},
    tests_echo::synth_tokenizer_padded,
};
use serde_json::{json, Value};
use std::{
    io::{BufRead, BufReader, Read, Write},
    net::TcpStream,
    sync::{atomic::Ordering, Arc, Barrier},
    time::{Duration, Instant},
};

fn start<E: Engine>(engine: E) -> (Arc<State<E>>, u16, tokio::runtime::Runtime) {
    start_with_memo(engine, false)
}

fn start_with_memo<E: Engine>(
    engine: E,
    memo: bool,
) -> (Arc<State<E>>, u16, tokio::runtime::Runtime) {
    let mut w = Worker::new(engine, 4);
    w.ubatch = 64;
    w.msg_split = true;
    w.mtp_sampled = true;
    let cfg = Config {
        model_name: "test".into(),
        model_path: "/test.gguf".into(),
        fast_alias: None,
        chat_opts: chat::ServerChatOptions {
            enable_thinking: false,
            ..Default::default()
        },
        fingerprint: "http-batch".into(),
        slots: false,
        idle_reprefill: false,
        engine_status: None,
    };
    let mut state = State::new(cfg, synth_tokenizer_padded(6), w).unwrap();
    state.memo = memo.then(Default::default);
    let st = Arc::new(state);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(3)
        .enable_all()
        .build()
        .unwrap();
    let l = rt
        .block_on(tokio::net::TcpListener::bind("127.0.0.1:0"))
        .unwrap();
    let port = l.local_addr().unwrap().port();
    rt.spawn(http::serve_with(
        st.clone(),
        l,
        Access {
            port,
            keys: vec![b"test-key".to_vec()],
            extra_hosts: vec![],
        },
    ));
    (st, port, rt)
}

#[derive(Debug, Default, PartialEq)]
struct Output {
    text: String,
    reason: String,
    rows: Vec<Value>,
    finish: String,
}

#[expect(clippy::manual_is_multiple_of)]
fn request(port: u16, i: usize, stream: bool, cancel: bool) -> (Output, Vec<u128>) {
    let body = json!({"model":"test:strict","messages":[
        {"role":"system","content":"x".repeat(530)},
        {"role":"user","content":format!("Test {i}")}],
        "ignore_eos":true,"max_tokens":if cancel {128} else {16+i},
        "temperature":if i%2==0 {0.0} else {0.75},"seed":123+i,"speculative":false,
        "stop":if i==0 {"STOP"} else {"NEVER"},"stream":stream,
        "logprobs":true,"top_logprobs":1})
    .to_string();
    let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
    socket
        .set_read_timeout(Some(Duration::from_secs(120)))
        .unwrap();
    write!(
        socket,
        "POST /v1/chat/completions HTTP/1.1\r\n\
        Host: localhost:{port}\r\nConnection: close\r\n\
        Authorization: Bearer test-key\r\nX-Oxe-Session: cohort\r\n\
        Content-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    )
    .unwrap();
    let mut reader = BufReader::new(socket);
    let mut line = String::new();
    reader.read_line(&mut line).unwrap();
    assert!(line.contains(" 200 "), "{line}");
    let mut chunked = false;
    loop {
        line.clear();
        assert!(reader.read_line(&mut line).unwrap() > 0);
        chunked |= line
            .trim()
            .eq_ignore_ascii_case("transfer-encoding: chunked");
        if line == "\r\n" {
            break;
        }
    }
    let mut out = Output::default();
    let mut gaps = vec![];
    let mut last: Option<Instant> = None;
    loop {
        line.clear();
        if stream {
            assert!(reader.read_line(&mut line).unwrap() > 0, "missing DONE");
            if !line.starts_with("data: ") {
                continue;
            }
            if line.trim() == "data: [DONE]" {
                break;
            }
        } else if chunked {
            let mut bytes = Vec::new();
            loop {
                line.clear();
                reader.read_line(&mut line).unwrap();
                let size = usize::from_str_radix(line.trim(), 16).unwrap();
                if size == 0 {
                    break;
                }
                let start = bytes.len();
                bytes.resize(start + size, 0);
                reader.read_exact(&mut bytes[start..]).unwrap();
                let mut crlf = [0; 2];
                reader.read_exact(&mut crlf).unwrap();
                assert_eq!(&crlf, b"\r\n");
            }
            line = String::from_utf8(bytes).unwrap();
        } else {
            reader.read_to_string(&mut line).unwrap();
        }
        let j: Value = serde_json::from_str(line.trim_start_matches("data: ")).unwrap();
        let c = &j["choices"][0];
        let msg = &c[if stream { "delta" } else { "message" }];
        out.text.push_str(msg["content"].as_str().unwrap_or(""));
        out.reason
            .push_str(msg["reasoning_content"].as_str().unwrap_or(""));
        if let Some(rows) = c["logprobs"]["content"].as_array() {
            if !rows.is_empty() {
                if cancel {
                    return (out, gaps);
                }
                if let Some(prev) = last.replace(Instant::now()) {
                    gaps.push(prev.elapsed().as_micros());
                }
                out.rows.extend_from_slice(rows);
            }
        }
        if let Some(f) = c["finish_reason"].as_str() {
            out.finish = f.into();
        }
        if !stream {
            break;
        }
    }
    assert!(
        !cancel && !out.rows.is_empty() && !out.finish.is_empty(),
        "{out:?}"
    );
    (out, gaps)
}

fn oxe<E: Engine>(worker: &mut Worker<E>) -> &mut crate::oxe_engine::OxeEngine {
    (&mut worker.engine as &mut dyn std::any::Any)
        .downcast_mut()
        .unwrap()
}

fn exercise<E: Engine>(st: &State<E>, port: u16, real: bool) {
    st.fair.set_quantum_ms(0);
    st.batch.set_max_seqs(1);
    let mut states = vec![];
    let refs: Vec<_> = (0..8)
        .map(|i| {
            if real {
                let w = &mut *st.lock_worker();
                w.cache = crate::cache::PrefixCache::new(4);
                w.cache.reset(&mut w.engine);
            }
            let reference = request(port, i, false, false).0;
            if real {
                let mut bytes = Vec::new();
                oxe(&mut st.lock_worker())
                    .core_engine()
                    .write_state(&mut bytes)
                    .unwrap();
                states.push(bytes);
            }
            reference
        })
        .collect();
    if !real {
        assert_eq!(refs[0].finish, "stop");
        assert_eq!(refs[0].text, "0123456789");
        assert_eq!(refs[1].finish, "length");
    }
    for b in [1, 2, 4, 8] {
        st.batch.set_max_seqs(b);
        for mixed in [false, true] {
            // Hold the worker until all HTTP handlers are queued, without
            // adding a test delay to production admission.
            let mut guard = real.then(|| st.lock_worker());
            if let Some(w) = guard.as_deref_mut() {
                w.cache = crate::cache::PrefixCache::new(4);
                w.cache.reset(&mut w.engine);
                oxe(w).reset_http_test();
            }
            st.batch.peak_verified.store(0, Ordering::Relaxed);
            st.batch.forked.store(0, Ordering::Relaxed);
            let barrier = Arc::new(Barrier::new(b + 1));
            let jobs: Vec<_> = (0..b)
                .map(|i| {
                    let bar = barrier.clone();
                    std::thread::spawn(move || {
                        bar.wait();
                        request(port, i, !mixed || i % 2 == 0, mixed && b > 1 && i == 0)
                    })
                })
                .collect();
            barrier.wait();
            let start = Instant::now();
            if real && b > 1 {
                while st.batch.pending_len() != b {
                    assert!(
                        start.elapsed() < Duration::from_secs(10),
                        "HTTP handlers did not enqueue"
                    );
                    std::thread::sleep(Duration::from_millis(1));
                }
            }
            drop(guard);
            let mut n = 0;
            let mut p95 = vec![];
            for (i, job) in jobs.into_iter().enumerate() {
                let (got, mut gaps) = job.join().unwrap();
                if mixed && b > 1 && i == 0 {
                    continue;
                }
                assert_eq!(got, refs[i]);
                n += got.rows.len();
                if !gaps.is_empty() {
                    gaps.sort_unstable();
                    p95.push(gaps[(gaps.len() * 95).div_ceil(100) - 1]);
                }
            }
            if real && b > 1 {
                let mut worker = st.lock_worker();
                let eng = oxe(&mut worker);
                if mixed {
                    assert!(
                        !eng.http_states.as_ref().unwrap().contains_key(&123),
                        "disconnected lane ran to completion"
                    );
                }
                for (i, expected) in states.iter().take(b).enumerate().skip(usize::from(mixed)) {
                    let actual = &eng.http_states.as_ref().unwrap()[&(123 + i as u64)];
                    assert!(
                        actual == expected,
                        "KV mismatch B={b} lane={i} bytes={} expected={}",
                        actual.len(),
                        expected.len()
                    );
                }
                let scans = eng.reset_http_test();
                if !mixed {
                    assert!(scans > 0, "no shared KV attention scan");
                }
            }
            if !mixed {
                eprintln!(
                    "HTTP real={real} B={b} tok/s={:.1} lane_p95_us={p95:?}",
                    n as f64 / start.elapsed().as_secs_f64()
                );
                if real && b > 1 {
                    assert_eq!(st.batch.peak_verified.load(Ordering::Relaxed), b);
                    assert_eq!(st.batch.forked.load(Ordering::Relaxed), b - 1);
                }
            }
        }
    }
}

#[test]
fn http_batch_stream_finalizes_held_bytes() {
    let tok = synth_tokenizer_padded(6);
    for last in ["S", "€"] {
        let script = tok.encode(&format!("012345678901234{last}"), false, true);
        let eng = StubEngine::new(2048, tok.n_vocab(), tok.eos.unwrap(), script);
        let (_st, port, _rt) = start(eng);
        let serial = request(port, 0, false, false).0;
        assert_eq!(
            serial.text,
            if last == "S" {
                "012345678901234S"
            } else {
                "012345678901234�"
            }
        );
        assert_eq!(request(port, 0, true, false).0, serial);
    }
}

#[test]
fn default_http_streams_take_turns_and_match_serial_logprobs() {
    let tok = synth_tokenizer_padded(6);
    let engine = || {
        StubEngine::new(
            2048,
            tok.n_vocab(),
            tok.eos.unwrap(),
            tok.encode(&"0123456789".repeat(16), false, true),
        )
    };
    let (serial, ctrl, _control_rt) = start(engine());
    serial.fair.set_quantum_ms(0);
    let expected = [
        request(ctrl, 80, true, false).0,
        request(ctrl, 1, true, false).0,
    ];

    let mut slow = engine();
    slow.decode_sleep = Duration::from_millis(6);
    let (st, port, _rt) = start(slow);
    st.lock_worker().cache.park_budget = 1 << 20;
    let long = std::thread::spawn(move || request(port, 80, true, false).0);
    let deadline = Instant::now() + Duration::from_secs(10);
    while st.fair.order().is_empty() || st.worker.try_lock().is_ok() {
        assert!(Instant::now() < deadline);
        std::thread::sleep(Duration::from_millis(1));
    }
    let short = request(port, 1, true, false).0;
    assert!(
        !long.is_finished(),
        "short stream should finish during the long one"
    );
    assert_eq!([long.join().unwrap(), short], expected);
    assert_eq!(st.fair.suspended(), 0);
}

#[test]
fn http_batch_stub_fallback() {
    let tok = synth_tokenizer_padded(6);
    let mut eng = StubEngine::new(
        2048,
        tok.n_vocab(),
        tok.eos.unwrap(),
        tok.encode("0123456789STOPabcdefghijklmnopqrstuvwxyz", false, true),
    );
    eng.decode_sleep = Duration::from_millis(1);
    let (st, port, _rt) = start(eng);
    exercise(&st, port, false);
    idle_sample();
}

#[test]
#[cfg_attr(
    not(all(target_arch = "aarch64", target_os = "linux")),
    ignore = "ARM64 Linux kernels"
)]
fn http_batch_minicpm() {
    let dir = std::env::temp_dir().join(format!("oxe-batch-test-http-{}", std::process::id()));
    std::fs::create_dir_all(dir.join("cache")).unwrap();
    let path = dir.join("mini.gguf");
    model::testkit::mini_minicpm5_model_vocab(&path, 272);
    let eng = crate::oxe_engine::OxeEngine::open_cache(
        &path,
        None,
        &[0, 1],
        None,
        64,
        1024,
        0,
        Some(dir.join("cache")),
    )
    .unwrap();
    assert!(eng.multi_slot_max_lanes() >= 8);
    let (st, port, _rt) = start(eng);
    exercise(&st, port, true);
    idle_sample();
    std::fs::remove_dir_all(dir).unwrap();
}

fn idle_sample() {
    #[cfg(target_os = "linux")]
    {
        let ticks = || {
            let stat = std::fs::read_to_string("/proc/self/stat").unwrap();
            stat.rsplit_once(')')
                .unwrap()
                .1
                .split_whitespace()
                .skip(11)
                .take(2)
                .map(|n| n.parse::<u64>().unwrap())
                .sum::<u64>()
        };
        std::thread::sleep(Duration::from_millis(100));
        let start = ticks();
        std::thread::sleep(Duration::from_secs(1));
        eprintln!("idle process ticks in 1s = {}", ticks() - start);
    }
}

#[test]
fn exact_memo_http() {
    let tok = synth_tokenizer_padded(6);
    let eng = StubEngine::new(
        2048,
        tok.n_vocab(),
        tok.eos.unwrap(),
        tok.encode("abcdef", false, true),
    );
    let (_st, port, _rt) = start_with_memo(eng, true);
    let send = |tenant: &str, mode: &str, temp: f64, seed: u64| {
        let body = json!({"prompt":"hello","max_tokens":3,"temperature":temp,"seed":seed,"return_tokens":true}).to_string();
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(socket,"POST /completion HTTP/1.0\r\nHost: localhost:{port}\r\nConnection: close\r\nAuthorization: Bearer test-key\r\nX-Oxe-Mode: {mode}\r\nX-Tenant: {tenant}\r\nContent-Length: {}\r\n\r\n{body}",body.len()).unwrap();
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        assert!(reply.contains(" 200 "), "{reply}");
        serde_json::from_str::<Value>(reply.split_once("\r\n\r\n").unwrap().1).unwrap()
    };
    let first = send("a", "strict", 0., 7);
    let hit = send("a", "strict", 0., 7);
    assert_eq!(first["tokens"], hit["tokens"]);
    assert_eq!(first["content"], hit["content"]);
    assert_eq!(hit["timings"]["resume_src"], "memo", "{hit}");
    for miss in [
        first,
        send("b", "strict", 0., 7),
        send("a", "strict", 0., 8),
        send("a", "strict", 0.5, 7),
        send("a", "strict", 0.5, 7),
        send("a", "fast", 0., 7),
        send("a", "fast", 0., 7),
        send("a", "turbo", 0., 7),
        send("a", "turbo", 0., 7),
    ] {
        assert_ne!(miss["timings"]["resume_src"], "memo", "{miss}");
    }
}

#[test]
fn hibernate_http_keeps_live_tokens_and_rejects_missing_key() {
    let tok = synth_tokenizer_padded(6);
    let mut engine = StubEngine::new(2048, tok.n_vocab(), tok.eos.unwrap(), vec![]);
    engine.prefill(&[1, 2, 3]).unwrap();
    let (state, port, _rt) = start(engine);
    for (auth, status) in [("", "401"), ("Authorization: Bearer test-key\r\n", "200")] {
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(socket,"POST /internal/hibernate HTTP/1.1\r\nHost: localhost:{port}\r\n{auth}Connection: close\r\nContent-Length: 0\r\n\r\n").unwrap();
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        assert!(reply.starts_with(&format!("HTTP/1.1 {status} ")), "{reply}");
        if status == "200" {
            assert!(reply.contains("\"cache_n\":3"));
        }
    }
    let w = state.lock_worker();
    assert_eq!(w.engine.released_accelerators, 1);
    assert_eq!(w.engine.tokens, [1, 2, 3]);
}

#[test]
fn decisions_http_is_bounded_and_private() {
    let tok = synth_tokenizer_padded(6);
    let eng = StubEngine::new(
        2048,
        tok.n_vocab(),
        tok.eos.unwrap(),
        tok.encode("abcdef", false, true),
    );
    let (st, port, _rt) = start(eng);
    let get = |query: &str, status: u16| {
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        write!(socket,"GET /_control/v1/decisions{query} HTTP/1.0\r\nHost: localhost:{port}\r\nConnection: close\r\nAuthorization: Bearer test-key\r\n\r\n").unwrap();
        let mut reply = String::new();
        socket.read_to_string(&mut reply).unwrap();
        assert!(reply.contains(&format!(" {status} ")), "{reply}");
        serde_json::from_str::<Value>(reply.split_once("\r\n\r\n").unwrap().1).unwrap()
    };
    get("?limit=no", 400);
    get("?limit=1&extra=2", 400);
    request(port, 0, false, false);
    request(port, 1, true, false);
    let secret = ["", "home", "private", "secret.gguf"].join("/");
    let manifest = image_flow::images::Manifest::Schnell {
        transformer: secret.clone().into(),
        conditioning: secret.clone().into(),
        vae: secret.clone().into(),
    };
    let mut result = json!({"data":"private-output","oxe":{"prompt":"private-input","stage_cache":[
        {"stage":"dit","hit":false,"backend":secret},{"stage":"vae","hit":false,"backend":"/Users/private"},{"stage":"arbitrary","hit":true}]}});
    crate::decision::attach(
        oxe_core::receipt::RequestClock::start(),
        &st.decisions,
        &mut result,
        &manifest,
        1,
        "turbo",
    );
    let all = get("", 200);
    assert_eq!(all["count"], 3);
    let proxy = crate::decision::DecisionLog::default();
    let mut cursor = 0;
    proxy.ingest(&all, &mut cursor);
    let snapshot = proxy.snapshot(3, 0);
    for (direct, copied) in all["decisions"]
        .as_array()
        .unwrap()
        .iter()
        .zip(snapshot["decisions"].as_array().unwrap())
    {
        let receipt = &direct["receipt"];
        assert_eq!(receipt["status"], "Complete");
        assert!(receipt["ledger"]["wall_ns"].as_u64().unwrap() > 0);
        assert!(receipt["ledger"]["page_faults_minor"].is_u64());
        assert!(receipt[if direct["kind"] == "image" {
            "image_ms"
        } else {
            "tok_per_s"
        }]
        .is_number());
        assert_eq!(receipt, &copied["receipt"]);
    }
    assert_eq!(all["decisions"][0]["kind"], "image");
    assert_eq!(
        all["decisions"][0]["plan_key"],
        result["oxe"]["decision"]["plan_key"]
    );
    for row in &all["decisions"].as_array().unwrap()[1..] {
        assert_eq!(row["kind"], "text");
        assert_eq!(row["mode"], "strict");
        assert_eq!(row["plan_key"].as_str().unwrap().len(), 64);
    }
    for forbidden in [
        "Test 0",
        "Test 1",
        "abcdef",
        "test.gguf",
        "private",
        "arbitrary",
        "secret",
        "/Users/",
        &secret[..6],
    ] {
        assert!(!all.to_string().contains(forbidden), "{forbidden}");
    }
    assert_eq!(get("?limit=0", 200)["count"], 1);
    assert_eq!(get("?limit=2", 200)["count"], 2);
}

#[test]
fn schema_aliases_strict_precedence_and_metrics() {
    let tok = synth_tokenizer_padded(6);
    let eng = StubEngine::new(
        2048,
        tok.n_vocab(),
        tok.eos.unwrap(),
        tok.encode("done", false, true),
    );
    let (st, port, _rt) = start(eng);
    let send = |method: &str, path: &str, body: &str| {
        let mut socket = TcpStream::connect(("127.0.0.1", port)).unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(10)))
            .unwrap();
        write!(socket,"{method} {path} HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\nAuthorization: Bearer test-key\r\nX-Oxe-Mode: fast\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
        let mut response = String::new();
        socket.read_to_string(&mut response).unwrap();
        assert!(response.starts_with("HTTP/1.0 200"), "{response}");
        response
    };
    for path in [
        "/v1/chat/completions",
        "/chat/completions",
        "/v1/completions",
        "/completions",
        "/completion",
    ] {
        let body = json!({"model":"fast-default-model","oxe_mode":"strict","service_tier":"priority","oxe_fast":true,"temperature":0,"messages":[{"role":"user","content":"hi"}],"prompt":"hi","max_tokens":8,"response_format":{"type":"json_schema","json_schema":{"schema":{"type":"string"}}}});
        let response = send("POST", path, &body.to_string());
        let result: Value =
            serde_json::from_str(response.split_once("\r\n\r\n").unwrap().1).unwrap();
        assert_eq!(result["timings"]["mode"], "strict", "{response}");
        if path == "/v1/completions" {
            assert_eq!(result["object"], "text_completion");
            assert!(result["choices"][0]["text"].is_string());
        }
    }
    let _locked = st.lock_worker();
    let metrics = send("GET", "/metrics", "");
    assert!(metrics.contains("text/plain; version=0.0.4"));
    assert!(metrics.contains("oxe_requests_total 5\n"), "{metrics}");
}
