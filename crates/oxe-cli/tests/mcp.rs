use base64::{engine::general_purpose::STANDARD, Engine};
use serde_json::{json, Value};
use std::{
    fs,
    io::{BufRead, BufReader, Read, Write},
    net::TcpListener,
    process::{Command, Stdio},
};

fn mcp() -> Command {
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_oxe"));
    cmd.arg("mcp");
    cmd
}

#[test]
fn rejects_remote_and_prints_config_without_writing() {
    for url in [
        "http://10.0.0.1:8090",
        "http://127.0.0.1:8090@external.org",
        "https://example.com:80",
        "http://localhost:80/evil",
    ] {
        assert!(!mcp()
            .args(["--endpoint", url])
            .output()
            .unwrap()
            .status
            .success());
    }
    let dir = tempfile::tempdir().unwrap();
    let config = |client| {
        let out = mcp()
            .current_dir(dir.path())
            .env("HOME", dir.path())
            .args(["print-config", "--client", client])
            .output()
            .unwrap();
        assert!(out.status.success());
        String::from_utf8(out.stdout).unwrap()
    };
    let claude: Value = serde_json::from_str(&config("claude")).unwrap();
    assert_eq!(claude["mcpServers"]["oxe"]["args"], json!(["mcp"]));
    let codex = config("codex").parse::<toml_edit::DocumentMut>().unwrap();
    assert_eq!(codex["mcp_servers"]["oxe"]["command"].as_str(), Some("oxe"));
    assert_eq!(fs::read_dir(dir.path()).unwrap().count(), 0);
}

static PNG: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(|| fixture_png(1024));
static PREVIEW: std::sync::LazyLock<Vec<u8>> = std::sync::LazyLock::new(|| fixture_png(512));
fn fixture_png(width: u32) -> Vec<u8> {
    let mut buf = std::io::Cursor::new(Vec::new());
    image::RgbImage::new(width, width / 2)
        .write_to(&mut buf, image::ImageFormat::Png)
        .unwrap();
    buf.into_inner()
}
const WAV: &[u8] = b"RIFF\x04\0\0\0WAVE";

fn mock(listener: TcpListener) {
    for expected in [
        "/v1/models",
        "/_control/v1/models",
        "/v1/models",
        "/v1/images/prompt",
        "/v1/images/generations",
        "/v1/images/edits",
        "/v1/images/edits",
        "/v1/audio/speech",
        "/v1/audio/speech",
        "/v1/models",
        "/v1/chat/completions",
        "/v1/models",
        "/v1/chat/completions",
        "/v1/models",
    ] {
        let (mut stream, _) = listener.accept().unwrap();
        let mut reader = BufReader::new(&stream);
        let mut lines = reader.by_ref().lines().map(|l| l.unwrap());
        let request = lines.next().unwrap();
        let len = lines
            .take_while(|l| !l.is_empty())
            .filter_map(|l| {
                l.to_lowercase()
                    .strip_prefix("content-length: ")
                    .map(|s| s.parse::<usize>().unwrap())
            })
            .last()
            .unwrap_or_default();
        let mut body = vec![0; len];
        reader.read_exact(&mut body).unwrap();
        let method = if len == 0 { "GET" } else { "POST" };
        assert_eq!(request, format!("{method} {expected} HTTP/1.1"));
        let a: Value = if len == 0 {
            Value::Null
        } else {
            serde_json::from_slice(&body).unwrap()
        };
        let response=match expected{
            "/v1/images/prompt"=>json!({"data":[{"revised_prompt":"ok"}]}).to_string().into_bytes(),
            "/v1/models"=>json!({"data":[{"id":"art","kind":"image","capabilities":{"max_references":4}},{"id":"chat","base_id":"chat","mode":"strict","kind":"text"},{"id":"other","base_id":"chat","mode":"fast","kind":"text"}]}).to_string().into_bytes(),
            "/_control/v1/models"=>json!({"installed":[{"id":"chat","fit":"fits_comfortably"},
                {"id":"hidden","base_id":"hidden","kind":"text","advertised":false}]}).to_string().into_bytes(),
            "/v1/images/generations"|"/v1/images/edits"=>{
                if expected.ends_with("edits"){
                    if a["snapback"]==false{
                        assert_eq!(a["image"],json!([STANDARD.encode(&*PNG),STANDARD.encode(&*PNG)]));
                        assert_eq!(a["steps"],8);
                    }else{assert_eq!(a["image"],json!([STANDARD.encode(&*PNG)]));}
                }else{
                    assert_eq!(a["model"],"klein:turbo");
                    assert_eq!(a["seed"],7);
                    assert_eq!(a["size"],"512x512");
                }
                if a["stream"] == true {
                    assert!(a["mask"].is_string());
                    let preview=json!({"type":"image_edit.partial_image","b64_json":STANDARD.encode(&*PREVIEW)});
                    let reply=json!({"type":"image_edit.completed","b64_json":STANDARD.encode(&*PNG),"oxe":{"seed":7}});
                    format!("data: {preview}\n\ndata: {reply}\n\n").into_bytes()
                } else {
                    json!({"data":[{"b64_json":STANDARD.encode(&*PNG)}],"oxe":{"seed":7}}).to_string().into_bytes()
                }
            }
            "/v1/audio/speech"=>if a["response_format"]=="wav"{WAV.to_vec()}else{vec![1,2]},
            _=>{
                assert_eq!(a["model"],"chat");
                assert_eq!(a["messages"][0]["content"],"hi");
                json!({"choices":[{"message":{"content":"hello"}}]}).to_string().into_bytes()
            }
        };
        write!(
            stream,
            "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
            response.len()
        )
        .unwrap();
        stream.write_all(&response).unwrap();
    }
}

#[test]
fn stdio_tool_session() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let worker = std::thread::spawn(move || mock(listener));
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path();
    std::os::unix::fs::symlink("a.png", path.join("link.png")).unwrap();
    let mut child = mcp()
        .args(["--endpoint", &url])
        .current_dir(path)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut output = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut rpc = |method: &str, params: Value| {
        writeln!(
            input,
            "{}",
            json!({"jsonrpc":"2.0","id":"one","method":method,"params":params})
        )
        .unwrap();
        let reply: Value = serde_json::from_str(&output.next().unwrap().unwrap()).unwrap();
        let reply = if params["arguments"]["stream"] == true {
            assert_eq!(reply["method"], "notifications/oxe/image_preview");
            assert_eq!(reply["params"]["data"], STANDARD.encode(&*PREVIEW));
            serde_json::from_str(&output.next().unwrap().unwrap()).unwrap()
        } else {
            reply
        };
        assert_eq!(reply["id"], "one");
        if method == "initialize" {
            writeln!(
                input,
                "{}",
                json!({"jsonrpc":"2.0","method":"notifications/initialized"})
            )
            .unwrap();
        }
        reply.get("error").unwrap_or(&reply["result"]).clone()
    };
    assert_eq!(
        rpc("initialize", json!({"protocolVersion":"2025-06-18"}))["protocolVersion"],
        "2025-06-18"
    );
    assert_eq!(rpc("ping", json!({})), json!({}));
    assert_eq!(
        rpc("tools/list", json!({}))["tools"]
            .as_array()
            .unwrap()
            .len(),
        9
    );
    let prompts = rpc("prompts/list", json!({}));
    assert_eq!(prompts["prompts"].as_array().unwrap().len(), 4);
    for p in prompts["prompts"].as_array().unwrap() {
        assert!(
            rpc("prompts/get", json!({"name":p["name"]}))["messages"][0]["content"]["text"]
                .is_string()
        );
    }
    let schema = rpc("tools/list", json!({}));
    for t in schema["tools"].as_array().unwrap() {
        assert_eq!(t["inputSchema"]["additionalProperties"], false);
        if t["name"] == "oxe_edit_image" {
            assert_eq!(t["inputSchema"]["oneOf"].as_array().unwrap().len(), 2)
        }
    }
    let mut call =
        |name: &str, args: Value| rpc("tools/call", json!({"name":name,"arguments":args}));
    let text = |r: Value| {
        assert_eq!(r["isError"], false, "{r}");
        r["content"][0]["text"].as_str().unwrap().to_owned()
    };
    let listed = text(call("oxe_list_models", json!({})));
    assert!(listed.contains("fits_comfortably"));
    assert!(listed.contains("art"));
    assert!(!listed.contains("hidden") && !listed.contains("other"));
    assert_eq!(
        call("oxe_list_image_models", json!({}))["structuredContent"]["data"][0]["id"],
        "art"
    );
    assert_eq!(
        call("oxe_magic_prompt", json!({"model":"art","prompt":"sky"}))["structuredContent"]
            ["data"][0]["revised_prompt"],
        "ok"
    );
    let check = |value: Value, out: &str| {
        let data = &value["structuredContent"];
        assert_eq!(data["output_path"], out);
        assert_eq!(data["width"], 1024);
        assert_eq!(data["preview"]["width"], 768);
        let thumb = &value["content"][1];
        assert_eq!(thumb["mimeType"], "image/png");
        let bytes = STANDARD.decode(thumb["data"].as_str().unwrap()).unwrap();
        let decoded = image::load_from_memory(&bytes).unwrap();
        assert_eq!((decoded.width(), decoded.height()), (768, 384));
        assert_eq!(fs::read(path.join(out)).unwrap(), *PNG);
        text(value)
    };
    let image = check(
        call(
            "oxe_generate_image",
            json!({"model":"klein:turbo","prompt":"sky","seed":7,"size":"512x512","output":"a.png"}),
        ),
        "a.png",
    );
    assert_eq!(
        serde_json::from_str::<Value>(&image).unwrap()["metadata"]["seed"],
        7
    );
    check(
        call(
            "oxe_edit_image",
            json!({"model":"ideogram-46:strict","prompt":"sun","image":"a.png","output":"b.png"}),
        ),
        "b.png",
    );
    assert_eq!(fs::read(path.join("b.png")).unwrap(), *PNG);
    assert_eq!(
        call(
            "inpaint",
            json!({"model":"art:turbo","prompt":"edit","image":"a.png","output":"reject.png"})
        )["code"],
        -32602
    );
    let edit = call(
        "inpaint",
        json!({"model":"art:turbo","stream":true,"mask":"a.png","prompt":"edit","output":"chain.png","images":["b.png","a.png"],"snapback":false,"steps":8,"preview":false}),
    );
    assert_eq!(edit["content"].as_array().unwrap().len(), 1);
    assert_eq!(
        edit["structuredContent"]["images"],
        json!(["b.png", "a.png"])
    );
    assert!(edit["structuredContent"].get("preview").is_none());
    let mut big = fs::File::create(path.join("big.png")).unwrap();
    big.write_all(&PNG).unwrap();
    big.set_len((4 << 20) + 1).unwrap();
    fs::write(path.join("jpeg.png"), b"\xff\xd8\xff").unwrap();
    for mask in ["big.png", "jpeg.png", "mask.jpg"] {
        let result = call(
            "oxe_edit_image",
            json!({
                "model":"art","prompt":"edit","image":"a.png","mask":mask,"output":"reject.png"
            }),
        );
        assert_eq!(result["isError"], true);
        assert_eq!(result["content"][0]["text"], "expected PNG up to 4 MiB");
    }
    big.set_len(11 << 20).unwrap();
    for extra in [
        json!({}),
        json!({"image":"a.png","images":["a.png"]}),
        json!({"images":["big.png","big.png"]}),
        json!({"images":["../a.png"]}),
        json!({"images":[]}),
    ] {
        let mut args = json!({"model":"art","prompt":"edit","output":"reject.png"});
        args.as_object_mut()
            .unwrap()
            .extend(extra.as_object().unwrap().clone());
        assert_eq!(call("oxe_edit_image", args)["isError"], true)
    }
    for format in ["wav", "pcm"] {
        text(call(
            "oxe_speak",
            json!({"model":"s2-pro","input":"hi","format":format,"output":format!("a.{format}")}),
        ));
    }
    assert_eq!(fs::read(path.join("a.wav")).unwrap(), WAV);
    assert_eq!(fs::read(path.join("a.pcm")).unwrap(), [1, 2]);
    assert_eq!(
        text(call(
            "oxe_local_chat",
            json!({"model":"chat","prompt":"hi"})
        )),
        "hello"
    );
    assert_eq!(
        text(call("oxe_chat", json!({"model":"chat","prompt":"hi"}))),
        "hello"
    );
    assert_eq!(
        call("oxe_local_chat", json!({"model":"other","prompt":"hi"}))["isError"],
        true
    );
    assert_eq!(
        call(
            "oxe_speak",
            json!({"model":"s","input":"hi","output":"../escape.wav"})
        )["isError"],
        true
    );
    assert_eq!(
        call(
            "oxe_edit_image",
            json!({"model":"i","prompt":"hi","image":"link.png","output":"c.png"})
        )["isError"],
        true
    );
    for output in ["a.png", "link.png"] {
        let result = call(
            "oxe_generate_image",
            json!({"model":"i","prompt":"hi","output":output}),
        );
        assert!(result["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("new output filename"));
    }
    drop(input);
    assert!(child.wait().unwrap().success());
    worker.join().unwrap();
}

#[test]
fn redirect_is_a_tool_error() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let worker = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        for line in BufReader::new(&stream).lines() {
            if line.unwrap().is_empty() {
                break;
            }
        }
        stream.write_all(b"HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
    });
    let mut child = mcp()
        .args(["--endpoint", &url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(
        child.stdin.take().unwrap(),
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"oxe_list_models"}})
    )
    .unwrap();
    let out = child.wait_with_output().unwrap();
    worker.join().unwrap();
    let reply: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_eq!(reply["result"]["isError"], true);
    assert!(
        reply["result"]["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("redirect"),
        "{reply}"
    );
}

#[test]
fn local_bearer_preserves_http_error() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let key = tempfile::NamedTempFile::new().unwrap();
    fs::write(key.path(), "test-token\n").unwrap();
    let worker = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let headers: Vec<_> = BufReader::new(&stream)
            .lines()
            .map(Result::unwrap)
            .take_while(|s| !s.is_empty())
            .collect();
        assert!(headers
            .iter()
            .any(|h| h.eq_ignore_ascii_case("authorization: bearer test-token")));
        let body = r#"{"error":{"message":"busy, retry later"}}"#;
        write!(stream,"HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",body.len()).unwrap();
    });
    let mut child = mcp()
        .env("OXE_API_KEY_FILE", key.path())
        .args(["--endpoint", &url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    writeln!(
        child.stdin.take().unwrap(),
        "{}",
        json!({"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"oxe_list_models"}})
    )
    .unwrap();
    let out = child.wait_with_output().unwrap();
    worker.join().unwrap();
    assert!(String::from_utf8_lossy(&out.stdout).contains("busy, retry later"));
}

#[test]
fn image_batch_progress_and_workspace() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let worker = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(&stream);
            let len = reader
                .by_ref()
                .lines()
                .map(|l| l.unwrap())
                .take_while(|s| !s.is_empty())
                .filter_map(|s| {
                    s.to_lowercase()
                        .strip_prefix("content-length: ")
                        .map(|n| n.parse::<usize>().unwrap())
                })
                .last()
                .unwrap();
            let mut body = vec![0; len];
            reader.read_exact(&mut body).unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["caption"]["high_level_description"], "sky");
            assert!(body["prompt"].is_null() && body["overwrite"].is_null());
            assert_eq!(body["prompt_seed"], 13);
            assert_eq!(body["quality"], "high");
            assert_eq!(body["partial_images"], 0);
            assert_eq!(body["n"], 2);
            assert_eq!(body["oxe_progress"], true);
            let conditions = json!({"type":"oxe.image.progress","stage":"conditioning"});
            let steps =
                json!({"type":"oxe.image.progress","stage":"denoising","current":6,"total":12});
            let done = json!({"type":"image_generation.completed","b64_json":STANDARD.encode(&*PNG),
                "additional_images":[{"b64_json":STANDARD.encode(&*PREVIEW)}],"oxe":{"steps":12}});
            let data = format!("data: {conditions}\n\ndata: {steps}\n\ndata: {done}\n\n");
            write!(
                stream,
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{data}",
                data.len()
            )
            .unwrap();
        }
    });
    let dir = tempfile::tempdir().unwrap();
    let outside = tempfile::tempdir().unwrap();
    std::os::unix::fs::symlink(outside.path(), dir.path().join("escape")).unwrap();
    let mut child = mcp()
        .current_dir(dir.path())
        .env("OXE_MCP_IMAGE_TIMEOUT_SECS", "45")
        .args(["--endpoint", &url])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .unwrap();
    let mut input = child.stdin.take().unwrap();
    let mut lines = BufReader::new(child.stdout.take().unwrap()).lines();
    let mut call = |out: &str, overwrite: bool, n: usize| {
        let args = json!({"model":"art","caption":{"high_level_description":"sky"},"prompt_seed":13,
             "quality":"high","partial_images":0,"n":n,"output":out,"preview":false,"overwrite":overwrite});
        writeln!(
            input,
            "{}",
            json!({"jsonrpc":"2.0","method":"tools/call","id":7,
          "params":{"name":"oxe_generate_image","_meta":{"progressToken":19},"arguments":args}})
        )
        .unwrap();
        let mut progress = vec![];
        loop {
            let v: Value = serde_json::from_str(&lines.next().unwrap().unwrap()).unwrap();
            if v.get("id").is_some() {
                return (v, progress);
            }
            assert_eq!(v["method"], "notifications/progress");
            assert_eq!(v["params"]["progressToken"], 19);
            assert_eq!(v["params"]["progress"], progress.len() + 1);
            progress.push(v["params"]["message"].as_str().unwrap().to_owned());
        }
    };
    for bad in [
        "escape/file.png",
        "../file.png",
        "/file.png",
        "C:/file.png",
        "a//file.png",
        "sub/../file.png",
        r"sub\file.png",
    ] {
        assert_eq!(call(bad, true, 2).0["result"]["isError"], true, "{bad}");
    }
    assert!(!outside.path().join("file.png").exists());
    let out = "sub/test.png";
    assert!(call(out, false, 5).0["error"]["message"]
        .as_str()
        .unwrap()
        .contains("n must be 1..4"));
    for overwrite in [false, true] {
        let (v, events) = call(out, overwrite, 2);
        assert_eq!(events, ["conditioning", "denoising 6/12"]);
        assert_eq!(
            v["result"]["structuredContent"]["output_paths"],
            json!([out, "sub/test_2.png"])
        );
        assert_eq!(fs::read(dir.path().join(out)).unwrap(), *PNG);
        assert_eq!(
            fs::read(dir.path().join("sub/test_2.png")).unwrap(),
            *PREVIEW
        );
        assert_eq!(call(out, false, 2).0["result"]["isError"], true);
    }
    drop(input);
    assert!(child.wait().unwrap().success());
    worker.join().unwrap();
}
