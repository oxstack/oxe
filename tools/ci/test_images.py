"""Run after cargo build --locked -p server -p oxe-cli. Uses no checkpoints."""
import base64
import http.client
import json
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile
import time
import zlib


def stub(path):
    def string(text):
        data = text.encode()
        return struct.pack("<Q", len(data)) + data

    header = b"GGUF" + struct.pack("<IQQ", 3, 0, 6)
    for key, value in [("general.architecture", "llama"), ("tokenizer.ggml.model", "gpt2"),
                       ("tokenizer.ggml.pre", "qwen2")]:
        header += string(key) + struct.pack("<I", 8) + string(value)
    for name, words in [("tokens", ["<unk>", "a", "b", "Ġ", "Ġa", "Ġb", "hello"]), ("merges", [])]:
        header += string("tokenizer.ggml." + name) + struct.pack("<IIQ", 9, 8, len(words))
        header += b"".join(map(string, words))
    header += string("tokenizer.ggml.eos_token_id") + struct.pack("<Ii", 5, 2)
    path.write_bytes(header + bytes(-len(header) % 32))


def request(route, body=None, content="application/json", status=200):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    if isinstance(body, dict):
        body = json.dumps(body)
    connection.request("GET" if body is None else "POST", "/v1/" + route, body, {"Content-Type": content})
    response = connection.getresponse()
    raw = response.read()
    connection.close()
    assert response.status == status, (response.status, raw[:300])
    return json.loads(raw)


def stream_image(target, route, payload, disconnect=False, content="application/json"):
    conn = http.client.HTTPConnection("127.0.0.1", target, timeout=60)
    if isinstance(payload, dict):
        payload = json.dumps(dict(payload, stream=True, oxe_progress=True, partial_images=0))
    conn.request("POST", "/v1/" + route, payload, {"Content-Type": content})
    with conn.getresponse() as response:
        assert response.status == 200, response.status
        assert response.getheader("Content-Type").startswith("text/event-stream")
        events = []
        while line := response.readline():
            name = line.decode().strip().removeprefix("event: ")
            event = json.loads(response.readline().decode().removeprefix("data: "))
            assert event["type"] == name and not response.readline().strip()
            events.append(event)
            if disconnect:
                assert name == "oxe.image.progress"
                conn.close()
                return
    conn.close()
    prefix = "image_edit" if route.endswith("edits") else "image_generation"
    assert any(e["type"] == "oxe.image.progress" for e in events)
    assert events[-1]["type"] == prefix + ".completed"
    return base64.b64decode(events[-1]["b64_json"], validate=True)


def stream_checks(target, job, raw):
    generation = "images/generations"
    assert stream_image(target, generation, job) == raw
    edit = dict(job, image=base64.b64encode(raw).decode())
    assert stream_image(target, "images/edits", edit).startswith(b"\x89PNG")
    stream_image(target, generation, dict(job, steps=32), disconnect=True)
    # A disconnected worker owns the slot until blocking work unwinds.
    for _ in range(100):
        conn = http.client.HTTPConnection("127.0.0.1", target, timeout=30)
        conn.request("POST", "/v1/" + generation, json.dumps(job), {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            status = response.status
            data = response.read()
        conn.close()
        if status == 200:
            assert png(json.loads(data), "fast") == raw
            return
        assert status in (429, 503), status
        time.sleep(0.05)
    raise AssertionError("Image slot did not drain")


def png(result, mode):
    assert result["oxe"]["mode"] == mode
    raw = base64.b64decode(result["data"][0]["b64_json"], validate=True)
    assert raw[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", raw[16:24]) == (256, 256)
    assert zlib.decompress(raw[41:-16])
    return raw


with tempfile.TemporaryDirectory() as home:
    # The system temporary directory can start with a symlink on macOS.
    root = Path(home).resolve()
    stub(root / "stub.gguf")
    (root / "image.json").write_text('{"architecture":"test-fixture"}')
    for arch in ("z-image-turbo", "flux1-schnell", "flux1-dev"):
        companion = "text_encoder" if arch == "z-image-turbo" else "conditioning"
        (root / (arch + ".json")).write_text(json.dumps({
            "architecture": arch, "transformer": str(root / "stub.gguf"),
            companion: str(root / "stub.gguf"), "vae": str(root / "stub.gguf"),
        }))
    (root / "ideogram.json").write_text(json.dumps({
        "architecture": "ideogram-4.6", "transformer": str(root / "stub.gguf"),
        "text_encoder": str(root / "stub.gguf"), "vae": str(root / "stub.gguf"),
        "stats": {"shift": [0] * 128, "scale": [1] * 128},
    }))
    # Sparse file exercises refusal before any attempt to map or parse the model.
    with (root / "oversize").open("wb") as file:
        file.truncate(40 << 30)
    (root / "oom.json").write_text(json.dumps(dict(architecture="flux2-klein",
        transformer=str(root / "stub.gguf"), text_encoder=str(root / "oversize"),
        vae=str(root / "stub.gguf"))))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    config = root / "models.toml"
    config.write_text(f"""
listen="127.0.0.1:{port}"
[models.chat]
kind="llm"
model="{root}/stub.gguf"
arguments=["--engine","stub"]
context_window=4096
max_output=64
[models.chat.allocation_budget]
kv_bytes_per_position=1
scratch_bytes=0
mtp_state_bytes=0
margin_bytes=1048576
[models.oom]
kind="image"
model="{root}/oom.json"
[models.ideogram]
kind="image"
model="{root}/ideogram.json"
[models.reference]
kind="image"
model="{root}/image.json"
fast_mode=false
[models.enabled]
kind="image"
model="{root}/image.json"
fast_mode=true
[models.z-image-turbo]
kind="image"
model="{root}/z-image-turbo.json"
[models.flux1-schnell]
kind="image"
model="{root}/flux1-schnell.json"
[models.flux1-dev]
kind="image"
model="{root}/flux1-dev.json"
[models.art]
kind="image"
model="{root}/image.json"
""")
    process = subprocess.Popen([Path(os.environ.get("CARGO_TARGET_DIR", "target")) / "debug/oxe", "serve", "--config", config],
                               env=dict(os.environ, HOME=str(root), OXE_SERVE_FAKE_MEMORY="1"))
    try:
        for _ in range(100):
            try:
                ids = {m["id"] for m in request("models")["data"]}
                break
            except ConnectionRefusedError:
                time.sleep(0.05)
        caps = next(m["capabilities"] for m in request("models")["data"] if m["id"] == "ideogram")
        assert caps["edit"] and caps["max_references"] == 4 and caps["max_side"] == 4096
        assert "16:9" in caps["presets"]
        assert caps["mask_modes"] == ["alpha", "luma"] and caps["supports_caption_object"]
        assert caps["output_formats"] == ["png", "jpeg"] and caps["max_images"] == 4
        assert caps["streaming"] and caps["step_limits"]["strict"] == [12, 12]
        assert {"art", "art:strict", "art:fast", "art:turbo", "chat"} <= ids
        assert "chat:fast" in ids and "chat:turbo" not in ids
        assert "chat:strict" not in ids and "reference:fast" in ids
        assert {"reference", "reference:strict", "reference:turbo"} <= ids
        # The supervisor must never forward internal child controls.
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("POST", "/internal/hibernate", b"")
        assert conn.getresponse().status == 404
        conn.close()
        chat = {"model": "chat", "prompt": "a", "max_tokens": 1}
        assert request("completions", chat)["timings"]["mode"] == "strict"
        gen = "images/generations"
        edit = "images/edits"
        job = dict(model="art", size="256x256", prompt="blue", steps=1, seed=17)
        request(gen, {"model": "art"}, status=400)
        request(gen, dict(job, size="99999x512"), status=400)
        request(gen, dict(job, model="unknown"), status=404)
        request(gen, dict(job, model="chat"), status=400)
        request(edit, dict(job, image="malformed"), status=400)
        request(gen, dict(job, model="oom"), status=503)
        invalid = request(gen, dict(job, model="ideogram:strict"), status=400)
        assert "requires 12 steps" in invalid["error"]["message"]
        for arch in ("z-image-turbo", "flux1-schnell", "flux1-dev"):
            invalid = request(gen, dict(job, model=arch + ":strict", size="2048x2048"), status=400)
            assert "4096 patches" in invalid["error"]["message"]
        oversized = json.dumps({"high_level_description": "a " * 2200,
                                "compositional_deconstruction": {"background": "a", "elements": []}})
        rejected = request(gen, {"model": "ideogram:strict", "caption": oversized}, status=400)
        assert "2048" in rejected["error"]["message"]
        for route in ("images/prompt", gen):
            over = request(route, {"model": "ideogram", "prompt": "a " * 2400}, status=400)
            assert "framed tokens" in over["error"]["message"] and "2048" in over["error"]["message"]
        for name, bad in (("quality", "wrong"), ("n", -3), ("magic_prompt", True), ("background", "pink")):
            assert name in request(gen, dict(job, **{name: bad}), status=400)["error"]["message"]
        request(gen, dict(job, partial_images=4), status=400)
        request("images/prompt", dict(job, model="ideogram:strict", magic_prompt="off"), status=400)
        unsupported = request("images/prompt", dict(job, model="flux1-dev", magic_prompt="auto"))
        assert unsupported["oxe"]["magic_prompt"]["reason"] == "unsupported"
        cold = request(gen, job)
        raw = png(cold, "fast")
        assert cold["oxe"]["stage_cache"][0]["hit"] is False
        warm = request(gen, dict(job, model="art:fast"))
        assert png(warm, "fast") == raw
        assert warm["oxe"]["stage_cache"][0]["hit"] is True
        assert request(gen, dict(job, model="art:strict"))["oxe"]["stage_cache"][0]["hit"] is False
        assert request("completions", chat)["timings"]["mode"] == "strict"
        after_chat = request(gen, job)
        assert png(after_chat, "fast") == raw
        assert after_chat["oxe"]["stage_cache"][0]["hit"] is False
        png(request(gen, dict(job, model="enabled")), "fast")
        strict = png(request(gen, dict(job, model="art:strict")), "strict")
        assert png(request(gen, dict(job, model="reference")), "strict") == strict
        fixed = dict(job, model="art:strict")
        assert png(request(gen, dict(fixed, magic_prompt="off")), "strict") == strict
        fallback = request(gen, dict(fixed, magic_prompt="on"))
        assert png(fallback, "strict") == strict
        assert fallback["oxe"]["magic_prompt"]["status"] == "fallback"
        assert fallback["data"][0]["revised_prompt"] == fixed["prompt"]
        assert fallback["oxe"]["timings"]["magic_prompt_ms"] >= 0
        request(gen, dict(fixed, caption="{}"), status=400)
        caption = json.dumps({"high_level_description": "東京", "compositional_deconstruction":
                              {"background": "sky", "elements": []}})
        supplied = request(gen, dict(fixed, caption=caption, magic_prompt="on"))
        assert supplied["oxe"]["magic_prompt"]["verified"]
        replay = supplied["data"][0]["revised_prompt"]
        assert "東京" in replay
        assert "東京" not in json.dumps(supplied["oxe"]["decision"], ensure_ascii=False)
        assert png(request(gen, dict(fixed, prompt=replay, magic_prompt="off")), "strict") == png(supplied, "strict")
        obj = request("images/prompt", dict(model="art", caption=json.loads(caption), prompt_seed=12))
        assert obj["oxe"]["effective_caption"] == replay
        assert obj["oxe"]["effective"]["prompt_seed"] == 12
        ref = base64.b64encode(raw).decode()
        over = request(edit, dict(model="ideogram", image=ref, prompt="a " * 2400), status=400)
        assert "framed tokens" in over["error"]["message"] and "2048" in over["error"]["message"]
        opaque = request(edit, dict(job, image=ref, mask=ref), status=400)
        assert "transparent" in opaque["error"]["message"] and "luma" in opaque["error"]["message"]
        request(edit, dict(job, image=ref, images=[ref]), status=400)
        request(edit, dict(job, images=[{"image_url": "https://example.invalid/ref.png"}]), status=400)
        job2 = dict(job, model="art:strict", size="auto", snapback=False)
        other = png(request(gen, dict(job, seed=42)), "fast")
        assert other != raw
        second = base64.b64encode(other).decode()
        pair = request(edit, dict(job2, images=[{"image_url": "data:image/png;base64," + ref}, {"b64_json": second}]))
        meta = pair["oxe"]
        assert (meta["width"], meta["height"], meta["seed"], meta["mode"]) == (256, 256, 17, "strict")
        assert "reference_cache_hits" in meta and meta["timings"]["total_ms"] >= 0
        assert pair["data"] == request(edit, dict(job2, image=[ref, second]))["data"]
        parts = [("image", raw), ("image[]", other)] + [
            (k, str(v).lower().encode()) for k, v in job2.items()]
        form = b"".join(b'--abc\r\nContent-Disposition: form-data; name="' + k.encode() +
                        b'"\r\n\r\n' + v + b"\r\n" for k, v in parts)
        assert pair["data"] == request(edit, form + b"--abc--\r\n", "multipart/form-data; boundary=abc")["data"]
        (root / "first.png").write_bytes(raw)
        (root / "second.png").write_bytes(other)
        subprocess.run([process.args[0], "image", "--listen", f"127.0.0.1:{port}", "art:strict",
                        "blue", root / "edit.png", "--image", root / "first.png", "--image", root / "second.png"],
                       env=dict(os.environ, HOME=str(root)), check=True, timeout=60)
        assert (root / "edit.png").read_bytes().startswith(b"\x89PNG\r\n\x1a\n")
        png(request(edit, dict(job, model="art:fast", image=[ref], snapback=False)), "fast")
        body = b""
        for name, value in [("image[]", raw), ("prompt", b"red"), ("steps", b"1"), ("model", b"art:turbo")]:
            body += b'--abc\r\nContent-Disposition: form-data; name="' + name.encode() + b'"\r\n\r\n' + value + b"\r\n"
        png(request(edit, body + b"--abc--\r\n", "multipart/form-data; boundary=abc"), "turbo")
        assert request("completions", chat)["timings"]["mode"] == "strict"
        stream_checks(port, job, raw)
        assert stream_image(port, gen, dict(job, magic_prompt="on")) == raw
        options = b"".join(b'--abc\r\nContent-Disposition: form-data; name="' + k +
                           b'"\r\n\r\n' + v + b"\r\n" for k, v in [
                               (b"stream", b"true"), (b"oxe_progress", b"true"), (b"partial_images", b"0")])
        assert stream_image(port, edit, body + options + b"--abc--\r\n",
                            content="multipart/form-data; boundary=abc").startswith(b"\x89PNG")
        for action in ("generate", "edit"):
            cmd = [process.args[0], "image", action, "art", "blue", root / "progress.png",
                   "256x256", "--progress", "--steps", "2", "--listen", f"127.0.0.1:{port}"]
            if action == "edit":
                cmd.extend(["--image", root / "first.png"])
            result = subprocess.run(cmd, env=dict(os.environ, HOME=str(root)), check=True,
                                    capture_output=True, timeout=60)
            assert not result.stdout and b"Denoising" in result.stderr
            assert (root / "progress.png").read_bytes().startswith(b"\x89PNG")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            direct = sock.getsockname()[1]
        child = subprocess.Popen([process.args[0].with_name("oxe-server"), "--engine", "image",
                                  "--model", root / "image.json", "--alias", "art", "--port", str(direct)],
                                 env=dict(os.environ, HOME=str(root)))
        try:
            for _ in range(100):
                try:
                    with socket.create_connection(("127.0.0.1", direct)):
                        break
                except ConnectionRefusedError:
                    time.sleep(0.05)
            stream_checks(direct, job, raw)
        finally:
            child.terminate()
            child.wait(timeout=30)
        print("Image routes and chat → image → chat passed")
    finally:
        process.terminate()
        process.wait(timeout=30)
