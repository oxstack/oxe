"""Smoke-test exported transformer fixtures through the release CLI and server."""

import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
from urllib.request import Request, urlopen


def check_chat(url, name):
    def request(stream=False):
        body = {
            "model": name,
            "messages": [{"role": "user", "content": "abcdef" * 32}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": stream,
        }
        req = Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=30) as response:
            return response.read()

    first = json.loads(request())
    replay = json.loads(request())
    assert first["choices"] == replay["choices"], name
    usage = replay["usage"]
    assert usage["prompt_tokens_details"]["cached_tokens"] == usage["prompt_tokens"] > 0, name
    events = request(True)
    assert b"chat.completion.chunk" in events and b"[DONE]" in events, name
    assert b'"error"' not in events, name
    print(name, "chat, replay and SSE passed", flush=True)


def run(exe, fixtures, home):
    env = dict(os.environ, HOME=str(home), XDG_CONFIG_HOME=str(home / ".config"),
               XDG_CACHE_HOME=str(home / ".cache"))
    models = sorted(path.with_suffix(".gguf") for path in fixtures.glob("*.bin"))
    assert len(models) == 10
    for model in models:
        subprocess.run([exe, "models", "add", model, "--ctx", "512"], env=env,
                       check=True, timeout=30, stdout=subprocess.DEVNULL)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        address = f"127.0.0.1:{sock.getsockname()[1]}"
    config = home / ".config/oxe/models.toml"
    text = config.read_text()
    assert "127.0.0.1:8090" in text
    config.write_text(text.replace("127.0.0.1:8090", address))
    url = "http://" + address
    server = subprocess.Popen([exe, "serve"], env=env)
    try:
        deadline = time.monotonic() + 20
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with urlopen(url + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(0.1)
        else:
            raise RuntimeError("oxe serve did not start")
        report = json.loads(subprocess.check_output([exe, "doctor", "--json"], env=env, timeout=30))
        assert report["health"] and len(report["models"]) >= len(models)
        for model in models:
            check_chat(url, model.stem)
    finally:
        server.terminate()
        server.wait(timeout=30)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as temp:
        run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(temp).resolve())
