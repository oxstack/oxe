"""Exercise the checkout's supervised chat server with a local GGUF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request


def exercise(url):
    def get(path):
        with urllib.request.urlopen(url + path, timeout=10) as response:
            return response.read() if path == "/metrics" else json.load(response)

    for _ in range(100):
        try:
            get("/health")
            break
        except OSError:
            time.sleep(.1)
    else:
        raise TimeoutError("listener did not start")

    first = [dict(role="user", content="Remember the number 42. Respond with just the number.")]
    def chat(messages, mode="strict", stream=False, cancel=False, **options):
        body = dict(model="lab" if mode == "strict" else "lab:" + mode, temperature=0., messages=messages, stream=stream,
                    cache_prompt=True, max_tokens=256 if cancel else 24,
                    chat_template_kwargs=dict(enable_thinking=False), **options)
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "X-Oxe-Session": "smoke", "X-Oxe-Mode": mode})
        with urllib.request.urlopen(req, timeout=180) as response:
            if not stream:
                result = json.load(response)
                print(mode, result["timings"]["cache_n"], flush=True)
                return result["choices"][0]["message"]["content"], result["timings"]["cache_n"]
            output = ""
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    if not output or cancel:
                        raise ValueError("unexpected end of stream")
                    return output
                event = json.loads(data)
                if "error" in event:
                    raise ValueError(event["error"])
                for choice in event["choices"]:
                    output += choice["delta"].get("content") or ""
                if output and cancel:
                    return
            raise ValueError("missing SSE terminator")

    answer, _ = chat(first)
    turns = first + [dict(role="assistant", content=answer),
                     dict(role="user", content="Which number was it?")]
    _, cached = chat(turns)
    assert cached > 0
    for mode in ["fast", "turbo"]:
        assert chat(first, mode)[0]
    assert chat(first, stream=True) == answer
    schema = dict(type="object", properties={"n": dict(type="integer")},
                  required=["n"], additionalProperties=False)
    value, _ = chat([dict(role="user", content='Return JSON with n equal to 42.')],
                    response_format=dict(type="json_schema",
                                         json_schema=dict(name="number", strict=True, schema=schema)))
    assert json.loads(value) == {"n": 42}
    chat([dict(role="user", content="Count from one to one thousand.")], stream=True, cancel=True)
    start = time.monotonic()
    while any(slot["is_processing"] for slot in get("/slots")):
        if time.monotonic() - start > 10:
            raise TimeoutError("slot still active")
        time.sleep(.05)
    print("disconnect to idle ms", round((time.monotonic() - start) * 1000))
    assert chat(first)[0] == answer
    assert get("/status") and b"oxe_active_slots 0\n" in get("/metrics")
    slots = get("/slots")
    assert slots and not any(slot["is_processing"] for slot in slots)
    print("strict SHA-256", hashlib.sha256(answer.encode()).hexdigest(), "slots", slots)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            address = f"127.0.0.1:{sock.getsockname()[1]}"
        config = Path(tmp) / "models.toml"
        config.write_text(f'''binary = {json.dumps(str(Path("target/release/oxe-server").resolve()))}
listen = "{address}"
startup_timeout_seconds = 120
[environment]
OXE_WEIGHTS = "file"
OXE_FORGE_DISPATCH = "off"
OXE_FORBID_FALLBACK = "1"
[models.lab]
model = {json.dumps(str(args.model.resolve()))}
context_window = 2048
max_output = 256
fast_mode = true
turbo_mode = true
arguments = ["--engine", "oxe", "--ctx-size", "2048", "--oxe-cpus", "4,5,6,7", "--no-idle-reprefill"]
[models.lab.allocation_budget]
kv_bytes_per_position = 262144
scratch_bytes = 536870912
mtp_state_bytes = 0
margin_bytes = 536870912
''')
        env = dict(os.environ, HOME=tmp, XDG_CONFIG_HOME=tmp, XDG_CACHE_HOME=tmp,
                   XDG_STATE_HOME=tmp, XDG_RUNTIME_DIR=tmp)
        proc = subprocess.Popen(["target/release/oxe", "serve", "--config", config], env=env)
        try:
            endpoint = "http://" + address
            exercise(endpoint)
            for command in (["status", "--json"], ["chat", "lab", "Return only the number 42."]):
                reply = subprocess.check_output(["target/release/oxe", *command, "--endpoint", endpoint],
                                                env=env, timeout=180)
                if command[0] == "status":
                    assert json.loads(reply)
                else:
                    assert b"42" in reply
                print(command[0], "ok")
        except urllib.error.HTTPError as error:
            print(error.read()[:512])
            raise
        finally:
            proc.terminate()
            proc.wait(timeout=40)
