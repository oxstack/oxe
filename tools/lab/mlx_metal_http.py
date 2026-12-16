"""Run from the repository root with MLX_CHECKPOINT and both release binaries."""
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request

CLI = "target/release/oxe"
CHAT = "/v1/chat/completions"
MESSAGES = "/v1/messages"
TRACK3 = Path("docs/lab-notes/V080-MLX-SAFETENSORS-BENCH.json")
COPY = ("Copy this passage verbatim without commentary. Return the entire passage "
        "exactly as written.\n\n" + "The waves rolled past the old lighthouse at dawn. " * 16)
REPEAT = "Repeat the words red green blue in order 100 times. Output only the words."


def request(base, route, prompt, cap, spec):
    body = dict(model="q25", messages=[dict(role="user", content=prompt)],
                temperature=0, max_tokens=cap, stream=True, speculative=spec)
    if route == CHAT:
        body["stream_options"] = dict(include_usage=True)
    req = urllib.request.Request(base + route, json.dumps(body).encode(), {
        "Content-Type": "application/json", "anthropic-version": "2023-06-01"
    })
    output = ""
    usage = {}
    timings = {}
    first = None
    start = time.perf_counter()
    with urllib.request.urlopen(req, timeout=150) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            event = json.loads(line[6:])
            if "error" in event:
                raise RuntimeError(event)
            for src in (event, event.get("message", {})):
                usage.update(src.get("usage") or {})
            timings.update(event.get("timings") or {})
            text = event.get("delta", {}).get("text", "")
            if event.get("choices"):
                text = event["choices"][0].get("delta", {}).get("content") or ""
            if text:
                if first is None:
                    first = time.perf_counter()
                output += text
    end = time.perf_counter()
    n = usage.get("completion_tokens", usage.get("output_tokens"))
    return dict(route=route, cap=cap, speculative=spec, usage=usage, timings=timings,
                ttft_ms=1000 * (first - start), total_ms=1000 * (end - start),
                decode_tps=(n - 1) / (end - first),
                sha256=hashlib.sha256(output.encode()).hexdigest())


def sample(pid):
    cpu, rss = subprocess.check_output(["ps", "-p", str(pid), "-o", "%cpu=,rss="]).split()
    return dict(cpu_pct=float(cpu), rss_kib=int(rss))


def cycle(env, route):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        addr = f"127.0.0.1:{sock.getsockname()[1]}"
    base = "http://" + addr
    proxy = subprocess.Popen([CLI, "serve", "--listen", addr], env=env)
    try:
        for _ in range(100):
            if proxy.poll() is not None:
                raise RuntimeError("listener exited")
            try:
                urllib.request.urlopen(base + "/health", timeout=2).close()
                break
            except OSError:
                time.sleep(.1)
        else:
            raise TimeoutError("listener did not start")
        rows = []
        cases = json.loads(TRACK3.read_text())["http"]["requests"]
        for i, case in enumerate(cases if route == CHAT else cases[:2]):
            path = case["endpoint"] if route == CHAT else route
            row = request(base, path, case["prompt"], 32, True)
            row.update(track3_index=i, matches_track3=row["sha256"] == case["sha256"])
            rows.append(row)
        pid = int(subprocess.check_output(["pgrep", "-P", str(proxy.pid)]).strip())
        for task, text in [("copy", COPY), ("repeat", REPEAT)]:
            for spec in (False, True, False, True):
                row = request(base, route, text, 128, spec)
                row.update(task=task, child=sample(pid))
                rows.append(row)
        time.sleep(3)
        return dict(requests=rows, idle_child=sample(pid), idle_proxy=sample(proxy.pid))
    finally:
        if proxy.poll() is None:
            proxy.terminate()
        proxy.wait(timeout=45)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as home:
        local = dict(os.environ, HOME=str(Path(home).resolve()), OXE_METAL="on")
        local.pop("XDG_CONFIG_HOME", None)
        subprocess.run([CLI, "models", "add", str(Path(os.environ["MLX_CHECKPOINT"]).resolve()),
                        "--id", "q25", "--ctx", "16384"], env=local, check=True,
                       stdout=subprocess.DEVNULL)
        print(json.dumps([cycle(local, route) for route in [CHAT, MESSAGES]], indent=2))
