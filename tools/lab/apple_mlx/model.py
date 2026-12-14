"""Run from repo root with the two release binaries built as in the notes."""

import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time
import urllib.request

mini = sys.argv[1:] == ["--mini"]
pattern = "MiniCPM5*/*-Q4_K_M.gguf" if mini else "Nanbeige*/*-Q6_K.gguf"
model = next((pathlib.Path.home() / "Data/models").glob(pattern))
url = "http://127.0.0.1:18529"
source = subprocess.check_output(
    ["git", "show", "v0.5.18:crates/server/src/workspace_sam.rs"]
).decode()


def request(prompt, count):
    data = json.dumps(
        {
            "prompt": prompt,
            "max_tokens": count,
            "temperature": 0,
            "return_tokens": True,
            "cache_prompt": False,
        }
    ).encode()
    req = urllib.request.Request(
        url + "/completion", data, {"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=180) as response:
        result = json.load(response)
    assert result["tokens"]
    digest = hashlib.sha256(
        json.dumps(result["tokens"], separators=(",", ":")).encode()
    ).hexdigest()
    print(result["timings"], result["tokens"], digest, flush=True)
    return result["tokens"]


def bench(binary, vk, long):
    cmd = [
        binary,
        "--host",
        "127.0.0.1",
        "--port",
        "18529",
        "--alias",
        "lab",
        "--engine",
        "oxe",
        "--model",
        model,
        "--ctx-size",
        "4096",
        "--ubatch-size",
        "4096",
        "--spec-type",
        "none",
        "--no-idle-reprefill",
    ]
    print(binary, vk, flush=True)
    proc = subprocess.Popen(cmd, env=dict(os.environ, OXE_VK_ATTN=vk))
    try:
        for _ in range(600):
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            try:
                with urllib.request.urlopen(url + "/health", timeout=1):
                    break
            except OSError:
                time.sleep(0.25)
        else:
            raise TimeoutError()
        request("Warm up.", 4)
        if long:
            ids = request("Summarize this code:\n" + source[:7200] + "\nSummary:", 32)
            for line in (
                pathlib.Path(f"/proc/{proc.pid}/status").read_text().splitlines()
            ):
                if line.startswith(("VmHWM:", "VmSwap:")):
                    print(line, flush=True)
            return ids
        return [
            request(s, 48)
            for s in (
                "Explain suffix automata in detail.",
                "Describe how a Linux scheduler works.",
            )
        ]
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait()


stock = "target/release/oxe-server"
trial = "target/trial/release/oxe-server"
if not mini:
    a, b, c, d = [bench(binary, "0", False) for binary in (stock, trial, trial, stock)]
    assert a == b == c == d
if sys.argv[1:] == ["--decode-only"]:
    sys.exit(0)
cpu = bench(stock, "0", True)
gpu = bench(stock, "on", True)
print(
    "first difference",
    next((i for i, pair in enumerate(zip(cpu, gpu), 1) if pair[0] != pair[1]), None),
    len(cpu),
    len(gpu),
)
