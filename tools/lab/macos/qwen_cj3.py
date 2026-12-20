"""Local M4 Pro strict matrix. Run from a repository checkout with a built flash server."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

PORT = 19874
ROOT = f"http://127.0.0.1:{PORT}"
CONFIGS = dict(off=(0, 0, 0), async_l0=(1, 0, 0), cache=(0, 256, 0),
               head=(0, 0, 1), all_on=(1, 256, 1))
SOURCE = "286dcf78a70ce9694d582d2ee81cc35cfd3caf94:crates/server/src/qwen4_engine.rs"


def request(endpoint, body, session="lab"):
    return urllib.request.Request(ROOT + endpoint, json.dumps(body).encode(),
                                  {"Content-Type": "application/json", "X-Oxe-Session": session})


def counters(log):
    text = log.read_text(errors="replace")
    stats = re.findall(r"ple_cache hits=(\d+) misses=(\d+)", text)
    rows = re.findall(r"metal_verify rows=(\d+) skipped=(\d+)", text)
    return [*map(int, stats[-1] if stats else [0, 0]),
            sum(int(n) for n, _ in rows), sum(int(s) for _, s in rows)]


def run_case(log, name, prompt, limit, session, reuse=False, temp=0.0):
    body = dict(prompt=prompt, model="lab", n_predict=limit, stream=True, seed=314159,
                top_k=40, temperature=temp, cache_prompt=reuse, return_tokens=True)
    req = request("/completion", body, session)
    initial = counters(log)
    start = time.monotonic()
    first = None
    result = None
    with urllib.request.urlopen(req, timeout=900) as response:
        for line in response:
            if not line.startswith(b"data: {"):
                continue
            event = json.loads(line[6:])
            if first is None and (event.get("content") or event.get("stop")):
                first = time.monotonic()
            if event.get("stop"):
                result = event
    assert result and result["tokens"], (name, result)
    timings = result["timings"]
    assert timings["mode"] == "strict", timings
    delta = [v - u for u, v in zip(initial, counters(log))]
    print(name, round((first-start)*1000, 2), timings, delta, flush=True)
    return dict(name=name, ttft_ms=(first-start)*1000, timings=timings, delta=delta,
                tokens=result["tokens"], request_sha256=hashlib.sha256(req.data).hexdigest())


def workload(log):
    source = subprocess.check_output(["git", "show", SOURCE]).decode()
    with urllib.request.urlopen(request("/tokenize", dict(content=source[:130000]))) as response:
        ids = json.load(response)["tokens"]
    assert len(ids) >= 28672
    for tag in ["cold", "warm"]:
        for size in (8192, 16384):
            session = f"{tag}-{size}"
            base = ids[:4096]
            suffix = ids[4096:12288] if size == 8192 else ids[12288:28672]
            yield run_case(log, f"{session}_base", base, 1, session)
            yield run_case(log, f"{session}_append", base + suffix, 1, session, True)
    prose = "The most surprising thing about the oceans is"
    code = "def merge_sort(values):\n    if len(values) <= 1:\n        return values\n    "
    edit = source[:3200] + "\n// Rewrite this Rust code with clearer comments.\n"
    yield run_case(log, "prose", prose, 96, "prose")
    yield run_case(log, "code", code, 96, "code")
    yield run_case(log, "edit_cold", edit, 96, "edit")
    yield run_case(log, "edit_warm", edit, 96, "edit", True)
    yield run_case(log, "sample", prose, 96, "sample", temp=0.7)


def bench(name, model, out):
    async_l0, mb, early = CONFIGS[name]
    cache = out / name
    cache.mkdir()
    env = dict(os.environ, OXE_METAL="auto", OXE_METAL_QWEN_LONG="1", OXE_PREWARM="1", OXE_METAL_QWEN_PLE="0",
               OXE_METAL_PLE_ASYNC_L0=str(async_l0), OXE_QWEN4_PLE_PERSIST_CACHE_MB=str(mb),
               OXE_METAL_HEAD_EARLY_STOP=str(early), XDG_CACHE_HOME=str(cache.resolve()))
    args = ["target/release/oxe-server", "--host", "127.0.0.1", "--port", str(PORT),
            "--alias", "lab", "--engine", "qwen4", "--model", model, "--ctx-size", "24576",
            "--ubatch-size", "2048", "--flash-threads", "8", "--flash-threads-batch", "8",
            "--no-idle-reprefill", "--spec-type", "mtp", "--draft", "5"]
    log = out / f"{name}.log"
    print(name, flush=True)
    with log.open("x") as stream:
        proc = subprocess.Popen(args, env=env, stdout=stream, stderr=stream)
        try:
            for _ in range(480):
                assert proc.poll() is None, log
                # Admission can finish resident prewarm synchronously, before the
                # background worker prints its optional completion message.
                text = log.read_text(errors="replace")
                if "256/256 min experts/layer" in text and "oxe-server listening" in text:
                    with urllib.request.urlopen(ROOT + "/health", timeout=10):
                        break
                time.sleep(0.25)
            else:
                raise RuntimeError(log)
            with (out / f"{name}.jsonl").open("x") as dest:
                for row in workload(log):
                    print(json.dumps(row), file=dest, flush=True)
        finally:
            if proc.poll() is None:
                proc.terminate()
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
                print("peak_rss_bytes", usage.ru_maxrss, file=stream)
                print("peak_rss_bytes", usage.ru_maxrss, flush=True)


if __name__ == "__main__":
    folder = Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    for config in sys.argv[3:] or CONFIGS:
        bench(config, sys.argv[1], folder)
    if (folder / "off.jsonl").exists():
        def outputs(key):
            return [(r["request_sha256"], r["tokens"]) for r in
                    map(json.loads, (folder / f"{key}.jsonl").read_text().splitlines())]
        for config in sys.argv[3:] or CONFIGS:
            assert outputs(config) == outputs("off"), config
