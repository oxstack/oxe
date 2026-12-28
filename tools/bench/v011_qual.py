#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cold-process ABBA qualification. Only fixed labels and numeric observations leave the runner."""
import argparse
import getpass
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

CHIPS = {"Apple M4 Pro": "m4", "Apple M2": "m2",
         "Snapdragon X Elite": "elite", "Snapdragon X Plus": "plus"}
MODELS = ("MiniCPM5", "Qwen4", "Nanbeige")
MODES = ("plain", "strict", "fast", "turbo")
ORDER = tuple(m for a, b in zip(MODES, MODES[1:]) for m in (a, b, b, a))
PROMPT = ('Return only a JSON object with keys "sum", "sorted", "reason". '
          'For the integers 9, 2, 6 and 4 give their numeric sum, an ascending array, '
          'and one English sentence explaining why 2 is the smallest number. '
          'Use at least eight words in the sentence.')


class GateFailure(ValueError):
    """Messages only contain fixed strings suitable for console output."""


def require(ok, reason):
    if not ok:
        raise GateFailure(reason)


def swap_limit():
    group = next(line[3:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                 if line.startswith("0::"))
    root = Path("/sys/fs/cgroup")
    leaf = root / group.lstrip("/")
    require(".." not in leaf.parts, "cgroup outside namespace")
    for node in (leaf, *leaf.parents):
        if node == root:
            break
        cap = node / "memory.swap.max"
        if cap.is_file() and cap.read_text().strip() == "0":
            return 0
    # A delegated namespace can expose only its own cgroup.
    require((root / "memory.swap.max").read_text().strip() == "0", "swap enabled")
    return 0


def temperature(sensor):
    if sensor:
        value = float(subprocess.check_output([sensor], timeout=3, stderr=subprocess.DEVNULL))
    else:
        values = []
        for path in Path("/sys/class/thermal").glob("thermal_zone*/temp"):
            try:
                t = float(path.read_text()) / 1000
                if 0 < t < 150:
                    values.append(t)
            except (ValueError, OSError):
                continue
        require(values, "temperature sensor unavailable")
        value = max(values)
    require(0 < value < 150, "temperature outside range")
    return value


def quality(content):
    obj = json.loads(content)
    require(type(obj) is dict and set(obj) == {"sorted", "reason", "sum"}, "JSON fields")
    require(type(obj["sum"]) is int and obj["sum"] == 21 and obj["sorted"] == [2, 4, 6, 9], "arithmetic or order")
    reason = obj["reason"]
    require(isinstance(reason, str), "reason type")
    words = re.findall(r"[a-z0-9]+", reason.lower())
    require(8 <= len(words) <= 60 and len(set(words)) >= 0.6 * len(words)
            and {"2", "two"}.intersection(words)
            and {"smallest", "least", "less", "lower", "smaller", "minimum"}.intersection(words)
            and not re.search(r"(.)\1{6}", reason), "incoherent explanation")


def digest(ids):
    require(type(ids) is list and ids and all(type(i) is int and 0 <= i < 2**32 for i in ids),
            "missing or invalid token IDs")
    return hashlib.sha256(b"".join(i.to_bytes(4, "little") for i in ids)).hexdigest()


def measure(mode, prompt, response, props, peak):
    fallback = props["fitq_scalar_fallbacks"]
    require(type(fallback) is int and fallback == 0, "FITQ fallback")
    require(props["speculative"]["fallback"] is None, "speculative fallback")
    require(type(props["fitq2_attached"]) is bool, "invalid overlay status")
    for key, value in props.items():
        if key.endswith("_fallbacks"):
            require(type(value) is int and value == 0, "nonzero backend fallback count")
    quality(response["content"])
    t = response["timings"]
    require(t["cache_n"] == 0 and t["prompt_n"] == len(prompt), "cached or changed input")
    require(len(response["tokens"]) == t["predicted_n"], "token count mismatch")
    rates = [t[k+"_per_second"] for k in ("prompt", "predicted")]
    require(all(type(v) in (float, int) and math.isfinite(v) and v > 0 for v in rates),
            "invalid throughput")
    require(type(peak) in (float, int) and 0 < peak < 150, "thermal sample")
    draft = t.get("draft_n", 0)
    require(type(draft) is int and draft >= 0 and (mode != "plain" or draft == 0), "draft count")
    return dict(mode=mode, promptSha256=digest(prompt), sha256=digest(response["tokens"]),
                promptTokens=len(prompt), outputTokens=len(response["tokens"]),
                prefill=rates[0], decode=rates[1], thermalPeakC=peak,
                overlay=props["fitq2_attached"], fitqFallbacks=fallback, drafted=draft, quality=True)


def failure_reason(reply):
    # Only disclose this fixed error class. Arbitrary server diagnostics can
    # contain model paths, request content or other machine-specific details.
    restore = b'"cannot restore original NPU prefill backend"' in reply.read(4096)
    detail = " (NPU prefill restore failed)" if restore else ""
    return f"HTTP {reply.status}{detail}"


def scheduler_sample(pid):
    """Read per-thread execution and run queue delay in ns on Linux."""
    samples = {}
    for thread in (Path("/proc") / str(pid) / "task").iterdir():
        try:
            fields = (thread / "schedstat").read_text().split()
        except (FileNotFoundError, ProcessLookupError):
            continue  # a transient task exited
        samples[thread.name] = (int(fields[0]), int(fields[1]))
    return samples


def scheduler_delta(before, after):
    # Only include threads seen at both ends. The sums can exceed wall time
    # when workers execute or wait concurrently. Never publish thread IDs.
    common = before.keys() & after.keys()
    require(common, "no persistent worker samples")
    require(all(after[k][i] >= before[k][i] for k in common for i in (0, 1)),
            "scheduler counters reset")
    totals = [sum(after[k][i] - before[k][i] for k in common) for i in (0, 1)]
    return dict(cpu_ms=totals[0] / 1e6, runnable_wait_ms=totals[1] / 1e6)


def request(port, route, body=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    try:
        conn.request("GET" if body is None else "POST", route,
                     None if body is None else json.dumps(body), {"Content-Type": "application/json"})
        r = conn.getresponse()
        if r.status != 200:
            raise GateFailure(failure_reason(r))
        return json.loads(r.read(4 << 20))
    finally:
        conn.close()


def arm(args, mode):
    with tempfile.TemporaryDirectory(dir=args.out) as home, socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        env = dict(os.environ, HOME=home, XDG_CACHE_HOME=home, XDG_STATE_HOME=home, TMPDIR=home)
        cmd = [args.server, "--model", args.model, *args.server_args, "--alias", "qual",
               "--port", str(port), "--host", "127.0.0.1", "--prompt-cache", "off"]
        process = subprocess.Popen(cmd, env=env, start_new_session=True,
                                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        stop = threading.Event()
        samples = []

        def monitor():
            try:
                while not stop.is_set():
                    samples.append(temperature(args.sensor))
                    stop.wait(0.5)
            except Exception:
                samples.append(None)

        thread = threading.Thread(target=monitor)
        thread.start()
        try:
            until = time.monotonic() + 600
            while True:
                require(process.poll() is None and time.monotonic() < until, "startup failed")
                try:
                    require(request(port, "/props")["model_alias"] == "qual", "unexpected server")
                    break
                except (OSError, http.client.HTTPException):
                    time.sleep(0.2)
            prompt = request(port, "/apply-template", {
                "messages": [{"role": "user", "content": PROMPT}], "return_tokens": True,
                "chat_template_kwargs": {"enable_thinking": False}})["tokens"]
            result = request(port, "/completion", dict(prompt=prompt, temperature=0, seed=7,
                speculative=mode != "plain", oxe_mode="strict" if mode == "plain" else mode,
                cache_prompt=False, return_tokens=True, n_predict=192))
            props = request(port, "/props")
            samples.append(temperature(args.sensor))
        finally:
            stop.set()
            thread.join()
            process.terminate()
            process.wait(timeout=90)
        require(samples and None not in samples, "thermal monitoring failed")
        return measure(mode, prompt, result, props, max(samples))


def scan(text):
    text = text.replace("promptSha256", "digest").replace("modelSha256", "digest")
    for name in (getpass.getuser(), socket.gethostname(), socket.gethostname().split(".")[0]):
        if name:
            require(not re.search(r"(?<![\w])" + re.escape(name) + r"(?![\w])", text, re.I),
                    "local identity")
    require(not re.search(r"[/\\@]|\b(?:serial|host(?:name)?|user(?:name)?)\b|"
                          r"\b[a-z][\w-]*\.[a-z][\w.-]*|\b(?=[A-Z0-9]*[0-9])(?=[A-Z0-9]*[A-Z])[A-Z0-9]{10,24}\b", text, re.I),
            "private identifier or path")


def receipt(args, rows, swap):
    require(tuple(r["mode"] for r in rows) == ORDER, "incomplete ABBA")
    require(len({r["overlay"] for r in rows}) == 1, "overlay state changed")
    require(len({r["promptSha256"] for r in rows}) == 1, "prompt drift")
    require(len({r["sha256"] for r in rows if r["mode"] in ("plain", "strict")}) == 1,
            "strict mismatch")
    require(all(r["drafted"] for r in rows if r["mode"] == "strict"), "no strict draft observed")
    charts, lines = [], ["| Mode | Prefill tok/s | Decode tok/s | Peak °C |", "|---|---:|---:|---:|"]
    for metric in ("prefill", "decode"):
        series = []
        for mode in MODES:
            group = [r for r in rows if r["mode"] == mode]
            def median(key):
                return round(statistics.median(r[key] for r in group), 3)
            series.append(dict(label=mode, value=median(metric), highlight=mode == "strict"))
            if metric == "decode":
                peak = max(r["thermalPeakC"] for r in group)
                lines.append(f"| {mode} | {median('prefill')} | {median('decode')} | {peak:.1f} |")
        charts.append(dict(buyerGroup=CHIPS[args.chip], ramBadge=f"{args.ram} GiB",
                           metric=metric, unit="tok/s", title=f"{args.family} · {metric}",
                           context="Cold JSON task · median", series=series))
    report = dict(schemaVersion=1, release="v0.11.0", releaseLabel="Qualification preview",
                  sourceLabel="Local qualification receipt", platforms=[args.chip],
                  verification="Strict token SHA-256 parity", highlights=[],
                  charts=charts, memorySwapMax=swap, modelSha256=args.model_hash,
                  executableDigest=args.binary_hash, runs=rows)
    markdown = f"# {args.chip} · {args.family}\n\n" + "\n".join(lines) + "\n"
    output = json.dumps(report, indent=2, allow_nan=False, ensure_ascii=False)
    for text in (markdown, output):
        scan(text.replace("tok/s", "tokens per second"))
    return markdown, output


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--chip", choices=CHIPS, required=True)
    p.add_argument("--ram", type=int, choices=(16, 24, 32, 48, 64, 96, 128), required=True)
    p.add_argument("--family", choices=MODELS, required=True)
    p.add_argument("--server", default="oxe-server")
    p.add_argument("--sensor", help="executable printing a single Celsius reading")
    p.add_argument("--model", required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--server-args", nargs=argparse.REMAINDER, default=[])
    args = p.parse_args()
    swap = swap_limit() if sys.platform.startswith("linux") else None
    temperature(args.sensor)
    binary = shutil.which(args.server)
    require(binary, "server executable missing")
    with open(binary, "rb") as stream:
        args.binary_hash = hashlib.file_digest(stream, "sha256").hexdigest()
    with open(args.model, "rb") as model:
        args.model_hash = hashlib.file_digest(model, "sha256").hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []
    for index, mode in enumerate(ORDER, 1):
        print(f"Arm {index} of {len(ORDER)} · {mode}", file=sys.stderr)
        rows.append(arm(args, mode))
    md, data = receipt(args, rows, swap)
    (args.out / "receipt.md").write_text(md)
    (args.out / "receipt.json").write_text(data)
    print(md)


if __name__ == "__main__":
    try:
        main()
    except GateFailure as exc:
        sys.exit(f"Qualification failed ({exc})")
    except Exception as exc:
        sys.exit("Qualification failed (" + type(exc).__name__ + ")")
