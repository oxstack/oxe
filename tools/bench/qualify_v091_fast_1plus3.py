#!/usr/bin/env python3
"""Local Qwen4 qualification. Run on an otherwise idle host, once per backend.

Use a swap-disabled service scope on Linux. Darwin reports host swapouts
during each run because it has no Linux-style per-process VmSwap.
"""
import argparse
import contextlib
import json
import math
import os
from pathlib import Path
import platform
import socket
import statistics
import subprocess
import tempfile
import threading
import time
import urllib.request


def request(base, route, **body):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(base + route, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as response:
        return json.load(response)


def swapouts():
    for line in subprocess.check_output(["vm_stat"], text=True).splitlines():
        if line.startswith("Swapouts:"):
            return int(line.split()[1].rstrip("."))
    raise RuntimeError("vm_stat missing swapouts")


def monitor(pid, stats, stop):
    status = Path(f"/proc/{pid}/status")
    while not stop.is_set():
        try:
            for line in status.read_text().splitlines():
                key = line.split(":")[0]
                if key in ("VmHWM", "VmSwap"):
                    stats[key] = max(stats.get(key, 0), int(line.split()[1]) * 1024)
        except (FileNotFoundError, ProcessLookupError):
            return
        stop.wait(0.05)


@contextlib.contextmanager
def server(args, sidecar, stats):
    env = os.environ.copy()
    env.pop("OXE_FAST_DENSE_OXW", None)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    cmd = [args.server, "--engine", "qwen4", "--model", args.model, "--port", str(port),
           "--alias", "qwen", "--ctx-size", "8192", "--no-idle-reprefill", "--echo", "off"]
    if args.draft:
        cmd += ["--draft-model", args.draft, "--spec-type", "draft-dflash2",
                "--spec-draft-n-max", "7"]
    else:
        cmd += ["--spec-type", "mtp", "--spec-draft-n-max", "3"]
    if sidecar:
        env["OXE_FAST_DENSE_OXW"] = str(sidecar)
        cmd += ["--fast-alias", "qwen:fast"]
    mac = platform.system() == "Darwin"
    if mac:
        initial = swapouts()
    stop = threading.Event()
    proc = subprocess.Popen(cmd + args.server_arg, env=env)
    if not mac:
        thread = threading.Thread(target=monitor, args=(proc.pid, stats, stop))
        thread.start()
    try:
        deadline = time.monotonic() + 1800
        while True:
            if proc.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError("server failed startup")
            try:
                request(base, "/v1/models")
                break
            except OSError:
                time.sleep(1)
        yield base
    finally:
        if proc.poll() is None:
            proc.terminate()
            _, status, usage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
            stats["peak_rss_bytes"] = usage.ru_maxrss * (1 if mac else 1024)
        stop.set()
        if mac:
            stats["host_swapout_bytes"] = (swapouts() - initial) * os.sysconf("SC_PAGE_SIZE")
        else:
            thread.join()


def run(args, sidecar=None):
    result = {"memory": {}, "rows": {}, "exact": {}}
    mode = "fast" if sidecar else "strict"
    with server(args, sidecar, result["memory"]) as base:
        def complete(prompt, n, fast=bool(sidecar), **kw):
            start = time.monotonic()
            res = request(base, "/completion", prompt=prompt, n_predict=n,
                          temperature=kw.pop("temperature", 0), seed=42, return_tokens=True,
                          model="qwen:fast" if fast else "qwen", **kw)
            res["timings"]["wall_ms"] = (time.monotonic() - start) * 1000
            if res["timings"]["mode"] != ("fast" if fast else "strict") or not res["tokens"]:
                raise RuntimeError("wrong mode or empty generation")
            return res

        # Use token IDs to measure exactly 4096 prompt positions.
        ids = request(base, "/tokenize", content="The river crossed a quiet valley. " * 900,
                      add_special=True)["tokens"][:4096]
        if len(ids) != 4096:
            raise RuntimeError("short prompt")
        complete("A short warmup about mountains", 32, cache_prompt=False)
        for i in range(args.repeats):
            edit = f"Revision {i}\n" + "".join(f"def f{j}(x): return x + {j}\n" for j in range(100))
            cases = {
                "prose": f"Chapter {i+1}. The history of navigation begins",
                "code": f"# Example {i}\n# Implement a Python LRU cache with tests\nclass LRUCache:",
                "cold_edit": edit + "# Rewrite f99 to multiply instead\n",
                "warm_edit": edit + "# Rewrite f99 to multiply instead\n# Also update f98\n",
                "sampled": f"Story {i}. A traveler arrived at the harbor",
                "prefill4k": ids,
            }
            for name, prompt in cases.items():
                r = complete(prompt, 128, temperature=0.7 if name == "sampled" else 0,
                             cache_prompt=name in ("cold_edit", "warm_edit"))
                t = r["timings"]
                if name == "prefill4k" and (t["prompt_n"] != 4096 or t["cache_n"]):
                    raise RuntimeError("expected cold 4K prefill")
                if name == "warm_edit" and t["cache_n"] < 256:
                    raise RuntimeError(f"warm edit missed prefix {t}")
                if name == "cold_edit" and t["cache_n"] > 8:
                    raise RuntimeError("unexpected cold edit cache hit")
                result["rows"].setdefault(name, []).append(dict(t, tokens=r["tokens"]))

        for label, prompt, expected in [
            ("math", "12 * 13 = 156\n17 * 19 =", "323"),
            ("code", "def square(x):\n    return x * x\n\ndef cube(x):\n    return", "x * x * x"),
            ("json", 'one: {"n":1}\ntwo: {"n":2}\nthree:', '{"n":3}'),
        ]:
            r = complete(prompt, 24, stop=["\n"], cache_prompt=False)
            result["exact"][label] = r["content"].strip() == expected

        # Collect logits separately so requesting probabilities cannot skew speed.
        prompt = "The capital of France is Paris. The capital of Japan is"
        r = complete(prompt, 32, n_probs=20, cache_prompt=False)
        result["probs"] = r["completion_probabilities"]
        result["strict_replay"] = complete(prompt, 32, fast=False, cache_prompt=True)["tokens"]
        print(mode, result["memory"], flush=True)
    return result


def compare(base, fast):
    ratios, agreement = {}, {}
    for name, rows in base["rows"].items():
        pairs = list(zip(rows, fast["rows"][name], strict=True))
        ratios[name] = statistics.median(b["predicted_per_second"] / a["predicted_per_second"]
                                         for a, b in pairs)
        agreement[name] = statistics.mean(
            sum(x == y for x, y in zip(a["tokens"], b["tokens"])) /
            max(len(a["tokens"]), len(b["tokens"])) for a, b in pairs)
    # KL on common top-20 IDs plus one residual bucket, only at shared histories.
    # Skip the first (strict prefill) prediction.
    kl = []
    for i, (a, b) in enumerate(zip(base["probs"], fast["probs"])):
        if i:
            p, q = [{v["id"]: math.exp(v["logprob"]) for v in r["top_logprobs"]} for r in (a, b)]
            keys = p.keys() & q.keys()
            if keys:
                def buckets(d):
                    vals = [d[k] for k in sorted(keys)]
                    return vals + [max(0, 1 - sum(vals))]
                kl.append(sum(x * math.log(x / max(y, 1e-30))
                              for x, y in zip(buckets(p), buckets(q)) if x))
        if a["id"] != b["id"]:
            break
    speed = statistics.geometric_mean(ratios.values())
    quality = statistics.mean(v for k, v in agreement.items() if k != "sampled")
    passed = (speed >= 1.9 and quality >= 0.95 and bool(kl)
              and base["strict_replay"] == fast["strict_replay"]
              and all(all(r["exact"].values()) and "peak_rss_bytes" in r["memory"]
                      and r["memory"].get("VmSwap", r["memory"].get("host_swapout_bytes")) == 0
                      and any(t.get("draft_n", 0) for rows in r["rows"].values() for t in rows)
                      for r in (base, fast)))
    return dict(speed=speed, ratios=ratios, agreement=agreement, greedy_agreement=quality,
                kl_rows=len(kl), common_top20_kl=statistics.mean(kl) if kl else None, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("--q6k", action="store_true")
    parser.add_argument("--draft")
    parser.add_argument("--server", default="target/release/oxe-server")
    parser.add_argument("--oxw", default="target/release/oxw")
    parser.add_argument("--server-arg", action="append", default=[])
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("qualification.json"))
    args = parser.parse_args()
    if args.repeats < 1 or args.output.exists() or args.output.is_symlink():
        parser.error("use positive repeats and a new output path")
    report = dict(host=platform.platform(), model=args.model, strict=run(args), gates={})
    with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
        for profile in (["q4k", "q6k"] if args.q6k else ["q4k"]):
            dst = Path(tmp) / "dense.oxw"
            digest = subprocess.check_output([args.oxw, "compile-fast-dense", "--profile",
                                              profile, args.model, str(dst)], text=True).strip()
            sidecar = dst.rename(dst.with_name(digest + ".oxw"))
            report[profile] = run(args, sidecar)
            report[profile]["digest"] = digest
            report["gates"][profile] = compare(report["strict"], report[profile])
            sidecar.unlink()
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
    print(json.dumps(report["gates"], indent=2))
    return int(not all(g["passed"] for g in report["gates"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
