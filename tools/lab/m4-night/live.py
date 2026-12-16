"""Run from the repository root with two Flash binaries and a local GGUF."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import struct
import subprocess
import tempfile
import time
import urllib.request


def encode(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode()


def digest(ids):
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


def post(path, body, session):
    req = urllib.request.Request(URL + path, encode(body),
                                 {"Content-Type": "application/json", "X-Oxe-Session": session})
    with urllib.request.urlopen(req, timeout=900) as response:
        return json.load(response)


def prepare():
    source = subprocess.check_output(
        ["git", "show", "v0.5.18:crates/server/src/workspace_sam.rs"]).decode() * 2
    prompts = json.loads(Path("docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json").read_text())["prompts"]

    def render(case, text):
        content = prompts[case]["template"].replace("{slice}", text)
        return post("/apply-template", dict(messages=[dict(role="user", content=content)],
                    return_tokens=True, chat_template_kwargs=dict(enable_thinking=False)), "prep")["tokens"]

    long_ids = render("prefill2k", source)
    assert len(long_ids) > 16384
    cases = {name: (long_ids[:n-32] + long_ids[-32:], 64)
             for name, n in [("4k", 4096), ("16k", 16384)]}
    for name in ("prose", "code", "edit"):
        spec = prompts[name]
        cases[name] = render(name, source[:spec["slice_chars"]]), spec["max_tokens"]
    cases["warm"] = cases["edit"]
    cases["sample"] = cases["prose"][0], 48
    return cases


def cpu_seconds(pid):
    minutes, seconds = subprocess.check_output(["ps", "-p", str(pid), "-o", "time="]).split(b":")
    return 60 * int(minutes) + float(seconds)


def run(args, arm, cases):
    binary = args.trial if arm == "trial" else args.base
    command = [str(binary.resolve()), "--host", "127.0.0.1", "--port", "19963",
               "--alias", "lab", "--model", str(args.model), "--ctx-size", "18432",
               "--no-idle-reprefill", "--ubatch-size", "2048", "--engine", "qwen4",
               "--flash-threads", "8", "--flash-threads-batch", "8"]
    if arm in ("plain", "prepare"):
        command += ["--spec-type", "none"]
    rows = []
    with tempfile.TemporaryDirectory() as cache:
        env = dict(os.environ, XDG_CACHE_HOME=cache, OXE_METAL="auto", OMP_NUM_THREADS="8",
                   KMP_BLOCKTIME="0", OXE_BATCH_MAX_SEQS="1")
        proc = subprocess.Popen(command, env=env, stdout=subprocess.DEVNULL)
        try:
            for _ in range(3000):
                if proc.poll() is not None:
                    raise RuntimeError("server exited")
                try:
                    with urllib.request.urlopen(URL + "/health", timeout=1) as health:
                        if health.status == 200:
                            break
                except OSError:
                    pass
                time.sleep(.03)
            else:
                raise TimeoutError("health")
            if arm == "prepare":
                return prepare()
            for name, (ids, n) in cases.items():
                sampled = name == "sample"
                if sampled and arm == "plain":
                    continue
                body = dict(prompt=ids, n_predict=n, temperature=.6 if sampled else 0.,
                            return_tokens=True, cache_prompt=name == "warm")
                if sampled:
                    body["seed"] = 42
                start = time.monotonic()
                res = post("/completion", body, "edit" if name == "warm" else name)
                wall = 1000 * (time.monotonic() - start)
                timing = res["timings"]
                assert timing["mode"] == "strict" and res["tokens"] and not res["truncated"]
                assert timing["cache_n"] == (len(ids) if name == "warm" else 0)
                rows.append(dict(case=name, input_sha256=digest(ids), ids_sha256=digest(res["tokens"]),
                                 timings=timing, wall_ms=wall))
            time.sleep(2)
            before = cpu_seconds(proc.pid)
            start = time.monotonic()
            time.sleep(3)
            idle = 100 * (cpu_seconds(proc.pid) - before) / (time.monotonic() - start)
        finally:
            if proc.returncode is None:
                try:
                    os.kill(proc.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                _, status, usage = os.wait4(proc.pid, 0)
                proc.returncode = os.waitstatus_to_exitcode(status)
            if proc.returncode:
                raise RuntimeError(f"server exited with status {proc.returncode}")
    return dict(arm=arm, rows=rows, peak_rss_bytes=usage.ru_maxrss, idle_cpu_pct=idle)


if __name__ == "__main__":
    URL = "http://127.0.0.1:19963"
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("base", "trial", "model"):
        parser.add_argument(arg, type=Path)
    parser.add_argument("--probe-ids", type=Path, help="write the diagnostic token file")
    args = parser.parse_args()
    cases = run(args, "prepare", {})
    if args.probe_ids:
        with args.probe_ids.open("x") as f:
            print(*(cases["prose"][0] + cases["edit"][0]), file=f)
    for arm in ("plain", "base", "trial", "trial", "base", "base", "trial"):
        print(json.dumps(run(args, arm, cases)), flush=True)
