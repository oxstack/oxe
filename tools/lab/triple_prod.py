"""Run a strict HTTP comparison on an attended X Plus. See TRIPLE-SILICON-PROD.md."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import struct
import subprocess
import time
import urllib.request


def cases(model):
    period = " red green blue yellow orange purple black white"
    conflict = period * 2 + " green" + period[4:] + period * 29
    code = "".join(f"def increment_{i}(x):\n    return x + {i}\n\n" for i in range(23))
    fresh = code + "def increment_23(x):\n"
    # Qwen4's recurrent state restores at the prompt checkpoint. Edit the
    # generated function body there. MiniCPM can rewind into the signature.
    warm = (fresh + "    if x is None:\n        return 23\n    return"
            if model == "qwen" else code + "def increment_23(value):\n")
    prompts = {
        "prose": "The lighthouse keeper watched the dawn spread across the bay. "
                 "Describe the next few minutes in precise, vivid prose.\n",
        "fresh": fresh,
        "warm": warm,
        # A late wrong continuation follows a longer, more recent match.
        "late": (period * 26 + " black black" + period * 2 + " green"
                 + period[4:] + period * 2 + " black black" + period),
        "conflict": conflict,
        "repeat": period * 32,
    }
    if model == "qwen":
        # Exercise dispatch before diverse prose and code fill the expert
        # cache. Low-memory fallback is a separate outcome.
        order = ("late", "conflict", "repeat", "prose", "fresh", "warm")
        return {name: prompts[name] for name in order}
    return prompts


def api(route, **body):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request("http://127.0.0.1:18371/" + route, data,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as response:
        return json.load(response)


def ticks(proc):
    return sum(map(int, (proc / "stat").read_text().split()[13:15]))


def child_ticks(proc):
    # cutime and cstime are charged when the server reaps the helper.
    return sum(map(int, (proc / "stat").read_text().split()[15:17]))


def run(args, mode, audit):
    tag = f"{args.model}-{mode}-{'audit' if audit else 'time'}"
    cmd = [args.server, "--ctx-size", "1024", "--port", "18371",
           "--no-idle-reprefill"]
    if args.model == "mini":
        root = args.models / "MiniCPM5-15B-A2.5B-GGUF"
        cmd += ["--model", root / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                "--draft-model", root / "MiniCPM5-15B-A2.5B-DSpark.gguf",
                "--spec-type", "draft-dspark", "--spec-draft-n-max", "7",
                "--oxe-cpus", "0,1,2,3,4,5"]
    else:
        root = args.models / "Qwen4-35B-A3B-GGUF/UD-Q4_K_S"
        cmd += ["--engine", "qwen4", "--model",
                root / "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
                "--flash-threads", "6", "--flash-threads-batch", "6"]
    env = dict(os.environ, OXE_TRIPLE_AUDIT=str(int(audit)), OXE_BATCH_MAX_SEQS="1")
    if mode == "auto":
        env.pop("OXE_TRIPLE_SILICON", None)  # exercise the default
    else:
        env["OXE_TRIPLE_SILICON"] = mode
    path = args.output / (tag + ".log")
    results = {}
    with path.open("w") as log:
        server = subprocess.Popen(cmd, stderr=log, stdout=log, env=env)
        proc = Path(f"/proc/{server.pid}")
        try:
            for _ in range(1500):
                if server.poll() is not None:
                    raise RuntimeError(path.read_text()[-1500:])
                if "oxe-server listening on" in path.read_text():
                    api("health")
                    break
                time.sleep(0.1)
            else:
                raise TimeoutError("server startup")
            for name, prompt in cases(args.model).items():
                prior = child_ticks(proc)
                start = time.perf_counter()
                res = api("completion", prompt=prompt, temperature=0, n_predict=65,
                          return_tokens=True, cache_prompt=True, ignore_eos=True)
                dt = time.perf_counter() - start
                time.sleep(0.15)  # outside HTTP timing, allow asynchronous teardown
                children = child_ticks(proc) - prior
                ids = res["tokens"]
                sha = hashlib.sha256(struct.pack("<65I", *ids)).hexdigest()
                tm = res["timings"]
                if name == "warm" and not tm["cache_n"]:
                    raise RuntimeError("warm edit did not reuse the prefix")
                results[name] = sha
                print(tag, name, res["tokens_evaluated"], tm["cache_n"],
                      round(65 / dt, 3), round(tm["predicted_per_second"], 3),
                      round(dt * 1000, 2), children, sha, flush=True)
            time.sleep(1)
            before = ticks(proc)
            time.sleep(5)
            hwm = next(s for s in (proc / "status").read_text().splitlines()
                       if s.startswith("VmHWM"))
            print(tag, "idle ticks", ticks(proc) - before, hwm, flush=True)
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGTERM)
            server.wait()
    rows = re.findall(r"rows=65 vocab=(\d+) sha256=([a-f0-9]{64})", path.read_text())
    if audit:
        jobs = re.findall(r"oxe-triple: jobs=(\d+)", path.read_text())
        if mode != "off" and not any(int(j) > 1 for j in jobs):
            raise RuntimeError(f"no device lookahead in {path}")
        if mode == "off" and jobs:
            raise RuntimeError(f"unexpected device activity in {path}")
        if len(rows) != len(results):
            raise RuntimeError(f"incomplete logit trace in {path}")
        for name, row in zip(results, rows):
            print(tag, name, "logits", *row, flush=True)
        for line in path.read_text().splitlines():
            if line.startswith("oxe-triple: jobs="):
                print(tag, line, flush=True)
    return results, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["mini", "qwen"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", type=Path, default=Path("target/release/oxe-server"))
    parser.add_argument("--models", type=Path, default=Path("/mnt/data/models"))
    args = parser.parse_args()
    group = next(line[4:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                 if line.startswith("0::/"))
    if (Path("/sys/fs/cgroup") / group / "memory.swap.max").read_text().strip() != "0":
        raise RuntimeError("run in a MemorySwapMax=0 scope")
    args.output.mkdir(exist_ok=True, parents=True)
    expected = None
    for audit in (True, False):
        for mode in ("off", "auto", "on"):
            tokens, rows = run(args, mode, audit)
            if expected is None:
                expected = tokens
            if expected != tokens:
                raise RuntimeError(f"{mode}: token mismatch")
            if audit:
                if mode == "off":
                    reference = rows
                elif reference != rows:
                    raise RuntimeError(f"{mode}: logit mismatch")


if __name__ == "__main__":
    main()
