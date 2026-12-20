"""Compare two release servers with an isolated local Qwen4 UD-Q4_K_S fixture.

Run from the repo root. Pass shard one and keep its existing R4 cache beside it.
The prompts come from live.prepare(), including its v0.5.18 Git fixture.
"""
import argparse
import json
import os
from pathlib import Path
import socket
import subprocess
import tempfile
import time
import urllib.request

import live
import wave_m3


def measure(binary, model, out, label):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    live.URL = f"http://127.0.0.1:{port}"
    command = [binary.resolve(), "--host", "127.0.0.1", "--port", str(port),
               "--alias", "lab", "--model", model.resolve(), "--ctx-size", "18432",
               "--no-idle-reprefill", "--reasoning", "off", "--engine", "qwen4"]
    rows = []
    with tempfile.TemporaryDirectory(dir=out) as home, (out / f"{label}.log").open("w") as log:
        env = {k: v for k, v in os.environ.items() if not k.startswith(("OXE_", "OXN_"))}
        env.update(HOME=home, XDG_CACHE_HOME=home, TMPDIR=home)
        child = subprocess.Popen(command, env=env, stdout=log, stderr=log)
        try:
            for _ in range(1800):
                if child.poll() is not None:
                    raise RuntimeError(f"{label} failed to start")
                try:
                    with urllib.request.urlopen(live.URL + "/health", timeout=2) as response:
                        if response.status == 200:
                            break
                except OSError:
                    time.sleep(.1)
            else:
                raise TimeoutError(label)
            cases = live.prepare()
            for name in ("4k", "16k", "prose", "code", "edit", "warm", "sample"):
                ids, limit = cases[name]
                limit = min(limit, 32 if name in ("4k", "16k") else 96)
                row = wave_m3.measure(name, ids, limit, name in ("edit", "warm"), name == "sample")
                if row["cache_n"] != (len(ids) if name == "warm" else 0):
                    raise RuntimeError(f"{label} {name} unexpected cache reuse")
                if name != "sample" and not row["exactness_sha256"]:
                    raise RuntimeError(f"{label} {name} missing score receipt")
                row["ids_sha256"] = live.digest(row["tokens"])
                rows.append(row)
                print(label, name, row["prompt_per_second"], row["predicted_per_second"], flush=True)
        finally:
            if child.poll() is None:
                child.terminate()
                _, status, usage = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(status)
            else:
                raise RuntimeError(f"{label} exited during benchmark")
    if child.returncode:
        raise RuntimeError(f"{label} failed with status {child.returncode}")
    (out / f"{label}.json").write_text(json.dumps(dict(peak=usage.ru_maxrss, rows=rows), indent=2))
    return [(r["input_sha256"], r["tokens"], r["exactness_sha256"]) for r in rows]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("base", "trial", "model", "out"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    baseline = measure(args.base, args.model, args.out.resolve(), "base")
    trial = measure(args.trial, args.model, args.out.resolve(), "trial")
    if baseline != trial:
        raise SystemExit("input, token or target score mismatch")
