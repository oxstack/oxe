#!/usr/bin/env python3
"""Yoga (12-core X Elite, Linux, production ggml installed):
    python3 tools/tsunami4/deadline_replay.py

Run the filled single-layer synthetic QSA benchmark on the local SSD.
One scan thread and one pager owner. Each pass writes 1.3125 GiB across
three fixtures, peak 1 GiB. Timings exclude directory construction,
fixture setup and the scalar attention oracle. No model decode rate is
inferred. A 1 ms deadline would consume 10 ms across ten serial layers,
with no time left for the rest of a 100 token/s decode.
"""
import argparse
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ssd", type=Path, default=Path.home() / ".cache")
    parser.add_argument("--deadline-ms", type=float, default=1.0)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    args.ssd.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.ssd).free < 2 << 30:
        parser.error("need at least 2 GiB free on --ssd")
    print(platform.platform(), "available CPUs", len(os.sched_getaffinity(0)), flush=True)
    subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, check=True)
    subprocess.run(["findmnt", "-T", args.ssd, "-o", "TARGET,SOURCE,FSTYPE"], check=True)
    with tempfile.TemporaryDirectory(dir=args.ssd.resolve()) as scratch:
        env = dict(os.environ, TMPDIR=scratch, CARGO_PROFILE_TEST_OPT_LEVEL="3",
                   CARGO_PROFILE_TEST_DEBUG="0")
        build = subprocess.run(
            ["cargo", "test", "--locked", "-p", "qwen4exp", "--lib",
             "--no-run", "--message-format=json-render-diagnostics"],
            cwd=root, env=env, check=True, text=True, stdout=subprocess.PIPE)
        binary, = [item["executable"] for item in map(json.loads, build.stdout.splitlines())
                   if item.get("executable") and item["target"]["name"] == "qwen4exp"]
        result = subprocess.run(
            ["systemd-run", "--user", "--scope", "-p", "MemoryMax=13G",
             "-p", "MemorySwapMax=0", binary, "filled_context_overlap",
             "--ignored", "--nocapture"],
            cwd=root, env=env, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        print(result.stdout)
        result.check_returncode()
        pairs = {}
        for line in result.stdout.splitlines():
            if "T5-C {" in line:
                row = json.loads(line.split("T5-C ", 1)[1])
                pairs[row["tokens"], row["credits"]] = row["total_ns"] / 1e6
        for tokens in (65536, 262144, 1048576):
            sync, early = pairs[tokens, 0], pairs[tokens, 48]
            print(f"{tokens} tokens, pruned synchronous {sync:.3f} ms, "
                  f"early {early:.3f} ms, deadline slack {args.deadline_ms - early:+.3f} ms")


if __name__ == "__main__":
    main()
