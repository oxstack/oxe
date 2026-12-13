"""Measure a fresh loopback server for each Nanbeige or MiniCPM5 decode arm."""

import argparse
import hashlib
import json
import os
import socket
import subprocess
import time
import urllib.request

PROMPT = "Write a Python function that returns the first n Fibonacci numbers.\n\ndef fibonacci(n):\n"


def run(args, arm):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    cmd = [
        args.server, "-m", args.model, "--host", "127.0.0.1", "--port", str(port),
        "--ctx-size", "2048", "--alias", "dual", "--oxe-cpus", "0,1,2,3,4,5,6,7",
        "--no-warmup", "--spec-type", "none" if arm == "plain" else "draft-" + args.spec,
    ]
    if arm != "plain":
        cmd.extend(["--draft-model", args.draft, "--spec-draft-n-max", "7"])
    env = dict(os.environ, OXE_NPU_VERIFY="1" if arm == "verify" else "0")
    if arm in ("resident", "verify"):
        cmd.extend(["--oxe-npu-prefill", "device"])
        env["OXE_NPU_STRICT"] = "1"
    proc = subprocess.Popen(cmd, env=env)
    try:
        deadline = time.monotonic() + 180
        while proc.poll() is None and time.monotonic() < deadline:
            try:
                with client.open(url + "/health", timeout=2):
                    break
            except OSError:
                time.sleep(0.2)
        else:
            raise RuntimeError(f"startup failed for {arm}")
        body = json.dumps(dict(
            prompt=PROMPT, temperature=0, seed=7, n_predict=96, ignore_eos=True,
            cache_prompt=False, return_tokens=True, stream=False,
        )).encode()
        request = urllib.request.Request(
            url + "/completion", body, {"Content-Type": "application/json"}
        )
        start = time.monotonic()
        with client.open(request, timeout=300) as response:
            result = json.load(response)
        wall = time.monotonic() - start
        tokens = result["tokens"]
        if not tokens or len(tokens) != result["timings"]["predicted_n"]:
            raise ValueError("incomplete token output")
        digest = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
        print(json.dumps(dict(arm=arm, wall_s=wall, wall_tps=len(tokens) / wall,
                              sha256=digest, timings=result["timings"])), flush=True)
        return tokens
    finally:
        if proc.poll() is None:
            proc.terminate()
        status = proc.wait()
        if status != 0:
            raise RuntimeError(f"{arm} exit {status}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model")
    parser.add_argument("draft")
    parser.add_argument("spec", choices=["dflash2", "dspark"])
    parser.add_argument("--server", default="target/release/oxe-server")
    args = parser.parse_args()
    reference = run(args, "plain")
    arms = ["draft", "resident", "verify"] if args.spec == "dflash2" else ["draft"]
    for arm in arms:
        tokens = run(args, arm)
        print(json.dumps(dict(arm=arm, exact=tokens == reference)), flush=True)
        if arm != "verify" and tokens != reference:
            raise RuntimeError(f"strict parity failed for {arm}")
