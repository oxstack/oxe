#!/usr/bin/env python3
"""Run one arm per server process. Emit one JSON record per response."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import urllib.request


def temperature():
    return max(int(p.read_text()) for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"))


def run(args, arm):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        args.server, "--host", "127.0.0.1", "--port", str(port),
        "--alias", "lab", "--fast-alias", "lab:fast", "--turbo-alias", "lab:turbo",
        "--engine", "oxe", "--model", args.target, "--ctx-size", "4352",
        "--ubatch-size", "64", "--no-idle-reprefill",
        "--oxe-cpus", "4,5,6,7", "--oxe-prefill-cpus", "4,5,6,7",
    ]
    if arm == "plain":
        cmd.extend(["--spec-type", "none"])
    else:
        spec = "draft-dflash2" if args.model == "nano" else "draft-dspark"
        cmd.extend(["--draft-model", args.draft, "--spec-type", spec, "--spec-draft-n-max", "7"])
    env = dict(os.environ, OXE_FORGE_DISPATCH="off", OXE_WEIGHTS="file", OXE_THERMAL_PACE="auto")
    env.pop("OXE_FORGE_PROFILE", None)

    def request(case, prompt):
        deadline = time.monotonic() + 180
        while temperature() > (64500 if case == "4K" else 68500):
            if time.monotonic() > deadline:
                raise TimeoutError("cooldown")
            time.sleep(0.1)
        alias = "lab" if case == "prime" or arm in ("plain", "strict") else "lab:" + arm
        body = dict(messages=[dict(role="user", content=prompt)], model=alias,
                    cache_prompt=case == "warm", max_tokens=96, temperature=0.,
                    stream=False, chat_template_kwargs=dict(enable_thinking=False))
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "X-Oxe-Session": "wave7"})
        with urllib.request.urlopen(req, timeout=1200) as response:
            result = json.load(response)
        choice = result["choices"][0]
        answer = choice["message"]["content"]
        digest = hashlib.sha256(answer.encode()).hexdigest()
        record = dict(model=args.model, arm=arm, case=case, answer=answer,
                      finish=choice["finish_reason"], sha256=digest)
        for key in ("prompt_n", "cache_n", "predicted_n", "prompt_per_second",
                    "predicted_per_second", "draft_n", "draft_n_accepted"):
            record[key] = result["timings"].get(key)
        print(json.dumps(record), flush=True)

    server = subprocess.Popen(cmd, env=env)
    try:
        deadline = time.monotonic() + 180
        while server.poll() is None and time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(url + "/health", timeout=3):
                    break
            except OSError:
                time.sleep(0.3)
        else:
            raise RuntimeError("server unavailable")
        request("prime", "Return only the word Ready.")
        if not args.long:
            request("prose", "Explain in one short sentence why ice is slippery.")
            request("code", "Write a Rust function double that doubles an i32. Return only the function, no markdown.")
            edit = "Rename inc to add_one. Output only the updated Rust function.\nfn inc(x: i32) -> i32 { x + 1 }"
            request("cold", edit)
            request("warm", edit)
        if not args.short:
            request("4K", "Read this repeated word list. " + "apple " * 4040 +
                    "Reply with only the repeated word.")
    finally:
        if server.poll() is None:
            server.terminate()
        server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["nano", "mini"])
    parser.add_argument("target")
    parser.add_argument("draft")
    parser.add_argument("--server", default="target/release/oxe-server")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--short", action="store_true")
    group.add_argument("--long", action="store_true")
    parser.add_argument("--arms", nargs="+", choices=["plain", "strict", "fast", "turbo"],
                        default="plain strict fast turbo turbo fast strict".split())
    options = parser.parse_args()
    for mode in options.arms:
        run(options, mode)
