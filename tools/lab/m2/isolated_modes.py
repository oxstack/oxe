#!/usr/bin/env python3
"""Run one arm per server process by default. Emit one JSON record per response."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import time
import threading
import urllib.request


def temperature():
    return max(int(p.read_text()) for p in Path("/sys/class/thermal").glob("thermal_zone*/temp"))


def run(args, arm, resident_arms=None):
    session = "wave7"
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    prefill = ",".join(map(str, [4, 5, 6, 7] + list(range(args.prefill_e))))
    cmd = [
        args.server, "--host", "127.0.0.1", "--port", str(port),
        "--alias", "lab", "--fast-alias", "lab:fast", "--turbo-alias", "lab:turbo",
        "--engine", "oxe", "--model", args.target, "--ctx-size", str(args.context),
        "--ubatch-size", "64", "--no-idle-reprefill",
        "--oxe-cpus", "4,5,6,7", "--oxe-prefill-cpus", prefill,
    ]
    if arm == "plain":
        cmd.extend(["--spec-type", "none"])
    else:
        spec = "draft-dflash2" if args.model == "nano" else "draft-dspark"
        cmd.extend(["--draft-model", args.draft, "--spec-type", spec, "--spec-draft-n-max", "7"])
    env = dict(os.environ, OXE_FORGE_DISPATCH="off", OXE_WEIGHTS="file", OXE_THERMAL_PACE="auto")
    env.pop("OXE_FORGE_PROFILE", None)
    if args.shadow:
        env["OXE_SHADOW_STRICT"] = "on"

    def request(case, prompt, *, cool=True):
        deadline = time.monotonic() + 180
        while cool and temperature() > (64500 if case == "4K" else 68500):
            if time.monotonic() > deadline:
                raise TimeoutError("cooldown")
            time.sleep(0.1)
        alias = "lab" if case == "prime" or arm in ("plain", "strict") else "lab:" + arm
        body = dict(messages=[dict(role="user", content=prompt)], model=alias,
                    cache_prompt=case == "warm", max_tokens=96, temperature=0.,
                    stream=False, chat_template_kwargs=dict(enable_thinking=False))
        req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json", "X-Oxe-Session": session})
        peak = temperature()
        done = threading.Event()

        # Record busy efficiency CPUs from per-thread execution time. Ignore
        # tiny scheduling bursts and threads which exit during the sample.
        efficiency_samples = [0] * 5

        def sample():
            nonlocal peak
            previous = {}
            while not done.wait(0.25):
                peak = max(peak, temperature())
                if args.prefill_e:
                    active = set()
                    for stat in Path(f"/proc/{server.pid}/task").glob("*/stat"):
                        try:
                            fields = stat.read_text().rsplit(")", 1)[1].split()
                        except FileNotFoundError:
                            continue
                        cpu = int(fields[36])
                        ticks = int(fields[11]) + int(fields[12])
                        if cpu < 4 and ticks - previous.get(stat, ticks) >= os.sysconf("SC_CLK_TCK") / 10:
                            active.add(cpu)
                        previous[stat] = ticks
                    efficiency_samples[len(active)] += 1

        def major_faults():
            # Field 12 follows the parenthesized comm, which may contain spaces.
            stat = Path(f"/proc/{server.pid}/stat").read_text()
            return int(stat.rsplit(")", 1)[1].split()[9])

        initial_faults = major_faults()
        monitor = threading.Thread(target=sample)
        monitor.start()
        start = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=1200) as response:
                result = json.load(response)
        finally:
            elapsed = time.monotonic() - start
            done.set()
            monitor.join()
        status = Path(f"/proc/{server.pid}/status").read_text().splitlines()
        memory = {line.split(":")[0]: int(line.split()[1]) * 1024 for line in status
                  if line.startswith(("VmRSS:", "VmHWM:", "VmSwap:", "RssAnon:", "RssFile:"))}
        with urllib.request.urlopen(url + "/status", timeout=10) as response:
            shadow = json.load(response)["shadow_strict"]
        with urllib.request.urlopen(url + "/metrics", timeout=10) as response:
            pauses = next(int(line.split()[1]) for line in response
                          if line.startswith(b"oxe_thermal_pauses_total "))
        choice = result["choices"][0]
        answer = choice["message"]["content"]
        digest = hashlib.sha256(answer.encode()).hexdigest()
        record = dict(thermal_pauses=pauses, major_faults=major_faults() - initial_faults,
                      prefill_cpus=prefill, efficiency_samples=efficiency_samples, memory_bytes=memory, peak_mC=peak, wall_s=elapsed, shadow=shadow,
                      model=args.model, arm=arm, case=case, answer=answer,
                      finish=choice["finish_reason"], sha256=digest)
        for key in ("prompt_ms", "predicted_ms", "prompt_n", "cache_n", "predicted_n", "prompt_per_second",
                    "predicted_per_second", "draft_n", "draft_n_accepted"):
            record[key] = result["timings"].get(key)
        print(json.dumps(record), flush=True)
        if args.shadow and not shadow["rows"]:
            raise RuntimeError("empty shadow probe")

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
        if args.shadow:
            # An ordinary strict prime would leave a nonempty cache and skip the probe.
            request("shadow", "Return only the word Ready.")
            return
        for index, arm in enumerate(resident_arms or [arm]):
            # Independent workspace SAM history per arm on one resident engine.
            if resident_arms:
                session = f"resident-{index}"
            request("prime", "Return only the word Ready.")
            if not (args.long or args.sweep or args.sustained):
                request("prose", "Explain in one short sentence why ice is slippery.")
                request("code", "Write a Rust function double that doubles an i32. Return only the function, no markdown.")
                edit = "Rename inc to add_one. Output only the updated Rust function.\nfn inc(x: i32) -> i32 { x + 1 }"
                request("cold", edit)
                request("warm", edit)
                if args.summary:
                    request("summary", "Summarize in one sentence. The bridge closed on Monday for "
                            "maintenance. Buses used the north road for two days. The bridge "
                            "reopened on Wednesday and buses resumed their usual route.")
        if not args.short:
            # Keep complete inventory records and leave room for the chat template.
            items = ["cups", "bowls", "plates", "forks", "spoons", "bottles", "mugs"]
            records = [f"Box {i} contains {i * 17 % 89 + 1} {items[i % len(items)]} on shelf {i % 41}."
                       for i in range(1, 513)]
            def inventory(count):
                return ("Read this inventory.\n" + "\n".join(records[:count]) +
                        "\nThe final box contains a compass.\n\n"
                        "What is inside the final box? Answer with one word only.")
            lo, hi = 0, len(records)
            while lo + 1 < hi:
                mid = (lo + hi) // 2
                body = json.dumps({"content": inventory(mid)}).encode()
                req = urllib.request.Request(url + "/tokenize", body, {"Content-Type": "application/json"})
                with urllib.request.urlopen(req, timeout=10) as response:
                    size = len(json.load(response)["tokens"])
                if size <= (4120 if args.sustained else 4080):
                    lo = mid
                else:
                    hi = mid
            if args.sweep or args.sustained:
                # No cooldown or cache reuse within or between passes. Record
                # actual token counts including model-specific chat templates.
                lengths = (4096,) if args.sustained else (128, 512, 1024, 2048, 4096)
                for cycle in range(2):
                    for length in lengths:
                        request(f"sweep-{cycle}-{length}", inventory(lo * length // 4096), cool=False)
            else:
                request("4K", inventory(lo))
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
    parser.add_argument("--prefill-e", type=int, choices=(0, 2, 4), default=0,
                        help="add efficiency cores to the four performance cores during prefill")
    parser.add_argument("--resident", action="store_true",
                        help="share a draft process across short arms with separate sessions")
    parser.add_argument("--context", type=int, choices=(512, 4352), default=4352,
                        help="use a smaller KV allocation for short requests")
    parser.add_argument("--summary", action="store_true",
                        help="append a short summary to each set of decode requests")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--sustained", action="store_true",
                       help="two consecutive uncached inventory requests above 4096 tokens")
    group.add_argument("--short", action="store_true")
    group.add_argument("--long", action="store_true")
    group.add_argument("--shadow", action="store_true",
                       help="probe relaxed aliases on empty caches and require shadow rows")
    group.add_argument("--sweep", action="store_true",
                       help="two uninterrupted variable-length inventory passes per arm")
    parser.add_argument("--arms", nargs="+", choices=["plain", "strict", "fast", "turbo"],
                        default=None)
    options = parser.parse_args()
    if options.context == 512 and not options.short:
        parser.error("the smaller context requires --short")
    if options.arms is None:
        options.arms = ("fast turbo turbo fast" if options.shadow else
                        "plain strict fast turbo turbo fast strict").split()
    if options.shadow and any(arm in ("plain", "strict") for arm in options.arms):
        parser.error("--shadow requires relaxed arms")
    if options.resident:
        if not options.short or "plain" in options.arms[1:]:
            parser.error("--resident requires --short and allows plain only as the first arm")
        if options.arms[0] == "plain":
            run(options, "plain")
        arms = [mode for mode in options.arms if mode != "plain"]
        if arms:
            run(options, arms[0], arms)
    else:
        for mode in options.arms:
            run(options, mode)
