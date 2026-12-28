#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One local visit under snapdragon_scope.sh. Emit anonymized JSON lines."""
import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import time

from v011_qual import PROMPT, GateFailure, quality, request, require, scheduler_delta, scheduler_sample

ORDER = [4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11, 0]
CASES = ("prose", "code", "cold", "warm", "4k")


def prompts(port):
    source = subprocess.check_output([
        "git", "show", "ad2f11b2:crates/server/src/workspace_sam.rs"
    ]).decode()
    edit = "Rewrite this function with clearer names.\n" + source[2000:3100]
    long = request(port, "/tokenize", {"content": source[:24000]})["tokens"][:4096]
    require(len(long) == 4096, "short input")
    return ("The first time I saw the northern lights, the sky",
            "fn fibonacci(n: usize) -> u64 {\n    match n {", edit,
            edit + "\nUse iterators. Here is the revised code:\nfn compute(", long)


def command(args, port):
    def team(width):
        return ",".join(map(str, ORDER[:width]))
    cmd = [args.server, "--model", args.model, "--port", str(port),
           "--host", "127.0.0.1", "--alias", "visit", "--ctx-size", "8192",
           "--ubatch-size", "2048", "--oxe-npu-prefill", "device",
           "--echo", "off", "--no-idle-reprefill"]
    if args.prefill is None and args.decode is None:
        return cmd + (["--draft-model", args.draft, "--draft", "7"] if args.draft else ["--draft", "3"])
    if args.draft:
        return cmd + ["--draft-model", args.draft, "--draft", "7",
                      "--oxe-cpus", team(args.decode), "--oxe-prefill-cpus", team(args.prefill)]
    return cmd + ["--draft", "3", "--oxe-cpus", team(max(args.prefill, args.decode)),
                  "--threads", str(args.decode), "--threads-batch", str(args.prefill)]


def check_log(log):
    data = log.read()
    require(b"continuing on CPU" not in data and b"recomputing MoE wave" not in data
            and not re.search(rb'moe_cpu_retries["=: ]+[1-9]', data), "device fallback")
    for line in data.splitlines():
        if line.startswith(b'oxe-server: npu-prefill {'):
            require(json.loads(line.split(b" ", 2)[2])["first_error"] is None, "device error")
    return re.findall(rb"oxe-triple: rows=32 vocab=\d+ sha256=([0-9a-f]{64})", data)


def measure(args, port, log, pid):
    inputs = prompts(port)
    modes = ("plain", "strict") if args.mode == "pair" else (args.mode,)
    mismatches = 0
    long_hashes = set()
    for cycle in range(args.cycles):
        plain = {}
        for mode in modes:
            actual = "strict" if mode == "plain" else mode
            for case, prompt in zip(CASES, inputs):
                if args.focus == "edits" and case == "4k":
                    continue
                if args.focus == "long" and case != "4k":
                    continue
                if args.profile_scheduler:
                    before = scheduler_sample(pid)
                result = request(port, "/completion", dict(
                    prompt=prompt, temperature=0, repeat_penalty=1, ignore_eos=True,
                    speculative=mode != "plain", oxe_mode=actual, n_predict=32,
                    cache_prompt=case in ("cold", "warm"), return_tokens=True))
                if args.profile_scheduler:
                    scheduler = scheduler_delta(before, scheduler_sample(pid))
                t = result["timings"]
                tokens = result["tokens"]
                require(len(tokens) == 32 and t["mode"] == actual, "unexpected mode or length")
                require((t["cache_n"] > 0) == (case == "warm"), "unexpected prefix reuse")
                require(case != "4k" or t["prompt_n"] == 4096, "changed long prompt")
                hashes = check_log(log)
                require(args.mode != "pair" or len(hashes) == 1, "missing or extra logit witness")
                audit = hashes[0].decode() if hashes else None
                row = dict(cycle=cycle, case=case, mode=mode, audit=audit,
                           ids=hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
                           prefill=t["prompt_per_second"], decode=t["predicted_per_second"],
                           prompt_n=t["prompt_n"], prompt_ms=t["prompt_ms"],
                           predicted_ms=t["predicted_ms"],
                           cached=t["cache_n"], drafted=t.get("draft_n", 0))
                if args.profile_scheduler:
                    row["scheduler"] = scheduler
                if case == "4k" and args.mode == "pair":
                    long_hashes.add((row["ids"], audit))
                if mode == "plain":
                    plain[case] = tokens, audit
                elif args.mode == "pair":
                    target, witness = plain[case]
                    row["matching_ids"] = sum(a == b for a, b in zip(tokens, target))
                    row["exact"] = tokens == target and audit == witness
                    mismatches += int(not row["exact"])
                print(json.dumps(row), flush=True)
    require(mismatches == 0, "strict mismatch")
    require(len(long_hashes) <= 1, "4K witness changed across cycles")


def check_fallbacks(port):
    props = request(port, "/props")
    require(props["speculative"]["fallback"] is None and
            all(v == 0 for k, v in props.items() if k.endswith("_fallbacks")), "backend fallback")



def quality_visit(args, port, log):
    """Check one JSON task and a small code contract without executing model output."""
    code = ("Output only Python source, no explanation or markdown. Define "
            "def add(a, b): with exactly one statement, return a + b.")
    passed = True
    for case, prompt in (("json", PROMPT), ("code", code)):
        ids = request(port, "/apply-template", {
            "messages": [{"role": "user", "content": prompt}], "return_tokens": True,
            "chat_template_kwargs": {"enable_thinking": False}
        })["tokens"]
        options = {}
        if case == "json":
            schema = dict(type="object", additionalProperties=False,
                          required=["sum", "sorted", "reason"], properties={
                              "sum": {"type": "integer"},
                              "sorted": dict(type="array", items={"type": "integer"},
                                             minItems=4, maxItems=4),
                              "reason": {"type": "string"}})
            options["response_format"] = dict(type="json_schema", json_schema=dict(
                name="arithmetic", strict=True, schema=schema))
        response = request(port, "/completion", dict(
            **options, prompt=ids, temperature=0, repeat_penalty=1, speculative=True,
            oxe_mode=args.mode, cache_prompt=False, return_tokens=True, n_predict=192))
        content = response["content"].strip()
        reason = None
        try:
            if case == "json":
                quality(content)
            else:
                expected = ast.parse("def add(a, b): return a + b")
                require(ast.dump(ast.parse(content)) == ast.dump(expected), "code contract")
            ok = True
        except (GateFailure, SyntaxError, ValueError) as exc:
            reason = f"{type(exc).__name__}: {exc}"
            ok = False
        check_log(log)
        effective = response["timings"]["mode"]
        stats = request(port, "/status")["shadow_strict"]
        print(json.dumps(dict(case=case, requested=args.mode, effective=effective,
                              passed=ok, reason=reason, shadow=stats)), flush=True)
        passed &= ok and effective == args.mode
    require(passed, "quality or effective mode mismatch")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--draft", help="MiniCPM5 DSpark file. Omit for Qwen4 MTP.")
    parser.add_argument("--server", default="target/release/oxe-server")
    parser.add_argument("--mode", choices=("pair", "strict", "fast", "turbo"), required=True)
    parser.add_argument("--cycles", type=int, choices=range(1, 21), default=1)
    parser.add_argument("--profile-scheduler", action="store_true",
                        help="report aggregate worker CPU time and runnable delay per replay request")
    for name in ("prefill", "decode"):
        parser.add_argument("--" + name, type=int, choices=range(1, 13))
    probes = parser.add_mutually_exclusive_group()
    probes.add_argument("--quality", action="store_true")
    probes.add_argument("--shadow", action="store_true")
    parser.add_argument("--focus", choices=("edits", "long"),
                        help="Pair diagnostics only. Edits retain prose and code to reset KV.")
    parser.add_argument("--expert-limit-mib", type=int, default=None,
                        help="Optional OXE_QWEN4_EXPERT_LIMIT_MIB cap (default: auto full residency).")
    args = parser.parse_args()
    if (args.prefill is None) != (args.decode is None):
        parser.error("specify both team widths or neither")
    if args.focus and args.mode != "pair":
        parser.error("focused diagnostics require pair mode")
    if args.shadow and (args.mode not in ("fast", "turbo") or args.cycles != 1):
        parser.error("shadow requires one fast or turbo visit")
    if args.quality and (args.mode == "pair" or args.cycles != 1):
        parser.error("quality requires one single-mode visit")
    group = Path("/sys/fs/cgroup") / Path("/proc/self/cgroup").read_text().strip().split("0::/")[-1]
    require(os.environ.get("OXN_ATTENDED") == "1" and
            (group / "memory.max").read_text().strip() == str(26 << 30) and
            (group / "memory.swap.max").read_text().strip() == "0", "use snapdragon_scope.sh")
    env = dict(os.environ, OXE_FORBID_FALLBACK="1", OXE_NPU_STRICT="1", OXE_PREWARM="1",
               OXE_TRIPLE_AUDIT="1" if args.mode == "pair" else "0")
    if args.expert_limit_mib is not None:
        env["OXE_QWEN4_EXPERT_LIMIT_MIB"] = str(args.expert_limit_mib)
    else:
        env.pop("OXE_QWEN4_EXPERT_LIMIT_MIB", None)
    if args.decode is not None:
        # Preserve the Round 7 comparison setup for explicit team sweeps.
        env.update(OXE_NPU_MOE_PCT="stable", OXE_NPU_DENSE_PCT="75",
                   OXE_QWEN4_VERIFY_DECODE_TEAM="1", OXE_PF_TILES="1021",
                   OXE_DSPARK_SAM="0", OXE_WORKSPACE_SAM="0", OXE_SAM_TREE_MIN_MATCH="0")
    if args.shadow:
        env["OXE_SHADOW_STRICT"] = "on"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        require(port != 8090, "reserved port")
    with tempfile.TemporaryDirectory(prefix="oxe-visit-") as tmp:
        path = Path(tmp) / "service.log"
        with path.open("wb") as err, path.open("rb") as log:
            proc = subprocess.Popen(command(args, port), env=env, stderr=err,
                                    stdout=subprocess.DEVNULL)
            try:
                until = time.monotonic() + 600
                while True:
                    require(proc.poll() is None and time.monotonic() < until, "startup failed")
                    try:
                        props = request(port, "/props")
                        require(props["model_alias"] == "visit", "unexpected server")
                        break
                    except OSError:
                        time.sleep(0.25)
                if not args.draft:
                    while b"qwen4-prewarm: complete" not in path.read_bytes():
                        require(proc.poll() is None and time.monotonic() < until, "prewarm failed")
                        time.sleep(0.5)
                if args.shadow:
                    result = request(port, "/completion", dict(
                        prompt="The first time I saw the northern lights, the sky",
                        temperature=0, repeat_penalty=1, speculative=True,
                        oxe_mode=args.mode, cache_prompt=False, n_predict=32))
                    stats = request(port, "/status")["shadow_strict"]
                    print(json.dumps(dict(requested=args.mode, effective=result["timings"]["mode"],
                                          shadow=stats)), flush=True)
                    require(stats["rows"] > 0 and not stats["fallbacks"]
                            and result["timings"]["mode"] == args.mode, "shadow check failed")
                elif args.quality:
                    quality_visit(args, port, log)
                else:
                    measure(args, port, log, proc.pid)
                check_fallbacks(port)
            except Exception:
                # Only fixed diagnostic categories may leave the process.
                data = path.read_bytes()
                for marker in (b"prefill initialization failed", b"prewarm: complete",
                               b"continuing on CPU", b"released prefill DMA",
                               b"thread spawn skipped", b"cannot restore original"):
                    if marker in data:
                        print(marker.decode(), file=sys.stderr)
                raise
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait()
            check_log(log)
            data = path.read_bytes()
            if args.mode == "pair":
                require(re.search(rb'moe_calls["=: ]+[1-9]', data), "missing device MoE witness")
            if b"hot slab " in data and b"failed (oxn_host_alloc_map" in data:
                print("reduced hot slab allocation", file=sys.stderr)
            require(proc.returncode == 0, "unclean shutdown")


if __name__ == "__main__":
    main()
