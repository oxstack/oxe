"""Measure one release server per configuration in a MemorySwapMax=0 user scope."""
import argparse
from collections import Counter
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

from triple_prod import cases


def api(route, **body):
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request("http://127.0.0.1:18372/" + route, data,
                                 {"Content-Type": "application/json"})
    start = time.perf_counter_ns()
    with urllib.request.urlopen(req, timeout=300) as response:
        raw = response.read()
    wall = time.perf_counter_ns() - start
    return json.loads(raw), wall


def prompts(model, *, wave17=False):
    short = cases(model)
    if wave17:
        code = "".join(f"pub fn increment_{i}(x: i32) -> i32 {{ x + {i} }}\n" for i in range(18))
        short["fresh"] = code + "pub fn increment_18(x: i32) -> i32 {"
        short["warm"] = (short["fresh"] + "\n    if x == 0 { return 18; }\n    x +"
                         if model == "qwen" else code + "pub fn increment_18(value: i32) -> i32 {")
    yield "prose", short["prose"]
    yield "fresh", short["fresh"]
    yield "warm", short["warm"]
    # Disable prefix reuse for these requests. Cut a fixed source by token count.
    root = Path(__file__).resolve().parents[2]
    src = (root / "crates/server/src/service.rs").read_text()
    for n, offset in ([(2112, 0), (4160, 20000)] if model == "mini" else [(5504, 0)]):
        text = f"Example {n} from a Rust HTTP server. Continue the source.\n" + src[offset:offset+32000]
        ids = api("tokenize", content=text, add_special=True)[0]["tokens"]
        if len(ids) < n:
            raise ValueError("source too short")
        yield str(n), ids[:n]


def wave17_metrics(prompt, ids, lines, traced):
    # The optional scratch observer emits one record per remote invocation.
    # Keep missing counters distinct from observed requests with no RPCs.
    data = {"ids": ids, "id52": ids[51], "id53": ids[52]}
    pp = prompt if isinstance(prompt, list) else api("tokenize", content=prompt, add_special=True)[0]["tokens"]
    data["inputsha"] = hashlib.sha256(struct.pack(f"<{len(pp)}I", *pp)).hexdigest()
    logits = re.findall(r"oxe-triple: rows=(\d+) vocab=(\d+) sha256=([0-9a-f]{64})", lines)
    if logits:
        if len(logits) != 1 or int(logits[0][0]) != len(ids):
            raise RuntimeError(("unexpected prediction rows", logits))
        data["logits"] = logits
    records = re.findall(r"rpc (\d+) (\d+) (\d+) (\d+) (-?\d+) (\d+) [0-9a-f]+", lines)
    if traced or records:
        calls = [list(map(int, record)) for record in records]
        if any(rc or status for _, _, _, _, rc, status in calls):
            raise RuntimeError("FastRPC or DSP failure during completion")
        counts = Counter(row[0] for row in calls)
        data.update(rpc=len(calls), full=sum(row[3] & 1 for row in calls),
                    ops=sum(row[2] for row in calls), opcounts=counts,
                    compute=sum(counts[op] for op in (6, 13, 14, 15, 16, 17, 18, 19)))
        if isinstance(prompt, list) and not calls:
            raise RuntimeError("no prefill invocations in traced long request")
    return data


def ticks(proc):
    return sum(map(int, (proc / "stat").read_text().split()[13:15]))


def plane_mapped(proc, size):
    # The two layouts each use one read-only shared O_TMPFILE mapping.
    for line in (proc / "maps").read_text().splitlines():
        region, permissions, rest = line.split(maxsplit=2)
        if permissions == "r--s" and "(deleted)" in rest:
            start, end = (int(addr, 16) for addr in region.split("-"))
            if end - start == size:
                return True
    return False


def measure(args):
    group = next(s[4:] for s in Path("/proc/self/cgroup").read_text().splitlines()
                 if s.startswith("0::/"))
    if (Path("/sys/fs/cgroup") / group / "memory.swap.max").read_text().strip() != "0":
        raise RuntimeError("run in a MemorySwapMax=0 scope")
    tag = f"{args.model}-{args.asm}-{args.plane}-{args.mode}"
    wave17 = args.wave17_ubatch is not None
    if wave17:
        tag += f"-wave17-{args.wave17_ubatch}"
    large = wave17 and args.model == "qwen"
    cmd = [args.server, "--port", "18372", "--alias", "lab", "--fast-alias", "lab:fast",
           "--turbo-alias", "lab:turbo", "--ctx-size", "16384" if large else "8192",
           "--ubatch-size", str(args.wave17_ubatch or 2048),
           "--no-idle-reprefill", "--spec-draft-n-max", "7",
           "--oxe-npu-prefill", "none" if args.cpu else "device"]
    if args.model == "mini":
        root = args.models / "MiniCPM5-15B-A2.5B-GGUF"
        cmd += ["--model", root / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                "--draft-model", root / "MiniCPM5-15B-A2.5B-DSpark.gguf",
                "--spec-type", "draft-dspark"]
        size = 130560 * 1680
    else:
        root = args.models / "Qwen4-35B-A3B-UD-Q4_K_S"
        cmd += ["--engine", "qwen4", "--model", root / "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
                "--draft-model", args.models / "Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"]
        size = 248320 * 1680
    # Runtime-only bypass uses the assembly-on binary. A full off build also
    # replaces the plane kernels and earlier waves.
    env = dict(os.environ, OXE_ASM_KERNELS="on" if args.asm == "on" else "off",
               OXE_PLANE_HEAD=args.plane, OXE_PREWARM="1" if large else "0", OXE_BATCH_MAX_SEQS="1",
               OXE_NPU_STRICT="1", OXE_TURBO_SKIP_MOE="off")
    if args.cpu:
        env.update(OXE_VK_ATTN="0", OXE_VK_VERIFY="0", OXE_VK_QSA="0", OXE_VK_ZEROCOPY="0",
                   OXE_TRIPLE_SILICON="off", OXE_DFLASH_NPU="off")
        tag += "-cpu"
    args.output.mkdir(parents=True, exist_ok=True)
    log = args.output / (tag + ".log")
    with log.open("w") as out:
        server = subprocess.Popen(cmd, stdout=out, stderr=out, env=env)
        proc = Path(f"/proc/{server.pid}")
        try:
            for _ in range(2400):
                if server.poll() is not None:
                    raise RuntimeError(log.read_text()[-1500:])
                if "oxe-server listening on" in log.read_text():
                    api("health")
                    break
                time.sleep(0.1)
            else:
                raise TimeoutError("server startup")
            alias = "lab" if args.mode == "strict" else "lab:" + args.mode
            # Trigger one-time graph and layout setup before collecting HTTP timings.
            api("completion", model=alias, prompt="One two three four five six", temperature=0,
                n_predict=16, cache_prompt=False, ignore_eos=True)
            traced = wave17 and "rpc 7 " in log.read_text()
            for name, prompt in prompts(args.model, wave17=wave17):
                n = 65 if name.isdigit() else 129
                if wave17:
                    pos = log.stat().st_size
                result, wall = api("completion", model=alias, prompt=prompt, temperature=0,
                                   n_predict=n, return_tokens=True, cache_prompt=name in ("warm", "fresh"),
                                   ignore_eos=True)
                ids = result["tokens"]
                digest = hashlib.sha256(struct.pack(f"<{n}I", *ids)).hexdigest()
                t = result["timings"]
                if t["mode"] != args.mode or bool(t["cache_n"]) != (name == "warm"):
                    raise RuntimeError((tag, name, t))
                if name.isdigit() and t["prompt_n"] != int(name):
                    raise RuntimeError((name, t))
                mapped = plane_mapped(proc, size)
                # The Qwen4 full-logit audit can bypass the plane entirely.
                if (not wave17 and mapped != (args.plane == "auto")) or t["predicted_n"] != n:
                    raise RuntimeError((tag, name, mapped, t))
                extra = {}
                if wave17:
                    with log.open("rb") as trace:
                        trace.seek(pos)
                        extra = wave17_metrics(prompt, ids, trace.read().decode(errors="replace"), traced)
                    if args.mode == "strict" and env.get("OXE_TRIPLE_AUDIT") == "1" and "logits" not in extra:
                        raise RuntimeError("missing strict prediction hash")
                print(json.dumps(dict(tag=tag, case=name, wall_ns=wall, output=n,
                                      sha256=digest, mapped=mapped, **extra, **t)), flush=True)
            if wave17:
                return
            time.sleep(1)
            before = ticks(proc)
            start = time.perf_counter_ns()
            time.sleep(5)
            delta = ticks(proc) - before
            elapsed = time.perf_counter_ns() - start
            hwm = next(int(s.split()[1]) for s in (proc / "status").read_text().splitlines()
                       if s.startswith("VmHWM"))
            print(json.dumps(dict(tag=tag, hwm_kib=hwm, idle_ticks=delta, idle_ns=elapsed,
                                  tick_hz=os.sysconf("SC_CLK_TCK"))), flush=True)
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGTERM)
            server.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["mini", "qwen"])
    parser.add_argument("server", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--models", type=Path, default=Path("/var/lib/local-ai-models"))
    parser.add_argument("--asm", choices=["on", "off", "runtime-off"], default="on",
                        help="match the server build, or use runtime-off with an on build")
    parser.add_argument("--plane", choices=["auto", "off"], default="auto")
    parser.add_argument("--mode", choices=["strict", "fast", "turbo"], default="strict")
    parser.add_argument("--cpu", action="store_true", help="CPU control with accelerator paths disabled")
    parser.add_argument("--wave17-ubatch", type=int, choices=[2048, 4096],
                        help="replay the Wave 17 Rust edits and prefill audit at this microbatch size")
    measure(parser.parse_args())
