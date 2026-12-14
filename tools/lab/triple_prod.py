"""Run a strict HTTP comparison on an attended Snapdragon X. See TRIPLE-SILICON-PROD.md."""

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


def run(args, mode, audit, gpu=None):
    tag = f"{args.model}-{mode}-{'audit' if audit else 'time'}"
    if gpu:
        tag += "-" + gpu
    cmd = [args.server, "--ctx-size", "4096" if args.hyperdrive else "1024", "--port", "18371",
           "--no-idle-reprefill"]
    cpu = args.hyperdrive == "yoga-cpu"
    if cpu:
        if args.model == "mini":
            root = args.models / "MiniCPM5-15B-A2.5B-GGUF"
            target, draft, spec = ("MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                                   "MiniCPM5-15B-A2.5B-DSpark.gguf", "draft-dspark")
        else:
            root = args.models / "Nanbeige4.3-3B-GGUF"
            target, draft, spec = ("Nanbeige4.3-3B-Q6_K.gguf",
                                   "Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf", "draft-dflash2")
        cmd += ["--model", root / target, "--draft-model", root / draft,
                "--spec-type", spec, "--spec-draft-n-max", str(args.depth),
                "--oxe-cpus", ",".join(map(str, range(12))),
                "--oxe-npu-prefill", "none", "--ubatch-size", "2048"]
    elif args.model == "mini":
        root = args.models / "MiniCPM5-15B-A2.5B-GGUF"
        cmd += ["--model", root / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                "--draft-model", root / "MiniCPM5-15B-A2.5B-DSpark.gguf",
                "--spec-type", "draft-dspark", "--spec-draft-n-max", "7",
                "--oxe-cpus", "0,1,2,3,4,5,6,7,8,9" if args.elite_gpu or args.hyperdrive == "yoga" else "0,1,2,3,4,5"]
        if args.hyperdrive:
            cmd += ["--oxe-npu-prefill", "device", "--ubatch-size", "2048"]
        if args.elite_gpu:
            cmd += ["--oxe-npu-prefill", "none"]
    else:
        root = args.models / "Qwen4-35B-A3B-GGUF/UD-Q4_K_S"
        cmd += ["--engine", "qwen4", "--model",
                root / "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
                "--flash-threads", "6", "--flash-threads-batch", "6"]
    env = dict(os.environ, OXE_TRIPLE_AUDIT=str(int(audit)), OXE_BATCH_MAX_SEQS="1")
    if args.hyperdrive:
        if not cpu:
            env.update(OXE_NPU_STRICT="1", OXE_NPU_MOE_PCT="75")
        env.update(OXE_VK_ATTN="0",
                   OXE_VK_VERIFY="0", OXE_NPU_VERIFY="0", OXE_VL="7")
    if gpu:
        env["OXE_TRIPLE_GPU"] = gpu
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
            prompts = cases(args.model)
            if args.elite_gpu:
                prompts = {f"{name}-{i}": prompts[name] for i in range(1 if audit else 5)
                           for name in ("late", "conflict", "repeat")}
            if args.hyperdrive:
                count = 32 if cpu else 96
                long = "".join(f"fn add_{i}(x: i32) -> i32 {{ x + {i} }}\n" for i in range(count))
                prompts = {f"rust-{i}": long + f"fn add_{count}(" for i in range(1 if audit else 5)}
            for name, prompt in prompts.items():
                prior = child_ticks(proc)
                start = time.perf_counter()
                res = api("completion", prompt=prompt, temperature=0, n_predict=65,
                          return_tokens=True, cache_prompt=not (args.elite_gpu or args.hyperdrive), ignore_eos=True)
                dt = time.perf_counter() - start
                time.sleep(0.15)  # outside HTTP timing, allow asynchronous teardown
                children = child_ticks(proc) - prior
                ids = res["tokens"]
                sha = hashlib.sha256(struct.pack("<65I", *ids)).hexdigest()
                tm = res["timings"]
                if args.hyperdrive:
                    if tm["cache_n"]:
                        raise RuntimeError("unexpected cache reuse")
                    print(tag, name, "prefill tok/s", tm["prompt_per_second"],
                          "HTTP wall minus server prompt and decode ms",
                          round(dt * 1000 - tm["prompt_ms"] - tm["predicted_ms"], 3))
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
    if cpu:
        log = path.read_text()
        # Nanbeige Q6_K stores output.weight as Q8_0. Only dense is eligible.
        sites = ["Dense", "Head"] if args.model == "mini" else ["Dense"]
        if ("oxe-triple: jobs=" in log or "hyperdrive parity failure" in log
                or "hyperdrive dispatch failed" in log
                or (mode == "on" and any(f"hyperdrive verified {site}" not in log for site in sites))
                or (mode == "off" and "hyperdrive mixed" in log)):
            raise RuntimeError(f"check GPU dispatch in {path}")
        print(tag, [line for line in log.splitlines() if "hyperdrive verified" in line])
    elif args.hyperdrive:
        check_target(path, mode)
    if audit:
        jobs = re.findall(r"oxe-triple: jobs=(\d+)", path.read_text())
        if not args.hyperdrive and mode != "off" and not any(int(j) > 1 for j in jobs):
            raise RuntimeError(f"no device lookahead in {path}")
        if mode == "off" and jobs:
            raise RuntimeError(f"unexpected device activity in {path}")
        if gpu:
            backend = "mixed-dmabuf" if gpu == "auto" else "f16"
            if f"gpu={backend} npu_core=10 gpu_core=11" not in path.read_text():
                raise RuntimeError(f"missing {backend} on 10+2 in {path}")
        if len(rows) != len(results):
            raise RuntimeError(f"incomplete logit trace in {path}")
        for name, row in zip(results, rows):
            print(tag, name, "logits", *row, flush=True)
        for line in path.read_text().splitlines():
            if line.startswith("oxe-triple: jobs="):
                print(tag, line, flush=True)
    return results, rows


def check_target(path, mode):
    log = path.read_text()
    stats = [json.loads(line.split("npu-prefill ", 1)[1]) for line in log.splitlines()
             if line.startswith("oxe-server: npu-prefill {")]
    if not any(s["moe_calls"] > 0 for s in stats) or any(s["first_error"] for s in stats):
        raise RuntimeError(f"missing or failed HMX expert calls in {path}")
    if "oxe-triple: jobs=" in log:
        raise RuntimeError("isolate the server from the optional sibling helper")
    if mode == "on":
        for marker in ("hyperdrive verified Expert", "hyperdrive verified Head"):
            if marker not in log:
                raise RuntimeError(f"missing {marker} in {path}")
        if "hyperdrive parity failure" in log or "hyperdrive dispatch failed" in log:
            raise RuntimeError(f"target fallback in {path}")
    elif "hyperdrive mixed" in log:
        raise RuntimeError(f"unexpected GPU target dispatch in {path}")
    print(path, "HMX calls", stats[-1]["moe_calls"],
          "DMA-BUF", "activation_dma=true" in log, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["mini", "qwen", "nan"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", type=Path, default=Path("target/release/oxe-server"))
    parser.add_argument("--models", type=Path, default=Path("/mnt/data/models"))
    parser.add_argument("--elite-gpu", action="store_true",
                        help="MiniCPM 10+2, compare FP16 and auto DMA-BUF against helper off")
    parser.add_argument("--hyperdrive", choices=["yoga", "mini", "yoga-cpu"],
                        help="Compare in-process targets. yoga-cpu uses 12 CPUs and Vulkan without HMX")
    parser.add_argument("--depth", type=int, default=7, help="Draft depth for yoga-cpu")
    args = parser.parse_args()
    if args.hyperdrive != "yoga-cpu" and (args.model == "nan" or args.depth != 7):
        parser.error("nan and custom depth require --hyperdrive yoga-cpu")
    if args.hyperdrive:
        if args.elite_gpu or args.model == "qwen":
            parser.error("incompatible hyperdrive options")
        if args.server.resolve().with_name("oxe-triple").exists():
            parser.error("use an isolated server binary without an oxe-triple sibling")
    if args.elite_gpu and args.model != "mini":
        parser.error("--elite-gpu requires mini")
    group = next(line[4:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                 if line.startswith("0::/"))
    if (Path("/sys/fs/cgroup") / group / "memory.swap.max").read_text().strip() != "0":
        raise RuntimeError("run in a MemorySwapMax=0 scope")
    args.output.mkdir(exist_ok=True, parents=True)
    configs = [("off", None), ("auto", None), ("on", None)]
    if args.hyperdrive == "yoga-cpu":
        configs = [("off", None), ("on", None)]
    if args.elite_gpu:
        configs = [("off", None), ("auto", "f16"), ("auto", "auto")]
    expected = {}
    for audit in (True, False):
        for mode, gpu in configs:
            tokens, rows = run(args, mode, audit, gpu)
            for key, sha in tokens.items():
                name = key.split("-")[0] if args.elite_gpu or args.hyperdrive else key
                if expected.setdefault(name, sha) != sha:
                    raise RuntimeError(f"{mode}: token mismatch for {key}")
            if audit:
                if mode == "off":
                    reference = rows
                elif reference != rows:
                    raise RuntimeError(f"{mode}: logit mismatch")


if __name__ == "__main__":
    main()
