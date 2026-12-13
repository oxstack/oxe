"""Run in a systemd-run --user --scope -p MemorySwapMax=0 shell."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time
import urllib.request


def prompts():
    rust = "".join(f"pub fn offset_{i}(x: i32) -> i32 {{\n    x + {i}\n}}\n\n" for i in range(14))
    fresh = rust + "pub fn offset_14(x: i32) -> i32 {\n"
    return {
        "prose": "The lighthouse keeper watched the dawn spread across the bay. "
                 "Describe the next few minutes in precise, vivid prose.\n",
        "fresh": fresh,
        "warm": fresh + "    if x < 0 { return 0; }\n    x",
        "json": 'Continue this JSON array of sensors up to id 100. Output JSON only.\n'
                '[{"id":1,"name":"sensor_1","active":true},{"id":2,"name":"sensor_2","active":true},',
    }


def cpu_ticks(pid):
    # Account for all server threads without sampling inside the timed interval.
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return sum(map(int, fields[11:13]))


def run(args, mode, audit, index):
    cmd = [args.server, "--ctx-size", "1024", "--port", "18385", "--no-idle-reprefill",
           "--oxe-npu-prefill", "none", "--spec-draft-n-max", "7"]
    if args.model == "mini":
        root = args.models / "MiniCPM5-15B-A2.5B-GGUF"
        cmd += ["--model", root / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf",
                "--oxe-cpus", "0,1,2,3,4,5,6,7", "--spec-type", "draft-dspark",
                "--draft-model", root / "MiniCPM5-15B-A2.5B-DSpark.gguf"]
    else:
        root = args.models / "Qwen4-35B-A3B-GGUF" / args.quant
        cmd += ["--engine", "qwen4", "--model",
                root / f"Qwen4-35B-A3B-{args.quant}-00001-of-00002.gguf",
                "--flash-threads", "8", "--flash-threads-batch", "8",
                "--spec-type", "draft-dflash2", "--draft-model",
                args.models / "Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"]
    env = dict(os.environ, OXE_BATCH_MAX_SEQS="1", OXE_TRIPLE_SILICON="off",
               OXE_TRIPLE_AUDIT=str(int(audit)), OXE_TIMING_DIAG="1", OXE_WORKSPACE_SAM="1",
               OXE_SPEC_HORIZON=mode, OXE_ROUTE_REPAIR=args.repair)
    if mode == "unset":
        env.pop("OXE_SPEC_HORIZON")
        if args.repair == "auto":
            env.pop("OXE_ROUTE_REPAIR")
    tag = f"{args.model}-{index}-{mode}"
    path = args.output / (tag + ".log")
    result = {}
    with path.open("x") as log:
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            for _ in range(1800):
                text = path.read_text()
                if server.poll() is not None:
                    raise RuntimeError(text[-1500:])
                if "oxe-server listening on" in text and (
                        args.model == "mini" or "qwen4-prewarm: complete" in text):
                    break
                time.sleep(.1)
            else:
                raise TimeoutError(path)
            for name, prompt in prompts().items():
                body = dict(prompt=prompt, temperature=0, n_predict=65, return_tokens=True,
                            cache_prompt=True, ignore_eos=True)
                req = urllib.request.Request("http://127.0.0.1:18385/completion",
                                             json.dumps(body).encode(), {"Content-Type": "application/json"})
                ticks = cpu_ticks(server.pid)
                start = time.perf_counter()
                with urllib.request.urlopen(req, timeout=300) as response:
                    reply = json.load(response)
                wall = time.perf_counter() - start
                cpu_s = (cpu_ticks(server.pid) - ticks) / os.sysconf("SC_CLK_TCK")
                tm = reply["timings"]
                if tm["mode"] != "strict" or bool(tm["cache_n"]) != (name == "warm"):
                    raise RuntimeError(tm)
                ids = hashlib.sha256(struct.pack("<65I", *reply["tokens"])).hexdigest()
                result[name] = dict(tm, http_tps=65 / wall, wall_s=wall, cpu_s=cpu_s, token_sha256=ids)
                time.sleep(.15)
        finally:
            if server.poll() is None:
                server.terminate()
            server.wait()
    text = path.read_text()
    hashes = re.findall(r"rows=65 vocab=(\d+) sha256=([a-f0-9]{64})", text)
    diag = [json.loads(s) for s in re.findall(r"^OXE_DIAG (.*)$", text, re.M)]
    calls = [d["engine_calls"] for d in diag if d.get("phase") == "request"]
    if audit and len(hashes) != len(result):
        raise RuntimeError(f"incomplete logit audit in {path}")
    for row, rounds in zip(result.values(), calls, strict=True):
        row.update(rounds=rounds, accepted_per_round=row["draft_n_accepted"] / rounds)
    path.with_suffix(".json").write_text(json.dumps(dict(requests=result, logits=hashes), indent=2))
    print(tag, [(r["draft_n"], r["draft_n_accepted"], r["rounds"], round(r["http_tps"], 2))
                for r in result.values()], flush=True)
    if args.model == "qwen" and "quota=256/256" not in text:
        raise RuntimeError(f"partial expert residency in {path}")
    return [r["token_sha256"] for r in result.values()], hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["mini", "qwen"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", type=Path, default=Path("target/release/oxe-server"))
    parser.add_argument("--models", type=Path, default=Path("/mnt/data/models"))
    parser.add_argument("--quant", default="UD-IQ2_M")
    parser.add_argument("--candidate", choices=["1", "auto", "unset"], default="1")
    parser.add_argument("--repair", choices=["0", "1", "auto"], default="auto")
    parser.add_argument("--blocks", type=int, default=1, help="timed ABBA blocks after audit")
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("at least one timed block is required")
    group = next(line[4:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                 if line.startswith("0::/"))
    if (Path("/sys/fs/cgroup") / group / "memory.swap.max").read_text().strip() != "0":
        raise RuntimeError("run in a MemorySwapMax=0 scope")
    args.output.mkdir(parents=True, exist_ok=True)
    reference = None
    order = ["0", args.candidate] + ["0", args.candidate, args.candidate, "0"] * args.blocks
    for i, mode in enumerate(order):
        ids, hashes = run(args, mode, i < 2, i)
        if reference is None:
            reference = ids, hashes
        if ids != reference[0] or (i < 2 and hashes != reference[1]):
            raise RuntimeError(f"strict mismatch at {i=} {mode=}")


if __name__ == "__main__":
    main()
