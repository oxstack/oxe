"""Paired strict CPU measurements. Run under systemd-run --user --scope -p MemorySwapMax=0."""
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

from triple_prod import api, cases


def run(args, asm, plane, audit=False, direct=False):
    tag = f"{args.model}-{asm}-{plane}-{'audit' if audit else 'direct' if direct else 'spec'}"
    cmd = [args.server, "--ctx-size", "1024", "--port", "18371", "--no-idle-reprefill"]
    if args.model == "mini":
        root = args.models / "MiniCPM5-15B-A2.5B-GGUF"
        cmd += ["--model", root / "MiniCPM5-15B-A2.5B-Q4_K_M.gguf", "--oxe-cpus", "0,1,2,3,4,5,6,7"]
        draft = root / "MiniCPM5-15B-A2.5B-DSpark.gguf"
        spec = "draft-dspark"
    else:
        root = args.models / "Qwen4-35B-A3B-GGUF/UD-Q4_K_S"
        cmd += ["--engine", "qwen4", "--model", root / "Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf",
                "--flash-threads", "8", "--flash-threads-batch", "8"]
        draft = args.models / "Qwen4-35B-A3B-DFlash2-GGUF/Qwen4-35B-A3B-DFlash2-BF16.gguf"
        spec = "draft-dflash2"
    cmd += (["--spec-type", "none"] if direct else
            ["--spec-type", spec, "--draft-model", draft, "--spec-draft-n-max", "7"])
    env = dict(os.environ, OXE_BATCH_MAX_SEQS="1", OXE_TRIPLE_SILICON="off", OXE_ASM_KERNELS=asm,
               OXE_PLANE_HEAD=plane, OXE_TRIPLE_AUDIT=str(int(audit)))
    path = args.output / (tag + ".log")
    results = {}
    with path.open("w") as log:
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=log)
        try:
            for _ in range(1800):
                text = path.read_text()
                if server.poll() is not None:
                    raise RuntimeError(text[-1500:])
                if "oxe-server listening on" in text and (
                        args.model == "mini" or "qwen4-prewarm: complete" in text):
                    api("health")
                    break
                time.sleep(.1)
            else:
                raise TimeoutError(f"startup or expert prewarm in {path}")
            prompts = cases(args.model)
            for name in ("prose", "fresh", "warm"):
                start = time.perf_counter()
                reply = api("completion", prompt=prompts[name], temperature=0, n_predict=65,
                            return_tokens=True, cache_prompt=True, ignore_eos=True)
                wall = time.perf_counter() - start
                tm = reply["timings"]
                if tm["mode"] != "strict" or bool(tm["cache_n"]) != (name == "warm"):
                    raise RuntimeError(f"{tag} {name} unexpected mode or prefix {tm}")
                digest = hashlib.sha256(struct.pack("<65I", *reply["tokens"])).hexdigest()
                results[name] = dict(tm, http_tps=65 / wall, token_sha256=digest)
                time.sleep(.15)
            status = Path(f"/proc/{server.pid}/status").read_text()
            hwm = int(status.split("VmHWM:")[1].split()[0])
        finally:
            if server.poll() is None:
                server.send_signal(signal.SIGTERM)
            server.wait()
    logits = re.findall(r"rows=65 vocab=(\d+) sha256=([a-f0-9]{64})", path.read_text())
    if audit and len(logits) != len(results):
        raise RuntimeError(f"incomplete audit in {path}")
    record = dict(tag=tag, peak_kib=hwm, requests=results, logits=logits)
    (args.output / (tag + ".json")).write_text(json.dumps(record, indent=2) + "\n")
    print(tag, hwm, [round(r["http_tps"], 2) for r in results.values()], flush=True)
    return [r["token_sha256"] for r in results.values()], logits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=["mini", "qwen"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--server", type=Path, default=Path("target/release/oxe-server"))
    parser.add_argument("--models", type=Path, default=Path("/mnt/data/models"))
    parser.add_argument("--direct", action="store_true", help="only compare single-token heads")
    args = parser.parse_args()
    group = next(line[4:] for line in Path("/proc/self/cgroup").read_text().splitlines()
                 if line.startswith("0::/"))
    if (Path("/sys/fs/cgroup") / group / "memory.swap.max").read_text().strip() != "0":
        raise RuntimeError("run in a MemorySwapMax=0 scope")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.direct:
        reference, _ = run(args, "on", "off", direct=True)
        if run(args, "on", "auto", direct=True)[0] != reference:
            raise RuntimeError("direct token mismatch")
        return
    reference, hashes = run(args, "off", "off", audit=True)
    if run(args, "on", "off", audit=True) != (reference, hashes):
        raise RuntimeError("strict token or full-logit mismatch")
    for asm, plane in (("off", "off"), ("on", "off"), ("on", "auto")):
        if run(args, asm, plane)[0] != reference:
            raise RuntimeError(f"token mismatch for {asm=} {plane=}")


if __name__ == "__main__":
    main()
