"""Attended MiniCPM5 cold-request comparison on Hexagon v73."""

import argparse
import hashlib
import json
import os
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path


def trial(args, enabled):
    drafting = args.pack is not None
    env = dict(os.environ, OXN_ATTENDED="1", OXN_DOORBELL="auto",
               OXN_W4A8_MOE="off", OXE_NPU_STRICT="1", OXE_DUAL_MICROBATCH="1",
               OXE_BATCH_MAX_SEQS="1", OXE_NPU_TRIPLE_MOE=str(int(enabled and not drafting)),
               OXE_VDRAFT_ASYNC=str(int(enabled and drafting)))
    env.pop("OXE_CPM5_VTCM_DRAFT", None)
    if drafting:
        env["OXE_CPM5_VTCM_DRAFT"] = args.pack
    cmd = [args.server, "--model", args.model, "--alias", "lab",
           "--port", "19871", "--ctx-size", "16384", "--ubatch-size", "4096",
           "--spec-type", "none", "--no-idle-reprefill", "--echo", "off",
           "--oxe-npu-prefill", "none" if drafting else "device"]
    with tempfile.TemporaryDirectory() as directory:
        log = Path(directory) / "server.log"
        with log.open("wb") as output:
            proc = subprocess.Popen(cmd, env=env, stdout=output, stderr=subprocess.STDOUT)
        try:
            for _ in range(1200):
                if proc.poll() is not None:
                    raise RuntimeError("Server exited during setup")
                startup = log.read_text(errors="replace")
                if "oxe-server listening on" in startup:
                    break
                time.sleep(0.25)
            else:
                raise TimeoutError("Server startup")
            if drafting:
                if "OXVD02 enabled" not in startup:
                    raise RuntimeError("Missing OXVD02 session")
            elif "MoE sess=3/3" not in startup:
                raise RuntimeError("Three MoE sessions required for this comparison")
            for line in startup.splitlines():
                if line.startswith(("oxe: PD", "oxe: MoE W4A8", "oxe: npu-prefill ready")):
                    print(line, flush=True)
            body = dict(model="lab", max_tokens=128, temperature=0, exactness=not drafting,
                        messages=[dict(role="user", content=args.prompt)])
            request = urllib.request.Request(
                "http://127.0.0.1:19871/v1/chat/completions",
                json.dumps(body).encode(), {"Content-Type": "application/json"})
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
            with opener.open(request, timeout=600) as response:
                data = json.load(response)
            timing = data["timings"]
            if timing["mode"] != "strict" or timing["cache_n"] != 0:
                raise RuntimeError("Expected cold strict request")
            message = json.dumps(data["choices"][0]["message"], sort_keys=True)
            digest = hashlib.sha256(message.encode()).hexdigest()
            print(json.dumps(dict(enabled=enabled, usage=data["usage"], timings=timing,
                                  message_sha256=digest)), flush=True)
            return digest, None if drafting else timing["exactness_sha256"]
        finally:
            if proc.poll() is None:
                proc.terminate()
            proc.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", default="target/release/oxe-server")
    parser.add_argument("--model", required=True)
    parser.add_argument("--pack", help="Compare OXVD02 overlap with CPU prefill")
    parser.add_argument("--prompt", type=Path, required=True)
    args = parser.parse_args()
    args.prompt = args.prompt.read_text()
    if len({trial(args, enabled) for enabled in (False, True, True, False)}) != 1:
        raise SystemExit("Greedy response mismatch")


if __name__ == "__main__":
    main()
