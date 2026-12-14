"""Replay the archived M2 strict suite from the repository root. Emit JSON lines."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import urllib.request


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def replay(args, ref, source, name, run):
    command = [os.path.expandvars(s) for s in run["command"]]
    command[0] = args.server
    command[command.index("--port") + 1] = str(args.port)
    command[command.index("--ubatch-size") + 1] = str(args.ubatch_size)
    if "--oxe-cpus" in command:
        i = command.index("--oxe-cpus")
        del command[i : i + 2]  # Exercise automatic placement on both builds.
    env = os.environ | run["env"]
    if args.default_attention:
        del env["OXE_VK_ATTN"]
    url = f"http://127.0.0.1:{args.port}"
    proc = subprocess.Popen(command, env=env)
    try:
        for _ in range(1200):
            if proc.poll() is not None:
                raise RuntimeError("server exited")
            try:
                with urllib.request.urlopen(url + "/health", timeout=1):
                    break
            except OSError:
                time.sleep(0.25)
        else:
            raise TimeoutError("server startup")
        history = []
        for row in run["rows"]:
            if row["alias"] != "lab":
                continue
            case = row["case"]
            key = case.split("_")[0]
            prompt = ref["prompts"][key]
            text = prompt["template"].replace("{slice}", source[: ref["slices"].get(key, 0)])
            if key != "turn2":
                history = []
            history.append({"role": "user", "content": text})
            body = dict(
                model="lab", messages=history, cache_prompt=row["cache_prompt"],
                temperature=0.0, stream=False, max_tokens=row["limit"],
                chat_template_kwargs={"enable_thinking": False},
            )
            data = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            if digest(data) != row["request_sha256"]:
                raise ValueError(f"{name} {case} request mismatch")
            request = urllib.request.Request(
                url + "/v1/chat/completions", data.encode(),
                {"Content-Type": "application/json", "X-Oxe-Session": row["session"]},
            )
            with urllib.request.urlopen(request, timeout=600) as response:
                result = json.load(response)
            answer = result["choices"][0]["message"]["content"]
            history.append({"role": "assistant", "content": answer})
            if digest(answer) != row["sha256"]:
                raise ValueError(f"{name} {case} content mismatch")
            timings = result["timings"]
            status = Path(f"/proc/{proc.pid}/status").read_text()
            timings["VmHWM_kib"] = int(status.split("VmHWM:")[1].split()[0])
            stat = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()
            timings["major_faults_total"] = int(stat[9])
            print(json.dumps([name, case, digest(answer), timings]), flush=True)
    finally:
        proc.terminate()
        proc.wait()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("server")
    parser.add_argument("--port", type=int, default=19831)
    parser.add_argument("--ubatch-size", type=int, default=4096)
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--mini-only", action="store_true")
    models.add_argument("--nano-only", action="store_true")
    parser.add_argument("--default-attention", action="store_true")
    args = parser.parse_args()
    ref = json.loads(Path("docs/lab-notes/APPLE-M2-OXE-VS-LLAMACPP.json").read_text())
    source = subprocess.check_output(
        ["git", "show", "v0.5.18:crates/server/src/workspace_sam.rs"]
    ).decode()
    for name, run in (("mini", "mini-spec-4-full"), ("nano", "nano-spec-auto-full")):
        if (args.nano_only and name == "mini") or (args.mini_only and name == "nano"):
            continue
        replay(args, ref, source, name, ref["runs"][run])
