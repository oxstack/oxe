"""Run matched coding-agent turns on two local servers, one process at a time."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import shutil
import socket
import subprocess
import tempfile
import time
import urllib.request
from contextlib import contextmanager
from pathlib import Path

from agent_transcript import body, msg

TURNS = ("cold", "append", "edit", "restart")
CONTEXT = 20480


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_hash(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def request(url, payload):
    return urllib.request.Request(
        url,
        json.dumps(payload).encode(),
        {"Content-Type": "application/json", "X-Oxe-Session": "agent-ttft"},
    )


def post(url, payload):
    with urllib.request.urlopen(request(url, payload), timeout=1800) as res:
        return json.load(res)


def prompts(url, size):
    # Freeze prior assistant turns so an output mismatch never changes later inputs.
    def render(rows, turn):
        transcript = body(size, rows, 4 if turn >= 2 else 3, turn >= 1)
        messages = transcript["messages"]
        if turn >= 2:
            # Edit the file at the split point, keeping the first half reusable.
            messages[3]["content"] = messages[3]["content"].replace(
                "return x +", "return x -", 1
            )
            messages.extend(
                [
                    msg("assistant", "The tests passed before the edit."),
                    msg(
                        "user",
                        "Review the changed helper and propose a regression test.",
                    ),
                ]
            )
        if turn == 3:
            messages.extend(
                [
                    msg("assistant", "Check both signs of the input."),
                    msg("user", "Write the pytest assertions."),
                ]
            )
        transcript.update(
            return_tokens=True, chat_template_kwargs={"enable_thinking": False}
        )
        return post(url + "/apply-template", transcript)["tokens"]

    low, high = 1, size // 6
    while low < high:
        mid = (low + high + 1) // 2
        if len(render(mid, 0)) <= size:
            low = mid
        else:
            high = mid - 1
    result = [render(low, turn) for turn in range(4)]
    if any(len(ids) + 2048 > CONTEXT for ids in result):
        raise ValueError("transcript exceeds context budget")
    if not size - 32 <= len(result[0]) <= size:
        raise ValueError("could not calibrate prompt size")
    return result


def measure(url, tokens, limit, exactness, require_complete_ids=True):
    payload = {
        "prompt": tokens,
        "n_predict": limit,
        "temperature": 0,
        "repeat_penalty": 1,
        "stream": True,
        "return_tokens": True,
        "cache_prompt": True,
    }
    if exactness:
        payload["exactness"] = True
    req = request(url + "/completion", payload)
    parts, ids = [], []
    first = final = None
    start = time.monotonic()
    with urllib.request.urlopen(req, timeout=1800) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            received = time.monotonic()
            frame = json.loads(data)
            if "error" in frame:
                raise ValueError(frame["error"])
            if frame.get("content"):
                if first is None:
                    first = received
                parts.append(frame["content"])
            ids.extend(frame.get("tokens", []))
            if frame.get("stop") is True:
                final = frame
    wall = time.monotonic() - start
    if first is None or final is None or final.get("truncated"):
        raise ValueError("missing content, incomplete or truncated stream")
    t = final["timings"]
    if final["tokens_evaluated"] != len(tokens) or t.get("mode", "strict") != "strict":
        raise ValueError("unexpected prompt length or mode")
    predicted_n = t.get("predicted_n")
    if (
        type(predicted_n) is not int
        or not 1 <= predicted_n <= limit
        or len(ids) > predicted_n
        or any(type(i) is not int or i < 0 for i in ids)
    ):
        raise ValueError("invalid generated token IDs or predicted_n")
    ids_complete = len(ids) == predicted_n
    if require_complete_ids and not ids_complete:
        raise ValueError("incomplete generated token IDs")
    if exactness and (
        not re.fullmatch("[0-9a-f]{64}", t.get("exactness_sha256", ""))
        or t.get("exactness_tokens") != predicted_n
    ):
        raise ValueError("invalid exactness receipt")
    for key in ("prompt_per_second", "predicted_per_second"):
        if not math.isfinite(t[key]) or t[key] < 0:
            raise ValueError("invalid server rate")
    return {
        "ttft_ms": round((first - start) * 1000, 3),
        "wall_ms": round(wall * 1000, 3),
        "prompt_tokens": len(tokens),
        "prompt_sha256": digest(json.dumps(tokens).encode()),
        "output_sha256": digest("".join(parts).encode()),
        "token_ids": ids,
        "token_ids_complete": ids_complete,
        "timings": t,
    }


@contextmanager
def server(args, engine, directory):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cmd = [
        getattr(args, engine),
        "--model",
        str(args.model),
        "--ctx-size",
        str(CONTEXT),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
    ]
    if engine == "oxe":
        cmd += [
            "--alias",
            "agent",
            "--state-cache",
            directory + "/state",
            "--prefix-cache",
            directory + "/prefix",
            "--no-idle-reprefill",
            "--reasoning",
            "off",
        ]
    else:
        cmd += ["--parallel", "1", "--slot-save-path", directory + "/"]
    with args.output.with_suffix(".log").open("a") as log:
        child = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            while child.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(url + "/health", timeout=2) as res:
                        if res.status == 200:
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError(f"{engine} failed to start, see server log")
            yield url, child
        finally:
            if child.poll() is None:
                child.terminate()
            if platform.system() == "Darwin" and child.returncode is None:
                # macOS has no /proc. wait4 reports the child's lifetime peak in bytes.
                _, status, usage = os.wait4(child.pid, 0)
                child.returncode = os.waitstatus_to_exitcode(status)
                child.peak_mib = usage.ru_maxrss / (1024 * 1024)
            else:
                child.wait(timeout=180)


def peak_mib(pid):
    if platform.system() == "Darwin":
        return None
    for line in Path(f"/proc/{pid}/status").read_text().splitlines():
        if line.startswith("VmHWM:"):
            return int(line.split()[1]) / 1024
    raise RuntimeError("missing Linux RSS high-water mark")


def run(args):
    rows = []
    for size in (8192, 16384):
        reference = []
        for engine in ("oxe", "llama"):
            with tempfile.TemporaryDirectory(dir=args.cache_dir) as directory:
                for turns in (range(3), range(3, 4)):
                    with server(args, engine, directory) as (url, child):
                        with urllib.request.urlopen(
                            url + "/props", timeout=30
                        ) as response:
                            build = json.load(response).get("build_info")
                        if engine == "oxe" and turns.start == 0:
                            inputs = prompts(url, size)
                        for i in turns:
                            restore = 0
                            if i == 3 and engine == "llama":
                                restore = slot(url, "restore")
                            row = measure(
                                url,
                                inputs[i],
                                args.tokens,
                                engine == "oxe" and args.exactness,
                                require_complete_ids=(engine == "oxe"),
                            )
                            if i == 0 and row["timings"]["cache_n"]:
                                raise ValueError("cold turn reused KV")
                            row.update(
                                engine=engine,
                                size=size,
                                turn=TURNS[i],
                                pid=child.pid,
                                command=child.args,
                                build_info=build,
                                peak_rss_mib=peak_mib(child.pid),
                                slot_restore_ms=restore,
                            )
                            if i == 2 and engine == "llama":
                                row["slot_save_ms"] = slot(url, "save")
                            if engine == "oxe":
                                reference.append(row)
                            else:
                                if (
                                    row["token_ids_complete"]
                                    and reference[i]["token_ids_complete"]
                                ):
                                    row["id_match"] = reference[i]["id_match"] = (
                                        row["token_ids"] == reference[i]["token_ids"]
                                    )
                                else:
                                    row["id_match"] = reference[i]["id_match"] = None
                                row["text_match"] = reference[i]["text_match"] = (
                                    row["output_sha256"] == reference[i]["output_sha256"]
                                )
                            rows.append(row)
                    if platform.system() == "Darwin":
                        for row in rows[-len(turns) :]:
                            row["peak_rss_mib"] = child.peak_mib
    return rows


def slot(url, action):
    start = time.monotonic()
    reply = post(url + "/slots/0?action=" + action, {"filename": "agent.bin"})
    if reply.get("n_saved" if action == "save" else "n_restored", 0) <= 0:
        raise ValueError(f"slot {action} failed: {reply}")
    return round((time.monotonic() - start) * 1000, 3)


def report(args):
    files = [args.model, args.oxe, args.llama]
    shards = re.search(r"-00001-of-([0-9]{5})\.gguf$", args.model.name)
    if shards:
        for index in range(2, int(shards[1]) + 1):
            files.append(
                args.model.with_name(
                    args.model.name.replace("-00001-of-", f"-{index:05}-of-")
                )
            )
    receipt = {
        "host": args.host_label,
        "platform": platform.platform(),
        "max_tokens": args.tokens,
        "files": {str(p): file_hash(p) for p in files},
        "rows": run(args),
    }
    lines = [
        f"# Agent turns on {receipt['host']}",
        "",
        "Size | Turn | Server | Input | Cached | Output | TTFT ms | Restore + TTFT ms | Wall ms | Eval tok/s | Decode tok/s | Peak RSS MiB | IDs equal | Text equal",
        "---|" * 13 + "---",
    ]
    for r in sorted(receipt["rows"], key=lambda r: (r["size"], TURNS.index(r["turn"]))):
        t = r["timings"]
        cells = [
            r["size"],
            r["turn"],
            r["engine"],
            r["prompt_tokens"],
            t["cache_n"],
            t["predicted_n"],
            r["ttft_ms"],
            round(r["slot_restore_ms"] + r["ttft_ms"], 3),
            r["wall_ms"],
            round(t["prompt_per_second"], 2),
            round(t["predicted_per_second"], 2),
            round(r["peak_rss_mib"], 1),
            "n/a" if r["id_match"] is None else r["id_match"],
            r["text_match"],
        ]
        lines.append(" | ".join(map(str, cells)))
    args.output.with_suffix(".json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )
    args.output.with_suffix(".md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--oxe", default="oxe-server")
    parser.add_argument("--llama", default="llama-server")
    parser.add_argument("--output", type=Path, required=True, help="output file stem")
    parser.add_argument("--cache-dir", default=Path.home())
    parser.add_argument("--tokens", type=int, default=64)
    parser.add_argument(
        "--host-label",
        default=f"{platform.system()} {platform.machine()}",
        help="generic hardware label recorded in receipts (never records private hostnames)",
    )
    parser.add_argument("--exactness", action="store_true")
    args = parser.parse_args()
    for name in ("oxe", "llama"):
        binary = shutil.which(getattr(args, name))
        if not binary:
            parser.error(f"missing {name} executable")
        setattr(args, name, binary)
    if not Path(args.cache_dir).resolve().is_relative_to(Path.home().resolve()):
        parser.error("oxe requires a cache directory under home")
    if not 1 <= args.tokens <= 2048:
        parser.error("use 1–2048 output tokens")
    report(args)
