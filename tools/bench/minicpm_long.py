#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""One attended, swap-disabled MiniCPM5 coding replay. Emit only measurements."""
import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time

from v011_qual import require, swap_limit

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent_transcript import body, msg


def request(port, path, data=None):
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    try:
        conn.request("GET" if data is None else "POST", path,
                     None if data is None else json.dumps(data),
                     {"Content-Type": "application/json", "X-Oxe-Session": "coding"})
        reply = conn.getresponse()
        if path == "/health" and reply.status == 503:
            return None
        require(reply.status == 200, f"{path} returned {reply.status}")
        return json.load(reply)
    finally:
        conn.close()


def turns(port, boundary, short, long_output):
    """Freeze the source and append tools' context independently of model output."""
    def source(name):
        return subprocess.check_output(
            ["git", "show", f"029fb575:crates/server/src/{name}.rs"]).decode()

    def tokens(text):
        data = {"content": text, "add_special": False}
        return request(port, "/tokenize", data)["tokens"]

    def cut(size, prefix, suffix, text):
        tail = tokens(suffix)
        count = size - len(prefix) - len(tail)
        middle = tokens(text)
        require(0 < count <= len(middle), "insufficient source")
        return prefix + middle[:count] + tail

    src, rest = source("workspace_sam"), source("oxe_engine")
    if boundary:
        yield "limit", cut(65536, [], "\nSummarize this module.", (src + rest) * 2), 1
        return
    yield "4k", cut(4096, tokens("Explain this module.\n"),
                    "\nSummarize its purpose.", src + rest), 4
    edit = tokens("Return the following functions verbatim with scale renamed to factor. "
                  "No commentary.\n" + "".join(
                      f"def scale_{i}(x, scale): return x * scale + {i}\n" for i in range(25)))
    yield "edit", edit + tokens("\nAnswer:\n"), 80
    yield "warm", edit + tokens("\nOmit comments.\nAnswer:\n"), 80

    if short:
        return

    chat = body(18000, 2, 3, False)
    chat["messages"] = chat["messages"][:1] + [
        msg("user", "Review this Rust module and improve matching.\nSOURCE"),
        msg("assistant", "I will check the tests first."),
        msg("user", "Write a Rust test for overlapping matches. Include at least three "
            "cases and explain each one.")]
    chat.update(return_tokens=True, chat_template_kwargs={"enable_thinking": False}, model="mini")
    ids = request(port, "/apply-template", chat)["tokens"]
    key = tokens("SOURCE")
    j = next(i for i in range(len(ids)) if ids[i:i + len(key)] == key)
    t = ids[:j] + tokens(src + "\n" + rest)[:18000 - len(ids) + len(key)] + ids[j + len(key):]
    require(len(t) == 18000, "unexpected template")
    yield "cold", t, long_output
    t = cut(20100, t, "\nNow write a regression test for the implementation above. "
            "Include boundary cases.\n", "\nThe test runner returned this source fragment.\n"
            + rest[20000:])
    yield "append", t, long_output
    t = cut(21000, t, "\nExplain how to address this failure with a minimal code change. "
            "Include a Rust code example.\n", "\nHere is the failing test output and "
            "surrounding code.\n" + src)
    yield "follow", t, long_output


def sample(pid, log):
    proc = Path("/proc") / str(pid)
    fields = ("VmSwap", "RssAnon", "RssFile", "VmRSS", "VmHWM")
    mem = {line.split(":")[0]: int(line.split()[1])
           for line in (proc / "status").read_text().splitlines() if line.split(":")[0] in fields}
    require(mem["VmSwap"] == 0, "process swapped")
    mem["majflt"] = int((proc / "stat").read_text().rsplit(")", 1)[1].split()[9])
    mem["read_bytes"] = int((proc / "io").read_text().split("read_bytes:")[1].split()[0])
    stats = [json.loads(line.split(b" ", 2)[2]) for line in log.read_bytes().splitlines()
             if line.startswith(b"oxe-server: npu-prefill {")]
    require(stats and all(s["first_error"] is None and s["moe_cpu_retries"] == 0
                          for s in stats), "missing or failed device")
    return dict(mem=mem, npu=stats[-1])


def replay(args, port, pid, log, mode):
    hashes = {}
    fast = mode == "fast"
    for name, prompt, limit in turns(port, args.boundary, args.short, args.long_output):
        data = dict(prompt=prompt, model="mini:fast" if fast else "mini", temperature=0,
                    ignore_eos=True, n_predict=limit, return_tokens=True, cache_prompt=True,
                    repeat_penalty=1, speculative=mode != "plain", exactness=not fast)
        reply = request(port, "/completion", data)
        timing, ids = reply["timings"], reply["tokens"]
        require(len(ids) == limit and timing["mode"] == ("fast" if fast else "strict"),
                "changed output length or mode")
        require(timing["cache_n"] + timing["prompt_n"] == len(prompt), "truncated prompt")
        require((timing["cache_n"] > 0) == (name in ("warm", "append", "follow")),
                "unexpected cache reuse")
        if mode == "plain":
            require(timing.get("draft_n", 0) == 0, "unexpected drafts")
        row = dict(name=name, mode=mode, n=len(prompt), timings=timing, **sample(pid, log),
                   sha=hashlib.sha256(json.dumps(ids).encode()).hexdigest())
        print(json.dumps(row), flush=True)
        if not fast:
            hashes[name] = row["sha"], timing["exactness_sha256"]
    return hashes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ["server", "model", "draft"]:
        parser.add_argument("--" + arg, required=True)
    parser.add_argument("--mode", choices=("strict", "fast", "plain", "pair"), required=True)
    focus = parser.add_mutually_exclusive_group()
    focus.add_argument("--short", action="store_true", help="stop after the warm edit")
    focus.add_argument("--boundary", action="store_true",
                       help="65,536 input tokens plus generation space in the next KV page")
    focus.add_argument("--long-output", type=int, choices=(64, 256), default=64,
                       help="generated tokens per long turn for the sustained decode check")
    parser.add_argument("--q8", action="store_true")
    args = parser.parse_args()
    require(not args.q8 or args.mode == "fast", "use FP16 for strict comparisons")
    swap_limit()
    if args.mode == "pair":
        # Replay from equally cold prompt and device caches. In particular
        # the boundary prompt is identical on both passes.
        plain = visit(args, "plain")
        strict = visit(args, "strict")
        require(plain == strict, "strict token or exactness digest mismatch")
    else:
        visit(args, args.mode)


def visit(args, mode):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        require(port != 8090, "reserved port")
    # The server rejects prompts as long as the context, even for one output.
    context = 65536 + (256 if args.boundary else 0)
    cmd = [args.server, "--host", "127.0.0.1", "--port", str(port), "--alias", "mini",
           "--fast-alias", "mini:fast", "--model", args.model, "--ctx-size", str(context),
           "--ubatch-size", "2048", "--oxe-npu-prefill", "device", "--spec-type",
           "draft-dspark", "--spec-draft-n-max", "7", "--draft-model", args.draft,
           "--oxe-w4a8-moe", "on" if mode == "fast" else "off",
           "--no-idle-reprefill", "--session-ram-bytes", "0"]
    if args.q8:
        cmd.extend(["--oxe-kv-quant", "q8_0"])
    env = dict(os.environ, OXN_ATTENDED="1", OXE_NPU_STRICT="1", OXE_BATCH_MAX_SEQS="1")
    with tempfile.TemporaryDirectory() as tmp:
        log = Path(tmp) / "server.log"
        with log.open("wb") as out:
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=env)
            try:
                deadline = time.monotonic() + 300
                while proc.poll() is None and time.monotonic() < deadline:
                    try:
                        if request(port, "/health"):
                            break
                    except (OSError, http.client.HTTPException):
                        pass
                    time.sleep(0.5)
                else:
                    raise RuntimeError("server failed to start")
                print(json.dumps(dict(name="load", mode=mode, **sample(proc.pid, log))), flush=True)
                hashes = replay(args, port, proc.pid, log, mode)
            finally:
                if proc.poll() is None:
                    proc.terminate()
                proc.wait()
            require(proc.returncode == 0, "unclean shutdown")
            return hashes


if __name__ == "__main__":
    main()
