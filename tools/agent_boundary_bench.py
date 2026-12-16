"""Run one Linux agent trajectory inside a private network namespace and a no-swap scope.

Arguments are the server binary, a Qwen3.5 GGUF, and the output JSON path.
See docs/lab-notes/V090-AGENTIC-BOUNDARY-CACHE.md for the comparison procedure.
"""

import hashlib
import json
import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request as http
from pathlib import Path

server, model, destination = map(Path, sys.argv[1:])
tmp = tempfile.TemporaryDirectory()
root = Path(tmp.name)
ledger = root / "requests.jsonl"
log = root / "server.log"
base = "http://127.0.0.1:18096"


def req(path, data=None):
    return http.urlopen(
        http.Request(
            base + path,
            json.dumps(data).encode() if data else None,
            {"Content-Type": "application/json", "X-Oxe-Session": "track3"},
        ),
        timeout=900,
    )


def msg(role, content, **args):
    return dict(role=role, content=content, **args)


def body(n, rows, edit, add):
    split = rows * 55 // 100
    mid = "keep" if edit != 4 else "replace"
    m = [
        msg(
            "system",
            "You are a coding agent. Inspect files, run tests, and explain fixes briefly.",
        ),
        msg(
            "user",
            f"Review module {n}.py and verify the patch.\n"
            + "".join(f"def f_{i}(x): return x + {i % 19}\n" for i in range(split)),
        ),
        msg(
            "assistant",
            "I checked the first part. Please send the remaining functions.",
        ),
        msg(
            "user",
            f"Please {mid} the helper names. Here is the rest.\n"
            + "".join(
                f"def f_{i}(x): return x + {i % 19}\n" for i in range(split, rows)
            ),
        ),
        msg(
            "assistant",
            "",
            tool_calls=[
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "shell", "arguments": '{"cmd":"pytest"}'},
                }
            ],
        ),
        msg("tool", f"{min(edit, 3)} tests failed. Fix f_7.", tool_call_id="call_1"),
    ]
    for i in range(6):
        m.extend(
            [
                msg("assistant", f"Checking function f_{i} and its callers."),
                msg("user", f"Include test case {i} and preserve API compatibility."),
            ]
        )
    if add:
        m.extend(
            [
                msg(
                    "assistant",
                    "",
                    tool_calls=[
                        {
                            "id": "call_2",
                            "type": "function",
                            "function": {
                                "name": "shell",
                                "arguments": '{"cmd":"pytest -q"}',
                            },
                        }
                    ],
                ),
                msg("tool", "All tests passed.", tool_call_id="call_2"),
                msg("user", "Give a short summary."),
            ]
        )
    return {
        "model": "agent",
        "messages": m,
        "temperature": 0,
        "max_tokens": 12,
        "stream": True,
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "shell",
                    "description": "Run a command",
                    "parameters": {
                        "type": "object",
                        "properties": {"cmd": {"type": "string"}},
                    },
                },
            }
        ],
    }


def wire(n, b):
    if n == 4096:
        return "/v1/chat/completions", b
    messages = b.pop("messages")
    system = messages.pop(0)["content"]
    f = b.pop("tools")[0]["function"]
    if n == 8192:
        for m in messages:
            if "tool_calls" in m:
                c = m.pop("tool_calls")[0]
                m["content"] = [
                    {
                        "type": "tool_use",
                        "id": c["id"],
                        "name": "shell",
                        "input": json.loads(c["function"]["arguments"]),
                    }
                ]
            if m["role"] == "tool":
                m["role"] = "user"
                m["content"] = [
                    {
                        "type": "tool_result",
                        "tool_use_id": m.pop("tool_call_id"),
                        "content": m["content"],
                    }
                ]
        return "/v1/messages", dict(
            b,
            system=system,
            messages=messages,
            tools=[
                {
                    "name": "shell",
                    "description": f["description"],
                    "input_schema": f["parameters"],
                }
            ],
        )
    inputs = []
    for m in messages:
        if "tool_calls" in m:
            c = m["tool_calls"][0]
            inputs.append(dict(type="function_call", call_id=c["id"], **c["function"]))
        elif m["role"] == "tool":
            inputs.append(
                {
                    "type": "function_call_output",
                    "call_id": m["tool_call_id"],
                    "output": m["content"],
                }
            )
        else:
            inputs.append(dict(type="message", **m))
    b["max_output_tokens"] = b.pop("max_tokens")
    return "/v1/responses", dict(
        b, instructions=system, input=inputs, tools=[dict(type="function", **f)]
    )


def deltas(event):
    if event.get("type") == "content_block_delta":
        for k, v in event["delta"].items():
            if k != "type" and v:
                yield k, v
    elif event.get("type", "").endswith(".delta"):
        if event.get("delta"):
            yield event["type"], event["delta"]
    else:
        for c in event.get("choices", []):
            for k, v in c["delta"].items():
                if k != "role" and v:
                    yield k, v


def run(n, rows, kind, edit, add):
    path, b = wire(n, body(n, rows, edit, add))
    t = time.monotonic()
    first = None
    parts = []
    with req(path, b) as res:
        for line in res:
            if not line.startswith(b"data: ") or b"[DONE]" in line:
                continue
            for k, v in deltas(json.loads(line[6:])):
                if first is None:
                    first = round(1000 * (time.monotonic() - t), 3)
                parts.append((k, v))
    assert parts
    metrics = json.loads(ledger.read_text().splitlines()[-1])
    audit = [s for s in log.read_text().splitlines() if "oxe-triple: rows=" in s]
    assert len(audit) == len(ledger.read_text().splitlines()), audit
    assert (
        metrics["mode"] == "strict"
        and metrics["predicted_n"] == 12
        and "rows=12 vocab=248320 " in audit[-1]
    )
    r = dict(
        api=path,
        logits_sha256=audit[-1].split("sha256=")[-1],
        size=n,
        rows=rows,
        step=kind,
        ttft_ms=first,
        sha256=hashlib.sha256(
            json.dumps(parts, ensure_ascii=False).encode()
        ).hexdigest(),
        **{
            k: metrics[k]
            for k in [
                "n_prompt",
                "cache_n",
                "cache_src",
                "prompt_ms",
                "restore_ms",
                "ckpt_ms",
                "predicted_n",
                "mode",
                "draft_n",
                "render_ms",
                "tokenize_ms",
            ]
        },
    )
    print(json.dumps(r), flush=True)
    return r


args = [
    server.resolve(),
    "--model",
    model.resolve(),
    "--alias",
    "agent",
    "--port",
    "18096",
    "--host",
    "127.0.0.1",
    "--ctx-size",
    "18432",
    "--ledger",
    ledger,
    "--no-idle-reprefill",
    "--session-ram-bytes",
    "0",
    "--reasoning",
    "off",
]
with socket.socket() as probe:
    probe.bind(("127.0.0.1", 18096))
with log.open("w") as output:
    p = subprocess.Popen(
        args,
        env=dict(os.environ, OXE_TRIPLE_AUDIT="1"),
        stdout=output,
        stderr=subprocess.STDOUT,
    )
try:
    while True:
        if p.poll() is not None:
            raise RuntimeError(log.read_text()[-1000:])
        try:
            if req("/health").status == 200:
                break
        except OSError:
            time.sleep(0.2)
    proc = Path("/proc") / str(p.pid)
    cg = Path("/sys/fs/cgroup" + (proc / "cgroup").read_text().strip().split(":")[-1])
    assert (cg / "memory.swap.max").read_text().strip() == "0"
    results = []
    for n in [4096, 8192, 16384]:
        rows = n // 12
        for i in range(3):
            toks = json.load(
                req(
                    "/apply-template", dict(body(n, rows, 1, False), return_tokens=True)
                )
            )
            rows += round((n - len(toks["tokens"])) / 12)
        for step, e, a in [
            ("initial", 1, False),
            ("append", 1, True),
            ("edit", 2, True),
            ("repeat_edit", 3, True),
            ("mid_edit", 4, True),
        ]:
            results.append(run(n, rows, step, e, a))

    def ticks():
        return sum(map(int, (proc / "stat").read_text().split()[13:15]))

    time.sleep(1)
    a = ticks()
    time.sleep(5)
    d = ticks() - a
    data = {
        "results": results,
        "clock_ticks_per_s": os.sysconf("SC_CLK_TCK"),
        "idle_ticks_5s": d,
        "swap_peak": int((cg / "memory.swap.peak").read_text()),
        "hwm_kib": int((proc / "status").read_text().split("VmHWM:")[1].split()[0]),
    }
    destination.write_text(json.dumps(data, indent=2))
except http.HTTPError as e:
    print(e.read()[:500])
    raise
finally:
    if p.poll() is None:
        p.terminate()
    p.wait()
    tmp.cleanup()
