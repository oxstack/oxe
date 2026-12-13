"""Offline CI entry point. Build oxe-server first and pass its path."""

import io
import json
import socket
import struct
import subprocess
import sys
import tempfile
import time
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from urllib.error import URLError

from board import Server, bounds, probes
from guardian_trace import block, collect, oracle
from judge import judge
from tasks import answer, cases, grade, render, suite


def tokenizer(path):
    """Minimal byte-level GGUF for --engine stub (no tensors or external assets)."""

    def string(s):
        data = s.encode()
        return struct.pack("<Q", len(data)) + data

    def strings(values):
        return struct.pack("<IIQ", 9, 8, len(values)) + b"".join(map(string, values))

    tokens = []
    extra = 256
    for byte in range(256):
        if 33 <= byte <= 126 or 161 <= byte <= 172 or 174 <= byte <= 255:
            tokens.append(chr(byte))
        else:
            tokens.append(chr(extra))
            extra += 1
    fields = {
        "tokenizer.chat_template": "{% for m in messages %}{{ m.role }} {{ m.content }}{% endfor %} assistant",
        "general.architecture": "llama",
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen2",
        "tokenizer.ggml.tokens": strings(
            tokens + ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
        ),
        "tokenizer.ggml.merges": strings([]),
        "tokenizer.ggml.eos_token_id": struct.pack("<Ii", 5, 256),
    }
    data = struct.pack("<4sIQQ", b"GGUF", 3, 0, len(fields))
    for k, v in fields.items():
        data += string(k) + (
            struct.pack("<I", 8) + string(v) if isinstance(v, str) else v
        )
    path.write_bytes(data + bytes(-len(data) % 32))


def fixtures():
    rows = list(suite(None, 440))
    assert len({x["id"] for x in rows}) == 1760
    assert len({render(x) for x in rows}) == 1760
    assert Counter(x["group"] for x in suite(None, 10)) == dict.fromkeys(
        ("code", "math", "tool", "long"), 10
    )
    for x in rows:
        if x["group"] == "tool":
            s = json.dumps(x["gold"])
            assert grade(x, s) == "ok"
            for bad in (
                s.replace("{", '{"name":"record",', 1),
                s + "!",
                s.replace('"active": true', '"active": 1').replace(
                    '"active": false', '"active": 0'
                ),
                s.replace('"arguments":', '"extra":NaN,"arguments":'),
            ):
                assert grade(x, bad) != "ok"
        elif x["group"] == "math":
            assert grade(x, "FINAL: " + x["gold"]) == "ok"
            assert grade(x, "FINAL: " + x["gold"] + "\nextra") != "ok"
        elif x["group"] == "long":
            records = (line.split() for line in render(x).splitlines()[1:-1])
            rev, v = max(
                (int(r), int(v))
                for k, status, r, v in records
                if int(k) == x["key"] and status == "signed"
            )
            assert grade(x, f"{rev} {v}") == "ok"
    assert [answer(i, [-2, 2, 0, 3], 2) for i in range(8)] == [17, -4, 5, 6, 5, 1, 1, 5]
    print("PASS 1760 unique tasks, 40 smoke tasks, four graders")


def rust():
    for source, reason in [
        ('fn main(){println!("42");}', "ok"),
        ('fn main(){println!("42");std::process::exit(0);}', "ok"),
        ("fn main(){}", "wrong"),
        ("fn main(){let a=String::new();let _b=a;drop(a);}", "borrow"),
        (
            'fn main(){let a=std::hint::black_box(i32::MAX);println!("{}",a+1);}',
            "overflow",
        ),
        ("fn main(){loop{std::hint::spin_loop()}}", "timeout"),
    ]:
        assert judge(source, [("", "42")]) == reason, reason
    solution = """fn main(){
        let mut a:Vec<i128>=std::io::read_to_string(std::io::stdin()).unwrap()
            .split_whitespace().skip(2).map(|v|v.parse().unwrap()).collect();
        a.sort_unstable();
        let n=a.len() as i128;
        println!("{}",a.iter().enumerate().map(|(i,x)|(2*i as i128+1-n)*x).sum::<i128>());
    }"""
    assert judge(solution, cases(0)) == "ok"
    print(
        "PASS rustc binary, early exit(0), wrong answer, ownership, overflow, timeout, 300000 elements"
    )


def statistics():
    assert bounds(436, 436, 0.0125)["exact"] < 0.99 <= bounds(437, 437, 0.0125)["exact"]
    assert bounds(440, 439, 0.0125)["exact"] < 0.99
    assert abs(bounds(440, 440, 0.0125)["exact"] - 0.0125 ** (1 / 440)) < 1e-12
    assert abs(bounds(10, 10, 0.05)["wilson"] - 0.787058) < 0.00001
    assert bounds(10, 0, 0.05)["exact"] == 0
    b = block([2, 3, 4], 4, [2, 5, 4], 2)
    assert b["accepted"] == 1 and b["commit"] == 2 and b["agree"] == [True, False, True]
    steps = [
        [block([1] * i, 1, [], 2), block([1] * i, 4, [1, 1, 1], i)]
        for i in range(10, 0, -1)
    ]

    def exhaustive(i):
        if i == len(steps):
            return 0
        return min(b["ms"] + exhaustive(i + b["commit"]) for b in steps[i])

    assert oracle(steps)[0] == exhaustive(0)
    print("PASS Wilson, Clopper-Pearson, Bonferroni, acceptance and exhaustive oracle")


def rejection_law():
    # Exact finite reference for a single conditional step, including zero mass.
    from fractions import Fraction
    from itertools import product

    grid = [
        tuple(Fraction(x, 8) for x in v)
        for v in product(range(9), repeat=3)
        if sum(v) == 8
    ]
    tiny = Fraction(1, 10**12)
    grid.append((tiny, 1 - tiny, Fraction(0)))
    for target, draft in product(grid, repeat=2):
        residual = [max(p - q, 0) for p, q in zip(target, draft)]
        out = [0] * 3
        for i, q in enumerate(draft):
            if not q:
                continue
            accept = min(1, target[i] / q)
            out[i] += q * accept
            if accept < 1:
                for j, mass in enumerate(residual):
                    out[j] += q * (1 - accept) * mass / sum(residual)
        assert tuple(out) == target
    print(f"PASS {len(grid) ** 2} exact rejection-sampling reference pairs")


def negative_controls():
    class Probe:
        def ids(self, text):
            return [1, 2, 3]

        def ask(self, p, n, mode="strict", **kw):
            tokens = [7] * n
            cache = 0 if kw.get("cache_prompt") is False else 3
            if self.leak and n == 16 and cache:
                cache += 1
            if self.bias and mode == "fast" and n == 8:
                tokens = [9] * n
            return {
                "tokens": tokens,
                "text": "",
                "stop": "limit",
                "timing": {"cache_n": cache},
            }

    server = Probe()
    for server.leak, server.bias in ((False, False), (True, False), (False, True)):
        ok, _ = probes(server, ["strict", "fast"], 32, lambda **row: None)
        assert ok == (not server.leak and not server.bias)
    print("PASS shifted sample distribution and excess strict KV reuse detected")


def native_contract():
    class Instrumented:
        def ids(self, text):
            return [2, 3]

        def ask(self, p, n, mode="strict", **kw):
            if mode == "strict":
                return {"tokens": [1, 2, 3, 4]}
            widths = kw["guardian_trace_widths"]
            blocks = [
                {
                    "width": w,
                    "proposal": [1, 2, 3][: w - 1],
                    "total_ms": 5 if w == 4 else 10,
                }
                for w in widths
            ]
            return {"tokens": [len(p) - 1], "timing": {"guardian_blocks": blocks}}

    data = []
    args = SimpleNamespace(native_guardian=True, full=False, trace_tokens=4, suite=None)
    with redirect_stdout(io.StringIO()):
        collect(Instrumented(), args, lambda **r: data.append(r))
    assert data[-1]["tok_s"] == 800 and data[-1]["source"] == "guardian"
    assert all(x["path"] == [(0, 4)] for x in data if x["kind"] == "path")
    print("PASS simulated native Guardian width contract and oracle paths")


def live(binary, root, full):
    model = root / "stub.gguf"
    tokenizer(model)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}/v1"
    proc = subprocess.Popen(
        [
            binary,
            "--engine",
            "stub",
            "--model",
            model,
            "--port",
            str(port),
            "--ctx-size",
            "65536",
            "--stub-reply",
            "fixed reply",
        ],
        stdout=subprocess.DEVNULL,
        stderr=(root / "server.log").open("w"),
    )
    try:
        for _ in range(100):
            if proc.poll() is not None:
                raise RuntimeError((root / "server.log").read_text())
            try:
                server = Server(url)
                break
            except URLError:
                time.sleep(0.1)
        else:
            raise TimeoutError("stub startup")
        for m in ("guardian", "bridge"):
            try:
                server.ask(server.ids("check"), 1, m)
            except ValueError as e:
                assert "server used" in str(e)
            else:
                raise AssertionError("silent fallback")

        def run(name, *flags, expected=0):
            out = root / name
            cmd = [
                sys.executable,
                "-B",
                Path(__file__).with_name("board.py"),
                "--base-url",
                url,
                "--out",
                out,
                *flags,
            ]
            r = subprocess.run(cmd, check=False, stdout=subprocess.DEVNULL)
            assert r.returncode == expected
            return [json.loads(line) for line in out.read_text().splitlines()]

        for size, n in [("quick", 40), ("full", 1760)] if full else [("quick", 40)]:
            data = run(size, "--" + size, expected=int(size == "full"))
            counts = Counter(x["kind"] for x in data)
            assert (
                counts["task"] == 4 * n
                and counts["score"] == 16
                and counts["sample"] == 16
                and counts["kv"] == 16
            )
            assert data[-1]["probes_match"] and data[-1]["suite_gate"] is (
                False if size == "full" else None
            )
            assert all(
                x["ok"] == 0 and x["different"] == 0
                for x in data
                if x["kind"] == "score"
            )
            print(
                f"PASS stub {size}, {n} tasks x 4 arms, 16 sample streams, 16 KV transitions"
            )
        data = run(
            "trace", "--quick", "--collect-guardian-traces", "--trace-tokens", "4"
        )
        assert (
            data[-1]["source"] == "replay"
            and data[-1]["tokens"] == 80
            and data[-1]["free_draft_ceiling"] >= data[-1]["tok_s"] > 0
        )
        assert sum(len(x["blocks"]) for x in data if x["kind"] == "step") == 400
        print(
            "PASS stub mode fallback detection, 20 teacher traces, 400 measured blocks"
        )
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=120)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    with tempfile.TemporaryDirectory() as d:
        live(sys.argv[1], Path(d), "--full" in sys.argv)
    fixtures()
    rust()
    statistics()
    rejection_law()
    negative_controls()
    native_contract()
