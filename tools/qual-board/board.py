"""Live qualification board for oxe-server. See README.md for interpretation."""

import argparse
import hashlib
import json
import math
import os
import time
import urllib.request
from collections import Counter
from pathlib import Path
from statistics import NormalDist

from tasks import GROUPS, grade, render, suite

MODES = ("strict", "fast", "turbo", "guardian", "bridge")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class Server:
    def __init__(self, url, key_env=None):
        self.key = os.environ[key_env] if key_env else None
        self.root = url.rstrip("/").removesuffix("/v1")
        props = self.api("props")
        self.ctx = props["default_generation_settings"]["n_ctx"]
        self.model = props["model_alias"]

    def api(self, path, **body):
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = "Bearer " + self.key
        req = urllib.request.Request(
            self.root + "/" + path, json.dumps(body).encode() if body else None, headers
        )
        with urllib.request.urlopen(req, timeout=3600) as response:
            return json.load(response)

    def ids(self, text):
        return self.api(
            "apply-template",
            messages=[{"role": "user", "content": text}],
            return_tokens=True,
            chat_template_kwargs={"enable_thinking": False},
        )["tokens"]

    def ask(self, p, n, mode="strict", **params):
        if not p or len(p) + n > self.ctx:
            raise ValueError(f"need {len(p) + n} context, have {self.ctx}")
        body = {
            "prompt": p,
            "n_predict": n,
            "return_tokens": True,
            "temperature": 0,
            "seed": 17,
            "oxe_mode": mode,
            "cache_prompt": True,
        }
        start = time.monotonic()
        r = self.api("completion", **(body | params))
        t = r["timings"]
        if t["mode"] != mode:
            raise ValueError(f"requested :{mode}, server used :{t['mode']}")
        if r["truncated"] or not r["tokens"] or len(r["tokens"]) != t["predicted_n"]:
            raise ValueError("truncated input or incomplete token trace")
        if params.get("cache_prompt") is False and t["cache_n"]:
            raise ValueError("cold control reused KV")
        if params.get("speculative") is False and t.get("draft_n", 0):
            raise ValueError("reference still drafting")
        return {
            "tokens": r["tokens"],
            "text": r["content"],
            "stop": r["stop_type"],
            "timing": t,
            "wall_ms": 1000 * (time.monotonic() - start),
        }


def bounds(n, k, alpha):
    z = NormalDist().inv_cdf(1 - alpha)
    p = k / n
    wilson = (
        p + z * z / (2 * n) - z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n)
    ) / (1 + z * z / n)
    if not k:
        return {"wilson": 0, "exact": 0}
    terms = [(i, math.comb(n, i)) for i in range(k, n + 1)]
    lo, hi = 0.0, 1.0
    for _ in range(60):
        x = (lo + hi) / 2
        if sum(c * x**i * (1 - x) ** (n - i) for i, c in terms) < alpha:
            lo = x
        else:
            hi = x
    return {"wilson": wilson, "exact": lo}


def same(a, b):
    return all(a[k] == b[k] for k in ("tokens", "text", "stop"))


def probes(server, modes, samples, emit):
    ok = True
    for mode in ("fast", "turbo"):
        for i in range(8):
            p = server.ids(
                f"Case {mode} {i}: List all squares from 1 to 500, one per line."
            )
            a = server.ask(p, 64, mode)
            if len(a["tokens"]) < 3:
                raise ValueError("KV probe too short")
            q = p + a["tokens"][:-1]
            warm = server.ask(q, 16)
            cold = server.ask(q, 16, cache_prompt=False, speculative=False)
            reused = warm["timing"]["cache_n"]
            match = same(warm, cold) and 0 < reused <= len(p)
            emit(
                kind="kv",
                mode=mode,
                index=i,
                match=match,
                prompt_n=len(p),
                source=a,
                warm=warm,
                cold=cold,
            )
            ok &= match

    # Independent seeds for every stream. One family across all mode comparisons.
    threshold = math.sqrt(math.log(2 * 4 * 3 * 16 * len(modes) / 0.01) / samples)
    sampled_drafts = Counter()
    seed = 0
    for temp in (0.7, 1.0):
        for task in (
            "Write a Rust function to reverse a list.",
            "Compute the sum 1+2+...+30. Explain.",
        ):
            p = server.ids(task)
            for mode in ["reference", *modes]:
                counts = Counter()
                drafts = 0
                for _ in range(samples):
                    seed += 1
                    ref = mode == "reference"
                    r = server.ask(
                        p,
                        8,
                        "strict" if ref else mode,
                        temperature=temp,
                        seed=seed,
                        **({"speculative": False} if ref else {}),
                    )
                    drafts += r["timing"].get("draft_n", 0)
                    for depth in (1, 3, 8):
                        counts[
                            depth, int(digest(r["tokens"][:depth])[:2], 16) % 16
                        ] += 1
                sampled_drafts[mode] += drafts
                if ref:
                    baseline = counts
                distance = (
                    max(
                        abs(counts[k] - baseline[k])
                        for k in counts.keys() | baseline.keys()
                    )
                    / samples
                )
                emit(
                    kind="sample",
                    mode=mode,
                    temperature=temp,
                    task=task,
                    n=samples,
                    last_seed=seed,
                    drafts=drafts,
                    distance=distance,
                    threshold=threshold,
                    bins={d: [counts[d, i] for i in range(16)] for d in (1, 3, 8)},
                )
                ok &= distance <= threshold
    return ok, sampled_drafts


def run(server, args, emit):
    modes = args.modes
    stats = {(m, g): Counter() for m in ["reference", *modes] for g in GROUPS}
    for task in suite(args.suite, 440 if args.full else 10):
        g = task["group"]
        p = server.ids(render(task))
        n = 8192 if g in ("code", "math") else 128
        grades = {}
        for m in ["reference", *modes]:
            r = (
                server.ask(p, n, cache_prompt=False, speculative=False)
                if m == "reference"
                else server.ask(p, n, m)
            )
            if m == "reference":
                ref = r
            key = r["text"], r["stop"]
            if key not in grades:
                grades[key] = (
                    "limit" if r["stop"] == "limit" else grade(task, r["text"])
                )
            passed = grades[key] == "ok"
            if m == "reference":
                teacher = passed
            t = r["timing"]
            stats[m, g].update(
                n=1,
                ok=passed,
                different=not same(ref, r),
                regress=teacher and not passed,
                rescue=passed and not teacher,
                tokens=len(r["tokens"]),
                ms=t["predicted_ms"],
                drafts=t.get("draft_n", 0),
            )
            emit(
                kind="task",
                id=task["id"],
                group=g,
                mode=m,
                input_sha=digest(p),
                prompt_n=len(p),
                grade=grades[key],
                **r,
            )
    gate = True
    for (m, g), c in stats.items():
        adjusted = bounds(c["n"], c["ok"], 0.05 / 4)
        gate &= adjusted["exact"] >= 0.99 and not (m == "strict" and c["different"])
        row = dict(
            kind="score",
            mode=m,
            group=g,
            **c,
            lower95=bounds(c["n"], c["ok"], 0.05),
            family95=adjusted,
            decode_tps=1000 * c["tokens"] / c["ms"] if c["ms"] else None,
        )
        emit(**row)
        print(json.dumps(row), flush=True)
    checks, sampled_drafts = probes(server, modes, args.samples, emit)
    verdict = {
        "kind": "summary",
        "suite_gate": gate if args.full else None,
        "probes_match": checks,
        "sampled_drafts": sampled_drafts,
        "strict_speculation_observed": bool(
            sampled_drafts["strict"]
            and all(stats["strict", g]["drafts"] for g in ("code", "math"))
        ),
        "scope": "finite suite" if args.full else "smoke only",
    }
    emit(**verdict)
    print(json.dumps(verdict))
    return checks and (
        gate if args.full else not any(stats["strict", g]["different"] for g in GROUPS)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    size = parser.add_mutually_exclusive_group(required=True)
    size.add_argument("--quick", action="store_true")
    size.add_argument("--full", action="store_true")
    parser.add_argument("--base-url", default="http://127.0.0.1:8090/v1")
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES[:3]))
    parser.add_argument(
        "--api-key-env",
        help="name of the environment variable holding this server’s bearer key",
    )
    parser.add_argument("--suite", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--samples", type=int)
    parser.add_argument("--collect-guardian-traces", action="store_true")
    parser.add_argument("--native-guardian", action="store_true")
    parser.add_argument("--trace-tokens", type=int, default=32)
    parser.add_argument("--draft-mode", choices=MODES, default="fast")
    args = parser.parse_args()
    if args.samples is None:
        args.samples = 4096 if args.full else 16
    if (
        args.samples < 1
        or args.trace_tokens < 2
        or len(set(args.modes)) != len(args.modes)
        or "strict" not in args.modes
    ):
        parser.error(
            "need positive samples, >=2 trace tokens and unique modes including strict"
        )
    if args.native_guardian and not args.collect_guardian_traces:
        parser.error("--native-guardian requires --collect-guardian-traces")
    server = Server(args.base_url, args.api_key_env)
    for mode in (
        ["guardian" if args.native_guardian else args.draft_mode]
        if args.collect_guardian_traces
        else args.modes
    ):
        server.ask(server.ids("Mode check"), 1, mode)
    with args.out.open("x") as f:

        def emit(**data):
            print(json.dumps(data, allow_nan=False), file=f, flush=True)

        emit(
            kind="run",
            model=server.model,
            ctx=server.ctx,
            full=args.full,
            modes=args.modes,
            suite=hashlib.sha256(args.suite.read_bytes()).hexdigest()
            if args.suite
            else "generated-v1",
        )
        if args.collect_guardian_traces:
            from guardian_trace import collect

            collect(server, args, emit)
            return True
        return run(server, args, emit)


if __name__ == "__main__":
    raise SystemExit(0 if main() else 1)
