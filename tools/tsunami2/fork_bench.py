#!/usr/bin/env python3
"""Paired strict CPU or NPU-prefill fork benchmark for Yoga and the X Plus mini PC (stdlib only).

Start a fresh server per device with the same model, quantization and thread pinning.
  OXE_BATCH_MAX_SEQS=4 OXE_VK_ATTN=0 oxe-server -m "$MODEL" --spec-type none \
    --ctx-size 17408 --ubatch-size 256 --api-key-file "$KEYFILE"
  python3 tools/tsunami2/fork_bench.py --key-file "$KEYFILE" --pid "$PID"
  python3 tools/tsunami2/fork_bench.py --key-file "$KEYFILE" --matrix --trials 30 > paired.jsonl

  python3 tools/tsunami2/fork_bench.py --key-file "$KEYFILE" --pool --shared 100 --lanes 1 --trials 30

--pool primes lane zero, runs an unrelated request to replace live KV, then
checks retained COW reuse. Compare on the same prefill backend. For partial
sharing use a prefix that includes at least one retained call boundary.
Cold here means no reused prompt tokens. SSD/model residency is separate.
Each pair uses the same token IDs, seeds and cap. The cold control disables prompt
caching, and the hot control uses separate session labels. Record server stderr for
copied bytes. Use --reference-url for a separate B=1 server on the same key.
"""
import argparse
import concurrent.futures
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import statistics
import threading
import time
import urllib.request


def stats(pid):
    if not pid:
        return {}
    root = Path("/proc") / str(pid)
    fields = (root / "stat").read_text().rsplit(")", 1)[1].split()
    data = dict(minflt=int(fields[7]), majflt=int(fields[9]))
    for line in (root / "status").read_text().splitlines():
        key, value = line.split(":", 1)
        if key in ("VmRSS", "VmHWM"):
            data[key + "_KiB"] = int(value.split()[0])
    for line in (root / "cgroup").read_text().splitlines():
        if line.startswith("0::"):
            for name in ("memory.current", "memory.peak"):
                p = Path("/sys/fs/cgroup") / line[3:].lstrip("/") / name
                if p.exists():
                    data[name] = int(p.read_text())
    return data


def percentile(xs, p):
    return sorted(xs)[max(0, math.ceil(p * len(xs)) - 1)] if xs else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--key-file", required=True, type=Path)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--reference-url")
    parser.add_argument("--pid", type=int)
    parser.add_argument("--matrix", action="store_true")
    parser.add_argument("--trials", type=int, default=1)
    parser.add_argument("--length", type=int, default=4096)
    parser.add_argument("--outputs", type=int, default=1)
    parser.add_argument("--shared", type=int, default=90)
    parser.add_argument("--lanes", type=int, choices=range(1, 5), default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--pool", action="store_true", help="measure retained prefix after unrelated work")
    parser.add_argument("--hot", action="store_true")
    parser.add_argument("--stagger", type=float, default=0, help="seconds between lane starts")
    parser.add_argument("--soak-seconds", type=float, default=0, help="minimum measured duration per cell")
    args = parser.parse_args()
    if min(args.length, args.trials, args.outputs) < 1 or not 0 <= args.shared <= 100 or args.stagger < 0:
        parser.error("use positive lengths, trials and outputs, nonnegative stagger and 0..100 shared")
    if args.pool and (args.matrix or args.hot or args.length * args.shared // 100 < 512):
        parser.error("--pool requires a single cold cell with at least 512 shared tokens")
    key = args.key_file.read_text().splitlines()[0].strip()
    rng = random.Random(73)

    def post(url, body, session, route="/completion"):
        req = urllib.request.Request(url + route, json.dumps(body).encode(), {
            "Authorization": "Bearer " + key, "Content-Type": "application/json",
            "X-Oxe-Session": session})
        return urllib.request.urlopen(req, timeout=1800)

    with post(args.url, {"content": Path(__file__).read_text()}, "tokenize", "/tokenize") as r:
        vocab = sorted(set(json.load(r)["tokens"]))
    cells = itertools.product([1, 2, 4], [4096, 16384], [0, 50, 90, 100],
                              [1, 256], [0, 0.8], [0, 0.05], [False, True]) if args.matrix else [
        (args.lanes, args.length, args.shared, args.outputs, args.temperature, args.stagger, args.hot)]
    failed = 0
    for b, n, share, cap, temp, stagger, hot in cells:
        cell = dict(b=b, length=n, shared=share, cap=cap, temperature=temp, stagger=stagger, hot=hot)
        ratios = []
        resumes = []
        missed = 0
        until = 0
        for trial in itertools.count(-1):
            if trial == 0:
                until = time.monotonic() + args.soak_seconds
            if trial >= args.trials and time.monotonic() >= until:
                break
            common = rng.choices(vocab, k=n * share // 100)
            bodies = [dict(prompt=common + rng.choices(vocab, k=n-len(common)), n_predict=cap,
                           seed=113+i, ignore_eos=True, temperature=temp, n_probs=1,
                           speculative=False, cache_prompt=True) for i in range(b)]
            refs = []
            for body in bodies:
                with post(args.reference_url or args.url, dict(body, cache_prompt=False,
                          return_tokens=True), "reference") as r:
                    refs.append(json.load(r)["tokens"])
            times = {}
            for arm in rng.sample(["control", "fork"], 2):
                if args.pool:
                    with post(args.url, dict(bodies[0], n_predict=1), "trial") as r:
                        r.read()
                # Clear live KV without warming the measured prompt, or explicitly prime it.
                prime = bodies[0] if hot else dict(bodies[0], prompt=[next(v for v in vocab if v != bodies[0]["prompt"][0])], cache_prompt=False)
                with post(args.url, dict(prime, n_predict=1), "trial") as r:
                    r.read()
                before = stats(args.pid)
                barrier = threading.Barrier(b + 1)

                def lane(i):
                    session = "trial" if arm == "fork" else f"trial-{i}"
                    barrier.wait()
                    time.sleep(stagger * i)
                    ids, stamps = [], []
                    final = None
                    with post(args.url, dict(bodies[i], stream=True, cache_prompt=hot or arm == "fork"), session) as response:
                        for line in response:
                            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                                continue
                            event = json.loads(line[5:])
                            now = time.monotonic() - start
                            for row in event.get("completion_probabilities", []):
                                ids.append(row["id"])
                                stamps.append(now)
                            if event.get("stop"):
                                final = event
                    done = time.monotonic() - start
                    if not final or not ids or ids != refs[i] or len(ids) != final["tokens_predicted"]:
                        raise RuntimeError(f"token mismatch or incomplete stream {cell} {arm} lane {i}")
                    t = final["timings"]
                    if t["mode"] != "strict" or final["tokens_evaluated"] != n:
                        raise RuntimeError("unexpected mode or length")
                    gaps = [y-x for x, y in zip(stamps, stamps[1:])]
                    return dict(first=stamps[0], done=done, tokens=len(ids), timings=t,
                                decode_tps=len(gaps)/sum(gaps) if sum(gaps) else None,
                                gap50=percentile(gaps, .5), gap95=percentile(gaps, .95),
                                prompt_sha256=hashlib.sha256(json.dumps(bodies[i]["prompt"]).encode()).hexdigest())

                with concurrent.futures.ThreadPoolExecutor(b) as pool:
                    futures = [pool.submit(lane, i) for i in range(b)]
                    start = time.monotonic()
                    barrier.wait()
                    rows = [f.result() for f in futures]
                times[arm] = max(row["first"] for row in rows)
                sources = [row["timings"]["resume_src"] for row in rows]
                if args.pool and arm == "fork":
                    for lane_index, row in enumerate(rows):
                        t = row["timings"]
                        if t["resume_src"] != "cow" or t["cache_n"] < 512 or t["prompt_n"] + t["cache_n"] != n:
                            raise RuntimeError(f"missing sealed prefix: {t}")
                        if (lane_index == 0 or share == 100) and t["prompt_n"] != 0:
                            raise RuntimeError("exact pool hit recomputed prompt tokens")
                        if trial >= 0:
                            resumes.append(t["resume_ms"])
                print(json.dumps(dict(**cell, pool=args.pool, trial=trial, arm=arm, lanes=rows, before=before,
                                      after=stats(args.pid), last_first=times[arm],
                                      cohort_prompt_tps=b*n/times[arm], forks=sources.count("fork"),
                                      pool_hits=sources.count("cow"),
                                      wall=max(row["done"] for row in rows))), flush=True)
                if not hot and not args.pool and any(s not in ("cold", "fork", "cow") for s in sources):
                    raise RuntimeError("unexpected warm cache in cold trial")
                if args.pool and arm == "control" and any(row["timings"]["cache_n"] for row in rows):
                    raise RuntimeError("pool control reused prompt tokens")
                if arm == "control" and any(s in ("fork", "cow") for s in sources):
                    raise RuntimeError("control shared state")
                if arm == "fork" and trial >= 0 and not args.pool and not hot and not stagger and share >= 90:
                    missed += int(sources.count("fork") + sources.count("cow") != b-1)
            if trial >= 0:
                ratios.append(times["control"] / times["fork"])
        boot = [statistics.median(rng.choices(ratios, k=len(ratios))) for _ in range(2000)]
        lower = percentile(boot, .025) if len(ratios) >= 30 else None
        gate = None
        if not args.pool and not hot and not stagger:
            if b == 4 and share == 90:
                gate = 2.0
            elif b == 1 or share == 0:
                gate = 1/1.03
        passed = lower > gate if lower is not None and gate is not None else None
        if args.pool:
            passed = bool(resumes) and max(resumes) < 1
        failed += int(passed is False or missed == len(ratios))
        print(json.dumps(dict(**cell, pool=args.pool, resume_p95_ms=percentile(resumes, .95),
                              resume_max_ms=max(resumes, default=None), ratios=ratios, median=statistics.median(ratios),
                              incomplete_forks=missed, lower95=lower, gate=gate, passed=passed)), flush=True)
    if failed:
        raise SystemExit(f"{failed} cells missed the speed gate or never forked all lanes")


if __name__ == "__main__":
    main()
