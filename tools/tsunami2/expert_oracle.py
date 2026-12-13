#!/usr/bin/env python3
"""T2-B expert residency. From the repo root on Snapdragon Linux:

systemd-run --user --scope -p MemoryMax=13G -p MemorySwapMax=0 \
    python3 -I tools/tsunami2/expert_oracle.py live --device --threads 12 \
    --model "$MODEL" --draft "$DRAFT" --width 6 --out "$HOME/t2b-w6"

Use 8 threads on X Plus. Omit --device for CPU prefill. --device requires
the README BYO-SDK installation. The command builds into a separate Cargo
target, caps residency at 86 only if memory permits, collects disjoint
calibration and training prompts, then runs a fresh strict paired test.
Use --trials 30 for paired ratios. A single pair is a smoke test.
The first build may fetch the pinned public GGML and FastRPC sources.

Build controls are compile-time only. T2B_BENCH=4/6/10 caps the budget and
verify lanes on both sides. T2B_PROFILE is the literal content of a frozen
.profile emitted by live. Normal builds retain uniform residency. For an
offline run use one cold Qwen4 process per trace.

Build with T2B_CAPTURE=1, redirect stderr to a private file, and shut down
cleanly. Use --skip-passes for prefill (one pass per complete 40-layer sweep).
Supply wall time and mixed-read GB/s independently of the measured waits.
Do not fit bandwidth to the same trace used for calibration. --overlap-us is
compute available per layer to hide demand I/O. Repeat at actual widths
10, 6 and 4. Never relabel a wider trace as a narrower verify run.

The wait endpoint is the worker's observation of READY. Concurrent waits
are unioned for the optimistic zero-wait bound. The longest accumulated
worker wait per phase estimates critical stalls. Neither measures device
service directly. The offline future comparison allows advance reads to
overlap all non-stall work. Its allocations are clairvoyant, not profiles.
"""

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field


@dataclass
class Wave:
    stamp: int
    keep: int
    accesses: list = field(default_factory=list)
    spec: list = field(default_factory=list)
    timely: set = field(default_factory=set)


@dataclass
class Layer:
    slot: int
    hot: int
    waves: list = field(default_factory=list)


def minimum(width, hot):
    # LayerPool truncates native hot mappings to Main, excluding Window.
    for n in range(max(32, 8 * width + 4, hot), 257):
        if main_size(n) >= hot:
            return n
    raise ValueError("no feasible quota")


def main_size(n):
    return n - (max(16, min(24, n // 8)) if 48 <= n < 256 else 0)


def union_ns(intervals):
    total = end = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def read_trace(path, skip, width):
    layers, offsets, pending = [], {}, defaultdict(list)
    waits, phases = [], defaultdict(lambda: defaultdict(int))
    count = passes = demand = speculative = late = 0
    last = None
    ended = False
    with open(path) as stream:
        for line in stream:
            if not line.startswith("t2b "):
                continue
            _, ns, tag, a, b, c = line.split()
            ns, a, b, c = map(int, (ns, a, b, c))
            if ended or min(ns, a, b, c) < 0:
                raise ValueError("invalid or concatenated trace")
            if tag == "end":
                if (a, b, c) != (count, 0, 40):
                    raise ValueError("truncated or overflowed capture")
                ended = True
                continue
            count += 1
            if count > 300_000:
                raise ValueError("capture limit")
            if tag == "geom":
                n, hot = divmod(c, 256)
                if (
                    n != 86
                    or not b
                    or b % 4096
                    or a % 4096
                    or a in offsets
                    or minimum(width, hot) > n
                    or len(layers) >= 40
                ):
                    raise ValueError("expected uniform 86-slot LayerGeom")
                offsets[a] = len(layers)
                layers.append(Layer(b, hot))
            elif tag == "call":
                if last != a:
                    expected = 0 if last is None else (last + 1) % 40
                    if a != expected:
                        raise ValueError("missing or reordered layer call")
                    passes += int(a == 0)
                    last = a
                if passes > skip and not 1 <= b <= width:
                    raise ValueError(f"unexpected decode lane count {b}")
            elif tag == "wait":
                if passes > skip:
                    if a != last or c > ns:
                        raise ValueError("unmatched worker wait")
                    waits.append((ns - c, ns))
                    phases[passes, a, b & 255][b >> 8] += c
            elif tag == "access":
                if a & ~255 not in offsets:
                    raise ValueError(
                        "unknown LayerGeom offset or missing capture header"
                    )
                l, e = offsets[a & ~255], a & 255
                layer = layers[l]
                state, flags, distance = c & 255, (c >> 8) & 255, c >> 16
                if flags == 8:
                    pending[l].append(e)
                    if passes > skip:
                        speculative += layer.slot
                    continue
                if flags >= 8 or state >= 3 or last != l or b < distance:
                    raise ValueError(
                        "unsupported restore, failed read or out-of-order access"
                    )
                if not layer.waves or layer.waves[-1].stamp != b:
                    w = Wave(b, b - distance, spec=pending.pop(l, []))
                    layer.waves.append(w)
                w = layer.waves[-1]
                w.accesses.append((e, flags, passes > skip))
                if passes > skip:
                    if (
                        state == 1
                        and e in w.spec
                        and not any(x[0] == e for x in w.accesses[:-1])
                    ):
                        w.timely.add(e)
                    demand += (state == 0) * layer.slot
                    late += (state == 2 and e in w.spec) * layer.slot
            else:
                raise ValueError("unknown event")
    if (
        not ended
        or len(layers) != 40
        or last != 39
        or passes <= skip
        or any(not x.waves for x in layers)
        or any(pending.values())
    ):
        raise ValueError("incomplete sweep")
    critical = sum(max(workers.values()) for workers in phases.values())
    per_layer = [
        sum(max(workers.values()) for (_, a, _), workers in phases.items() if a == l)
        for l in range(40)
    ]
    return layers, {
        "layer_ns": per_layer,
        "passes": passes - skip,
        "demand_bytes": demand,
        "spec_bytes": speculative,
        "pending_spec_bytes": late,
        "wait_union_ns": union_ns(waits),
        "critical_ns": critical,
    }


def replay(layer, n, policy, predict=True):
    """Return per-wave transfer counts. W uses stamp pins in lookup order.
    MIN protects every member of the current union before selecting victims.
    """
    main = main_size(n)
    if main < layer.hot:
        raise ValueError("would truncate hot mapping")
    next_use, future = {}, []
    if policy == "min":
        for i in reversed(range(len(layer.waves))):
            ids = {e for e, _, _ in layer.waves[i].accesses}
            future.append({e: next_use.get(e, math.inf) for e in ids})
            next_use.update(dict.fromkeys(ids, i))
    owner, stamp, last = [None] * n, [0] * n, [0] * n
    counts, tick, pos, result = [0] * 256, 0, {}, []
    for wave in layer.waves:
        misses = spec = 0
        timely = 0
        if policy == "min":
            current = future.pop()
            next_use.update(current)
        if predict and policy == "w":
            issued = set()
            for e in wave.spec:
                if e in pos:
                    continue
                s = next((i for i in range(main, n) if owner[i] is None), None)
                if s is None and main < n:
                    s = min(
                        (i for i in range(main, n) if i not in issued),
                        key=lambda i: (bool(stamp[i]), last[i]),
                        default=None,
                    )
                if s is None:
                    s = next((i for i in range(n) if owner[i] is None), None)
                if s is not None:
                    pos.pop(owner[s], None)
                    pos[e], owner[s], stamp[s] = s, e, 0
                    issued.add(s)
                    spec += 1
        for e, flags, scored in wave.accesses:
            demand, bypass, count = flags & 1, flags & 2, flags & 4
            if demand and (bypass or count):
                tick += 1
                if count and not bypass:
                    counts[e] += 1
                    if tick % 1000 == 0:
                        counts = [v >> 1 for v in counts]
            s = pos.get(e)
            if policy == "w" and predict and e in wave.timely and s in issued:
                timely += 1
                issued.remove(s)
            if s is None:
                misses += 1
                if policy == "min":
                    s = next((i for i in range(n) if owner[i] is None), None)
                    if s is None:
                        s = max(
                            (
                                i
                                for i in range(n)
                                if stamp[i] < wave.keep and owner[i] not in current
                            ),
                            key=lambda i: next_use[owner[i]],
                            default=None,
                        )
                elif policy == "lru":
                    s = min(
                        (i for i in range(n) if stamp[i] < wave.keep),
                        key=lambda i: (owner[i] is not None, last[i]),
                        default=None,
                    )
                else:
                    s = next((i for i in range(main) if owner[i] is None), None)
                    if s is not None:
                        if bypass and main < n:
                            counts[e] = max(counts[e], 1)
                    else:

                        def pick(lo, hi, freq, wave=wave, counts=counts):
                            return min(
                                (i for i in range(lo, hi) if stamp[i] < wave.keep),
                                key=lambda i: (
                                    -1
                                    if owner[i] is None
                                    else counts[owner[i]]
                                    if freq
                                    else 0,
                                    i < layer.hot,
                                    last[i],
                                ),
                                default=None,
                            )

                        m, w = pick(0, main, True), pick(main, n, not bypass)
                        s = (
                            m
                            if w is None
                            or (
                                not bypass
                                and m is not None
                                and counts[e] >= counts[owner[m]]
                            )
                            else w
                        )
                if s is None:
                    raise ValueError("all slots pinned")
                if policy == "w" and predict:
                    issued.discard(s)
                pos.pop(owner[s], None)
                pos[e], owner[s] = s, e
            stamp[s] = wave.stamp
            if demand:
                last[s] = tick
        if scored:
            result.append((misses, spec, timely))
    return result


def allocate(curves, budget):
    """Exact multiple-choice DP. Discard dominated byte/cost pairs."""
    states = {0: (0, ())}
    for curve in curves:
        merged = {}
        for used, (total, plan) in states.items():
            for size, cost, n in curve:
                key = used + size
                if key <= budget and (
                    key not in merged or total + cost < merged[key][0]
                ):
                    merged[key] = total + cost, plan + (n,)
        states = {}
        best = math.inf
        for size, value in sorted(merged.items()):
            if value[0] < best:
                best = value[0]
                states[size] = value
    if not states:
        raise ValueError("no feasible allocation")
    return min(states.values())


def analyse(layers, observed, width, wall, bw, overlap):
    def measure(policy, quotas):
        demand = spec = stall = 0
        for layer, n in zip(layers, quotas):
            for m, p, early in replay(layer, n, policy):
                demand += m * layer.slot
                spec += p * layer.slot
                stall += max(0, (m + p - early) * layer.slot / bw - overlap)
        return {"demand_bytes": demand, "spec_bytes": spec, "stall_ns": stall}

    uniform = [86] * len(layers)
    w = measure("w", uniform)
    measured = observed["critical_ns"]
    upper = observed["wait_union_ns"]
    if not 0 <= measured <= upper <= wall:
        raise ValueError("inconsistent decode wall and wait intervals")
    report = {
        "observed": observed,
        "uniform_w": w,
        "wall_ns": wall,
        "zero_wait_speedup": wall / (wall - upper) if wall > upper else "unbounded",
    }
    report["calibration_error"] = (
        abs(w["stall_ns"] / measured - 1) if measured else None
    )
    if not measured or abs(w["stall_ns"] - measured) > measured * 0.10:
        return dict(report, decision="uncalibrated")
    if upper * 2 < wall:
        return dict(report, decision="stop: zero wait below 2x")
    report["lru"] = measure("lru", uniform)
    report["fixed_min"] = measure("min", uniform)
    floors = [minimum(width, x.hot) for x in layers]
    budget = sum(86 * x.slot for x in layers)
    spare = budget - sum(x.slot * n for x, n in zip(layers, floors))
    curves = []
    cache = {}
    for layer, floor in zip(layers, floors):
        if id(layer) in cache:
            curves.append(cache[id(layer)])
            continue
        curve = []
        for n in range(floor, min(256, floor + spare // layer.slot) + 1):
            try:
                reads = sum(m for m, _, _ in replay(layer, n, "min"))
            except ValueError:
                continue  # prefill waves pinned at their recorded sizes
            if not curve or reads * layer.slot < curve[-1][1]:
                curve.append((n * layer.slot, reads * layer.slot, n))
        cache[id(layer)] = curve
        curves.append(curve)
    traffic, quotas = allocate(curves, budget)
    optimistic = max(wall - measured, traffic / bw)
    report.update(
        budget_bytes=budget,
        future_bytes=traffic,
        future_slots=quotas,
        optimistic_speedup=wall / optimistic if optimistic else "unbounded",
        decision="model only; requires held-out hardware validation",
    )
    return report


def synthetic(width, seed=7):
    """Deterministic fixtures. Half cold working sets, half small hot sets.
    4 GB/s, no hidden service. Model times are generated, never device data.
    """
    # Independent miss counts from the Rust LayerPool::lookup_into fixture.
    golden = {10: (80, 637), 6: (48, 375), 4: (32, 260)}
    layers = []
    for l in range(2):
        layer = Layer(4096 * (400 + 20 * l), 0)
        rng = seed
        for i in range(32):
            ids = list(range(96 if l else 8 * width))
            for k in reversed(range(1, len(ids))):
                rng = (rng * 1664525 + 1013904223) & 0xFFFFFFFF
                j = (rng >> 8) % (k + 1)
                ids[k], ids[j] = ids[j], ids[k]
            layer.waves.append(
                Wave(i + 1, i + 1, [(e, 5, True) for e in ids[: 8 * width]])
            )
        layers.append(layer)
    layers *= 20
    if seed != 7:
        return layers, None
    per_layer = [x.slot * golden[width][l % 2] // 4 for l, x in enumerate(layers)]
    obs = {
        "critical_ns": sum(per_layer),
        "wait_union_ns": sum(per_layer),
        "layer_ns": per_layer,
        "demand_bytes": sum(per_layer) * 4,
        "spec_bytes": 0,
    }
    return layers, obs


def self_test():
    assert [minimum(w, 0) for w in (4, 6, 10)] == [36, 52, 84]
    assert minimum(10, 70) == 86
    assert union_ns([(2, 9), (4, 6), (8, 12), (15, 18)]) == 13
    assert allocate([[(4, 9, 1), (8, 0, 2)], [(2, 3, 1), (4, 0, 2)]], 10) == (3, (2, 1))
    small = Layer(
        4096,
        0,
        [
            Wave(i, i, [(e, 5, True) for e in group])
            for i, group in enumerate([[1, 2], [3, 2], [1, 2]], 1)
        ],
    )
    assert replay(small, 2, "min") == [(2, 0, 0), (1, 0, 0), (1, 0, 0)]
    for p in ("w", "min", "lru"):
        try:
            replay(small, 1, p)
        except ValueError:
            continue
        raise AssertionError("evicted pinned expert")
    spec = Layer(4096, 0, [Wave(1, 1, [(1, 5, True), (1, 5, True)], [1, 2], {1})])
    assert replay(spec, 86, "w") == [(0, 2, 1)]
    assert cost_ns(spec, 86, 4, 0, 0.1, True) > cost_ns(spec, 86, 4, 0, 0.1, False)
    spec.waves[0].timely.clear()
    assert replay(spec, 86, "w") == [(0, 2, 0)]
    for w in (10, 6, 4):
        layers, obs = synthetic(w)
        wall = obs["critical_ns"] * 1.25
        assert analyse(layers, obs, w, wall, 3, 0)["decision"] == "uncalibrated"
        assert analyse(layers, obs, w, wall * 2, 4, 0)["decision"].startswith("stop")
        r = analyse(layers, obs, w, wall, 4, 0)
        assert r["uniform_w"]["demand_bytes"] == obs["demand_bytes"]
        plan, mask = train(layers, obs, w, 4, 0, 0)
        held, _ = synthetic(w, 17)
        costs = [
            sum(cost_ns(x, n, 4, 0, 0, p) for x, n, p in zip(held, counts, pred))
            for counts, pred in [([86] * 40, [True] * 40), (plan, mask)]
        ]
        r.update(
            held_uniform_ns=costs[0],
            held_lru_ns=sum(
                x.slot * m / 4 for x in held for m, _, _ in replay(x, 86, "lru")
            ),
            profile_bytes=sum(x.slot * n for x, n in zip(held, plan)),
            held_profile_ns=costs[1],
            held_modeled_speedup=1 / (0.2 + 0.8 * costs[1] / costs[0]),
            profile=plan,
        )
        print(json.dumps(dict(synthetic_width=w, **r)), flush=True)


def cost_ns(layer, n, bw, overlap, tax, predict):
    return sum(
        max(0, ((m + p - early) + p * tax) * layer.slot / bw - overlap)
        for m, p, early in replay(layer, n, "w", predict)
    )


def train(layers, observed, width, bw, overlap, tax):
    """Fit monotone W curves, ignoring dominated and infeasible points.
    Round extra metadata up by a page per added slot. Credit only prefetch
    hits seen READY on the first demand. Replaying with prefetch off measures
    displacement. tax charges shared SSD bandwidth with the QSA pager.
    """
    budget = sum(86 * x.slot for x in layers)
    curves, cache = [], {}
    for x, measured in zip(layers, observed["layer_ns"]):
        key = id(x), measured
        if key not in cache:
            base = cost_ns(x, 86, bw, overlap, tax, True)
            floor = minimum(width, x.hot)
            grid = sorted(
                {
                    floor,
                    84,
                    85,
                    86,
                    87,
                    88,
                    90,
                    92,
                    96,
                    100,
                    104,
                    112,
                    128,
                    144,
                    160,
                    192,
                    224,
                    256,
                    *range(floor, 86, 4),
                }
            )
            curve = []
            for n in grid:
                if n < floor:
                    continue
                try:
                    cost = cost_ns(x, n, bw, overlap, tax, True)
                except ValueError:
                    continue
                # Preserve the expense of a miss on slow layers. No extrapolated
                # savings on layers with no baseline stalls.
                value = cost * measured / base if base else cost
                if not curve or value < curve[-1][1]:
                    size = n * x.slot + max(0, n - 86) * 4096
                    curve.append((size, value, n))
            cache[key] = curve
        curves.append(cache[key])
    best, counts = allocate(curves, budget)
    if best >= sum(observed["layer_ns"]):
        counts = (86,) * len(layers)
    mask = [
        cost_ns(x, n, bw, overlap, tax, True) <= cost_ns(x, n, bw, overlap, tax, False)
        for x, n in zip(layers, counts)
    ]
    assert sum(n * x.slot for n, x in zip(counts, layers)) <= budget
    return counts, mask


def live(args):
    """Local-only cold-process benchmark. One engine owns FastRPC at a time."""
    import hashlib
    import os
    import platform
    import random
    import shutil
    import socket
    import statistics
    import subprocess
    import time
    import urllib.request
    from pathlib import Path

    if platform.machine() != "aarch64":
        raise SystemExit("live requires an ARM64 Snapdragon Linux host")
    root = Path(__file__).resolve().parents[2]
    model, draft = (Path(p).resolve(strict=True) for p in (args.model, args.draft))
    device = Path("/proc/device-tree/model").read_text().rstrip("\0")
    out = Path(args.out).resolve()
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    env = os.environ.copy()
    for name in ("T2B_PROFILE", "T2B_CAPTURE", "T2B_BENCH"):
        env.pop(name, None)
    env.update(OXE_PREWARM="0", OXE_QWEN4_NVME_KV="1", T2B_BENCH=str(args.width))
    target = root / "target/t2b-live"
    if "OXF_GGML_PROD" not in env:
        prod = root / "target/ggml-prod"
        if not prod.exists():
            prod = Path.home() / ".cache/local-ai/snapdragon-engine/ggml-prod"
        if not (prod / "lib/libggml-cpu.a").exists():
            prod = out / "prod"
            env["OXF_GGML_PROD"] = str(prod)
            subprocess.run(
                ["tools/ci/build_ggml_prod.sh", out / "work"],
                cwd=root,
                env=env,
                check=True,
            )
        env["OXF_GGML_PROD"] = str(prod)
    if args.device and not env.get("FASTRPC_INC"):
        subprocess.run(
            ["tools/ci/fetch_fastrpc_inc.sh", out / "fastrpc"], cwd=root, check=True
        )
        env["FASTRPC_INC"] = str(out / "fastrpc/inc")
    if args.device:
        env["OXE_NPU_STRICT"] = "1"
        env.setdefault(
            "DSP_LIBRARY_PATH",
            f"{Path.home()}/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73",
        )

    def build(name, **options):
        binary = out / name
        feature = "flash-npu-device" if args.device else "flash-npu"
        subprocess.run(
            [
                "cargo",
                "build",
                "--release",
                "--locked",
                "-p",
                "server",
                "--bin",
                "oxe-server",
                "--features",
                feature,
                "--target-dir",
                target,
            ],
            cwd=root,
            env={**env, **options},
            check=True,
        )
        shutil.copy2(target / "release/oxe-server", binary)
        return binary

    def run(binary, label, prompt):
        log = out / (label + ".log")
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        url = f"http://127.0.0.1:{port}"
        command = [
            binary,
            "--model",
            model,
            "--engine",
            "qwen4",
            "--draft-model",
            draft,
            "--spec-type",
            "draft-dflash2",
            "--ctx-size",
            str(args.ctx),
            "--ubatch-size",
            "2048",
            "--flash-threads",
            str(args.threads),
            "--flash-threads-batch",
            str(args.threads),
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "--alias",
            "t2b",
            "--session-ram-bytes",
            "0",
            "--no-warmup",
        ]
        if args.device:
            command.extend(["--oxe-npu-prefill", "device"])
        with log.open("xb") as stderr:
            proc = subprocess.Popen(command, env=env, stdout=stderr, stderr=stderr)
            try:
                deadline = time.monotonic() + 1800
                opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
                while True:
                    if proc.poll() is not None or time.monotonic() > deadline:
                        raise RuntimeError(f"startup failed, see {log}")
                    try:
                        with opener.open(url + "/health", timeout=2):
                            break
                    except OSError:
                        time.sleep(0.25)
                body = json.dumps(
                    {
                        "prompt": prompt,
                        "temperature": 0,
                        "seed": 7,
                        "n_predict": args.tokens,
                        "return_tokens": True,
                        "cache_prompt": False,
                        "stream": False,
                    }
                ).encode()
                req = urllib.request.Request(
                    url + "/completion", body, {"Content-Type": "application/json"}
                )
                with opener.open(req, timeout=3600) as reply:
                    result = json.load(reply)
                status = Path(f"/proc/{proc.pid}/status").read_text()
                hwm = int(status.split("VmHWM:")[1].split()[0])
            finally:
                if proc.poll() is None:
                    proc.terminate()
                # No kill escalation on a FastRPC holder.
                proc.wait()
        if proc.returncode:
            raise RuntimeError(f"unclean shutdown: {log}")
        with log.open() as stream:
            startup = [
                line
                for line in stream
                if line.startswith(("qwen4-r4: cache ", "t2b-profile "))
            ]
        if binary.name in ("capture", "uniform"):
            if not any("(86/256 " in line for line in startup):
                raise RuntimeError(f"86-slot baseline unavailable: {log}")
        elif not any("profile applied" in line for line in startup):
            raise RuntimeError(f"profile rejected: {log}")
        ids, timing = result["tokens"], result["timings"]
        if (
            len(ids) < 2
            or len(ids) != result["tokens_predicted"]
            or timing["predicted_ms"] <= 0
        ):
            raise ValueError(f"missing generated IDs or early stop: {log}")
        metrics = {
            "label": label,
            "tokens": len(ids),
            "timings": timing,
            "vmhwm_kib": hwm,
            "tps": (len(ids) - 1) * 1000 / timing["predicted_ms"],
            "ids_sha256": hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "cache": startup,
        }
        print(json.dumps(metrics), flush=True)
        (out / (label + ".json")).write_text(json.dumps(metrics))
        return metrics, log

    # Keep calibration and training inside one prefill pass. Their prompts
    # never enter the event stream or the held-out measurements.
    capture = build("capture", T2B_CAPTURE="1")

    def collect(name, topic):
        metrics, path = run(
            capture,
            name,
            f"Write a detailed tutorial about {topic}. "
            "Use precise definitions, worked examples, edge cases and exercises. "
            "Continue with a complete implementation and tests in Rust.",
        )
        layers, obs = read_trace(path, 1, args.width)
        return layers, obs, metrics["timings"]["predicted_ms"] * 1e6

    cal, waits, _ = collect("calibration", "topological sorting")
    layers, obs, wall = collect("training", "interval merging")
    if [(x.slot, x.hot) for x in cal] != [(x.slot, x.hot) for x in layers]:
        raise ValueError("geometry changed between calibration and training")
    if not waits["critical_ns"]:
        raise ValueError("calibration has no worker stalls")
    # Estimate effective *exposed* service from a disjoint calibration run.
    # This is not a device bandwidth ceiling. Use separately supplied mixed
    # read bandwidth for the optimistic service bound when available.
    bw = (
        args.gbps
        or sum(x.slot * (m + p - t) for x in cal for m, p, t in replay(x, 86, "w"))
        / waits["critical_ns"]
    )
    report = analyse(layers, obs, args.width, wall, bw, args.overlap_us * 1000)
    report.update(
        device=device,
        width=args.width,
        effective_gbps=bw,
        service_source="mixed read" if args.gbps else "calibration proxy",
    )
    (out / "replay.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report), flush=True)
    binaries = {"uniform": build("uniform")}
    if "future_slots" in report:
        counts, mask = train(
            layers, obs, args.width, bw, args.overlap_us * 1000, args.qsa_tax
        )
        for name, predictions in [("allocation", [True] * 40), ("prediction", mask)]:
            if name == "prediction" and all(mask):
                print("Prediction matches W on every layer. Reusing allocation result.")
                continue
            rows = ";".join(
                f"{x.slot},{x.hot},{n},{int(p)}"
                for x, n, p in zip(layers, counts, predictions)
            )
            profile = f"{args.width}|{model.name}|{device}|{rows}"
            (out / (name + ".profile")).write_text(profile)
            binaries[name] = build(name, T2B_PROFILE=profile)

    held = (
        Path(args.prompt).read_text()
        if args.prompt
        else "Write a complete Rust implementation of a stable priority queue. "
        "Explain complexity, test ties, and include a usage example."
    )
    rng = random.Random(1234)
    ratios = defaultdict(list)
    reference = None
    for trial in range(args.trials):
        names = list(binaries)
        rng.shuffle(names)
        runs = {}
        for name in names:
            result, _ = run(binaries[name], f"{trial:03}-{name}", held)
            reference = reference or result["ids_sha256"]
            if result["ids_sha256"] != reference:
                raise RuntimeError("strict token ID mismatch")
            runs[name] = result["tps"]
        for name in names:
            if name != "uniform":
                ratios[name].append(runs[name] / runs["uniform"])
    summary = {}
    for name, values in ratios.items():
        medians = sorted(
            statistics.median(rng.choices(values, k=len(values))) for _ in range(2000)
        )
        summary[name] = {
            "paired_median": statistics.median(values),
            "pairs": len(values),
            "lower95": medians[49] if len(values) >= 30 else None,
        }
    (out / "pairs.json").write_text(json.dumps(summary))
    print(json.dumps(summary), flush=True)
    if not summary:
        raise SystemExit(
            "Uniform benchmark recorded. Calibration or zero-I/O gate failed."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("self-test")
    offline = sub.add_parser("replay")
    offline.add_argument("trace")
    offline.add_argument("--skip-passes", type=int, default=1)
    offline.add_argument("--wall-ms", type=float, required=True)
    device = sub.add_parser("live")
    device.add_argument("--model", required=True)
    device.add_argument("--draft", required=True)
    device.add_argument("--out", required=True, help="new private output directory")
    device.add_argument(
        "--device", action="store_true", help="use installed Hexagon device prefill"
    )
    device.add_argument("--threads", type=int, choices=(8, 10, 12), default=12)
    device.add_argument("--ctx", type=int, default=1048576)
    device.add_argument("--tokens", type=int, default=128)
    device.add_argument("--trials", type=int, default=1)
    device.add_argument("--prompt", help="held-out prompt file")
    device.add_argument(
        "--qsa-tax",
        type=float,
        default=0.1,
        help="extra transfer cost per speculative byte (default 10%%)",
    )
    for p in (offline, device):
        p.add_argument("--width", type=int, choices=(4, 6, 10), default=10)
        p.add_argument("--gbps", type=float, required=p is offline)
        p.add_argument("--overlap-us", type=float, default=0)
    args = parser.parse_args()
    if args.cmd == "self-test":
        self_test()
        return
    if args.gbps is not None and (not math.isfinite(args.gbps) or args.gbps <= 0):
        parser.error("GB/s must be finite and positive")
    if not math.isfinite(args.overlap_us) or args.overlap_us < 0:
        parser.error("invalid overlap")
    if args.cmd == "replay" and (
        args.skip_passes < 0 or not math.isfinite(args.wall_ms) or args.wall_ms <= 0
    ):
        parser.error("invalid wall time or skip count")
    if args.cmd == "live":
        if (
            args.tokens < 2
            or args.trials < 1
            or not math.isfinite(args.qsa_tax)
            or args.qsa_tax < 0
            or args.overlap_us
            and not args.gbps
        ):
            parser.error("check trials, tokens, tax and bandwidth")
        live(args)
    else:
        layers, obs = read_trace(args.trace, args.skip_passes, args.width)
        print(
            json.dumps(
                analyse(
                    layers,
                    obs,
                    args.width,
                    args.wall_ms * 1e6,
                    args.gbps,
                    args.overlap_us * 1000,
                ),
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
