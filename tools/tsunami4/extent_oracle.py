#!/usr/bin/env python3
"""Offline T5-B oracle. python3 -I tools/tsunami4/extent_oracle.py replay rounds.jsonl

One JSON object per matched strict history. See fixture() for the schema.
nodes = [parent, source bitset, reads], in topological order. reads, resident
and pending use [class (0 expert or 1 QSA), opaque file, generation, offset,
length]. Only include pending coverage guaranteed ready by the overlap budget.
path contains verified input lanes, including root. dp contains incumbent lanes.
shape_ms[width-1][siblings] excludes exposed reads. Use measured queue rates.
No raw prompt, path names, or token text. Never feed the oracle path into inference.

From the repo root with a configured ARM64 GNU cross toolchain, ggml
archive and QEMU runner (-cpu max), run the parity tests with
cargo test --locked --target aarch64-unknown-linux-gnu -p server --features flash --lib -- qwen4_engine::extent_tree qwen4_engine::proposal_spans

Run the live 12-core Yoga benchmark from the repo root with
python3 -I tools/tsunami4/extent_oracle.py yoga TARGET.gguf DFLASH2.gguf prompts.jsonl
Omit prompts.jsonl for a single smoke test. Each line is target IDs or a JSON string. Optional --counters points
to paired JSONL records with pair (zero-based), outputs, baseline_bytes (matched serial DRAM bytes summed
over all outputs) and controller_bytes (candidate DRAM bytes over timed decode).
Use --profiles priors.jsonl for physical replay. Without it, collect build-local
keys and measure shape fallback. Supply one object per prompt, keyed by zero-based
output offset. Use only earlier, independent observations. Each entry provides the following fields.
  epoch (pair + 1), key (from keys = [[offset,key], ...]), bytes_ms, ops_ms,
  overlap_ms, shape_ms (excluding exposed I/O), resident (ranges as above),
  inflight ([[eta_ms, *range], ...]), samples (2..8 observed whole paths,
  each a list of [lane, layer, expert_or_sector, *range] for the matching
  topological trie). Use {} when missing. Cap each prompt with profiles at 1 MiB.
Do not infer DRAM from file misses or use this fixture for performance claims.
Run cold and warm experiments separately. Use >=30 independent pairs per workload.
"""
import argparse
import json
import math
import random
import statistics
import subprocess
import tempfile
from collections import defaultdict
from itertools import islice
from pathlib import Path


def records(path):
    with open(path, "rb") as stream:
        for _ in range(100000):
            line = stream.readline(2**20 + 1)
            if not line:
                return
            if len(line) > 2**20:
                raise ValueError("oversized record")
            yield json.loads(line)
        if stream.read(1):
            raise ValueError("too many rounds")


def union(reads, covered):
    events = defaultdict(list)
    for side, spans in enumerate((reads, covered)):
        for kind, file, gen, start, size in spans:
            if kind not in (0, 1) or min(file, gen, start) < 0 or size <= 0 or start + size >= 2**64:
                raise ValueError("invalid physical read")
            events[kind, file, gen].extend([(start, side, 1), (start + size, side, -1)])
    sizes, runs = [0, 0], 0
    for (kind, _, _), points in events.items():
        counts = [0, 0]
        prev, end = 0, -1
        for pos, side, delta in sorted(points):
            if pos > prev and counts[0] and not counts[1]:
                sizes[kind] += pos - prev
                runs += prev != end
                end = pos
            counts[side] += delta
            prev = pos
    return sum(sizes), runs, sizes[1]


def replay(r, warm, omit=0, swap=False):
    nodes, path = r["nodes"], r["path"]
    if not 1 <= len(nodes) <= 65 or nodes[0][0] != -1 or path[0] != 0:
        raise ValueError("invalid root")
    if any(not 0 <= p < i for i, (p, _, _) in enumerate(nodes) if i):
        raise ValueError("invalid parent")
    if any(not 0 <= i < len(nodes) for i in path + r["dp"]):
        raise ValueError("invalid lane")
    if any(not math.isfinite(r[k]) or r[k] < 0 for k in
           ("draft_ms", "planner_ms", "overlap_ms", "bytes_ms", "ops_ms")):
        raise ValueError("invalid service measurement")
    if min(r["remaining"], r["cap"], r["bytes_ms"], r["ops_ms"]) <= 0:
        raise ValueError("invalid timing or output budget")
    if any(nodes[i][0] != p for p, i in zip(path, path[1:])):
        raise ValueError("invalid verified path")
    cover = r["resident"] + r["pending"] if warm else []
    cap = min(r["cap"], 16)
    if swap:
        # Permute source + read labels only among siblings. Keep target path fixed.
        groups = defaultdict(list)
        for i, (p, _, _) in enumerate(nodes):
            groups[p].append(i)
        nodes = nodes.copy()
        for group in groups.values():
            for a, b in zip(group[:len(group)//2], reversed(group)):
                nodes[a], nodes[b] = nodes[b], nodes[a]

    def price(tree):
        if (0 not in tree or len(tree) > cap or
                any(nodes[i][0] not in tree for i in tree if i)):
            raise ValueError("invalid subtree")
        n = len(tree)
        sibs = n - 1 - len({nodes[i][0] for i in tree if i})
        size, runs, qsa = union((e for i in tree for e in nodes[i][2]), cover)
        shape = r["shape_ms"][n-1][sibs]
        if not math.isfinite(shape) or shape <= 0:
            raise ValueError("invalid shape timing")
        ms = shape + r["draft_ms"] + r["planner_ms"]
        ms += max(0, max(size/r["bytes_ms"], runs/r["ops_ms"]) - r["overlap_ms"])
        commits = min(r["remaining"], len(tree.intersection(path)))
        return commits/ms, commits, ms, size, qsa

    # A lane can join two adjacent runs, so even a clairvoyant path
    # alone need not be optimal. Retain the incumbent and every path prefix.
    # Use an exhaustive search through 12 nodes and a bounded beam above.
    choices = [set(path[:i]) for i in range(1, min(cap, len(path))+1)]
    if len(nodes) <= 12:
        choices = []
        for mask in range(1, 1 << len(nodes), 2):
            if mask.bit_count() <= cap:
                tree = {i for i in range(len(nodes)) if mask >> i & 1}
                if all(nodes[i][0] in tree for i in tree if i):
                    choices.append(tree)
    else:
        choices.append(set(r["dp"]))
        beam = [frozenset([0])]
        for i, (parent, sources, _) in enumerate(nodes[1:], 1):
            if omit and not sources & ~omit:
                continue
            added = [t | {i} for t in beam if parent in t and len(t) < cap]
            if added:
                beam = sorted(beam + added, key=price, reverse=True)[:32]
        choices.extend(beam)
    best = max(price(t) for t in choices if not omit or all(nodes[i][1] & ~omit for i in t if i))
    return price(set(r["dp"])), best


def fixture():
    a = [0, 2, 7, 0, 1310720]
    b = [0, 2, 7, 1310720, 1310720]
    q = [1, 3, 2, 0, 4096]
    return dict(nodes=[[-1, 0, [a]], [0, 1, [b]], [0, 2, [a, q]], [2, 4, [q]]],
                path=[0, 2, 3], dp=[0, 1], cap=3, remaining=3, resident=[a],
                pending=[q], shape_ms=[[10], [12], [14, 15]], draft_ms=1,
                planner_ms=.1, overlap_ms=0, bytes_ms=3e6, ops_ms=200)


def oracle(rows):
    totals = defaultdict(lambda: [0]*7)
    for row in rows:
        sources = set()
        for _, mask, _ in row["nodes"]:
            sources.update(1 << i for i in range(16) if mask & (1 << i))
        for warm in (False, True):
            for label, omit, swap in [("all", 0, False), ("swap", 0, True)] + [
                    (f"without-{s}", s, False) for s in sorted(sources)]:
                dp, best = replay(row, warm, omit, swap)
                t = totals["warm" if warm else "cold", label]
                t[6] += len(row["nodes"]) > 12
                for i, x in enumerate((*dp[1:4], *best[1:4])):
                    t[i] += x
    for key, (a, b, c, d, e, f, bounded) in totals.items():
        gain = d*b/(a*e)
        print(*key, dict(oracle_ratio=gain, dp_bytes_commit=c/a,
                         oracle_bytes_commit=f/d, bounded_rounds=bounded, stop=gain < 1.15))


def summarize(pairs, counters=None):
    if not pairs or any(set(pair) != {"plain", "dp", "extent"} for pair in pairs):
        raise ValueError("missing paired runs")
    if any(r["outputs"] <= 0 or not 0 < r["passes"] <= r["outputs"] or
           not math.isfinite(r["seconds"]) or r["seconds"] <= 0
           for p in pairs for r in p.values()):
        raise ValueError("empty or invalid timed run")
    if any(len({row["outputs"] for row in p.values()}) != 1 for p in pairs):
        raise ValueError("unmatched histories")
    outputs = sum(p["extent"]["outputs"] for p in pairs)
    elapsed = sum(p["extent"]["seconds"] for p in pairs)
    if not outputs or elapsed <= 0:
        raise ValueError("no measured continuation")
    result = {"pairs": len(pairs), "outputs": outputs}
    for arm in ("plain", "dp", "extent"):
        times = sorted(p[arm]["seconds"] for p in pairs)
        passes = sum(p[arm]["passes"] for p in pairs)
        result[arm] = dict(tok_s=outputs/sum(times), outputs_per_pass=outputs/passes,
                           accepted_per_pass=(outputs-passes)/passes,
                           p50_s=statistics.median(times), p95_s=times[math.ceil(.95*len(times))-1])
    rng = random.Random(53)
    draws = []
    for _ in range(2000):
        sample = rng.choices(pairs, k=len(pairs))
        draws.append(sum(p["dp"]["seconds"] for p in sample) /
                     sum(p["extent"]["seconds"] for p in sample))
    draws.sort()
    result["speedup_vs_dp"] = result["extent"]["tok_s"]/result["dp"]["tok_s"]
    result["paired_95"] = [draws[49], draws[1949]]
    durations = sorted(t for p in pairs for t in p["extent"]["us"])
    result["planner_calls"] = len(durations)
    result["physical_calls"] = sum(p["extent"]["physical"] for p in pairs)
    if durations:
        result["planner_p95_us"] = durations[math.ceil(.95*len(durations))-1]
    if counters is not None:
        readings = list(islice(counters, len(pairs)+1))
        if len(readings) != len(pairs):
            raise ValueError("need one matched counter record per pair")
        for i, r in enumerate(readings):
            if (r["pair"] != i or r["outputs"] != pairs[i]["extent"]["outputs"] or
                    any(type(r[k]) is not int or r[k] <= 0 for k in ("baseline_bytes", "controller_bytes"))):
                raise ValueError("invalid counter pair")
        result["effective_GB_s"] = sum(r["baseline_bytes"] for r in readings)/elapsed/1e9
        result["controller_GB_s"] = sum(r["controller_bytes"] for r in readings)/elapsed/1e9
    return result


def yoga(args):
    rng = random.Random(53)
    config = dict(model=str(args.model.resolve(strict=True)), draft=str(args.draft.resolve(strict=True)),
                  rows=args.rows)
    command = ["cargo", "test", "--locked", "--release", "-p", "server", "--features", "flash",
               "--lib", "--no-run", "--message-format=json"]
    with tempfile.TemporaryFile(mode="w+") as log:
        subprocess.run(command, stdout=log, check=True)
        log.seek(0)
        exe, = [r["executable"] for r in map(json.loads, log)
                if r.get("executable") and r["target"]["name"] == "server"]
    profiles = records(args.profiles) if args.profiles else None
    pairs = []
    with tempfile.TemporaryFile(mode="w+") as prompts, tempfile.TemporaryFile(mode="w+") as log:
        print(json.dumps(config), file=prompts)
        smoke = ("<|im_start|>user\nWrite a Rust function that merges sorted byte ranges, "
                 "with unit tests.<|im_end|>\n<|im_start|>assistant\n")
        for prompt in records(args.prompts) if args.prompts else [smoke]:
            if not isinstance(prompt, (list, str)) or not 1 <= len(prompt) <= 4016 or len(pairs) >= 1024:
                raise ValueError("expected 1..4016 target tokens per prompt and <=1024 pairs")
            prior = next(profiles, None) if profiles is not None else {}
            if not isinstance(prior, dict):
                raise ValueError("need one prior object per prompt")
            line = json.dumps(dict(prompt=prompt, profiles=prior, first=rng.choice([True, False])))
            if len(line) + 1 >= 1 << 20:
                raise ValueError("combined prompt and priors too large")
            print(line, file=prompts)
            pairs.append({})
        if profiles is not None and next(profiles, None) is not None:
            raise ValueError("too many profiles")
        prompts.seek(0)
        run = subprocess.run([exe, "yoga_strict_pairs", "--ignored", "--nocapture", "--test-threads=1"],
                             stdin=prompts, stdout=log)
        log.seek(0)
        for line in log:
            print(line, end="")
            if "T5B {" in line:
                r = json.loads(line.split("T5B ", 1)[1])
                pairs[r["pair"]][r["arm"]] = r
        run.check_returncode()
    stats = summarize(pairs, records(args.counters) if args.counters else None)
    print(json.dumps(stats, indent=2))
    if len(pairs) < 30:
        print("Smoke test only. Fewer than 30 prompt pairs.")
    if not stats["planner_calls"]:
        raise SystemExit("No eligible tree reached the planner")
    if not stats["physical_calls"] and args.profiles:
        raise SystemExit("No matched physical profile reached the planner")
    if not stats["physical_calls"]:
        print("Shape fallback only. Physical cache snapshots unavailable for this run.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("replay").add_argument("trace")
    sub.add_parser("test")
    live = sub.add_parser("yoga")
    for name in ("model", "draft"):
        live.add_argument(name, type=Path)
    live.add_argument("prompts", type=Path, nargs="?")
    live.add_argument("--counters")
    live.add_argument("--profiles")
    live.add_argument("--rows", type=int, choices=(8, 16), default=8)
    args = parser.parse_args()
    if args.cmd == "test":
        r = fixture()
        assert replay(r, False)[1][3:] == (1314816, 4096)
        assert replay(r, True)[1][3] == 0
        assert replay(r, True, 2)[1][1] == 1
        oracle([r])
        wide = dict(r, nodes=r["nodes"] + [[0, 4, []] for _ in range(12)])
        assert replay(wide, False)[1] == replay(r, False)[1]
        fixture_row = dict(outputs=4, passes=1, seconds=.038, physical=1, us=[100])
        pairs = [{name: fixture_row for name in ("dp", "plain", "extent")}]
        stats = summarize(pairs, [dict(pair=0, outputs=4, baseline_bytes=4*1619430400,
                                       controller_bytes=2038860800)])
        assert round(stats["effective_GB_s"], 2) == 170.47
        assert round(stats["controller_GB_s"], 2) == 53.65
        assert stats["extent"]["outputs_per_pass"] == 4
    elif args.cmd == "replay":
        oracle(records(args.trace))
    else:
        yoga(args)


if __name__ == "__main__":
    main()
