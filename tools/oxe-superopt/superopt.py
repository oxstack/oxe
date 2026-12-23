# SPDX-License-Identifier: MIT
"""Search ordered BF16 schedules on a native AArch64 core."""

import argparse
import hashlib
import itertools
import json
import os
import random
import subprocess
import tempfile
from pathlib import Path
from statistics import median

HERE = Path(__file__).resolve().parent
ASM = HERE.parents[1] / "crates/qwen4exp/src/fitq_engine/fitq_bf16.S"
FLAGS = ["-O3", "-ffp-contract=off", "-fno-vectorize", "-fno-slp-vectorize"]
SYMBOLS = """#ifdef __APPLE__
#define OXE_SYM(x) _##x
#define PRIVATE(x) .private_extern OXE_SYM(x)
#else
#define OXE_SYM(x) x
#define PRIVATE(x) .hidden OXE_SYM(x)
#endif
"""


def portable(src):
    for name in ("fitq_bf16_ordered", "fitq_bf16_decode"):
        src = src.replace(".hidden " + name, f"PRIVATE({name})")
        src = src.replace(".global " + name, f".global OXE_SYM({name})")
        src = src.replace(name + ":", f"OXE_SYM({name}):")
    return SYMBOLS + src


def generate(src, unroll, load, distance):
    # Retain the production dispatch, ABI saves, odd tail and decode kernel.
    a = src.index("    // Load four K")
    b = src.index("    ldp d12,d13", a)
    code = [
        "    // Load four K values per q register or replicate individual scalars.",
        f"    cmp x3,#{unroll}",
        "    b.lo 2f",
        "    stp d8,d9,[sp,#-48]!",
        "    stp d10,d11,[sp,#16]",
        "    stp d12,d13,[sp,#32]",
        "1:",
        f"    prfm pldl1keep,[x0,#{distance}]",
    ]
    rows = [1, 7, 8, 9, 10, 11, 12, 13]
    lanes = min(4, unroll) if load == "ldr" else 1
    code.append(f"    .rept {unroll // lanes}")
    for i, ptr in enumerate(rows):
        if load == "ldr":
            op = f"ldr {'q' if lanes == 4 else 'd'}{6 + i},[x{ptr}],#{4 * lanes}"
        else:
            op = f"ld1r {{v{6 + i}.4s}},[x{ptr}],#4"
        code.extend([rf"    .if \t >= {i + 1}", "        " + op, "    .endif"])
    code.extend(
        [
            "    .irp lane," + ",".join(map(str, range(lanes))),
            "    ldr q5,[x0],#16",
            "    shll v0.4s,v5.4h,#16",
            "    shll2 v1.4s,v5.8h,#16",
        ]
    )
    for i in range(8):
        code.extend(
            [
                rf"    .if \t >= {i + 1}",
                rf"        update_lane v{6 + i},\lane,v{16 + 2 * i},v{17 + 2 * i}",
                "    .endif",
            ]
        )
    code.extend(
        [
            "    .endr",
            "    .endr",
            f"    sub x3,x3,#{unroll}",
            f"    cmp x3,#{unroll}",
            "    b.hs 1b",
            "",
        ]
    )
    return src[:a] + "\n".join(code) + src[b:]


def run(*args):
    return subprocess.run(
        args, capture_output=True, text=True, check=True, timeout=60
    ).stdout


# Timings are ns per token per eight output channels.
WORKLOAD = {
    "B1": (1, 35),
    "B4": (4, 25),
    "B12": (12, 15),
    "prefill": (128, 15),
    "tail": (7, 10),
}


def score(times):
    return round(sum(times[k] * w for k, (_, w) in WORKLOAD.items()) / 100, 6)


def rank(rows):
    baseline = next(r["times"] for r in rows if r["kernel"] == "baseline")
    for row in rows:
        row["score_ns"] = score(row["times"])
        row["regressions"] = [k for k in WORKLOAD if row["times"][k] > baseline[k]]
        if row["regressions"]:
            row["rejection"] = "workload regression"
    rows.sort(
        key=lambda r: (
            bool(r["regressions"]),
            r["score_ns"],
            r["kernel"] != "baseline",
            r["kernel"],
            r["n"],
        )
    )


def search(args, tmp):
    src = args.source.read_text()
    rows = []
    schedules = itertools.product((2, 4, 8), ("ldr", "ld1r"), (128, 256, 384, 512))
    run("clang", *FLAGS, "-c", HERE / "oracle.c", "-o", tmp / "oracle.o")
    for spec in [None, *schedules]:
        name = "baseline" if not spec else "-".join(map(str, spec))
        source = tmp / (name + ".S")
        source.write_text(portable(generate(src, *spec) if spec else src))
        reason = ""
        try:
            run(
                "clang",
                "-target",
                "arm64-apple-macos11",
                "-c",
                source,
                "-o",
                tmp / "apple.o",
            )
            run("clang", source, tmp / "oracle.o", "-o", tmp / name)
            run(tmp / name)
        except subprocess.TimeoutExpired:
            reason = "compiler or verifier timeout"
        except subprocess.CalledProcessError as e:
            reason = (
                f"exit {e.returncode} " + e.stderr.replace(str(tmp), "<build>")[:160]
            )
        for n in [1024] if not spec else [32, 64, 128, 256, 1024]:
            samples = {k: [] for k in WORKLOAD}
            rows.append({"kernel": name, "n": n, "rejection": reason, "samples": samples})
    good = [r for r in rows if not r["rejection"]]
    if not good or good[0]["kernel"] != "baseline":
        raise RuntimeError(rows[0])
    thermal = []
    if not args.verify:
        sensors = [
            f.parent / "temp"
            for f in Path("/sys/class/thermal").glob("thermal_zone*/type")
            if f.read_text().startswith("cpu")
        ]

        def sample():
            return max((int(f.read_text()) for f in sensors), default=None)

        run(tmp / "baseline", "1024", str(args.warm_ms))
        thermal.append(sample())
        for _ in range(30):
            run(tmp / "baseline", "1024", "1000")
            thermal.append(sample())
            if len(thermal) >= 5 and (
                not sensors or max(thermal[-5:]) - min(thermal[-5:]) <= 2000
            ):
                break
        else:
            raise RuntimeError("CPU temperatures failed to stabilize")
        rng = random.Random(3)
        for _ in range(args.rounds):
            thermal.append(sample())
            rng.shuffle(good)
            for r in good:
                for key, (tokens, _) in WORKLOAD.items():
                    ns = run(tmp / r["kernel"], str(r["n"]), str(args.ms), str(tokens))
                    r["samples"][key].append(float(ns))
        for r in good:
            r["times"] = {k: median(v) for k, v in r["samples"].items()}
        rank(good)
        best = good[0]["kernel"]
        if best != "baseline":
            u, op, d = best.split("-")
            Path(args.out + ".S").write_text(generate(src, int(u), op, int(d)))
        for r in good[1:]:
            r["rejection"] = r["rejection"] or "higher score or tie"
    report = {
        "config": {
            key: val for key, val in vars(args).items() if key not in ("source", "out")
        },
        "sha256": hashlib.sha256(src.encode()).hexdigest(),
        "peak_cpu_milliC": thermal,
        "compiler": run("clang", "--version").splitlines()[0],
        "version": 3,
        "shape": "K2048 N1024",
        "tokens_and_percent": WORKLOAD,
        "winner": None if args.verify else [good[0]["kernel"], good[0]["n"]],
        "results": rows,
    }
    Path(args.out + ".json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(len(good), "verified of", len(rows), good[0], rows[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=ASM)
    p.add_argument("--cpu", type=int, default=7)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out", default="results")
    p.add_argument("--warm-ms", type=int, default=10000)
    p.add_argument("--ms", type=int, default=60)
    p.add_argument("--tile", type=int, choices=range(1, 9), default=8)
    p.add_argument("--rounds", type=int, default=5)
    args = p.parse_args()
    if min(args.rounds, args.ms, args.warm_ms) < 1:
        p.error("positive timings and rounds required")
    if hasattr(os, "sched_setaffinity"):
        os.sched_setaffinity(0, {args.cpu})
    with tempfile.TemporaryDirectory() as d:
        search(args, Path(d))
