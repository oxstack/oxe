#!/usr/bin/env python3
"""B2 matched replay. With no arguments reproduce REPORT §2 and synthetic controls.

python3 -I tools/tsunami7/park.py --gdn CXX [QEMU_AARCH64]
python3 -I tools/tsunami7/park.py matched.jsonl
One v1 object per equal-output window, including replay/next rounds, second
head, probes and deferred-GDN costs in wall_ns. Each arm supplies the same
history, residency (initial quota + snapshot digest), and outputs (ID digest).
Join on history with extent_oracle records. Queue rows are [submitted_ns,
wait_start_ns, ready_observed_ns] relative to window start. For T2B wait
events use ns-c, ns for the last two, or ready twice if fully overlapped.
Include only exposed critical-path waits. Do not sum concurrent workers.
The oracle may choose any measured arm per window for free. Passing this
ceiling still requires paired live testing. Keep cold and warm files separate.
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ARMS = ("full", "drop", "park")


def number(x):
    if type(x) is not int or not 0 <= x < 2**63:
        raise ValueError("invalid timestamp")
    return x


def measure(arm):
    wall = number(arm["wall_ns"])
    if not wall:
        raise ValueError("empty window")
    intervals = []
    for submit, start, end in arm["queue"]:
        if not number(submit) <= number(start) <= number(end) <= wall:
            raise ValueError("queue timestamps outside window")
        intervals.append((start, end))
    cursor = stall = 0
    for start, end in sorted(intervals):
        stall += max(0, end - max(cursor, start))
        cursor = max(cursor, end)
    return wall, stall


def replay(records):
    walls = dict.fromkeys(ARMS, 0)
    waits = walls.copy()
    oracle = count = 0
    for row in records:
        if row["v"] != 1:
            raise ValueError("unknown trace version")
        for key in ("history", "residency", "outputs"):
            values = [row[name][key] for name in ARMS]
            if not all(values) or len(set(values)) != 1:
                raise ValueError("unmatched " + key)
        times = []
        for name in ARMS:
            wall, stall = measure(row[name])
            walls[name] += wall
            waits[name] += stall
            times.append(wall)
        oracle += min(times)
        count += 1
    if not count:
        raise ValueError("empty trace")
    best = min(walls["full"], walls["drop"])
    return dict(windows=count, wall_ns=walls, exposed_ns=waits,
                saved_vs_drop_ns=waits["drop"] - waits["park"],
                saved_vs_full_ns=waits["full"] - waits["park"],
                ratio=best / walls["park"], clairvoyant=best / oracle,
                stop=100 * best < 115 * oracle)


def records(stream):
    while line := stream.readline(1_048_577):
        if len(line) > 1_048_576:
            raise ValueError("oversize record")
        yield json.loads(line)


def adaptive_controls():
    """Compile the checkout's actual drop decision for the synthetic routes."""
    source = (Path(__file__).resolve().parents[2] /
              "crates/qwen4exp/src/qwen4_experts.rs").read_text()
    start = source.index("pub(crate) fn decide_mid_verify_active_lanes(")
    end = source.index("\n}", start) + 2
    harness = """
fn main() {
    // Lead ids 0..24, suffix ids 8..56. Only the first suffix
    // lane introduces the cold set (24..24+misses).
    for (misses, survival) in [(2, 0.4), (1, 0.4), (8, 0.8)] {
        let kept = decide_mid_verify_active_lanes(
            16, false, &[survival; 16],
            |lane| {
                let base = match lane {
                    0..=7 => (lane % 3) * 8,
                    8..=11 => (lane - 5) * 8,
                    _ => 8 + (lane % 2) * 8,
                };
                std::array::from_fn(|i| base + i)
            },
            |e| !(24..24+misses).contains(&e),
        );
        println!("{} {} {}", misses, survival, kept);
    }
}
"""
    with tempfile.TemporaryDirectory() as directory:
        binary = Path(directory) / "control"
        subprocess.run(["rustc", "--edition=2021", "-", "-o", binary],
                       input="const TOP_K: usize=8; const EXPERTS: usize=256;\n"
                       + source[start:end] + harness, text=True, check=True)
        for line in subprocess.check_output([binary], text=True).splitlines():
            misses, survival, kept = line.split()
            if int(kept) not in (8, 16):
                raise ValueError("adaptive decision outside pilot shape")
            yield int(misses), float(survival), int(kept)


def fixture(misses, kept, match):
    # One cold lane at 8, all other experts resident. The cold branch of
    # decide_mid_verify_active_lanes drops on >=2 NEW misses and s < .55.
    # Same tail is mandatory after a match. Charge the read once on replay.
    drop = kept == 8
    row = {"v": 1}
    for name in ARMS:
        deferred = name == "park" or (name == "drop" and drop)
        wait = 884736 * misses if match or not deferred else 0
        # Illustrative d=32, routed bytes @90 GB/s, head on each pass.
        units = 1984 + match * (384 + 1536 * (name == "drop")) if deferred else 2240
        core = (units * 1769472 + (1 + (match and deferred)) * 417177600) // 90
        row[name] = dict(history="h", residency="r", outputs="o",
                         wall_ns=core + wait, queue=[[0, core, core + wait]])
    return row


def test_gdn(cxx, qemu=None):
    """Reuse T5 production kernel extraction and native NEON adapter."""
    import runpy
    helper = runpy.run_path(str(Path(__file__).resolve().parents[1] /
                                "tsunami4/replay_traffic.py"))
    root = helper["ROOT"]
    pending = (root / "tests/pending_gdn.cpp").read_text()
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        helper["fixture"](directory, False)
        adapter = helper["section"](pending, "// Exercise the production slabs",
                                    '#include "kernels.inc"')
        (directory / "adapter.inc").write_text(adapter)
        exe = directory / "b2"
        flags = ["-static", "-march=armv8.6-a+i8mm+dotprod"] if qemu else ["-march=native"]
        subprocess.run([cxx, "-std=c++17", "-O3", "-ffp-contract=off", *flags,
                        "-DB2_GDN", "-DFULL=0", "-I", tmp, "-I", root / "csrc",
                        root / "tests/verify_suspend.cpp", "-o", exe], check=True)
        runner = [qemu, "-cpu", "max"] if qemu else []
        subprocess.run([*runner, exe], check=True)


if __name__ == "__main__":
    if len(sys.argv) in (3, 4) and sys.argv[1] == "--gdn":
        test_gdn(*sys.argv[2:])
    elif len(sys.argv) == 2:
        with open(sys.argv[1], "rb") as stream:
            print(json.dumps(replay(records(stream))))
    elif len(sys.argv) == 1:
        assert measure(dict(wall_ns=20, queue=[[1, 4, 10], [2, 6, 12], [0, 19, 19]])) == (20, 8)
        for d in (8, 32):
            for p in (.1, .5):
                park = d * 56 + (40 - d) * (24 + p * 48)
                print("illustrative routed ratio", d, p, min(2240, park + p*d*48)/park)
        for misses, survival, kept in adaptive_controls():
            result = replay(fixture(misses, kept, i % 2) for i in range(10))
            print("synthetic 50% resume", misses, survival, kept, result)
    else:
        sys.exit(__doc__)
