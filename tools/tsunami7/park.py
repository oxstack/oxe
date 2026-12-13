#!/usr/bin/env python3
"""B2 matched replay. With no arguments reproduce REPORT §2 and synthetic controls.

python3 -I tools/tsunami7/park.py --gdn CXX [QEMU_AARCH64]
python3 -I tools/tsunami7/park.py --sampler CXX [QEMU_AARCH64]
python3 -I tools/tsunami7/park.py --disk NEW.jsonl
    Linux only. Writes 8 temporary slots beside NEW.jsonl. The fixture
    measures blocking reads with synthetic routes, no target model or prefetch.
python3 -I tools/tsunami7/park.py --paired live.jsonl
    One matched prompt per line, randomized arm order. Add device, workload
    and cache ("cold16" or "warm") to each record. Supply 30..4096 independent
    pairs per file. Use equal output budgets. A single file cannot qualify
    both gates. Exclude synthetic records.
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
    events = walls.copy()
    # Only count a whole observed wait as avoided when the paired parked
    # window made no demand at all. Common reads can have different timings.
    skipped = walls.copy()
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
            events[name] += len(row[name]["queue"])
            if not row["park"]["queue"]:
                skipped[name] += stall
            times.append(wall)
        oracle += min(times)
        count += 1
    if not count:
        raise ValueError("empty trace")
    best = min(walls["full"], walls["drop"])
    return dict(windows=count, wall_ns=walls, exposed_ns=waits,
                queue_events=events, avoided_whole_window_ns=skipped,
                saved_vs_drop_ns=waits["drop"] - waits["park"],
                saved_vs_full_ns=waits["full"] - waits["park"],
                ratio=best / walls["park"], clairvoyant=best / oracle,
                stop=100 * best < 115 * oracle)


def records(stream):
    while line := stream.readline(1_048_577):
        if len(line) > 1_048_576:
            raise ValueError("oversize record")
        yield json.loads(line)


def paired(stream):
    """One independently paired prompt per line, one device and workload.

    Bootstrap complete triplets. Re-select the best aggregate control on
    every draw. Bound retained samples independently of the trace size.
    """
    import random
    dataset = []
    signature = None

    def checked_rows():
        nonlocal signature
        for row in records(stream):
            if len(dataset) == 4096 or "fixture" in row:
                raise ValueError("expected at most 4096 live prompt triplets")
            key = tuple(row[field] for field in ("device", "workload", "cache"))
            if not all(key) or key[2] not in ("cold16", "warm"):
                raise ValueError("expected device, workload and cold16 or warm")
            if signature is not None and key != signature:
                raise ValueError("mixed device/workload/cache")
            signature = key
            dataset.append(tuple(number(row[name]["wall_ns"]) for name in ARMS))
            yield row

    report = replay(checked_rows())
    n = len(dataset)
    if n < 30:
        raise ValueError("need at least 30 independent paired prompts")
    rng = random.Random(7)
    ratios = []
    for _ in range(2000):
        full, drop, park = map(sum, zip(*rng.choices(dataset, k=n)))
        ratios.append(min(full, drop) / park)
    lower = sorted(ratios)[99]  # nearest-rank one-sided 95% lower bound
    p50, p95 = {}, {}
    for arm, times in zip(ARMS, zip(*dataset)):
        ordered = sorted(times)
        p50[arm] = ordered[(n - 1) // 2]
        p95[arm] = ordered[(95 * n - 1) // 100]
    best_p95 = min(p95["full"], p95["drop"])
    gate = lower <= 1.08 if signature[2] == "cold16" else 100*p95["park"] > 103*best_p95
    report.update(device=signature[0], workload=signature[1], cache=signature[2],
                  lower95=lower, p50_ns=p50, p95_ns=p95,
                  stop_ceiling=report["stop"], stop_live=gate, stop=report["stop"] or gate)
    return report


def check_gates():
    import io

    def check(cache, full, drop, park):
        row = dict(v=1, device="unit-test", workload="gate tests", cache=cache)
        for name, wall in zip(ARMS, (full, drop, park)):
            row[name] = dict(history="h", residency="r", outputs="o", queue=[], wall_ns=wall)
        return paired(io.BytesIO((json.dumps(row) + "\n").encode() * 30))

    assert not check("cold16", 115, 120, 100)["stop"]
    assert check("cold16", 114, 120, 100)["stop_ceiling"]
    assert check("cold16", 109, 108, 100)["stop_live"]
    assert not check("warm", 100, 101, 103)["stop_live"]
    assert check("warm", 100, 101, 104)["stop_live"]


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
    row = {"v": 1, "fixture": "B2-ledger-v1"}
    for name in ARMS:
        deferred = name == "park" or (name == "drop" and drop)
        wait = 884736 * misses if match or not deferred else 0
        # Illustrative d=32, routed bytes @90 GB/s, head on each pass.
        units = 1984 + match * (384 + 1536 * (name == "drop")) if deferred else 2240
        core = (units * 1769472 + (1 + (match and deferred)) * 417177600) // 90
        row[name] = dict(history="h", residency="r", outputs="o",
                         wall_ns=core + wait, queue=[[0, core, core + wait]] if wait else [])
    return row


def disk_test(output):
    """Measure direct reads on a synthetic fixture. Never a board qualification."""
    import os
    import random
    root = Path(__file__).resolve().parents[2]
    rng = random.Random(7)
    cases = list(adaptive_controls())
    plan = []
    for misses, survival, kept in cases:
        for trial in range(30):
            for arm in rng.sample(range(3), 3):
                plan.append((trial, misses, kept, arm))
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        exe = Path(tmp) / "b2"
        slots = Path(tmp) / "slots"
        with slots.open("wb") as f:
            for _ in range(8):
                f.write(os.urandom(1769472))
            f.flush()
            os.fsync(f.fileno())
        subprocess.run(["g++", "-std=c++17", "-O3", "-ffp-contract=off", "-DB2_IO",
                        root / "crates/qwen4exp/tests/verify_suspend.cpp", "-o", exe], check=True)
        data = "".join("%d %d %d %d\n" % p for p in plan)
        times = subprocess.check_output([exe, slots], input=data, text=True).splitlines()
    groups = {}
    for (trial, misses, kept, arm), line in zip(plan, times, strict=True):
        wall, *intervals = map(int, line.split())
        row = groups.setdefault((misses, trial), dict(v=1, fixture="B2-direct-v1",
                                                       misses=misses, kept=kept))
        queue = [[a, a, b] for a, b in zip(intervals[::2], intervals[1::2], strict=True)]
        # disk_test asserts each arm's complete state against scalar decode.
        row[ARMS[arm]] = dict(history=f"seed7283-pos{11+trial}", residency=f"cold24+{misses}",
                              outputs=f"scalar-{trial}-{16 if trial % 2 else 8}",
                              wall_ns=wall, queue=queue)
    with output.open("x") as stream:
        for row in groups.values():
            print(json.dumps(row), file=stream)
    for misses, survival, kept in cases:
        result = replay(groups[misses, i] for i in range(30))
        expected = 15 * misses
        assert result["queue_events"] == dict(full=2 * expected,
                                             drop=expected if kept == 8 else 2 * expected,
                                             park=expected)
        print("synthetic O_DIRECT, 50% resume", misses, survival, kept, result)


def test_sampler(cxx, qemu=None):
    """Run the transaction against the checkout's explicit-seed sampler."""
    root = Path(__file__).resolve().parents[2] / "crates"
    sampling = (root / "server/src/sampling.rs").read_text()
    tree = (root / "model/src/spec_tree.rs").read_text()
    start = tree.index("pub fn leviathan(")
    end = tree.index("\n}", start) + 2
    # Compile in the sampler module so the fixture can snapshot both private
    # RNG and penalty counts without changing server visibility. No pointers
    # cross the test ABI. Token IDs are bounded by the five-logit fixture.
    shim = """
#[repr(C)]
pub struct Cursor {
    rng: u64,
    token: i32,
    counts: [u32; 5],
}

#[no_mangle]
pub extern "C" fn b2_draw(mut c: Cursor, row: Logits, sampled: bool, proposal: i32) -> Cursor {
    let mut s = Sampler::new(SamplingParams {
        temperature: if sampled { 0.8 } else { 0.0 },
        seed: 7283,
        top_k: 4,
        presence_penalty: 0.2,
        frequency_penalty: 0.03,
        logit_bias: vec![(3, 0.05)],
        ..Default::default()
    });
    s.rng = c.rng;
    for (id, n) in c.counts.iter().enumerate() {
        if *n > 0 { s.counts.insert(id as u32, *n); }
    }
    let token = if proposal == -2 {
        let t = s.sample(&row.values);
        s.accept(t);
        t
    } else {
        s.tree_draw(&row.values, u32::try_from(proposal).ok())
    };
    c.token = token as i32;
    c.rng = s.rng;
    for (id, n) in s.counts { c.counts[id as usize] = n; }
    c
}

#[repr(C)]
pub struct Logits { values: [f32; 5] }
"""
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        lib = directory / "libsampler.a"
        exe = directory / "b2"
        arch = ["--target=aarch64-unknown-linux-gnu", "-Ctarget-feature=+i8mm,+dotprod"] if qemu else []
        subprocess.run(["rustc", "--edition=2021", "--crate-type=staticlib",
                        "-Cpanic=abort", "-O", *arch, "-", "-o", lib],
                       input=sampling + "\nmod model { pub mod spec_tree {\n"
                       + tree[start:end] + "\n} }\n" + shim, text=True, check=True)
        flags = ["-static", "-march=armv8.6-a+i8mm+dotprod"] if qemu else ["-march=native"]
        subprocess.run([cxx, "-std=c++17", "-O3", "-ffp-contract=off", *flags,
                        "-DB2_SAMPLER", root / "qwen4exp/tests/verify_suspend.cpp",
                        lib, "-lpthread", "-ldl", "-o", exe], check=True)
        runner = [qemu, "-cpu", "max"] if qemu else []
        subprocess.run([*runner, exe], check=True)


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
                                    "static void check_round(")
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
    elif len(sys.argv) in (3, 4) and sys.argv[1] == "--sampler":
        test_sampler(*sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "--disk":
        disk_test(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == "--paired":
        with open(sys.argv[2], "rb") as stream:
            print(json.dumps(paired(stream)))
    elif len(sys.argv) == 2:
        with open(sys.argv[1], "rb") as stream:
            print(json.dumps(replay(records(stream))))
    elif len(sys.argv) == 1:
        check_gates()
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
