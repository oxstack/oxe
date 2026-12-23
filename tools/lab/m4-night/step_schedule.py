"""ABBA for strict Qwen4 Metal schedules. Run from the repository root."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import topk
import wave_m3


def timings(log, width):
    steps = []
    for line in log.read_text().splitlines():
        if not line.startswith("metal_step_time "):
            continue
        values = dict(item.split("=") for item in line.split()[1:])
        if int(values["rows"]) == width and int(values["live"]):
            steps.append({k: float(v) for k, v in values.items()})
    assert steps, f"No live M={width} steps"
    return dict(samples=len(steps), **{k: median(s[k] for s in steps) for k in steps[0]})


def run(args):
    extra = {0: (), 1: ("--spec-type", "none"), 4: ("--spec-draft-n-max", "3")}[args.width]
    names = ["prose"] if args.width else ["prose", "code", "edit", "warm", "sample"]

    def prepare(arm):
        return (case for case in topk.cases(arm) if case[0] in names)

    reference = None
    rates = {name: {"A": [], "B": []} for name in names}
    for i, arm in enumerate("ABBA" * args.blocks):
        label = f"m{args.width}-{arm}{i}"
        # Main has no host timing mode. Compare schedules in one instrumented
        # binary for fixed widths, and use the actual baseline for live ABBA.
        args.binary = args.trial if args.width or arm == "B" else args.base
        flags = {"OXE_METAL_STEP_PROFILE": "host"} if args.width else {}
        if arm == "B":
            flags.update(OXE_METAL_STEP_SCHEDULE=args.schedule, OXE_METAL_STEP_TILES=args.tiles)
        data = wave_m3.run(args, label, False, flags=flags, prepare=prepare,
                           measure_case=topk.measure, extra_args=extra)
        if args.width:
            data["step"] = timings(args.out / f"{label}-greedy.log", args.width)
            print(label, data["step"])
        (args.out / f"{label}.json").write_text(json.dumps(data))
        rows = data["rows"]
        assert [r["case"] for r in rows] == names and len(rows[0]["tokens"]) >= 128
        if reference is None:
            reference = rows
        for old, row in zip(reference, rows, strict=True):
            name = row["case"]
            assert row["cache_n"] == (row["n"] if name == "warm" else 0)
            assert name == "sample" or row["exactness_sha256"]
            for key in ("input_sha256", "tokens", "exactness_sha256"):
                assert old[key] == row[key], (label, name, key)
            rates[name][arm].append(row["predicted_per_second"])
    for name, arms in rates.items():
        a, b = arms["A"], arms["B"]
        change = mean(y / x - 1 for x, y in zip(a, b, strict=True))
        print(name, f"{mean(a):.2f} -> {mean(b):.2f} tok/s, paired {change:+.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "trial", "model", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--width", type=int, choices=(0, 1, 4), default=0)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--schedule", choices=("default", "fused", "single", "serial"), default="serial")
    parser.add_argument("--tiles", choices=("0", "auto", "1"), default="auto")
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)
