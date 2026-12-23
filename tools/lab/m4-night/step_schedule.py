"""ABBA for strict Qwen4 Metal schedules. Run from the repository root."""
import argparse
import json
from pathlib import Path
from statistics import mean, median

import live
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
    names = {0: ["prose", "code", "edit", "warm", "sample"],
             1: ["prose", "code", "edit", "warm", "json"], 4: ["prose"]}[args.width]
    if args.digest:
        names = ["prose"]

    def prepare(arm):
        for name, ids, limit, cache in topk.cases(arm):
            if name in names:
                yield name, ids, args.digest_tokens if args.digest else limit, cache
        if "json" in names:
            prompt = "Return only a JSON array of 20 objects with integer id, color and boolean active."
            body = dict(messages=[dict(role="user", content=prompt)], return_tokens=True,
                        chat_template_kwargs=dict(enable_thinking=False))
            yield "json", live.post("/apply-template", body, "prep")["tokens"], 128, False

    reference = None
    digests = None
    rates = {name: {"A": [], "B": []} for name in names}
    for i, arm in enumerate("AB" if args.digest else "ABBA" * args.blocks):
        label = f"m{args.width}-{arm}{i}"
        args.binary = args.trial if arm == "B" else args.base
        flags = {"OXE_METAL_STEP_PROFILE": "host"} if args.width else {}
        if args.digest:
            flags["OXE_METAL_STEP_PROFILE"] = "digest"
        if arm == "B" or args.base_schedule:
            schedule = args.schedule if arm == "B" else args.base_schedule
            flags.update(OXE_METAL_STEP_SCHEDULE=schedule, OXE_METAL_STEP_TILES=args.tiles)
        data = wave_m3.run(args, label, False, flags=flags, prepare=prepare,
                           measure_case=topk.measure, extra_args=extra)
        if args.width:
            data["step"] = timings(args.out / f"{label}-greedy.log", args.width)
            print(label, data["step"])
            if arm == "B" and args.schedule == "hybrid-vec4":
                assert data["step"].get("panels", 0) > 0, "No eligible Q4_K dense panels"
            if args.digest:
                log = (args.out / f"{label}-greedy.log").read_text()
                observed = [line for line in log.splitlines()
                            if line.startswith("metal_step_digest ")]
                assert len(observed) == sum(line.startswith("metal_step_time ") for line in log.splitlines())
                assert any(line.startswith(f"metal_step_digest rows={args.width} ") for line in observed)
                if digests is None:
                    digests = observed
                assert observed == digests, (label, "logit mismatch or different step schedule")
                print(label, len(observed), "full logit hashes")
        (args.out / f"{label}.json").write_text(json.dumps(data))
        rows = data["rows"]
        assert [r["case"] for r in rows] == names and len(rows[0]["tokens"]) >= (args.digest_tokens if args.digest else 128)
        if reference is None:
            reference = rows
        for old, row in zip(reference, rows, strict=True):
            name = row["case"]
            assert row["cache_n"] == (row["n"] if name == "warm" else 0)
            assert name == "sample" or row["exactness_sha256"]
            for key in ("input_sha256", "tokens", "exactness_sha256"):
                assert old[key] == row[key], (label, name, key)
            rates[name][arm].append(row["predicted_per_second"])
    if args.digest:
        return
    for name, arms in rates.items():
        a, b = arms["A"], arms["B"]
        change = mean(y / x - 1 for x, y in zip(a, b, strict=True))
        print(name, f"{mean(a):.2f} -> {mean(b):.2f} tok/s, paired {change:+.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "trial", "model", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--width", type=int, choices=(0, 1, 4), default=0)
    parser.add_argument("--digest", action="store_true", help="compare full-head logits using instrumented binaries")
    parser.add_argument("--digest-tokens", type=int, choices=(32, 64, 128), default=128)
    parser.add_argument("--blocks", type=int, default=1)
    parser.add_argument("--schedule", choices=("default", "fused", "single", "serial", "hybrid", "hybrid-vec4"), default="serial")
    parser.add_argument("--base-schedule", choices=("hybrid",), help="isolate the additional panel cost")
    parser.add_argument("--tiles", choices=("0", "auto", "1"), default="auto")
    args = parser.parse_args()
    if args.digest and not args.width:
        parser.error("--digest requires a fixed width")
    if args.schedule == "hybrid-vec4" and not args.width:
        parser.error("panel verification requires a fixed width")
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)
