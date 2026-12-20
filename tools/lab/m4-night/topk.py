"""Compare local release binaries using the seven M4 fixtures. No model fetch."""
import argparse
import json
from pathlib import Path

import live
import wave_m3


def cases(_arm):
    for name, (ids, limit) in live.prepare().items():
        yield name, ids, limit, name in ("edit", "warm")


def measure(name, ids, limit, cache, _sampled):
    return wave_m3.measure(name, ids, limit, cache, name == "sample")


def run(args, arm):
    args.binary = getattr(args, arm)
    flags = {} if arm == "base" else {"OXE_METAL_TOPK": "1"}
    result = wave_m3.run(args, arm, False, flags=flags, prepare=cases, measure_case=measure)
    (args.out / f"{arm}.json").write_text(json.dumps(result))
    if arm == "trial":
        log = (args.out / "trial-greedy.log").read_text()
        assert "Qwen4 Metal sampled top-k" in log, "GPU filter did not run"
    return result["rows"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "trial", "model", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    before = run(args, "base")
    after = run(args, "trial")
    count = 0
    for a, b in zip(before, after, strict=True):
        for key in ("case", "input_sha256", "cache_n", "tokens"):
            assert a[key] == b[key], (a["case"], key)
        count += len(a["tokens"])
        metric = "prompt_per_second" if a["case"] in ("4k", "16k") else "predicted_per_second"
        print(a["case"], a[metric], b[metric], f'{b[metric] / a[metric] - 1:+.2%}')
    assert count == 848
    print(f"{count} identical IDs")
