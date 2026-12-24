"""Validate and summarize four isolated native_metal_modes_abba logs in ABBA order."""
import argparse
import math
import re
from pathlib import Path


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def parse(log):
    require("test result: ok. 1 passed" in log, "incomplete test")
    hashes = re.findall(r"strict 320 tokens sha256=([0-9a-f]{64})", log)
    require(len(hashes) == 1, "missing or duplicate strict digest")
    samples = re.findall(
        r"wave case=(\d+) arm=(\d+) prompt=(\d+) generated=(\d+) calls=\d+ "
        r"peak=\d+ ms=([\d.]+) equal=(true|false)", log
    )
    expected = [(c, a) for c in "01345" for a in "01233210"]
    require([(s[0], s[1]) for s in samples] == expected, "wrong prompt or mode order")
    metrics = {}
    prompts = []
    for case, arm, length, generated, ms, equal in samples:
        require(int(generated) >= 64, "short generation")
        require(equal == "true" or arm in "23", "strict mismatch")
        require(math.isfinite(float(ms)) and float(ms) > 0, "invalid decode time")
        prompts.append(int(length))
    for arm, label in enumerate(("plain", "strict", "fast", "turbo")):
        rows = [s for s in samples if s[1] == str(arm)]
        metrics[label + " tok/s"] = 640000 / sum(float(s[4]) for s in rows)
        copy = [s for s in rows if s[0] == "4"]
        metrics[label + " copy tok/s"] = 128000 / sum(float(s[4]) for s in copy)
        if arm:
            metrics[label + " matching sequences"] = sum(s[5] == "true" for s in rows)
    for label, pattern in [
        ("4K prefill", r"prefill case=4 rows=4096 ms=([\d.]+)"),
        ("cold edit", rf"cold edit rows={prompts[16]} ms=([\d.]+)"),
        ("warm edit", rf"prefill case=3 rows={prompts[16]-512} ms=([\d.]+)"),
    ]:
        values = re.findall(pattern, log)
        require(len(values) == 1 and float(values[0]) > 0, "missing " + label)
        metrics[label + " ms"] = float(values[0])
    return (hashes[0], prompts), metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs=4)
    args = parser.parse_args()
    arms = [parse(path.read_text()) for path in args.logs]
    require(all(a[0] == arms[0][0] for a in arms), "strict digest or prompt lengths differ")
    print(f"Strict 320-token SHA-256 `{arms[0][0][0]}`\n")
    print("| Measure | A1 | B1 | B2 | A2 |")
    print("|---|---:|---:|---:|---:|")
    for key in arms[0][1]:
        values = [a[1][key] for a in arms]
        print(f"| {key} |", " | ".join(
            f"{v}/10" if isinstance(v, int) else f"{v:.3f}" for v in values
        ), "|")


if __name__ == "__main__":
    main()
