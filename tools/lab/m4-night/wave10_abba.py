"""Summarize four release projection logs or one native_metal_modes_abba log.

Only aggregate measurements leave the local logs. Reject partial runs and
strict mismatches before printing results.
"""
import argparse
import re
from pathlib import Path
from statistics import median


def require(condition, message):
    if not condition:
        raise ValueError(message)


def projection(logs):
    def timing(log, name, width, count):
        samples = re.findall(
            rf"{name}(?: N=65536)? M={width} gpu=([\d.]+) wall=([\d.]+)", log
        )
        require(len(samples) == count, f"wrong sample count for {name} M={width}")
        return " / ".join(f"{median(map(float, a)):.3f}" for a in zip(*samples))

    a1, b1, b2, a2 = logs
    for width in (1, 4, 8, 16):
        b = [timing(log, "Fq3p5", width, 5) for log in (b1, b2)]
        for name in ("Q4_K", "Q6_K"):
            cells = [timing(a1, name, width, 10), *b, timing(a2, name, width, 10)]
            print(f"| {width} | {name} |", " | ".join(cells), "|")


def modes(log):
    rows = re.findall(
        r"wave case=(\d+) arm=(\d+) prompt=\d+ generated=(\d+) "
        r"calls=\d+ peak=\d+ ms=([\d.]+) equal=(true|false)", log
    )
    order = [(i, a) for i in "01345" for a in "01233210"]
    require([r[:2] for r in rows] == order, "unexpected prompts or arms")
    require(all(int(r[2]) >= 64 and float(r[3]) > 0 for r in rows), "short decode")
    require(all(r[4] == "true" for r in rows if r[1] in "01"), "strict mismatch")
    require(len(re.findall(r"strict 320 tokens sha256=[a-f0-9]{64}", log)) == 1,
            "missing strict digest")
    for arm, label in enumerate(("plain", "strict", "fast", "turbo")):
        samples = [r for r in rows if int(r[1]) == arm]
        ms = [sum(float(r[3]) for r in samples[i::2]) for i in range(2)]
        matches = sum(r[4] == "true" for r in samples)
        print(label, *(f"{320000 / t:.3f}" for t in ms), f"{matches}/10 sequences")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs="+", type=Path)
    args = parser.parse_args()
    require(len(args.logs) in (1, 4), "expected one mode log or A1 B1 B2 A2")
    logs = [path.read_text() for path in args.logs]
    for log in logs:
        require("test result: ok. 1 passed" in log, "incomplete test")
        require("Fq3p5 draft CPU fallback" not in log, "draft fell back")
    if len(logs) == 4:
        projection(logs)
    else:
        modes(logs[0])


if __name__ == "__main__":
    main()
