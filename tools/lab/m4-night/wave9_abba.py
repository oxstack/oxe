"""Check Wave 9 release test logs in plain, A1, B1, B2, A2 order.

Only aggregate metrics are emitted. Model paths and decoded text stay local.
"""
import argparse
import re
from pathlib import Path


def require(ok, message):
    if not ok:
        raise ValueError(message)


def measure(log, arm, digest, fq):
    require("test result: ok. 1 passed" in log, "incomplete test")
    hashes = re.findall(r"strict 320(?: tokens|/320) sha256=([0-9a-f]{64})", log)
    require(len(hashes) == 1, "expected one strict digest")
    require(digest is None or hashes[0] == digest, "target tokens changed")
    rows = re.findall(
        r"wave case=(\d+) arm=(\d+) prompt=(\d+) generated=(\d+) "
        r"calls=(\d+) peak=(\d+) ms=([\d.]+)", log
    )
    require([r[0] for r in rows] == list("01345"), "wrong prompt order")
    require(all(int(r[1]) == arm and int(r[3]) >= 64 for r in rows), "wrong arm")
    if arm:
        require(any(int(r[5]) for r in rows), "no accepted draft tokens")
    require(log.count("Fq3p5 draft attention output bound") == (5 if fq else 0),
            "unexpected draft binding count")
    ms = sum(float(r[6]) for r in rows)
    return hashes[0], tuple(r[2] for r in rows), ms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", nargs=5, type=Path)
    args = parser.parse_args()
    digest = prompts = None
    for label, path in zip(["plain", "A1", "B1", "B2", "A2"], args.logs):
        digest, shape, ms = measure(path.read_text(), int(label != "plain"),
                                    digest, label.startswith("B"))
        require(prompts is None or shape == prompts, "prompt lengths changed")
        prompts = shape
        print(f"{label} {ms:.2f} ms {320000/ms:.2f} tok/s")
    print(f"320/320 target IDs match plain, sha256={digest}")


if __name__ == "__main__":
    main()
