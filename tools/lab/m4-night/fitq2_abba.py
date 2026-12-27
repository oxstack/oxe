# SPDX-License-Identifier: MIT
"""Run from the checkout root with a release oxe-metal test executable."""
from pathlib import Path
import re
from statistics import median
import subprocess
import sys
import tempfile


def run(*args):
    return subprocess.check_output(args, stderr=subprocess.STDOUT, text=True)


def build(directory, include):
    subprocess.run([
        "clang++", "-std=c++17", "-O3", "-fobjc-arc", "-I", include,
        Path(__file__).with_suffix(".mm"), "-framework", "Metal",
        "-framework", "Foundation", "-o", directory,
    ], check=True)


def samples(log, control):
    data = {}
    pattern = r"Q4_K N=65536" if control else "Fq3p5"
    for width, gpu, wall in re.findall(pattern + r" M=(\d+) gpu=([\d.]+) wall=([\d.]+)", log):
        data.setdefault(int(width), []).append((float(gpu), float(wall)))
    widths = (1, 4, 8, 25)
    if control:
        if "1 passed" not in log or len(data.get(16, [])) != 10 or len(data.get(9, [])) != 10:
            raise ValueError("missing Q4_K 16+9 control")
        data[25] = [(a+c, b+d) for (a, b), (c, d) in zip(data[16], data[9])]
    for width in widths:
        if len(data.get(width, [])) != (10 if control else 5):
            raise ValueError(f"missing trials for M={width}")
        yield "/".join(f"{median(v):.3f}" for v in zip(*data[width]))


def main(control):
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        old = root / "old.metal"
        for src, dst in [("fitq/csrc/fitq.mm", root / "fitq.mm"), ("metal/src/fitq2.metal", old)]:
            dst.write_text(run("git", "show", "08c517e0:crates/" + src))
        build(root / "old", root)
        build(root / "new", "crates/fitq/csrc")
        commands = {
            "old": [root / "old", old],
            "new": [root / "new", "crates/metal/src/fitq2.metal"],
            "Q4_K": [control, "linear_bandwidth", "--ignored", "--nocapture"],
        }
        reference = None
        print("GPU/wall µs   M=1   M=4   M=8   M=25")
        for name in ("old", "new", "Q4_K", "new", "new", "Q4_K", "new", "old"):
            log = run(*commands[name])
            if name != "Q4_K":
                checksums = re.findall(r"checksum=(\d+)", log)
                if reference is None:
                    reference = checksums
                if len(checksums) != 20 or checksums != reference:
                    raise ValueError("different FITQ output checksums")
            print(name, *samples(log, name == "Q4_K"), flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
