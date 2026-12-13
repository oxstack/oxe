"""Count dynamic instructions in the actual tile callees, including wrappers."""
from pathlib import Path
import re
import subprocess
import sys

exe = Path(sys.argv[1])
ops = {}
ranges = []
group = None
for line in exe.with_suffix(".s").read_text().splitlines():
    if m := re.match(r"^([0-9a-f]+) <(.*)>:", line):
        name = m[2]
        if name in ("pf_tile8x4_pair", "pair_tile"):
            group = "pair"
        elif name == "score" or "dot_f16_" in name:
            group = "score"
        elif name == "pf_tile8x4_two":
            group = "two"
            entry = int(m[1], 16)
        else:
            group = None
        if group:
            ranges.append([int(m[1], 16), None])
    if group and (m := re.match(r"\s*([0-9a-f]+):\s+\w+\s+(.+)", line)):
        pc = int(m[1], 16)
        ops[pc] = group, m[2]
        ranges[-1][1] = pc

log = exe.with_suffix(".log")
filters = ",".join(f"{lo:#x}..{hi:#x}" for lo, hi in ranges)
subprocess.run([sys.argv[2], "-cpu", "max", "-one-insn-per-tb", "-d", "exec,nochain",
                "-dfilter", filters, "-D", log, exe, "1"], check=True, stdout=subprocess.DEVNULL)
traces = {"pair": [], "8x4": [], "16x2": [], "score": []}
calls = iter(("8x4", "16x2"))
for line in log.read_text().splitlines():
    if line.startswith("Trace"):
        pc = int(line.split("/")[1], 16)
        group, op = ops[pc]
        if pc == entry:
            current = next(calls)
        traces[current if group == "two" else group].append(op)

print("tile instructions SP-stores SP-loads SMMLA FMLA")
for name, expected in zip(traces, [(640, 80), (2048, 64), (2048, 64), (0, 512)]):
    executed = traces[name]
    totals = tuple(sum(op.startswith(m) for op in executed) for m in ("smmla", "fmla"))
    if totals != expected:
        raise RuntimeError(f"{name} trace has {totals}, expected {expected}")
    print(name, len(executed), *(sum("[sp" in op and op.startswith(m) for op in executed)
                                for m in ("st", "ld")), *totals)
