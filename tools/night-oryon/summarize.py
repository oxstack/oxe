"""Summarize one or more repetitions of the same lab CSV."""
import csv
import json
from statistics import median
import sys

runs = []
for name in sys.argv[1:]:
    with open(name, newline="") as f:
        rows = list(csv.DictReader(f))
    run = {}
    for case, variant in sorted({(r["case"], r["variant"]) for r in rows}):
        group = [r for r in rows if r["case"] == case and r["variant"] == variant]
        if sorted(int(r["trial"]) for r in group) != list(range(15)):
            raise ValueError(f"incomplete case {case}/{variant}")
        cycles = median(int(r["cycles"]) / int(r["blocks"]) for r in group)
        gbps = median(int(r["blocks"]) * int(r["bytes_per_block"]) / int(r["ns"]) for r in group)
        run[case, variant] = (cycles, gbps)
    if not run or (runs and run.keys() != runs[0].keys()):
        raise ValueError(f"missing or incompatible cases in {name}")
    runs.append(run)

result = {}
for case, variant in runs[0]:
    samples = [run[case, variant] for run in runs]
    result.setdefault(case, []).append([round(median(col), 4) for col in zip(*samples)])
print(json.dumps(result))
