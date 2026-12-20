"""Compare two uninstrumented local flash servers in strict ABBA order."""
import argparse
import json
from pathlib import Path
from statistics import mean

import topk
import wave_m3


def run(args):
    reference = None
    rates = {}
    for i, arm in enumerate("ABBA" * args.blocks):
        args.binary = args.base if arm == "A" else args.trial
        label = f"{arm}{i // 2 + 1}"
        data = wave_m3.run(args, label, False, flags={}, prepare=topk.cases,
                           measure_case=topk.measure)
        (args.out / f"{label}.json").write_text(json.dumps(data))
        rows = data["rows"]
        receipts = []
        for row in rows:
            case = row["case"]
            if row["cache_n"] != (row["n"] if case == "warm" else 0):
                raise ValueError(f"{label} {case} unexpected cache reuse")
            if case != "sample" and not row["exactness_sha256"]:
                raise ValueError(f"{label} {case} missing score receipt")
            receipts.append((case, row["input_sha256"], row["tokens"], row["exactness_sha256"]))
            metric = "prompt" if case in ("4k", "16k") else "predicted"
            rates.setdefault(case, {"A": [], "B": []})[arm].append(row[metric + "_per_second"])
        if len(rows) != 7 or sum(len(row["tokens"]) for row in rows) != 848:
            raise ValueError(f"{label} incomplete fixture")
        if reference is None:
            reference = receipts
        elif receipts != reference:
            raise ValueError(f"{label} input, token or target score mismatch")
    for case, values in rates.items():
        a, b = values["A"], values["B"]
        ratios = [y / x - 1 for x, y in zip(a, b, strict=True)]
        print(case, f"{mean(a):.2f} -> {mean(b):.2f}", f"paired mean {mean(ratios):+.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "trial", "model", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--blocks", type=int, default=2)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)
