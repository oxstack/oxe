"""Run strict ABBA blocks with two local release servers and a local Qwen4 GGUF."""
import argparse
import json
from pathlib import Path
from statistics import mean

import topk
import wave_m3


def short_cases(arm):
    for case in topk.cases(arm):
        if case[0] in ("4k", "prose", "code", "edit", "warm"):
            yield case


def run(args):
    prepare = short_cases if args.moe_tiles else topk.cases
    expected = (5, 736) if args.moe_tiles else (7, 848)
    flag = "OXE_METAL_MOE_TILES" if args.moe_tiles else "OXE_METAL_ROUTED"
    reference = None
    rates = {}
    for i, arm in enumerate("ABBA" * args.blocks):
        args.binary = args.base if arm == "A" else args.trial
        label = f"{arm}{i // 2 + 1}"
        flags = {flag: "1"} if arm == "B" and not args.defaults else {}
        data = wave_m3.run(args, label, False, flags=flags, prepare=prepare,
                           measure_case=topk.measure)
        (args.out / f"{label}.json").write_text(json.dumps(data))
        rows = data["rows"]
        if reference is None:
            reference = rows
        assert (len(rows), sum(len(row["tokens"]) for row in rows)) == expected
        for before, row in zip(reference, rows, strict=True):
            case = row["case"]
            assert row["cache_n"] == (row["n"] if case == "warm" else 0)
            assert case == "sample" or row["exactness_sha256"]
            for key in ("case", "input_sha256", "tokens", "exactness_sha256"):
                assert row[key] == before[key], (label, case, key)
            metric = "prompt" if case in ("4k", "16k") else "predicted"
            rates.setdefault(case, {"A": [], "B": []})[arm].append(row[metric + "_per_second"])
    for case, values in rates.items():
        a, b = values["A"], values["B"]
        ratios = [y / x - 1 for x, y in zip(a, b, strict=True)]
        print(case, f"{mean(a):.2f} -> {mean(b):.2f}", f"paired mean {mean(ratios):+.2%}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("base", "trial", "model", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--blocks", type=int, default=2)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--moe-tiles", action="store_true",
                       help="Compare the short MoE experiment on 4K, prose, code, cold and warm edits")
    modes.add_argument("--defaults", action="store_true",
                       help="Compare both binaries at defaults without enabling OXE_METAL_ROUTED on B")
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("--blocks must be positive")
    args.out.mkdir(parents=True, exist_ok=True)
    run(args)
