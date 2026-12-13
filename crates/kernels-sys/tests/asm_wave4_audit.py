"""Summarize the innermost AArch64 dot loops in GNU objdump -dC output.

Count instructions, including the back edge. LDP and LD1 each count as
one load instruction regardless of width. This measures code shape only.
"""
import argparse
import re
from collections import Counter


def functions(path):
    name = None
    ops = {}
    with open(path) as stream:
        for line in stream:
            header = re.match(r"^[0-9a-f]+ <(.+)>:", line)
            if header:
                if name:
                    yield name, ops
                name, ops = header[1], {}
            inst = re.match(r"\s*([0-9a-f]+):\s+[0-9a-f]{8}\s+(\S+)\s*(.*)", line)
            if inst:
                ops[int(inst[1], 16)] = inst[2], inst[3]
    if name:
        yield name, ops


def loops(ops):
    edges = []
    for pc, (op, arg) in ops.items():
        if op.startswith(("b.", "cb", "tb")):
            target = re.search(r"([0-9a-f]+) <", arg)
            if target and int(target[1], 16) < pc:
                edges.append((int(target[1], 16), pc))
    covered = set()
    for start, end in sorted(edges, key=lambda e: e[1] - e[0]):
        if start not in ops or end in covered:
            continue
        body = [ops[i] for i in range(start, end + 4, 4) if i in ops]
        hist = Counter(op for op, _ in body)
        if not (hist["smmla"] or hist["sdot"] or hist["fmla"] or hist["fcvtl"] >= 4):
            continue
        if any(start <= pc <= end for pc in covered):
            continue
        covered.add(end)
        stack = sum(bool(re.search(r"\[sp[,\]]", arg)) for _, arg in body)
        yield start, len(body), sum(hist[k] for k in hist if k.startswith("ld")), stack, hist


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("disassembly", nargs="+")
    parser.add_argument("--check", action="store_true", help="require the Wave 4 dot loops and reject stack accesses")
    args = parser.parse_args()
    found = set()
    failed = []
    print("symbol offset instructions loads sp sdot smmla fmla")
    for path in args.disassembly:
        for name, code in functions(path):
            short = name.split("::")[-1].split("(")[0]
            for pc, count, loads, stack, hist in loops(code):
                if args.check:
                    # Ignore packing, bias corrections and row-scatter loops.
                    if short.startswith("oxe_vl_q") and ("_run" in short or "_1lane" in short):
                        if not (hist["smmla"] or hist["sdot"]) or not short.startswith(
                            ("oxe_vl_q4k_", "oxe_vl_q6k_", "oxe_vl_q80_")
                        ):
                            continue
                    elif short == "oxe_dot_q8_tile_hoist_smmla":
                        if hist["smmla"] != 32:
                            continue
                    elif short == "scores" or short.startswith("fg_gqa_"):
                        # Ignore the variable-head reference. The paired assembly
                        # loop widens both halves of one K vector per iteration.
                        if not hist["fcvtl2"] or hist["fmla"] < 8:
                            continue
                        fmt = "q8" if hist["scvtf"] else "f16"
                        found.add(f"{fmt} GQA {hist['fmla'] // 2}")
                    elif not short.startswith(("oxe_w4_", "oxe_w2_qk", "oxe_w2_pv", "void expand<")):
                        continue
                    if stack:
                        failed.append((short, hex(pc)))
                    found.add(short)
                    if short.startswith("oxe_vl_q") and "_1lane" in short:
                        found.add(short.split("_1lane")[0] + "_decode")
                print(short, hex(pc), count, loads, stack, hist["sdot"], hist["smmla"], hist["fmla"])
    if args.check:
        required = {"oxe_w4_iq4xs", "oxe_w4_decode8", "oxe_w4_weights", "oxe_w4_weights_split",
                    "oxe_w4_f16_1", "oxe_w4_f16_2", "oxe_w4_half2", "oxe_dot_q8_tile_hoist_smmla",
                    "oxe_w2_pv4", "oxe_w2_pv8", "oxe_vl_q4k_decode", "oxe_vl_q6k_decode",
                    "void expand<true>", "void expand<false>"}
        required.update(f"oxe_w2_qk{i}" for i in range(1, 5))
        required.update(f"f16 GQA {i}" for i in (4, 8, 12, 16))
        required.update(f"q8 GQA {i}" for i in (4, 8))
        for kind in ("q4k", "q6k", "q80"):
            for i in range(1, 9):
                if not any(s.startswith(f"oxe_vl_{kind}_run") and s.endswith(f"<{i}>") for s in found):
                    required.add(f"{kind} pair count {i}")
        if failed or required - found:
            raise SystemExit(f"stack references {failed}, missing loops {sorted(required - found)}")


if __name__ == "__main__":
    main()
