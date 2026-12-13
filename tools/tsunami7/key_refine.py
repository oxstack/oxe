#!/usr/bin/env python3
"""Run strict B4 whole-prefix comparisons from the checkout on Snapdragon X.

    python3 -I tools/tsunami7/key_refine.py --bench
    python3 -I tools/tsunami7/key_refine.py --normal
    python3 -I tools/tsunami7/key_refine.py --replay /data/prefix.b4
    python3 -I tools/tsunami7/key_refine.py --matrix
    TMPDIR=/path/on/ssd python3 -I tools/tsunami7/key_refine.py --pager

Use the normal qwen4exp build environment, including the production ggml
archive on ARM64. For a configured Cargo cross runner add
--target aarch64-unknown-linux-gnu. Do not interpret emulator times as silicon.

--bench runs 16 synthetic, single-lane queries on 262144 complete pools.
--normal replays two correlated steps over RMS-normalized Gaussian rows
at 64K (16 lanes), 256K and 1M (one lane). This is a distribution proxy.
--replay accepts a private, little-endian B4QSA001 capture from one layer and
immutable prefix epoch. Header: eight ASCII magic bytes, then four u32 words
(pool count 1..262144, lanes 1..16, steps 1..256, k 1..512). Follow with
pk_l[pool][128] binary16 bits and queries[step][lane][4][128] in binary32.
On FML builds widen the already rounded qh. Exclude partial, private and
masked pools. Use a separate file after any prefix rewrite or fork change.
The replay retains both layouts for comparison only. Keep traces local.

pair arrays use [exhaustive, T5-C, progressive] order. Key bytes count shared
reads including seeds once. Directory bytes are the separate envelope
footprint. lines64 counts aligned logical payload lines, excluding hardware
prefetch, refills and scratch. No prompt or decode timing is inferred.
--pager writes up to 1 GiB of synthetic KV and checks gathered attention.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import struct
import subprocess
import sys
import tempfile


def normal_fixtures(args):
    rng = random.Random(7)

    def row():
        values = [rng.gauss(0, 1) for _ in range(128)]
        scale = math.sqrt(128 / sum(x * x for x in values))
        return [x * scale for x in values]

    with tempfile.TemporaryDirectory() as directory:
        args.replay = Path(directory) / "normalized.b4"
        for n, lanes in ((16384, 16), (65536, 1), (262144, 1)):
            with args.replay.open("wb") as f:
                f.write(struct.pack("<8s4I", b"B4QSA001", n, lanes, 2, 512))
                for _ in range(n):
                    f.write(struct.pack("<128e", *row()))
                heads = [row() for _ in range(lanes * 4)]
                for step in range(2):
                    for q in heads:
                        query = [x + step * .002 * y for x, y in zip(q, row())]
                        f.write(struct.pack("<128f", *query))
            run(args)


def run(args):
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ, OXE_QSA_PROGRESSIVE="1")
    env.pop("OXE_QSA_REPLAY", None)
    if args.replay:
        path = args.replay.resolve(strict=True)
        if not path.is_file() or not 24 <= path.stat().st_size <= 24 + (72 << 20):
            raise ValueError("invalid capture size")
        with path.open("rb") as source:
            print("capture sha256", hashlib.file_digest(source, "sha256").hexdigest())
        env["OXE_QSA_REPLAY"] = str(path)
    command = ["cargo", "test", "--locked", "-p", "qwen4exp"]
    if args.target:
        command += ["--target", args.target]
    if args.pager:
        command += ["--lib", "page_release::tests::filled_context_overlap"]
    else:
        command += ["--test", "qsa_precision", "long_matrix" if args.matrix else "replay"]
    command += ["--", "--ignored", "--nocapture", "--test-threads=1"]
    pairs, rows, pages = [], [], []
    with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, text=True) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            for marker, dest in (("B4 {", rows), ("pair {", pairs), ("T5-C {", pages)):
                if marker in line:
                    dest.append(json.loads("{" + line.split(marker, 1)[1]))
        if process.wait():
            sys.exit(process.returncode)
    if args.pager:
        if len(pages) != 6 or any(p["logit_ulp"] or p["attention_ulp"] for p in pages):
            sys.exit("incomplete pager comparison")
        return
    if args.matrix:
        if len(rows) != 3 * 2 * 17:
            sys.exit("incomplete traffic matrix")
        return
    if not pairs or len(pairs) != len(rows):
        sys.exit("incomplete replay")
    times = [sum(p["ns"][i] for p in pairs) for i in range(3)]
    high = sum(r["probed"] for r in rows)
    union = sum(r["survivors"] for r in rows) / high if high else None
    ratio = times[2] / times[1]
    print(json.dumps(dict(
        steps=len(pairs), ns=times, probed_union=union,
        split_over_t5_time=ratio,
        stop_index_trial=union is None or union >= .6 or ratio > .85,
        decode_gate="unmeasured; require >1.05x lower bound on filled 1M device runs",
    )))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--bench", action="store_true")
    mode.add_argument("--normal", action="store_true")
    mode.add_argument("--replay", type=Path)
    mode.add_argument("--matrix", action="store_true")
    mode.add_argument("--pager", action="store_true")
    parser.add_argument("--target")
    options = parser.parse_args()
    if options.normal:
        normal_fixtures(options)
    else:
        run(options)
