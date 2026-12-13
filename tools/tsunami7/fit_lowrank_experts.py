#!/usr/bin/env python3
"""Fit OXELR001 from GGUF shards or run a reproducible ARM64 quality board."""

import argparse
import hashlib
import json
import struct
import subprocess
import tempfile
from functools import cache
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SHAPES = [(512, 2048), (512, 2048), (2048, 512)]
NAMES = ("gate", "up", "down")


def gguf_source(paths):
    from gguf import GGUFReader, dequantize

    digest = hashlib.sha256()
    tensors = {}
    for path in paths:
        stat = path.stat()
        digest.update(struct.pack("<Q", stat.st_size))
        digest.update(stat.st_mtime_ns.to_bytes(16, "little"))
        for t in GGUFReader(path).tensors:
            if "_exps.weight" in t.name:
                if t.name in tensors:
                    raise ValueError(f"duplicate tensor {t.name}")
                tensors[t.name] = t

    def matrix(key, part):
        layer, expert = divmod(key, 256)
        t = tensors[f"blk.{layer}.ffn_{NAMES[part]}_exps.weight"]
        if tuple(t.shape[::-1]) != (256, *SHAPES[part]):
            raise ValueError(f"unexpected shape for {t.name}")
        return dequantize(t.data[expert], t.tensor_type).astype(np.float64)

    return digest.digest(), matrix


def synthetic(key, part):
    """Two experts sharing true rank-12 bases, plus a full-rank negative control."""
    m, n = SHAPES[part]
    rng = np.random.default_rng(123 + part)
    if key == 2:
        return rng.normal(size=(m, n)) / np.sqrt(n)
    u = rng.normal(size=(m, 12))
    v = rng.normal(size=(12, n))
    return (u * rng.uniform(0.5, 1.5, (key + 1, 12))[-1]) @ v / np.sqrt(12 * n)


def pack(a):
    scale = np.float32(np.max(np.abs(a)) / 127 or 1.0)
    if not 0 < scale <= 1:
        raise ValueError("unrepresentable factor scale")
    q = np.rint(a / scale).clip(-127, 127).astype(np.int8)
    panels = q.reshape(-1, 16, q.shape[1]).transpose(0, 2, 1)
    return struct.pack("<f", scale) + panels.tobytes(), q.astype(np.float64) * scale


def bases(matrix, keys, part, r):
    if len(keys) == 1:
        u, singular, vt = np.linalg.svd(matrix(keys[0], part), full_matrices=False)
        # Null-space vectors can dominate the INT8 scale despite contributing
        # no energy. Keep the fixed wire rank and zero these columns.
        keep = singular[:r] > singular[0] * 1e-12
        return u[:, :r] * keep, vt[:r] * keep[:, None]
    # Left/right SVD bases of horizontal/vertical concatenations. Streaming
    # Gram matrices avoid materializing a layer's entire dequantized tensor.
    m, n = SHAPES[part]
    left, right = np.zeros((m, m)), np.zeros((n, n))
    for key in keys:
        w = matrix(key, part)
        left += w @ w.T
        right += w.T @ w

    def leading(gram):
        values, vectors = np.linalg.eigh(gram)
        return vectors[:, -r:] * (values[-r:] > values[-1] * 1e-12)

    return leading(left), leading(right).T


def relative(a, b):
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30))


def forward(weights, x):
    gate, up, down = weights
    g = gate @ x
    return down @ ((g / (1 + np.exp(np.clip(-g, -700, 700)))) * (up @ x))


def fit(path, identity, matrix, groups, rank, probes):
    count = sum(map(len, groups))
    size = 84 + len(groups) * (7680 * rank + 24) + count * (28 + 3 * rank**2)
    if size + 10240 * 24 + 4096 >= 128 << 20:
        raise ValueError("bank exceeds 128 MiB, increase --group-size or reduce rank")
    header = bytearray(
        b"OXELR001" + identity + struct.pack("<III", rank, len(groups), count)
    )
    shared, cores = bytearray(), bytearray()
    errors = []
    for gid, keys in enumerate(groups):
        factors = []
        for part in range(3):
            u, vt = bases(matrix, keys, part, rank)
            v_bytes, vq = pack(vt)
            u_bytes, uq = pack(u)
            shared.extend(v_bytes)
            shared.extend(u_bytes)
            factors.append((u, vt, uq, vq))
        for key in keys:
            ref, approx = [], []
            for part, (u, vt, uq, vq) in enumerate(factors):
                w = matrix(key, part)
                raw, cq = pack(u.T @ w @ vt.T)
                cores.extend(raw)
                ref.append(w)
                approx.append(uq @ cq @ vq)
            residuals = [relative(a, b) for a, b in zip(ref, approx)]
            residuals.append(relative(forward(ref, probes), forward(approx, probes)))
            if not np.isfinite(residuals).all():
                raise ValueError(f"invalid residual for {key}")
            error = max(residuals)
            # Cap squared weighted relative residual at 1e-4 for fast.
            threshold = min(0.125, 0.01 / max(error, 1e-30))
            header.extend(struct.pack("<IIff", key, gid, error, threshold))
            errors.append(residuals)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        digest = hashlib.sha256()
        for block in (header, shared, cores):
            tmp.write(block)
            digest.update(block)
        tmp.write(digest.digest())
        assert tmp.tell() == size
    Path(tmp.name).replace(path)
    print(
        json.dumps(
            {
                "rank": rank,
                "experts": count,
                "file_bytes": size,
                "median_relative_errors": dict(
                    zip((*NAMES, "swiglu"), np.median(errors, axis=0))
                ),
                "max_error": float(np.max(errors)),
            }
        ),
        flush=True,
    )


@cache
def native_board():
    build = subprocess.check_output(
        [
            "cargo",
            "build",
            "--locked",
            "--profile",
            "test",
            "-p",
            "qwen4exp",
            "--example",
            "lowrank_board",
            "--message-format=json-render-diagnostics",
        ],
        cwd=ROOT,
        text=True,
    )
    for line in build.splitlines():
        event = json.loads(line)
        if event.get("executable") and event["target"]["name"] == "lowrank_board":
            return event["executable"]
    raise RuntimeError("missing lowrank_board artifact")


def board(path):
    output = subprocess.check_output([native_board(), str(path.resolve())], text=True)
    print(output.strip(), flush=True)
    return json.loads(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--shards", type=Path, nargs="+", help="GGUF files in split order"
    )
    parser.add_argument(
        "--selection", type=Path, help='JSON {"layer": [cold expert IDs]}'
    )
    parser.add_argument(
        "--probes", type=Path, help="FP32 .npy FFN inputs [samples,2048]"
    )
    parser.add_argument("--rank", type=int, choices=(16, 32), default=16)
    parser.add_argument("--group-size", type=int, default=170)
    parser.add_argument("--board", action="store_true", help="benchmark after fitting")
    parser.add_argument(
        "--self-test", action="store_true", help="synthetic native board, both ranks"
    )
    args = parser.parse_args()
    probes = (
        np.load(args.probes, allow_pickle=False)
        if args.probes
        else np.random.default_rng(7).normal(size=(32, 2048))
    )
    if probes.ndim != 2 or probes.shape[1] != 2048 or not 1 <= len(probes) <= 4096:
        parser.error("expected 1..4096 rows of 2048 values")
    if not np.isfinite(probes).all() or not np.any(probes):
        parser.error("invalid calibration activations")
    if args.self_test:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "synthetic.bin"
            for rank in (16, 32):
                fit(path, bytes(32), synthetic, [[0, 1], [2]], rank, probes.T)
                result = board(path)
                if result["certified"] != 2 or result["max_ulp"] != 0:
                    raise RuntimeError("expected two passing experts and one rejection")
        return
    if not args.shards or not args.selection or not 1 <= args.group_size <= 256:
        parser.error("supply --shards, --selection and a group size in 1..256")
    groups, seen = [], set()
    for layer, ids in json.loads(args.selection.read_text()).items():
        keys = []
        for e in ids:
            if not (0 <= int(layer) < 40 and type(e) is int and 0 <= e < 256):
                parser.error("invalid layer or expert ID")
            key = int(layer) * 256 + e
            if key in seen:
                parser.error("duplicate expert")
            seen.add(key)
            keys.append(key)
        groups.extend(
            keys[i : i + args.group_size] for i in range(0, len(keys), args.group_size)
        )
    if not groups:
        parser.error("empty selection")
    path = args.shards[0].with_suffix(".experts-lr.bin")
    identity, matrix = gguf_source(args.shards)
    fit(path, identity, matrix, groups, args.rank, probes.T)
    if args.board:
        board(path)


if __name__ == "__main__":
    main()
