"""Build an experimental FQSV2562+ proposal head from immutable verified shards.

Use fitq-qwen4 --export-hidden on separate training and evaluation prompts.
Allow 6 GiB of free RAM. The input to the linear fit is dequantized A8 in
rotated coordinates. The output is in vocabulary order. The optional audit
measures whole rotation blocks against the exported linear operator.
Use --selection-hidden with a third independent prompt to compare 8, 12
and 16 outlier modes. The tie breaker prefers the smaller sidecar.
"""
import argparse
import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np

D, N = 2048, 248320


def hadamard(x):
    for i in range(7):
        p = x.reshape(-1, 2, 1 << i)
        a, b = p[:, 0].copy(), p[:, 1]
        p[:, 0], p[:, 1] = a + b, a - b
    x *= np.float32(128 ** -0.5)


def inputs(path, signs):
    if not 0 < path.stat().st_size <= 8192 * D * 4 or path.stat().st_size % (4 * D):
        raise ValueError("expected 1..8192 complete hidden rows")
    h = np.fromfile(path, "<f4").reshape(-1, D)
    if not np.isfinite(h).all():
        raise ValueError("invalid hidden rows")
    h *= 1 - 2 * np.unpackbits(signs, bitorder="little").astype(np.float32)
    hadamard(h)
    blocks = h.reshape(-1, 128)
    peak = np.maximum(np.max(np.abs(blocks), axis=1, keepdims=True), 1e-8)
    return (np.rint(blocks * (127 / peak)) * (peak / 127)).reshape(-1, D)


def modes(gram, count, rng):
    # Randomized subspace iteration on the small right Gram matrix.
    q = rng.standard_normal((len(gram), count + 32))
    for _ in range(4):
        q = np.linalg.qr(gram @ q)[0]
    return q @ np.linalg.eigh(q.T @ gram @ q)[1][:, -count:]


def basis(wt, hidden, exact, rank):
    rng = np.random.default_rng(2562)
    gram = (wt @ wt.T).astype(np.float64)
    top = modes(gram, exact, rng)
    u = np.linalg.qr(top, mode="complete")[0][:, exact:]
    mean = wt.mean(axis=1, dtype=np.float64)
    cov = u.T @ (gram - wt.shape[1] * np.outer(mean, mean)) @ u
    if hidden is not None:
        h = hidden @ u
        values, vectors = np.linalg.eigh(h.T @ h / len(h))
        root = (vectors * np.sqrt(values.clip(1e-8))) @ vectors.T
        residual = root @ modes(root @ cov @ root, rank, rng)
    else:
        residual = modes(cov, rank, rng)
    # Fold the signed rotation into the stored basis, including its rounding.
    residual = (u @ np.linalg.qr(residual)[0]).astype("<f4")
    residual *= rng.choice([-1, 1], rank)
    residual = np.ascontiguousarray(residual)
    hadamard(residual)
    return np.ascontiguousarray(np.column_stack((top, residual)).T, dtype="<f4")


def fit(wt, b, exact):
    # Reconstruct using exactly the serialized coefficients. Recompute both
    # error norms in double precision and round outwards on conversion.
    bt = b.astype(np.float64)
    rows = np.empty((N, exact + 4), dtype="<f4")
    codes = np.empty((N, len(b) - exact), dtype="i1")
    for start in range(0, N, 4096):
        sl = slice(start, start + 4096)
        w = wt[:, sl].T.astype(np.float64)
        a = w @ bt.T
        rows[sl, :exact] = a[:, :exact]
        v = a[:, exact:]
        rows[sl, exact] = np.maximum(np.max(np.abs(v), axis=1) / 127, 1e-12)
        scale = rows[sl, exact, None].astype(np.float64)
        codes[sl] = np.rint(v / scale).clip(-127, 127)
        a[:, :exact] = rows[sl, :exact]
        a[:, exact:] = codes[sl] * scale
        e = w - a @ bt
        for j, x in enumerate((e, e @ bt.T, w)):
            rows[sl, exact + 1 + j] = np.nextafter(
                np.linalg.norm(x, axis=1).astype("<f4"), np.float32(np.inf))
    if not np.isfinite(rows).all():
        raise ValueError("nonfinite certificate")
    return rows, codes


def audit(wt, b, rows, codes, queries, exact):
    norm = np.linalg.norm(rows[:, -1].astype(float).reshape(-1, 128), axis=1)
    count = misses = 0
    for h in queries.astype(float):
        z = b @ h
        t = h - b.T @ z
        scores = rows[:, :exact] @ z[:exact] + (codes @ z[exact:]) * rows[:, exact]
        bounds = scores + rows[:, -3] * np.linalg.norm(t) + rows[:, -2] * np.linalg.norm(z)
        upper = bounds.reshape(-1, 128).max(axis=1) + norm * np.linalg.norm(h) * 1e-4
        logits = wt.T @ h
        seed = scores.argmax() // 128
        keep = upper >= logits.reshape(-1, 128)[seed].max()
        keep[seed] = True
        misses += int(not keep[logits.argmax() // 128])
        count += keep.sum()
    print(f"linear audit: blocks={count}/{len(queries) * (N // 128)} misses={misses}")
    if misses:
        raise ValueError("certificate failed")
    return int(count)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exporter", default="target/release/examples/fitq-head-export")
    parser.add_argument("--exact", type=int, choices=range(8, 17), default=8)
    parser.add_argument("--rank", type=int, choices=(256, 384), default=256)
    parser.add_argument("--calib-hidden", type=Path)
    parser.add_argument("--held-out", type=Path)
    parser.add_argument("--selection-hidden", type=Path)
    args = parser.parse_args()
    manifest = json.loads((args.model / "fitq_manifest.json").read_bytes())
    key = bytes.fromhex(manifest["meta"]["tensor_sha256"]["lm_head.weight"])
    tensors = manifest["tensors"]
    sign = tensors[tensors["lm_head.weight"]["sign_in"]]
    shard = manifest["meta"]["shards"][sign["shard"]]
    with (args.model / shard["file"]).open("rb") as f:
        size = int.from_bytes(f.read(8), "little")
        if size > 64 << 20:
            raise ValueError("invalid header")
        offsets = json.loads(f.read(size))[sign["parts"]["bits"]]["data_offsets"]
        if offsets[1] - offsets[0] != D // 8 or len(key) != 32:
            raise ValueError("invalid signs or head key")
        f.seek(8 + size + offsets[0])
        signs = np.frombuffer(f.read(D // 8), "u1")
    wt = np.empty((D, N), dtype="<f4")
    with subprocess.Popen([args.exporter, args.model, "--rotated"], stdout=subprocess.PIPE) as p:
        if p.stdout.readinto(wt) != wt.nbytes or p.stdout.read(1) or p.wait():
            raise ValueError("invalid head export")
    h = inputs(args.calib_hidden, signs) if args.calib_hidden else None
    if args.selection_hidden:
        selection = inputs(args.selection_hidden, signs)
        candidates = []
        for exact in (8, 12, 16):
            b = basis(wt, h, exact, args.rank)
            rows, codes = fit(wt, b, exact)
            print(f"selection exact={exact} rank={args.rank}")
            cost = audit(wt, b, rows, codes, selection, exact)
            candidates.append((cost, exact, b, rows, codes))
        _, args.exact, b, rows, codes = min(candidates, key=lambda x: x[:2])
        print(f"selected exact={args.exact}")
    else:
        b = basis(wt, h, args.exact, args.rank)
        rows, codes = fit(wt, b, args.exact)
    if args.held_out:
        audit(wt, b, rows, codes, inputs(args.held_out, signs), args.exact)
    payload = struct.pack("<II", args.rank, args.exact) + b.tobytes() + rows.tobytes() + codes.tobytes()
    with args.output.open("xb") as f:
        f.write(b"FQSV2562+" + key + hashlib.sha256(payload).digest())
        f.write(payload)


if __name__ == "__main__":
    main()
