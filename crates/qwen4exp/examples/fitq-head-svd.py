"""Build a FQSV2562 draft sidecar from an immutable, preverified 35B model.

Build fitq-head-export with cargo build --release -p qwen4exp --example fitq-head-export
then run OPENBLAS_NUM_THREADS=8 python3 crates/qwen4exp/examples/fitq-head-svd.py MODEL FILE
with NumPy installed. Allow 6 GiB of available RAM at rank 256.

For activation weighting, concatenate the raw little-endian FP32 rows
written by fitq-qwen4 --export-hidden FILE on independent prompts (one
prefill chunk per run) and pass --calib-hidden FILE. Without calibration
the builder uses centered PCA in the complement of the eight exact modes.
The SHA-256 covers the LE rank, FP32 basis and scales, FP16 exact columns
and tail norms, packed sign bits and row-major unsigned residual codes.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np


def build(model, output, exporter, rank, calib):
    start = time.monotonic()
    manifest = json.loads((model / "fitq_manifest.json").read_bytes())
    key = bytes.fromhex(manifest["meta"]["tensor_sha256"]["lm_head.weight"])
    if len(key) != 32:
        raise ValueError("invalid head digest")
    # W is vocab by hidden. Solve the smaller Gram system for its right
    # singular vectors, then fold the singular values into the vocab factor.
    wt = np.empty((2048, 248320), dtype="<f4")
    with subprocess.Popen([exporter, model], stdout=subprocess.PIPE) as proc:
        if proc.stdout.readinto(wt) != wt.nbytes or proc.stdout.read(1) or proc.wait():
            raise ValueError("invalid head export")
    gram = (wt @ wt.T).astype(np.float64)
    exact = np.linalg.eigh(gram)[1][:, -8:]
    mean = wt.mean(axis=1, dtype=np.float64)
    gram -= wt.shape[1] * np.outer(mean, mean)
    # Work in the orthogonal complement so the runtime can subtract
    # projected energy even with activation weighting.
    complement = np.linalg.qr(exact, mode="complete")[0][:, 8:]
    gram = complement.T @ gram @ complement
    root = np.eye(len(gram))
    if calib:
        if calib.stat().st_size % (2048 * 4):
            raise ValueError("incomplete calibration row")
        hidden = np.fromfile(calib, dtype="<f4").reshape(-1, 2048)
        if not len(hidden) or not np.isfinite(hidden).all():
            raise ValueError("invalid calibration")
        h = hidden @ complement
        values, vectors = np.linalg.eigh(h.T @ h / len(h))
        root = (vectors * np.sqrt(values.clip(1e-8))) @ vectors.T
    modes = np.linalg.eigh(root @ gram @ root)[1][:, -rank:]
    residual = complement @ np.linalg.qr(root @ modes)[0]
    basis = np.column_stack((exact, residual)).T.astype("<f4")
    u = wt.T @ basis[:8].T
    vocab = wt.T @ basis[8:].T
    # Center only the PCA objective. Preserve the common logit offset
    # in both the projected scores and the discarded row norms.
    for i in range(0, wt.shape[1], 4096):
        sl = slice(i, i + 4096)
        wt[:, sl] -= basis[:8].T @ u[sl].T + basis[8:].T @ vocab[sl].T
    tail = np.sqrt(np.einsum("ij,ij->j", wt, wt))
    signs = np.random.default_rng(2562).bytes(rank // 8)
    bits = np.unpackbits(np.frombuffer(signs, dtype="u1"), bitorder="little")
    vocab *= np.where(bits, -1, 1)
    for stage in range(7):
        pairs = vocab.reshape(-1, 2, 1 << stage)
        a, b = pairs[:, 0].copy(), pairs[:, 1]
        pairs[:, 0], pairs[:, 1] = a + b, a - b
    vocab *= np.float32(128 ** -0.5)
    scales = np.maximum(np.abs(vocab).max(axis=1) / 127, 1e-12)
    if not np.isfinite(scales).all():
        raise ValueError("nonfinite SVD")
    q = np.rint(vocab / scales[:, None]).clip(-127, 127) + 128
    exact_rows, norms = u.astype("<f2"), tail.astype("<f2")
    if not np.isfinite(exact_rows).all() or not np.isfinite(norms).all():
        raise ValueError("sidecar values outside FP16 range")
    payload = b"".join((
        rank.to_bytes(4, "little"), basis.tobytes(), scales.astype("<f4").tobytes(),
        exact_rows.tobytes(), norms.tobytes(), signs, q.astype("u1").tobytes(),
    ))
    with output.open("xb") as f:
        f.write(b"FQSV2562" + key + hashlib.sha256(payload).digest())
        f.write(payload)
    print(f"{time.monotonic()-start:.2f} s, {output.stat().st_size / 2**20:.3f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exporter", default="target/release/examples/fitq-head-export")
    parser.add_argument("--rank", type=int, choices=(128, 256, 384, 512), default=256)
    parser.add_argument("--calib-hidden", type=Path)
    args = parser.parse_args()
    build(args.model, args.output, args.exporter, args.rank, args.calib_hidden)
