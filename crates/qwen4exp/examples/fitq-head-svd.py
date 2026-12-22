"""Build a rank-256 draft sidecar from an immutable, preverified 35B model.

Build fitq-head-export with cargo build --release -p qwen4exp --example fitq-head-export
then run OPENBLAS_NUM_THREADS=8 python3 crates/qwen4exp/examples/fitq-head-svd.py MODEL FILE
with NumPy installed. Allow 4 GiB of available RAM.
"""
import argparse
import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np


def build(model, output, exporter):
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
    _, vectors = np.linalg.eigh(wt @ wt.T)
    basis = vectors[:, -256:].T.copy()
    vocab = wt.T @ basis.T
    scales = np.maximum(np.abs(vocab).max(axis=1) / 127, 1e-12)
    if not np.isfinite(scales).all():
        raise ValueError("nonfinite SVD")
    q = np.rint(vocab / scales[:, None]).clip(-127, 127) + 128
    payload = basis.astype("<f4").tobytes() + scales.astype("<f4").tobytes() + q.astype("u1").tobytes()
    with output.open("xb") as f:
        f.write(b"FQSV2561" + key + hashlib.sha256(payload).digest())
        f.write(payload)
    print(f"{time.monotonic()-start:.2f} s, {output.stat().st_size / 2**20:.3f} MiB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--exporter", default="target/release/examples/fitq-head-export")
    args = parser.parse_args()
    build(args.model, args.output, args.exporter)
