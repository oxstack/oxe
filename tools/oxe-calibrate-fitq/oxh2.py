#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build OXH2 from a directory of TENSOR_NAME.npy input activation matrices."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

from fitq_head import hadamard


def diagonal(path):
    rows = np.load(path, mmap_mode="r", allow_pickle=False)
    if rows.ndim != 2 or rows.dtype.kind != "f" or not len(rows):
        raise ValueError(f"expected floating point [samples, K] in {path.name}")
    k = rows.shape[1]
    if not 128 <= k <= 131072 or k % 128:
        raise ValueError(f"invalid input width in {path.name}")
    energy = np.zeros(k)
    step = max(1, (1 << 20) // k)
    for start in range(0, len(rows), step):
        # The packer uses all-zero input sign bits and H128. Transform the
        # samples before taking the diagonal to retain cross-term effects.
        rotated = hadamard(rows[start:start+step].astype(np.float64))
        energy += np.einsum("ij,ij->j", rotated, rotated)
    result = (energy / len(rows)).astype("<f4")
    if not np.isfinite(result).all() or not result.any():
        raise ValueError(f"invalid second moments in {path.name}")
    return result


def build(folder, output):
    header = {}
    with tempfile.TemporaryFile(dir=output.parent) as body:
        for path in sorted(folder.glob("*.npy")):
            if path.stem == "__metadata__" or len(path.stem.encode()) > 4096:
                raise ValueError("invalid tensor name")
            values = diagonal(path)
            start = body.tell()
            body.write(values)
            header[path.stem] = {"dtype": "F32", "shape": [len(values)],
                                 "data_offsets": [start, body.tell()]}
        raw = json.dumps(header, separators=(",", ":")).encode()
        raw += b" " * (-len(raw) % 8)
        if not header or len(header) > 262144 or len(raw) > 16 << 20:
            raise ValueError("empty or oversized dictionary")
        with tempfile.NamedTemporaryFile(dir=output.parent) as out:
            out.write(b"OXH2" + len(raw).to_bytes(8, "little") + raw)
            body.seek(0)
            while chunk := body.read(1 << 20):
                out.write(chunk)
            out.flush()
            output.hardlink_to(out.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.inputs, args.out)
