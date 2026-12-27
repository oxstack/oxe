#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Build lm_head.svd256.fqsv from a packed FITQ2 Fq6 head using NumPy.

Optionally supply raw little-endian FP32 rows from fitq-qwen4 --export-hidden.
Reads only the manifest and head/sign shards. Keep the input folder immutable.
"""
import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

HEAD = "lm_head.weight"
EXACT, RANK = 8, 256
K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], dtype="<u4")
K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], dtype="<u4")
UNIT = np.uint32(0x3D116618).view(np.float32)


def hadamard(x):
    """Normalized H128 along the final axis."""
    x = np.ascontiguousarray(x)
    for step in (1, 2, 4, 8, 16, 32, 64):
        pairs = x.reshape(-1, 2, step)
        a, b = pairs[:, 0].copy(), pairs[:, 1]
        pairs[:, 0], pairs[:, 1] = a + b, a - b
    x *= 128 ** -0.5
    return x


def signs(raw):
    return 1 - 2 * np.unpackbits(raw, bitorder="little").astype(np.float32)


def decode(tiles):
    """Decode input-major Fq6 tiles in the same cyclic order as fitq::reference."""
    k, n, size = tiles.shape
    if size != 192:
        raise ValueError("invalid Fq6 tile size")
    symbols = tiles[..., :64].reshape(k, n, 16, 4)[..., ::-1].reshape(k, n, 64)
    state = symbols.astype("<u4")
    for i in (1, 2, 3):
        state |= np.roll(symbols, i, axis=-1).astype("<u4") << (8 * i)
    fine = tiles[..., 64:].reshape(k, n, 32, 4)
    q = np.stack((fine & 15, fine >> 4), axis=3).reshape(k, n, 64, 4) * 4
    for key in (K0, K1):
        product = (state * np.tile(key, 16)).astype("<u4").view("u1").reshape(q.shape)
        q += 3 * ((product & 15) + (product >> 4))
    rows = q.reshape(k, n, 16, 16).transpose(1, 2, 0, 3).reshape(16*n, 16*k)
    return (rows.astype(np.float32) - 120) * UNIT


def parts(folder, manifest, name, sizes):
    record = manifest["tensors"][name]
    shard = manifest["meta"]["shards"][record["shard"]]
    filename = shard["file"]
    if Path(filename).name != filename or not filename.endswith(".safetensors"):
        raise ValueError("invalid shard name")
    path = folder / filename
    if path.is_symlink() or not path.is_file() or path.stat().st_size != shard["bytes"]:
        raise ValueError("invalid shard")
    with path.open("rb") as f:
        base = 8 + int.from_bytes(f.read(8), "little")
        if base != shard["data_offset"] or not 8 < base <= 64 << 20:
            raise ValueError("invalid shard header")
        header = json.loads(f.read(base - 8))
    digest = hashlib.sha256()
    result = {}
    if record["parts"].keys() != sizes.keys():
        raise ValueError("unexpected tensor parts")
    for key in sorted(sizes):
        start, end = header[record["parts"][key]]["data_offsets"]
        if start < 0 or end - start != sizes[key] or base + end > shard["bytes"]:
            raise ValueError("invalid part extent")
        data = np.memmap(path, "u1", "r", offset=base + start, shape=(end - start,))
        digest.update(data)
        result[key] = data
    if digest.hexdigest() != manifest["meta"]["tensor_sha256"][name]:
        raise ValueError("tensor checksum mismatch")
    return result


def load(folder):
    path = folder / "fitq_manifest.json"
    if path.is_symlink() or path.stat().st_size > 64 << 20:
        raise ValueError("invalid manifest")
    raw = path.read_bytes()
    m = json.loads(raw)
    signature = m["meta"]["signature"]
    tag = b'"signature":"' + signature.encode() + b'"'
    unsigned = raw.replace(tag, b'"signature":"' + b"0" * 64 + b'"')
    if raw.count(tag) != 1 or hashlib.sha256(unsigned).hexdigest() != signature:
        raise ValueError("manifest checksum mismatch")
    r = m["tensors"][HEAD]
    n, k = r["shape"]
    if (m["format"] != "FITQ" or m["version"] != 2 or m["tile_order"] != "input_major"
            or r["kind"] != "packed" or r["code"] != "fq6" or r["rot_in"] != 128
            or r["rot_out"] not in (1, 128) or r["tile_order"] != "input_major"
            or not 0 < n <= 248320 or n % 128 or not EXACT + RANK <= k <= 4096 or k % 128):
        raise ValueError("expected a FITQ2 Fq6 Qwen head")
    unit = np.float32(r.get("unit", UNIT))
    if not np.isfinite(unit) or unit <= 0:
        raise ValueError("invalid unit")
    sizes = {"s_row": 4*n, "streams": n*k*6//8}
    if r["rot_out"] == 128:
        sizes["out_signs"] = n//8
    data = parts(folder, m, HEAD, sizes)
    inp = signs(parts(folder, m, r["sign_in"], {"bits": k//8})["bits"])
    out = signs(data["out_signs"]) if "out_signs" in data else None
    scales = data["s_row"].view("<f4")
    if not np.isfinite(scales).all() or (scales <= 0).any():
        raise ValueError("invalid row scales")
    streams = data["streams"].reshape(k//16, n//16, 192)

    def blocks():
        for start in range(0, n, 1024):
            sl = slice(start, min(n, start + 1024))
            rows = decode(streams[:, sl.start//16:sl.stop//16])
            rows *= (unit / UNIT) * scales[sl, None]
            rows = hadamard(rows) * inp
            if out is not None:
                rows = hadamard(rows.T).T * out[sl, None]
            yield sl, rows

    return bytes.fromhex(m["meta"]["tensor_sha256"][HEAD]), n, k, blocks


def basis_for(n, k, blocks, hidden):
    # Solve the small right Gram system. Keep eight exact uncentered modes.
    gram = np.zeros((k, k))
    total = np.zeros(k)
    for _, rows in blocks():
        w = rows.astype(np.float64)
        gram += w.T @ w
        total += w.sum(axis=0)
    exact = np.linalg.eigh(gram)[1][:, -EXACT:]
    complement = np.linalg.qr(exact, mode="complete")[0][:, EXACT:]
    gram -= np.outer(total, total) / n
    gram = complement.T @ gram @ complement
    if hidden is None:
        residual = np.linalg.eigh(gram)[1][:, -RANK:]
    else:
        if not hidden.stat().st_size or hidden.stat().st_size % (4*k):
            raise ValueError("expected complete FP32 hidden rows")
        h = np.memmap(hidden, "<f4", "r").reshape(-1, k)
        cov = np.zeros_like(gram)
        for start in range(0, len(h), 1024):
            rows = h[start:start+1024]
            if not np.isfinite(rows).all():
                raise ValueError("nonfinite calibration")
            x = rows @ complement
            cov += x.T @ x
        values, vectors = np.linalg.eigh(cov / len(h))
        root = (vectors * np.sqrt(values.clip(1e-8))) @ vectors.T
        modes = np.linalg.eigh(root @ gram @ root)[1][:, -RANK:]
        residual = np.linalg.qr(root @ modes)[0]
    return np.column_stack((exact, complement @ residual)).T.astype("<f4", order="C")


def build(folder, output, hidden=None):
    key, n, k, blocks = load(folder)
    basis = basis_for(n, k, blocks, hidden)
    bits = np.random.default_rng(2562).bytes(RANK // 8)
    sign = signs(np.frombuffer(bits, "u1"))
    scales, exact, tail = np.empty(n, "<f4"), np.empty((n, EXACT), "<f2"), np.empty(n, "<f2")
    codes = np.empty((n, RANK), "u1")
    for sl, w in blocks():
        coords = w @ basis.T
        exact[sl] = coords[:, :EXACT]
        tail[sl] = np.linalg.norm(w - coords @ basis, axis=1)
        rotated = hadamard(coords[:, EXACT:] * sign)
        scales[sl] = np.maximum(np.abs(rotated).max(axis=1) / 127, 1e-12)
        codes[sl] = np.rint(rotated / scales[sl, None]).clip(-127, 127) + 128
    if not all(np.isfinite(a).all() for a in (scales, exact, tail, basis)):
        raise ValueError("nonfinite sidecar")
    payload = [RANK.to_bytes(4, "little"), basis, scales, exact, tail, bits, codes]
    digest = hashlib.sha256()
    for data in payload:
        digest.update(data)
    # A hard link publishes only the completed file and refuses to overwrite.
    with tempfile.NamedTemporaryFile(dir=output.parent) as f:
        f.write(b"FQSV2562" + key + digest.digest())
        for data in payload:
            f.write(data)
        f.flush()
        output.hardlink_to(f.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--calib-hidden", type=Path)
    args = parser.parse_args()
    output = args.out or args.checkpoint / "lm_head.svd256.fqsv"
    build(args.checkpoint, output, args.calib_hidden)
    print(f"Wrote {output} ({output.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
