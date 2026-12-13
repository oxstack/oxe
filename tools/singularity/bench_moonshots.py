#!/usr/bin/env python3
"""Benchmark exact partial updates on a pretrained llama2.c stories42M checkpoint."""
import argparse
import ctypes as ct
import hashlib
import os
from pathlib import Path
import platform
import subprocess
import tempfile
from time import perf_counter_ns

import numpy as np
import sentencepiece as sp

ROOT = Path(__file__).resolve().parents[2]
TEXT = """Once upon a time there was a little girl who lived near the woods.
One day she found a small red ball under a tree. She picked it up and ran
home to show her mother. On the way she heard a puppy crying. The puppy
was looking for his ball. She gave it back and they played together until
it was time for supper."""


def trajectories(model, tokenizer):
    """Layer 4 FFN inputs, before and after a one-token edit. Zero-based layers."""
    for path, digest in [
        (model, "9f65a1000e17d0bc167dd6332e0ce5119a0222a3d920cead5bce413bfab2ee7b"),
        (tokenizer, "9e556afd44213b6bd1be2b850ebbbd98f5481437a8021afaf58ee7fb1818d347"),
    ]:
        with path.open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"Unexpected checkpoint or tokenizer: {path}")
    tok = sp.SentencePieceProcessor(model_file=str(tokenizer))
    a = tok.encode(TEXT, add_bos=True)
    b = tok.encode(TEXT.replace("red", "blue"), add_bos=True)
    if len(a) != len(b) or sum(i != j for i, j in zip(a, b)) != 1:
        raise ValueError("Expected exactly one changed token")
    edit = next(i for i, j in enumerate(b) if j != a[i])
    data = np.memmap(model, mode="r", dtype="<f4", offset=28)

    def take(*shape):
        nonlocal data
        size = int(np.prod(shape))
        view, data = data[:size].reshape(shape), data[size:]
        return view

    emb = take(32000, 512)
    att = take(8, 512)
    q, k, v, o = [take(8, 512, 512) for _ in range(4)]
    ffn = take(8, 512)
    gate, down, up = take(8, 1376, 512), take(8, 512, 1376), take(8, 1376, 512)
    n = len(a)
    angle = np.outer(np.arange(n), 10000.0 ** (-np.arange(32)/32)).astype("f")
    rotation = np.exp(1j * angle)

    def norm(x, weight):
        return x / np.sqrt((x*x).mean(-1, keepdims=True) + 1e-5) * weight

    def heads(x):
        return x.reshape(2, n, 8, 64).transpose(0, 2, 1, 3)

    def rope(x):
        return (heads(x).view("complex64") * rotation).view("f")

    x = emb[[a, b]]
    for layer in range(5):
        h = norm(x, att[layer])
        scores = rope(h @ q[layer].T) @ rope(h @ k[layer].T).swapaxes(-1, -2) / 8
        scores[..., *np.triu_indices(n, 1)] = -np.inf
        p = np.exp(scores - scores.max(-1, keepdims=True))
        y = (p / p.sum(-1, keepdims=True)) @ heads(h @ v[layer].T)
        x += y.transpose(0, 2, 1, 3).reshape(x.shape) @ o[layer].T
        h = norm(x, ffn[layer])
        if layer == 4:
            break
        g = h @ gate[layer].T
        x += (g / (1 + np.exp(-g)) * (h @ up[layer].T)) @ down[layer].T
    if not np.isfinite(h).all() or not np.array_equal(h[0, :edit], h[1, :edit]):
        raise ValueError("Invalid hidden states or non-causal prefix")
    w = gate[4, :512].reshape(512, 16, 32)
    weights = np.rint(w * (127 / np.abs(w).max(-1, keepdims=True))).astype("i1")
    return np.ascontiguousarray(weights.transpose(1, 0, 2)), h, edit


def pack(x, k):
    """Reference Q8 codes, scales and (for K) 16-element sums."""
    blocks = x.reshape(-1, 256 if k else 32)
    peak = np.abs(blocks).max(1)
    if k:
        peak = blocks[np.arange(len(blocks)), np.abs(blocks).argmax(1)]
        inv = np.divide(-127, peak, out=np.zeros_like(peak), where=peak != 0)
        scale = np.divide(1, inv, out=np.zeros_like(inv), where=inv != 0)
    else:
        scale = peak / 127
        inv = np.divide(1, scale, out=np.zeros_like(scale), where=scale != 0)
    codes = np.rint(blocks * inv[:, None]).clip(-127, 127).astype("i1")
    parts = [scale.astype("<f4" if k else "<f2").view("i1").reshape(len(blocks), -1), codes]
    if k:
        parts.append(codes.reshape(-1, 16, 16).sum(-1, dtype="<i2").view("i1"))
    return np.concatenate(parts, axis=1).ravel(), codes.reshape(-1, 32)


def measure(kernel, w, pairs, k, threshold, repeats):
    groups, rows, _ = w.shape
    full, cache = [np.empty((groups, rows), "i4") for _ in range(2)]
    stats = np.zeros(4, np.uintp)
    totals = np.zeros(4, np.uint64)
    times = []
    macs = 0
    args = (w.ctypes.data, rows, groups, k)
    for old, new in pairs:
        before, old_codes = pack(old, k)
        after, codes = pack(new, k)
        seed = (*args, None, before.ctypes.data, threshold, cache.ctypes.data, stats.ctypes.data)
        ref = (*args, None, after.ctypes.data, threshold, full.ctypes.data, stats.ctypes.data)
        patch = (*args, before.ctypes.data, after.ctypes.data, threshold, cache.ctypes.data, stats.ctypes.data)
        kernel(*seed)
        kernel(*ref)
        kernel(*patch)
        totals += stats
        changes = (old_codes != codes).sum(axis=1)
        macs += int(np.where(changes <= threshold, changes, 32).sum())
        if tuple(stats) != (changes.sum(), (changes > 0).sum(),
                            ((changes > 0) & (changes <= threshold)).sum(),
                            (changes > threshold).sum()):
            raise ArithmeticError("wrong delta dispatch")
        expected = np.einsum("grd,gd->gr", w, codes, dtype="i4")
        if full.tobytes() != cache.tobytes() or not np.array_equal(expected, full):
            raise ArithmeticError("integer partial mismatch")
        # Alternate direction so each timed patch sees the correct old dots.
        reverse = (*args, after.ctypes.data, before.ctypes.data, threshold, cache.ctypes.data, stats.ctypes.data)
        row = []
        for first, second in [(seed, ref), (reverse, patch)]:
            start = perf_counter_ns()
            for _ in range(repeats):
                kernel(*first)
                kernel(*second)
            row.append((perf_counter_ns()-start)/(2*repeats))
        times.append(row)
    nnz, touched, sparse, dense = map(int, totals)
    count = len(times) * groups
    baseline, delta = np.median(times, axis=0)
    print(f"pairs={len(times)} changed={nnz/(32*count):.2%} touched={touched/count:.2%} "
          f"macs_saved={1-macs/(32*count):.2%} sparse={sparse} full={dense} full_ns={baseline:.0f} delta_ns={delta:.0f} "
          f"speedup={baseline/delta:.3f} memcmp=0")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("tokenizer", type=Path)
    parser.add_argument("--threshold", type=int, choices=range(33), default=2)
    parser.add_argument("--repeats", type=int, default=50)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    w, (a, b), edit = trajectories(args.model, args.tokenizer)
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "delta.so"
        flags = ["-march=armv8.6-a+dotprod"] if platform.machine() == "aarch64" else ["-march=native"]
        subprocess.run([os.getenv("CC", "cc"), "-O3", *flags, "-shared", "-fPIC",
                        ROOT / "crates/kernels-sys/csrc/oxe_exact_delta.c", "-o", lib], check=True)
        kernel = ct.CDLL(str(lib)).oxe_exact_delta
        p, z = ct.c_void_p, ct.c_size_t
        kernel.argtypes = [p, z, z, ct.c_int, p, p, z, p, p]
        kernel.restype = None
        for k in (True, False):
            for name, left, right in [
                ("consecutive", a[:-1], a[1:]),
                ("edited_suffix", a[edit:], b[edit:]),
                ("identical", a[:edit], b[:edit]),
                ("controlled_0.01pct_noise", a, a + 0.0001 * np.std(a) *
                 np.random.default_rng(17).standard_normal(a.shape, dtype="f")),
            ]:
                print("Q8_K" if k else "Q8_0", name, end=" ")
                measure(kernel, w, zip(left, right), k, args.threshold, args.repeats)


if __name__ == "__main__":
    main()
