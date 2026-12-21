#!/usr/bin/env python3
"""Train a tied VTCM drafter from a bounded teacher stream.

python3 tools/vtcm_drafter_distill_v2.py --steps 1000 --unroll 3 -o draft.oxvd < teacher.jsonl

Each JSON object contains target_h, prev_tok, next_tok, teacher_top_k_ids
and teacher_top_k_logits. Binary records concatenate
2048 little-endian f32, u32 prev_tok, next_tok and k, then k u32 IDs and k
f32 logits. All IDs are target IDs. --vocab-map is a raw little-endian u32
array indexed by draft ID. Hard labels and inputs must be on the shortlist.
Teacher logits are renormalized over the intersection with the shortlist.
Each group of --unroll consecutive records is one teacher-forced sequence
with per-position target states and fresh causal attention. Align boundaries
at the producer. Use --unroll 2 or 3 to train query and key projections
(single-position attention is constant). --steps is the cosine schedule length and update limit.

OXVD02 little-endian ABI: 128-byte prefix (MAGIC, DIMENSIONS as u32,
payload FNV-1a-32 as u32, zero padding), then 12800 u32 target IDs.
Each matrix uses [O/32,K/32,32,16] biased nibbles and group FP16 scales.
Five FP32 norm vectors follow the matrices.
The map is host metadata. Only the payload needs to be resident.
"""

import argparse
import math
import struct
import sys
from pathlib import Path

import numpy as np

H, D, FF, V = 2048, 512, 1024, 12800
LAYERS, Q, KV, HEAD = 2, 8, 2, 64
SHAPES = {"proj_in": (D, H + D)}
NORMS = []
for i in range(LAYERS):
    SHAPES.update(
        {
            f"{i}.qkv": ((Q + 2 * KV) * HEAD, D),
            f"{i}.o_proj": (D, D),
            f"{i}.ff_up": (FF, D),
            f"{i}.ff_down": (D, FF),
        }
    )
    NORMS.extend([f"{i}.attn_norm", f"{i}.ff_norm"])
NORMS.append("final_norm")
SHAPES["embed"] = (V, D)
MATRIX_PARAMS = sum(o * k for o, k in SHAPES.values())
PACKED_BYTES = MATRIX_PARAMS * 9 // 16
assert MATRIX_PARAMS == 11_272_192 and PACKED_BYTES == 6_340_608
PAYLOAD_BYTES = PACKED_BYTES + len(NORMS) * D * 4
HEADER_BYTES = 128 + V * 4
MAGIC = b"OXVD02\0\0"
DIMENSIONS = (
    2,
    HEADER_BYTES,
    H,
    D,
    LAYERS,
    Q,
    KV,
    HEAD,
    FF,
    V,
    32,
    32,
    PACKED_BYTES,
    PAYLOAD_BYTES,
)
PREFIX = struct.Struct("<8s15I60x")
if __package__:
    from . import vtcm_drafter_distill as base
else:
    import vtcm_drafter_distill as base

FIELDS = base.FIELDS
fnv32 = base.fnv32
cosine = base.cosine
loss_and_grad = base.loss_and_grad


def initialize(seed=0):
    rng = np.random.default_rng(seed)
    weights = {
        name: rng.standard_normal(shape, dtype=np.float32) / math.sqrt(shape[1])
        for name, shape in SHAPES.items()
    }
    weights.update({name: np.ones(D, np.float32) for name in NORMS})
    return weights


def vocab_map(ids):
    return base.vocab_map(ids, V)


def quantize(w):
    groups = w.reshape(-1, 32)
    peak = np.abs(groups).max(axis=1, keepdims=True)
    scales = np.where(peak == 0, 1, np.maximum(peak / 7, 2**-24)).astype("<f2")
    if not np.isfinite(scales).all():
        raise ValueError("invalid FP16 scale")
    return np.rint(groups / scales.astype("f4")).clip(-7, 7), scales


def pack_matrix(w):
    rows, k = w.shape
    q, scales = quantize(w)
    tiles = (q + 8).astype("u1").reshape(rows // 32, 32, k // 32, 32)
    packed = tiles[..., ::2] | (tiles[..., 1::2] << 4)
    return (packed.transpose(0, 2, 1, 3).tobytes()
            + scales.reshape(rows // 32, 32, -1).transpose(0, 2, 1).tobytes())


def fake_quant(w, torch):
    if not torch:
        q, scales = quantize(w)
        return (q * scales).reshape(w.shape)
    groups = w.detach().reshape(-1, 32)
    peak = groups.abs().amax(1, keepdim=True)
    scales = torch.where(peak == 0, 1., (peak / 7).clamp_min(2**-24)).half().float()
    dequant = (groups / scales).round().clamp(-7, 7) * scales
    return w + (dequant.reshape_as(w) - w).detach()


def export_pack(weights, ids):
    payload = bytearray()
    for name in [*SHAPES, *NORMS]:
        w = np.asarray(weights[name], dtype="<f4")
        if w.shape != SHAPES.get(name, (D,)) or not np.isfinite(w).all():
            raise ValueError(f"invalid weight {name}")
        payload.extend(pack_matrix(w) if name in SHAPES else w.tobytes())
    assert len(payload) == PAYLOAD_BYTES
    return (
        PREFIX.pack(MAGIC, *DIMENSIONS, fnv32(payload))
        + vocab_map(ids).tobytes()
        + payload
    )


def verify_pack(blob, reference=None, min_cos=0.98):
    """Return (FP32 weights, map) after validation. Cosine requires originals."""
    if len(blob) != HEADER_BYTES + PAYLOAD_BYTES:
        raise ValueError("wrong file length")
    checksum = PREFIX.unpack_from(blob)[-1]
    if blob[:128] != PREFIX.pack(MAGIC, *DIMENSIONS, checksum):
        raise ValueError("invalid OXVD02 header")
    ids = vocab_map(np.frombuffer(blob, "<u4", V, 128))
    if fnv32(memoryview(blob)[HEADER_BYTES:]) != checksum:
        raise ValueError("payload checksum mismatch")
    weights = {}
    pos = HEADER_BYTES
    for name, (rows, k) in SHAPES.items():
        tiles = np.frombuffer(blob, "u1", rows*k//2, pos).reshape(-1, 16)
        pos += rows*k//2
        scales = np.frombuffer(blob, "<f2", rows*k//32, pos)
        pos += rows*k//16
        q = np.stack((tiles & 15, tiles >> 4), axis=-1).reshape(-1, 32)
        if np.any(q == 0) or not (scales > 0).all() or not np.isfinite(scales).all():
            raise ValueError(f"invalid quantization for {name}")
        groups = (q.astype("f4") - 8) * scales[:, None]
        weights[name] = groups.reshape(rows//32, k//32, 32, 32).transpose(
            0, 2, 1, 3).reshape(rows, k)
    for name in NORMS:
        weights[name] = np.frombuffer(blob, "<f4", D, pos).copy()
        pos += D * 4
    for name, w in weights.items():
        if not np.isfinite(w).all():
            raise ValueError(f"nonfinite {name}")
        if reference is not None and not cosine(w, reference[name]) >= min_cos:
            raise ValueError(f"poor reconstruction for {name}")
    return weights, ids


def records(stream, binary=False):
    return base.records(stream, binary, hidden_size=H, vocab_size=V)


def batches(source, ids, batch_size, unroll):
    return base.batches(source, ids, batch_size, unroll, hidden_size=H, vocab_size=V)


def train(weights, stream, steps, lr=0.001, clip=1.0, alpha=0.5, engine="auto"):
    return base.train(weights, stream, steps, lr, clip, alpha, engine, qat=fake_quant)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--binary", action="store_true")
    parser.add_argument("--vocab-map", type=Path)
    parser.add_argument("--backend", choices=["auto", "numpy", "torch"], default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--unroll", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--clip", type=float, default=1.0)
    parser.add_argument("--alpha", type=float, default=0.5, help="KL fraction")
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        import unittest

        here = Path(__file__).resolve().parent
        sys.path.insert(0, str(here.parent))
        suite = unittest.defaultTestLoader.discover(
            str(here / "tests"), "test_vtcm_drafter_distill_v2.py"
        )
        return int(not unittest.TextTestRunner(verbosity=2).run(suite).wasSuccessful())
    if not args.output:
        parser.error("provide --output")
    ids = np.arange(V)
    if args.vocab_map:
        if args.vocab_map.stat().st_size != V * 4:
            parser.error("invalid map size")
        ids = np.fromfile(args.vocab_map, "<u4", V)
    weights = initialize()
    stream = batches(
        records(sys.stdin.buffer, args.binary), ids, args.batch_size, args.unroll
    )
    loss = train(
        weights, stream, args.steps, args.lr, args.clip, args.alpha, args.backend
    )
    blob = export_pack(weights, ids)
    verify_pack(blob, weights)
    args.output.write_bytes(blob)
    print(f"last loss {loss:.6f}, verified {len(blob)} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
