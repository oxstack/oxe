#!/usr/bin/env python3
"""Train a tied VTCM drafter from a bounded teacher stream.

python3 tools/vtcm_drafter_distill.py --steps 1000 --unroll 3 -o draft.oxvd < teacher.jsonl

Each JSON object contains target_h, prev_tok, next_tok, teacher_top_k_ids
and teacher_top_k_logits. Binary records concatenate
3072 little-endian f32, u32 prev_tok, next_tok and k, then k u32 IDs and k
f32 logits. All IDs are target IDs. --vocab-map is a raw little-endian u32
array indexed by draft ID. Hard labels and inputs must be on the shortlist.
Teacher logits are renormalized over the intersection with the shortlist.
Each group of --unroll consecutive records is one teacher-forced sequence
with per-position target states and fresh causal attention. Align boundaries
at the producer. Use --unroll 2 or 3 to train query and key projections
(single-position attention is constant). --steps is the cosine schedule length and update limit.

OXVD01 little-endian ABI: 128-byte prefix (MAGIC, DIMENSIONS as u32,
payload FNV-1a-32 as u32, zero padding), then 8192 u32 target IDs.
Payload in SHAPES order: for each matrix, all biased bytes [O/32,K/4,32,4]
then O f32 scales. Five f32 norm vectors in NORMS order follow the matrices.
The map is host metadata. Only the payload needs to be resident.
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

H, D, FF, V = 3072, 384, 1024, 8192
LAYERS, Q, KV, HEAD = 2, 6, 2, 64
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
PACKED_BYTES = MATRIX_PARAMS + 4 * sum(o for o, _ in SHAPES.values())
assert MATRIX_PARAMS == 6_832_128 and PACKED_BYTES == 6_885_888
PAYLOAD_BYTES = PACKED_BYTES + len(NORMS) * D * 4
HEADER_BYTES = 128 + V * 4
MAGIC = b"OXVD01\0\0"
DIMENSIONS = (
    1,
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
    4,
    PACKED_BYTES,
    PAYLOAD_BYTES,
)
PREFIX = struct.Struct("<8s15I60x")
FIELDS = (
    "target_h",
    "prev_tok",
    "next_tok",
    "teacher_top_k_ids",
    "teacher_top_k_logits",
)
MAX_RECORD = 1 << 20


def initialize(seed=0):
    rng = np.random.default_rng(seed)
    weights = {
        name: rng.standard_normal(shape, dtype=np.float32) / math.sqrt(shape[1])
        for name, shape in SHAPES.items()
    }
    weights.update({name: np.ones(D, np.float32) for name in NORMS})
    return weights


def vocab_map(ids, size=V):
    ids = np.asarray(ids)
    if (
        ids.shape != (size,)
        or ids.dtype.kind not in "iu"
        or ids.min() < 0
        or ids.max() > 0xFFFFFFFF
        or np.unique(ids).size != size
    ):
        raise ValueError(f"expected {size} distinct u32 target IDs")
    return ids.astype("<u4")


def fnv32(data):
    h = 2166136261
    for byte in data:
        h = ((h ^ byte) * 16777619) & 0xFFFFFFFF
    return h


def pack_matrix(w):
    rows, k = w.shape
    scales = np.abs(w).max(axis=1) / 127
    scales[scales == 0] = 1
    q = np.rint(w / scales[:, None]).clip(-127, 127)
    tiles = (q + 128).astype("u1").reshape(rows // 32, 32, k // 4, 4)
    return tiles.transpose(0, 2, 1, 3).tobytes() + scales.astype("<f4").tobytes()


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


def cosine(a, b):
    a, b = (np.asarray(x, np.float64).ravel() for x in (a, b))
    denom = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / denom) if denom else float(np.array_equal(a, b))


def verify_pack(blob, reference=None, min_cos=0.999):
    """Return (FP32 weights, map) after validation. Cosine requires originals."""
    if len(blob) != HEADER_BYTES + PAYLOAD_BYTES:
        raise ValueError("wrong file length")
    checksum = PREFIX.unpack_from(blob)[-1]
    if blob[:128] != PREFIX.pack(MAGIC, *DIMENSIONS, checksum):
        raise ValueError("invalid OXVD01 header")
    ids = vocab_map(np.frombuffer(blob, "<u4", V, 128))
    if fnv32(memoryview(blob)[HEADER_BYTES:]) != checksum:
        raise ValueError("payload checksum mismatch")
    weights = {}
    pos = HEADER_BYTES
    for name, (rows, k) in SHAPES.items():
        tiles = np.frombuffer(blob, "u1", rows * k, pos).reshape(
            rows // 32, k // 4, 32, 4
        )
        pos += rows * k
        scales = np.frombuffer(blob, "<f4", rows, pos)
        pos += rows * 4
        if np.any(tiles == 0) or not (scales > 0).all():
            raise ValueError(f"invalid quantization for {name}")
        q = tiles.transpose(0, 2, 1, 3).reshape(rows, k).astype(np.float32)
        weights[name] = (q - 128) * scales[:, None]
    for name in NORMS:
        weights[name] = np.frombuffer(blob, "<f4", D, pos).copy()
        pos += D * 4
    for name, w in weights.items():
        if not np.isfinite(w).all():
            raise ValueError(f"nonfinite {name}")
        if reference is not None and not cosine(w, reference[name]) >= min_cos:
            raise ValueError(f"poor reconstruction for {name}")
    return weights, ids


def records(stream, binary=False, *, hidden_size=H, vocab_size=V):
    """Read a binary file-like object one bounded record at a time."""
    while True:
        if binary:
            header = stream.read(hidden_size * 4 + 12)
            if not header:
                return
            if len(header) != hidden_size * 4 + 12:
                raise ValueError("short record header")
            prev, nxt, k = struct.unpack_from("<3I", header, hidden_size * 4)
            if not 1 <= k <= vocab_size:
                raise ValueError("invalid top-k")
            body = stream.read(k * 8)
            if len(body) != k * 8:
                raise ValueError("short top-k")
            yield (
                np.frombuffer(header, "<f4", hidden_size),
                prev,
                nxt,
                np.frombuffer(body, "<u4", k),
                np.frombuffer(body, "<f4", k, k * 4),
            )
        else:
            line = stream.readline(MAX_RECORD + 1)
            if not line:
                return
            if len(line) > MAX_RECORD:
                raise ValueError("oversized JSON record")
            obj = json.loads(line)
            yield tuple(obj[key] for key in FIELDS)


def batches(source, ids, batch_size, unroll, *, hidden_size=H, vocab_size=V):
    if not 1 <= unroll <= 3 or not 1 <= batch_size <= 1024:
        raise ValueError("expected unroll 1..3 and batch size 1..1024")
    lookup = {int(t): i for i, t in enumerate(vocab_map(ids, vocab_size))}
    shape = (batch_size, unroll)
    count = 0
    for h, prev, nxt, top, logits in source:
        b, t = divmod(count, unroll)
        if count == 0:
            hidden = np.empty((*shape, hidden_size), np.float32)
            tokens = np.empty(shape, np.int64)
            labels = np.empty(shape, np.int64)
            teacher = np.zeros((*shape, vocab_size), np.float32)
        h, top, logits = (
            np.asarray(h, np.float32),
            np.asarray(top),
            np.asarray(logits, np.float32),
        )
        if (
            h.shape != (hidden_size,)
            or not np.isfinite(h).all()
            or top.ndim != 1
            or top.dtype.kind not in "iu"
            or not 1 <= top.size <= vocab_size
            or logits.shape != top.shape
            or not np.isfinite(logits).all()
            or np.unique(top).size != top.size
            or top.min() < 0
            or top.max() > 0xFFFFFFFF
        ):
            raise ValueError("invalid teacher record")
        if (
            type(prev) is not int
            or type(nxt) is not int
            or prev not in lookup
            or nxt not in lookup
        ):
            raise ValueError("invalid or unlisted token")
        hidden[b, t], tokens[b, t], labels[b, t] = h, lookup[prev], lookup[nxt]
        if t and tokens[b, t] != labels[b, t - 1]:
            raise ValueError("broken unroll token chain")
        cols = np.array([lookup.get(int(x), -1) for x in top])
        keep = cols >= 0
        if not keep.any():
            raise ValueError("teacher misses shortlist")
        scores = logits[keep]
        prob = np.exp(scores - scores.max())
        teacher[b, t, cols[keep]] = prob / prob.sum()
        count += 1
        if count == batch_size * unroll:
            yield hidden, tokens, labels, teacher
            count = 0
    if count % unroll:
        raise ValueError("incomplete unroll")
    if count:
        yield tuple(x[: count // unroll] for x in (hidden, tokens, labels, teacher))


def loss_and_grad(weights, batch, alpha=0.5, torch=None):
    """Shared forward pass. NumPy uses explicit vector-Jacobian products."""
    hidden, tokens, labels, teacher = batch
    width = weights["embed"].shape[1]
    query_heads = width // HEAD
    b, t = tokens.shape
    xp = torch or np
    grads = {}

    def constant(a):
        return torch.as_tensor(a, device=hidden.device) if torch else a

    def linear(x, name):
        w = weights[name]

        def backward(dy):
            dw = dy.reshape(-1, w.shape[0]).T @ x.reshape(-1, w.shape[1])
            grads[name] = dw
            return dy @ w

        return x @ w.T, backward

    def norm(x, name):
        inv = 1 / xp.sqrt((x * x).mean(-1, keepdims=True) + 1e-6)
        unit = x * inv
        w = weights[name]

        def backward(dy):
            grads[name] = (dy * unit).sum((0, 1))
            du = dy * w
            return inv * (du - unit * (du * unit).mean(-1, keepdims=True))

        return unit * w, backward

    angles = np.outer(np.arange(t), 10000.0 ** (-np.arange(0, HEAD, 2) / HEAD))
    cos = constant(np.cos(angles).astype(np.float32))
    sin = constant(np.sin(angles).astype(np.float32))
    mask = constant(np.triu(np.full((t, t), -np.inf, np.float32), 1))

    def rotate(x, sign=1):
        even, odd = x[..., ::2], x[..., 1::2]
        return xp.stack(
            (even * cos - sign * odd * sin, odd * cos + sign * even * sin), -1
        ).reshape(x.shape)

    def attention(x, prefix):
        normalized, dn = norm(x, prefix + "attn_norm")
        fused, df = linear(normalized, prefix + "qkv")

        # [batch, KV head, query group, position, head channel]
        def heads(a, group):
            return a.reshape(b, t, KV, group, HEAD).swapaxes(1, 3).swapaxes(1, 2)

        def merge(a):
            return a.swapaxes(1, 2).swapaxes(1, 3).reshape(b, t, -1)

        q = rotate(heads(fused[..., :width], query_heads // KV))
        k = rotate(heads(fused[..., width : width + KV * HEAD], 1))
        v = heads(fused[..., width + KV * HEAD :], 1)
        scores = q @ k.swapaxes(-1, -2) / math.sqrt(HEAD) + mask
        if torch:
            p = torch.softmax(scores, -1)
        else:
            p = np.exp(scores - scores.max(-1, keepdims=True))
            p /= p.sum(-1, keepdims=True)
        out, do = linear(merge(p @ v), prefix + "o_proj")

        def backward(dy):
            dz = heads(do(dy), query_heads // KV)
            dv = (p.swapaxes(-1, -2) @ dz).sum(2, keepdims=True)
            dp = dz @ v.swapaxes(-1, -2)
            ds = p * (dp - (p * dp).sum(-1, keepdims=True)) / math.sqrt(HEAD)
            dq = ds @ k
            dk = (ds.swapaxes(-1, -2) @ q).sum(2, keepdims=True)
            parts = merge(rotate(dq, -1)), merge(rotate(dk, -1)), merge(dv)
            return dy + dn(df(np.concatenate(parts, -1)))

        return x + out, backward

    def feed_forward(x, prefix):
        normalized, dn = norm(x, prefix + "ff_norm")
        up, du = linear(normalized, prefix + "ff_up")
        pos = torch.relu(up) if torch else np.maximum(up, 0)
        out, dd = linear(pos * pos, prefix + "ff_down")

        def backward(dy):
            return dy + dn(du(2 * pos * dd(dy)))

        return x + out, backward

    concat = torch.cat if torch else np.concatenate
    inputs = concat((hidden, weights["embed"][tokens]), -1)
    x, project = linear(inputs, "proj_in")
    reverse = []
    for layer in range(LAYERS):
        for block in (attention, feed_forward):
            x, backward = block(x, f"{layer}.")
            reverse.append(backward)
    x, final = norm(x, "final_norm")
    logits, head = linear(x, "embed")
    if torch:
        logp = torch.log_softmax(logits, -1)
        ce = -logp.gather(-1, labels[..., None]).mean()
        kl = torch.nn.functional.kl_div(logp, teacher, reduction="sum") / (b * t)
        loss = alpha * kl + (1 - alpha) * ce
        loss.backward()
        return loss.item(), {name: w.grad for name, w in weights.items() if w.is_leaf}

    shifted = logits - logits.max(-1, keepdims=True)
    logp = shifted - np.log(np.exp(shifted).sum(-1, keepdims=True))
    index = np.arange(b)[:, None], np.arange(t), labels
    ce = -logp[index].mean()
    kl = (teacher * (np.log(np.maximum(teacher, 1e-38)) - logp)).sum() / (b * t)
    delta = np.exp(logp) - alpha * teacher
    delta[index] -= 1 - alpha
    dx = final(head(delta / (b * t)))
    for backward in reversed(reverse):
        dx = backward(dx)
    np.add.at(grads["embed"], tokens, project(dx)[..., hidden.shape[-1]:])
    return float(alpha * kl + (1 - alpha) * ce), grads


def backend(name):
    if name != "numpy":
        try:
            import torch

            return torch
        except ImportError:
            if name == "torch":
                raise
    return None


def train(weights, stream, steps, lr=0.001, clip=1.0, alpha=0.5, engine="auto", *, qat=None):
    """Clipped SGD. Mutate FP32 weights and return the last pre-update loss."""
    if (
        steps < 1
        or not 0 <= alpha <= 1
        or not all(math.isfinite(x) and x > 0 for x in (lr, clip))
    ):
        raise ValueError("invalid training settings")
    torch = backend(engine)
    params = weights
    if torch:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        params = {
            k: torch.tensor(v, device=device, requires_grad=True)
            for k, v in weights.items()
        }
    loss = None
    for step, batch in zip(range(steps), stream):
        if torch:
            for w in params.values():
                w.grad = None
            batch = tuple(torch.as_tensor(x, device=device) for x in batch)
        forward = params
        if qat is not None and step >= steps * 7 // 10:
            # Manual NumPy backward treats fake quantization as identity.
            forward = {key: qat(w, torch) if w.ndim == 2 else w for key, w in params.items()}
        loss, grads = loss_and_grad(forward, batch, alpha, torch)
        if torch:
            grads = {key: w.grad for key, w in params.items()}
        rate = lr * (1 + math.cos(math.pi * step / steps)) / 2
        if not math.isfinite(loss):
            raise ValueError("nonfinite loss")
        if torch:
            torch.nn.utils.clip_grad_norm_(
                list(params.values()), clip, error_if_nonfinite=True
            )
            with torch.no_grad():
                for key, w in params.items():
                    w.add_(grads[key], alpha=-rate)
        else:
            length = math.sqrt(sum(float(np.vdot(g, g)) for g in grads.values()))
            if not math.isfinite(length):
                raise ValueError("nonfinite gradient")
            rate *= clip / max(clip, length)
            for key, w in params.items():
                w -= rate * grads[key]
        del grads
    if loss is None:
        raise ValueError("empty training stream")
    if torch:
        for key, w in params.items():
            weights[key] = w.detach().cpu().numpy()
    return loss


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
            str(here / "tests"), "test_vtcm_drafter_distill.py"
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
