"""Small signed checkpoints. Independent wire writer, no external packages."""
import copy
import hashlib
import json
import random
import struct
import sys
from pathlib import Path


def dump(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":")).encode()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def align(n, step):
    return (n + step - 1) // step * step


folder = Path(sys.argv[1])
v2 = sys.argv[2] == "2"
rng = random.Random(42)
meta = dict(snapshot="2.0" if v2 else "1.0", tensor_sha256={},
            names=dict(head="lm_head.weight", embedding="embed_tokens.weight",
                       experts="experts", layers="layers"))
records = {}
root = dict(format="FITQ", version=2 if v2 else 1, tensors=records, meta=meta)
body = bytearray()
header = {"__metadata__": dict(format="fitq", version="2.0", tile_order="input_major",
                               manifest="fitq_manifest.json")}


def append(key, dtype, shape, data):
    start = len(body)
    body.extend(data)
    header[key] = dict(dtype=dtype, shape=shape, data_offsets=[start, len(body)])


def pad(count):
    if count:
        append(f"__fitq_pad_{len(header)}", "U8", [count], bytes(count))


def add(name, record, parts):
    record.update(parts={}, layer=0, role="core")
    raw = bytearray()
    for key, (dtype, shape, data) in sorted(parts.items()):
        raw.extend(data)
        if v2:
            pad(-len(body) % 256)
            part = f"{name}.{key}"
            append(part, dtype, shape, data)
            record["shard"] = 0
            record["parts"][key] = part
        else:
            body.extend(bytes(-len(body) % 64))
            record["parts"][key] = [len(body), len(data)]
            body.extend(data)
    records[name] = record
    meta["tensor_sha256"][name] = sha(raw)


codes = [("fq2p5", 10), ("fq3p5", 14), ("fq6", 24)] if v2 else [("t3", 12), ("t6", 24)]
aliases = {"output.weight": "lm_head.weight", "tok_embeddings.weight": "embed_tokens.weight"}
specs = [(aliases.get(name, name), n, k, kind) for name, n, k, kind in json.load(sys.stdin)]
# Frozen records, including sign vectors, occupy physical name order.
for k in sorted({k for _, n, k, kind in specs if kind == "matrix" and n % 16 == 0}, key=str):
    add(f"!group{k}", dict(kind="signs", n=k, shape=[k], block=128),
        {"bits": ("U32", [k//32], rng.randbytes(k//8))})
for i, (name, n, k, kind) in enumerate(sorted(specs)):
    shape = [k] if kind == "vector" else [n, k]
    if kind == "embedding":
        if not v2:
            add(name, dict(kind="packedrow", shape=shape, code="t3", effort="1", unit=0.015625,
                           centre=126.35546875, L=32, V=4, kS=12),
                {"scale": ("F16", [n], struct.pack("<e", 0.0625)*n),
                 "streams": ("U32", [n, k*3//32], rng.randbytes(n*k*3//8))})
            continue
    if kind != "matrix" or n % 16:
        values = [1.0] * (n * k) if kind == "vector" else [rng.uniform(-0.15, 0.15) for _ in range(n*k)]
        data = struct.pack(f"<{n*k}f", *values)
        add(name, dict(kind="exact", dtype="F32", shape=shape), {"data": ("F32", shape, data)})
        continue
    sign = f"!group{k}"
    code, bits = codes[i % len(codes)]
    rec = dict(kind="packed", shape=shape, code=code, effort="1", sign_in=sign,
               rot_in=128, rot_out=128 if n % 128 == 0 else 1)
    if v2:
        rec.update(tile_order="input_major")
    else:
        rec.update(centre=126.35546875 if bits == 12 else 112.5, L=32, V=4, kS=bits, unit=0.015625)
    dims = [k//16, n//16] if v2 else [n//16, k//16]
    parts = {"streams": ("U32", dims + [bits*2], rng.randbytes(n*k*bits//32)),
             "s_row": ("F32" if v2 else "F16", [n], struct.pack("<f" if v2 else "<e", 0.0625)*n)}
    if rec["rot_out"] == 128:
        parts["out_signs"] = ("U32", [n//32], rng.randbytes(n//8))
    add(name, rec, parts)

if v2:
    root["tile_order"] = "input_major"
    base = align(8 + len(dump(header)) + 256, 16384)
    pad(-len(body) % 16384)
    data = struct.pack("<Q", base-8) + dump(header).ljust(base-8) + body
    (folder / "text.safetensors").write_bytes(data)
    meta["shards"] = [dict(file="text.safetensors", bytes=len(data), data_offset=base, sha256=sha(data)),
                      dict(file="vision.safetensors", bytes=16384, data_offset=256, sha256="0"*64)]
    records["vision"] = dict(kind="exact", shape=[1], dtype="U8", layer=-1, role="vision",
                             parts=dict(data="vision"), shard=1)
    meta["tensor_sha256"]["vision"] = sha(b"x")
identity = copy.deepcopy(records)
if v2:
    for record in identity.values():
        del record["shard"], record["parts"]
meta["weights_sha256"] = sha(dump(dict(tensors=identity, tensor_sha256=meta["tensor_sha256"])))
meta["signature"] = "0" * 64
meta["signature"] = sha(dump(root))
if v2:
    (folder / "fitq_manifest.json").write_bytes(dump(root))
else:
    h = align(16 + len(dump(root)), 64) - 16
    (folder / "text.fitq").write_bytes(b"FITQ\x01\0\0\0" + struct.pack("<Q", h) + dump(root).ljust(h) + body)
