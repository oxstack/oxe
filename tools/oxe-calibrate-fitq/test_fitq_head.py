# SPDX-License-Identifier: MIT
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

try:
    import numpy as np
    import fitq_head as head
    import oxh2
except ModuleNotFoundError as exc:
    if exc.name != "numpy":
        raise
    np = None


@unittest.skipIf(np is None, "head fitter requires NumPy")
class PackedHead(unittest.TestCase):
    def test_named_curvature(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            output = folder / "curvature.oxh"
            widths = [512, 2048, 4096]
            for k in widths:
                x = np.zeros((3, k), dtype="<f4")
                x[0, :2] = [1, 1]
                x[1, 0] = 2
                np.save(folder / f"layer.{k}.weight.npy", x)
            oxh2.build(folder, output)
            raw = output.read_bytes()
            self.assertEqual(raw[:4], b"OXH2")
            base = 12 + int.from_bytes(raw[4:12], "little")
            header = json.loads(raw[12:base])
            for k in widths:
                entry = header[f"layer.{k}.weight"]
                lo, hi = entry["data_offsets"]
                v = np.frombuffer(raw[base+lo:base+hi], "<f4")
                self.assertEqual(entry["shape"], [k])
                np.testing.assert_allclose(v[:128:2], 8 / (3*128))
                np.testing.assert_allclose(v[1:128:2], 4 / (3*128))
                self.assertFalse(v[128:].any())
            np.save(folder / "invalid.npy", np.zeros((4, 128)))
            with self.assertRaises(ValueError):
                oxh2.build(folder, folder / "bad.oxh")

    def test_decode(self):
        tiles = np.random.default_rng(17).integers(0, 256, (2, 3, 192), dtype="u1")
        expected = np.empty((48, 32), dtype="<f4")
        for k in range(2):
            for n in range(3):
                data = bytes(tiles[k, n])
                words = [int.from_bytes(data[i:i+4], "little") for i in range(0, 64, 4)]
                symbols = b"".join(w.to_bytes(4, "big") for w in words)
                for t in range(64):
                    x = int.from_bytes(bytes(symbols[i] for i in range(t-3, t+1)), "big")
                    for lane in range(4):
                        level = 0
                        for key in (head.K0, head.K1):
                            v = (x * int(key[t % 4]) >> (lane * 8)) & 255
                            level += (v >> 4) + (v & 15)
                        fine = data[64 + 4*(t//2) + lane] >> (4*(t % 2)) & 15
                        expected[16*n + t//4, 16*k + (t % 4)*4 + lane] = (
                            3*level + 4*fine - 120) * head.UNIT
        np.testing.assert_array_equal(head.decode(tiles), expected)

    def test_sidecar(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            n, k = 384, 384
            rng = np.random.default_rng(6)
            data = {
                "bits": rng.bytes(k//8),
                "out_signs": rng.bytes(n//8),
                "s_row": rng.uniform(.01, .02, n).astype("<f4").tobytes(),
                "streams": rng.bytes(n*k*6//8),
            }
            header, body = {}, bytearray()
            for name, part in data.items():
                header[name] = {"data_offsets": [len(body), len(body) + len(part)]}
                body.extend(part)
            raw = json.dumps(header).encode()
            shard = folder / "model.safetensors"
            shard.write_bytes(len(raw).to_bytes(8, "little") + raw + body)
            digest = hashlib.sha256(body[len(data["bits"]):]).digest()
            manifest = {
                "format": "FITQ", "version": 2, "tile_order": "input_major",
                "meta": {
                    "signature": "0" * 64,
                    "shards": [{"file": shard.name, "data_offset": len(raw)+8,
                                "bytes": shard.stat().st_size}],
                    "tensor_sha256": {head.HEAD: digest.hex(),
                                      "sign": hashlib.sha256(data["bits"]).hexdigest()},
                },
                "tensors": {
                    "sign": {"parts": {"bits": "bits"}, "shard": 0},
                    head.HEAD: {"code": "fq6", "kind": "packed", "tile_order": "input_major",
                                "shard": 0, "rot_in": 128, "rot_out": 128, "sign_in": "sign",
                                "shape": [n, k], "parts": {s: s for s in data if s != "bits"}},
                },
            }
            raw = json.dumps(manifest, separators=(",", ":")).encode()
            (folder / "fitq_manifest.json").write_bytes(
                raw.replace(b"0"*64, hashlib.sha256(raw).hexdigest().encode()))
            hidden = folder / "hidden.f32"
            rng.normal(size=(64, k)).astype("<f4").tofile(hidden)
            results = []
            for calibration in (None, hidden):
                out = folder / "lm_head.svd256.fqsv"
                head.build(folder, out, calibration)
                raw = out.read_bytes()
                self.assertEqual(raw[:40], b"FQSV2562" + digest)
                self.assertEqual(raw[40:72], hashlib.sha256(raw[72:]).digest())
                self.assertEqual(int.from_bytes(raw[72:76], "little"), 256)
                self.assertEqual(len(raw), 76 + 264*k*4 + n*(4 + 18 + 256) + 32)
                b = np.frombuffer(raw, "<f4", 264*k, 76).reshape(264, k)
                np.testing.assert_allclose(b @ b.T, np.eye(264), atol=1e-5)
                results.append(raw)
                out.unlink()
            self.assertNotEqual(*results)
            hidden.write_bytes(b"X")
            with self.assertRaises(ValueError):
                head.build(folder, out, hidden)
            self.assertFalse(out.exists())
            with shard.open("r+b") as f:
                f.seek(-1, 2)
                f.write(bytes([body[-1] ^ 1]))
            with self.assertRaisesRegex(ValueError, "checksum"):
                head.load(folder)


if __name__ == "__main__":
    unittest.main()
