"""Black-box OXE2 checks. Optionally replay the Singularity survey offline."""

import hashlib
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest
import zlib

DRIVER = Path(__file__).with_name("scan_and_compile.py")


def gguf(tensors, shard=None):
    """Minimal v3 fixture. All caller-supplied extents are multiples of 32."""
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), 0 if shard is None else 2))
    if shard is not None:
        for key, value in [(b"split.no", shard), (b"split.count", 2)]:
            header += struct.pack("<Q", len(key)) + key + struct.pack("<IH", 2, value)
    payload = bytearray()
    for name, dims, data in tensors:
        header += struct.pack("<Q", len(name)) + name.encode()
        header += struct.pack("<I", len(dims))
        for d in dims:
            header += struct.pack("<Q", d)
        header += struct.pack("<IQ", 12, len(payload))
        payload += data
    return header + bytes(-len(header) % 32) + payload


def triplet(layer, suffix, gate, up, width, rows, experts=()):
    dims = (width, rows, *experts)
    # Synthetic finite down projection. No down data was in the survey.
    down = bytes.fromhex("003c0000" + "11" * 140) * (len(gate) // 144)
    return [(f"blk.{layer}.ffn_{part}{suffix}.weight", shape, data)
            for part, shape, data in [("gate", dims, gate), ("up", dims, up),
                                      ("down", (rows, width, *experts), down)]]


def replay(survey):
    tensors = []
    for layer in (0, 19, 39):
        gate, up = [b"".join((survey / f"{layer}-{e}-{j}").read_bytes()
                             for e in (0, 63, 127, 255)) for j in range(2)]
        tensors += triplet(layer, "_exps", gate, up, 2048, 512, (4,))
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "survey.gguf"
        src.write_bytes(gguf(tensors))
        output = subprocess.check_output(
            [sys.executable, DRIVER, src, "-o", src.with_suffix(".oxe2")], text=True)
        print(output)
        for field in ("rows=6144", "silent=851", "packed=4", "pair_saved=1937408"):
            if field not in output.split():
                sys.exit(f"missing {field}")


class ImageTest(unittest.TestCase):
    def test_shards_and_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            a, b, out = (Path(tmp) / n for n in ("a", "b", "image"))
            cold = (bytes(4) + bytes([155]) * 140) * 192
            hot = (bytes.fromhex("003c0000") + bytes([17]) * 140) * 64
            data = cold + hot
            tensors = triplet(0, "", data, data, 256, 256)
            tensors += triplet(1, "_shexp", data, data, 256, 256)
            tensors += triplet(1, "_exps", data * 2, data * 2, 256, 256, (2,))
            a.write_bytes(gguf(tensors[:4], 0))
            b.write_bytes(gguf(tensors[4:], 1))

            def run(*args, ok=False):
                p = subprocess.run([sys.executable, DRIVER, *args], text=True, capture_output=True)
                self.assertEqual(p.returncode == 0, ok, p.stderr)
                return p.stdout

            result = run(a, b, "-o", out, ok=True)
            self.assertIn("silent=768 packed=4", result)
            run(a, b, "--verify", out, ok=True)
            original = out.read_bytes()
            self.assertEqual(len(original) % 4096, 0)
            self.assertEqual(original[56:88], hashlib.sha256(original[4096:]).digest())
            self.assertEqual(original[4092:4096], struct.pack("<I", zlib.crc32(original[:4092])))
            run(a, b, "-o", out)
            self.assertEqual(out.read_bytes(), original)
            run(b, a)
            run(a)
            for invalid in (original[:-1], original + b"x", b""):
                out.write_bytes(invalid)
                run(a, b, "--verify", out)
            for offset in (0, 24, 4092, 4096 + 40, 4096 + 64, 8192, len(original) - 1):
                buf = bytearray(original)
                buf[offset] ^= 1
                if offset >= 4096:
                    buf[56:88] = hashlib.sha256(buf[4096:]).digest()
                    struct.pack_into("<I", buf, 4092, zlib.crc32(buf[:4092]))
                out.write_bytes(buf)
                run(a, b, "--verify", out)
            out.write_bytes(original)
            a.write_bytes(a.read_bytes() + b"stale")
            run(a, b, "--verify", out)
            a.write_bytes(gguf(tensors[:2]))
            run(a)
            a.write_bytes(gguf(tensors[:3])[:-1])
            run(a)
            a.write_bytes(gguf([("blk.0.ffn_gate.weight", (2**63, 256), data)]))
            run(a)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--survey":
        replay(Path(sys.argv[2]))
    else:
        unittest.main()
