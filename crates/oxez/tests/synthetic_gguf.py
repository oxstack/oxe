"""Emit the reproducible mixed GGUF census workload to stdout."""

import random
import struct
import sys

TENSORS = [
    ("Q4_K", 12, 256, 144, 2),
    ("Q6_K", 14, 256, 210, 8),
    ("Q8_0", 8, 32, 34, 23),
]
BLOCKS = 65536
PAGE = 2048


def fixture(dst):
    rng = random.Random(42)
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(TENSORS), 0))
    offset = 0
    for name, kind, count, size, _ in TENSORS:
        header.extend(struct.pack("<Q", len(name)) + name.encode())
        header.extend(struct.pack("<IQQIQ", 2, count, BLOCKS, kind, offset))
        offset += BLOCKS * size
    dst.write(header + bytes(-len(header) % 32))

    for _, kind, count, size, sigma in TENSORS:
        buf = bytearray()
        for _ in range(PAGE):
            codes = [
                max(-128, min(127, round(rng.gauss(0, sigma)))) for _ in range(count)
            ]
            if kind == 12:
                q = [max(0, min(15, x + 8)) for x in codes]
                buf.extend(bytes.fromhex("00300030") + rng.randbytes(12))
                buf.extend(a | (b << 4) for a, b in zip(q[::2], q[1::2]))
            elif kind == 14:
                q = [max(0, min(63, x + 32)) for x in codes]
                buf.extend((a & 15) | ((b & 15) << 4) for a, b in zip(q[::2], q[1::2]))
                for k in range(0, 256, 4):
                    buf.append(sum((v >> 4) << (2 * j) for j, v in enumerate(q[k:k+4])))
                buf.extend(rng.randbytes(16) + bytes.fromhex("0030"))
            else:
                buf.extend(bytes.fromhex("0030"))
                buf.extend(x & 255 for x in codes)
        assert len(buf) == PAGE * size
        for _ in range(BLOCKS // PAGE):
            dst.write(buf)


if __name__ == "__main__":
    fixture(sys.stdout.buffer)
