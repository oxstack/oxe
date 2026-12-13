#!/usr/bin/env python3
"""Check packed signed arithmetic and the shipping OXE attention modules."""
import itertools
from pathlib import Path
import random
import re
import struct
import subprocess
import unittest

ROOT = Path(__file__).resolve().parents[2]
MASK = 0xFFFFFFFF
LO, HI = -(1 << 31), (1 << 31) - 1


def corrected(a, w, initial=0, saturating=False):
    # Emulate the two mixed half-dots, including padding of a partial word.
    acc = initial - 128 * sum(w)
    for i in range(0, len(a), 4):
        word = int.from_bytes(bytes(x & 255 for x in a[i:i+4]), "little")
        biased = (word ^ 0x80808080).to_bytes(4, "little")
        weight = w[i:i+4] + [0] * max(0, i + 4 - len(w))
        for j in (0, 2):
            acc += biased[j] * weight[j] + biased[j+1] * weight[j+1]
        if saturating:
            acc = min(HI, max(LO, acc))
        else:
            acc &= MASK
    return (acc + (1 << 31)) % (1 << 32) - (1 << 31)


def disassemble(path, name):
    src = (ROOT / path).read_text()
    body = src.split(f"const {name}: &[u32] = &[", 1)[1].split("];", 1)[0]
    binary = b"".join(struct.pack("<I", int(v, 16))
                      for v in re.findall(r"0x[0-9a-fA-F]+", body))
    subprocess.run(["spirv-val", "--target-env", "vulkan1.3", "-"],
                   input=binary, check=True)
    return subprocess.check_output(["spirv-dis", "-"], input=binary).decode()


class SignedDot(unittest.TestCase):
    def test_all_byte_pairs(self):
        for a, w in itertools.product(range(-128, 128), repeat=2):
            self.assertEqual(corrected([a], [w]), a * w)

    def test_blocks_tails_and_accumulators(self):
        rng = random.Random(81)
        for n in (*range(66), 128, 262147):
            rows = [[-128] * n, [127] * n, [rng.randrange(-128, 128) for _ in range(n)]]
            for a, w in itertools.product(rows, repeat=2):
                dot = sum(x * y for x, y in zip(a, w))
                if n <= 128:
                    # Bounded Q8 chains cannot hit either saturation limit.
                    self.assertEqual(corrected(a, w, saturating=True), dot)
                accumulators = (LO, LO + 1, 0, HI - 1, HI) if n <= 128 else (0,)
                for acc in accumulators:
                    self.assertEqual(corrected(a, w, acc) & MASK, (dot + acc) & MASK)
        # Clamping before applying the correction loses the bias at INT_MAX.
        self.assertNotEqual(min(HI, HI + 128) - 128, HI + corrected([0], [1]))

    def test_attention_spirv(self):
        model = "crates/model/src/vk_attn.rs"
        qsa = "crates/qwen4exp/src/vk_qsa.rs"
        quant = disassemble(model, "VK_ATTN_Q8_Q14_QUANT_SPV")
        self.assertRegex(quant, r"OpIMul %int .*%int_n128")
        for path, name in (
            (model, "VK_ATTN_Q8_DP4A_SPV"),
            (model, "VK_ATTN_Q8_DP4A_GQA6_SPV"),
            (qsa, "VK_QSA_DP4A_SPV"),
            (qsa, "VK_QSA_SPARSE_SPV"),
        ):
            with self.subTest(shader=name):
                asm = disassemble(path, name)
                self.assertNotIn("OpSDot", asm)
                self.assertRegex(asm, r"OpSUDotAccSat .* PackedVectorFormat4x8Bit")
                self.assertIn("OpBitwiseXor %v4uint", asm)
                self.assertIn("OpConstant %uint 2155905152", asm)
                if path == qsa:
                    self.assertRegex(asm, r"Op[IF]Mul .*%\w+_n128")


if __name__ == "__main__":
    unittest.main()
