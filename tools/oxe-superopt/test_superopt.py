# SPDX-License-Identifier: MIT
import itertools
import json
import platform
import tempfile
import unittest
from pathlib import Path

from superopt import ASM, FLAGS, HERE, generate, portable, run, rank, score, WORKLOAD


class Ordered(unittest.TestCase):
    def test_scorecard(self):
        base = dict.fromkeys(WORKLOAD, 100)
        self.assertEqual(score(dict(zip(WORKLOAD, [1, 2, 3, 4, 5]))), 2.4)
        rows = [
            {"kernel": name, "n": 32, "times": times}
            for name, times in [
                ("baseline", base),
                ("bad", dict(base, B1=1, tail=101)),
                ("b", dict(base, B1=99)),
                ("a", dict(base, B1=99)),
            ]
        ]
        # The final measurement round shuffles the baseline too.
        rows.reverse()
        rank(rows)
        self.assertEqual([r["kernel"] for r in rows], ["a", "b", "baseline", "bad"])
        self.assertEqual(rows[-1]["regressions"], ["tail"])

    def test_recorded_scorecard(self):
        report = json.loads((HERE / "xplus-v3.json").read_text())
        rows = report["results"]
        self.assertEqual(len(rows), 121)
        # The final measurement round shuffles the baseline too.
        rows.reverse()
        rank(rows)
        best = rows[0]
        self.assertEqual(report["winner"], [best["kernel"], best["n"]])
        self.assertFalse(best["regressions"])
        self.assertTrue(all(r["samples"]["B1"] for r in rows))

    def test_schedule(self):
        src = ASM.read_text()
        for u, op in itertools.product((2, 4, 8), ("ldr", "ld1r")):
            kernel = generate(src, u, op, 384)
            self.assertIn(f"sub x3,x3,#{u}", kernel)
            self.assertIn("[x0,#384]", kernel)
            self.assertEqual("ld1r" in kernel, op == "ld1r")
            self.assertNotIn("fmla", kernel)
            self.assertEqual(kernel, generate(kernel, u, op, 384))
            self.assertEqual(
                src.split("// Decode four")[1], kernel.split("// Decode four")[1]
            )

    @unittest.skipUnless(platform.machine() in ("arm64", "aarch64"), "native oracle")
    def test_oracle_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as tmp:
            asm = Path(tmp) / "kernel.S"
            exe = Path(tmp) / "test"
            src = generate(ASM.read_text(), 8, "ldr", 512)
            for good in (True, False):
                asm.write_text(portable(src if good else src.replace("fadd", "fsub")))
                run("clang", *FLAGS, HERE / "oracle.c", asm, "-o", exe)
                if good:
                    run(exe)
                else:
                    import subprocess

                    with self.assertRaises(subprocess.CalledProcessError) as failure:
                        run(exe)
                    self.assertIn("bit mismatch", failure.exception.stderr)


if __name__ == "__main__":
    unittest.main()
