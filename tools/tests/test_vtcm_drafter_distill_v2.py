import shutil
import subprocess
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tools import vtcm_drafter_distill_v2 as vd


class Int4(unittest.TestCase):
    def test_round_trip(self):
        weights = vd.initialize()
        blob = vd.export_pack(weights, np.arange(vd.V))
        self.assertEqual(len(blob), 128 + 51200 + 6350848)
        recovered, _ = vd.verify_pack(blob, weights)
        for name in vd.SHAPES:
            np.testing.assert_array_equal(
                vd.fake_quant(weights[name], None), recovered[name]
            )
        with self.assertRaises(ValueError):
            vd.verify_pack(blob[:-1] + bytes([blob[-1] ^ 1]))

    def test_nibbles(self):
        w = np.zeros((32, 32), dtype="f4")
        w[0, :2] = [-7, 7]
        self.assertEqual(vd.pack_matrix(w)[:2], bytes([0xf1, 0x88]))

    def test_qat(self):
        weights = vd.initialize()
        record = ([0.1] * vd.H, 1, 2, [2, 3], [1., 0.])
        batch = next(vd.batches(iter([record]), np.arange(vd.V), 1, 1))
        with patch.object(vd, "fake_quant", wraps=vd.fake_quant) as quant:
            loss = vd.train(weights, [batch], 1, engine="numpy")
            self.assertTrue(np.isfinite(loss))
            self.assertEqual(quant.call_count, len(vd.SHAPES))

    @unittest.skipUnless(shutil.which("cc"), "requires a C11 compiler")
    def test_dsp_validator(self):
        root = Path(__file__).resolve().parents[2]
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "check"
            subprocess.run(
                [
                    "cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                    "-I", root / "npu/oxn/common",
                    root / "tools/tests/vtcm_draft_v2_check.c", "-o", binary,
                ],
                check=True,
            )
            blob = vd.export_pack(vd.initialize(), range(vd.V))
            subprocess.run([binary], input=blob, check=True)
