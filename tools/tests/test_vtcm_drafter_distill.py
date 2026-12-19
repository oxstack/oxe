import io
import json
import struct
import unittest
from unittest.mock import patch

import numpy as np

from tools import vtcm_drafter_distill as vd

IDS = np.arange(vd.V) + 100


def synthetic(n=6):
    rng = np.random.default_rng(123)
    for i in range(n):
        prev = 100 + i % 3
        nxt = 100 + (i + 1) % 3
        yield (rng.standard_normal(vd.H).tolist(), prev, nxt, [nxt, 107, 1], [3, 2, 9])


def json_stream(n=6):
    return io.BytesIO(
        b"".join(
            json.dumps(dict(zip(vd.FIELDS, row))).encode() + b"\n"
            for row in synthetic(n)
        )
    )


class Distillation(unittest.TestCase):
    def test_stream_step(self):
        stream = json_stream()
        w = vd.initialize()
        with (
            patch("builtins.open", side_effect=AssertionError("file I/O")),
            patch("tempfile.mkstemp", side_effect=AssertionError("temp file")),
        ):
            batch = next(vd.batches(vd.records(stream), IDS, 2, 3))
            np.testing.assert_array_equal(batch[1], [[0, 1, 2]] * 2)
            self.assertAlmostEqual(batch[3][0, 0, 1], 1 / (1 + np.exp(-1)), places=6)
            before = vd.train(w, [batch], 1, engine="numpy")
            after, grads = vd.loss_and_grad(w, batch)
            self.assertLess(after, before)
            self.assertEqual(grads.keys(), w.keys())
            for key in w:
                self.assertGreater(np.linalg.norm(grads[key]), 0, key)
                self.assertEqual(w[key].dtype, np.float32)

    def test_causal_attention(self):
        # A change to the first label changes CE by the same amount
        # regardless of the hidden states of later positions.
        w = vd.initialize()
        batch = next(vd.batches(synthetic(3), IDS, 1, 3))
        hidden, tokens, labels, teacher = batch

        def difference():
            other = labels.copy()
            other[0, 0] = 42
            loss, _ = vd.loss_and_grad(w, batch, 0)
            changed, _ = vd.loss_and_grad(w, (hidden, tokens, other, teacher), 0)
            return changed - loss

        delta = difference()
        self.assertGreater(abs(delta), 1e-4)
        hidden[:, 1:] *= -1
        self.assertAlmostEqual(delta, difference(), places=5)

    def test_torch_matches_numpy(self):
        torch = vd.backend("auto")
        if not torch:
            self.skipTest("optional torch unavailable")
        batch = next(vd.batches(synthetic(), IDS, 2, 3))
        w = vd.initialize()
        expected, grads = vd.loss_and_grad(w, batch, 0.3)
        params = {k: torch.tensor(v, requires_grad=True) for k, v in w.items()}
        actual, native = vd.loss_and_grad(
            params, tuple(map(torch.as_tensor, batch)), 0.3, torch
        )
        self.assertAlmostEqual(expected, actual, places=4)
        for key in grads:
            np.testing.assert_allclose(
                native[key].numpy(), grads[key], atol=2e-5, rtol=1e-3, err_msg=key
            )
        before = vd.train(w, [batch], 1)
        self.assertLess(vd.loss_and_grad(w, batch)[0], before)

    def test_binary_and_bounded_reads(self):
        stream = io.BytesIO()
        for h, prev, nxt, top, logits in synthetic(4):
            stream.write(struct.pack("<3072f3I3I3f", *h, prev, nxt, 3, *top, *logits))
        stream.seek(0)
        binary = vd.batches(vd.records(stream, True), IDS, 1, 2)
        first = next(binary)
        self.assertEqual(stream.tell(), len(stream.getvalue()) // 2)
        for a, b in zip(first, next(vd.batches(vd.records(json_stream(2)), IDS, 1, 2))):
            np.testing.assert_array_equal(a, b)
        with self.assertRaises(ValueError):
            list(vd.records(io.BytesIO(stream.getvalue()[:-1]), True))
        with self.assertRaises(ValueError):
            next(vd.records(io.BytesIO(b" " * (vd.MAX_RECORD + 1))))
        with self.assertRaises(ValueError):
            list(vd.batches(synthetic(2), IDS, 1, 3))
        with self.assertRaises(ValueError):
            list(vd.batches(list(synthetic(1)) * 2, IDS, 1, 2))
        self.assertEqual(
            next(vd.batches(synthetic(1), IDS, 4, 1))[0].shape, (1, 1, vd.H)
        )

    def test_schedule_and_clipping(self):
        w = {"x": np.zeros(2, np.float32)}
        with patch.object(
            vd, "loss_and_grad", return_value=(1, {"x": np.array([3.0, 4.0])})
        ):
            vd.train(w, iter([None] * 3), 2, lr=1, clip=1, engine="numpy")
        np.testing.assert_allclose(w["x"], [-0.9, -1.2])


class Pack(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.w = vd.initialize()
        cls.w["embed"][0] = 0
        cls.blob = vd.export_pack(cls.w, IDS)

    def test_sizes_and_roundtrip(self):
        self.assertEqual(sum(self.w[k].size for k in vd.SHAPES), 6_832_128)
        self.assertEqual(sum(w.size for w in self.w.values()), 6_834_048)
        self.assertEqual(vd.PACKED_BYTES, 6_885_888)
        self.assertEqual(len(self.blob), 128 + 8192 * 4 + 6_885_888 + 5 * 384 * 4)
        self.assertEqual(self.blob[:12], b"OXVD01\0\0\1\0\0\0")
        restored, ids = vd.verify_pack(self.blob, self.w, min_cos=0.9995)
        np.testing.assert_array_equal(ids, IDS)
        for key in vd.NORMS:
            np.testing.assert_array_equal(restored[key], self.w[key])
        np.testing.assert_array_equal(restored["embed"][0], 0)
        print(
            "minimum matrix cosine",
            min(vd.cosine(self.w[k], restored[k]) for k in vd.SHAPES),
        )

    def test_hvx_order(self):
        w = np.arange(64 * 8, dtype=np.float32).reshape(64, 8) % 253 - 126
        w[:, 7] = 127
        w[0, :4] = [-127, -0.5, 1.5, 127]
        scales = np.arange(1, 65, dtype=np.float32)
        packed = vd.pack_matrix(w * scales[:, None])
        self.assertEqual(packed[:4], bytes([1, 128, 130, 255]))
        expected = bytes(
            round(float(w[r, c])) + 128
            for row in (0, 32)
            for col in (0, 4)
            for r in range(row, row + 32)
            for c in range(col, col + 4)
        )
        self.assertEqual(packed, expected + scales.astype("<f4").tobytes())

    def test_checksum_and_rejections(self):
        self.assertEqual(vd.fnv32(b"foobar"), 0xBF9CF968)
        self.assertEqual(
            struct.unpack_from("<I", self.blob, 64)[0],
            vd.fnv32(self.blob[vd.HEADER_BYTES :]),
        )
        for offset in (0, 8, 20, 64, 128, -1):
            broken = bytearray(self.blob)
            broken[offset] ^= 1
            with self.assertRaises(ValueError, msg=str(offset)):
                vd.verify_pack(broken)
        for broken in (self.blob[:-1], self.blob + b"x"):
            with self.assertRaises(ValueError):
                vd.verify_pack(broken)
        with self.assertRaisesRegex(ValueError, "poor reconstruction"):
            vd.verify_pack(self.blob, dict(self.w, proj_in=-self.w["proj_in"]))
