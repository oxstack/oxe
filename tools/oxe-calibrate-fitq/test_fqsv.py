import math
import random
import unittest

import fqsv_calibrate as f


class Calibration(unittest.TestCase):
    def test_header(self):
        data = f.pack(2048, 16, 384)
        self.assertEqual(f.unpack(data), (2048, 16, 384))
        for i in range(len(data)):
            with self.assertRaises(ValueError):
                f.unpack(data[:i])
            with self.assertRaises(ValueError):
                f.unpack(data[:i]+bytes([data[i] ^ 1])+data[i+1:])
        with self.assertRaises(ValueError):
            f.unpack(data+b'x')

    def test_spike(self):
        w, h = f.fixture()
        energy = [sum(x*x for x in col) for col in zip(*w)]
        self.assertAlmostEqual(energy[255]/energy[100], 337)
        head = f.fit(w, h)
        self.assertEqual(head.b[0], [(255, 1.)])
        self.assertEqual(head.rows[510][1], 0)
        self.assertGreater(f.energy(h, head.b), .999)
        # A small discriminative feature vanishes under the legacy shared scale.
        row = [0.]*256
        row[0], row[255] = .05, math.sqrt(337)
        self.assertEqual(f.quantize(row, 0)[0], 0)
        split = [row[255]]+[0.]*7+row[:255]+[0.]
        restored = f.rotate(f.quantize(f.rotate(split, 8), 8), 8)
        self.assertAlmostEqual(restored[8], .05)
        self.assertAlmostEqual(restored[0], math.sqrt(337))

    def test_off_diagonal(self):
        modes = f.eigen([[2., -1.], [-1., 2.]])
        self.assertAlmostEqual(modes[0][0], 3.)
        self.assertAlmostEqual(abs(modes[0][1][0]), 2**-.5)

    def test_certificates(self):
        rng = random.Random(17)
        n = 272
        # Dense rows, non-axis FP32 basis and an unrepresented tail.
        b = []
        for i in range(0, 264, 2):
            b.extend([[(i, .6), (i+1, .8)], [(i, -.8), (i+1, .6)]])
        w = [f.checked([rng.uniform(-1, 1) for _ in range(n)], n) for _ in range(16)]
        for row in w:
            row[0] = -1.
        w[1] = w[0].copy()
        w[2] = w[0].copy()
        w[2][-1] = f.fp(w[2][-1]+1e-6)
        head = f.Head(w, b, 8)
        omitted = 0
        for i in range(1000):
            q = [rng.gauss(0, 1) for _ in range(n)]
            if i % 10 == 0:
                q = [float(i % 20 == 0)]+[0.]*(n-1)
            elif i % 10 == 1:
                q = w[0].copy()
                q[-1] = (-1.)**(i//10)*.001
            elif i % 10 == 2:
                q[:264] = [0.]*264
            q = f.checked(q, n)
            best, chosen = head.greedy(q)
            scores = [f.fp(f.dot(row, q)) for row in w]
            self.assertEqual(best, scores.index(max(scores)))
            for j, (_, bound) in enumerate(head.bounds(q)):
                self.assertLessEqual(scores[j], bound)
                if j not in chosen:
                    omitted += 1
                    self.assertLess(scores[j], scores[best])
        self.assertGreater(omitted, 1000)
        for x in [math.nan, math.inf, -math.inf]:
            with self.assertRaises(ValueError):
                head.greedy([x]*n)
        with self.assertRaises(ValueError):
            f.fit([], [[0.]*272])
        self.assertEqual(f.energy([[0.]*n], b), 0.0)
