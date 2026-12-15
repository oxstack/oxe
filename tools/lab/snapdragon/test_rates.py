import unittest

from bench import check_rates


class Qwen4Rates(unittest.TestCase):
    def test_median_gates(self):
        rows = [
            {
                "mode": mode,
                "case": case,
                "timings": {"predicted_per_second": rate},
            }
            for mode, case, good, bad in (
                ("plain", "edit_warm", 31.5, 19.5),
                ("strict", "edit_cold", 124.8, 35.8),
                ("strict", "edit_warm", 139.5, 32.8),
            )
            for rate in (bad, good, good)
        ]
        self.assertEqual(list(check_rates(rows)), [])
        for i in range(0, len(rows), 3):
            rows[i + 1] = rows[i]
        self.assertEqual(len(list(check_rates(rows))), 3)
        with self.assertRaises(ValueError):
            list(check_rates(rows[:-1]))
