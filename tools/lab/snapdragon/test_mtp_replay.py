import unittest

from mtp_replay import benchmark, check_replay


class ReplayTest(unittest.TestCase):
    def call(self, path, **body):
        if path == "tokenize":
            return {"tokens": [1, 2, 3]}
        n = body["n_predict"]
        warm = body["cache_prompt"] and self.previous == body["prompt"]
        self.previous = body["prompt"]
        return {
            "content": "",
            "tokens": [7] * n,
            "timings": {
                "mode": "strict",
                "prompt_n": 0 if warm else len(self.previous),
                "cache_n": 828 if warm else 0,
                "predicted_n": n,
                "prompt_per_second": 0,
                "predicted_per_second": 40,
            },
        }

    def test_passes(self):
        rows = list(benchmark(self.call, 3, False))
        self.assertEqual(len(rows), 22)
        for i in range(3):
            window = rows[1 + 7 * i : 8 + 7 * i]
            self.assertEqual({r["iteration"] for r in window}, {i + 1})
            self.assertEqual(
                [r["case"] for r in window],
                ["4096", "16384", "prose", "code", "cold", "warm", "sample"],
            )
            self.assertEqual([r["cache_n"] for r in window], [0] * 5 + [828, 0])

    def test_rotation_keeps_warm_edit_in_session(self):
        sessions = []

        def capture(path, **body):
            if path == "completion":
                sessions.append(body["session"])
            return self.call(path, **body)

        list(benchmark(capture, 3, True, rotate=True))
        self.assertEqual(sessions, ["w2"] + ["w2-1"] * 5 + ["w2-2"] * 5 + ["w2-3"] * 5)

    def test_detect_seeded_drift(self):
        rows = list(benchmark(self.call, 3, True))
        self.assertEqual(list(check_replay(rows)), rows)
        rows[-1]["tokens_sha"] = "changed"
        with self.assertRaisesRegex(ValueError, "sample changed on pass 3"):
            list(check_replay(rows))

    def test_reject_hidden_kv_reuse(self):
        def cached(path, **body):
            result = self.call(path, **body)
            if path == "completion" and body["temperature"]:
                result["timings"]["cache_n"] = 12
            return result

        with self.assertRaisesRegex(ValueError, "reuse for sample"):
            list(benchmark(cached, 1, True))
