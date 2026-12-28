# SPDX-License-Identifier: MIT
import copy
import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tools.bench import v011_qual as q


class Qualification(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(chip="Apple M2", family="MiniCPM5", ram=16,
                                    model_hash="a" * 64, binary_hash="b" * 64)
        self.response = dict(tokens=[3, 4], content=json.dumps(dict(sum=21, sorted=[2, 4, 6, 9],
            reason="The number two is smaller than every other value in the list.")),
            timings=dict(prompt_n=2, predicted_n=2, cache_n=0, predicted_per_second=12, prompt_per_second=48))
        self.props = {"fitq2_attached": False, "fitq_scalar_fallbacks": 0, "speculative": {"fallback": None}}

    def row(self, mode):
        response = copy.deepcopy(self.response)
        response["timings"]["draft_n"] = int(mode != "plain")
        return q.measure(mode, [1, 2], response, self.props, 57)

    def test_abba_and_receipts(self):
        self.assertEqual(q.ORDER[:4], ("plain", "strict", "strict", "plain"))
        rows = list(map(self.row, q.ORDER))
        for chip in q.CHIPS:
            self.args.chip = chip
            md, result = q.receipt(self.args, rows, 0)
            self.assertIn(chip, md)
            self.assertEqual(len(json.loads(result)["charts"]), 2)
            self.assertNotIn("smaller", result)
        rows[1]["sha256"] = "0" * 64
        with self.assertRaises(ValueError):
            q.receipt(self.args, rows, 0)

    def test_restore_error_label_never_echoes_server_details(self):
        with patch.object(q.http.client, "HTTPConnection") as http:
            reply = http.return_value.getresponse.return_value
            reply.status = 500
            for message, expected in [
                    ("cannot restore original NPU prefill backend", "HTTP 500 (NPU prefill restore failed)"),
                    ("unrelated failure", "HTTP 500")]:
                reply.read.return_value = json.dumps(
                    dict(error=dict(message=message, detail="private diagnostic"))).encode()
                with self.assertRaises(q.GateFailure) as exc:
                    q.request(12345, "/completion", {})
                self.assertEqual(str(exc.exception), expected)
                reply.read.assert_called_with(4096)

    def test_scheduler_profile_uses_only_persistent_threads(self):
        before = {"gone": (100, 100), "a": (1, 2), "b": (3, 4)}
        after = {"a": (1000001, 2000002), "b": (500003, 1000004), "new": (90, 90)}
        self.assertEqual(q.scheduler_delta(before, after), dict(cpu_ms=1.5, runnable_wait_ms=3))
        with self.assertRaises(q.GateFailure):
            q.scheduler_delta(before, {})
        after["b"] = (0, 4)
        with self.assertRaises(q.GateFailure):
            q.scheduler_delta(before, after)

    def test_drift_and_missing_drafts(self):
        rows = list(map(self.row, q.ORDER))
        for row in rows:
            row["drafted"] = 0
        with self.assertRaises(ValueError):
            q.receipt(self.args, rows, 0)
        for row in rows:
            row["drafted"] = 1
        rows[-1]["promptSha256"] = "0" * 64
        with self.assertRaises(ValueError):
            q.receipt(self.args, rows, 0)

    def test_quality(self):
        for content in ("invalid", "{}", self.response["content"].replace("21", "22"),
                        self.response["content"].replace("The number", "bad " * 24)):
            with self.assertRaises(ValueError):
                q.quality(content)

    def test_privacy(self):
        with patch.object(q.socket, "gethostname", return_value="localbox"), \
             patch.object(q.getpass, "getuser", return_value="localuser"):
            for bad in ("localbox", "localuser", "host.invalid", "ABC123456XYZ", "/data/test", "u@v"):
                with self.assertRaises(ValueError):
                    q.scan(bad)

    def test_counters_and_cache(self):
        for value in (False, 1, None):
            self.props["fitq_scalar_fallbacks"] = value
            with self.assertRaises(ValueError):
                self.row("turbo")
        self.props["fitq_scalar_fallbacks"] = 0
        self.response["timings"]["cache_n"] = 1
        with self.assertRaises(ValueError):
            self.row("fast")

    def test_swap(self):
        def read(path):
            return "0::/unit" if path.name == "cgroup" else "max"
        with patch.object(q.Path, "read_text", read), patch.object(q.Path, "is_file", return_value=True):
            with self.assertRaises(ValueError):
                q.swap_limit()
        with patch.object(q.Path, "read_text", lambda p: "0::/unit" if p.name == "cgroup" else "0"):
            self.assertEqual(q.swap_limit(), 0)

    def test_sessions_are_disjoint_and_terminated(self):
        import tempfile
        homes = []

        def observe(port, route, body=None):
            if route == "/props":
                return dict(self.props, model_alias="qual")
            if route == "/apply-template":
                return {"tokens": [1, 2]}
            self.assertFalse(body["cache_prompt"])
            self.assertEqual(body["oxe_mode"], "strict")
            return self.response

        with tempfile.TemporaryDirectory(dir=".") as root, \
             patch.object(q, "temperature", return_value=60), \
             patch.object(q, "request", side_effect=observe), \
             patch.object(q.subprocess, "Popen") as launch:
            self.args.out = root
            self.args.server = "oxe-server"
            self.args.model = "fixture"
            self.args.server_args = []
            self.args.sensor = None
            launch.return_value.poll.return_value = None
            for _ in range(2):
                q.arm(self.args, "plain")
                homes.append(launch.call_args.kwargs["env"]["HOME"])
                self.assertFalse(q.Path(homes[-1]).exists())
            self.assertNotEqual(*homes)
            self.assertEqual(launch.return_value.terminate.call_count, 2)
            self.assertEqual(launch.return_value.wait.call_count, 2)
