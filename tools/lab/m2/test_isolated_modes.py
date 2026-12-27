import signal
import unittest
from unittest.mock import Mock, call, patch

import isolated_modes as lab


class ThermalGuard(unittest.TestCase):
    def setUp(self):
        self.server = Mock()
        self.server.poll.return_value = None
        self.resume = [call(signal.SIGSTOP), call(signal.SIGCONT)]

    def monitor(self, *readings):
        shutdown = Mock()
        shutdown.wait.side_effect = [False] * (len(readings) - 1) + [True]
        with patch.object(lab, "temperature", side_effect=readings), patch("sys.stderr"):
            lab.guard_temperature(self.server, shutdown)

    def test_below_limit(self):
        self.monitor(58500, 88499)
        self.server.send_signal.assert_not_called()
        self.server.terminate.assert_not_called()

    def test_resume_after_cooling_still_invalidates_arm(self):
        with self.assertRaisesRegex(RuntimeError, "discard"):
            self.monitor(88500, 88501, 67501, 67500, 88500, 67500)
        self.assertEqual(self.server.send_signal.call_args_list, self.resume * 2)
        self.server.terminate.assert_not_called()

    def test_shutdown_releases_suspended_server(self):
        with self.assertRaisesRegex(RuntimeError, "discard"):
            self.monitor(88500, 80000)
        self.assertEqual(self.server.send_signal.call_args_list, self.resume)

    def test_failed_sensor_releases_suspended_server(self):
        with self.assertRaises(OSError):
            self.monitor(88500, OSError("sensor unavailable"))
        self.assertEqual(self.server.send_signal.call_args_list, self.resume)
        self.server.terminate.assert_called_once()

    def test_scope_limits_before_startup(self):
        with patch.object(lab.Path, "read_text", side_effect=["0::/lab", "max"]):
            with self.assertRaisesRegex(RuntimeError, "MemorySwapMax"):
                lab.admit_process(True)
        for quota in ["max 100000", "640000 200000", FileNotFoundError()]:
            with patch.object(lab.Path, "read_text", side_effect=["0::/lab", "0", quota]):
                with self.assertRaisesRegex(RuntimeError, "CPUQuota"):
                    lab.admit_process(True)
        with patch.object(lab.Path, "read_text", side_effect=["0::/lab", "0", "640000 100000"]), \
                patch.object(lab, "temperature", side_effect=[58501, 58500]), \
                patch.object(lab.time, "sleep") as sleep:
            lab.admit_process(True)
            sleep.assert_called_once_with(0.5)
