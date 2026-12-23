import unittest

from minicpm_trace import summarize


class DualPipeTrace(unittest.TestCase):
    def test_nested_spans_and_overlapping_clocks(self):
        def event(name, duration, cat="cpu", **args):
            return dict(ph="X", name=name, dur=duration, cat=cat, args=args)

        wave = event("moe_wave_uA", 1300, "hmx", dsp_us=1200, rpc_gap_us=100,
                     host_wait_us=20, pcycles=300, hmx_pcycles=60)
        events = [wave, event("moe_gather_unpack", 1000),
                  event("moe_finite_scan", 300), event("rpc_gap", 100)]
        result = summarize(dict(traceEvents=events))
        self.assertEqual(result["rpc_gap_ms"], 0.1)
        self.assertEqual(result["moe_host_wait_ms"], 0.02)
        self.assertEqual(result["moe_dot_cycle_pct"], 20)
        self.assertEqual(result["moe_pack_unpack_ms"], 1)
        self.assertEqual(result["finite_scan_within_unpack_ms"], 0.3)
        del wave["args"]["pcycles"]
        self.assertIsNone(summarize(dict(traceEvents=events))["moe_dot_cycle_pct"])

    def test_rejects_unrelated_trace(self):
        with self.assertRaises(ValueError):
            summarize(dict(traceEvents=[dict(ph="M")]))
