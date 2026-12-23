"""Summarize one MiniCPM5 DualPipe OXE_PF_TRACE. Spans overlap across lanes."""
import argparse
import json
from pathlib import Path


def summarize(trace):
    events = [e for e in trace["traceEvents"] if e["ph"] == "X"]
    hmx = [e for e in events if e["cat"] == "hmx"]
    waves = [e for e in hmx if e["name"].startswith("moe_wave_")]
    if not waves:
        raise ValueError("expected MiniCPM5 DualPipe MoE spans")

    def ms(items, field):
        if not items or any(field not in e["args"] for e in items):
            return None
        return round(sum(e["args"][field] for e in items) / 1000, 3)

    def duration(*prefixes):
        found = [e for e in events if e["name"].startswith(prefixes)]
        return round(sum(e["dur"] for e in found) / 1000, 3) if found else None

    # The timer wraps the HMX dot loop. It includes issue stalls and
    # excludes time outside MoE. It cannot measure whole-chip utilization.
    cycles = sum(e["args"].get("pcycles", 0) for e in waves)
    timed = all(e["args"].get("pcycles", 0) > 0 and "hmx_pcycles" in e["args"]
                for e in waves)
    dot = sum(e["args"].get("hmx_pcycles", 0) for e in waves)
    return {
        "moe_waves": len(waves),
        "dsp_ms": ms(hmx, "dsp_us"),
        "moe_dsp_ms": ms(waves, "dsp_us"),
        "moe_dot_cycle_pct": round(100 * dot / cycles, 2) if timed else None,
        "moe_host_wait_ms": ms(waves, "host_wait_us"),
        # Gap markers duplicate RPC spans. Only use the original events.
        "rpc_gap_ms": ms(hmx, "rpc_gap_us"),
        "attn_out_dsp_ms": ms([e for e in hmx if e["name"].startswith("npu_attn")],
                              "dsp_us"),
        "attn_prep_router_ms": duration("att_prep_", "router_"),
        "moe_pack_unpack_ms": duration("moe_x_fp16", "moe_pack_cold_copy",
                                       "moe_gather_unpack"),
        "finite_scan_within_unpack_ms": duration("moe_finite_scan"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    print(json.dumps(summarize(json.loads(parser.parse_args().trace.read_text())), indent=2))
