"""Summarize the final OXE_IMAGE_PROFILE=1 warm decode on standard input."""

import json
import re
import sys

FIELDS = ("device", "host_pack", "rpc_wait", "host_unpack", "groupnorm_silu", "weight_pack")


def summarize(log):
    log = log.rsplit("cold_us=", 1)[-1]
    fields = [dict(re.findall(r"(\w+)=(\w+)", line))
              for line in log.splitlines() if line.startswith("vae_hmx ")]
    total = re.findall(r"^image vae_us=(\d+)", log, re.M)
    if not fields or len(total) != 1:
        raise ValueError("expected a single profiled HMX decode after warmup")

    def stage(name, count=1):
        values = re.findall(r"^image vae_" + name + r"_us=(\d+)", log, re.M)
        if len(values) != count:
            raise ValueError(f"missing or repeated stage {name} (exclude paired runs)")
        return sum(map(int, values))

    def subtotal(rows):
        return {name: sum(int(row[name + "_us"]) for row in rows) for name in FIELDS}

    # The upsample stage includes its RPCs. Only include its remaining host
    # work here, leaving all DSP time in one column.
    up = [r for r in fields if r.get("factor") == "2"]
    buckets = subtotal([r for r in fields if r not in up])
    up_device = subtotal(up)["device"]
    buckets["device"] += up_device
    buckets["upsample"] = stage(r"up_level\d+_upsample_conv", 3) - up_device
    buckets["mid_attn"] = stage("mid_attn")
    if "image vae_norm_out_us=" in log:
        buckets["norm_out"] = stage("norm_out")
        buckets["conv_out"] = stage("conv_out")
    else:
        buckets["norm_and_conv_out"] = stage(r"norm_out\+conv_out")
    for name in ("conv", "shortcut"):
        values = re.findall(r"^vae_transition " + name + r"_us=(\d+)", log, re.M)
        if values:
            buckets["transition_" + name] = sum(map(int, values))
    buckets["other"] = int(total[0]) - sum(buckets.values())
    if min(buckets.values()) < 0:
        raise ValueError("overlapping profile intervals")
    operations = {}
    for kind in ("Same", "Reduce", "Shortcut", "Folded", "Norm", "NormResidual", "NormStats", "ResAct", "Up2xPhase"):
        rows = [r for r in fields if r.get("kind") == kind]
        if rows:
            operations[kind] = {
                "calls": len(rows),
                "device_ms": subtotal(rows)["device"] / 1000,
                "wall_ms": sum(int(row["total_us"]) for row in rows) / 1000,
            }
    return {"operations": operations, "vae_ms": int(total[0]) / 1000, "convolutions": len(fields),
            "upsample_convolutions": len(up),
            "exclusive_ms": {k: v / 1000 for k, v in buckets.items()},
            "upsample_detail_ms": {k: v / 1000 for k, v in subtotal(up).items()}}


if __name__ == "__main__":
    print(json.dumps(summarize(sys.stdin.read()), indent=2))
