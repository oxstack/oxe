"""Run the MiniCPM5 narrow routed-branch gate with a mini-gemv metal_moe binary."""

import argparse
import statistics

from mini_abba import packed_bytes, probe


def measure(binary, checkpoint, layer, rows, runs):
    times = []
    reference = None
    for _ in range(runs):
        result, seconds = probe(binary, checkpoint, layer, rows, replay=True)
        if reference is not None and result != reference:
            raise ValueError(f"unstable output at layer {layer}, T={rows}")
        reference = result
        times.extend(seconds)
    unique, _, down = reference
    if down != {1: "Q6K", 12: "Q4K"}[layer]:
        raise ValueError("expected MiniCPM5 Q4_K_M down projections")
    elapsed = statistics.median(times)
    bandwidth = packed_bytes(unique, down) / elapsed / 1e9
    print(f"{layer} {down} {rows} {unique} {elapsed*1000:.3f} {bandwidth:.1f}", flush=True)
    return bandwidth


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("binary")
    parser.add_argument("--minimum", type=float, default=185,
                        help="required effective GB/s at every timed point")
    args = parser.parse_args()
    print("layer down T unique ms GB/s")
    passed = True
    for layer in (1, 12):
        for rows in range(1, 17):
            timed = rows in (1, 2, 4, 8, 16)
            speed = measure(args.binary, args.checkpoint, layer, rows, 3 if timed else 1)
            if timed and speed < args.minimum:
                passed = False
    if not passed:
        raise SystemExit(f"NO-GO: routed bandwidth below {args.minimum:g} GB/s")
