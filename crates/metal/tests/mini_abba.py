"""Compare two metal_moe binaries using the same MiniCPM5 Q4_K_M checkpoint."""

import argparse
import json
import re
import statistics
import subprocess


def probe(binary, checkpoint, layer, rows, *, replay=False):
    run = subprocess.run(
        [binary, checkpoint, str(layer), str(rows)],
        capture_output=True, text=True, check=True,
    )
    if replay and f"replay_rows={rows} bitwise_match=true" not in run.stdout:
        raise ValueError("expected a mini-gemv binary with bitwise replay checks")
    if "Metal profile" in run.stderr:
        raise ValueError("disable Metal profiling for whole-branch timing")
    unique = int(re.search(r"unique_experts=(\d+)", run.stderr)[1])
    output = re.search(r"output_sha256=([a-f0-9]{64})", run.stdout)[1]
    down = re.search(r"down=(Q[46]K)", run.stdout)[1]
    seconds = json.loads(re.search(r"seconds=(\[.*?\])", run.stdout)[1])
    if not 16 <= unique <= min(160, rows * 16) or len(seconds) != 3 or not all(t > 0 for t in seconds):
        raise ValueError("invalid probe counters or GPU times")
    return (unique, output, down), seconds


def packed_bytes(unique, down):
    # Logical unique packed expert bytes over the whole branch, including
    # routing and combine time. This is not a hardware DRAM counter.
    return unique * 512 * 2048 * (2 * 144 + (144 if down == "Q4K" else 210)) // 256


def compare(args, layer, rows):
    times = [[], []]
    reference = None
    for index in (0, 1, 1, 0):
        result, seconds = probe(args.binaries[index], args.checkpoint, layer, rows)
        if reference is not None and result != reference:
            raise ValueError(f"routing or bitwise mismatch at layer {layer}, T={rows}")
        reference = result
        times[index].extend(seconds)
    unique, _, down = reference
    size = packed_bytes(unique, down)
    a, b = map(statistics.median, times)
    print(f"{layer} {down} {rows} {unique} {a*1000:.3f} {b*1000:.3f} "
          f"{size/a/1e9:.1f} {size/b/1e9:.1f}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("binaries", nargs=2, help="baseline then experimental metal_moe")
    args = parser.parse_args()
    print("layer down T unique A_ms B_ms A_GB/s B_GB/s")
    for layer in (1, 12):
        for rows in range(1, 9):
            compare(args, layer, rows)
