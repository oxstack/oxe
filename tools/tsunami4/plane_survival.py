#!/usr/bin/env python3
r"""Offline Q6_K differential and paired head benchmark. Run from the repo root.

  python3 tools/tsunami4/plane_survival.py
  python3 tools/tsunami4/plane_survival.py --qemu /tmp/oxe-arm14
  python3 tools/tsunami4/plane_survival.py --bench --workers 12 --count 30
  python3 tools/tsunami4/plane_survival.py --qemu /tmp/oxe-arm14 --bench --trace-lines

The 12-worker command is the Yoga smoke benchmark (synthetic uniform Q6 codes,
Gaussian activations). Supply --model, --offset (byte offset of the checked
type-14 tensor), --rows, --width and --hidden for real data. The latter file
contains contiguous little-endian fp32 vectors *after* final normalization.

Real replay used unsloth/Qwen3-0.6B-GGUF, Qwen3-0.6B-Q6_K.gguf, SHA256
1c15a88244c9e852516e5ba0e394fc97f2182f1f2757413fb99fe6a9214c033b.
Its tied token_embd.weight is type 14, [1024,151936], at byte 5956288.
Use the verified tensor offset for your file. This tool also accepts a
headerless row-major Q6_K export at offset zero.

  python3 tools/tsunami4/plane_survival.py --model Qwen3-0.6B-Q6_K.gguf \
      --offset 5956288 --rows 151936 --width 1024 --hidden hidden.f32 \
      --count 10240 --jobs 6 --k 2 --csv survival.csv

Capture recipe for that replay (no model, prompts or vectors checked in)
  * At d0831e0 concatenate README.md, docs/ENVIRONMENT.md and
    crates/qwen4exp/csrc/flash_graph.cpp. Take the first 150000 bytes.
  * llama.cpp 5dbb191752a217f1269217fbaa3cb71b811da5d8, CPU, five threads.
    Tokenize once with add_special=true and parse_special=false. Decode the
    first 10240 tokens in 20 independent 512-token batches, clearing memory
    before each. Use embeddings=true, pooling NONE and n_ctx=n_batch=n_ubatch=512.
    Append 1024 floats from llama_get_embeddings_ith for each position.
    This tests the head on real activations, without claiming graph parity.

For offline throughput use --jobs N with one worker per vector. Timings include
thread startup and exclude loading, packing, quantization and shadow checks.
ARM uses the repository's repacked GEMV. Native uses an independent GGUF dot
with the ARM arithmetic schedule. QEMU timings are not silicon measurements.
A separate bounds-only pass reuses activation summaries and checks every
upper bound against the corresponding exhaustive logit outside the timer.
Parallel low-line counts depend on when workers publish exact thresholds.

The optional --trace-lines check uses dynamic qemu-aarch64, QEMU plugin
API 7 headers, host g++ and pkg-config with glib-2.0. Use one job and one
worker. It counts distinct 64-byte lines actually loaded by ARM instructions
in each weight region and checks the number of low lines against the selector.
Trace runs include instrumentation overhead and are unsuitable for timing.

Weight traffic counts unique requested bytes in the two streams. Each low
block is one aligned 64-byte line. The dense stream is read in full. This
excludes activation/scratch traffic, speculative prefetch, eviction and reuse.
Use physical memory-controller counters separately for actual LPDDR traffic.
Use --cpp for the C++ baseline. Tracing also counts guest instructions
between marker syscalls, including timer and dispatch overhead. GEMV writes
all logits, while the plane pass includes top-k selection.
"""
import argparse
import csv
import hashlib
import io
import platform
import re
import statistics
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def build(binary, cross, trace, cpp):
    arm = cross or platform.machine() == "aarch64"
    compiler = cross / "bin/aarch64-none-linux-gnu-g++" if cross else "g++"
    flags = ["-O3", "-std=gnu++17", "-fno-fast-math", "-DNDEBUG", "-pthread",
             "-ffunction-sections", "-fdata-sections", "-Wl,--gc-sections"]
    if arm and not cpp:
        flags += ["-DKERNELS_SYS_PLANE_ASM", "crates/kernels-sys/csrc/oxe_plane_head_asm.S"]
    if arm:
        flags += ["-march=armv8.6-a+dotprod+i8mm+fp16+bf16+nosve+nosme",
                  "-Ivendor/ggml-subset", "-Ivendor/ggml-subset/generated",
                  "-Icrates/kernels-sys/csrc"]
    else:
        flags += ["-march=native", "-ffp-contract=off"]
    if cross:
        flags.append("-static")
    if trace:
        plugin = binary.with_suffix(".so")
        includes = subprocess.check_output(["pkg-config", "--cflags", "glib-2.0"], text=True).split()
        subprocess.run(["g++", "-std=gnu++17", "-O3", "-shared", "-fPIC", "-DPLANE_QEMU_PLUGIN",
                        *includes, "crates/qwen4exp/tests/plane_head.cpp", "-o", plugin],
                       cwd=ROOT, check=True)
        flags.append("-DPLANE_TRACE")
    subprocess.run([compiler, *flags, "crates/qwen4exp/tests/plane_head.cpp",
                    "crates/kernels-sys/csrc/oxe_plane_head.cpp", "-o", binary], cwd=ROOT, check=True)
    if arm and not cpp:
        objdump = cross / "bin/aarch64-none-linux-gnu-objdump" if cross else "objdump"
        for kernel in ("interval", "refine", "insert", "scan"):
            name = "oxe_plane_" + kernel
            asm = subprocess.check_output([objdump, "-d", "--disassemble=" + name, binary], text=True)
            if f"<{name}>:" not in asm or re.search(r"\b(?:w?sp|x29)\b", asm):
                raise RuntimeError(f"{name} missing or uses the stack")
            if kernel in ("interval", "refine") and ("sdot" not in asm or "fmadd" in asm):
                raise RuntimeError(f"unexpected dot or rounding schedule in {name}")
        print("objdump verified all four assembly functions, no stack references")
    if trace:
        return ["qemu-aarch64", "-cpu", "max", "-plugin", plugin, binary]
    return ["qemu-aarch64-static", "-cpu", "max", binary] if cross else [binary]


def report(data, args, lines):
    results = list(csv.DictReader(io.StringIO(data)))
    full = int(results[0]["full_bytes"])
    blocks = args.rows * (args.width // 256)
    assert len(results) == args.count and full == blocks * 210
    requested = [int(r["plane_bytes"]) for r in results]
    survival = [(v - blocks * 146) / (blocks * 64) for v in requested]
    print(f"{args.count} verified top-{args.k} selections, {args.rows} x {args.width}, "
          f"{args.workers} workers, {'model' if args.model else 'synthetic'}")
    print(f"Requested weight bytes per vector, full {full:,}, "
          f"split mean {statistics.mean(requested):,.1f}, "
          f"saved {1 - statistics.mean(requested) / full:.4%}")
    print(f"Low-line survival median {statistics.median(survival):.4%}, "
          f"max {max(survival):.4%}, below 5% on {sum(r < .05 for r in survival)} vectors")
    if args.trace_lines:
        if len(lines) != args.count:
            raise RuntimeError("missing paired QEMU load traces")
        full_lines = sum(f for f, _, _ in lines)
        split_lines = sum(h + l for _, h, l in lines)
        print(f"Traced unique weight lines over {args.count} pairs, full {full_lines:,}, "
              f"split {split_lines:,}, saved {1 - split_lines / full_lines:.4%}")
        print(f"Cold line footprint in bytes, full {64 * full_lines:,}, split {64 * split_lines:,}")
        if args.csv:
            with args.csv.open("w", newline="") as output:
                writer = csv.writer(output)
                writer.writerow(["full_bytes", "plane_bytes", "full_lines", "high_lines", "low_lines"])
                for total, counts in zip(requested, lines):
                    writer.writerow([full, total, *counts])
        return
    if args.k == 2:
        digests = [hashlib.sha256(b"".join(bytes.fromhex(r[key]) for r in results)).hexdigest()
                   for key in ("full_top2", "plane_top2")]
        if digests[0] != digests[1]:
            raise RuntimeError("top-two digest mismatch")
        print("GEMV and plane top-two SHA-256 (score f32, ID i32):", digests[0])
    if args.csv:
        args.csv.write_text(data)
    for name in ("full_ms", "plane_ms", "bounds_ms"):
        values = sorted(float(r[name]) for r in results)
        print(f"{name} median {statistics.median(values):.3f}, "
              f"p95 {values[(95 * len(values) - 1) // 100]:.3f}")
    ratio = statistics.median(float(r["bounds_ms"]) / float(r["full_ms"]) for r in results)
    print(f"Median paired bounds/full time {ratio:.2%}")
    if statistics.median(survival) > .40 or ratio > .85:
        print("Stop before assembly on this configuration. Keep exhaustive dispatch.")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--production", action="store_true", help="test both production mappings (needs disk HOME)")
    p.add_argument("--cpp", action="store_true", help="use the original C++ plane kernels")
    p.add_argument("--qemu", type=Path, help="Arm GNU toolchain root")
    p.add_argument("--trace-lines", action="store_true", help="verify ARM weight loads with a QEMU plugin")
    p.add_argument("--bench", action="store_true")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--rows", type=int, default=152064)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--k", type=int, default=2)
    p.add_argument("--model", type=Path)
    p.add_argument("--offset", type=int, default=0)
    p.add_argument("--hidden", type=Path)
    p.add_argument("--q8", action="store_true", help="--hidden contains packed 292-byte Q8_K blocks")
    p.add_argument("--local", action="store_true", help="disable cross-worker threshold sharing")
    p.add_argument("--csv", type=Path)
    args = p.parse_args()
    if args.trace_lines and (not args.qemu or args.jobs != 1 or args.workers != 1):
        p.error("--trace-lines requires --qemu, one worker and one job")
    if bool(args.model) != bool(args.hidden) or args.width % 256 or args.rows % 8:
        p.error("provide both model and hidden or neither, width divisible by 256 and rows by 8")
    if not (0 < args.rows <= 524288 and 0 < args.width <= 12288 and 0 < args.count <= 100000
            and 0 < args.workers <= 64 and 0 < args.jobs <= 32 and args.jobs * args.workers <= 64
            and 0 < args.k <= min(256, args.rows // 8 // args.workers * 8)
            and 0 <= args.offset <= 1 << 44 and args.rows * args.width // 256 * 210 <= 512 << 20):
        p.error("invalid shape, top-k, worker count, offset or weight budget (512 MiB per layout)")
    if args.q8 and not args.hidden:
        p.error("--q8 needs --hidden and --model")
    vector_bytes = (args.width // 256) * 292 if args.q8 else args.width * 4
    if args.model and (args.hidden.stat().st_size < args.count * vector_bytes or
                       args.model.stat().st_size < args.offset + args.rows * args.width // 256 * 210):
        p.error("input too short for the requested shape")
    with tempfile.TemporaryDirectory() as tmp:
        cmd = build(Path(tmp) / "plane_head", args.qemu.resolve() if args.qemu else None, args.trace_lines, args.cpp)
        if args.production:
            subprocess.run([*cmd, "production"], check=True)
            return
        if not args.bench and not args.model and not args.trace_lines:
            subprocess.run(cmd, check=True)
            return
        params = [args.rows, args.width // 256, args.count, args.k, args.workers,
                  args.jobs, args.model or "-", args.offset, args.hidden or "-",
                  "q8" if args.q8 else "f32", "local" if args.local else "shared"]
        run = subprocess.run([*cmd, *map(str, params)], text=True, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE if args.trace_lines else None)
        lines = []
        for line in (run.stderr or "").splitlines():
            if line.startswith("weight-lines "):
                lines.append(tuple(map(int, line.split()[1:])))
            else:
                print(line)
        run.check_returncode()
        report(run.stdout, args, lines)


if __name__ == "__main__":
    main()
