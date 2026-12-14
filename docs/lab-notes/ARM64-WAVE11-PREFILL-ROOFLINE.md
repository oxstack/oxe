# ARM64 Wave 11 prefill microkernels

Measured on `air`, Apple M2 Linux AArch64, GCC 16.1.1. These single-core
microbenchmarks measure local kernel throughput. Oryon throughput, hardware
pipe occupancy, model prefill tokens/s and end-to-end TTFT remain unmeasured.

## What changed

* Dense Q4_K at M = 64 unpacks two quads directly into decoded scratch.
  Each 8-token × 4-column tile forms the signed dot and reconstructs the
  bias from unsigned low and signed high bytes. It multiplies, subtracts,
  multiplies and adds with separate FP32 rounding. The schedules share one
  retained Q4_K/Q5_K allocation per thread.
* Dense Q6_K at M ≥ 256 reuses each decoded block across 128 tokens.
  This costs up to 16 KiB extra per worker. The tile applies all 16
  integer scales before the non-fused float update. Partial groups
  keep the intrinsic implementation.
* Dense Q8_0 at M ≥ 64 divisible by eight retains 32 FP32 outputs across
  K and transposes once at the end. It rounds the scale product before
  each FMA and keeps the weight working set to 64 columns at a time.
* The Qwen4 fused, stride-four expert tile uses the first sub-block to
  initialize integer sums. S32 covers LUT4, IQ4_XS and IQ3_S after
  decoding. S16 covers Q6_K. The only stack accesses save and restore
  the ABI-preserved halves of v8–v15 outside the chunk loop.
* PFG's FP16 mk=0 QK and PV kernel loads the eight packed scalars in one
  vector and alternates register banks. Each chain starts with FMUL,
  continues with FMLA and widens at the original absolute fold boundary.
  mk=1 and the overflow-safe FP32 accumulator keep their old schedules.
* The mixed Q8_0 K / Q4_0 V path lives in `flash_graph.cpp`.
  Every integer from −8 to 7 has a binary16 representation with a zero
  low byte. A table lookup and widening shift reconstruct it exactly.
  The 256-element V expansion widens to FP32 before scaling. K scoring,
  the existing row prefetch and softmax are unchanged. The separate
  `pf_attn.cpp` path requires FP16 K and V. Its ordered scalar expf
  calls have no demonstrated byte-equivalent vector replacement here.

## Measurement

Run `bash tools/wave11/bench.sh 7` from a checkout containing baseline
[6171b0a](https://github.com/oxstack/oxe/commit/6171b0a80e4c7583af35bb6458a4c56b67e08e2b).
The script builds both sides with the same GCC flags, including the previous
assembly paths on the baseline side. It pins the process to CPU 7. Each
entry uses seven samples per side with alternating AB/BA order after warmup.
Speedup is median baseline time divided by median branch time, measured
with steady_clock. Inputs are synthetic packed codes with finite scales.
The harness checks output bytes before timing and after each pair, checks
every V row separately and compares FP16 tails at every multiple of eight
through 256. Rust parity tests separately exercise real quantization.

L2 repeats the same M rows within the 16 MiB performance-cluster cache.
DRAM streams distinct input panels in groups of M, reusing weights or
queries. The label describes working-set size, without cache-miss counters.
DRAM times cover a whole sweep. L2 times cover one group. For the fixed
tiles, M controls grouping and hot footprint, not the inner tile shape.

| Row | Work measured | DRAM rows | Streamed input |
| --- | --- | ---: | ---: |
| Q4, Q6 | Dense GEMM, K=1024, N=64, including decode | 49,152 | 54.75 MiB |
| Q8 | Dense GEMM, K=1024, N=64 | 49,152 | 51 MiB |
| MoE4, MoE6 | Indexed GEMM, K=1024, N=64 | 49,152 | 64.5 MiB |
| S32, S16 | Packed expert tile, K=1024, N=4 | 65,536 | 64 MiB |
| V4 | Q4_0 V expansion into reused 16-row scratch | 393,216 | 54 MiB |
| PG16, PG32 | Packed 8×16 attention multiply, K=256, fold 16 or 32 | 131,072 | 64 MiB |

## Selection

Exploratory trials found no consistent gain from the separate MoE Q4_K
assembly loop (0.977–0.998× streaming) or the MoE packing changes.
Both indexed GEMMs retain the baseline. The dense Q4_K candidate at
M = 512–2048 and dense Q6_K at M = 64 also lost in at least one regime.
Q4_K at M = 256 was too close to a tie to enable. For V4, streaming
the *output* as well as the input erased most of the gain. The selected
attention path reuses a small scratch buffer. No general-purpose
dequantization speedup is claimed.

## Seven-sample medians

Entries show **L2 / DRAM** speedup. Parentheses mark rows using the
original tile on both sides, including both indexed controls. Small
differences there reflect timing and code placement. The lowest enabled
ratio is 1.0163×. Dense GEMMs did not reach the 1.25× target.
[All 100 timing pairs in microseconds](ARM64-WAVE11-PREFILL-ROOFLINE.csv)
include the controls. During the recorded run other CPU tests were paused.
Linux /proc/stat showed CPU 7 busy throughout and each other CPU at
0.61–1.48% non-idle.

| Kernel | M = 64 | 256 | 512 | 1024 | 2048 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Q4 | 1.0614 / 1.0530 | (0.9936 / 0.9950) | (0.9987 / 0.9922) | (1.0020 / 0.9901) | (0.9995 / 0.9938) |
| MoE4 | (0.9976 / 0.9941) | (1.0012 / 1.0038) | (1.0048 / 0.9995) | (0.9973 / 1.0002) | (1.0005 / 0.9969) |
| Q6 | (0.9994 / 0.9939) | 1.0310 / 1.0178 | 1.0303 / 1.0203 | 1.0353 / 1.0163 | 1.0307 / 1.0174 |
| MoE6 | (1.0045 / 0.9994) | (1.0001 / 0.9973) | (0.9982 / 0.9996) | (1.0002 / 1.0005) | (1.0015 / 1.0123) |
| Q8 | 1.0516 / 1.0834 | 1.0485 / 1.0740 | 1.0484 / 1.0855 | 1.0483 / 1.0804 | 1.0461 / 1.0788 |
| S32 | 1.0531 / 1.0404 | 1.0488 / 1.0420 | 1.0500 / 1.0419 | 1.0525 / 1.0387 | 1.0504 / 1.0414 |
| S16 | 1.0891 / 1.0867 | 1.0893 / 1.0874 | 1.0902 / 1.0909 | 1.0905 / 1.0878 | 1.0911 / 1.0862 |
| V4 | 1.1634 / 1.1611 | 1.1639 / 1.1619 | 1.1639 / 1.1605 | 1.1558 / 1.1614 | 1.1554 / 1.1635 |
| PG16 | 1.2768 / 1.2898 | 1.3068 / 1.2871 | 1.2923 / 1.2880 | 1.2879 / 1.2858 | 1.2849 / 1.2859 |
| PG32 | 1.2189 / 1.2214 | 1.2479 / 1.2167 | 1.2211 / 1.2161 | 1.2170 / 1.2196 | 1.2209 / 1.2231 |

## Verification details

* Run `OXE_ASM_KERNELS=on cargo test --locked -p kernels-sys -p model -p qwen4exp -p server --features flash --no-fail-fast`
  and repeat with `off`. The host has eight cores. Where the nested model
  test assigned all pool workers to CPU 0, the runner widened their
  affinity to the eight CPUs. Oversubscribed Qwen4 test workers ran with
  a shorter SCHED_OTHER timeslice. Neither adjustment changes test inputs,
  arithmetic or checks. The benchmark ran separately.
* Dense and indexed bitwise tests check GEMM against reference kernels.
  The expert tests compare quantized rows, including LUT4, IQ3_S and
  IQ4_XS, against the existing per-row paths. Mixed KV invariance and the
  direct byte comparison of expanded V values are separate checks. The
  graph test's dequantized f64 comparison is a numerical error bound.
* The ignored Wave 5 cross-build snapshot was run separately as a regression
  check. Both builds produced 4,998,016 identical bytes with SHA-256
  `2291a57cb191776ec950489443d4816a9a1a20a8ba7665f508585493bcb3bf7f`.
* `bash tools/wave11/link.sh` verified all eight direct branch targets in
  both `flash` and `flash,flash-npu-device` server builds. Device execution
  was outside the M2 test. The all-target Clippy diagnostic counts grouped
  by message and path matched baseline. The SDK tree scan was clean.
* Each full test run passed 1,025 tests with zero failures and 88 ignored
  by default. After renaming the internal compile guard to
  `KERNELS_SYS_WAVE11`, the rebuilt shim and PFG objects compared byte
  for byte equal to the prior builds in both modes. The environment
  documentation check passed. No runtime setting was added.
