# W6-1 Apple M4 Pro batched Metal experiments

Measured on Apple M4 Pro, 48 GiB, macOS, based on `8fea19d9`. All candidates remain opt-in. Each row shows successive A, B, B, A observations. The fixtures and timing boundaries differ between sections. These are development results, with no release or sustained throughput claim.

## Qwen4-35B-A3B UD-Q4_K_S

Aggregate decode tokens/s, eight timed ticks after independent 16–31 token synthetic prompts, context 512, resident Metal, strict greedy, eight threads. A uses the existing swarm. B enables `OXE_METAL_BATCH_QSA=1`. B checks full logits for the first four ticks, then GPU winners for the last four at widths above one. B=1 uses the single-stream control. Each comparison uses solo Metal decoding on the same backend. Allocated Metal bytes were unchanged between ticks four and eight.

| Streams | A | B | B | A |
|---|---|---|---|---|
| 1 | 47.852 | 48.336 | 51.227 | 49.115 |
| 2 | 76.129 | 75.393 | 80.279 | 74.446 |
| 4 | 96.499 | 102.408 | 100.293 | 95.947 |
| 8 | 104.476 | 105.388 | 106.111 | 101.489 |
| 16 | refused | refused | refused | refused |

The memory admission check declined 16 streams. The separate queued test matched 16 generated tokens per request at 1, 4 and 8 streams. Prompts were too short to exercise the 2052-position index search. Adjusted or sampled requests and ragged verification retain full score rows.

## MiniCPM5-15B-A2.5B Q4_K_M

Mean wall milliseconds per call over eight warm replays. F16 KV, context 4352, Metal decode and verify enabled. Each verification uses one sequence of the indicated width. Decode uses one distinct token per independent empty slot. A dispatches attention per span. B enables `OXE_MINI_METAL_SPANS=1`. Both use four-row expert panels.

| Workload | Width | A | B | B | A |
|---|---|---|---|---|---|
| Verify | 1 | 11.815 | 11.846 | 11.434 | 11.978 |
| Verify | 2 | 17.847 | 17.873 | 17.383 | 18.190 |
| Verify | 4 | 25.462 | 25.867 | 26.310 | 25.891 |
| Verify | 8 | 41.158 | 41.614 | 41.825 | 41.793 |
| Verify | 16 | 67.871 | 68.965 | 68.708 | 68.594 |
| Decode | 1 | 13.167 | 12.878 | 13.126 | 12.888 |
| Decode | 2 | 17.733 | 18.044 | 17.774 | 18.108 |
| Decode | 4 | 27.389 | 25.931 | 26.113 | 28.038 |
| Decode | 8 | 47.310 | 44.801 | 45.105 | 47.922 |
| Decode | 16 | 84.629 | 80.133 | 79.959 | 86.146 |

Separate verification run, milliseconds per call. A uses four-row panels. B enables `OXE_MINI_METAL_PANEL8=1`. Both use per-span attention.

| Width | A | B | B | A |
|---|---|---|---|---|
| 1 | 11.458 | 11.577 | 12.638 | 11.688 |
| 2 | 17.365 | 17.527 | 18.635 | 17.708 |
| 4 | 24.901 | 25.070 | 26.610 | 25.331 |
| 8 | 40.653 | 43.104 | 44.263 | 41.149 |
| 16 | 67.579 | 73.120 | 74.435 | 67.999 |

All timed replays had 0 B net Metal growth. Verification matched solo logits, taps and serialized KV bitwise at widths 1–16. Tree, restore, partial commit and resident prefix continuation passed. Independent decode matched solo logits and winners. Eight-row panels regressed at the wider sizes.

## Nano MXFP4 and MLX expert grouping

Nano GPU time in microseconds, median of 15 warm samples per run. Synthetic 768 × 4096 resident raw expert fixture, ten repeated experts per token. A uses separate routes. B enables `OXE_NEMO_METAL_BUCKETS=1` for the up pass from four rows. Output matched individual rows bitwise, with 0 B net growth.

| Rows | A | B | B | A |
|---|---|---|---|---|
| 1 | 1069.125 | 1068.167 | 1068.125 | 1068.917 |
| 2 | 1137.375 | 1142.333 | 1138.208 | 1139.333 |
| 4 | 1400.208 | 1400.333 | 1400.917 | 1400.375 |
| 8 | 1921.125 | 1842.708 | 1843.500 | 1921.250 |
| 16 | 3820.875 | 3618.083 | 3616.667 | 3829.750 |

MLX routed FFN host wall time in microseconds, mean of eight calls. Synthetic U4, width 64, three of four experts. B groups by expert at rows 4–16 with `OXE_MLX_EXPERT_BUCKETS=1`, preserving the router's combine order. All outputs matched A bitwise. The resident MLX Metal graph admits dense models only.

| Rows | A | B | B | A |
|---|---|---|---|---|
| 1 | 79.088 | 68.151 | 68.323 | 68.375 |
| 2 | 135.427 | 134.896 | 135.062 | 153.438 |
| 4 | 252.563 | 187.943 | 153.438 | 145.500 |
| 8 | 355.896 | 242.630 | 221.573 | 319.787 |
| 16 | 562.797 | 321.859 | 307.609 | 447.375 |

## Matrix arithmetic probes

GPU microseconds per projection. MLX uses 64 repetitions on 64 × 64 synthetic weights. The B selector keeps the original kernel below four rows. MLX tiles passed the fixture's absolute error check below 1e-5 but differed bitwise from GEMV at 4, 8 and 16 rows. The unchanged strict path passed scalar and KV replay checks.

| MLX | Rows | A | B | B | A |
|---|---|---|---|---|---|
| U4 | 1 | 5.929 | 5.927 | 5.924 | 5.924 |
| U4 | 2 | 7.252 | 7.271 | 7.271 | 7.266 |
| U4 | 4 | 7.596 | 12.977 | 13.070 | 7.586 |
| U4 | 8 | 9.927 | 12.997 | 13.069 | 9.928 |
| U4 | 16 | 11.490 | 13.236 | 13.320 | 11.508 |
| U8 | 1 | 5.809 | 5.793 | 5.798 | 5.805 |
| U8 | 2 | 7.039 | 7.051 | 7.042 | 7.049 |
| U8 | 4 | 7.193 | 13.006 | 13.081 | 7.193 |
| U8 | 8 | 8.814 | 13.020 | 13.109 | 8.804 |
| U8 | 16 | 9.631 | 13.261 | 13.339 | 9.645 |

The standalone probe compares current kernels with 8 × 16 SIMD-group tiles and FP32 accumulation. Each sample contains 16 dispatches after warm-up. Qwen4 uses packed Q8 and MiniCPM5 uses Q4_K, both 2048 × 2048. Nano uses the up projection of a single shared MXFP4 expert, 768 × 4096. The fixture uses deterministic inputs with a non-power-of-two divisor. Every tile differed bitwise. The probe requires finite output and absolute error at most 0.001 + 0.001 × abs(reference). This tolerance applies only to the experiment. The new packed Qwen4 Q8 strict kernels independently matched the original reduction bitwise at every width 5–25.

For this Qwen4 shape the tiled mean first won at M=13, then lost at M=17. It won again at M=21–24. There is no safe universal crossover. Metal allocations had 0 B net growth on replay.

| Projection | M | A | B | B | A | Max absolute error |
|---|---|---|---|---|---|---|
| Qwen | 1 | 53.87 | 228.40 | 228.78 | 53.98 | 1.4782e-05 |
| Qwen | 2 | 23.23 | 87.24 | 87.47 | 22.39 | 1.4782e-05 |
| Qwen | 3 | 25.79 | 77.11 | 77.39 | 29.24 | 1.4782e-05 |
| Qwen | 4 | 39.69 | 80.32 | 78.20 | 35.65 | 1.4782e-05 |
| Qwen | 5 | 55.76 | 85.21 | 86.04 | 55.04 | 1.4782e-05 |
| Qwen | 6 | 62.65 | 77.00 | 77.03 | 54.91 | 1.4782e-05 |
| Qwen | 7 | 59.27 | 86.09 | 81.17 | 55.04 | 1.4782e-05 |
| Qwen | 8 | 57.15 | 79.49 | 86.36 | 59.07 | 1.50204e-05 |
| Qwen | 9 | 70.29 | 86.13 | 91.61 | 78.05 | 1.50204e-05 |
| Qwen | 10 | 77.31 | 95.99 | 95.00 | 73.25 | 1.50204e-05 |
| Qwen | 11 | 78.36 | 95.92 | 97.32 | 76.72 | 1.50204e-05 |
| Qwen | 12 | 81.77 | 97.18 | 97.97 | 81.83 | 1.90735e-05 |
| Qwen | 13 | 103.92 | 97.86 | 98.13 | 98.42 | 1.90735e-05 |
| Qwen | 14 | 112.51 | 98.33 | 93.66 | 98.77 | 1.90735e-05 |
| Qwen | 15 | 115.09 | 92.52 | 86.67 | 100.55 | 1.90735e-05 |
| Qwen | 16 | 103.47 | 85.66 | 86.18 | 102.47 | 1.90735e-05 |
| Qwen | 17 | 115.93 | 125.04 | 121.48 | 117.08 | 1.90735e-05 |
| Qwen | 18 | 97.32 | 97.52 | 95.16 | 86.03 | 1.90735e-05 |
| Qwen | 19 | 89.05 | 95.92 | 93.42 | 89.27 | 1.90735e-05 |
| Qwen | 20 | 94.09 | 95.92 | 90.14 | 91.38 | 1.90735e-05 |
| Qwen | 21 | 95.68 | 84.48 | 84.23 | 95.41 | 1.90735e-05 |
| Qwen | 22 | 97.19 | 83.74 | 84.32 | 96.98 | 1.90735e-05 |
| Qwen | 23 | 98.42 | 84.20 | 84.30 | 98.90 | 1.90735e-05 |
| Qwen | 24 | 101.02 | 83.51 | 83.45 | 100.55 | 1.90735e-05 |
| Qwen | 25 | 110.24 | 112.11 | 112.23 | 110.07 | 1.90735e-05 |
| Mini | 1 | 75.65 | 223.36 | 224.22 | 76.42 | 4.86374e-05 |
| Mini | 2 | 52.96 | 49.80 | 49.79 | 19.66 | 5.34058e-05 |
| Mini | 3 | 21.94 | 49.83 | 50.09 | 21.88 | 5.34058e-05 |
| Mini | 4 | 25.07 | 49.37 | 49.38 | 26.10 | 5.34058e-05 |
| Mini | 5 | 42.39 | 49.44 | 49.83 | 42.68 | 5.34058e-05 |
| Mini | 6 | 41.97 | 50.02 | 50.38 | 42.32 | 5.34058e-05 |
| Mini | 7 | 42.65 | 49.90 | 49.72 | 42.60 | 5.34058e-05 |
| Mini | 8 | 43.11 | 49.29 | 48.98 | 43.02 | 5.34058e-05 |
| Mini | 9 | 74.72 | 70.81 | 70.73 | 74.26 | 5.34058e-05 |
| Mini | 10 | 75.13 | 71.50 | 71.27 | 74.98 | 5.34058e-05 |
| Mini | 11 | 74.87 | 70.65 | 70.59 | 75.12 | 5.34058e-05 |
| Mini | 12 | 75.74 | 71.27 | 70.88 | 75.37 | 5.34058e-05 |
| Mini | 13 | 75.56 | 70.55 | 71.65 | 76.12 | 5.91278e-05 |
| Mini | 14 | 75.89 | 71.35 | 70.98 | 76.29 | 5.91278e-05 |
| Mini | 15 | 76.73 | 71.01 | 71.40 | 76.74 | 5.91278e-05 |
| Mini | 16 | 77.04 | 71.30 | 71.80 | 76.23 | 5.91278e-05 |
| Nano | 1 | 112.73 | 114.27 | 113.80 | 114.17 | 3.62396e-05 |
| Nano | 2 | 87.22 | 49.73 | 50.40 | 66.26 | 3.62396e-05 |
| Nano | 3 | 98.46 | 51.00 | 47.48 | 97.84 | 3.62396e-05 |
| Nano | 4 | 129.57 | 49.11 | 50.62 | 76.37 | 5.34058e-05 |
| Nano | 5 | 79.81 | 27.18 | 26.34 | 80.90 | 5.34058e-05 |
| Nano | 6 | 94.50 | 27.16 | 26.29 | 93.91 | 5.34058e-05 |
| Nano | 7 | 108.66 | 27.45 | 27.22 | 108.54 | 5.34058e-05 |
| Nano | 8 | 122.96 | 26.84 | 26.83 | 123.16 | 5.34058e-05 |
| Nano | 9 | 137.69 | 49.20 | 49.27 | 137.38 | 5.34058e-05 |
| Nano | 10 | 152.05 | 49.28 | 50.16 | 151.30 | 5.34058e-05 |
| Nano | 11 | 165.39 | 49.42 | 49.71 | 166.45 | 6.48499e-05 |
| Nano | 12 | 181.23 | 49.53 | 49.42 | 180.37 | 6.48499e-05 |
| Nano | 13 | 195.48 | 50.39 | 49.91 | 195.22 | 6.48499e-05 |
| Nano | 14 | 213.37 | 49.30 | 50.16 | 214.85 | 6.48499e-05 |
| Nano | 15 | 223.61 | 50.34 | 50.09 | 224.53 | 6.48499e-05 |
| Nano | 16 | 238.61 | 49.83 | 49.31 | 238.18 | 6.48499e-05 |

## Reproduction and limits

Use `CARGO_INCREMENTAL=0`. Run A, B, B, A in fresh processes with the indicated flag disabled or enabled. Use the same checkpoint, prefill policy and device in both arms.

- Run the ignored `server` library tests `metal_swarm_greedy` and `metal_swarm_queue` with feature `flash`, `OXE_MODEL_QWEN4` pointing to the first shard, `OXE_QWEN4_MULTI_BATCH=1`, `OXE_QWEN4_METAL_SWARM=1` and `OXE_BATCH_MAX_SEQS=8` for the queue test.
- Run the `oxe-metal` example `mini_decode` with only the target GGUF, `OXE_MINI_METAL_DECODE=on` and `OXE_MINI_METAL_VERIFY=on`. Use standard attention. The example used the dev profile.
- Run the ignored `nemoexp` test `scoped_completion` with `OXE_NEMO_METAL=on`. Run the `model` tests `mlx_bucket_replay` and ignored `mlx_metal_scalar_and_replay` individually. Use the test profile and `--nocapture`.
- Compile the standalone probe from the repository root with `clang++ -std=c++17 -fobjc-arc -framework Metal -framework Foundation crates/metal/tests/batch_compare.mm -o target/batch_compare`. Run `target/batch_compare`.

Apple M4 Pro rejected the Apple10 route as expected. Metal 4 U4 and U8 compilation, the portable startup fixtures, explicit opt-out and final projection capture passed. Apple M5 execution, performance and persistent scratch replay require Apple10 hardware. The optional audit checks the final down projection of eligible resident MLX chunks against the strict graph and never substitutes its output.
