# Wave N3B on Apple M4 Pro

This model-free comparison uses the 16-core GPU, 48 GiB unified memory,
macOS 27.3 and Rust 1.100.1. The baseline is `d6b6f3e2`, the clean merge
of Wave N3 `592e0e64` and main `bbc31204`. Both builds use the repository's
optimized test profile and native ARM64 assembly. These are synthetic
layer results. They do not measure generation speed or DRAM traffic.

## What changed

A SIMD group processes four rows and eight blocks per iteration. Each lane
loads four paths at a time, looks up pairs of signed levels in a constant table
and uses both decoded vectors for every token. A seven-bit index encodes
the predecessor and two symbols, including their optional high bits. The FP32 dot products of
signed bytes are exact at this block size. The kernel scales the block
results and adds them in CPU order before the capped squared ReLU.

For STQ2, one threadgroup per expert and 128 output channels skips each
column whose activations are all zero. It reduces 32 stripes through a
16 KiB threadgroup array reused across tokens. This removes the 15 MiB
global partial buffer at ten experts and eight tokens. Both kernels share
one encoder and one synchronous join. The fast ring owns a single no-copy
registration and reuses up to 1,625,600 bytes of staging. Retiring the
ring releases both buffers before unmapping the pages. The strict and
prompt paths remain unchanged.

## Measurements

The tables show decimal GB/s, counting packed W1 and W2 once per expert.
Each entry is the median of five runs, alternating which binary runs
first. Each run reports the median of seven timed calls. Both tests use
ten resident experts at the timed widths. The direct test includes input
preparation, submission, synchronization and output collection. The warm
ring also includes inverse rotation and rank-weighted combination on
biased synthetic data with 12 Rayon workers. Promotion requires Metal to
exceed 1.15× ARM throughput on the warm ring.

Metal improved all 12 direct medians and all 24 warm-ring medians.
The highest warm-ring Metal median was 36.80 GB/s at 2.5 bits and M=2.
The largest warm-ring gain was 2.46× at 2 bits and M=4. The best
Metal/ARM ratio was 0.72×. No rate or width qualifies for promotion.
ARM remains the default and Metal remains opt-in for fast decode.
The 140–200 GB/s goal remains unmet. Individual runs vary substantially,
especially at short widths.

All 48 STQ1/STQ2 cases passed at M=1 through 8. Including mixed-rate
replay, the maximum absolute error was 2.026558e-6 and the minimum cosine
was 0.999999999999586. The warm-ring maximum was 4.3213367e-7 and its
minimum cosine was 0.999999999999815. Zero counts matched. Both formats
passed the overwrite check. ARM output hashes matched across builds for
all 24 warm-ring configurations.

### Direct

| Bits | M | ARM before | ARM after | Metal before | Metal after | Metal speedup | Metal / ARM after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 39.25 | 37.03 | 11.19 | 15.26 | 1.36× | 0.41× |
| 2 | 2 | 27.05 | 27.25 | 11.50 | 18.21 | 1.58× | 0.67× |
| 2 | 4 | 19.46 | 19.48 | 7.53 | 9.72 | 1.29× | 0.50× |
| 2 | 8 | 11.66 | 11.76 | 5.08 | 6.40 | 1.26× | 0.54× |
| 2.5 | 1 | 44.91 | 44.73 | 17.68 | 25.51 | 1.44× | 0.57× |
| 2.5 | 2 | 32.74 | 31.77 | 14.15 | 19.16 | 1.35× | 0.60× |
| 2.5 | 4 | 22.01 | 22.34 | 8.71 | 12.81 | 1.47× | 0.57× |
| 2.5 | 8 | 14.26 | 14.37 | 5.82 | 6.98 | 1.20× | 0.49× |
| 3 | 1 | 50.16 | 49.70 | 22.62 | 30.63 | 1.35× | 0.62× |
| 3 | 2 | 36.56 | 37.00 | 16.10 | 19.39 | 1.20× | 0.52× |
| 3 | 4 | 27.26 | 26.94 | 11.22 | 13.34 | 1.19× | 0.50× |
| 3 | 8 | 16.95 | 16.73 | 6.83 | 7.83 | 1.15× | 0.47× |

### Warm ring

| Bits | M | ARM before | ARM after | Metal before | Metal after | Metal speedup | Metal / ARM after |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 1 | 57.43 | 60.33 | 8.95 | 11.38 | 1.27× | 0.19× |
| 2 | 2 | 43.18 | 43.18 | 15.50 | 30.38 | 1.96× | 0.70× |
| 2 | 3 | 36.49 | 36.25 | 12.23 | 23.41 | 1.91× | 0.65× |
| 2 | 4 | 30.55 | 30.83 | 8.39 | 20.66 | 2.46× | 0.67× |
| 2 | 5 | 27.09 | 27.04 | 8.47 | 12.69 | 1.50× | 0.47× |
| 2 | 6 | 23.94 | 23.67 | 7.44 | 12.46 | 1.67× | 0.53× |
| 2 | 7 | 20.94 | 20.81 | 6.50 | 9.94 | 1.53× | 0.48× |
| 2 | 8 | 18.99 | 18.59 | 5.80 | 10.20 | 1.76× | 0.55× |
| 2.5 | 1 | 70.22 | 69.51 | 10.13 | 12.98 | 1.28× | 0.19× |
| 2.5 | 2 | 51.48 | 50.97 | 19.08 | 36.80 | 1.93× | 0.72× |
| 2.5 | 3 | 42.83 | 42.22 | 11.87 | 26.10 | 2.20× | 0.62× |
| 2.5 | 4 | 36.34 | 36.47 | 11.37 | 24.14 | 2.12× | 0.66× |
| 2.5 | 5 | 32.56 | 31.18 | 10.08 | 16.84 | 1.67× | 0.54× |
| 2.5 | 6 | 28.59 | 28.20 | 8.22 | 14.84 | 1.81× | 0.53× |
| 2.5 | 7 | 24.93 | 25.49 | 7.66 | 13.53 | 1.77× | 0.53× |
| 2.5 | 8 | 22.69 | 22.22 | 6.74 | 11.10 | 1.65× | 0.50× |
| 3 | 1 | 74.93 | 76.56 | 12.42 | 16.98 | 1.37× | 0.22× |
| 3 | 2 | 57.96 | 56.37 | 23.84 | 33.12 | 1.39× | 0.59× |
| 3 | 3 | 50.26 | 48.38 | 14.45 | 35.06 | 2.43× | 0.72× |
| 3 | 4 | 42.67 | 41.80 | 13.94 | 21.92 | 1.57× | 0.52× |
| 3 | 5 | 37.35 | 37.64 | 12.01 | 15.14 | 1.26× | 0.40× |
| 3 | 6 | 33.17 | 32.25 | 10.36 | 13.98 | 1.35× | 0.43× |
| 3 | 7 | 29.54 | 30.27 | 9.08 | 13.31 | 1.47× | 0.44× |
| 3 | 8 | 26.89 | 26.54 | 8.37 | 13.23 | 1.58× | 0.50× |

## Reproduction

Run each filter separately at both revisions. Alternate which build runs
first and collect five runs of each filter. Keep other builds idle.

```sh
OXE_NEMO_METAL=on cargo +1.100.1 test --locked -p nemoexp --lib metal::tests::trellis -- --ignored --nocapture
OXE_NEMO_METAL=on OXE_NEMO_METAL_STQ=1 cargo +1.100.1 test --locked -p nemoexp --lib stq::tests::bench_sparse_layer -- --ignored --nocapture
```

[Per-run values](M4-N3B.json) include all eight warm-ring widths.
