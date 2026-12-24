# V011-SILICON-APPLE-3 on Apple M4 Pro

Development measurements against `cd855096` on macOS. No release or
trained-model image benchmark is implied. Release builds used
`CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`.
A1, B1, B2 and A2 are fresh processes on the same device. The last
column gives 100 × ((B1 + B2) / (A1 + A2) − 1). Negative time changes
are faster. Some runs overlapped compilation. The two samples per arm
show run-to-run variation and cannot establish a universal speedup.

The retained SME2 batching reduced synthetic projection time by
17–36%. Strict synthetic Klein and resident VAE elapsed times fell
9.41% and 7.44%. The MiniCPM5 speed trials were removed. Spans now
work with the default attention settings. The Qwen4 certified head
remains opt-in. All figures below are local development results.

## SME2

The CPU microbenchmark used Clang at O3 with contraction disabled.
For each 128 × 2048 × 2048 projection, it warmed twice and timed eight
calls on synthetic packed bytes. The Q4_K run used the integer dot
path. All four processes produced matching per-format output checksums.
The last two rows are unchanged C controls with 60 calls after warmup.
The INT8 control used eight chunks of 256 and the router used 64 outputs.
Times are milliseconds per call.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Q4_K | 27.130526 | 23.404958 | 21.518239 | 27.156901 | -17.25% |
| Q6_K | 28.712599 | 18.442974 | 18.560995 | 29.550125 | -36.49% |
| Q8_0 | 20.558708 | 17.470042 | 15.893989 | 20.558323 | -18.86% |
| INT8 control | 0.539124 | 0.507108 | 0.607986 | 0.511791 | +6.11% |
| Router C control | 0.040177 | 0.038057 | 0.046824 | 0.037383 | +9.44% |

B shares each weight panel across up to eight groups of 16 tokens.
At this shape Q4_K and Q6_K enter streaming mode 1,024 times instead
of 8,192. Q8_0 goes from 16,384 to 2,048. Each worker uses a fixed
168 KiB scratch area, up from 24 KiB. This is a qualification path.
A separate trial kept streaming mode active during packing and
scale application too. It took 60.10, 49.68 and 158.45 ms for Q4_K,
Q6_K and Q8_0 respectively, so it was dropped.

A separate Rust router harness called the production wrapper with
32 tokens, 160 outputs and K = 2,048. It checked every output against
256 for constant inputs 0.25 and 0.5. Each process used 1,000 warmups
and 1,000 timed calls, shown in microseconds per call. The retained
eight slots reserve at most 1.26 MiB each. Weights are repacked on
each invocation because the raw pointers carry no lifetime or version
that could validate a cache hit.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Router | 47.860667 | 39.474792 | 37.409292 | 38.838417 | -11.32% |

### Rejected INT8 software pipeline

Same INT8 shape, two warmups and 200 calls per chunk size in ms.
The longer chunks regressed. The original INT8 loop remains in place.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 32 | 2.525317 | 2.365582 | 2.298363 | 2.435413 | -5.98% |
| 64 | 1.439880 | 1.248912 | 1.229543 | 1.298515 | -9.49% |
| 128 | 0.847152 | 0.734868 | 0.794476 | 0.776145 | -5.79% |
| 256 | 0.544768 | 0.521500 | 0.600612 | 0.572303 | +0.45% |
| 512 | 0.439940 | 0.420264 | 0.436416 | 0.427348 | -1.22% |
| 1024 | 0.400424 | 0.361805 | 0.405421 | 0.366460 | +0.04% |
| 2048 | 0.345378 | 0.339791 | 0.410490 | 0.341568 | +9.22% |

## MiniCPM5

### Rejected projection and attention bundle

MiniCPM5-15B-A2.5B Q4_K_M, F16 KV, 4,352 context, eight workers.
Rows show prefix length, mode and verification width. The 4,096-token
prefix repeated token 731. Each test verified the first M multiples of
731 at the same position after a warmup, with 24 calls for M=8 and
12 otherwise. Each interval reported zero Metal allocation growth.
Times are milliseconds per verify.

The candidate moved Q4_K and Q6_K unpacking outside the token loop,
split M=8 and wide projection pipelines and combined the two softmax
barrier pairs. It increased the strict eight-row latency at both
positions. The combined result cannot isolate the cost of each edit.
All three edits were removed.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 0 strict 1 | 11.398 | 11.383 | 11.258 | 11.327 | -0.37% |
| 0 strict 2 | 17.089 | 16.972 | 16.877 | 16.967 | -0.61% |
| 0 strict 3 | 20.249 | 20.544 | 20.394 | 20.282 | +1.00% |
| 0 strict 4 | 23.918 | 24.836 | 24.998 | 23.928 | +4.15% |
| 0 strict 5 | 27.660 | 31.565 | 31.551 | 27.682 | +14.05% |
| 0 strict 6 | 32.117 | 33.991 | 34.075 | 32.263 | +5.73% |
| 0 strict 7 | 35.227 | 42.818 | 42.558 | 35.337 | +20.99% |
| 0 strict 8 | 38.291 | 42.949 | 42.875 | 38.412 | +11.89% |
| 0 fast 1 | 11.322 | 11.365 | 11.389 | 11.328 | +0.46% |
| 0 fast 2 | 17.006 | 17.134 | 17.098 | 16.967 | +0.76% |
| 0 fast 3 | 20.306 | 20.494 | 20.336 | 20.233 | +0.72% |
| 0 fast 4 | 24.013 | 24.572 | 24.566 | 24.017 | +2.31% |
| 0 fast 5 | 27.726 | 31.668 | 31.642 | 27.854 | +13.91% |
| 0 fast 6 | 29.932 | 31.383 | 31.551 | 30.171 | +4.71% |
| 0 fast 7 | 31.789 | 33.094 | 33.470 | 31.952 | +4.43% |
| 0 fast 8 | 34.157 | 35.887 | 35.753 | 34.451 | +4.42% |
| 0 turbo 1 | 11.330 | 11.555 | 11.351 | 11.690 | -0.50% |
| 0 turbo 2 | 17.132 | 17.519 | 16.919 | 17.116 | +0.55% |
| 0 turbo 3 | 20.212 | 20.860 | 20.338 | 20.320 | +1.64% |
| 0 turbo 4 | 23.934 | 24.543 | 24.490 | 24.049 | +2.19% |
| 0 turbo 5 | 27.652 | 31.500 | 31.478 | 27.674 | +13.83% |
| 0 turbo 6 | 29.962 | 31.247 | 30.896 | 30.019 | +3.60% |
| 0 turbo 7 | 31.844 | 33.445 | 32.867 | 31.855 | +4.10% |
| 0 turbo 8 | 34.213 | 35.958 | 35.688 | 34.710 | +3.95% |
| 4096 strict 1 | 13.134 | 13.116 | 13.141 | 13.188 | -0.25% |
| 4096 strict 2 | 19.304 | 19.269 | 19.204 | 19.444 | -0.71% |
| 4096 strict 3 | 22.615 | 23.334 | 22.783 | 22.718 | +1.73% |
| 4096 strict 4 | 26.859 | 28.630 | 28.108 | 27.557 | +4.27% |
| 4096 strict 5 | 32.484 | 36.549 | 36.502 | 32.493 | +12.43% |
| 4096 strict 6 | 38.594 | 40.768 | 40.742 | 38.765 | +5.37% |
| 4096 strict 7 | 42.762 | 50.195 | 50.179 | 42.895 | +17.18% |
| 4096 strict 8 | 46.983 | 51.816 | 51.680 | 47.041 | +10.07% |
| 4096 fast 1 | 13.117 | 13.099 | 13.122 | 13.176 | -0.27% |
| 4096 fast 2 | 19.225 | 19.401 | 19.236 | 19.474 | -0.16% |
| 4096 fast 3 | 22.552 | 22.920 | 22.927 | 22.995 | +0.66% |
| 4096 fast 4 | 26.922 | 28.715 | 28.290 | 27.397 | +4.94% |
| 4096 fast 5 | 32.248 | 36.600 | 36.636 | 32.609 | +12.92% |
| 4096 fast 6 | 36.494 | 38.040 | 37.775 | 37.087 | +3.04% |
| 4096 fast 7 | 39.341 | 40.954 | 40.728 | 39.597 | +3.48% |
| 4096 fast 8 | 42.997 | 44.706 | 44.598 | 43.504 | +3.24% |
| 4096 turbo 1 | 13.226 | 13.152 | 13.101 | 13.452 | -1.59% |
| 4096 turbo 2 | 19.255 | 19.302 | 19.224 | 19.637 | -0.94% |
| 4096 turbo 3 | 22.635 | 22.920 | 22.824 | 22.737 | +0.82% |
| 4096 turbo 4 | 26.936 | 28.369 | 28.138 | 27.153 | +4.47% |
| 4096 turbo 5 | 32.221 | 37.004 | 36.530 | 32.305 | +13.96% |
| 4096 turbo 6 | 36.405 | 37.738 | 37.694 | 36.447 | +3.54% |
| 4096 turbo 7 | 39.232 | 40.774 | 40.702 | 40.288 | +2.46% |
| 4096 turbo 8 | 42.859 | 44.730 | 44.675 | 43.941 | +3.00% |

### Strict replay and spans

The retained change makes `OXE_MINI_METAL_SPANS=1` select standard
attention before session construction. This matches the previous
explicit flash-off configuration and keeps the correct state identity.
The control rejected the default flash setting with spans enabled.

Run `cargo run --release --locked -p oxe-metal --example mini_decode -- "$TARGET" --strict-widths`
with default options and again with spans enabled. Each run generated
64 greedy targets from each of five starting IDs (multiples 2 through
6 of 731), then fed those histories back in blocks. Every width from
1 to 8 matched 320/320 plain winners, all finite FP32 logits bitwise
and the serialized state on the same backend. The winner digest in
both cases was `95e628664c4b03bec600561d230c2013b8975d49b89d38ba69d32a6062c93381`.
This tests linear teacher-forced verification, not a DSpark speedup.

### Rejected layer-stream scheduling

With `OXE_METAL_LAYER_STREAM=1`, the `--profile-widths` example timed
the full 4,096-token Rust prefill in milliseconds. The candidate
deferred draining the command pair until bank reuse and explicitly
drained before the CPU tap callback. Both controls and both trials
returned token 663 and the same full-logit digest
`0e8f26c4f7e502e3bbff12cdabd5f83a94d00d86e9d94be67f4aa21681ecdfec`.
The mean was slightly slower within overlapping ranges. The change
was dropped.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 4,096 prefill | 4364.605500 | 4415.643167 | 4499.432917 | 4542.178584 | +0.09% |
### Rejected vector attention

This separate experiment grouped the two peak and mass reductions
and loaded four consecutive half values in aligned prefix tiles.
SIMD shuffles restored the original lane order before accumulation.
The same width and prefix matrix as above used six timed verifies per
case and twelve at M=8. All intervals reported zero Metal growth.
The strict
4,096-prefix M=8 mean regressed by 3.77%, so this trial was dropped.

All four arms matched 48/48 full-logit digests.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 0 strict 1 | 11.750 | 11.348 | 11.751 | 11.736 | -1.65% |
| 0 strict 2 | 17.772 | 17.570 | 17.772 | 17.785 | -0.60% |
| 0 strict 3 | 21.185 | 21.164 | 20.496 | 20.972 | -1.18% |
| 0 strict 4 | 24.831 | 24.905 | 24.899 | 25.160 | -0.37% |
| 0 strict 5 | 28.684 | 28.700 | 28.404 | 28.257 | +0.29% |
| 0 strict 6 | 33.153 | 33.185 | 32.575 | 32.596 | +0.02% |
| 0 strict 7 | 36.140 | 36.283 | 36.114 | 35.662 | +0.83% |
| 0 strict 8 | 39.029 | 38.992 | 40.633 | 38.708 | +2.43% |
| 0 fast 1 | 11.694 | 11.752 | 12.105 | 11.753 | +1.75% |
| 0 fast 2 | 17.801 | 17.772 | 18.318 | 17.789 | +1.40% |
| 0 fast 3 | 21.159 | 21.190 | 21.540 | 21.105 | +1.10% |
| 0 fast 4 | 24.903 | 24.902 | 24.848 | 24.792 | +0.11% |
| 0 fast 5 | 28.713 | 28.460 | 28.686 | 27.771 | +1.17% |
| 0 fast 6 | 30.925 | 30.844 | 30.924 | 30.761 | +0.13% |
| 0 fast 7 | 32.706 | 32.643 | 32.035 | 32.079 | -0.17% |
| 0 fast 8 | 35.027 | 34.775 | 34.563 | 34.468 | -0.23% |
| 0 turbo 1 | 11.761 | 11.282 | 11.751 | 11.521 | -1.07% |
| 0 turbo 2 | 17.780 | 17.189 | 17.127 | 16.923 | -1.12% |
| 0 turbo 3 | 21.201 | 20.591 | 20.405 | 20.360 | -1.36% |
| 0 turbo 4 | 24.910 | 24.517 | 24.053 | 24.170 | -1.04% |
| 0 turbo 5 | 28.754 | 28.667 | 27.803 | 28.533 | -1.43% |
| 0 turbo 6 | 30.447 | 30.594 | 30.864 | 30.845 | +0.27% |
| 0 turbo 7 | 32.233 | 31.993 | 32.379 | 32.576 | -0.67% |
| 0 turbo 8 | 34.838 | 34.499 | 34.610 | 34.461 | -0.27% |
| 4096 strict 1 | 13.586 | 13.669 | 13.370 | 13.680 | -0.83% |
| 4096 strict 2 | 20.206 | 20.578 | 19.779 | 20.215 | -0.16% |
| 4096 strict 3 | 23.571 | 24.205 | 23.658 | 23.580 | +1.51% |
| 4096 strict 4 | 27.510 | 28.514 | 28.465 | 27.993 | +2.66% |
| 4096 strict 5 | 32.956 | 34.483 | 34.633 | 33.377 | +4.20% |
| 4096 strict 6 | 39.582 | 40.453 | 40.590 | 39.489 | +2.49% |
| 4096 strict 7 | 43.488 | 45.582 | 46.153 | 43.600 | +5.34% |
| 4096 strict 8 | 47.744 | 49.833 | 49.308 | 47.794 | +3.77% |
| 4096 fast 1 | 13.288 | 13.653 | 13.621 | 13.671 | +1.17% |
| 4096 fast 2 | 19.490 | 20.548 | 20.393 | 20.212 | +3.12% |
| 4096 fast 3 | 23.675 | 24.207 | 23.678 | 23.608 | +1.27% |
| 4096 fast 4 | 27.965 | 28.247 | 28.547 | 27.316 | +2.74% |
| 4096 fast 5 | 33.280 | 34.723 | 34.717 | 33.147 | +4.54% |
| 4096 fast 6 | 37.360 | 38.311 | 37.925 | 37.333 | +2.07% |
| 4096 fast 7 | 40.253 | 41.755 | 41.418 | 40.267 | +3.29% |
| 4096 fast 8 | 43.740 | 45.738 | 45.108 | 43.690 | +3.91% |
| 4096 turbo 1 | 13.667 | 13.659 | 13.337 | 13.662 | -1.22% |
| 4096 turbo 2 | 20.208 | 20.526 | 19.713 | 19.964 | +0.17% |
| 4096 turbo 3 | 23.185 | 24.230 | 23.267 | 23.550 | +1.63% |
| 4096 turbo 4 | 27.874 | 28.000 | 27.581 | 27.872 | -0.30% |
| 4096 turbo 5 | 33.359 | 34.659 | 33.764 | 33.369 | +2.54% |
| 4096 turbo 6 | 37.396 | 38.239 | 37.961 | 37.297 | +2.02% |
| 4096 turbo 7 | 40.224 | 41.939 | 41.227 | 40.204 | +3.40% |
| 4096 turbo 8 | 43.589 | 45.613 | 45.729 | 43.648 | +4.71% |

### Spans configuration check

Both arms used the same final projection and attention kernels with
spans enabled. A explicitly disabled flash to reproduce the previous
workaround. B left the flash option unset. The timing rows below
check configuration equivalence, not a kernel speedup. The same
six or twelve call schedule measured milliseconds per verify.

All four arms matched 48/48 full-logit digests.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 0 strict 1 | 11.714 | 11.731 | 11.747 | 11.701 | +0.27% |
| 0 strict 2 | 17.774 | 17.764 | 17.816 | 17.683 | +0.35% |
| 0 strict 3 | 21.370 | 21.160 | 21.331 | 21.297 | -0.41% |
| 0 strict 4 | 25.303 | 25.239 | 25.297 | 24.833 | +0.80% |
| 0 strict 5 | 28.507 | 28.803 | 29.026 | 28.179 | +2.02% |
| 0 strict 6 | 33.571 | 33.516 | 33.555 | 32.857 | +0.97% |
| 0 strict 7 | 36.807 | 36.779 | 36.841 | 35.795 | +1.40% |
| 0 strict 8 | 39.636 | 39.574 | 38.905 | 39.337 | -0.63% |
| 0 fast 1 | 11.712 | 11.425 | 11.262 | 11.755 | -3.32% |
| 0 fast 2 | 17.691 | 17.235 | 16.965 | 17.763 | -3.54% |
| 0 fast 3 | 21.238 | 20.343 | 20.375 | 20.849 | -3.25% |
| 0 fast 4 | 25.112 | 24.940 | 24.808 | 24.830 | -0.39% |
| 0 fast 5 | 28.684 | 28.541 | 28.259 | 28.031 | +0.15% |
| 0 fast 6 | 30.854 | 31.326 | 30.565 | 30.632 | +0.66% |
| 0 fast 7 | 32.572 | 32.474 | 32.583 | 32.183 | +0.47% |
| 0 fast 8 | 35.591 | 35.406 | 35.226 | 35.147 | -0.15% |
| 0 turbo 1 | 11.739 | 11.745 | 11.444 | 11.751 | -1.28% |
| 0 turbo 2 | 17.819 | 17.714 | 17.624 | 17.776 | -0.72% |
| 0 turbo 3 | 21.337 | 21.179 | 20.495 | 21.351 | -2.38% |
| 0 turbo 4 | 25.134 | 25.131 | 24.668 | 25.193 | -1.05% |
| 0 turbo 5 | 29.055 | 29.018 | 28.117 | 29.008 | -1.60% |
| 0 turbo 6 | 31.331 | 31.305 | 30.433 | 30.504 | -0.16% |
| 0 turbo 7 | 33.266 | 33.118 | 32.695 | 32.388 | +0.24% |
| 0 turbo 8 | 35.471 | 35.513 | 35.493 | 35.521 | +0.02% |
| 4096 strict 1 | 13.911 | 13.544 | 13.746 | 13.975 | -2.14% |
| 4096 strict 2 | 21.340 | 21.085 | 20.586 | 21.454 | -2.62% |
| 4096 strict 3 | 25.844 | 25.649 | 25.841 | 25.931 | -0.55% |
| 4096 strict 4 | 30.453 | 30.325 | 30.449 | 30.532 | -0.35% |
| 4096 strict 5 | 37.419 | 37.181 | 37.357 | 37.336 | -0.29% |
| 4096 strict 6 | 43.657 | 43.755 | 43.130 | 43.728 | -0.57% |
| 4096 strict 7 | 49.544 | 49.466 | 48.572 | 49.550 | -1.07% |
| 4096 strict 8 | 54.112 | 53.985 | 53.403 | 54.019 | -0.69% |
| 4096 fast 1 | 13.879 | 13.863 | 13.309 | 13.903 | -2.20% |
| 4096 fast 2 | 21.360 | 21.309 | 20.416 | 21.312 | -2.22% |
| 4096 fast 3 | 25.849 | 25.841 | 24.710 | 25.852 | -2.22% |
| 4096 fast 4 | 30.499 | 30.380 | 29.425 | 30.448 | -1.87% |
| 4096 fast 5 | 37.419 | 37.344 | 36.608 | 37.395 | -1.15% |
| 4096 fast 6 | 41.503 | 41.001 | 40.756 | 41.488 | -1.49% |
| 4096 fast 7 | 45.762 | 45.797 | 44.831 | 45.799 | -1.02% |
| 4096 fast 8 | 49.497 | 50.043 | 49.375 | 49.979 | -0.06% |
| 4096 turbo 1 | 13.877 | 13.273 | 13.902 | 13.811 | -1.85% |
| 4096 turbo 2 | 21.244 | 21.359 | 21.277 | 21.327 | +0.15% |
| 4096 turbo 3 | 25.822 | 25.862 | 25.857 | 25.610 | +0.56% |
| 4096 turbo 4 | 30.288 | 30.502 | 30.307 | 30.477 | +0.07% |
| 4096 turbo 5 | 37.330 | 37.374 | 36.416 | 37.435 | -1.30% |
| 4096 turbo 6 | 41.413 | 41.000 | 41.963 | 41.520 | +0.04% |
| 4096 turbo 7 | 45.587 | 46.227 | 45.447 | 45.985 | +0.11% |
| 4096 turbo 8 | 49.489 | 50.225 | 49.620 | 50.225 | +0.13% |
### MiniCPM5 stage profile

With `OXE_METAL_RESIDENT_PROFILE=decode`, median GPU milliseconds
over twelve timed M=8 strict verifies in separate diagnostic processes.
Counter samples serialize stages. The first row in each pair is the
control and the second is the rejected attention trial.

| Prefix | Arm | GPU | QKV and gate | Attention | Out | Dense | Shared | Routed | Head |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | A | 39.3910 | 7.2556 | 0.6425 | 2.4402 | 0.5078 | 0.8651 | 23.2220 | 3.2623 |
| 0 | B | 39.4136 | 7.2552 | 0.6324 | 2.4323 | 0.5077 | 0.8687 | 23.2517 | 3.2608 |
| 4096 | A | 48.2367 | 7.2682 | 10.0663 | 2.4435 | 0.5125 | 0.8649 | 22.5509 | 3.2633 |
| 4096 | B | 50.2383 | 7.2672 | 12.0995 | 2.4413 | 0.5129 | 0.8634 | 22.5370 | 3.2615 |

At 4,096 tokens the additional 2.03 ms in attention accounts for
almost all the observed GPU regression. Routed work stayed near
22.55 ms.

## Synthetic 1024² image replay

The control uses `image_tile32` for Klein projections and Winograd
products. Each arm uses the `resident_tile_replay` fixtures, one
warmup and one timed replay per process, excluding plan construction.
The Klein input has 512 text and 4,096 image tokens. Fast and turbo
select the same relaxed graph. The independent resident VAE ran
once per strict process. Times are seconds per forward.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| Klein strict | 7.732805916 | 7.242444458 | 7.605614625 | 8.658342292 | -9.41% |
| VAE | 1.614323625 | 1.526829417 | 1.528709208 | 1.686738459 | -7.44% |
| Klein fast | 7.821608500 | 7.242857791 | 7.528813958 | 7.822531875 | -5.58% |
| Klein turbo | 8.802610416 | 7.537583125 | 7.323464458 | 7.889691250 | -10.97% |

Four SIMD groups share 16 Klein keys and values, with the original
eight-key softmax updates. The gate and residual process four channels
per thread. The VAE computes four complete QK blocks in parallel and
consumes them sequentially. The pointwise plan converts weights once
and retains the K multiple-of-16 guard.

Every replay matched its warmup bit for bit with zero reported Metal
growth. All four arms matched the following SHA-256 digests of the
little-endian FP32 outputs.

- Klein strict `8ab1428440df660a32cd9aa872688b864c0f1df6e01a55db066c244c07b544f8`
- VAE strict `091255b3b6cc511d298978bb8783d5fdc44bb6754fbb6d3a9f7e28674d77cc77`
- Klein fast `64e79f27ea03894337ba58c967127d4780e404bf8aff0e97c0963a228e18c309`
- Klein turbo `64e79f27ea03894337ba58c967127d4780e404bf8aff0e97c0963a228e18c309`

## Qwen4 Metal

Qwen4-35B-A3B UD-Q4_K_S with the BF16 DFlash2 companion, 5,120
context, eight workers, both expert shards resident. Each arm ran a
temporary variant of `native_metal_dflash2_edit_parity` with
`OXE_METAL_CERT_HEAD=on`. It set strict greedy for strict only,
reset to strict before prefill and applied the selected decode mode
after prefill. The five prompts were prose (15 IDs), duplicate search
(21), generated code (730), an edit (730 with 512 restored positions)
and code (4,096). Times in seconds exclude prefill. Rows include the
entire final block crossing 64 IDs. Comparison uses the first 64 IDs
including the first prefill winner.

B reserved a 248,320-float replay buffer on first certified use and
merged the top two lower bounds using two SIMD reductions. The chain
lock protects reuse through the synchronous copy. Relaxed runs are
controls because the certificate applies to strict greedy steps.
The candidate also logged single-token catch-up reasons under graph
profiling. Observers can require hidden rows, so the existing catch-up
conditions were preserved.

Strict matched all 320 IDs in every process. Each of the twelve runs
reported zero Metal allocation growth across 64 additional DFlash2
ticks. The strict aggregate increased by 8.27% with DFlash2 and
0.01% with plain decode. Some individual plain timings were slower.
Plain requests materialized the full logits and did not exercise
the certificate. The return control's slower prompt spans and the
variation in unchanged controls limit causal attribution. No default
was switched. The relaxed modes do not have strict parity guarantees.

### Qwen4 strict

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| DFlash2 prose | 1.840855 | 1.803579 | 1.622809 | 1.812052 | -6.20% |
| DFlash2 duplicate | 0.964851 | 0.939829 | 1.014092 | 1.044971 | -2.78% |
| DFlash2 code | 0.913792 | 0.902663 | 0.917803 | 1.118650 | -10.43% |
| DFlash2 edit | 1.269973 | 1.069939 | 1.114960 | 1.298166 | -14.92% |
| DFlash2 4096 | 0.741819 | 0.723288 | 0.795697 | 0.830601 | -3.40% |
| Plain prose | 1.210060 | 1.173530 | 1.180859 | 1.186049 | -1.74% |
| Plain duplicate | 1.173948 | 1.145676 | 1.177804 | 1.147667 | +0.08% |
| Plain code | 1.184244 | 1.139455 | 1.203263 | 1.142108 | +0.70% |
| Plain edit | 1.200009 | 1.182160 | 1.221596 | 1.171351 | +1.37% |
| Plain 4096 | 1.264098 | 1.251499 | 1.338421 | 1.332189 | -0.25% |

Generated counts for DFlash2 in prompt order, including the block crossing the limit. Plain generated 63 in each case.

- A1 63, 64, 67, 66, 66
- B1 63, 64, 67, 66, 66
- B2 63, 64, 66, 66, 66
- A2 63, 64, 67, 66, 66

Total generated tokens divided by total timed seconds

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| DFlash2 tok/s | 56.881 | 59.934 | 59.465 | 53.404 | +8.27% |
| Plain tok/s | 52.218 | 53.459 | 51.454 | 52.681 | +0.01% |

### Qwen4 fast

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| DFlash2 prose | 1.238716 | 1.297534 | 1.315145 | 1.234857 | +5.62% |
| DFlash2 duplicate | 0.749047 | 0.738973 | 0.738857 | 0.678509 | +3.52% |
| DFlash2 code | 0.665427 | 0.665016 | 0.670335 | 0.662020 | +0.60% |
| DFlash2 edit | 1.150933 | 0.795812 | 0.762730 | 1.020142 | -28.21% |
| DFlash2 4096 | 0.555213 | 0.543386 | 0.537283 | 0.555608 | -2.71% |
| Plain prose | 1.279870 | 1.194681 | 1.206588 | 1.197768 | -3.08% |
| Plain duplicate | 1.226069 | 1.155534 | 1.176945 | 1.222382 | -4.74% |
| Plain code | 1.156358 | 1.165390 | 1.180776 | 1.205319 | -0.66% |
| Plain edit | 1.183881 | 1.186772 | 1.195793 | 1.258334 | -2.44% |
| Plain 4096 | 1.311702 | 1.285046 | 1.353071 | 1.328630 | -0.08% |

Generated counts for DFlash2 in prompt order, including the block crossing the limit. Plain generated 63 in each case.

- A1 64, 65, 67, 66, 66
- B1 63, 65, 67, 66, 66
- B2 63, 65, 67, 66, 66
- A2 63, 66, 67, 66, 66

Total generated tokens divided by total timed seconds

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| DFlash2 tok/s | 75.241 | 80.926 | 81.255 | 79.015 | +5.14% |
| Plain tok/s | 51.154 | 52.610 | 51.528 | 50.705 | +2.24% |

### Qwen4 turbo

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| DFlash2 prose | 1.168411 | 1.123447 | 1.166040 | 1.145243 | -1.04% |
| DFlash2 duplicate | 0.712297 | 0.698195 | 0.775464 | 0.676312 | +6.12% |
| DFlash2 code | 0.695537 | 0.658802 | 0.659730 | 0.647682 | -1.84% |
| DFlash2 edit | 1.176439 | 0.796304 | 0.993728 | 0.803087 | -9.57% |
| DFlash2 4096 | 0.541250 | 0.538570 | 0.537384 | 0.532157 | +0.24% |
| Plain prose | 1.245725 | 1.212017 | 1.188810 | 1.229414 | -3.00% |
| Plain duplicate | 1.155175 | 1.164094 | 1.146113 | 1.197806 | -1.82% |
| Plain code | 1.173383 | 1.233892 | 1.151985 | 1.232463 | -0.83% |
| Plain edit | 1.186734 | 1.224620 | 1.180239 | 1.213604 | +0.19% |
| Plain 4096 | 1.266656 | 1.290506 | 1.261338 | 1.302216 | -0.66% |

Generated counts for DFlash2 in prompt order, including the block crossing the limit. Plain generated 63 in each case.

- A1 65, 66, 67, 66, 66
- B1 63, 65, 67, 66, 66
- B2 63, 65, 67, 66, 66
- A2 63, 63, 67, 66, 66

Total generated tokens divided by total timed seconds

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| DFlash2 tok/s | 76.853 | 85.707 | 79.132 | 85.426 | +1.58% |
| Plain tok/s | 52.259 | 51.427 | 53.133 | 51.008 | +1.25% |

### Metal prompt profile

The strict DFlash2 runs also logged these GPU spans in milliseconds
for the 40-layer chain. The 512-row pass builds the shared edit prefix.
These spans exclude decode and the head replay microcheck.

| Case | A1 | B1 | B2 | A2 | Mean change |
|---|---:|---:|---:|---:|---:|
| 730 code | 1100.640 | 1103.301 | 1311.955 | 1400.949 | -3.45% |
| 512 prefix | 792.834 | 796.655 | 820.706 | 949.872 | -7.19% |
| 4096 code | 5192.057 | 5204.440 | 5475.168 | 6514.155 | -8.77% |

The separate `native_metal_progressive_head_bits` runs used
`OXE_METAL_CERT_HEAD=on`. All returned the same FP32 logit digest
`f63714e4dc6f93d6b23156599da1846adb2dfadb2ff3a3d80580de3600d1221f`.


### Relaxed agreement

Number of matching positions out of 320 comparing speculative and
plain sequences in each process. The first divergent token can change
the rest of a continuation. This is neither a distribution test nor
a count of isolated mismatches on identical histories.

| Mode | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| fast | 215 | 276 | 276 | 276 |
| turbo | 215 | 217 | 217 | 217 |

## Checks and remaining limits

- Formatting and both environment documentation tests passed.
- Release library tests passed for int8-gemm (42), kernels-sys (83),
  oxe-metal (7 including ignored tests) and the image Metal filter
  (10 including ignored tests). The Qwen4 engine filter passed 58
  ordinary tests. Physical replays are reported separately above.
- Release Clippy with `--no-deps` passed for the affected packages.
  The kernel, Metal and GPU checks also passed with warnings denied.
  The Qwen4 and server checks reported existing range-loop and
  unfulfilled lint-expectation warnings. The warnings-denied Qwen4
  build failed on those unchanged lines.
- Timing drivers were local adaptations of the repository examples
  and tests. The strict MiniCPM5 width check is included in the tree.
  Model and packed cache directories were read-only during benchmarks.
- The requested MiniCPM5, Klein and VAE latency targets remain open.
  No new residency sets, untracked hazards, concurrent encoder
  schedules or unretained defaults were enabled. No new image norm,
  Winograd layout, 64×64 pointwise tiling, split-half implementation,
  cross-call packed-weight cache or INT8 accumulation scheme is
  claimed. These runs do not qualify a backend for default admission.
