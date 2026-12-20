# Qwen4-35B on M4 Pro outside the routed experts

Internal comparison with main at `8984135f`. See the [receipts](QWEN4-M4-NON-MOE.json)
for individual rates, request wall times, token and score hashes, binary
hashes, full-vocabulary hashes, GPU intervals and host times.

## Seven strict requests

Apple M4 Pro with 16 GPU cores and 48 GiB, macOS 27.3, local
Qwen4-35B-A3B UD-Q4_K_S with the existing 18.06 GiB R4 sidecar.
Rust 1.100.1, release server with flash, LTO off and eight codegen units.
The [live harness](../../tools/lab/m4-night/live.py) used port 28739,
context 18432, ubatch 2048, eight threads, no idle reprefill and a
fresh XDG cache per process. Built-in MTP depth three, repeat penalty
one, greedy exactness enabled, then temperature 0.6 and seed 42.
Only warm edit reused a prompt (985 tokens).

Median tokens/s from three fresh processes per arm in A B B A A B
order. A is main and B includes the Metal changes. The first two rows
use whole-prompt throughput. The other five use generation throughput.
Small differences can fall within run-to-run variation.

| Workload | Main | Candidate | Change |
| --- | ---: | ---: | ---: |
| 4K prefill | 681.89 | 704.06 | +3.25% |
| 16K prefill | 686.57 | 715.71 | +4.24% |
| Prose | 68.27 | 68.71 | +0.65% |
| Code | 72.42 | 72.92 | +0.69% |
| Cold edit | 112.84 | 118.73 | +5.22% |
| Warm edit | 144.32 | 145.12 | +0.56% |
| Sampled | 79.37 | 79.71 | +0.43% |

Median uninstrumented chain GPU spans in milliseconds follow.

| Prompt | Main | Candidate |
| --- | ---: | ---: |
| 4096 | 5715.08 | 5523.17 |
| 16384 | 22843.34 | 21829.92 |
| 985 | 1463.90 | 1431.92 |

## Where the time goes

The dense `panel16` suffix denotes half weights. Four SIMD groups
already compute a 64 by 64 tile in K steps of 32, using half operands
and FP32 matrix accumulators. The large recurrent QKV projection is
4096 by 2048 by 8192 at 4K. Its 30 layers perform 4.12 trillion
floating-point operations counting each multiply-add as two.

An isolated 4096 by 8192 output with K of 2048 took 23.50 GPU ms
using the existing packed path (about 5.85 TFLOP/s). Direct slab loads
took 25.41 ms and direct activation and weight loads took 40.52 ms.
Prepacked contiguous fragments for both operands took 24.63 ms even
before packing. These are medians of seven zero-input dispatches.
A Q8 step experiment unrolling the K loop twice gave inconsistent
results. None of those variants shipped.

The WY transform already works in eight-token blocks. Directly
constructing the scaled transposed key in SIMD registers keeps the
solve and accumulation order and eliminates 16 scratch round trips
per block. Sparse attention now looks up the four value offsets once
per 32 positions. A SIMD prefix sum compacts selected pools in order
and assigns ties to earlier positions, including partial groups.
The selector and value changes apply to both prefill and verification.

## Instrumented intervals

A separate pair of diagnostic builds split prefill at each kernel
dispatch and used stage-boundary timestamp samples in two 4096-sample
buffers. The step profiler used `OXE_METAL_STEP_PROFILE=1`.
The tables give one run per build (diagR on main and diagC on the
candidate). Counter collection changes scheduling. GPU intervals can
overlap and include waiting. Their sum cannot partition a previous
run or establish per-kernel host wall time. Wall measures submission
through completion for prefill and the step profiler's elapsed time
for decode. CPU Z runs concurrently with Metal. The first baseline
diagnostic (diagA) overlapped other tests during later requests and
was repeated in isolation. The repeat took 6314 ms for 4K versus
5519 ms on the first diagnostic, with longer intervals even for
unchanged kernels. For comparison the first 4K run measured 437 ms
for WY, 333 ms for attention and 67 ms for pool selection. Use the
ordinary runs above to judge the end-to-end effect.

### Prefill in milliseconds

Projection prefixes distinguish uses of the same kernel. The unprefixed
pair is shared gate/up. Hyperconnection projections use down and up.
The projection named proj includes recurrent and attention output.

| Interval | 4K main | 4K candidate | 16K main | 16K candidate |
| --- | ---: | ---: | ---: | ---: |
| Valid samples | 1 | 1 | 1 | 1 |
| `wall` | 6341.297 | 5552.828 | 25500.022 | 21724.525 |
| `gpu` | 6313.970 | 5525.644 | 25464.722 | 21692.719 |
| `qwen_pair4` | 1049.946 | 889.950 | 3949.201 | 3465.616 |
| `qkv_panel16` | 807.224 | 705.902 | 3231.632 | 2816.135 |
| `cpu` | 702.103 | 698.668 | 2908.618 | 2853.784 |
| `qwen_down` | 657.471 | 575.615 | 2562.722 | 2242.846 |
| `proj_panel16` | 539.000 | 471.672 | 2131.026 | 1874.840 |
| `gdn_wy` | 477.098 | 320.875 | 1909.376 | 1287.857 |
| `qsa` | 360.393 | 264.935 | 1855.233 | 1459.997 |
| `down_panel16` | 291.923 | 256.989 | 1087.588 | 952.635 |
| `up_panel16` | 276.182 | 241.338 | 1087.877 | 949.054 |
| `query_panel16` | 270.436 | 235.279 | 1071.098 | 938.713 |
| `qwen_pair_iq4` | 261.234 | 260.898 | 1168.252 | 1004.715 |
| `expert_scores4` | 222.293 | 188.340 | 987.726 | 846.229 |
| `panel_pair16` | 135.673 | 118.874 | 533.664 | 469.625 |
| `qsa_rope` | 123.646 | 136.537 | 1184.431 | 746.648 |
| `gate_rows` | 114.722 | 105.088 | 237.375 | 184.094 |
| `hc_mix` | 110.070 | 108.114 | 397.348 | 395.034 |
| `hc_norm` | 109.634 | 108.437 | 438.865 | 434.749 |
| `expert_post` | 92.365 | 92.395 | 732.342 | 570.209 |
| `qsa_indices` | 77.051 | 59.288 | 1181.353 | 765.831 |
| `recurrent_gates` | 75.345 | 67.535 | 244.265 | 214.686 |
| `shared_down_panel16` | 68.333 | 59.478 | 269.904 | 237.317 |
| `recurrent_conv` | 57.965 | 60.373 | 308.925 | 275.272 |
| `hc_inject` | 52.345 | 51.055 | 202.814 | 201.996 |
| `qsa_cache` | 51.499 | 89.226 | 959.772 | 473.887 |
| `qwen_swish` | 48.813 | 48.039 | 178.362 | 273.213 |
| `hc_post` | 48.074 | 48.272 | 193.476 | 193.093 |
| `ple_key_panel17` | 35.357 | 38.563 | 99.218 | 121.138 |
| `kv_panel_pair16` | 35.005 | 30.796 | 135.401 | 118.506 |
| `query_expand8` | 29.128 | 18.544 | 184.566 | 279.873 |
| `recurrent_norm` | 24.436 | 23.878 | 96.123 | 95.339 |
| `iq_panel17` | 17.709 | 15.530 | 69.522 | 60.667 |
| `qkv_expand8` | 12.622 | 11.848 | 13.781 | 13.070 |
| `gdn_gram` | 11.733 | 11.221 | 45.622 | 44.998 |
| `down_expand8` | 11.598 | 9.578 | 6.648 | 6.913 |
| `qsa_gate` | 8.073 | 7.749 | 31.576 | 31.510 |
| `shared_act` | 7.794 | 7.630 | 36.893 | 37.016 |
| `shared_scale` | 6.840 | 6.676 | 28.010 | 27.707 |
| `ple_value_panel17` | 6.131 | 6.130 | 25.337 | 24.297 |
| `ik_panel17` | 4.899 | 4.280 | 17.798 | 15.578 |
| `proj_expand8` | 4.463 | 4.542 | 4.466 | 4.406 |
| `hc_silu` | 3.737 | 3.661 | 12.701 | 12.731 |
| `expand_pair8` | 3.621 | 3.308 | 2.998 | 2.962 |
| `expert_reset` | 3.323 | 0.243 | 1.245 | 1.408 |
| `ple_conv` | 2.110 | 2.091 | 8.348 | 8.369 |
| `up_expand8` | 2.037 | 2.060 | 2.166 | 2.171 |
| `ple_mix` | 1.985 | 1.894 | 7.726 | 7.767 |
| `expert_choose` | 1.673 | 1.476 | 6.871 | 6.158 |
| `shared_down_expand8` | 1.387 | 1.437 | 1.630 | 1.200 |
| `expert_tiles` | 1.087 | 0.989 | 3.472 | 3.017 |
| `hc_init` | 0.981 | 1.029 | 4.033 | 4.215 |
| `kv_expand_pair8` | 0.878 | 0.894 | 0.820 | 0.869 |
| `recurrent_history` | 0.393 | 0.324 | 0.258 | 0.210 |
| `expert_assign` | 0.278 | 0.210 | 0.826 | 0.770 |
| `qsa_pool` | 0.076 | 0.068 | 0.378 | 0.367 |
| `qsa_pool_store` | 0.038 | 0.037 | 0.112 | 0.109 |
| `qsa_tail` | 0.022 | 0.021 | 0.028 | 0.027 |
| `ple_history` | 0.004 | 0.007 | 0.007 | 0.003 |

### Mean step milliseconds

These are verification widths across the same seven requests. T=1 covers single-row steps in this workload. Invalid timestamp samples were dropped. Draft calls and host detail are in the receipts.

| Interval | T=1 main | T=1 candidate | T=4 main | T=4 candidate |
| --- | ---: | ---: | ---: | ---: |
| Valid samples | 11 | 9 | 124 | 126 |
| `wall` | 24.582 | 24.646 | 37.432 | 36.178 |
| `gpu` | 24.279 | 24.291 | 36.444 | 35.275 |
| `GateUp` | 3.632 | 3.681 | 8.156 | 8.283 |
| `GdnQkv` | 3.406 | 3.441 | 3.527 | 3.549 |
| `pass_sum_less_gpu` | 3.224 | 3.281 | 8.275 | 9.240 |
| `Z` | 3.219 | 3.207 | 3.241 | 3.242 |
| `Down` | 2.278 | 2.297 | 4.348 | 4.371 |
| `Head` | 1.791 | 1.796 | 2.457 | 2.453 |
| `Attention` | 1.685 | 1.536 | 2.975 | 2.448 |
| `Output` | 1.683 | 1.693 | 1.861 | 1.867 |
| `Router` | 1.436 | 1.444 | 1.737 | 1.699 |
| `HyperDown` | 1.408 | 1.420 | 2.432 | 2.434 |
| `HyperRaise` | 1.232 | 1.253 | 1.703 | 1.652 |
| `Norm` | 1.169 | 1.174 | 1.710 | 1.734 |
| `Shared` | 1.126 | 1.137 | 1.730 | 1.731 |
| `Query` | 0.808 | 0.815 | 0.863 | 0.852 |
| `Conv` | 0.653 | 0.733 | 1.828 | 1.649 |
| `Gdn` | 0.352 | 0.356 | 0.513 | 0.515 |
| `Index` | 0.343 | 0.289 | 1.304 | 0.830 |
| `Rope` | 0.338 | 0.349 | 0.342 | 0.335 |
| `SharedDown` | 0.337 | 0.337 | 2.570 | 3.452 |
| `Ple` | 0.234 | 0.242 | 0.431 | 0.441 |
| `Value` | 0.217 | 0.211 | 0.371 | 0.370 |
| `Key` | 0.139 | 0.141 | 0.360 | 0.370 |
| `gather` | 0.023 | 0.027 | 0.238 | 0.182 |
| `Argmax` | 0.018 | 0.019 | 0.022 | 0.021 |
| `Post` | 0.000 | 0.000 | 0.238 | 0.216 |
| `Screen` | 0.000 | 0.000 | 0.000 | 0.000 |

## Exactness

All 848 generated IDs matched across builds, including the seeded
48-token sample. The six greedy winning-score digests also matched
between builds. The candidate with speculation disabled matched
800/800 greedy IDs. This tests one sampled trajectory.

The final FP32 prefill vectors for 44, 53, 985, 4096 and 16384 tokens
each contained 248320 finite values and matched byte for byte (cosine
1.0, maximum 0 ULP). The 44-token prompt occurs twice and the last
capture is retained. Warm edit has no new prefill. These same-backend
comparisons do not measure accuracy against an independent reference.

Plain and speculative score digests differed on prose and code despite
matching IDs, as in the prior routed experiment. The plain run overlapped
Clippy and contributes only to the ID check. Each speculative run was
checked against the same inputs and reference IDs. The rates exclude the
instrumented runs and the plain run.

## Local checks

Rust 1.100.1 passed `cargo fmt --check`,
`cargo clippy --locked -p server --features flash --bin oxe-server`
and `cargo test --locked -p gguf --test env_documented`. Both
`metal_step.sh --full-head` and `metal_window.sh` passed on the device,
including the zero-score threshold case with a late winner. The SDK
tree scan passed. No models were downloaded.
