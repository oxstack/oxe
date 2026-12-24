# Wave 8 Apple M4 Pro qualification

Development measurements on Apple M4 Pro, 48 GiB unified memory, macOS,
starting at `22b44984`. Release builds used eight codegen units, LTO off
and incremental compilation off. The tables show short runs on one machine.
Some compilation and GPU work overlapped the initial runs. The second
decode passes below ran separately. No release claim or checkpoint
conversion follows from these tests.

## M8A · FITQ 3.5-bit dense and routed linear projections

`MetalProjection` binds one immutable matrix. The harness prepares
block-major dynamic A8 after the optional signed FWHT-128. Each Metal lane
decodes four channels directly from three 32-bit state words, the preceding
word and four fine words. The cyclic 24-bit state uses six-bit transitions.
There is no lookup table. Integer dots are centered per 128 inputs, then
scaled and accumulated in FP32. Each 16 × 16 tile occupies 112 bytes.
The routed API groups at most 16 tokens by expert and combines outputs
in route order on the host. It submits one command per active expert.
No end-to-end MoE model uses this API by default.

Run the ignored `metal_fitq` tests in `qwen4exp` and `linear_bandwidth` in
`oxe-metal`. Both layouts matched every finite CPU output bit and the two
highest-scoring IDs and scores for K=2048, N=65536, M=1,4,8,16.
The routed test uses beam-packed tiles and checks two experts with different
scales, including a mixed route and rejection of duplicate expert IDs.

A1, B1, B2, A2 ran in that order. B uses seeded synthetic packed weights.
Each timing divides a Metal command duration by 18 dispatches. Decimal
GB/s counts one packed matrix per dispatch even for multiple rows.
This excludes host preparation, copies, queue submission and greedy reduction.

| Layout | M | B1 µs | B1 GB/s | B2 µs | B2 GB/s |
|---|---:|---:|---:|---:|---:|
| Fq3p5 | 1 | 1078.581 | 54.442 | 722.931 | 81.225 |
| Fq3p5 | 4 | 1471.204 | 39.913 | 1470.810 | 39.924 |
| Fq3p5 | 8 | 2892.042 | 20.304 | 2892.722 | 20.299 |
| Fq3p5 | 16 | 5736.097 | 10.237 | 5736.097 | 10.237 |
| T3p5 | 1 | 828.641 | 70.863 | 852.368 | 68.891 |
| T3p5 | 4 | 1468.549 | 39.985 | 1468.671 | 39.982 |
| T3p5 | 8 | 2888.553 | 20.329 | 2885.410 | 20.351 |
| T3p5 | 16 | 5730.164 | 10.248 | 5725.650 | 10.256 |

A uses the existing MiniCPM5 packed Q4_K and Q6_K linear kernels with
synthetic constant bytes, identical matrix shape and M=1. Rates are
rounded by the native probe. Times below derive from those rates and
144 or 210 bytes per 256 weights.

| Kernel | A1 µs | A1 GB/s | A2 µs | A2 GB/s |
|---|---:|---:|---:|---:|
| Q4_K | 1087.86 | 69.4 | 947.27 | 79.7 |
| Q6_K | 446.11 | 246.8 | 449.57 | 244.9 |
| Q6_K | 448.84 | 245.3 | 448.11 | 245.7 |
| Q4_K | 420.83 | 179.4 | 420.83 | 179.4 |

The 4.5 bpw Q4_K kernel does not represent the mixed quantization of a
4.8 bpw Q4_K_M checkpoint. The packed Q6_K kernel uses 6.5625 bpw.
The 3.5-bit kernel missed the requested 1.30–1.80× speedup against
warmed controls. Smaller weights alone did not offset the decode cost.

The offline diagonal-Hessian helper runs two beam passes, forcing the
last three symbols to close the trellis. `pack::cyclic_sqnr` checked
the packed bytes with an independent reference decode. Width 16, input
8 sin(0.119 i) in code units and diagonal weights 1 + (i mod 7) gave
**18.3831 dB**. Zero inputs produced no NaN. Nonfinite inputs and
Hessian entries were rejected. This synthetic tile falls short of 22 dB.
There is no per-layer quality qualification or automatic promotion.

## M8B · Strict MiniCPM5 15B Q4_K_M

Use `mini_decode` with the model and `--chain`, resident Metal, split
attention, FP16 KV, context 4352, no sidecar, no hidden taps. A steps one
token synchronously. B submits eight dependent greedy ticks, waits for
completion, then reads the published prefix. Each arm resets the engine
and emits 64 winners. Times are wall milliseconds excluding KV comparison.
All three runs matched 320/320 unique IDs and serialized state against
plain decoding, with 0 B change in Metal allocations after warmup.
Forced first-winner stops and shrinking an eight-tick commit to two
both passed continuation replay.

### Initial release ABBA

| Seed | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 1462 | 734.004 | 720.685 | 720.130 | 728.400 |
| 2193 | 733.259 | 718.503 | 730.325 | 733.914 |
| 2924 | 726.340 | 717.496 | 717.748 | 726.486 |
| 3655 | 729.231 | 717.419 | 718.685 | 725.598 |
| 4386 | 725.522 | 717.548 | 720.086 | 743.714 |

Mean elapsed time went from 730.647 to 719.862 ms (-1.48%).

### Profiled release ABBA

| Seed | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 1462 | 762.654 | 742.712 | 751.542 | 801.655 |
| 2193 | 893.168 | 882.060 | 835.337 | 835.136 |
| 2924 | 770.516 | 748.975 | 748.443 | 761.386 |
| 3655 | 762.002 | 749.256 | 742.693 | 745.749 |
| 4386 | 761.367 | 751.561 | 747.550 | 756.598 |

Mean elapsed time went from 785.023 to 770.013 ms (-1.91%).

With `OXE_METAL_RESIDENT_PROFILE=wall`, mean GPU end-to-next-start
gap within the chained arms was 714.91 µs over 70 boundaries. Mean
summed GPU duration divided by arm wall time was 99.25%. This includes
host readback between buffers. Wave 6 allowed two buffers in flight.
The earlier 0.64 µs gap did not carry over.

### Separate release ABBA

| Seed | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 1462 | 753.940 | 748.851 | 744.115 | 760.428 |
| 2193 | 746.765 | 720.546 | 749.398 | 758.305 |
| 2924 | 757.503 | 747.942 | 750.546 | 760.046 |
| 3655 | 758.997 | 726.495 | 739.536 | 758.090 |
| 4386 | 761.440 | 733.722 | 731.862 | 760.617 |

Mean elapsed time went from 757.613 to 739.301 ms (-2.42%).

The server stream test compared a cancelled request followed by replay
against depth-zero greedy generation. Its chained commands held
9,356,902,400 allocated bytes. Up to 16 EOG IDs can terminate publication.
String stops and cancellation use host-side rewind. Already encoded work
can continue to the end of the bounded command. Only the live prefix is
committed and discarded V padding is cleared. The GPU does not interrupt
scheduled matrix kernels. A short request can therefore pay for unused
ticks. The profiled run also had individual regressions, including B1
versus A2 for seed 3655. `OXE_METAL_CHAIN=on` is opt-in. Auto stays off.

## M8C · Cold strict prefill

Inputs repeat the sixteen multiples of 731 starting at 731. Each arm
starts at position zero. These are wall milliseconds through the final
logits, excluding checkpoint load, text tokenization and network delivery.
The MiniCPM5 probe also reads the first winner. The tests use 8448 context
slots. They do not establish 16K behavior.

MiniCPM5 uses the `mini_decode --long` probe with
`model/mini-long-prefill`. A uses the existing direct FP16 fragment reads.
B adds `mini-stage8` to share a 32-position K/V tile among eight query
heads and skip the first overwrite barrier. Each column is one process
in ABBA order, with rows in execution order.

| Rows | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 4096 | 4221.369 | 5840.585 | 4708.674 | 4555.879 |
| 8192 | 9495.692 | 14970.747 | 11411.842 | 10965.564 |
| 8192 | 9708.836 | 11846.251 | 11414.766 | 11305.787 |
| 4096 | 4263.932 | 5018.489 | 4737.510 | 5704.721 |

The first 4096-row call in each process added 1 MiB. Every subsequent
call had 0 B growth. Each first token was 731. SHA-256 over the finite
full FP32 logits followed by serialized state matched across all arms.

- 4096 rows `4326446d349ec6b91f79e68f8587be7847607aa0a39b0005704345a2a76309ff`
- 8192 rows `4c56af772f73b6c2088954c8075582bd729ef9f41fb0419decfc48f0dc492092`

Shared staging regressed both lengths. Some early arms overlapped other
work. Keep direct reads and the production 4096-row cap; the experimental
`mini-stage8` feature was removed after this ABBA. The longer
experimental path requires at least 24 GiB recommended working set.

Qwen4 35B A3B UD-Q4_K_S used `native_metal_long_prompt` in the server
library tests with `flash`, eight threads and resident experts. The log
confirmed 40 layers per Metal prefill. The long prompt graph is separate
from the narrow step encoder. These are baseline replays without a
Qwen4 schedule change. Full-logit SHA-256 matched at each length.

| Rows | GPU ms | Wall ms | Logit SHA-256 |
|---|---:|---:|---:|
| 4096 | 5162.242 | 5244.893 | `85ef0bbef6fce8721a736b2dc0480d342adf2d68efb86fc6865a1b567524949d` |
| 8192 | 10603.573 | 10703.495 | `41734d0ddbe899cb0bc8e7050aa3054efd339f4cfb3e38374e76bbb5e7351504` |
| 8192 | 10707.643 | 10803.355 | `41734d0ddbe899cb0bc8e7050aa3054efd339f4cfb3e38374e76bbb5e7351504` |
| 4096 | 5291.487 | 5368.615 | `85ef0bbef6fce8721a736b2dc0480d342adf2d68efb86fc6865a1b567524949d` |

No 10–25% improvement was demonstrated. Qwen4 allocation growth and
cross-backend numerical quality were not measured in this run.

## M8D · Qwen4 greedy Rust controls

Run `native_metal_modes_abba` with built-in MTP depth 3, context 5120,
eight threads, prewarm enabled and Metal auto. Both model variables
select the first shard. Restore the strict prompt snapshot before each
arm. The order is plain, strict, fast, turbo, turbo, fast, strict, plain.
Rates use 64 winners over mean elapsed time including any overshoot.
The edit restores a 512-token anchor. Equality compares the first 64
IDs with the first plain arm. Plain and speculative strict matched
320/320 positions in each run.

Wave 7 Rust needed 20, 21 and 23 calls at depth three. The relaxed
controls can change expert routing, draft vocabulary and target scores
before an operator is proposed. A two-sided token lock cannot require
a missing method call. The guard selects strict controls for recognized
Rust signatures, Rust fences and checked-add instructions in the last
1024 prompt tokens on greedy resident Qwen4. This preserves the existing
lock table and sampling path. It changes several controls together, so
the data cannot isolate any single lock or pruning threshold.

### Initial run

| Case and prompt tokens | Arm | First ms | Last ms | tok/s | Calls | Matches plain |
|---|---:|---:|---:|---:|---:|---:|
| Prose 15 | Plain | 1219.087 | 1184.822 | 53.25 | 64 / 64 | true / true |
| Prose 15 | Strict | 927.206 | 914.617 | 69.5 | 34 / 34 | true / true |
| Prose 15 | Fast | 1668.401 | 946.693 | 48.95 | 32 / 33 | false / false |
| Prose 15 | Turbo | 980.401 | 869.200 | 69.2 | 28 / 34 | false / false |
| Rust 21 | Plain | 1233.804 | 1228.343 | 51.99 | 64 / 64 | true / true |
| Rust 21 | Strict | 625.535 | 619.841 | 102.78 | 20 / 20 | true / true |
| Rust 21 | Fast | 616.402 | 626.274 | 103.0 | 20 / 20 | true / true |
| Rust 21 | Turbo | 647.133 | 642.796 | 99.23 | 20 / 20 | true / true |
| Edit 730 | Plain | 1263.763 | 1171.818 | 52.55 | 64 / 64 | true / true |
| Edit 730 | Strict | 704.427 | 630.154 | 95.91 | 18 / 18 | true / true |
| Edit 730 | Fast | 640.029 | 632.361 | 100.6 | 18 / 18 | true / true |
| Edit 730 | Turbo | 655.671 | 647.757 | 98.2 | 18 / 18 | true / true |
| Repeated code 4096 | Plain | 1325.836 | 1302.620 | 48.7 | 64 / 64 | true / true |
| Repeated code 4096 | Strict | 462.700 | 403.758 | 147.73 | 10 / 3 | true / true |
| Repeated code 4096 | Fast | 396.886 | 401.969 | 160.23 | 3 / 3 | true / true |
| Repeated code 4096 | Turbo | 397.966 | 400.898 | 160.23 | 3 / 3 | true / true |
| JSON 24 | Plain | 1233.906 | 1184.410 | 52.93 | 64 / 64 | true / true |
| JSON 24 | Strict | 617.706 | 621.966 | 103.25 | 14 / 14 | true / true |
| JSON 24 | Fast | 718.465 | 832.641 | 82.52 | 20 / 20 | false / false |
| JSON 24 | Turbo | 747.942 | 751.707 | 85.35 | 31 / 31 | false / false |

### Separate run

| Case and prompt tokens | Arm | First ms | Last ms | tok/s | Calls | Matches plain |
|---|---:|---:|---:|---:|---:|---:|
| Prose 15 | Plain | 1274.744 | 1233.215 | 51.04 | 64 / 64 | true / true |
| Prose 15 | Strict | 980.685 | 909.080 | 67.73 | 34 / 34 | true / true |
| Prose 15 | Fast | 868.648 | 895.261 | 72.57 | 33 / 33 | false / true |
| Prose 15 | Turbo | 920.268 | 790.045 | 74.84 | 37 / 31 | false / false |
| Rust 21 | Plain | 1239.451 | 1233.179 | 51.77 | 64 / 64 | true / true |
| Rust 21 | Strict | 630.157 | 618.463 | 102.51 | 20 / 20 | true / true |
| Rust 21 | Fast | 613.329 | 619.889 | 103.79 | 20 / 20 | true / true |
| Rust 21 | Turbo | 620.561 | 611.497 | 103.89 | 20 / 20 | true / true |
| Edit 730 | Plain | 1279.671 | 1248.837 | 50.62 | 64 / 64 | true / true |
| Edit 730 | Strict | 629.326 | 844.730 | 86.84 | 17 / 19 | true / true |
| Edit 730 | Fast | 635.188 | 716.989 | 94.66 | 18 / 19 | true / true |
| Edit 730 | Turbo | 629.059 | 633.070 | 101.42 | 18 / 18 | true / true |
| Repeated code 4096 | Plain | 1340.134 | 1384.568 | 46.98 | 64 / 64 | true / true |
| Repeated code 4096 | Strict | 471.727 | 452.316 | 138.52 | 10 / 3 | true / true |
| Repeated code 4096 | Fast | 392.829 | 436.429 | 154.35 | 3 / 3 | true / true |
| Repeated code 4096 | Turbo | 404.780 | 414.043 | 156.32 | 3 / 3 | true / true |
| JSON 24 | Plain | 1235.784 | 1238.161 | 51.74 | 64 / 64 | true / true |
| JSON 24 | Strict | 631.490 | 603.336 | 103.66 | 14 / 14 | true / true |
| JSON 24 | Fast | 732.762 | 722.543 | 87.95 | 20 / 20 | false / false |
| JSON 24 | Turbo | 758.977 | 754.131 | 84.59 | 31 / 31 | false / false |

Rust used 20 calls and matched plain in every guarded arm. The second
run ordered the three rates, but the first did not. The guarded modes
use the same strict algorithm, so small timing differences do not
establish a repeatable turbo advantage.

For all three modes, the first complete generated function from each
probe was checked separately. The signed maximum function compiled
and passed 25 pairs including both i32 bounds. The duplicate finder
failed rustc E0277 because it indexed a boolean vector with a u32.
The edit now emits `x.checked_add(7).unwrap()`. It compiled and passed
ordinary inputs, but panicked on i32::MAX. The quality gate remains
open. Equal target tokens cannot guarantee correct generated Rust.
