# Qwen4 routed Metal measurements on M4 Pro

Internal comparison against rebased #514 (`c19b48a1`). The [receipts](QWEN4-M4-ROUTED.json)
record request hashes, rates, cache hits, binary hashes, GPU intervals and
full-vocabulary prefill digests. This experiment did not reach a 2× speedup.

## What limits prefill?

`panel16` selects packed half weights in dense projections. The resident
graph routes up to 6,144 tokens together. It groups by expert, assigns
64 routes per tile and selects 1–4 groups of 16 rows for the last tile.
For 4,096 tokens there are 32,768 routes per layer. Perfectly balanced
routing would fill two tiles per expert. The 16K graph uses bands of
6,144, 6,144 and 4,096 tokens within the existing scratch bound.

The previous [OXIL report](QWEN4-M4-OXIL.md) measured separate dense
and expert intervals. Here the baseline 4K graph took 5,731 GPU ms.
The three expert stages accounted for 1,774 ms (31%). Even eliminating
all three would give about 1.45× on that graph with other work fixed.

### Route occupancy experiment

GPU milliseconds at equal useful route count on one layer. Each cell
is the median of five command buffers with 512 tiles per dispatch and
4, 2 or 1 dispatches for 16, 32 or 64 valid rows. The test reused the
same route pattern for each dispatch, zero activations and local R4
weights from layers 8 and 0. These isolate the projection kernels.
They exclude routing, swish, postprocessing and host work.

| Projection | 16 | 32 | 64 |
| --- | ---: | ---: | ---: |
| Q4_K gate/up | 37.47 | 28.72 | 24.93 |
| Q5_K down | 20.56 | 15.11 | 13.13 |
| IQ4_XS gate/up | 63.29 | 37.47 | 27.86 |
| IQ4_XS paired loads and SIMD lookup through 32 rows | 50.70 | 35.52 | 27.87 |

The IQ4_XS change shares a packed load across two channels and distributes
the 16 levels across SIMD lanes. It keeps half rounding and FP32 matrix
accumulation. Full tiles retain the existing path. Double buffering the
K panels took 25.63 ms for a full Q4_K gate/up tile workload, and two-way
loop unrolling took 29.15 ms. Both were dropped. A separate wide-tile prototype kept four SIMD
groups, a 64-channel output tile and a K step of 32. Each SIMD group
accumulated twice or four times as many rows. At a fixed 32,768
routes per layer, the median of five GPU times in ms was

| Projection | 64 | 128 | 256 |
| --- | ---: | ---: | ---: |
| Q4_K gate/up | 25.35 | 320.58 | 477.17 |
| Q5_K down | 13.30 | 192.79 | 248.94 |
| IQ4_XS gate/up | 28.12 | 330.34 | 492.18 |

These fixed-width dispatches used the same local weights with cyclic
expert indices and full tiles. A diagnostic CPU build ran concurrently
with this sweep. The wider variants increase live accumulators and
threadgroup storage. The timestamps alone cannot prove register spills.
They were discarded before live parity testing.

## Four-token verification

A separate fixed-route test issued 40 direct dispatches over 20 experts
per layer with 12 singletons, five pairs, two triples and one quadruple.
The median of seven buffers for Q4_K gate/up at four SIMD groups went
from 6.71 to 6.46 ms with paired scale/minimum reads. IQ4_XS went from
12.95 to 11.53 ms with SIMD lookup. The original IQ4_XS times at 1, 2,
4 and 8 SIMD groups were 12.69, 12.70, 12.95 and 13.02 ms. These data
point to dequantization cost, with limited benefit from dispatch width
alone. The step already fuses gate/up and SwiGLU and reads aligned uint4
stripes for short Q4_K and Q5_K tiles.

Effective GB/s counts distinct expert visits times 1,893,990.4 bytes
per mean slot divided by summed gate/up and down seconds. It excludes
activation traffic and does not measure physical DRAM bandwidth. A dense
Q8 vocabulary projection has a different layout, reuse and arithmetic
cost. The measurements cannot attribute all of the gap to a single cause.

## Live method

Apple M4 Pro, 16 GPU cores, 48 GiB, macOS 27.3 (26C62), Rust 1.100.1.
Local Qwen4-35B-A3B UD-Q4_K_S and prewarmed 18.06 GiB R4 sidecar.
Both release builds used `cargo build --release --locked -p server --features flash --bin oxe-server`
with LTO off and eight codegen units. Requests follow
[live.py](../../tools/lab/m4-night/live.py) with a fresh XDG cache per
process, context 18,432, ubatch 2,048, eight threads, built-in depth-three
MTP and idle reprefill disabled. Repeat penalty 1, strict greedy with
exactness receipts, then temperature 0.6 with seed 42. Only warm edit
reused the 985-token edit prompt. The first candidate startup overlapped
local Clippy. The next two pairs ran without a concurrent build.
An interrupted baseline with a second client on the same port was
discarded and rerun in isolation. The second completed baseline was
unusually slow on long prompts. Small changes are within run-to-run
variation and do not establish sustained speedups.

Rates in tokens/s are medians of three fresh processes per arm.
The long inputs use whole-prompt rates and the remaining cases use
generation rates. The 4K ranges were 646.68–693.60 and 675.55–694.14.
The 16K ranges were 641.11–686.48 and 685.31–686.41. The measured
changes were replayed on top of merge commit `8984135f` after testing.
The Qwen4 Metal sources were unchanged by that rebase.

| Workload | Baseline | Candidate | Change |
| --- | ---: | ---: | ---: |
| 4K prefill | 677.88 | 680.52 | +0.39% |
| 16K prefill | 682.50 | 685.96 | +0.51% |
| Prose | 68.87 | 69.03 | +0.23% |
| Code | 72.45 | 73.14 | +0.95% |
| Cold edit | 108.10 | 110.23 | +1.97% |
| Warm edit | 144.55 | 145.90 | +0.93% |
| Sampled | 79.60 | 80.44 | +1.06% |

## GPU counters

Separate builds split compute encoders around the indicated work and
sampled GPU timestamps. These passes change scheduling and omit some
work. Dense covers packed single panels only. Routing and expert post
are outside the three projection intervals. T=4 samples span the seven
requests. We discarded invalid timestamps, so step means are unpaired.
The two baseline runs used the same binary. The candidate diagnostic
binary embedded the revised shaders.

| Interval (ms unless noted) | Baseline 1 | Baseline 2 | Candidate |
| --- | ---: | ---: | ---: |
| 4K GPU total | 5730.66 | 5740.84 | 5675.66 |
| 4K packed dense | 1963.52 | 1963.43 | 1984.29 |
| 4K gate/up | 1150.41 | 1150.97 | 1154.45 |
| 4K SwiGLU | 48.39 | 48.30 | 48.09 |
| 4K down | 575.47 | 575.77 | 581.11 |
| 4K routed sum | 1774.26 | 1775.04 | 1783.65 |
| 16K GPU total | 23087.09 | 22863.31 | 23286.15 |
| 16K packed dense | 7858.19 | 7781.61 | 7948.78 |
| 16K gate/up | 4517.62 | 4471.18 | 4553.80 |
| 16K SwiGLU | 177.64 | 177.14 | 177.07 |
| 16K down | 2277.93 | 2244.16 | 2293.97 |
| 16K routed sum | 6973.19 | 6892.48 | 7024.84 |
| Valid T=4 steps | 130 | 125 | 126 |
| T=4 expert visits | 784.22 | 777.03 | 783.02 |
| T=4 gate/up | 8.23 | 8.20 | 7.73 |
| T=4 down | 4.36 | 4.35 | 4.31 |
| T=4 routed sum | 12.58 | 12.55 | 12.05 |
| T=4 effective GB/s | 118.05 | 117.28 | 123.11 |
| T=4 attention | 3.15 | 3.10 | 3.05 |
| T=4 router | 1.71 | 1.72 | 1.70 |
| T=4 head | 2.45 | 2.45 | 2.45 |
| T=4 GPU total | 36.57 | 36.47 | 36.05 |

T=4 gate/up accounts for most of the measured reduction. The 4K and
16K routed sums increased in the candidate counter run. The IQ4_XS
tail optimization won its isolated workload, but the counters do not
show a corresponding whole-prompt routed speedup.

## Exactness and limits

Across the seven strict requests the same-mode comparisons matched
all 848 generated IDs, including 48 sampled IDs, and the six greedy
position, ID and winning FP32 score digests. The seeded comparison
checks one trajectory only. The candidate also matched all 800 greedy
IDs with speculation disabled. As in the OXIL report, the plain and
speculative score digests differed for prose and code.

The diagnostic builds captured the final prefill FP32 vector for each
distinct input length (44, 53, 985, 4,096 and 16,384). The shared
44-token input was captured last on sampled generation. Warm edit
reused its prompt. All 248,320 entries per vector were finite and
byte-identical between builds, giving cosine 1.0 and maximum 0 ULP at
these positions. These are same-backend comparisons. They do not cover
every decode logit or measure accuracy against an independent reference.

In the JSON, `before` uses the rebased binary and `after` uses the revised
binary. Numeric suffixes mark repeats. The timing order was A B B A A B,
where A is baseline. Diagnostic runs `pb` and `pb2` used the baseline
shaders and `pa` used the candidate shaders. Only ordinary runs contribute
to end-to-end medians.
