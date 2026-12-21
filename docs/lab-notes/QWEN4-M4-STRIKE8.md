# Qwen4 short MoE verification on Apple M4 Pro

**Opt-in experiment.** Set `OXE_METAL_MOE_TILES=1` before startup.
A is [the main baseline](https://github.com/oxstack/oxe/commit/c6b97454ca60fa94a4527ce0f4dae936a912a8e6).
B enables the [experimental kernels](https://github.com/oxstack/oxe/commit/36fe1b5c99bee6d0080fed5893fd223d762a5833). Both use the local Qwen4-35B-A3B UD-Q4_K_S
checkpoint, its 18.06 GiB resident R4 sidecar and all 256 experts per
layer on Apple M4 Pro with 16 GPU cores and 48 GiB of memory.
[Measurements and parity hashes](QWEN4-M4-STRIKE8.json).

## Live strict performance

| Workload | Input / output | A tok/s | B tok/s | Paired mean | B wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4K prefill | 4096 / 64 | 708.74 | 678.95 | -4.20% | 0/2 |
| Prose | 44 / 128 | 74.63 | 76.21 | +2.12% | 2/2 |
| Code | 53 / 160 | 78.55 | 81.61 | +3.91% | 2/2 |
| Cold edit | 985 / 192 | 116.39 | 125.13 | +7.52% | 2/2 |
| Warm edit | 985 / 192 | 152.42 | 152.39 | -0.02% | 1/2 |

Prose, code and cold edit improved in both pairs. Warm edit was flat.
Both prefill runs lost, so the default dispatch stays unchanged.
The first candidate prefill took 6.29 s to the first token and the
second took 5.81 s. GPU time for the 40-layer chain averaged 5.217 s
on A and 5.245 s on B. Much of the first-run gap falls outside that
interval. Two pairs are too few to attribute it to a particular stage.

One ABBA block gives two adjacent pairs. Rates are arithmetic means in
tokens/s. The first row measures whole-prompt prefill and the others
measure sustained generation. Each process starts with an empty prompt
cache. Only the warm edit reuses prompt KV, all 985 tokens from the cold
edit. The live runs use adaptive speculation without counters, width
caps or logit capture. The JSON includes wall-clock first-token latency.

Use the pinned production archives and Rust 1.100.1 for each revision,
saving each executable separately. The harness also needs tag `v0.5.18`
for the input fixture.

```sh
export CARGO_PROFILE_RELEASE_LTO=off CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8
cargo build --release --locked -p server --bin oxe-server --features flash
python3 tools/lab/m4-night/strike4.py "$BASE" "$TRIAL" "$LOCAL_SHARD_ONE" "$RESULTS" --blocks 1 --moe-tiles
```

## What changed

The baseline already fuses top-eight selection and deduplication up to
four tokens. B uses one SIMD group per token and two 32-bit masks per
expert to cover up to 64 routes. The first occurrence assigns a tile.
Each tile lists its routes in increasing order. At five to eight rows
this replaces reset, selection and tile creation with one dispatch per
layer, saving 80 launches and 40 buffer barriers across the 40 layers.
Four tokens also use the existing four-row score kernel.

For two tokens a SIMD group now shares the activation across four
gate/up channels, using adjacent Q4_K pairs or interleaved IQ4_XS
pairs. For three or four tokens it computes two channels with an
exact route-count specialization. The Q5_K four-channel down kernel
extends through eight rows. Fused prefill gate/up panels load the next
32-wide activation stripe before unpacking the current weights. K is
fixed at 2,048 for those panels. The original MMA order and FP32
accumulators stay intact.

An earlier four-channel gate/up trial across two to eight tokens
reached only 143.6 GB/s at four. A six-token Q6_K four-output head
took 6.64 ms against about 3.97 ms for two outputs. Both wider choices
were dropped at those widths. The usual dense Q5_K, Q6_K and Q8_0
paths already use four to eight outputs on short tiles. Synthetic
four-output dense Q4_K and small Q8_0 comparisons at widths 2–8
matched the original outputs but did not improve every width.
The two-output six-token Q6_K and single-output small Q8_0 and dense
Q4_K kernels retain their original dispatch.

The existing `step_gdn` in `crates/metal/src/gdn.metal` already folds
the accepted journal and processes all verify tokens in one launch.
Linear children inherit eight FP32 values per lane. At a fork the
kernel reloads the base and replays ancestors. Convolution dispatches
all rows together. The verification graph and route descriptors allow
25 rows. The wide-copy checks cover 16 and 25. Extending to 32 would
require changing those capacities and the evaluated-row mask.

## GPU intervals

| Width | Samples | Scores | Select or reset | Choose | Tiles | Gate/up | Down | GB/s |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 27 / 27 | 0.485 / 0.484 | 0.398 / 0.416 | — / — | — / — | 2.248 / 2.235 | 1.411 / 1.411 | 165.8 / 166.3 |
| 2 | 39 / 39 | 0.492 / 0.492 | 0.454 / 0.432 | — / — | — / — | 3.395 / 3.333 | 2.043 / 2.037 | 172.8 / 174.8 |
| 4 | 28 / 28 | 0.543 / 0.480 | 0.521 / 0.439 | — / — | — / — | 5.694 / 5.439 | 3.469 / 3.432 | 161.5 / 166.8 |
| 6 | 30 / 30 | 0.666 / 0.628 | 0.083 / 0.426 | 0.327 / — | 0.135 / — | 8.903 / 8.969 | 5.388 / 5.383 | 166.0 / 165.9 |
| 8 | 23 / 23 | 0.849 / 0.826 | 0.081 / 0.431 | 0.327 / — | 0.137 / — | 11.371 / 11.326 | 8.508 / 6.952 | 144.2 / 156.2 |
| 16 | 11 / 11 | 1.390 / 1.365 | 0.087 / 0.080 | 0.328 / 0.327 | 0.137 / 0.135 | 20.272 / 20.186 | 15.378 / 15.437 | 126.7 / 126.8 |
| 25 | 7 / 7 | 2.423 / 2.438 | 0.079 / 0.080 | 0.320 / 0.323 | 0.135 / 0.136 | 29.430 / 29.386 | 22.005 / 22.194 | 112.6 / 112.3 |

At four rows the median packed rate rose 3.26% from 161.5 to
166.8 GB/s. This clears 165 GB/s and falls short of 190 GB/s.
The older 132.6 GB/s measurement predates subsequent kernel changes.
At six rows the fused selection saved GPU time but combined expert
time was slightly higher. At eight rows the largest saving came from
the four-channel down projection.

The isolated diagnostic build splits router scores from route selection
and separates reset, choose and tile dispatches on the general path.
The table uses independent medians in ms for timings. Each cell shows A / B.
The JSON records reset under Select for general routing and the complete
fused pass under Select for compact routing. Down at one row includes
the final combine. Invalid timestamps and the first valid sample at
each width are excluded.

The diagnostic run uses `OXE_METAL_STEP_PROFILE=isolated` and a draft
maximum of five for the neural proposer. A local diagnostic cap on the
overall draft budget sets each requested maximum width minus one.
Prose requests 24, 64 and 160 outputs at caps for widths 1, 2 and 4.
The uncached edit requests 192 at each larger width. Samples are grouped
by actual width across these requests. Adaptive routes and counts can
differ. The earlier development run overlapped tests and compilation.
The primary comparison uses a separate run after the live benchmark.

Effective GB/s is the median of each step's distinct expert visits times
1,893,990.4 bytes divided by gate/up plus down time. The estimate uses
32 Q4_K and eight IQ4_XS gate/up layers with Q5_K down. It excludes
activation traffic and does not measure physical DRAM traffic.

## Strict correctness

All 736 emitted token IDs agreed with plain greedy decoding. On
each revision the 731 post-prefill predictions matched byte for byte
on all 248,320 FP32 logits per row (0 ULP). Both plain traces also
matched each other. Each diagnostic call recorded position, input IDs,
parents, evaluated mask and logits. The comparison followed the emitted
tokens through the parent links, checking positions and finiteness.
Adaptive speculation evaluated 950 rows on A and 952 on B including
rejected branches.

All five score digests matched between A and B within each mode.
As observed in [Strike 6](QWEN4-M4-STRIKE6.md), plain and speculative
score digests differ on prose and code on both revisions. The step
capture excludes the first prediction from prefill, so the 0-ULP
result covers only the later predictions. These checks establish
same-backend parity and do not assess cross-backend accuracy.
