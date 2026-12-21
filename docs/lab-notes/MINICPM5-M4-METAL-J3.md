# MiniCPM5 Metal decode on Apple M4 Pro, Tsunami J3

[Measured J3 code](https://github.com/oxstack/oxe/commit/9ce6d05eaa4a432eb8b63d59d7347a3587a04d84) · [J2 base](https://github.com/oxstack/oxe/commit/87f35de7b7dfeddb06d406c05ad63742349eb223) · [J2 lab note](MINICPM5-M4-METAL-J2.md)

**Performance gate failed.** The 225 GB/s Q4_K, 185 GB/s routed floor, 8.5 ms plain step, 1.8 ms seven-row draft, 130 tok/s speculative decode and 1.2 ms attention targets remain open. Keep resident decode and GPU drafting opt-in. The 16-head attention prototype was removed.

Apple M4 Pro, 48 GiB, MiniCPM5-15B-A2.5B-Q4_K_M and matching five-layer DSpark, eight CPU workers, strict greedy, FP16 KV, capacity 4,352. Rust 1.100.1. These are development measurements. Effective bandwidth counts logical packed bytes divided by GPU duration. There are no DRAM, spill or occupancy counters.

## Routed expert projections

| T | L12 Q4_K experts | ms | GB/s | L1 Q6_K experts | ms | GB/s |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 16 | 0.204 | 139.0 | 16 | 0.217 | 150.4 |
| 2 | 32 | 0.364 | 155.6 | 31 | 0.371 | 170.5 |
| 4 | 52 | 0.574 | 160.3 | 58 | 0.652 | 181.3 |
| 8 | 73 | 0.844 | 153.1 | 90 | 1.008 | 182.1 |
| 16 | 96 | 1.366 | 124.3 | 125 | 1.546 | 164.9 |

The projection type labels describe down. Both layers use Q4_K gate/up. The median of nine GPU samples includes routing, gate/up, SwiGLU, down and combine. The numerator counts each selected expert once even when more than four occurrences require another panel. Parts of the sweep overlapped compilation and the early L1 samples overlapped a separate width probe. J2 measured 148.7 and 119.6 GB/s at L12 T=8 and 16. The three-occurrence specialization removes one padded dot per four-row panel with exactly three live rows. It cannot help the one-row case.

### Isolating the gap

The 119.6 GB/s J2 result is a whole-branch T=16 rate. At W=1 the isolated Q6_K down reads 46% more bytes for the same dimensions as Q4_K down. It takes longer even though its byte rate is higher. The 219.34 MB Q6_K output head also has a much larger grid than a 28.31 MB routed T=1 step. The J3 phase trace measured 0.96822 ms for that head (226.5 GB/s). Applying its byte rate to every projection overstates the time recoverable from Q4_K unpack alone.

The J3 width probe used 64 uniform synthetic experts, four dispatches per command and the median of nine commands after four warmups. Every panel replayed bitwise against W=1.

| Threads | W | Q4_K pair ms | Q4_K down ms | Q6_K down ms |
|---:|---:|---:|---:|---:|
| 64 | 1 | 0.41068 | 0.21251 | 0.24442 |
| 64 | 3 | 0.55688 | 0.27870 | 0.27942 |
| 64 | 4 | 0.67424 | 0.34653 | 0.40107 |
| 128 | 1 | 0.41367 | 0.21519 | 0.24666 |
| 128 | 3 | 0.56043 | 0.28317 | 0.28198 |
| 128 | 4 | 0.67706 | 0.34739 | 0.39677 |

At 64 threads and W=1 these rates are 183.8, 177.6 and 225.2 GB/s. The direct three-row pair at 128 threads saved 0.11663 ms compared with computing a full four-row panel.

A synthetic control isolated the scale/minimum path. Fill both matrices with byte 0x29, use 128 threads and specialize the known scale and bias words to 0x2929 for the lower four rows and 0x0909 and 0x0202 respectively for the upper four. This removed header loads and let the compiler fold their arithmetic. W=1 pair time dropped from 0.41100 to 0.31746 ms and down from 0.21245 to 0.15319 ms. At W=4 pair time only fell from 0.67364 to 0.60994 ms. This attributes a substantial share of the narrow gap to metadata and dependent arithmetic together. Constant scales cannot represent the checkpoint. These control timings do not count as real-model throughput.

The packed arena validates 16-byte matrix offsets. The Q4_K code address adds a multiple of 1,152, then 128, a multiple of 256, a multiple of 64 and a lane offset of 0, 16, 32 or 48. Sixteen lanes cover a contiguous 256-byte region and the other sixteen work on the next superblock. The two nibbles share each code load. Scale and minimum metadata use 16-bit loads and the multipliers use half2. The 12-byte metadata stride prevents a simple aligned uint4 per sub-block. The kernel preserves FP32 products, activation sums, FMA and reduction order. Moving the scale terms across partial sums would change rounding.

Local diagnostic variants used the J2 synthetic 64-expert width harness. At 128 threads the W=1 pair took 0.41271 ms, versus 0.41203 at 64. A vector header variant loaded three aligned uint4 values per four sub-blocks and selected the three required words, taking 0.45263 ms. Half-vector codes took 0.41215 ms. Computing one output row per lane with twice the grid took 0.53191 ms. Staging half activations reduced W=4 from 0.68167 to 0.58248 ms but changed the first result from 77547.9 to 77556.7. FP32 staging took 0.90616 ms. None of these variants shipped.

A fused diagnostic assigned one 1,024-thread group per expert, kept the 512-wide SwiGLU result in threadgroup memory and synchronized before down. Uniform W=1, 2, 4 and 8 took 0.70723, 0.73305, 1.07771 and 4.59803 ms. At W=1 the separate J2 dispatches totaled 0.62654 ms. These uniform panels have no routing, shared expert or combine. W counts occurrences per expert, while T counts input rows in the routed test.

## Attention and wall time

The discarded split kernel covered 512 positions per group, one SIMD group per query, 16 queries per KV head. At exactly 4,096 keys that gives eight chunks per KV head. A new token crossing that boundary adds a partial chunk. The group staged 16 positions of half4 keys and transposed values at a time with a gathered tail. A repeat trace averaged 4.05411 ms of attention across the final 24 steps. The retained path measured 2.30179 ms. The smaller grid, staging barriers and online normalization did not pay off together. The original split option and state identities are unchanged.

Each ABBA arm started empty, prefilled 4,096 rows on Metal and averaged the final 24 of 32 steps with one submission and stage counters disabled. Compilation was idle. An earlier J3 run overlapping compilation averaged 13.9090 ms.

| Arm | Wall ms | GPU ms | Wall tok/s |
|---|---:|---:|---:|
| J2 A1 | 13.9995 | 13.7288 | 71.43 |
| J3 B1 | 13.9530 | 13.6639 | 71.67 |
| J3 B2 | 13.5048 | 13.1631 | 74.05 |
| J2 A2 | 13.7965 | 13.5208 | 72.48 |

J2 averaged 13.8980 ms and J3 averaged 13.7289 ms. The difference is smaller than the spread between the J3 arms. Both J3 runs exceeded the earlier J2 result of 13.3080 ms.

## Draft and strict replay

J2 already used one command buffer from embedding through top 64. J3 unrolls the eight draft sub-blocks per Q4_K superblock and reuses 22 norm buffers, refreshing their contents on every submission. A three-row projection now computes exactly three rows. The draft tile keeps its existing half inputs. The target uses its own strict arithmetic.

The synchronous target can write directly into a page-aligned tap slice spanning whole pages. All even widths 2–16 used this path in replay. Odd widths fell back to owned scratch and a copy. Only owned scratch can survive the submission for exact-prefix reuse. Draft FC can bind a whole-page feature slice directly when the owned prefix misses. An unaligned or partial-page slice still needs staging. Host feature management, gathering and snapshots remain. This is partial copy elimination.

| Rows | Commands per build | J2 median GPU ms | J3 median GPU ms |
|---:|---:|---:|---:|
| 3 | 18 | 2.95130 | 2.54075 |
| 7 | 72 | 3.95735 | 3.85725 |

These exploratory profiles cover the two Metal arms of each Rust linear and tree run with the fixed 16,384-row Q4_K shortlist and SAM disabled. They exclude host work and submission overhead. Builds overlapped some profiling. The 222,363,648 packed matrix bytes alone do not describe all work in the five bidirectional layers, K/V injection and shortlist selection.

### End-to-end ABBA

| Workload | CPU tok/s | Metal tok/s | Metal ms/token | Metal accepted/drafted |
|---|---:|---:|---:|---:|
| Plain prose | 88.22 | 77.37 | 12.926 | — |
| Plain Rust | 118.26 | 76.91 | 13.003 | — |
| Plain warm edit | 101.12 | 71.35 | 14.015 | — |
| Linear Rust | 102.26 | 71.77 | 13.933 | 80/172 |
| Tree Rust | 119.95 | 77.19 | 12.954 | 86/156 |
| Tree prose | 96.23 | 62.57 | 15.981 | 44/84 |
| Tree warm edit | 86.49 | 57.36 | 17.434 | 60/130 |
| Cold 4K handoff | 95.87 | 60.11 | 16.635 | — |

For each workload, run fresh CPU, Metal, Metal and CPU engines in that order. Divide total committed tokens by total decode seconds for the two arms, including any final burst overshoot. Exclude loading and prefill. The CPU prose runs varied from 74.93 to 107.24 tok/s. Avoid inferring a small speedup from a single ABBA sequence.

Prose has 18 prompt tokens and Rust has 32. Both use CPU prefill on each backend. The warm case retains a 512-token resident anchor, prefills an 18-token suffix, restores the anchor and replaces the suffix with Rust. The draft receives anchor features before the discarded edit. The cold case starts empty with 4,096 prompt tokens and uses CPU batches of 256 or one resident Metal prompt. All Metal speculative arms executed GPU drafts. The tree uses Horizon.

Every speculative arm matched 64/64 IDs from its own plain backend. CPU versus Metal agreed on 19/64 prose, 64/64 Rust and 29/64 warm IDs. Cross-backend numerical evaluation against independent FP32 and llama.cpp full logits remains open.

## Verification and reproduction

All twelve standalone matrices and both routed layers passed bitwise replay for widths 1–16. Resident checks covered finite full logits, greedy scores, taps, committed KV, tree siblings, slot swaps, restore, partial commit and continuation after a 255-token prefix. The bandwidth gate exited unsuccessfully after all 32 replay cases. The environment documentation tests and SDK tree scan passed.

The tables above use the pinned J3 build before integrating main. The [integration build](https://github.com/oxstack/oxe/commit/34a9809aa09a530d8c0e3f9927d7d9a065d8aa2c) retained the identical Metal sources. A second ABBA run passed all same-backend 64-token checks. Standalone and routed replay passed again. At T=1, 4, 8 and 16 the L12 repeat measured 135.6, 158.1, 152.3, 123.8 GB/s respectively.

All five Metal library tests passed, including the two opt-in hardware tests. Workspace Clippy passed with all targets and warnings denied both natively and cross-checking x86_64 Linux. Linux execution was outside this measurement.

Use the same checkpoints supplied as shell variables. Run the wall command on builds of J2, J3, J3 and J2 in order. The width probe reports isolated uniform panels. The final command enforces the routed floor.

```sh
cargo build --locked --release -p oxe-metal --example mini_decode --example metal_moe
export OXE_MINI_METAL_DECODE=on OXE_MINI_METAL_VERIFY=on OXE_MINI_METAL_DSPARK=on
D=target/release/examples/mini_decode
M=target/release/examples/metal_moe
"$M" "$MODEL"
"$D" "$MODEL"
OXE_METAL_RESIDENT_PROFILE=decode "$D" "$MODEL" --profile
OXE_METAL_RESIDENT_PROFILE=wall "$D" "$MODEL" --profile
OXE_METAL_RESIDENT_PROFILE=wall "$D" "$MODEL" "$DSPARK"
"$D" "$MODEL" "$DSPARK"
clang++ -std=c++17 -fobjc-arc -framework Foundation -framework Metal \
    crates/metal/tests/mini_width.mm -o target/mini_width
for threads in 64 128; do target/mini_width "$threads"; done
python3 crates/metal/tests/mini_gate.py "$MODEL" "$M" --minimum 185
```
