# Qwen4 Metal residency and slab loads on M4 Pro

Lab measurements only. The baseline is `f1c1f86e2fdafdc738d34030f2726118e78c2f67`.
The [raw timings and parity receipts](QWEN4-M4-OXIL.json) include binary hashes,
input and generated ID hashes, selected-score receipts, peak RSS, and separate
counter runs. These are internal comparisons on one machine.

## Method

Apple M4 Pro, 16 GPU cores, 48 GiB unified memory, macOS 27.3 (26C62).
Both arms used the local Qwen4-35B-A3B UD-Q4_K_S shards, prewarmed 18.06 GiB
R4 sidecar and built-in depth-three MTP. Rust 1.99.0, pinned production ggml,
`cargo build --release --locked -p server --features flash --bin oxe-server`
with `CARGO_PROFILE_RELEASE_LTO=off` and `CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8`
on both arms. These builds differ from the shipping fat-LTO profile.

Prompts, token counts and server options follow [live.py](../../tools/lab/m4-night/live.py)
with `v0.5.18` available locally. Each process prepared its own prompts and ran
the cases in listed order, with a fresh XDG cache, no OXE overrides for the
default runs, eight threads, context 18432, ubatch 2048 and idle reprefill
disabled. The warm request reused all 985 edit tokens in the same session.
All others had zero cache hits. Strict greedy requests used repeat penalty 1
and exactness receipts. Sampled used temperature 0.6 and seed 42.
The API receipt hashes generated positions, IDs and winning FP32 scores.
The ID digests hash little-endian u32s. A sampled ID match only checks that
seed. RSS is the process peak from wait4 and excludes some mapped GPU memory.

## Kernel interpretation

The baseline groups routes by expert, uses SIMD matrix operations with FP32
accumulation, wires the decode queue and reduces greedy logits on the GPU.
For four tokens at most 1280 expert visits are possible across 40 layers.
The small-tile change bundles four SIMD groups, keeping adjacent channel
pairs together and leaving the dot and SIMD reduction order intact. A
four-route tile loads both channels with one uint4 where the format permits.
Neither a per-token expert scan nor a CPU greedy sort explains the remaining
gap. The sampled path still materializes logits for filtering and rejection
sampling. A fixed 64-bin cutoff would need a proof that all required mass
and ties survive the filter.

In the separate timestamp builds, the 4K dense interval sums packed panel
dispatches, excluding expansion. The routed interval covers gate/up, swish
and down, excluding routing and postprocessing. Separate encoder boundaries
affect timings. The T=4 figure sums GateUp and Down per valid four-row step,
discarding invalid GPU samples. Effective GB/s uses distinct expert visits
times 1,893,990.4 bytes (the mean R4 slot over 40 layers) divided by total
interval time. This estimates useful weight bandwidth, not a DRAM counter.

## Final default results

Mean rates for two baseline processes (`base`, `base2`) and two final
processes (`final`, `final2`), using whole-prompt tokens/s for the long
inputs and generated tokens/s for the other five. The baseline pair was
measured during the candidate experiment below. Both final runs followed
the experiment. These small samples cannot establish a sustained speedup.

| Workload | Main | Final default | Change |
| --- | ---: | ---: | ---: |
| 4k | 680.44 | 689.23 | +1.29% |
| 16k | 673.86 | 678.21 | +0.65% |
| prose | 66.62 | 66.48 | -0.22% |
| code | 70.86 | 71.41 | +0.79% |
| edit | 106.00 | 108.53 | +2.38% |
| warm | 144.61 | 143.52 | -0.76% |
| sample | 78.43 | 79.82 | +1.77% |

Peak RSS was 13.18 GiB on main and 12.94 GiB on the final default.
In the timestamp runs (`pbfull`, `pffull`), T=4 gate/up plus down averaged
12.73 vs 12.57 ms (116.87 vs 118.32 effective GB/s)
over 125 and 127 valid steps, respectively. The 4K dense and routed
intervals measured 2118.90 and 1773.95 ms on main, and 2119.10 and
1773.22 ms on the final default. The throughput goals were missed.

Both final default runs and the final opt-in run (`on`) matched all
848 generated IDs and the six greedy score digests. The final default
also reproduced all five full-vocabulary prefill vectors exactly. The final opt-in run reached 659.24 and 653.14 tokens/s on the long prompts.

## Prefill promotion experiment

The initial candidate (`trial`, `trial2`) included paired routed prefill
loads alongside staged dense panels. The `direct` build enabled both new
prefill kernels. Comparing just the 4K dispatch intervals in the repeat
(`pb3`, `pa3`), the dense panel took 2114.76 and 2116.74 ms while the
routed interval took 1774.15 and 1803.32 ms. The larger full-run intervals
also favored main. Both experimental prefill kernels therefore require
`OXE_METAL_MMA_PREFILL=on`. The automatic path retains the original prefill
kernels and uses the new residency and small-step dispatch changes.
The remaining figures in this section describe the promotion experiment.


Arithmetic means of two runs in base, trial, trial2, base2 order. Rates
are whole-prompt tokens/s for 4K and 16K and generated tokens/s otherwise.
The first baseline process overlapped a separate diagnostic build from partway
through the 16K workload. The second baseline ran without a competing build.
The two runs per arm are insufficient to resolve small changes.

| Workload | Main | Initial candidate | Change |
| --- | ---: | ---: | ---: |
| 4k | 680.44 | 685.91 | +0.80% |
| 16k | 673.86 | 675.28 | +0.21% |
| prose | 66.62 | 65.07 | -2.34% |
| code | 70.86 | 71.01 | +0.21% |
| edit | 106.00 | 106.76 | +0.72% |
| warm | 144.61 | 143.87 | -0.52% |
| sample | 78.43 | 78.48 | +0.06% |

Maximum process RSS was 13.18 GiB on main and 12.95 GiB on the trial.
No run reached the requested 1,000 prefill tokens/s, 95 prose/code tokens/s
or 210 GB/s routed bandwidth. The direct-load variant (`direct`) reached
651.71 and 661.77 tokens/s on the long prompts and remains opt-in.
The staged path is the automatic dense selection. Both use half inputs
to preserve the original conversion and accumulate into float.

The seven output sizes in table order were 64, 64, 128, 160, 192, 192
and 48 tokens. All 848 generated IDs matched in both initial candidate runs and
with the direct kernel enabled. All six greedy score digests matched.

For separate diagnostic builds, we captured the final prefill FP32 vector
for each distinct prompt length at the server's Qwen4 prefill return.
The shared 44-token prose/sample input has one digest, and the warm edit
has no independent prefill. Each vector had 248,320 finite values. All
five vectors matched main byte for byte on both dense paths, with cosine
1.0 and maximum absolute delta 0.0. This comparison covers those prompt
positions only. No numerical claim against an independent FP32 oracle
or another backend follows from these results.

In the JSON diagnostic keys, `pb` is main, `pa` the initial candidate and
`pt` the direct-load experiment. The `full` runs cover the seven requests,
while the shorter runs generate four tokens after 4K and 32 after prose.
The full runs yielded 125 valid T=4 steps on main and 130 on the initial candidate.
The average time fell from 12.728 to 12.493 ms (116.87 to 118.83 GB/s).
Gate/up moved from 8.229 to 8.157 ms and down from 4.500 to 4.336 ms.
The mean number of visits per step was 785.4 and 783.8 respectively.
Invalid timestamp pairs are discarded, so these are unpaired averages.

With `--spec-type none`, main (`control`) and the initial candidate (`plain`) agreed
on all 800 greedy IDs and all six score digests. Plain and speculative
runs agreed on IDs, but their prose and code score digests differed on
**both** revisions. The same-mode comparisons establish parity for this
change. They do not establish cross-mode bitwise identity.

## Short-workload repeat

Five consecutive passes per process, initial candidate then main, with fresh session
names per pass and the same cache rules, gave the following median decode
rates. Every pass reproduced the original output IDs and greedy receipts.
The larger prose gap in the two-run comparison narrowed to 0.21 tokens/s.
These data do not demonstrate a sustained prose or code speedup.

| Workload | Main tok/s | Initial candidate tok/s |
| --- | ---: | ---: |
| Prose | 69.24 | 69.03 |
| Code | 73.27 | 73.04 |
| Cold edit | 109.11 | 109.33 |
| Warm edit | 144.67 | 144.83 |
| Sampled | 79.13 | 79.93 |
