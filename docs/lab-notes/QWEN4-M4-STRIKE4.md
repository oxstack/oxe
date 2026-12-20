# Qwen4 routed Metal projections on Apple M4 Pro

Apple M4 Pro (16 GPU cores, 48 GiB), local Qwen4-35B-A3B UD-Q4_K_S with the
resident R4 cache. Internal comparison against [60551ad4](https://github.com/oxstack/oxe/commit/60551ad474382136b1935246bbbc4cd2a94a5c9a).
[Per-run rates and parity receipts](QWEN4-M4-STRIKE4.json).

**Opt-in only.** Set `OXE_METAL_ROUTED=1` before startup to try the
combined candidate. The four-pair comparison missed the zero-regression
gate on sampled decode. Default strict mode, acceptance, sampling, KV
layout and cache keys are unchanged.

## GPU profile

On the baseline, dense packed half projections and routed gate/up were the
largest measured prefill stages. The table sums timestamped GPU intervals
in ms. The 1,024-pass diagnostic limit covered 34 complete layers at 16K.
We exclude the incomplete layer. The throughput runs below cover all 40.

| Prompt | Layers | panel16 | Gate/up, Q4_K + IQ4_XS | Down |
| --- | ---: | ---: | ---: | ---: |
| 4,096 | 40 | 2,057.5 | 1,199.0 | 602.2 |
| 16,384 | 34 | 6,604.0 | 3,805.6 | 1,907.0 |

Routed gate/up and down led the mean step times on the five decode fixtures.
The step profiler splits passes and intervals can overlap. These means mix
verification widths and exclude invalid timestamp samples.

| Decode | Timed steps | Gate/up ms | Down ms |
| --- | ---: | ---: | ---: |
| Prose | 55 | 7.11 | 3.91 |
| Code | 65 | 6.91 | 3.83 |
| Cold edit | 21 | 18.17 | 10.73 |
| Warm edit | 8 | 36.50 | 22.41 |
| Sampled | 19 | 6.95 | 3.83 |

The shader selects four signed IQ4_XS levels from packed constants per
vector. It shares one R4 nibble load across two channels at all prefill
tile sizes and verification widths. Wide Q4_K tiles also reuse a paired
scale and minimum load. Q5_K keeps the previous width policy. The dot,
reduction, half rounding and FP32 accumulation order stay unchanged.

In the expert-only experiment, across 115 four-row steps matched by fixture, position, full logit digests
and expert count, median gate/up fell from 7.695 to 6.951 ms. Down took
4.224 and 4.213 ms. Median combined time fell from 11.909 to 11.169 ms.
Estimated effective bandwidth rose from 124.6 to 132.6 GB/s, below the
190 GB/s goal. This uses distinct expert visits times 1,893,990.4 mean
packed bytes per visit divided by combined GPU time. It excludes activation
traffic. Diagnostic builds overlapped compilation and are only used for
attribution and parity.

### Other candidates

The combined candidate also reads HC scales directly and distributes
four-token router scoring over 256 SIMD groups. Each group reuses a
weight across four tokens. All 256 scores matched the previous kernel
bit for bit. T=4 medians in ms from the live step profiler follow. Each
arm had 125 valid samples, with independent speculative schedules.

| Stage | Baseline | Combined |
| --- | ---: | ---: |
| Expert gate/up | 7.709 | 6.937 |
| Expert down | 4.224 | 4.241 |
| Router | 1.622 | 1.597 |
| HC down and injection | 2.755 | 2.929 |
| HC raise and mix | 1.533 | 1.656 |
| Shared down | 4.185 | 4.035 |
| Output head | 2.448 | 2.448 |
| Argmax | 0.018 | 0.021 |

HC already uses three dispatches including normalization. Direct scale
reads gave a small isolated gain but did not improve the live HC median.
The combined median expert interval was 11.176 ms, or 132.6 GB/s effective.
The baseline stage sum exceeded GPU elapsed time by a median 9.54 ms.
Forty warmed, isolated Q8 shared down projections at the same shape took
about 0.33 ms total with synthetic buffers. The live interval includes
scheduling effects and overlaps, so the entire 4.185 ms cannot be counted
as potential savings. The release encoder already allows this projection
to overlap routed gate/up.

The full head serves watched scores, rejection sampling and replay.
Argmax itself was less than 1% of the head interval. The change retains
FP32 logits and the existing reduction order. Converting the FP32
activations to BF16 for matrix instructions could change those results.

## Strict release comparison

Build each checkout with `cargo build --release --locked -p server --features flash`.
Run [strike4.py](../../tools/lab/m4-night/strike4.py) with the baseline and
candidate executables, local first GGUF shard and an empty output directory.
Two ABBA blocks use separate processes, a fresh cache directory, context
21,504, built-in MTP depth three and idle reprefill disabled. Only the warm
edit reuses 985 prompt tokens. Sampled decoding uses temperature 0.6 and
seed 42. The first two rates measure whole-prompt prefill. The remaining
rates measure decode. Rates are arithmetic means in tok/s. The paired
change averages the four within-pair percentage changes.

| Workload | Input / output | Main | Combined | Paired change |
| --- | ---: | ---: | ---: | ---: |
| 4K | 4096 / 64 | 677.14 | 692.96 | +2.50% |
| 16K | 16384 / 64 | 687.87 | 705.29 | +2.68% |
| Prose | 44 / 128 | 69.30 | 70.39 | +1.58% |
| Code | 53 / 160 | 74.06 | 74.89 | +1.12% |
| Cold edit | 985 / 192 | 109.82 | 116.62 | +6.46% |
| Warm edit | 985 / 192 | 142.78 | 149.22 | +4.57% |
| Sampled | 44 / 48 | 74.02 | 73.71 | -0.23% |

The table compares the original release build with the combined changes
compiled in before adding the startup switch. Both arms of the third pair
had slower prefill, especially the baseline. All pairs are included.
The sampled delta is small relative to run variation. An earlier four-pair
expert-only build also missed the gate on code (−0.12%), cold edit (−1.02%)
and sampled decode (−1.95%). The receipts include those runs separately
under `expert_only`.

A final ABBA block ran the same release executable with the switch unset
and with `OXE_METAL_ROUTED=1`. All IDs and greedy receipts matched the
original baseline again. In this two-pair check, prefill declined by 0.35%
at 4K and 1.36% at 16K. Decode changes were +1.85% prose, +2.26% code,
+4.64% cold edit, +1.98% warm edit and +8.28% sampled. These
`switch_check` measurements are separate from the four-pair decision above.

## Exactness

A separate plain decode audit with speculation disabled hashed each
evaluated Metal step's 248,320 FP32 logits. All 841 rows matched bit for
bit across builds, including the seeded sample. The receipt for each case
hashes the ordered binary SHA-256 digests of its rows. This covers
208,837,120 values. The first token of each request came from prefill
outside this capture. All 848 emitted IDs matched plain decoding and the
six greedy score receipts matched across release runs. This checks one
sample seed and does not establish distributional equivalence by itself.

The Metal stripe test now uses explicit signed FP32 scales for IQ4_XS.
The repeated byte used previously produced scales small enough to round
every decoded half weight to zero. Routed tiles include width six and
are compared byte for byte with singleton execution.
