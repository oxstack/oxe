# Qwen4 Metal expert projections and prefill fusion

Apple M4 Pro (16 GPU cores, 48 GiB). Local Qwen4-35B-A3B UD-Q4_K_S
with its existing 18.06 GiB R4 sidecar, capacity for 256 experts per layer.
Seven of eight final logs explicitly report full prewarm before the
requests. The second trial process reports capacity only.
The comparison uses [main at 2805cd72](https://github.com/oxstack/oxe/commit/2805cd72a43eeef73e57f43abcacfe2985d2eef5)
and the [per-run receipts](QWEN4-M4-STRIKE5.json). These are development
measurements on one device.

## Changes

- Read IQ4_XS levels from a constant 16-byte codebook. The four-row Q5_K
  down kernel reuses each activation across four output channels. Q4_K
  and Q5_K channel pairs recover unsigned codes exactly using the unit
  spacing of FP32 at 2²³. Both the half conversion and per-lane FP32 dot
  order stay in place.
- In prefill, one group projects 32 gate and 32 matching up channels for
  Q4_K and IQ4_XS. Both matrices use the same half inputs and FP32
  accumulators as before. Apply SiLU and multiply the two fragments
  before storing the product. The two intermediate FP32 matrices no
  longer make a round trip through device memory. The down projection
  still needs the existing scratch allocation.
- Reuse the step kernel for the four-stream residual update and RMS
  normalization before the prefill FFN. This removes a dispatch and a
  read of the updated streams per layer.

## End-to-end comparison

Build each revision with Rust 1.100.1 and the pinned production ggml
archives. Set `CARGO_PROFILE_RELEASE_LTO=off` and
`CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8` and run
`cargo build --release --locked -p server --bin oxe-server --features flash`.
Keep both binaries. From the repository root run

```sh
python3 tools/lab/m4-night/strike4.py "$BASE" "$TRIAL" "$LOCAL_SHARD_ONE" "$RESULTS" --blocks 2 --defaults
```

The harness uses the v0.5.18 source fixture and a fresh home and cache
for each process. Context is 21,504, native MTP depth three, reasoning
and idle reprefill off, repeat penalty one. Only warm edit reuses KV
(all 985 input tokens). Sampling uses temperature 0.6 and seed 42.
The OS file cache stays warm. The first two rates cover the whole prompt.
The rest measure generation. Rates are arithmetic means in tokens/s.
Each percentage averages the four individual trial/main ratios in
ABBA ABBA order.

| Workload | Input / output | Main | Trial | Change |
| --- | ---: | ---: | ---: | ---: |
| 4K prefill | 4096 / 64 | 696.04 | 711.43 | +2.21% |
| 16K prefill | 16384 / 64 | 676.87 | 720.00 | +7.45% |
| Prose | 44 / 128 | 69.14 | 73.95 | +6.97% |
| Code | 53 / 160 | 73.67 | 79.35 | +7.74% |
| Cold edit | 985 / 192 | 110.62 | 116.16 | +5.67% |
| Warm edit | 985 / 192 | 141.55 | 152.29 | +8.03% |
| Sampled | 44 / 48 | 74.04 | 78.62 | +6.31% |

The fourth baseline fell to 567.78 tokens/s on 16K and 97.91 on cold
edit. All runs are included above. Without the entire fourth pair,
the changes in table order were +2.19%, +0.76%, +6.38%, +6.86%, +1.14%,
+3.92% and +7.24%. The first cold edit pair regressed 4.98%. The sample
has only 48 tokens. Treat the size of the gains on these workloads with
caution. No workload established a 10% end-to-end improvement.

An earlier ABBA block tested just the IQ4 codebook and prefill changes.
Sampled decode fell 2.67%. The final candidate adds the exact code
conversion and four-channel down projection. The receipts keep these
two experiments separate. A is main in both, B is the respective trial.
The binary hashes label the original main, initial and final builds
A, B and C respectively.

## Integration check

After the main comparison, [main advanced to 0e1ad212](https://github.com/oxstack/oxe/commit/0e1ad2120ad623759ee2170923a24ba6e16a0074).
It now includes the optional routed projections and PLE lookahead.
One additional ABBA block compared that revision with the integrated
build using the same harness and `--blocks 1 --defaults`. In table
order, the paired changes were +0.50%, +1.19%, +6.68%, +4.99%, +4.43%, +4.10%, +8.88%.
Both arms matched the original IDs and score receipts. The JSON keeps
this comparison separate under `integration`. The isolated profiles
and full-logit captures below are from the original comparison.

## Isolated GPU times

The existing step profiler can charge overlapping work to multiple phases.
`OXE_METAL_STEP_PROFILE=isolated` adds a Metal event signal and wait
between phases within each command buffer. The baseline diagnostic used
the same event boundaries. Each pass still uses Metal's stage-boundary
timestamp counter. These numbers include profiling overhead. Use the
unprofiled runs above for throughput.

The 44-token prose prompt generated 24 tokens with `--spec-type none`
and 80 with native MTP. The table shows medians in ms over the 40-layer
step for each width, excluding invalid counter samples and the first
valid sample at that width. MTP also uses other widths. Norm combines
multiple normalization passes.

| Phase | Plain T=1 main | Trial | MTP T=4 main | Trial |
| --- | ---: | ---: | ---: | ---: |
| Expert gate/up | 3.131 | 2.254 | 7.729 | 5.969 |
| Expert down | 2.077 | 2.083 | 4.317 | 3.669 |
| Combined experts | 5.209 | 4.337 | 12.046 | 9.645 |
| Recurrent QKV | 2.331 | 2.261 | 2.440 | 2.434 |
| Norm | 1.474 | 1.563 | 2.598 | 2.455 |
| HC down | 1.371 | 1.335 | 2.455 | 2.385 |
| Output head | 1.818 | 1.793 | 2.450 | 2.455 |
| Argmax | 0.015 | 0.019 | 0.023 | 0.022 |

Each arm contributed 21 single-row and 12 four-row samples. Median
combined expert time dropped 16.7% and 19.9% respectively. At four
rows the effective packed-weight rate rose from 125.8–128.0 to
157.6–160.4 GB/s. For each step, multiply distinct expert visits by
the packed bytes for two gate/up matrices plus one Q5_K down matrix,
then divide by combined expert time. The log aggregates all layers, so
bound the bytes per visit by (2 × 140 + 176) × 4096 for IQ4_XS and
(2 × 144 + 176) × 4096 for Q4_K. Take medians of the per-step bounds.
This estimates useful packed throughput. Actual DRAM traffic and
cache hits were not measured.

A model-free Q6_K head experiment reduced each eight-SIMD group to a
partial score and ID. It took 1.80 versus 1.78 ms for one row and 2.37
versus 2.45 ms for four rows, before merging partial winners or handling
watched scores. The live argmax pass is small. Greedy replay can request
any previously evaluated row, and sampling also uses those logits.
The production head continues to produce full rows.

## Correctness

Every timed process matched the 848 output IDs, all input hashes and
the six greedy target score digests. The isolated runs also agreed
within each decoding mode.

Separate diagnostic builds recorded the FP32 output buffer at the end
of each Metal step. With speculation disabled, all 841 rows of 248,320
logits were finite and byte-identical (0 ULP). The first token of each
request comes from prefill outside this capture.

Adaptive MTP produced 1,085 rows on main and 1,075 on the candidate.
Their output IDs and greedy receipts matched, but the unequal schedules
prevent a row-by-row comparison. For a separate parity run we replaced
wall-clock inputs to the draft and verify cost model with fixed values
in both builds (1.5 ms per draft, 3 ms for tree planning, 19 + 3 × width
ms for verification). The two builds then submitted identical positions,
tokens and parents on 205 calls. All 1,132 full-vocabulary rows were
finite and byte-identical (0 ULP). Neither timing overrides nor logit
capture are part of the shipping code or the performance comparison.

The model-free Metal tests compare fused and separate projection
results across all four prefill tile sizes and both panel variants.
They compare the residual and normalized HC streams byte for byte,
and the short Q5_K projection with the singleton path. Same-backend
parity does not establish numerical accuracy against an independent
FP32 implementation.
