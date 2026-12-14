# Wave 10 ARM64 expert and GDN measurements

Measured 14 December 2026 on `air`, Apple M2 Linux AArch64, CPU 7
(16 MiB shared L2), GCC 16.1.1. The starting revision was
[8cf2acb](https://github.com/oxstack/oxe/tree/8cf2acba5f9366f22724c109133a1eb272471d75).
These are single-core synthetic measurements. They do not establish
Snapdragon performance, end-to-end token rates or HTTP latency.

## GDN

The [X Elite result](X-ELITE-HYPERDRIVE-WAVE8-BATCH.md) of 0.946× at M=1
was on the fallback path. Wave 8 only calls `fg_w8_gdn` for M=4, 8 or 16
with at least 32 MiB per bank set. Both M=1 loops used the same Wave 3
slab. The original measurement cannot isolate a compiler layout effect
from noise. The new 128-wide single-step loop hoists dispatch out of all
32 slabs, removes time indexing and scratch selection, and keeps the
existing decay, prefetch, streaming stores, readout and journal order.
Pending seeds and replay still use their original paths.

Reference [fc2ee02](https://github.com/oxstack/oxe/tree/fc2ee025fa226891d80216956ecdd93d5908f810)
and current times in µs per sweep, followed by reference/current. Eight
128 × 128 FP32 banks use 512 KiB per side. 512 banks use 32 MiB per side.
M=4–16 are controls with the existing dispatch.

| M | 8 banks | 512 banks |
| ---: | ---: | ---: |
| 1 | 18.00 / 17.08 (1.054×) | 1781.71 / 1698.46 (1.049×) |
| 4 | 61.46 / 61.29 (1.003×) | 4665.85 / 4344.35 (1.074×) |
| 8 | 119.21 / 119.08 (1.001×) | 8285.07 / 7816.27 (1.060×) |
| 16 | 236.63 / 236.54 (1.000×) | 16001.80 / 14990.25 (1.067×) |

## Experts

For one route the baseline is Wave 9 gate/up/SwiGLU followed by the
production Q8_K packer. Wave 10 reuses a 256-float tile. The epilogue
accumulates signed extrema as it produces eight floats at a time.
Equal opposite extrema require a first-occurrence scan. Unordered extrema
replay the reference absolute-value reduction to preserve NaN sign and
payload. The packer uses the existing fused magic-bias rounding, signed
byte sums and reciprocal scale. Q4_K hoists scale products across four
sub-block pairs. Q6_K skips a redundant high-plane mask after shifting.

For multiple lanes the Rust reference runs two single-unpack lane GEMVs
and the Wave 5 SwiGLU packer. Those GEMVs already share unpacked weights
across lanes. The fused loop interleaves each Q8_K input once across both
projections and both output blocks. It visits 32 eight-row groups of
gate, then 32 of up, then emits one block per lane. Q4_K decodes pairs
of scale records with NEON tables. Q6_K uses paired activation loads.
Odd widths duplicate the last input within its pair and discard the copy.
The largest activation staging area is 8 × 8 × 560 bytes for Q4_K.
The worker reuses 256 floats per projection per lane.

The resident Qwen graph previously ran Wave 9 once per route. It now
groups identical gate/up pointers inside the existing 16-entry down
batch. The resident columns compare against those repeated singleton
calls, excluding graph scheduling. The graph can retain up to 16 Q8_K
inputs and two 16 × 256 float buffers per worker. The cached path
reuses existing worker buffers. The 256-row columns cover independently
scheduled halves. Each comparison uses K=2048 and the same repacked
8×8 weights for both sides.

The [sweep medians](ARM64-WAVE10-FUSED-QUANT.csv) are in microseconds.
Each expert cell gives **L2 / DRAM** speedup. The hot sweep repeats one pair
16 times. Streaming sweeps visit 48 distinct full pairs or 96 half pairs
(54 MiB Q4_K, 78.75 MiB Q6_K). Each side gets seven samples with
alternating order. Ratios divide median reference time by median candidate
time. Small differences near 1× are sensitive to system load.

| M | Q4_K 512 | Q6_K 512 | Q4_K 256 | Q6_K 256 | Resident Q4_K | Resident Q6_K |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.024× / 1.023× | 1.041× / 1.041× | 0.974× / 1.024× | 1.051× / 1.033× | same as 512 | same as 512 |
| 2 | 1.091× / 1.073× | 1.021× / 1.011× | 1.076× / 1.080× | 1.029× / 1.016× | 1.228× / 1.239× | 1.477× / 1.440× |
| 3 | 1.046× / 1.043× | 1.028× / 1.013× | 1.038× / 1.047× | 1.032× / 1.021× | 1.198× / 1.199× | 1.637× / 1.615× |
| 4 | 1.047× / 1.044× | 1.027× / 1.023× | 1.045× / 1.048× | 1.030× / 1.021× | 1.593× / 1.593× | 2.174× / 2.151× |
| 5 | 1.036× / 1.038× | 1.002× / 1.009× | 1.039× / 1.043× | 1.019× / 1.015× | 1.440× / 1.449× | 2.147× / 2.143× |
| 6 | 1.035× / 1.031× | 1.024× / 1.011× | 1.040× / 1.041× | 1.025× / 1.003× | 1.724× / 1.727× | 2.592× / 2.556× |
| 7 | 1.028× / 1.024× | 1.015× / 1.016× | 1.033× / 1.033× | 1.021× / 1.020× | 1.616× / 1.624× | 2.482× / 2.478× |
| 8 | 1.028× / 1.024× | 1.022× / 0.987× | 1.032× / 1.032× | 1.022× / 1.010× | 1.842× / 1.862× | 2.831× / 2.819× |
| 9 | 1.024× / 1.019× | 1.019× / 1.011× | 1.021× / 1.026× | 1.020× / 1.024× | 1.685× / 1.685× | 2.720× / 2.710× |
| 10 | 1.025× / 1.020× | 1.021× / 1.013× | 1.023× / 1.030× | 1.020× / 1.013× | 1.870× / 1.877× | 3.020× / 3.014× |
| 11 | 1.028× / 1.017× | 1.020× / 1.010× | 1.017× / 1.020× | 1.018× / 1.011× | 1.762× / 1.758× | 2.895× / 2.879× |
| 12 | 1.020× / 1.010× | 1.019× / 1.008× | 1.012× / 1.023× | 1.018× / 1.014× | 1.920× / 1.917× | 3.146× / 3.130× |
| 13 | 1.013× / 1.015× | 1.013× / 1.003× | 1.017× / 1.018× | 1.011× / 1.004× | 1.808× / 1.815× | 3.035× / 2.985× |
| 14 | 1.015× / 1.013× | 1.008× / 1.004× | 1.014× / 1.017× | 1.010× / 1.007× | 1.946× / 1.914× | 3.228× / 3.224× |
| 15 | 1.015× / 1.011× | 1.013× / 1.007× | 1.016× / 1.011× | 1.009× / 1.011× | 1.833× / 1.838× | 3.111× / 3.090× |
| 16 | 1.020× / 1.019× | 1.014× / 1.005× | 1.012× / 1.019× | 1.014× / 1.022× | 1.974× / 1.976× | 3.303× / 3.298× |

**Dispatch.** Rust retains the old Q4_K half-panel singleton (0.974×
hot) and the old full Q6_K eight-lane path (0.987× streaming). The
resident graph enables the latter against its own repeated-singleton
baseline (2.831× / 2.819×). All other listed shapes improved in both
regimes. The table includes rejected candidates. Unsupported layouts,
split-rounding mismatches, assembly-off builds and widths above 16 keep
their existing paths. The model router only publishes shared Q8_K when
the worker owns whole blocks. Tracing and float consumers retain the
original projections.

## Reproduction and parity

Run `WAVE10=1 bash tools/wave8/run.sh 7` with the production ggml archive
installed. The harness compares entire packed buffers before timing,
including scale, 256 signed codes and 16 sums per 292-byte block, plus
guard bytes. It also exercises padded, mixed-route resident graph
outputs and GDN state, readout and delta. The Rust integration test
compares production SwiGLU plus separate quantization against both
whole and split panels, checks guards and compares downstream 2048-row
down outputs by FP32 bits. Zero differences on the tested inputs
correspond to 0 ULP. The off build checks fallback without output writes.

```sh
OXE_ASM_KERNELS=off cargo test --locked -p kernels-sys -p model -p qwen4exp
OXE_ASM_KERNELS=on cargo --config 'profile.test.package.model.opt-level=2' test --locked -p kernels-sys -p model -p qwen4exp
bash tools/wave9/link.sh
```
