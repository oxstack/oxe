# Qwen4 MoE prefill on Snapdragon X Plus

The 32 GiB regression reproduced at 0/40 W4A8 layers. The release used 40 CPU tail layers, zero hot RPC slots and zero MoE calls. With no usable mirrors, the server reports `w4a8_moe=0`, allocates 12 native hot slots per layer and keeps the 2,048-token graph limit. With the explicit W4A8 setting, the 10,357-token prefill mean rose from 104.30 to 320.00 tok/s cold and from 112.06 to 362.51 warm. These measurements do not assess W4A8 speed when mirrors fit.

## Method

Snapdragon X Plus (X1P-42-100), 32 GiB, Linux AArch64, Hexagon v73. A was the installed v0.11.1 server (release base `9d59dbcf`) with `--oxe-npu-prefill auto`. B was this branch built with `cargo build --locked --release -p server --bin oxe-server --features flash-npu,npu-device`, using `--oxe-npu-prefill device`. Neither launch supplied `DSP_LIBRARY_PATH`, `FASTRPC_LIB` or `OXN_ATTENDED`. The discovered `liboxn_skel_v73.so` matched the v0.11.1 bundle byte for byte. Both reported `caps=0xffffffff`.

- Qwen4-35B-A3B-UD-Q4_K_S, Qwen4 engine, context 12,288, ubatch 2,048, 6/7/7 decode/verify/prefill threads. `OXE_QWEN4_EXPERT_LIMIT_MIB=16880` held residency at 233/256 per layer. `OXE_NPU_STRICT=1` was set on both binaries. The test scopes used a 25 GiB memory ceiling and disabled swap.
- One new local server per pair. Cold means the first request with empty expert slots. Warm means the repeat in that process. Both evaluate the entire prompt with no prefix hits. No system page-cache flush. Prompt caching, idle reprefill, background prewarm, speculation and multi-request batching were off. Graph profiling was off for timed sweeps. `OXE_TRIPLE_AUDIT=1` logged counters and strict decode receipts.
- The prompt used the release base's `docs/CPU-TARGET-AND-PLACEMENT.md` followed by the first 55,000 characters of `docs/ENVIRONMENT.md`. Tokenize without special tokens and truncate to fit the separately tokenized suffix `\nWrite a detailed summary of the above technical document.\nSummary:\n`. Send the resulting IDs to `/completion`, temperature 0, seed 1234, ignore EOS, return 16 token IDs.
- A and B used the same prompt IDs. The W4A8 check was a strict request with `OXN_W4A8_MOE=1` and 0/40 admitted layers. The original 63-token schedule ran the routed experts on CPU. Native strict HMX at the same graph width served as the greedy reference.

## Whole-prompt prefill

Rates are `timings.prompt_per_second` in tok/s. Change compares the arithmetic mean of the two B rates with the mean of the two A rates before rounding. W4A8 denotes the explicit zero-admission regression check.

### Full sweep

Each block ran all eight cases in the same order. The candidate was built and tested between A1 and B1. No build or other benchmark ran concurrently with timed requests.

| Prompt | Mode | Slots | A1 | B1 | B2 | A2 | Change |
|---:|:---|:---|---:|---:|---:|---:|---:|
| 4,096 | :strict | cold | 307.27 | 253.79 | 297.73 | 308.06 | -10.37% |
| 4,096 | :strict | warm | 396.24 | 363.76 | 387.01 | 411.07 | -7.00% |
| 4,096 | :fast | cold | 303.10 | 232.72 | 310.76 | 316.11 | -12.23% |
| 4,096 | :fast | warm | 409.48 | 385.94 | 400.59 | 402.16 | -3.09% |
| 4,096 | :turbo | cold | 307.09 | 264.58 | 313.68 | 316.71 | -7.30% |
| 4,096 | :turbo | warm | 406.43 | 382.11 | 403.81 | 394.28 | -1.85% |
| 4,096 | W4A8 | cold | 104.48 | 262.68 | 311.09 | 106.91 | +171.42% |
| 4,096 | W4A8 | warm | 114.18 | 385.43 | 410.72 | 115.06 | +247.30% |
| 10,357 | :strict | cold | 328.24 | 296.99 | 319.58 | 327.94 | -6.04% |
| 10,357 | :strict | warm | 363.46 | 362.09 | 363.18 | 364.87 | -0.42% |
| 10,357 | :fast | cold | 328.21 | 299.16 | 328.30 | 328.54 | -4.46% |
| 10,357 | :fast | warm | 367.52 | 328.14 | 367.31 | 366.92 | -5.31% |
| 10,357 | :turbo | cold | 329.84 | 303.49 | 328.30 | 327.92 | -3.95% |
| 10,357 | :turbo | warm | 364.98 | 359.31 | 337.12 | 367.14 | -4.88% |
| 10,357 | W4A8 | cold | 104.14 | 311.75 | 328.25 | 104.45 | +206.82% |
| 10,357 | W4A8 | warm | 112.43 | 356.37 | 368.64 | 111.69 | +223.49% |

### Adjacent repeats

The first candidate block ran slower than the second on most cases. We repeated each native case with A, B, B and A consecutive, using unchanged binaries and settings.

| Prompt | Mode | Slots | A1 | B1 | B2 | A2 | Change |
|---:|:---|:---|---:|---:|---:|---:|---:|
| 4,096 | :strict | cold | 316.61 | 316.13 | 315.92 | 313.15 | +0.36% |
| 4,096 | :strict | warm | 405.96 | 393.64 | 408.84 | 408.60 | -1.48% |
| 4,096 | :fast | cold | 317.58 | 313.06 | 308.75 | 311.24 | -1.11% |
| 4,096 | :fast | warm | 408.31 | 407.80 | 333.53 | 408.57 | -9.25% |
| 4,096 | :turbo | cold | 308.20 | 312.30 | 307.29 | 310.14 | +0.20% |
| 4,096 | :turbo | warm | 408.26 | 409.52 | 408.28 | 410.52 | -0.12% |
| 10,357 | :strict | cold | 326.60 | 329.97 | 328.83 | 325.36 | +1.05% |
| 10,357 | :strict | warm | 367.64 | 366.28 | 367.88 | 369.53 | -0.41% |
| 10,357 | :fast | cold | 329.32 | 328.46 | 330.86 | 329.28 | +0.11% |
| 10,357 | :fast | warm | 366.56 | 365.89 | 366.87 | 368.02 | -0.25% |
| 10,357 | :turbo | cold | 328.97 | 329.69 | 327.60 | 328.71 | -0.06% |
| 10,357 | :turbo | warm | 365.72 | 366.66 | 370.95 | 338.12 | +4.80% |

The low B2 rate for warm 4K `:fast` and low A2 rate for warm 10K `:turbo` make those means sensitive to a single run. Two more 4K `:fast` rounds followed. Across all three adjacent rounds the median changed from 313.73 to 312.43 tok/s cold and 408.48 to 409.65 warm. The native results do not establish a general speedup.

| 4K `:fast` | A1 | B1 | B2 | A2 | Change |
|:---|---:|---:|---:|---:|---:|
| Cold | 313.25 | 314.45 | 311.80 | 314.20 | -0.19% |
| Warm | 398.78 | 402.35 | 411.50 | 410.39 | +0.58% |
| Cold | 315.01 | 308.05 | 314.30 | 309.81 | -0.40% |
| Warm | 408.38 | 412.38 | 412.92 | 409.45 | +0.91% |

## Correctness and resource checks

- All 128 unprofiled requests had zero cached tokens and zero server-scope swap. Peak scope memory was 19.65 GiB for A and 19.24 GiB for B. All 64 candidate requests dispatched MoE, totaling 30,218 calls including 4,002 with the explicit W4A8 setting. Both builds reported zero CPU retries, wait failures and unpack failures.
- All 384 candidate greedy IDs matched the corresponding native strict baseline (16 strict requests plus 8 fallback requests, 16 tokens each). The old zero-admission CPU path produced different IDs. One baseline 10K cold logit digest differed from its own warm digest with identical greedy IDs. Token equality here does not imply bitwise logits for every run.
- Separate cache-on checks used one fresh zero-admission server per relaxed mode. After `:fast` and `:turbo`, a strict request with the 16 generated IDs appended reused exactly 4,096 of 4,112 tokens. Each strict continuation matched its uncached replay in all 16 greedy IDs and the full logit digest. A final strict pass on the original prompt also matched.

## Cold launch diagnostic

A separate profiled 2,048-token strict ABBA run measured `ffn_moe_launch` across 74 calls per prompt. Times are milliseconds.

| Slots | A1 | B1 | B2 | A2 | Mean A | Mean B |
|:---|---:|---:|---:|---:|---:|---:|
| Cold | 2,627.57 | 2,546.79 | 2,553.24 | 2,573.91 | 2,600.74 | 2,550.02 |
| Warm | 157.94 | 153.63 | 150.85 | 175.51 | 166.72 | 152.24 |

The candidate stages up to six experts per cold layer in file order, using at most half the existing prediction window. Main and native hot slots stay available for demand. The arena stayed at 16.44 GiB including the 0.85 GiB hot tier. Across each cold/warm pair, useful speculative reads rose from 9–14 MiB to 369–370 MiB and wasted reads rose from 40 MiB to 92 MiB. The mean cold launch saving was 51 ms across the full patch. Most of the cold stall remains.

## CPU kernel checks

Single core (CPU 6), K=2,048, 512 rows per projection, synthetic packed weights and Q8_K inputs. The harness called the release kernels for gate and up together. Each comparison used one warmup ABBA round then eight measured rounds. Entries are the median microseconds per pair of projections, including activation packing. All 2,249,728 output scalars matched bitwise. VL means two separate lane calls. Tile means one pack and two MMID calls.

| M | Q4_K VL | Q4_K tile | Q5_K VL | Q5_K tile |
|---:|---:|---:|---:|---:|
| 16 | 280.86 | 314.90 | 346.41 | 362.78 |
| 17 | 315.42 | 349.92 | 415.07 | 404.73 |
| 24 | 409.33 | 443.00 | 546.09 | 509.29 |
| 32 | 545.52 | 571.44 | 695.37 | 655.97 |
| 33 | 609.43 | 605.93 | 763.06 | 699.95 |
| 48 | 854.59 | 825.81 | 1,051.13 | 952.78 |
| 64 | 1,137.65 | 1,079.82 | 1,390.04 | 1,244.20 |
| 128 | 2,276.90 | 2,100.27 | 2,798.56 | 2,422.13 |

Use tiles from M=33 for Q4_K and M=17 for Q5_K. Below those crossovers, starting at M=16, one VL call spans both consecutive matrices. At M=32 Q4_K this measured 543.02 µs against 545.49 µs for two calls. At M=16 Q5_K it measured 350.62 against 349.24 µs. Treat differences this small as neutral. Both shared paths matched both separate projections bitwise across 13 widths including odd tails.

LUT4 paired gate/up matched at 0 ULP for M=2 through 8 on IQ4_XS, IQ3_S and IQ3_XXS. Median separate/paired time ratios across widths were 1.0030, 1.0026 and 1.0030 respectively (range 0.9998–1.0049). The paired default is limited to this X Plus family. `OXE_LUT4_PAIRED=0` opts out.
