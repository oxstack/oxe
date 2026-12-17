# Wave 14A · Qwen4 resident Metal verification on M4 Pro

**Enable Metal steps by default on eligible Apple Silicon Macs.** The revised release decision accepts two workload regressions in exchange for five wins and 2.26 GiB lower median peak RSS. The original seven-workload gate did not pass. Metal won four of five decode medians and the 16K request. Warm edit trailed CPU by 2.12 tok/s. The 4K request exceeded the allowed 1% wall-time margin by 67.2 ms. Only cold edit, warm edit and sampled decode cleared 75.5 tok/s. Prose and code fell short by 7.19 and 3.59 tok/s. Set `OXE_METAL_QWEN_STEP=0` before startup to use CPU steps with eligible Metal prefill.

[Measurements, hashes and profiles](V090-WAVE14A-METAL-DEFAULT-CROWN.json) · [Rebased optimization](https://github.com/oxstack/oxe/commit/abddbcab2bdae6065e687af9e8445c20e369d7fe) · [CPU control](https://github.com/oxstack/oxe/commit/8ad3066e6c78068e2ec9d2b9ac131611080413ff) · [Wave 13A](V090-WAVE13A-METAL-25MS-CROWN.md)

## Interleaved strict runs

The first two rates measure prompt ingestion. The other five measure generation. Wall time covers the whole HTTP request, including generation. Each column is a separate median of three runs. The 75.5 tok/s threshold is a target. No Strata run was performed here.

| Request, input → output | CPU tok/s | Metal tok/s | Rate change | CPU wall ms | Metal wall ms | Wall change |
|---|---:|---:|---:|---:|---:|---:|
| Prefill 4,096 → 64 | 619.48 | 620.65 | +0.19% | 8,016.9 | 8,164.3 | +1.84% |
| Prefill 16,384 → 64 | 420.36 | 425.12 | +1.13% | 40,088.9 | 39,890.4 | -0.49% |
| Prose 44 → 128 | 66.06 | 68.31 | +3.41% | 2,231.7 | 2,145.6 | -3.86% |
| Code 53 → 160 | 68.46 | 71.91 | +5.04% | 2,623.4 | 2,477.5 | -5.56% |
| Cold edit 985 → 192 | 70.40 | 104.21 | +48.02% | 4,666.8 | 3,656.3 | -21.65% |
| Warm edit 985 cached → 192 | 143.54 | 141.43 | -1.47% | 1,340.0 | 1,360.4 | +1.52% |
| Sampled 44 → 48 | 66.25 | 79.83 | +20.50% | 991.1 | 794.3 | -19.86% |

Both arms matched their own plain oracles on 18/18 greedy and 3/3 seeded streams. The runs reproduced Wave 13A's token hashes. CPU prose ranged from 49.31 to 66.99 tok/s. All three Metal prose runs exceeded that range. Warm edit was close, with CPU ahead in two pairs. Metal accepted 181/181 warm drafts each time. At 4K the median prompt stage was 6,599.5 ms on Metal versus 6,612.0 on CPU. The following 64 tokens took 1,500.3 versus 1,361.6 ms. Separate medians do not add to the wall median.

Median peak RSS fell from 21.30 to 19.04 GiB. The maximum was 21.54 GiB on CPU and 19.77 GiB on Metal. Median idle CPU was 0.00% for both. Queue, rendering and tokenization combined peaked at 0.35 ms on CPU and 0.23 ms on Metal. These rendered-ID requests exclude chat templating, streaming and proxy overhead.

The interleaved measurements and profiles used `c9be175` with Metal explicitly enabled, before the policy change. The same optimization patch rebased as `abddbca` on merged Wave 13A. The [default change](https://github.com/oxstack/oxe/commit/92663dcfede7573d1ca5e40979d83cfc1cdac6d2) also checks device support and pipeline availability before enabling Metal steps. The CPU path handles unsupported layouts, incomplete expert residency and failures before submission. After submission a failed command can have written KV, so the request fails instead of retrying against uncertain state.

## Verification profile

| Median ms | Wave 13A T4 | Wave 14A T4 | Wave 13A T6 | Wave 14A T6 |
|---|---:|---:|---:|---:|
| Step wall | 34.591 | 32.802 | 49.208 | 47.350 |
| GPU span | 31.953 | 31.418 | 46.535 | 45.802 |
| Wall less GPU | 2.600 | 1.338 | 2.669 | 1.518 |
| Signed buffer gap | — | -0.712 | — | -1.106 |
| Host gather outside step | 0.167 | 0.204 | 0.224 | 0.346 |
| History import | 0.000 | 0.000 | 0.000 | 0.000 |
| State import | 0.000 | 0.000 | 0.000 | 0.000 |
| Cache setup | 0.001 | 0.001 | 0.001 | 0.001 |
| PLE wait | 0.003 | 0.277 | 0.004 | 0.616 |
| Other encoding and setup | 1.984 | 2.830 | 2.030 | 2.025 |
| Commit calls | 0.018 | 0.019 | 0.018 | 0.016 |
| First submit to GPU start | 0.491 | 0.495 | 0.513 | 0.482 |
| Wake | 0.107 | 0.094 | 0.108 | 0.085 |
| Norm and residual | 1.096 | 1.130 | 1.189 | 1.272 |
| Hyper down and inject | 2.479 | 2.537 | 4.254 | 4.201 |
| Hyper raise and mix | 1.717 | 1.605 | 2.422 | 2.234 |
| PLE layer | 0.392 | 0.385 | 0.655 | 0.649 |
| GDN QKV | 3.453 | 3.510 | 5.369 | 5.370 |
| GDN Z | 3.208 | 3.231 | 4.504 | 4.456 |
| Convolution and gates | 1.809 | 1.721 | 1.645 | 1.563 |
| Recurrence | 0.501 | 0.502 | 0.792 | 0.790 |
| Attention indexing | 0.220 | 0.192 | 0.264 | 0.228 |
| Full attention Q | 0.828 | 0.820 | 1.262 | 1.223 |
| K | 0.424 | 0.418 | 0.793 | 0.783 |
| V | 0.419 | 0.420 | 0.745 | 0.783 |
| Norm, RoPE and KV write | 0.335 | 0.323 | 0.334 | 0.319 |
| Full attention and gate | 0.907 | 0.850 | 0.875 | 0.835 |
| Output projection | 1.834 | 1.844 | 3.047 | 3.040 |
| Router | 1.749 | 1.662 | 2.209 | 2.126 |
| Routed gate and up | 7.846 | 7.932 | 11.494 | 11.491 |
| Routed down | 4.608 | 4.376 | 6.619 | 6.548 |
| Expert combine | 0.230 | 0.210 | 0.248 | 0.212 |
| Shared gate, up and scale | 1.714 | 1.696 | 3.626 | 4.093 |
| Shared down | 1.401 | 2.431 | 4.548 | 4.718 |
| LM head | 2.458 | 2.458 | 3.949 | 3.948 |
| Argmax | 0.022 | 0.021 | 0.030 | 0.025 |
| Pass sum less GPU | 7.800 | 8.865 | 14.324 | 15.139 |

Four-row wall time fell **1.79 ms** from Wave 13A to 32.80 ms. The 25 ms goal still needs 7.80 ms. Even with zero host overhead, the measured GPU span would need to fall by 6.42 ms. The gap outside the GPU span shrank by 1.26 ms but remained above the 0.9 ms target. Gathering before the first submission exposed 0.277 ms of PLE wait at T4. Earlier submission hides part of the encoding time.

The T4 diagnostic combined 70 steps from prose, code and sample, versus 76 in Wave 13A. T6 combined 125 steps in each wave with the tree budget set to eight. The profiles include the first step. GPU span runs from the first buffer's start to the final buffer's end. The second start minus the first end ranged from −0.923 to 0 ms at T4 and −1.324 to 0 ms at T6, including zeros for unsplit steps. No positive gap was visible at this granularity. Overlapping timestamps cannot rule out stalls within an encoder. Profiling splits passes and changes scheduling. Pass medians overlap and cannot be added as independent savings.

**Routed projections remain the largest cost.** The median T4 step had 769 distinct layer–expert pairs. At 1,867,776–1,900,544 packed bytes per pair, this implies 1.44–1.46 GB and about 117–119 GB/s over 12.31 ms. At 180 GB/s those bytes would take 7.98–8.12 ms. Down fell 0.23 ms while gate/up rose 0.09 ms. Hyper totaled 4.14 ms against 2.6 ms. GDN QKV and Z measured 3.51 and 3.23 ms separately. The head stayed at 2.46 ms for 417,177,600 bytes, about 170 GB/s. Shared down rose from 1.40 to 2.43 ms in the diagnostic encoder. It overlaps routed gate/up in production.

### Warm edit

The second edit spent **996.2 of 1,338.9 profiled step milliseconds (74.4%)** in six 25-row windows. The other four windows had 5, 9, 17 and 10 rows. Tuning only 6–12 rows would miss most work. At 25 rows, median wall was 165.64 ms and GPU span was 164.16 ms. Routed gate/up took 38.95 ms and down 21.17 ms, with 3,020 distinct layer–expert pairs. GDN QKV and Z took 19.17 and 13.21 ms. Hyper down/inject took 20.99 ms, raise/mix 7.12 ms, shared down 15.56 ms and the head 20.99 ms. The four-row projection grid requires seven tiles for 25 rows. Changing the final tile or copy schedule needs independent full-logit and throughput checks. The benchmark shows where time goes on Metal, without a matched CPU per-pass attribution.

## What changed

The [resident encoder](../../crates/qwen4exp/csrc/step_encoder.inc) validates all 40 borrowed arenas before submission. On live steps with a residency set, the first command buffer covers layers 0–4, including PLE. The host finishes the gather before committing it, then encodes layers 5–39 and the head on the same queue. The first step and steps without a residency set keep one submission. A failed second encoding drains outstanding work before scratch or borrowed arenas can be reused. Both completions must succeed before publishing the new bank.

The [routed kernel](../../crates/qwen4exp/csrc/step.metal) already dispatches one compact tile per active expert and two output channels per SIMD group. An expert can occur at most once per input row. The new two-to-four-row Q5_K down pipeline therefore omits the eight-route accumulator path. Wider inputs retain the old kernel. The FP32 activation dots, per-lane order, half-rounded unpack and SIMD reductions stay unchanged.

### Routed probes

Two captured four-row steps selected 758 and 759 distinct layer–expert pairs. The probes replayed their route lists, per-layer formats and counts against synthetic packed weights in contiguous slots. The timings include the direct dispatches by format, with six warmups and nine measured submissions per variant. They exclude route selection and indirect grid generation. These are effective packed bytes per time, without a hardware DRAM counter. They are separate from live pass timings.

| Variant, ms | R4 758 | Q4_K 758 | Q5_K 758 | R4 759 | Q4_K 759 | Q5_K 759 |
|---|---:|---:|---:|---:|---:|---:|
| Existing two outputs | 1.077 | 5.144 | 4.482 | 0.969 | 5.269 | 4.472 |
| Four outputs in two pairs | 1.149 | 5.467 | 4.520 | 1.076 | 5.588 | 4.508 |
| Unroll K twice | 1.329 | 6.582 | 4.675 | 1.248 | 6.652 | 4.642 |
| Separate eight-byte stripes | 1.070 | 5.194 | 4.400 | 0.966 | 5.317 | 4.374 |
| Paired 16-byte stripes through four routes | 1.069 | 5.127 | 4.521 | 0.967 | 5.247 | 4.496 |
| Short Q5_K pipeline | — | — | 4.280 | — | — | 4.260 |

The stripe variants leave R4 unchanged. Q4_K accounted for 703–731 MB of gate/up weights and sustained 137–139 GB/s even without indirect dispatch. R4 reached 165–173 GB/s. The reduced Q5_K specialization reached 128 GB/s. These measurements rule out empty expert groups as the main shortfall. They cannot distinguish register spills, cache misses and ALU stalls. Unrolling exposes adjacent K iterations but does not establish that the compiler double-buffered their loads.

### Dense and Hyper probes

GDN QKV and Z already run without an intervening barrier in the concurrent production encoder. Hyper down consumes the normalized streams, raise reads its output, and the following projections read the mixed result. The two Hyper dispatches cannot execute concurrently as written.

On four rows the existing four-output Q8_0 projection (2,048 → 8,192) measured 218 GB/s, versus 115 and 191 GB/s at two and eight outputs. Loading a vector of four half scales measured 217 GB/s. The 248,320-output Q6_K head measured 2.466 ms, versus 3.007 and 2.867 ms at two and eight outputs. Unrolling by two or four missed the existing head. The production Q8_0 wide path took 124 and 141 µs at six and eight rows. Single tiles took at least 162 and 167 µs. At twelve rows the wide kernel took 270 µs versus 303 µs with unconditional four-row tiles.

For 81 synthetic Hyper down/inject dispatches at four rows, two SIMD groups per threadgroup with the existing eight-way unroll took 3.19 ms. One and four groups took 3.27 and 3.71 ms. Splitting the rows into pairs took at least 3.40 ms. The synthetic probe includes injection on the last pass. The live graph omits it. Dense and Hyper probes used two warmups and seven samples. The JSON names dense variants by output count or unroll, format and row count, and Hyper variants by groups, unroll and tile width. Microprobes ran separately from the timed HTTP runs, with background work uncontrolled.

## Numerical quality and replay

All 248,320 logits were finite at each of 64 aligned prefixes. The [teacher-forced comparison](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) used 5,548 IDs rendered from the 20,000-character source slice. [llama.cpp Metal](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) offloaded 42/42 layers. The independent projection reference uses dequantized weights, FP32 products and FP32 KV. The oxe Metal, CPU, FP32 and continuation files matched their Wave 13A hashes. KL is in nats, reference distribution first.

| Reference → candidate | Top-1 | First KL | Decode KL, 63 rows | All 64 KL |
|---|---:|---:|---:|---:|
| llama.cpp Metal → oxe Metal | 64/64 | 0.033360 | 0.001506 | 0.002004 |
| FP32 → oxe Metal | 63/64 | 0.014766 | 0.002923 | 0.003108 |
| FP32 → llama.cpp Metal | 63/64 | 0.065276 | 0.002589 | 0.003568 |
| FP32 → oxe CPU steps | 64/64 | 0.042339 | 0.003618 | 0.004223 |

The numerical gate passes. The comparison to llama.cpp clears 64/64 and 0.0016 decode KL. Against FP32 the all-row mean clears 0.0032 and beats llama.cpp. The first row explains that advantage. Over just the 63 decode rows llama.cpp was closer to FP32. The 63/64 FP32 agreement is reported separately from same-backend exactness.

The Metal shader suite passed routed projections against singleton execution, 11 Hyper and shared widths, 25 GDN replay widths, seven QSA contexts and three indirect grids. Both ignored resident tests passed, including quiet replay, rejection, rewind, poisoned siblings and checkpoint export through width 25. The new consecutive-window test verifies 4, 6, 12 and 12 rows while committing 2, 3, 8 and 12 respectively, checking full logits against the plain continuation after each partial commit. Formatting, workspace Clippy with warnings denied, locked workspace tests (1,886 passed, 127 ignored) and the tree scan passed.

After promotion the release server repeated all seven requests with the variable unset and again with `OXE_METAL_QWEN_STEP=0`. Both runs retained eligible Metal prefill. Only the default logged Metal steps. All 14 outputs matched their respective plain oracles. Both ignored resident tests also passed under each setting. Separate 128-token requests with `OXE_METAL_RESIDENT=0` and Q4 V-cache each completed without Metal steps. These checks are excluded from the interleaved medians.

## Reproduction

Use Apple M4 Pro, 16 GPU cores, 48 GiB, macOS 27.3 and Qwen4-35B-A3B-UD-Q4_K_S. Build locked release Flash binaries with Rust 1.100.1 in **separate target directories** under `/private/tmp` with both pinned ggml variants and `OpenMP_ROOT` unset. A shared target reused a build script pointing to the CPU checkout during preparation. That trial binary was discarded. Check the release profiler for `buffer_gap` and the Metal library for `step_down_small`.

Use the [Wave 13A protocol](V090-WAVE13A-METAL-25MS-CROWN.md#reproduction) and [live driver](../../tools/lab/m4-night/live.py). Render once from v0.5.18. Use default Metal prompt ingestion on both arms, strict mode, one sequence, context 18,432, ubatch 2,048, Q8 KV, native MTP depth three, eight threads each for batch and decode, idle reprefill off and KMP_BLOCKTIME=0. Set OXE_METAL_QWEN_STEP to 0 for A and 1 for B. Start a new server and cache directory for each run. Wait for 40/40 layers at 256/256 experts. Reuse only the preceding edit. Sample prose at temperature 0.6 with seed 42. Run both plain oracles with speculation disabled, including the sample. Compare SHA-256 of little-endian token IDs. Keep raw prompts, IDs, traces and logits local.

Run A B / B A / A B without profiling, builds or tests. Use wait4 for peak RSS and process CPU over three seconds after two seconds idle. Background services, filesystem cache and clocks were uncontrolled. Measure profiles separately with OXE_METAL_STEP_PROFILE=1 on prose, code and sample at default settings and with OXE_MTP_TREE=8 for T6. For the warm profile send the edit twice and retain only the second request's steps.
