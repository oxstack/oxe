# Wave 13A · Qwen4 Metal verification on M4 Pro

**Keep CPU steps as the default.** Metal won three of five decode medians. Both edits and sampled decode cleared 75.5 tok/s. Prose, warm edit, both prompt wall times and agreement with the independent FP32 reference missed promotion. The experimental setting remains `OXE_METAL_QWEN_STEP=1`.

Four-row verification fell from **37.63 to 34.59 ms**, leaving **9.59 ms** to reach 25 ms. GPU time alone was 31.95 ms. With a 1.50 ms host budget the GPU would need to shed 8.45 ms. Six-row verification fell from 58.59 to 49.21 ms. Wider trees reduced throughput on every measured route.

[Raw runs, token hashes, profiles and reference comparisons](V090-WAVE13A-METAL-25MS-CROWN.json) · [Candidate](https://github.com/oxstack/oxe/commit/39f1a26df63d661b2f122811bbd331c9afa0f1a3) · [CPU control](https://github.com/oxstack/oxe/commit/3ff787e46056c06628b5969b3e9db83d758c007d) · [Wave 12A](V090-WAVE12A-HALF4-RESIDENCY-CROWN.md)

## Seven strict workloads

The first two rates measure prompt ingestion. All other rates measure generation. Wall time spans the complete HTTP request, including generation. Each column uses its own median. The 75.5 tok/s line is the requested bandwidth-normalized threshold. We did not run Strata on this device.

| Request, input → output | CPU tok/s | Metal tok/s | Rate change | CPU wall ms | Metal wall ms |
|---|---:|---:|---:|---:|---:|
| Prefill 4,096 → 64 | 631.43 | 632.22 | +0.13% | 7,673.7 | 8,008.9 |
| Prefill 16,384 → 64 | 447.08 | 438.19 | -1.99% | 37,706.8 | 38,780.5 |
| Prose 44 → 128 | 67.15 | 66.82 | -0.48% | 2,190.5 | 2,218.4 |
| Code 53 → 160 | 70.52 | 70.74 | +0.31% | 2,554.7 | 2,551.1 |
| Cold edit 985 → 192 | 69.52 | 115.49 | +66.13% | 4,844.1 | 3,510.6 |
| Warm edit 985 cached → 192 | 147.61 | 141.00 | -4.47% | 1,303.5 | 1,364.2 |
| Sampled 44 → 48 | 69.97 | 77.74 | +11.11% | 906.8 | 843.3 |

Metal exceeded the 4K and 16K wall limits by 109 and 280 ms. Matching CPU within 0.5% would require cuts of 297 and 885 ms respectively. Code led by just 0.31%. CPU code ranged from 52.94 to 71.16 tok/s, so this median win is fragile. Prose needs another 8.68 tok/s and code another 4.76 to reach 75.5. Warm edit needs 6.60 more to catch CPU.

Both arms matched 18/18 greedy and 3/3 seeded streams against their respective plain oracles. The two resident tests passed quiet replay, full-logit rejection, rewind, sibling isolation and checkpoint export through width 25. The shader suite checked the two-stage selection against CPU argmax, paired loads against the unpacker, 11 Hyper and shared widths, routed projections, recurrence, sparse attention and indirect grids.

Median peak RSS was 18.71 GiB on Metal and 21.29 GiB on CPU. Maximum peaks were 19.11 and 21.30 GiB. Both median idle readings were 0.00%. Queue, render and tokenize combined peaked at 0.46 ms on Metal and 8.00 ms on CPU (A1, 4K). Requests used rendered IDs. These figures exclude streaming, proxy and chat templating costs.

## Where the step time goes

| Median ms | Before T4 | After T4 | Before T6 | After T6 |
|---|---:|---:|---:|
| Step wall | 37.628 | 34.591 | 58.588 | 49.208 |
| GPU interval | 32.114 | 31.953 | 50.321 | 46.535 |
| Wall less GPU | 5.730 | 2.600 | 8.391 | 2.669 |
| GDN QKV | 3.486 | 3.453 | 5.426 | 5.369 |
| GDN Z | 3.233 | 3.208 | 4.403 | 4.504 |
| Conv and gates | 1.674 | 1.809 | 1.725 | 1.645 |
| Recurrence | 0.501 | 0.501 | 0.794 | 0.792 |
| Attention indexing | 0.199 | 0.220 | 0.259 | 0.264 |
| Full attention Q | 0.823 | 0.828 | 1.230 | 1.262 |
| K | 0.414 | 0.424 | 0.777 | 0.793 |
| V | 0.418 | 0.419 | 0.782 | 0.745 |
| QKV norm, RoPE and KV write | 0.336 | 0.335 | 0.336 | 0.334 |
| Full attention and gate | 0.892 | 0.907 | 0.863 | 0.875 |
| Output projection, all layers | 1.835 | 1.834 | 3.052 | 3.047 |
| Norm and residual | 1.053 | 1.096 | 1.129 | 1.189 |
| PLE layer | 0.389 | 0.392 | 0.653 | 0.655 |
| Hyper down and inject | 2.691 | 2.479 | 6.401 | 4.254 |
| Hyper raise and mix | 1.671 | 1.717 | 2.431 | 2.422 |
| Router | 1.663 | 1.749 | 2.558 | 2.209 |
| Shared gate/up and scale | 1.649 | 1.714 | 3.092 | 3.626 |
| Shared down | 2.165 | 1.401 | 4.994 | 4.548 |
| Routed gate/up | 7.965 | 7.846 | 11.574 | 11.494 |
| Routed down | 4.641 | 4.608 | 6.712 | 6.619 |
| Expert combine | 0.230 | 0.230 | 0.247 | 0.248 |
| LM head | 2.459 | 2.458 | 4.896 | 3.949 |
| Argmax | 0.244 | 0.022 | 0.216 | 0.030 |
| Pass sum less GPU | 8.440 | 7.800 | 14.249 | 14.324 |

The [encoder](../../crates/qwen4exp/csrc/step_encoder.inc) samples compute pass boundaries in a single command buffer. These diagnostic splits change scheduling and encoding cost. The GPU interval is measured directly. Some encoder intervals overlap even with ordered commands inside each encoder. Their sum minus GPU time is a signed difference that includes gaps. It cannot isolate hardware barrier stalls. Rows in the table are independent medians and do not form an additive partition.

GDN QKV is a single packed projection. Convolution includes recurrent gates and live history. The index path includes pooling, index projections and their RoPE. Attention includes the output gate. Norm includes residual injection, initial stream setup and recurrent normalization. Shared gate/up includes SwiGLU and the shared scale. Routed gate/up includes its activation. The final residual combine has its own interval. Hyper already fuses down with injection and raise with mixing. These fused operations have no separate timestamps.

| Median ms | Before T4 | After T4 | Before T6 | After T6 |
|---|---:|---:|---:|
| Host embedding and launch, outside step | 0.187 | 0.167 | 0.318 | 0.224 |
| History import | 0.000 | 0.000 | 0.000 | 0.000 |
| State import | 0.000 | 0.000 | 0.000 | 0.000 |
| Attention cache setup | 0.001 | 0.001 | 0.001 | 0.001 |
| Other encoding and setup | 1.828 | 1.984 | 1.913 | 2.030 |
| Remaining PLE wait and conversion | 3.209 | 0.003 | 5.803 | 0.004 |
| Commit call | 0.014 | 0.018 | 0.015 | 0.018 |
| Submit to GPU start, includes commit | 0.518 | 0.491 | 0.537 | 0.513 |
| GPU end to host wake | 0.105 | 0.107 | 0.108 | 0.108 |

The four-row medians cover 76 steps per build across prose, code and sample. Prose fell from 38.17 to 34.71 ms and code from 37.30 to 34.39 ms. The six-row medians cover 125 steps per build. Prose fell from 59.04 to 49.15 ms and code from 58.23 to 49.20 ms. The JSON separates each workload. The first step is included. CPU blk.40 calls are outside this interval. Their medians on the default schedule went from 0.647 to 0.490 ms on prose and 0.640 to 0.494 ms on code.

Four-row PLE wait peaked at 11.80 ms before and 0.007 ms after. The six-row maximum after was 1.11 ms. The four-row greedy steps did not copy a full vocabulary matrix. The two sampled four-row copies took 0.094 ms at the median on the candidate. The head reads 417,177,600 packed bytes per four-row projection, about 170 GB/s effective at 2.46 ms. The six-row head fell from 4.90 to 3.95 ms.

The four-row median was 758.5 distinct expert selections summed across layers out of 1,280 routes. Six rows used 952 out of 1,920. At 1,867,776–1,900,544 packed bytes per selection depending on gate format, four rows represent roughly 1.42–1.44 GB. Dividing by the 12.45 ms sum of routed medians gives about 114–116 GB/s effective. This estimate excludes activation traffic and does not measure DRAM transactions. Routed projections remain about 3.95 ms over the 8.50 ms goal. Fused Hyper projections total 4.20 ms before separate norms, 2.20 ms over their goal. The host gap is 1.10 ms over budget. These differences cannot be added as independent speedups.

## Changes and controls

- **PLE.** A token has different embedding rows in different histories. The graph hashes the n-gram separately for each of 16 heads. The existing Clock cache holds 690,826 exact 72-byte rows. On macOS the step flag lowers the parallel read threshold from 512 missing pages to eight. Up to 16 scoped readers fill reusable scratch capped at 8 MiB per worker. The all-hit path still finishes inline. The host gather callback converts the cached bytes directly into the existing shared embedding buffer. The default path never binds the 10.73 GiB table. Process-local caches start empty, but macOS file caching is uncontrolled.
- **Head and selection.** Four-row Q6_K already shares weights across all four rows. Two paired-load experiments took 3.47 and 2.57 ms versus 2.47 ms for the existing four-output kernel in a synthetic 248,320 × 2,048 probe. Six rows now use two outputs and six accumulators per output in one pass. Greedy verification already used GPU argmax. The new first stage assigns 256 SIMD groups to each row, reusing dead attention scratch. The second stage compares their winning IDs, breaking ties by lowest ID. Full logits remain available to the sampler and replay.
- **Experts.** Existing routing groups tokens by expert and reuses each unpacked stripe for up to eight routes. Q4_K and Q5_K now load adjacent channel pairs with one 16-byte vector per stripe for one or two matches. Synthetic single-route batches of eight experts went from 67.9 to 65.0 µs for Q4_K gate/up and 40.4 to 39.7 µs for Q5_K down. Four-route and wider results were mixed, so they retain the existing loads. The R4 lookup path keeps its paired nibble reader. Larger threadgroups cost throughput on common single-route R4 tiles.
- **Scheduling.** The production encoder already uses concurrent dispatch. Shared gate/up and scale now run alongside router scoring. Shared down and routed gate/up can overlap after route selection. The barrier before routed down protects both branches. Six-row trees use single tiles for shared gate/up and both Hyper projections. Four-row shared gate/up unrolls two packed loads per iteration. The CPU draft still depends on accepted hidden states and runs alongside eligible recurrent replay.

Single runs with the tree budget override, excluded from the medians. The supported range starts at six. Each cell is generation tok/s.

| OXE_MTP_TREE | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|
| 6 | 40.77 | 51.99 | 65.13 | 69.43 |
| 7 | 41.48 | 52.32 | 65.95 | 67.75 |
| 8 | 42.09 | 52.13 | 61.26 | 68.00 |

All 12 controls matched their plain streams. The override is left unset.

## Validation

Formatting, workspace Clippy with warnings denied, the locked workspace suite (1,884 passed, 127 ignored), four PLE tests with the step flag, both ignored resident tests, the Metal step suite and the tree scan passed. On this machine the workspace run used a canonical target path under `/private/tmp` and the system Python for loopback server fixtures.

## Numerical quality

The teacher-forced continuation used the first 20,000 characters of the v0.5.18 source and the summary template, giving 5,548 rendered IDs. All 248,320 logits were finite at all 64 prefixes. The Metal, CPU and FP32 files matched the Wave 12A digests byte for byte. [llama.cpp Metal](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) offloaded 42/42 layers. The independent reference used FP32 products on dequantized weights and FP32 KV. KL is in nats, reference distribution first.

| Reference → candidate | Top-1 | First KL | Decode KL, 63 rows | All 64 KL |
|---|---:|---:|---:|---:|
| llama.cpp → oxe Metal | 64/64 | 0.033360 | 0.001506 | 0.002004 |
| FP32 → oxe Metal | 63/64 | 0.014766 | 0.002923 | 0.003108 |
| FP32 → llama.cpp | 63/64 | 0.065276 | 0.002589 | 0.003568 |
| FP32 → oxe CPU steps | 64/64 | 0.042339 | 0.003618 | 0.004223 |

Only the llama.cpp comparison clears 64/64 and decode KL ≤ 0.0016 for this candidate. The FP32 comparison misses by one top choice and 0.001323 nats. Same-backend exactness and cross-backend numerical agreement are separate checks.

## Reproduction

Follow the [Wave 12A setup](V090-WAVE12A-HALF4-RESIDENCY-CROWN.md#reproduction) on Apple M4 Pro, 16 GPU cores, 48 GiB, macOS 27.3, Qwen4-35B-A3B-UD-Q4_K_S. Build locked release Flash binaries with Rust 1.100.1, both pinned ggml variants and OpenMP_ROOT unset. Use the [live driver](../../tools/lab/m4-night/live.py) prompts and request bodies, one sequence, context 18,432, ubatch 2,048, Q8 KV, eight threads for batch and decode, native MTP depth three, idle reprefill off and KMP_BLOCKTIME=0. Keep default Metal prompt ingestion on both arms. Set OXE_METAL_QWEN_STEP=0 on main and 1 on the candidate.

Render once. Start each arm with a fresh process and cache directory. Wait for 40/40 layers at 256/256 experts. Reuse only the preceding edit. Sample prose at temperature 0.6 with seed 42. Run plain oracles with --spec-type none on each binary, including the sample. Compare SHA-256 of little-endian output IDs. Measure A B / B A / A B with profiling off, without builds or tests. Measure peak RSS via wait4 and process CPU over three seconds after two seconds idle. Background services and clocks were uncontrolled.

Run separate prose, code and sample processes with `OXE_METAL_STEP_PROFILE=1`, in baseline and candidate order at default settings, then in reverse order with `OXE_MTP_TREE=8`. Apply the finer timestamp splits to 095819a8 for the baseline. Use the [Wave 4 reference procedure](V071-APPLE-M4-PRO-METAL-PREFILL-WAVE4.md#reproduction) with the step flag enabled on the Metal producer and disabled on the CPU follower. Split the comparison sums after the first row. Keep logits local.
