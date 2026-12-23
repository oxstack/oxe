# Snapdragon X Plus W2-S2 qualification

These are local engineering measurements on an 8-core Snapdragon X Plus with 32 GiB of shared memory, Linux AArch64, Adreno and Hexagon v73. A is `d8c1d3c4`. B is the candidate in this checkout. All means are arithmetic means of per-process rates. This build missed the throughput targets.

## Qwen4-35B FITQ2

The resident 3 BPW run used six CPU workers, the Adreno head, greedy MTP at K=8 and a rank-256 FQSV2562+ sidecar with eight exact modes and 16 reranked blocks. The sidecar came from the repository exporter and `fitq-head-plus.py` without calibration prompts. Each process generated 32 tokens. The rate covers 31 decode steps after the first prediction. Draft time is the mean per proposal.

The 29-token prompt was “Explain why a replicated database can return stale reads even after a successful write. Include a concrete sequence of events and discuss what the client observes.” The 128-token context-copy prompt repeats the benchmark's counting seed. The second pass follows an engine reset with warm weights. The first-pass table uses separate fresh processes and includes OS page-cache effects. The first A process incurred many more minor faults than subsequent trials.

### First pass

| Trial | Prefill tok/s | Decode tok/s | Draft ms | Decode minor faults |
|---|---:|---:|---:|---:|
| hard 1 A | 7.3132 | 3.7636 | 1.4972 | 635096 |
| hard 2 B | 32.0403 | 8.6644 | 1.1040 | 91055 |
| hard 3 B | 45.4169 | 9.7489 | 1.0364 | 69846 |
| hard 4 A | 46.3273 | 9.7245 | 1.0147 | 51027 |
| copy 1 A | 48.6138 | 11.7660 | 1.7876 | 63405 |
| copy 2 B | 63.5668 | 24.1812 | 1.0158 | 20720 |
| copy 3 B | 65.8351 | 23.8990 | 0.9991 | 6697 |
| copy 4 A | 69.8343 | 24.7606 | 0.9375 | 6147 |

### Warm pass

| Trial | Prefill tok/s | Decode tok/s | Draft ms | Decode minor faults |
|---|---:|---:|---:|---:|
| hard 1 A | 52.3451 | 9.5687 | 1.0339 | 57810 |
| hard 2 B | 55.1997 | 9.9765 | 0.9455 | 0 |
| hard 3 B | 54.3983 | 9.8727 | 0.9387 | 0 |
| hard 4 A | 54.0440 | 9.8547 | 0.9760 | 0 |
| copy 1 A | 75.3306 | 25.3317 | 0.9341 | 0 |
| copy 2 B | 74.7350 | 24.7113 | 0.9450 | 0 |
| copy 3 B | 74.9556 | 25.1733 | 0.9486 | 0 |
| copy 4 A | 76.4963 | 25.0922 | 0.9447 | 0 |

Warm prose averaged 9.71 → 9.92 tok/s and 1.005 → 0.942 ms per draft proposal. Warm context copy averaged 25.21 → 24.94 tok/s. Each prose run accepted 18 of 94 proposals. Context copy accepted ten copied tokens.

Both builds returned identical IDs within each workload and recorded zero scalar fallbacks. A separate resident plain greedy replay with a 16-token counting seed matched 31 of 31 BLAKE3 hashes over full FP32 vocabulary rows. The speculative comparison checked emitted IDs. Live projection tests also covered every M from 8 to 16 with a 25% CPU suffix.

### Adreno full-vocabulary greedy head

The FQ6 test used K=2048, N=248320, synthetic packed weights and the same scalar inverse reference for both builds. Each column is one fresh test process. Each measurement times one greedy submission through readback after a full projection. The reported subgroup width was 128 with 64 active lanes. These are head-only milliseconds per batch.

| M | A1 | B1 | B2 | A2 |
|---|---:|---:|---:|---:|
| 8 | 16.171 | 16.195 | 15.998 | 16.070 |
| 9 | 17.142 | 17.288 | 16.586 | 17.071 |
| 10 | 29.264 | 27.355 | 26.995 | 29.381 |
| 11 | 29.508 | 27.408 | 27.288 | 29.215 |
| 12 | 29.820 | 27.713 | 27.521 | 29.445 |
| 13 | 30.234 | 28.099 | 27.795 | 30.009 |
| 14 | 29.903 | 28.364 | 28.058 | 30.285 |
| 15 | 30.820 | 28.491 | 28.442 | 30.614 |
| 16 | 30.902 | 28.775 | 28.641 | 30.775 |

At M=16 the two-run means were 30.84 ms and 28.71 ms. The end-to-end benchmark includes the rest of the model and proposal acceptance.

## MiniCPM5-15B-A2.5B Q4_K_M

Each process used three CDSP sessions, a 4096-token microbatch, an 8192-token context, DSpark K=7, greedy decoding and audit logging. The full-pass and private FFN switches were enabled on both builds, with `OXE_NPU_RESIDENT_MOE=1` and `OXE_NPU_FULL_HOT=0`. W4A8 is lossy. Comparisons stay within each weight format.

Cold prefill used the first 4096 tokens of the server service source, with no cache reuse and two outputs. The next requests used the MiniCPM5 Wave 17 HTTP prose and code prompts, followed by a warm edit. Each generated 64 IDs. The warm edit reused 348 tokens. All throughput columns are in tok/s. MoE calls cover cold prefill and its two-token request.

### Native strict

| Trial | Cold prefill | Prose | Code | Warm edit | MoE calls | VTCM FFN calls |
|---|---:|---:|---:|---:|---:|---:|
| 1 A | 438.14 | 49.38 | 61.79 | 73.98 | 260 | 0 |
| 2 B | 465.43 | 50.87 | 46.84 | 74.97 | 260 | 0 |
| 3 B | 451.42 | 49.43 | 61.20 | 73.60 | 260 | 0 |
| 4 A | 511.07 | 49.39 | 62.08 | 74.70 | 260 | 0 |
| 5 B | 520.52 | 47.56 | 61.90 | 74.59 | 260 | 0 |
| 6 A | 507.21 | 49.57 | 59.76 | 68.47 | 260 | 0 |
| 7 A | 503.59 | 49.53 | 64.01 | 74.17 | 260 | 0 |
| 8 B | 509.22 | 49.99 | 62.27 | 74.63 | 260 | 0 |
| A mean | 490.00 | 49.47 | 61.91 | 72.83 | 260 | 0 |
| B mean | 486.65 | 49.47 | 58.05 | 74.44 | 260 | 0 |

### Experimental W4A8

| Trial | Cold prefill | Prose | Code | Warm edit | MoE calls | VTCM FFN calls |
|---|---:|---:|---:|---:|---:|---:|
| 1 A | 727.67 | 49.66 | 61.07 | 74.54 | 286 | 0 |
| 2 B | 699.15 | 50.56 | 63.42 | 73.42 | 286 | 0 |
| 3 B | 729.20 | 49.66 | 62.33 | 74.44 | 286 | 0 |
| 4 A | 734.47 | 49.23 | 60.41 | 72.08 | 286 | 0 |
| 5 B | 726.99 | 49.42 | 62.84 | 74.50 | 286 | 0 |
| 6 A | 731.51 | 49.48 | 63.15 | 74.94 | 286 | 0 |
| 7 A | 718.08 | 48.88 | 63.35 | 74.01 | 286 | 0 |
| 8 B | 704.65 | 49.26 | 64.50 | 75.27 | 286 | 0 |
| A mean | 727.93 | 49.31 | 62.00 | 73.89 | 286 | 0 |
| B mean | 715.00 | 49.73 | 63.27 | 74.41 | 286 | 0 |

All 128 prose and code IDs matched per pair, as did warm-edit IDs and the logged full-logit SHA-256 digests. Each W4A8 process reported all 161 hot slots per layer across 27 layers. All 16 processes reported zero DMA-BUF file-descriptor bytes after release. This is a process-level check.

Host attention and residual updates remain execution boundaries. The two-bank change only applies to staged split descriptor tables. The private VTCM path needs one W8A8 down consumer per K chunk. A zero VTCM count means that path was not exercised by the end-to-end run.

## Isolated validation

The live Hexagon v73 layer fixture with four routed descriptor tables reduced 16 standalone calls to four submissions, matching all 30,720 FP16 values. The dense fixture reduced ten calls to three with all 18,432 values matching. These comparisons use standalone arithmetic as the reference. The baseline already batched some operations. The separate live multi-FFN test checked private intermediate isolation and recovery. The Open LLVM build found zero HVX instructions across 246 T0 symbols.

The BF16 oracle checked K=1 through 31 for the four-panel decoder and T=1 through 8 for the ordered kernel. All 121 schedule and traversal-width combinations passed on Linux with Mach-O assembly checks. The short timing sweep ran alongside other work, so the production prefetch distance stays unchanged.

## Round 2 qualification against `7ab2a9d2`

### Adreno FQ6 head

A is the preceding round's candidate. B adds the 12-row projection, pairs rotations in 128-lane workgroups and dispatches the active inverse rows. The fixture above checks K=2048, N=248320 and times one greedy head through readback per fresh process. All times are in ms. The eight trials ran in ABBA then BAAB order. Other builds were active during this sweep.

| M | A1 | B1 | B2 | A2 | B3 | A3 | A4 | B4 | Mean A | Mean B |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 15.244 | 15.234 | 15.522 | 15.406 | 15.317 | 15.329 | 15.424 | 15.261 | 15.351 | 15.333 |
| 9 | 16.443 | 16.398 | 16.584 | 16.388 | 16.628 | 16.641 | 16.481 | 16.927 | 16.488 | 16.634 |
| 10 | 26.491 | 21.358 | 21.493 | 26.625 | 21.288 | 26.487 | 26.452 | 21.549 | 26.514 | 21.422 |
| 11 | 26.756 | 21.730 | 21.849 | 26.932 | 21.844 | 26.777 | 26.857 | 21.894 | 26.831 | 21.829 |
| 12 | 27.005 | 21.861 | 22.030 | 27.176 | 21.868 | 27.052 | 27.020 | 22.179 | 27.063 | 21.984 |
| 13 | 27.314 | 27.294 | 27.517 | 27.532 | 27.452 | 27.267 | 27.315 | 27.319 | 27.357 | 27.396 |
| 14 | 27.740 | 27.722 | 27.709 | 27.758 | 27.776 | 27.600 | 27.615 | 27.670 | 27.678 | 27.719 |
| 15 | 27.977 | 27.896 | 28.028 | 28.110 | 27.993 | 27.902 | 27.953 | 28.166 | 27.986 | 28.021 |
| 16 | 28.343 | 28.197 | 28.190 | 28.201 | 28.407 | 28.133 | 28.064 | 28.302 | 28.185 | 28.274 |

The 12-row kernel saved 5.09, 5.00 and 5.08 ms at M=10, 11 and 12. M=16 remained near 28 ms. A separate prototype with shared FP32 accumulators and two-way unrolling took 40.46 ms at M=16 in a single screening run. It was discarded. Turnip reported subgroup width 128. `IR3_SHADER_DEBUG=shaderdb` emitted no register counts even with the shader cache disabled, so the register-spill hypothesis remains unverified.

### MiniCPM5 on three CDSP sessions

A uses the preceding round's candidate. B reuses the 16 MiB weight staging allocation for gathered inputs when all 161 slots in each of the 27 W4A8 layers are resident. Both output banks then share the former X and Y allocation, with a disjoint descriptor tail. The 4096-token cold request still needs separate output storage for every live routed row, and the two microbatches have separate attention dependencies. A larger command list alone cannot make those rows share a bank. A 256 MiB staging experiment reduced cold calls to 78 but displaced experts, leaving 120/161 slots. It was discarded.

The workload and units match the MiniCPM5 setup above. The build jobs were suspended for both sequences. Trial 4 A in the W4A8 series coincided with memory pressure. All runs are included. Decode timing is inconclusive.

#### Experimental W4A8

| Trial | Cold prefill | Prose | Code | Warm edit | Cold MoE calls | Private FFN calls |
|---|---:|---:|---:|---:|---:|---:|
| 1 A | 680.09 | 38.79 | 58.42 | 73.41 | 286 | 0 |
| 2 B | 764.76 | 47.44 | 58.09 | 74.61 | 156 | 0 |
| 3 B | 775.42 | 50.96 | 59.39 | 69.88 | 156 | 0 |
| 4 A | 652.89 | 12.82 | 9.87 | 30.29 | 286 | 0 |
| 5 B | 782.54 | 49.91 | 59.83 | 73.95 | 156 | 0 |
| 6 A | 738.13 | 49.03 | 61.78 | 70.73 | 286 | 0 |
| 7 A | 717.44 | 48.52 | 62.05 | 74.02 | 286 | 0 |
| 8 B | 777.28 | 48.64 | 63.87 | 74.38 | 156 | 0 |
| A mean | 697.14 | 37.29 | 48.03 | 62.11 | 286.00 | 0.00 |
| B mean | 775.00 | 49.24 | 60.30 | 73.20 | 156.00 | 0.00 |

All eight processes reported 161/161 slots and zero-copy dispatch for every cold MoE expert. The cold rate improved in each adjacent pair. The 128 prose and code IDs matched, as did cold and warm-edit IDs. Full-logit digests were stable within each schedule. The cold, code and warm-edit digests differed between schedules. Changing the grouping of expert contributions changes the FP32 accumulation order. The experimental resident W4A8 layout has its own persisted prefix identity. These results establish ID parity on these requests only.

#### Native strict

| Trial | Cold prefill | Prose | Code | Warm edit | Cold MoE calls | Private FFN calls |
|---|---:|---:|---:|---:|---:|---:|
| 1 A | 489.91 | 49.21 | 57.37 | 74.05 | 260 | 0 |
| 2 B | 477.40 | 49.14 | 60.47 | 74.07 | 260 | 0 |
| 3 B | 489.44 | 49.63 | 57.58 | 75.14 | 260 | 0 |
| 4 A | 471.75 | 49.38 | 61.38 | 74.26 | 260 | 0 |
| 5 B | 483.90 | 49.32 | 60.84 | 73.62 | 260 | 0 |
| 6 A | 493.19 | 49.22 | 62.75 | 74.33 | 260 | 0 |
| 7 A | 479.26 | 49.65 | 62.40 | 70.92 | 260 | 0 |
| 8 B | 479.88 | 50.05 | 48.80 | 73.59 | 260 | 0 |
| A mean | 483.53 | 49.37 | 60.98 | 73.39 | 260.00 | 0.00 |
| B mean | 482.66 | 49.54 | 56.92 | 74.10 | 260.00 | 0.00 |

All native strict requests matched the baseline IDs and full-logit SHA-256 digests, including all 128 prose and code IDs. All 16 processes reported zero post-release DMA-BUF file-descriptor bytes. The native dense gate and down operators are ineligible for the private W8A8 edge, including in the W4A8 MoE experiment. The paired runs used the compute changes before the cache identity suffix was added. Each process started with an empty cache.

#### Dense W8A8 trace

A separate diagnostic pair explicitly enabled `OXN_W8A8=on` with W4A8 experts, three sessions and the same prompts. Both processes held 161/161 slots, matched IDs and reported zero post-release DMA-BUF bytes. Layer 0 has K=8192 on down projection. A private FP16 edge fits 128 tokens per 2 MiB tile. The 357-token request raised the cumulative private FFN submission count from zero to one in B. The cold 4096-token path recorded zero in both builds. Its 2048-token halves require 40 MiB for the mapped intermediate and output, exceeding the 32 MiB output allocation.

The cold traces summed 520 → 260 logical MoE wave spans. DSP time totaled 1248.1 → 1237.4 ms, host waits 1285.4 → 1166.2 ms and RPC gaps 3.92 → 0.84 ms. Host waits overlap DSP work. These traces do not establish idle gaps at PD transitions large enough to justify concurrent session handoffs.

### Qwen4-35B draft and calibration

The Qwen4 setup above used the same sidecar, six workers and 16 exact packed rerank blocks. A is the preceding candidate. B uses 192 ordered dimensions with BF16 bias and FP32 scale for the first scan, then all 256 dimensions and original FP32 metadata for the leading 128 blocks. The initial rank-128 experiment accepted 16/110 on prose and 12/16 on copy. Keeping 256 rotations at rank 128 recovered copy acceptance but yielded 17/102 on prose. The retained configuration matched 18/94 on prose and 16/16 plus ten copied tokens on context copy.

The table reports the second pass in each process with a GPU-only head and warm weights. Prefill and decode are in tok/s. Draft time is ms per proposal.

| Trial | Prefill | Decode | Draft | Decode minor faults |
|---|---:|---:|---:|---:|
| hard 1 A | 54.401 | 9.898 | 0.987 | 17872 |
| hard 2 B | 52.583 | 9.583 | 0.905 | 0 |
| hard 3 B | 38.395 | 7.936 | 1.068 | 0 |
| hard 4 A | 36.986 | 10.113 | 0.987 | 0 |
| hard 5 B | 53.718 | 9.909 | 0.879 | 0 |
| hard 6 A | 56.402 | 9.971 | 0.959 | 0 |
| hard 7 A | 57.514 | 9.788 | 1.016 | 0 |
| hard 8 B | 55.279 | 10.095 | 0.855 | 0 |
| hard A mean | 51.326 | 9.942 | 0.987 | 4468.000 |
| hard B mean | 49.994 | 9.381 | 0.927 | 0.000 |
| copy 1 A | 74.868 | 24.461 | 0.944 | 0 |
| copy 2 B | 73.523 | 25.795 | 0.810 | 0 |
| copy 3 B | 75.054 | 25.398 | 0.828 | 0 |
| copy 4 A | 75.454 | 24.881 | 0.947 | 0 |
| copy 5 B | 63.349 | 25.776 | 0.804 | 0 |
| copy 6 A | 72.737 | 22.193 | 1.048 | 62 |
| copy 7 A | 73.680 | 25.558 | 0.944 | 0 |
| copy 8 B | 70.066 | 25.746 | 0.823 | 0 |
| copy A mean | 74.185 | 24.273 | 0.971 | 15.500 |
| copy B mean | 70.498 | 25.679 | 0.816 | 0.000 |

Mean proposal time fell on both prompts. Context-copy decode improved by 5.8%. Prose decode fell by 5.6%, with trial 3 B at 7.94 tok/s. All trials are included. The measured proposal times exceed the 0.55 ms goal.

The calibration sweep used the same second-pass timing. The 0% row uses the four B runs above. Each other split has a single sample per prompt. No split default changed.

| CPU columns requested | Prose decode tok/s | Copy decode tok/s | Prose verify head ms |
|---|---:|---:|---:|
| 0% | 9.381 | 25.679 | 23.120 |
| 15% | 10.154 | 24.552 | 23.287 |
| 25% | 9.857 | 25.148 | 21.822 |
| 35% | 10.164 | 25.144 | 20.038 |

All speculative runs matched the baseline emitted IDs and reported zero scalar fallbacks. A separate plain greedy replay on the 16-token counting seed matched 31/31 BLAKE3 hashes over the full FP32 vocabulary, with zero scalar fallbacks. The GPU integer parity sweep included M=12 for all seven codecs. The Hexagon v73 audit checked 246 T0 symbols, found zero HVX instructions and passed all five audit tests.

#### Reverse-order prose repeat

After compilation finished, the same 0% split prose workload ran in BAAB + ABBA order. Prefill and decode are in tok/s. Draft time is in ms per proposal. All eight trials retained 18/94 acceptance, identical emitted IDs and zero scalar fallbacks.

| Trial | Prefill | Decode | Draft | Decode minor faults |
|---|---:|---:|---:|---:|
| hard 1 B | 53.701 | 10.031 | 0.922 | 10332 |
| hard 2 A | 58.026 | 9.849 | 1.026 | 0 |
| hard 3 A | 53.573 | 10.014 | 0.988 | 0 |
| hard 4 B | 57.846 | 10.082 | 0.863 | 0 |
| hard 5 A | 56.213 | 10.136 | 0.963 | 0 |
| hard 6 B | 57.154 | 9.921 | 0.843 | 0 |
| hard 7 B | 59.172 | 10.160 | 0.841 | 0 |
| hard 8 A | 56.385 | 10.020 | 0.965 | 0 |
| hard A mean | 56.050 | 10.005 | 0.985 | 0.000 |
| hard B mean | 56.968 | 10.048 | 0.867 | 2583.000 |

Mean proposal time improved by 12.0% on the repeat. The first run's prose decode slowdown did not recur. The two runs together show no consistent prose decode gain.

Linux workspace validation passed formatting and Clippy with warnings denied. The locked workspace suite recorded 3,021 passes, zero failures and 207 ignored tests. Live Adreno and Hexagon checks ran separately.
