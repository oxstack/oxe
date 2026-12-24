# V011-TRINITY-2 on Snapdragon X Elite and Hexagon v73

Stacked on `51c4c695`. These are engineering trials. No core count, draft or reduction default is promoted.

## Scope and protocol

Each physical service uses `OXN_ATTENDED=1`, MemoryMax 26 GiB, MemorySwapMax 0 and SendSIGKILL disabled. The server receives SIGTERM after the request. Component tests close FastRPC and return before the supervisor receives SIGTERM. Check peak swap for the service and reserved CMA available pages before launch and two seconds after exit. Other processes already used system swap.

The offline locked release server uses `flash-npu-device`, 8192 context, 2048 microbatch, device prefill and mask 1021 unless specified. Requests disable speculation. The logit audit is enabled. Echo and idle reprefill are off. The width sweep used a server built before the standalone reduction command was added. That command has no server caller. Each arm starts a fresh process, tokenizes the first 24,000 characters of `crates/server/src/workspace_sam.rs` and takes the first 4096 IDs. Generate 16 greedy tokens with repeat penalty one. Short decode rates do not measure sustained generation.

| Workers | CPUs for both teams |
|---:|---|
| 4 | 1,2,5,9 |
| 6 | 1,2,5,6,9,10 |
| 8 | 1,2,3,4,5,6,8,9 |
| 10 | 1,2,3,4,5,6,7,8,9,10 |
| 11 | 1–11 |
| 12 | 0–11 |

Qwen4-35B-A3B UD-Q4_K_S uses a 15360 MiB expert limit and waits for prewarm. MiniCPM5-15B-A2.5B uses Q4_K_M. Within a model the widths run in mirrored order so any two form ABBA. The 12-worker arm also changes IRQ-core placement.

## Qwen4

The automatic percentage selects the prefix of sorted experts computed on HMX. The previous 86 to 80 percent transition above eight workers moved experts between CPU and HMX arithmetic even for plain decoding. Hold the overlapping split at 86 percent and the non-overlapping split at 72 percent across widths. An explicit percentage still wins. The planner test checks both staged and zero-copy membership counts.

The W4A8 admission floor required at least 64 duplicate slots per layer from surplus memory after full native residency. A streamed model can have no surplus. Explicit on now allows the existing bounded per-wave cold packer. Auto keeps the coverage floor. Native CPU storage and the strict routed-precision gate remain separate.

## Draft and reduction

The exclusive OXVD02 session already caches by epoch and checksum. A GDP operation can now borrow the free VTCM suffix when its layout fits. Larger GDP states still reclaim the bank. An oversized command list fails before overwriting resident data. This does not enable simultaneous full-arena prefill and drafting.

The local trained DSpark GGUF targets a different architecture. OXVD02 needs a two-layer 512-wide student with a 12,800-token shortlist. The only local file of the packed size was synthetic. No trained acceptance, latency or greedy comparison is reported. Nanbeige4.3-3B weights were unavailable offline.

The standalone `OP_MOE_FULL_LAYER` command reads standard tiled FP16 Y rows and eight ordered offsets and weights per token. It snapshots descriptors in VTCM, skips zero weights and rounds each multiplication before adding. It returns a 2048-wide FP32 row. The device fixture checks all columns, odd and even rows, subnormal input and an all-zero route. This scalar reference still reads the intermediate Y buffer. Eight FP16 rows occupy 32,768 bytes before padding and one FP32 row occupies 8192 bytes. No measured traffic cut follows from this test.

The reduction command does not cover live mixed CPU and HMX waves, column-major Y or cross-session reduction. A partial sum over just the HMX experts would change accumulation order when CPU experts intervene. Keep the existing fused host combine for live requests.

## Strict width trials

Every row reports a fresh process. Compare IDs to the corresponding plain 16-token control from [TRINITY-1](V011-TRINITY-1-X-ELITE.md). Digest prefixes identify the 16 output logit rows recorded by the audit. Rates are tok/s. The service recorded 0 B peak swap and 506,640 available reserved CMA pages before and after each of the 22 runs. All servers exited with status zero on SIGTERM.

| Model | Arm | Cores | Prompt | Decode | Digest | Expert count | IDs |
|---|---:|---:|---:|---:|---|---:|---|
| Qwen4 | 1 | 8 | 266.38 | 20.43 | 953a7cde9f | 11186 | 16/16 |
| Qwen4 | 2 | 12 | 222.47 | 18.20 | 953a7cde9f | 11186 | 16/16 |
| Qwen4 | 3 | 11 | 207.99 | 19.48 | 953a7cde9f | 11186 | 16/16 |
| Qwen4 | 4 | 10 | 254.85 | 19.71 | 953a7cde9f | 11186 | 16/16 |
| Qwen4 | 5 | 6 | 280.32 | 21.71 | 953a7cde9f | 11186 | 16/16 |
| Qwen4 | 6 | 4 | 233.64 | 17.78 | 953a7cde9f | 11186 | 16/16 |
| Qwen4 | 7 | 4 | 249.66 | 15.78 | e59086a8de | 11188 | Failed at 5 |
| Qwen4 | 8 | 6 | 285.90 | 19.61 | 953a7cde9f | 11186 | 16/16 |
| Qwen4 | 9 | 10 | 226.00 | 15.50 | 953a7cde9f | 11186 | 16/16 |
| Qwen4 | 10 | 11 | 217.36 | 15.09 | 953a7cde9f | 11186 | 16/16 |
| Qwen4 | 11 | 12 | 231.43 | 18.02 | 953a7cde9f | 11186 | 16/16 |
| Qwen4 | 12 | 8 | 280.07 | 19.06 | 953a7cde9f | 11186 | 16/16 |
| MiniCPM5 | 1 | 8 | 730.35 | 6.09 | 179d5565a4 | 5022 | Failed at 1 |
| MiniCPM5 | 2 | 12 | 724.39 | 9.16 | 8c2898f449 | 4935 | 16/16 |
| MiniCPM5 | 3 | 11 | 728.54 | 9.26 | 8c2898f449 | 4935 | 16/16 |
| MiniCPM5 | 4 | 6 | 787.48 | 9.30 | bab3017571 | 4938 | 16/16 |
| MiniCPM5 | 5 | 4 | 724.76 | 8.81 | bab3017571 | 4938 | 16/16 |
| MiniCPM5 | 6 | 4 | 709.49 | 8.99 | bab3017571 | 4938 | 16/16 |
| MiniCPM5 | 7 | 6 | 789.07 | 9.15 | bab3017571 | 4938 | 16/16 |
| MiniCPM5 | 8 | 11 | 643.64 | 9.18 | 8c2898f449 | 4935 | 16/16 |
| MiniCPM5 | 9 | 12 | 705.42 | 9.10 | 8c2898f449 | 4935 | 16/16 |
| MiniCPM5 | 10 | 8 | 795.80 | 9.43 | bab3017571 | 4938 | 16/16 |

Qwen4 matched across both runs at 8, 10, 11 and 12 cores. The second four-core run reproduced sequence T from TRINITY-1. Its demand rose from 80,652,828,672 to 80,654,729,216 bytes at the same quota. The harness paused after the failed comparison and resumed with six cores. The percentage change removes a deterministic source of variation but does not explain this repeat failure. Reject the sweep for default selection.

MiniCPM5 arm 1 returned `98332 5948 1219 47 2104 394 1805 5285 734 483 242 37 958 394 1805 5285`. A 512 MiB slab mapping failed during startup and the final DMA reservation differed from arm 2 by 64 MiB. Causation is unresolved. The remaining nine runs matched the prior greedy IDs but form two logit groups. Reject this sweep for default selection too.

An initial explicit Qwen4 fast W4A8 check at eight cores measured 174.05 prompt and 23.46 decode tok/s. Zero duplicate slots were available. The process logged active W4A8, 272 MoE calls and 11,062 expert executions. The aggregate counts do not identify the precision of each individual expert. The service passed the same shutdown, swap and CMA gates.

## Qwen4 fast admission ABBA

Eight workers, same prewarm and memory ceiling as above. A selects native experts. B explicitly enables W4A8. All four processes exited on SIGTERM with status zero, 0 B peak swap and 506,640 reserved pages before and after.

| Arm | Expert mode | Prompt tok/s | Decode tok/s | MoE calls | Experts |
|---|---|---:|---:|---:|---:|
| A1 | Native | 254.26 | 21.23 | 279 | 11186 |
| B1 | W4A8 | 179.05 | 21.94 | 272 | 11062 |
| B2 | W4A8 | 191.28 | 22.45 | 272 | 11062 |
| A2 | Native | 291.52 | 20.74 | 279 | 11186 |

Native averaged 272.89 prompt tok/s and W4A8 averaged 185.17. Reject cold packing as an automatic policy. Explicit on remains available for device experiments. This relaxed comparison does not establish strict parity.

## MiniCPM5 scheduling ABBA

Final release build, eight workers. A uses mask 1021. B uses 3069, adding `PF_DYN_SPLIT`. B submits the first ready resident MoE bank to the host FIFO while the team packs the disjoint second bank. A pending job can still accept the second bank before dequeue. This uses the existing MoE worker queue. The independent GEMM doorbell does not accept MoE descriptors. The test combines dynamic row scheduling and early submission. It does not isolate their individual effects or time actual overlap.

Each cell reports prompt / decode tok/s. All 12 services returned zero on SIGTERM with 0 B peak swap and 506,640 available reserved pages before and after. All reported nonzero dense and expert calls, complete zero-copy expert counts and no first error. Fast and turbo each reported 27 W4A8 MoE layers.

| Mode | A1 | B1 | B2 | A2 | A prompt mean | B prompt mean |
|---|---:|---:|---:|---:|---:|---:|
| strict | 664.41 / 8.16 | 721.49 / 8.21 | 749.03 / 5.38 | 755.72 / 7.48 | 710.07 | 735.26 |
| fast | 903.14 / 49.80 | 791.14 / 51.13 | 902.41 / 51.67 | 879.81 / 51.45 | 891.47 | 846.77 |
| turbo | 905.96 / 51.12 | 870.49 / 49.44 | 903.48 / 52.18 | 898.60 / 52.52 | 902.28 | 886.98 |

All four strict runs matched the prior plain IDs and digest prefix `bab3017571` from the width sweep. Fast and turbo matched within each mode on this prompt. The audit emitted no relaxed digest. Strict decode measured only 5.38–8.21 tok/s here. The 16-token sample includes audit overhead and cannot establish a sustained decode improvement. Keep dynamic scheduling opt-in. The requested prefill targets remain unqualified.

An earlier experiment used a separate mask bit. The static arm measured 766.60 / 9.38. The server rejected mask 5117 at startup. Discard the incomplete block. Both processes used 0 B swap and returned all reserved pages.

## Build and checks

Offline locked release server, Clippy with warnings denied for the changed libraries and device queue test, and formatting checks passed. The targeted suites passed 162 oxn unit tests, 26 model MoE tests, 13 Qwen4 MoE tests and two environment checks. The tree scan found no SDK material or secrets. The external DSP build audited 249 T0 symbols with zero HVX instructions.

Four live v73 tests passed with 0 B peak swap and 506,640 reserved pages before and after. They cover queue resources, Y-column capability, ordered reduction, and two synthetic INT4 draft steps separated by a small GDP operation with a matching payload checksum and advancing KV position. The initial draft test attempted a non-page-aligned mapping and failed before loading. The corrected test rounds only the allocation and retains the exact payload length.
