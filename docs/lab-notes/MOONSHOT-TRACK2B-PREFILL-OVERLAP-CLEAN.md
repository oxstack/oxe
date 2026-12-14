# Moonshot Track 2B prefill overlap on Snapdragon X Elite

14 December 2026 · X1E80100 · 12 Oryon cores · 32 GiB · Linux · 2 GiB CMA

MiniCPM5 prefill rose 9.32% at 2,129 tokens and 6.94% at 4,061. All output hashes matched. DSpark warm edit and Qwen4 strict decode missed the performance gate.

## Scope

A is [main at 8c73fe0](https://github.com/oxstack/oxe/commit/8c73fe07471430232b26516d05746d6eac690ba5). B adds the prefill subset of [e7dc6e2](https://github.com/oxstack/oxe/commit/e7dc6e24404221d11bce212c46b91fe20789d94a).

- MiniCPM5 submits the first split MoE table as soon as it is packed. A ready second bank can join an unclaimed dispatch under the queue lock. Each bank keeps its FIFO completion. A partially launched wave drains outstanding work before CPU recovery.
- The checked NEON conversions track peak absolute FP32 bits. Split-K output reads finish one destination tile at a time, preserving ascending chunk order for every element. Only the Qwen4 NPU prefill barrier changes generation publication. Its futex handshake keeps sequential consistency.
- DSpark, the scheduler, Qwen4 C++ barriers and assembly prefetch are unchanged. The comparison measures the combined prefill changes. It cannot attribute differences to an individual change.

## Replay

Build each checkout with `cargo build --locked --release -p server --features flash-npu-device` using the repository Oryon target and the open FastRPC include directory. SHA-256 identifiers follow.

| Artifact | SHA-256 |
| --- | --- |
| A server | `b2bb42ed7b14fd765a37166c2d0c614592a8a9587ca0c1e8fc71020c63ba85df` |
| B server | `47c0c6613fa07527e6ded4e3bbb75d96abe0ef69d26cf4d9caa80e74f22a08c0` |
| Installed v73 DSP | `1a9be8ef4fe6251b094d1a91f3e5f01fd73c504fbeac73d9a87660eab6357b49` |

Use the [showcase manifest](V060-X-ELITE-SHOWCASE.json) and [HTTP replay instructions](V060-X-ELITE-SHOWCASE.md). Run each mode in a fresh process per column with the user service stopped, swap disabled and automatic SIGKILL escalation disabled. Wait for health and Qwen4 prewarm completion. Send non-streaming loopback requests at temperature zero with thinking disabled and strict prefill. Use the unsuffixed alias, context 16,384, and the following request order.

| Mode | Model | Microbatch | Requests |
| --- | --- | ---: | --- |
| mini-dspark | MiniCPM5-15B-A2.5B Q4_K_M + DSpark | 4096 | prefill2k, prefill4k, prose, code (Rust LRU), edit_cold, edit_warm |
| mini-plain | Same target, speculation off | 4096 | prose, code, prose1, prose2 |
| qwen-dflash2 | Qwen4-35B-A3B UD-Q4_K_S + DFlash2 BF16 | 2048 | prefill6k, prose |
| qwen-plain | Same target, speculation off | 2048 | prefill6k, prose, prose1, prose2 |

Repeat prose in distinct sessions. Only the warm edit reuses a prompt, with all 983 tokens cached in the cold edit session. The [raw observations](MOONSHOT-TRACK2B-PREFILL-OVERLAP-CLEAN.csv) give zero-based process positions per mode, newly processed and cached token counts, both server rates, output hashes, process memory in KiB and client elapsed time less server prompt and generation time in ms.

Positions 0–3 ran ABBA, 4–7 ran BAAB. Qwen4 strict also ran ABBA at 8–11. Both strict runs immediately following MiniCPM5 prewarmed fewer than 256 experts per layer. A0 loaded 247/256 and measured 240.84 tok/s prefill and 36.00 tok/s prose. B4 loaded 251/256 and measured 273.75 and 38.14 respectively. Temporary fixtures from a failed test run were removed after A0. No expert quota was forced.

The table includes every MiniCPM5 request and all Qwen4 processes reporting 256/256 experts and 40/40 warm layers. Including both partially resident processes gives six observations per build for Qwen4 strict. On that mixed workload prefill went from 318.34 to 319.26 tok/s (+0.29%) and prose from 36.38 to 35.24 tok/s (−3.13%). Residency differs between builds in those two processes, so the full-residency result is the better comparison.

## Measured rates

Prefill rows use whole-prompt tok/s. Other rows use sustained decode tok/s. Changes compare arithmetic means of unrounded server rates, pooling all three plain prose requests per process. Small sample sizes and run-to-run variation limit conclusions about sustained speedups or equivalence.

| Mode | Case | Input / cached / out | n per build | A | B | Change |
|---|---|---|---:|---:|---:|---:|
| mini-dspark | prefill2k | 2129 / 0 / 64 | 4 | 672.90 | 735.62 | +9.32% |
| mini-dspark | prefill4k | 4061 / 0 / 64 | 4 | 654.89 | 700.32 | +6.94% |
| mini-dspark | prose | 32 / 0 / 128 | 4 | 65.46 | 64.92 | -0.83% |
| mini-dspark | code | 44 / 0 / 160 | 4 | 65.46 | 67.65 | +3.34% |
| mini-dspark | edit_cold | 983 / 0 / 192 | 4 | 69.52 | 65.61 | -5.62% |
| mini-dspark | edit_warm | 983 / 983 / 192 | 4 | 194.70 | 189.45 | -2.70% |
| mini-plain | prose | 32 / 0 / 128 | 12 | 61.34 | 62.03 | +1.11% |
| mini-plain | code | 44 / 0 / 160 | 4 | 61.82 | 61.76 | -0.10% |
| qwen-dflash2 | prefill6k | 5548 / 0 / 64 | 5 | 333.84 | 328.36 | -1.64% |
| qwen-dflash2 | prose | 44 / 0 / 128 | 5 | 36.45 | 34.66 | -4.92% |
| qwen-plain | prefill6k | 5548 / 0 / 64 | 4 | 341.33 | 345.72 | +1.28% |
| qwen-plain | prose | 44 / 0 / 128 | 12 | 30.46 | 30.67 | +0.67% |

MiniCPM5 prefill improved in both orders, peaking at 766.74 tok/s on 2,129 tokens. DSpark Rust LRU also improved. Warm edits varied from 161.34 to 216.04 tok/s on A and 155.62 to 211.43 on B. Neither mean reached 200 tok/s. Qwen4 plain improved on both metrics, while full-residency strict prefill and prose were slower. **The zero-regression criterion failed.** Unchanged decode source alone cannot guarantee equal throughput.

## Verification and resource use

All 136 requests matched the manifest's input messages, processed and cached token counts, generated lengths, finish reasons, UTF-8 content SHA-256 and compact sorted JSON assistant-message SHA-256. This checks greedy output parity. It does not measure every logit in ULPs.

Across the comparison rows, maximum observed process VmHWM was 12.20 GiB on A and 12.22 GiB on B for MiniCPM5, and 21.68 and 21.63 GiB for Qwen4. These exclude separately accounted device memory. Every VmSwap sample was zero. Median loopback residuals were 1.06 and 1.12 ms for MiniCPM5 and 1.15 and 1.13 ms for Qwen4. These include client work and do not measure streaming or proxy latency.

All 36 benchmark processes exited with status zero after SIGTERM. The restored user service returned HTTP 200 on port 8090 and its main process accumulated zero CPU ticks over ten idle seconds.

The locked workspace suite passed 1,595 tests with 103 ignored. The model, oxn and qwen4exp library run with NPU prefill enabled passed 677 with 25 ignored, including FIFO failure, partial launch, extreme tile values, Wave 17 emulation and DSpark parity. The tests required a writable model hash cache. Formatting, all-target workspace Clippy with warnings denied and both environment documentation checks passed.

The baseline was current when the branch was created. Main advanced to [371b6a4](https://github.com/oxstack/oxe/commit/371b6a4a8e1e183e568905847b7f3dfea3d9c629) during testing, including a separate decode assembly change. The results above apply to the pinned base.
