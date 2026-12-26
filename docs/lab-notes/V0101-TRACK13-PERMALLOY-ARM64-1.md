# V0101-TRACK13-PERMALLOY-ARM64-1

Snapdragon X Elite · 12 cores · 32 GiB · Linux aarch64

Baseline [v0.10.0](https://github.com/oxstack/oxe/commit/df598fa65444445d2244efc4281ad797e248cfd4), CPU execution, identical release profile for both builds. Only the segmented snapshot reader changed. This is a cold-restore result. The runs did not meet all release criteria. Build with `cargo build --locked --release -p server --features flash --bin oxe-server`. The service was empty at admission. A separate loopback server, model cache and state directory were used for the experiments.

## Cold conversation restore

Each cold measurement starts a new Qwen4-35B-A3B UD-Q4_K_S server with MTP depth 5. Use a 20,480-token context for the first two sizes and 69,632 for the last. The long-context run sets `OXE_QWEN4_NVME_KV=off` because automatic KV paging disables segmented state above 65,536 tokens. An initial paged run was stopped and excluded before collecting restore timings. A strict prefill repeated the 4,096-token fixture four or sixteen times with checkpoints at 4,096-token intervals. For the 4,096-token replay the manifest was limited to its original first 16 blocks and first snapshot. Both executables read the same baseline payloads. The harness requested file-local `POSIX_FADV_DONTNEED` for the KV and snapshot files before `POST /state-cache/preload`. No global cache flush was used. The clock is the server's reported preload time, excluding process startup and subsequent generation. Expert prewarming was off and the expert budget was capped at 4 GiB for these restores. Preload runs before the request selects a mode.

Four observations per build at each size, in ABBA order twice. The table reports medians.

| Restored tokens | Baseline ms | Candidate ms | Time saved |
|---:|---:|---:|---:|
| 4,096 | 89.005 | 78.677 | 11.60% |
| 16,384 | 179.376 | 150.499 | 16.10% |
| 65,536 | 535.508 | 398.982 | 25.49% |

Separate continuation checks started from fresh copies of the 4,096-token checkpoint. Each appended three tokens with ID 198 and generated eight greedy tokens. All six runs reused exactly 4,096 positions. Both builds returned identical IDs and text within each mode. These are single observations of the preceding cold preload.

| Continuation mode | Baseline ms | Candidate ms |
|---|---:|---:|
| strict | 86.434 | 75.888 |
| fast | 85.513 | 79.143 |
| turbo | 81.448 | 77.856 |

A second strict continuation pair used the same suffix after all 65,536 positions were restored. The eight output token IDs and text matched.

Each 256-token block carries 2,949,120 bytes of KV. The eight-reader path reuses buffers within a restore, then frees them before loading the recurrent and draft snapshot. Eight parallel reads use 22.5 MiB of payload buffers on this layout. The prior four readers held 11.25 MiB. Eight require a full window, known memory headroom and at most 4 MiB per file. Larger blocks or unknown headroom keep the existing four-reader or streaming paths. The four-reader variant with reusable buffers lost time in the warm 16K block test (34.634 to 35.262 ms), so four readers still use the original single buffered read. The 128 MiB limit, block order, cancellation checks, file identity, length, checksum, invalidation and taint rules remain in force.

### Isolated block reads

Twelve observations per build and cache condition in ABBA order over three passes, medians in ms. The harness used the two revisions' block readers, checksum and on-disk headers with deterministic synthetic payloads of the measured Qwen4 size, copied into a preallocated destination. It checked every restored byte. Cold runs requested file-local eviction. Warm runs repeated the reads. This test excludes model and recurrent state restore.

| Tokens represented | Blocks | Cold baseline | Cold candidate | Warm baseline | Warm candidate |
|---:|---:|---:|---:|---:|---:|
| 16,384 | 64 | 68.177 | 35.7405 | 35.2545 | 25.2605 |
| 65,536 | 256 | 274.4325 | 146.514 | 140.4685 | 105.840 |

The warm 65,536-token candidate had two slow observations of 407.533 and 408.728 ms in the first pass. The baseline maximum was 145.532 ms. All observations are included. A lower median does not establish a latency bound.

## CPU measurements

User-space cycle sampling at 499 Hz covered one 192-token greedy explanation after an eight-token warmup. The single-lane Q4_K gate/up kernel accounted for 6.21% of Qwen4 samples and 17.07% of MiniCPM5 samples. Qwen4 also spent 27.62% in two Q8_0 C++ specializations. Profile runs were separate from the throughput tests.

### Rejected ARM64 experiments

Two assembly experiments kept the FP32 operation order. One shared all eight Q8_K input stripes across the Q4_K gate and up projections in `oxe_w10_gu4`. The other folded the residual bit into the low 2-bit plane before the signed dot in `fg_mtp_screen4`. The trial kernels assembled for Linux ELF and macOS Mach-O. The screen also linked as a Mach-O library. Neither kernel is in this change.

Each pair ran in the same process with the original symbol renamed. The order alternated ABBA, with four warmup samples discarded. For gate/up, 31 samples per build each covered 128 calls at K = 2,048 on one pinned core. The hot case used one weight pair and the rotating case cycled through 64. Packed outputs and the final scratch tile matched byte for byte across 512 inputs per shape and working set. For the screen, 21 samples per build covered 130, 24 or 3 calls respectively with 32 blocks per row and one prepared query. All score bytes matched. Each timing column reports one independent pair of medians in microseconds.

| Kernel | Rows | Threads | Baseline → trial, pass 1 | Baseline → trial, pass 2 |
|---|---:|---:|---:|---:|
| Gate/up, hot | 256 | 1 | 18.305 → 18.001 | 18.294 → 17.997 |
| Gate/up, rotating | 256 | 1 | 20.086 → 19.745 | 19.497 → 19.210 |
| Gate/up, hot | 512 | 1 | 36.879 → 36.301 | 36.620 → 36.027 |
| Gate/up, rotating | 512 | 1 | 39.257 → 38.754 | 37.984 → 37.381 |
| Draft screen | 2,048 | 1 | 95.535 → 89.594 | 95.494 → 89.651 |
| Draft screen | 2,048 | 12 | 8.059 → 7.565 | 8.063 → 7.570 |
| Draft screen | 16,384 | 1 | 765.648 → 716.841 | 766.456 → 717.810 |
| Draft screen | 16,384 | 12 | 64.106 → 60.000 | 66.908 → 63.184 |
| Draft screen | 248,320 | 12 | 2,023.498 → 1,837.560 | 1,797.857 → 1,750.357 |

With the two experiments enabled together, Qwen4 strict warm edit fell from 143.467 to 100.811 tokens/s. MiniCPM5 turbo warm edit fell from 101.771 to 19.626 tokens/s. The workload uses adaptive speculation. Proposal counts and some relaxed-mode outputs changed. These single runs cannot isolate the cause of the drops. They fail the requirement for an unambiguous end-to-end win, so both experiments were removed.

## End-to-end checks

The throughput runs had disk state disabled. Both servers requested 12 threads for decode and batch, 512-token prefill batches, two checkpoints and no session parking or idle reprefill. Qwen4 used built-in MTP at depth 5 with `OXE_QWEN4_MTP_2BIT_SCREEN=1` and `OXE_QWEN4_MTP_2BIT_K=32` on both sides. Qwen4 selected 11 compute cores and one I/O core. The baseline admitted 18,198 MiB of expert budget. The candidate used that ceiling to reproduce the same quota of 251 out of 256 experts per layer. MiniCPM5-15B-A2.5B Q4_K_M used DSpark at depth 7 with a 16,384-row draft head and a 16,384-token context. `OXE_THP_COLLAPSE=off` applied to both builds.

Use the `code`, `edit` and `prefill2k` templates from [the prompt fixture](V070-APPLE-M4-PRO-VS-LLAMACPP.json) with [the source fixture](https://github.com/oxstack/oxe/blob/9f21bee107148e20073600edcb79b4213a4accff/crates/server/src/workspace_sam.rs). Take 3,200 characters for edits and 14,256 or 14,638 for prefill on Qwen4 or MiniCPM5 respectively. Render one user message with thinking disabled and return token IDs. Use nonstreaming `/completion` at temperature 0 and repeat penalty 1. Within one process run strict, fast, turbo in order with distinct session hints. Each mode runs code (53 or 44 input, 128 output), edit (985 or 983 input, 128 output), the identical warm edit, then 4,096 uncached input tokens and 16 output tokens. Only the warm request enables prompt caching and shares its edit session. The table gives whole-prompt prefill and server decode in tokens/s.

| Model | Mode | 4K prefill | Code decode | Edit decode | Warm edit decode |
|---|---|---:|---:|---:|---:|
| Qwen4 | strict | 285.793 → 293.454 | 28.161 → 20.978 | 94.684 → 30.941 | 143.467 → 104.861 |
| Qwen4 | fast | 197.567 → 284.122 | 45.310 → 43.857 | 93.974 → 90.874 | 142.510 → 139.205 |
| Qwen4 | turbo | 283.010 → 196.614 | 44.659 → 55.690 | 98.040 → 102.048 | 152.208 → 128.305 |
| MiniCPM5 | strict | 366.502 → 371.585 | 65.131 → 65.473 | 79.122 → 72.770 | 225.181 → 216.886 |
| MiniCPM5 | fast | 370.126 → 360.388 | 48.399 → 67.113 | 18.647 → 120.126 | 72.871 → 74.778 |
| MiniCPM5 | turbo | 369.251 → 290.774 | 81.105 → 55.470 | 112.824 → 64.883 | 101.771 → 31.956 |

One run per cell, baseline → restore-only candidate. These observations are noisy. The changed disk reader is inactive throughout this table. Several rates are lower and the runs do not demonstrate zero regression. Prompt token hashes and reuse counts matched for every pair. Warm edits reused all 985 or 983 input positions respectively.

All 800 strict output IDs and the corresponding text matched across the two builds and against a separate baseline server running plain greedy decoding with speculation disabled. Five of the 16 relaxed pairs differed in output. These were Qwen4 turbo code, MiniCPM5 fast edit and MiniCPM5 turbo code, edit and warm edit. Aggregate draft acceptances divided by proposals also varied.

| Model | Strict | Fast | Turbo |
|---|---:|---:|---:|
| Qwen4 | 300/343 → 306/362 | 324/371 → 332/384 | 313/371 → 345/410 |
| MiniCPM5 | 287/480 → 290/484 | 244/489 → 290/518 | 281/514 → 282/497 |

All measured servers exited cleanly with `MemorySwapMax=0`, a 25 GiB memory ceiling, 0 B peak scope swap and 0 B process swap just before shutdown. The host already had swap in use. System swap use rose by 132,708 KiB and 105,296 KiB over the two Qwen4 throughput runs. Host-wide zero swap was not achieved. Across all 32 measured cold-restore and continuation runs, `CmaFree` was 2,026,560 KiB at both entry and exit. The two MiniCPM5 throughput runs and Qwen4 baseline also held that value. The Qwen4 candidate throughput run started at 1,521,260 KiB and ended at 2,026,560 KiB. The measured CPU runs logged no fallback. NPU prefill was off. This does not qualify FastRPC or a DSP allocation cycle.

## Scope of the result

The legacy prefix store streams its payload through an incremental checksum. Its small token header takes an extra conversion pass. That code is separate from the segmented slot path measured here, and this change leaves it alone.

The 2-bit screen operates only on draft rows. The existing MTP head loader in `mtp_head.rs` handles block 48. The tested model builds its block 40 draft table in `mtp_graph.rs`. The static table uses the first token IDs plus special IDs. The optional conversation tail in `flash_mtp.inc` is bounded to 32 groups of eight rows. The 4K Qwen4 input had 736 unique IDs. The 209 IDs at or above 16,384 occupied 206 groups before any special-ID filtering. The tail cannot guarantee coverage of this input. The two VTCM draft adapters consume fixed vocabulary maps. The DSpark shortlist lives in `dflash.rs` and the DFlash2 hot vocabulary is in `qwen4_engine.rs`. These projection and history paths are outside the file scope of this experiment. A top-32 exact rescore of selected rows cannot guarantee retention of the full head winner. The verifier continues to use the full output head. No verification, sampling or default mode changes are proposed.
