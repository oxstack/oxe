# Yoga strict decoding triage, 18 December 2026

Snapdragon X Elite, 12 cores, 32 GiB. The source was 8f76eb438b2f25e3846583c85bf917a7427e8146. The request receipt was `V091-SNAPDRAGON-X-ELITE-FINAL.json` from the local `bench/v091-yoga-final` checkout at 6d09d53ef9e952e95dee2e8b54281a08486249b5.

## FastRPC before replay

At 06:18:23 CET, `MemAvailable` was 23,354,844 kB. The process list included `oxe serve` PID 599093 and no inference child. A read-only comparison of debugfs dma-buf inodes against host process descriptors and mappings accounted for 38 compute attachments totaling 3,315,404,800 bytes.

| Owner | Inodes | Bytes | References per object |
|---|---|---:|---:|
| cdsprpcd PID 1258 | 4, 6 | 266,240 | 3 |
| adsprpcd PID 1341 | 8, 10 | 266,240 | 3 |
| No matching userspace descriptor or mapping | 9978, 9980, 9986–10017 | 3,314,872,320 | 1 |

The 34 residual objects include 23 × 128 MiB. They appear kernel-held. This snapshot cannot identify the retaining kernel call site or prove permanent leakage.

## MiniCPM5 at 16,384 positions on 8f76eb43

Replayed the receipt's plain and DSpark commands sequentially with private weights, fresh caches, the original prose and code lead-in and a cold edit. The 983 edit IDs rendered from the v0.5.18 source matched SHA-256 `a31f6c1f045800ce437325d1d7efa9314813672819d7884eb585ca9d1f71bb3a` using Python JSON defaults. All four processes exited 0. Each pair matched across the full 192 greedy edit IDs.

| Prefill | Decoder | PD slots | Expert window | Cumulative NPU calls / rows | Edit ms (prefill) | IDs at indices 31, 32 | ID SHA-256 prefix |
|---|---|---:|---|---|---:|---|---|
| auto | plain | 18/32 | 1×40 | 228 / 59,679 | 1670.951 | 350, 220 | 3fbc6846cd71 |
| auto | DSpark | 18/32 | 1×40 | 228 / 59,679 | 1529.980 | 350, 220 | 3fbc6846cd71 |
| CPU | plain | — | — | — | 3106.567 | 35, 2789 | 16a8e683a18c |
| CPU | DSpark | — | — | — | 3365.206 | 35, 2789 | 16a8e683a18c |

Both auto runs logged W8, PD0 800.02/3584.00 MiB and `first_error=null`. Plain had depth 0. DSpark logged depth 7, lanes 32, verify_threads 10 and no draft suppression. The explicit companion bypasses automatic draft selection. The server warned that `OXE_NPU_PREFILL=0` is unknown, so the CPU runs also passed `--oxe-npu-prefill none`.

Fresh cold-edit-only controls on the same binary reused only private packed weights. One plain 40-slot run again matched 3fbc6846cd71. One plain and two DSpark runs at 48 slots (19/32 PD slots, 816.02 MiB) all matched 0a62ec373d33 with IDs 35, 4816. Both window sizes logged 114 calls and 56,031 rows for the edit. Plain alone therefore varied across NPU allocations.

The original plain 56-slot and DSpark 64-slot runs both logged NPU readiness, with 20/32 and 21/32 PD slots respectively. Their first difference was 4816 versus 2789 at zero-based index 32. The original 40-slot DSpark runs matched the new 40-slot plain output exactly. Evidence points to allocation-dependent NPU prefill variation. The exact 56/64 pair was not recovered live. Neither whole-process CPU fallback nor a regression in #314 or #325 is established.

## Qwen4 PR #330 on Yoga

Used the four original `qwen_abort.replay` bodies and session headers in sequence on loopback. Both processes ran at 16,384 positions with two checkpoints, strict greedy decoding, private copies of weights and R4 sidecars, and MemorySwapMax=0. Rust 1.100.1 release builds came from oscar-mini with flash and flash-npu-device. The patched binary SHA-256 was `b9dffcc6f9f594e02d42b296389fa8ff426a7e4d021b7d3a1d4be7154575256f` on both hosts.

The fresh plain control on 8f76eb43 used 331 W8 dense linears and 209/256 expert slots per layer. The patched MTP server on d7fcbbeff8b535a17bfe64b7de9fff20dea4f267 logged `enabled built-in blk.40 head (depth=5, h_dim=8192, draft_vocab=16384)`, 336 W8 dense linears and 198/256 expert slots. Both used four CDSP sessions with 32 MiB slabs. The original run had 256/256 expert slots. This replay tests correctness at reduced residency. The superseded abort probe was never launched.

**Pass.** All 672 output IDs matched both fresh and archived plain decoding. Prose matched 128/128, code 160/160, cold edit 192/192 and warm edit 192/192. The patched warm request reused 985/985 input IDs, evaluated zero new prompt IDs and reported 7.969 ms prompt time and 2209.15 ms prediction time. Both servers exited 0 after SIGTERM. The patched log ended with `qwen4-npu: released Hexagon FastRPC CDSP sessions`.

After cleanup at 06:32:52 CET the same 38 attached inodes totaled 3,315,404,800 bytes and MemAvailable was 23,754,696 kB. See [the verification receipt](V091-YOGA-P0-TRIAGE.json) for hashes, timings and log excerpts.
