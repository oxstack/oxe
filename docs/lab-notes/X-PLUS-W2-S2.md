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
