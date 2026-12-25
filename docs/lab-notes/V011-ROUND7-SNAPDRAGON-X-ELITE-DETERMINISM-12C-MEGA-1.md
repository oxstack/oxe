# Round 7 Snapdragon X Elite qualification

**Experimental build, gates still open.** [Measured code and runner](https://github.com/oxstack/oxe/tree/4a345529baf8ff258ce5d86e3bb345b41b11fc04) integrate main `2ba3960c` with Year 4 `8dd373b1`. The Linux aarch64 host had 12 Oryon cores, 32 GiB and Hexagon v73. The tests used the installed device runtime without changing the DSP. [Request receipts](V011-ROUND7-SNAPDRAGON-X-ELITE-DETERMINISM-12C-MEGA-1.csv) include failed comparisons.

## Strict pairs

Each full visit ran 20 cycles of prose, code, cold edit, warm edit and 4,096 tokens. Each cycle ran plain first, then speculative strict with the same prefill schedule. The gate compares all 32 token IDs and the digest of 32 full logit rows. All 100 speculative requests per model drafted tokens. All full visits used 11 prefill and eight decode and verify workers. The two-cycle pilots precede the full visits. The sync runs enable `OXE_QWEN4_SYNC_BANKS=1`.

| Model | Visit | Exact pairs | Matched IDs | 4K ID hashes | 4K logit hashes |
| --- | --- | --- | --- | --- | --- |
| MiniCPM5 | full | 100/100 | 3200/3200 | 1 | 1 |
| MiniCPM5 | baseline2 | 10/10 | 320/320 | 1 | 1 |
| MiniCPM5 | single | 20/20 | 640/640 | 1 | 1 |
| Qwen4 | full | 98/100 | 3200/3200 | 1 | 1 |
| Qwen4 | baseline | 10/10 | 320/320 | 1 | 1 |
| Qwen4 | sync | 10/10 | 320/320 | 1 | 1 |
| Qwen4 | syncfull | 100/100 | 3200/3200 | 1 | 1 |
| Qwen4 | single | 80/80 | 2560/2560 | — | — |
| Qwen4 | indirect | 78/80 | 2560/2560 | — | — |
| Qwen4 | onebank | 78/80 | 2560/2560 | — | — |

MiniCPM5 used Q4_K_M with DSpark depth seven. Qwen4 used UD-Q4_K_S with native MTP depth three. In the default Qwen4 run, zero-based cycle 16 changed the plain cold-edit logit digest from `0bc0b66e96` to `c2ea796e0e`. The warm continuation changed from `fd6819e32f` to `e2f2599ac4`. The speculative rows retained the earlier hashes. All IDs matched. The mismatch survived the aliasing fix and fixed HMX shares. The local FastRPC header identifies flag 1 as cached. Host cache maintenance alone cannot establish what the DSP observed.

### Focused diagnostics

The [focused runner](https://github.com/oxstack/oxe/tree/9c410ae7267de4ec01430710ac21d498007c579f) used the same server binary. Each variant changed one switch from the default full visit for 20 cycles. Qwen4 used `--focus edits` with prose and code before each cold and warm edit. MiniCPM5 used `--focus long` for 4K only. The direct activation and multiwave settings below apply to Qwen4.

* `single` disables dual microbatching with `OXE_DUAL_MICROBATCH=0`. The Qwen4 cold and warm witnesses changed to `5b73b05a10` and `4e791a2e72`. This is a different arithmetic schedule.
* `indirect` sets `OXE_DIRECT_NPU_ACT=0`. Qwen4 still failed the two edit witnesses in zero-based cycle 7.
* `onebank` sets `OXE_MOE_MULTIWAVE=0`. The cold and warm logit checks failed in zero-based cycle 15.

The clean sync run retained the usual cold and warm digests across all 40 generations per case. With one failing cycle in the default sample and none in the sync sample, the evidence is insufficient to attribute the issue to stale cache lines or enable the diagnostic by default.

## Cold-process ABBA

Run [the visit driver](../../tools/bench/snapdragon_visit.py) through [the scope wrapper](../../tools/bench/snapdragon_scope.sh) with an offline locked release server built with `flash-npu-device`. Use 8,192 context, 2,048 microbatch, strict device prefill, `OXE_FORBID_FALLBACK=1`, stable MoE, 75 percent dense override, 64 RPC spins and the default dual schedule. The team order was 4,8,1,5,9,2,6,10,3,7,11. Each visit started a fresh process. Only the warm edit reused prompt KV. Rates are arithmetic means in tokens/s. The first rate is whole-prompt prefill. The other five are decode over 32 tokens each.

Visits 1–4 compare 11/8 with 11/11 in ABBA order. Visits 5–8 compare 8/8 with 11/8 in ABBA order. All eight use strict mode.

| Model | Prefill/decode | Visits | 4K prefill | Prose | Code | Cold | Warm | After 4K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniCPM5 | 11/8 | 4 | 745.68 | 56.94 | 78.57 | 60.56 | 84.38 | 59.57 |
| MiniCPM5 | 11/11 | 2 | 724.26 | 58.68 | 80.17 | 67.27 | 65.44 | 63.03 |
| MiniCPM5 | 8/8 | 2 | 779.62 | 61.82 | 85.93 | 69.25 | 62.79 | 59.47 |
| Qwen4 | 11/8 | 4 | 265.48 | 18.68 | 21.13 | 28.57 | 32.23 | 28.83 |
| Qwen4 | 11/11 | 2 | 273.04 | 18.79 | 20.43 | 23.55 | 24.25 | 13.34 |
| Qwen4 | 8/8 | 2 | 324.15 | 19.47 | 20.94 | 27.60 | 37.30 | 28.64 |

Visits 9–12 compare strict with fast and 13–16 compare fast with turbo, both in ABBA order at 11/8. The fast row pools all four visits. Fast and turbo use approximate decode. All 16 visits per model retained the same 4K ID hash within each mode. Qwen4 hashes differ between modes.

| Model | Mode | Visits | 4K prefill | Prose | Code | Cold | Warm | After 4K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniCPM5 | strict | 2 | 752.84 | 47.69 | 71.64 | 64.34 | 75.31 | 49.51 |
| MiniCPM5 | fast | 4 | 741.35 | 53.07 | 89.57 | 65.90 | 94.96 | 65.52 |
| MiniCPM5 | turbo | 2 | 717.82 | 63.42 | 104.78 | 74.97 | 93.01 | 50.95 |
| Qwen4 | strict | 2 | 273.57 | 21.72 | 14.85 | 23.80 | 34.91 | 23.82 |
| Qwen4 | fast | 4 | 271.75 | 21.22 | 20.01 | 29.07 | 36.65 | 26.56 |
| Qwen4 | turbo | 2 | 273.59 | 24.69 | 25.64 | 29.60 | 36.37 | 33.49 |

Neither model supports a general monotonicity claim. Both models had the fastest average strict prefill at 8/8. Keep the existing team selection. Qwen4 fast prose trailed strict. MiniCPM5 turbo trailed fast on warm edits and after 4K.

### Follow-up at 8/8

The `eight` receipts repeat visits 9–16 at 8/8 with Qwen4 cache maintenance enabled. This changes two variables relative to the Qwen4 11/8 comparison. MiniCPM5 does not use the Qwen4 cache switch.

| Model | Mode | Visits | 4K prefill | Prose | Code | Cold | Warm | After 4K |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| MiniCPM5 | strict | 2 | 766.70 | 55.51 | 70.10 | 51.88 | 81.97 | 50.39 |
| MiniCPM5 | fast | 4 | 799.03 | 56.40 | 93.30 | 69.99 | 101.68 | 64.76 |
| MiniCPM5 | turbo | 2 | 794.65 | 57.31 | 100.36 | 58.49 | 89.36 | 91.25 |
| Qwen4 | strict | 2 | 335.65 | 16.85 | 26.86 | 32.43 | 37.33 | 30.23 |
| Qwen4 | fast | 4 | 324.17 | 20.48 | 21.64 | 25.08 | 30.84 | 25.22 |
| Qwen4 | turbo | 2 | 311.02 | 24.44 | 36.89 | 27.89 | 28.34 | 31.94 |

Prose improved across modes on both models. Edit throughput still inverted. Qwen4 turbo 4K IDs differed between its two visits (`5d9f3004` and `64dc5d3c`). All strict 4K IDs remained stable within the dual schedule. MiniCPM5 visit 14 reported reduced hot slab allocation. The visit is included.

## Quality, shadow and resources

The six fresh quality visits passed all six schema-constrained JSON and six Python AST checks in the requested modes. The schema constrains types and array length. Arithmetic, order and explanation checks are separate. The short fair-scheduler fast shadow probe matched four Qwen4 rows at zero KL. MiniCPM5 matched two IDs with mean KL 0.005292 and tripped the monitor, explicitly reverting to strict. This probe failed the no-fallback gate. The per-row KL limit is 0.01.

Every recorded visit had zero peak scope swap and 506,640 reserved CMA pages before and after, with no failed allocations. The scopes used 26 GiB and zero swap allowance. No device retry was reported. Excluded setup attempts encountered a missing runtime search path, a text metrics endpoint and a temporary-storage quota. The runner reads JSON status and the final cache directory was on disk.

## CPU calibration

Cold `oxe tune` selected six decode cores for both models, 11 prefill for MiniCPM5 and eight for Qwen4, verify width 16 and Q4_K Forge off. The header, length and mtime fingerprint selects scheduling profiles only. The lossy overlay probe uses a provisional relative L2 error ceiling of 0.5 plus a speed check. These runs did not qualify a FITQ2 overlay.

The ARM64 Fq3p5 shape test passed. The hot 2048 by 2048 projection example pinned to CPU 4 reported the following ratios of native time to Fq3p5 time. Fq3p5 was slower throughout.

| Baseline | M1 | M4 | M8 | M16 |
|---|---|---|---|---|
| Q4_K | 0.421 | 0.458 | 0.587 | 0.772 |
| Q6_K | 0.667 | 0.533 | 0.589 | 0.686 |

## Verification

Rust 1.100.1 passed workspace formatting, all-target Clippy with warnings denied, two environment tests and 25 startup checks. The focused tests passed for tuning (3), fair scheduling, shadow and ephemeral generation (33), barriers (7) and HMX membership (1). Cargo builds and tests used offline locked dependencies. The tree scan found no SDK material. The default Qwen4 logit discrepancy, mode inversions, MiniCPM5 shadow trip and Qwen4 turbo hash variation block promotion.
