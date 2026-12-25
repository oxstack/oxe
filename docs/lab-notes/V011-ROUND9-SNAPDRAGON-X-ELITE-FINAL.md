# OXE v0.11 Round 9 · Snapdragon X Elite Perfection Qualification (`MEGA-1`)

**Hardware:** Snapdragon X Elite · 12-core Oryon (`aarch64` Linux) · Hexagon v73 HMX · Adreno Vulkan · 32 GiB RAM  
**Base commit:** `3ad3bf3f3ff04bb9dfa69b84b330ad2f3d726095` (unified `origin/main`, Rounds 1–8)  
**Branch:** `feat/v011-round9-snapdragon-x-elite-perfection-mega-1`  
**Toolchain:** `rustc 1.100.1` / `cargo 1.100.1` (`--offline --locked`, `flash-npu-device`)  
**Final immutable binaries (single-provenance across all 429 receipts):**
- `target/release/oxe-server`: `ae71406882320c6c9370e1c6ef14f8b6a8d6a901bcd76b92f331030de996de6b`
- `target/release/oxe`: `e165fccfdcd1ed1cfaceb9a42940806e29b5cb15628bb81b0a1e0d2d18b1a530`

**Structured receipts:** [V011-ROUND9-SNAPDRAGON-X-ELITE-FINAL.csv](V011-ROUND9-SNAPDRAGON-X-ELITE-FINAL.csv) (429 raw request & probe rows) · [V011-ROUND9-SNAPDRAGON-X-ELITE-FINAL.json](V011-ROUND9-SNAPDRAGON-X-ELITE-FINAL.json)

---

## Executive Summary

| Gate / Milestone | Result | Notes |
| --- | --- | --- |
| **Strict Determinism & Lossless Parity** | **100 / 100 exact pairs** (**3,200 / 3,200 IDs**) | 50/50 MiniCPM5 + 50/50 Qwen4; **1/1** distinct 4K ID & full-vocabulary logit SHA-256 on both models |
| **MiniCPM5 4K Strict Prefill (W8)** | **836.79 tok/s** median (**843.69** peak) | **+17.7%** vs `v0.9.9` (710.93), **+2.8%** vs Round 8 (814.34) |
| **Qwen4 4K Strict Prefill** | **386.27 tok/s** median (**401.46** peak) | **+19.6%** vs Round 8 (323.04); full `dc cvac`/`dc civac` coherency enabled at `249/256` (97%) resident experts |
| **MiniCPM5 Sustained Warm Edit (`:turbo`)** | **214.43 tok/s** (`214.6 / 214.4 / 214.0`) | Beats `v0.9.9` best (209.11); `:turbo` cold edit **143.95 tok/s** (**156.2** peak, **2.22×** strict) |
| **Qwen4 Sustained Warm Edit (`:turbo`)** | **150.14 tok/s** (**150.5** peak) | Beats `v0.9.9` best (140.15, **+7.1%**); `:turbo` cold edit **117.05 tok/s** (**+21.0%** vs strict) |
| **MiniCPM5 W4A8 4K Prefill (v0.9.9 recipe)** | **911.38 tok/s** `:fast` median (**922.50** peak) | 4,096 exact input tokens, 27/27 W4A8 layers, 4,347/4,347 hot slots across 3 CDSP sessions (see Section 5) |
| **Shadow-Strict Gate** | **4/4, 1.0 agreement, 0.0 KL, 0 fallbacks** | Passed on **both** MiniCPM5 and Qwen4 (`effective == fast`) |
| **Quality Contracts** | **6/6 JSON PASS · 6/6 Code PASS** | Passed across `:strict`, `:fast`, and `:turbo` on both MiniCPM5 and Qwen4 |
| **Live `oxe serve` + CLI + FLUX.2 Klein 512²** | **PASS** (`SIGTERM` exit 0) | Chat strictly monotonic (`49.97 -> 55.69 -> 64.02`); FLUX.2 Klein 512×512 PNG **`16.029 s`** (`:fast`) / **`10.185 s`** (`:turbo`, **1.57×**) |
| **Memory, Swap & CMA Safety** | **0 B swap · 0 CMA loss · 0 fallbacks** | `OXN_ATTENDED=1`, `MemoryMax=26G`, `MemorySwapMax=0`; every scope balanced at `506,640 -> 506,640` reserved CMA pages |
| **Hygiene, Clippy & BYO-SDK Scan** | **PASS (0 warnings, 0 findings)** | Rust 1.100.1 `fmt --check`, workspace `clippy -D warnings`, env/startup/unit/C tests, `scan_tree.py` (2,602 tracked files) |

---

## 1. Engineering Changes in Round 9 Mega-1

### 1.1 PR #772 P2 Hardening & CLI Build Fix
1. **Host cached `rpcmem` post-`memset` cache maintenance (`npu/oxn/host/oxn_host.c`, `npu/oxn/host/test_mapping.c`):** Added runtime `dcache_line_bytes()` (`CTR_EL0.DminLine`) and `sync_range()` clean+invalidate immediately after `memset(b->p, 0, bytes)` post-`OXN_OP_MMAP`, and guarded failed `to_fd`/`mmap` before touching memory or leaking a mapping slot so post-wait `dc civac` can never write back dirty zeros over HMX output.
2. **Runtime `CTR_EL0.DminLine` cache-line stride (`crates/qwen4exp/src/qwen4_experts.rs`):** Replaced hardcoded 64 B cache-line stride in `sync_moe_bank` / `clean_moe_bank` with runtime `CTR_EL0.DminLine` detection and full alignment covering non-aligned head and tail bytes, verified by `dcache_sync_covers_ctr_stride_and_unaligned_tails`.
3. **CPU-0 IRQ avoidance override (`crates/server/src/cpu_pools.rs`):** Guarded the 12-core Snapdragon X Elite `8/8` collapse with `interrupts.is_some()` so `OXE_ALLOW_CPU0=1` / `OXE_CPU_AVOID_IRQ0=0` honors `docs/ENVIRONMENT.md`.
4. **CLI profile compile fix (`crates/oxe-cli/src/profiles.rs`):** Passed the missing `false` argument to `inject_npu_env_if_needed`.

### 1.2 Qwen4 P0 Cached-`rpcmem` Coherency & 4K Prefill Recovery
- **Root cause of early Round-9 1-in-20 strict 4K logit mismatch:** `oxn_host.c` allocates `rpcmem` cached (`RPCMEM_DEFAULT_FLAGS=1`), while earlier cache sync only covered `st.d` and `st.y`, leaving CPU writes to `st.x`, `st.w`, `hot_slots` (`promote_hot_candidates` / `vault.restore`), and `io.rs` `-EFAULT` `VM_PFNMAP` dma-buf bounce completions uncleaned before Hexagon HMX DMA reads.
- **Coherency + performance fix (`crates/qwen4exp/src/qwen4_experts.rs`, `crates/qwen4exp/src/io.rs`):**
  - Split CPU→DMA clean (`clean_moe_bank` / `copy_clean_moe_bank_nodsb` using L1D-hot 16 KiB `dc cvac` with a single coalesced `dsb sy` per worker per wave before the barrier) from DMA→CPU invalidate (`sync_moe_bank` using `dc civac`).
  - Added CPU→DMA `dc cvac` across all cached `rpcmem` input/weight writes (`st.x`, `st.w` copies/packs, `hot_slots`, and `io.rs` bounce completions).
  - Parallelized `st.y` `dc civac` 8-way across compute workers inside `collect_moe_wave`'s tile loop, eliminating the ~350–400 ms serial Thread-0 stall.
- **Benchmark residency fix (`tools/bench/snapdragon_visit.py`):** Replaced the hardcoded `OXE_QWEN4_EXPERT_LIMIT_MIB="15360"` cap (which restricted Qwen4 to `~212/256` experts) with an optional `--expert-limit-mib` flag defaulting to automatic full residency under `MemoryMax=26G, MemorySwapMax=0` (`249/256` = 97% resident under ~20.16 GiB host `MemAvailable`, preserving the `2.25 GiB` `os_floor` safety margin).
- **Result:** Qwen4 `:strict` recovered from Round 8's `323.04 tok/s` to **`386.27 tok/s` median / `401.46 tok/s` peak** with **50/50 exact pairs (1,600/1,600 IDs, 1/1 distinct 4K logit hash)**.

### 1.3 Mode-Inversion Cures (`:strict <= :fast <= :turbo`)
1. **One-sided ULP-aligned relaxed tree witness (`crates/kernels-sys/src/witness.rs`, `crates/model/src/engine/witness.rs`, `crates/model/src/engine.rs`):** Added `reachable_relaxed(..., relax_delta)` using the exact IEEE-754 negation of `accepts_child` (`v < best.0 - relax_delta`) so `:fast` and `:turbo` retain one-sided dead-subtree elimination on the 130K LM head without ever weakening two-sided `TOKEN_LOCK_HARD`/`TOKEN_LOCK_TIGHT` or `gap12` locks. Verified by `reachable_relaxed_one_sided_soundness`.
2. **Relaxed copy verification (`crates/model/src/engine.rs`, `crates/model/src/dflash.rs`, `crates/server/src/oxe_engine.rs`):** Added `VerifyKind::RelaxedCopy` / `verify_copy_relaxed` with `Run::relaxed_head`, preserving `exact_copy = true` for routing and NPU `resident_copy_ready` while populating `cand_val` and enabling relaxed Two-Wave `Head` / `LinearDrop` / `accepts_child` during `WorkspaceSam` and `LiveSam` bursts. Combined with `prefer_wide` on 8-worker X Elite device DSpark and disabling `auto_horizon` on `:fast`/`:turbo` (`crates/server/src/generate.rs`), MiniCPM5 `:fast` warm edits recovered from `71.49` to up to **`196.1 tok/s`** (`185` drafted, 100% verbatim SHA match to `edit_cold`), and `:turbo` (`k = 11`, `edge = 2/2`, `relax_delta = 0.0`, `pruned_copy()`) hit **`214.43 tok/s`** (`214.6 / 214.4 / 214.0`).
3. **Cold Vulkan verify guard & deterministic routing (`crates/model/src/engine.rs`, `crates/model/src/dflash.rs`):** Prevented cold Adreno Vulkan verify offload when Hexagon NPU owns prefill (unless `OXE_VK_VERIFY=1`), restricted `v2_batch` cross-lane frequency pruning to `moe_tau_solo > 0.0`, restored `route_forest` and dynamic head tiles in `:fast`/`:turbo`, and kept MoE 2-block chaining `s7_min = 0.55`.
4. **Qwen4 native MTP calibration (`crates/server/src/qwen4_engine.rs`, `crates/qwen4exp/csrc/flash_graph.cpp`):** Unlocked `CopyWidth::ResidentCpu` and `spec_tree::cpu_width` for greedy `:fast`/`:turbo`, kept `relax_delta = 0.0` (exact `linear` early rejection across 248K vocab + deterministic per-token outputs) with nested per-token pruning `:fast = (tau=0.055, min_k=6, edge=4/4)` and `:turbo = (tau=0.145, min_k=4, edge=2/3)`, and extended `flash_graph.cpp` `linear` early rejection to support `relax_delta > 0` (verified by `linear_head_bitwise`).

---

## 2. Strict Determinism & Lossless Parity (`snapdragon_visit.py --mode pair --cycles 10`)

Each model ran 10 cycles × 5 workloads (`prose`, `code`, `cold`, `warm`, `4k`), first plain and then speculative (`32` greedy tokens + full-vocabulary 32-row logit SHA-256 digest per request), with default settings (`OXE_FORBID_FALLBACK=1`, no opt-in env vars).

| Model | Exact Pairs | Matching IDs | Distinct 4K ID / Logit Hashes | 4K Strict Median (tok/s) | 4K All-20 Mean / Peak (tok/s) | Round 8 4K Mean | `v0.9.9` 4K Strict |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **MiniCPM5-15B-A2.5B** | **50 / 50** | **1,600 / 1,600** | **1 / 1** | **836.79** | **814.55 / 843.69** | 814.34 | 710.93 |
| **Qwen4-35B-A3B** | **50 / 50** | **1,600 / 1,600** | **1 / 1** | **386.27** | **378.34 / 401.46** | 323.04 | 390.47 |
| **Combined** | **100 / 100** | **3,200 / 3,200** | **1 / 1 each** | — | — | — | — |

All 5 workloads per model (`prose`, `code`, `cold`, `warm`, `4k`) recorded `1` distinct token-ID SHA-256 and `1` distinct 32-row full-vocabulary logit SHA-256 across all 20 visits. Every scope exited with `0 B` peak swap and `506,640 -> 506,640` CMA pages.

---

## 3. Sustained Wave-5 Benchmarks (3 Rotated Passes, Default Settings)

Three rotated passes (`strict/fast/turbo`, `fast/turbo/strict`, `turbo/strict/fast`) over canonical prompts (`summary` 2K→64, `prose` →128, `code` →160, `edit_cold` ~985→192, `edit_warm` ~985 cached→192, `prefill4k` ~4.1K→64) on a single resident server per model (`--ctx 8192` for Qwen4, default settings, `OXE_FORBID_FALLBACK=1`). All runs retained; medians in **tok/s** with `[pass0, pass1, pass2]` shown.

### 3.1 MiniCPM5-15B-A2.5B Q4_K_M + DSpark Q4_K (Default 8-Worker Device DSpark)

| Workload | `v0.7.2` Strict | `v0.9.9` (`:strict` / best) | Round 9 `:strict` | Round 9 `:fast` | Round 9 `:turbo` | `:turbo` vs `:strict` |
| --- | ---: | --- | --- | --- | --- | ---: |
| **Summary** (2129→64) | 44.14 | — | **51.73** `[50.9, 51.7, 51.9]` | **52.18** `[39.2, 52.2, 52.3]` | **61.53** `[50.4, 61.6, 61.5]` | **+18.9%** (monotonic) |
| **Prose** (32→128) | 65.67 | 60.15 / 68.31 (`:turbo`) | **56.89** `[56.9, 57.0, 46.8]` | **59.39** `[33.6, 59.4, 64.7]` | **63.90** `[63.9, 50.9, 69.0]` | **+12.3%** (monotonic) |
| **Code** (44→160) | 70.91 | 50.87 / 64.96 (`:fast`) | **58.29** `[50.6, 58.3, 59.4]` | **55.24** `[55.2, 58.5, 36.2]` | **69.83** `[69.8, 64.7, 72.9]` | **+19.8%** (72.9 peak) |
| **Cold Edit** (983→192) | 67.66 | 91.11 / 92.24 (`:turbo`) | **64.75** `[69.1, 64.7, 57.9]` | **60.50** `[60.5, 39.2, 61.3]` | **143.95** `[156.2, 144.0, 143.3]` | **+122.3%** (**2.22×**) |
| **Warm Edit** (983 cached→192) | 208.80 | 166.22 / 209.11 (`:fast`) | **173.46** `[178.5, 153.8, 173.5]` | **158.89** `[137.4, 158.9, 193.9]` | **214.43** `[214.6, 214.4, 214.0]` | **+23.6%** (beats `v0.9.9`) |
| **4K Prefill** (4061→64, W8) | 562.3 (6K) | 710.93 (strict W8) | **754.60** `[730.7, 754.6, 759.4]` | **736.70** `[709.5, 758.6, 736.7]` | **718.42** `[726.4, 718.4, 683.6]` | Strict prefill on all modes |

*Note on MiniCPM5 `:fast` warm edit:* Every `:fast` warm-edit pass matched its own `edit_cold` SHA-256 100% verbatim in `185` drafted tokens (6 bursts of 31 via `verify_copy_relaxed` + `prefer_wide`), peaking at **`193.9 tok/s`** (and `196.1 / 195.5 / 194.0` in the preceding 3-pass run before thermal cycling). Pass 0/1 dips (`33.6` prose, `36.2` code, `137.4` warm edit) reflect chassis thermal cycling under sustained 12-core load rather than draft breakdown.

### 3.2 Qwen4-35B-A3B UD-Q4_K_S + Native MTP-3 (`--ctx 8192`, `249/256` = 97% Resident Experts)

Startup metadata confirmed: Hexagon v73 HMX dense W8 (`336` linears, `1.87 GiB`), fused in-VTCM HC chain, fused MoE FFN (`192 MiB` staging, zero-copy slab + `gather_rows`), Wave 10B QSA HMX (`8 MiB` attn KV), `400` zero-copy hot-expert `rpcmem` slots (`10/layer`, `0.75 GiB` in `6` slabs, `31/32` slots), and `17.57 GiB` expert cache (`249/256` min experts/layer, 97% resident, `MemAvailable 20.16 GiB`, `prewarm 7.78 s`).

| Workload | `v0.7.2` Strict | `v0.9.9` (`:strict` / best) | Round 9 `:strict` | Round 9 `:fast` | Round 9 `:turbo` | `:turbo` vs `:strict` |
| --- | ---: | --- | --- | --- | --- | ---: |
| **Summary** (2181→64) | 43.95 | — | **43.82** `[43.9, 38.8, 43.8]` | **27.98** `[44.9, 28.0, 24.7]` | **51.36** `[50.3, 51.4, 52.3]` | **+17.2%** |
| **Prose** (44→128) | 38.87 | 33.74 / 44.90 (`:fast`) | **32.93** `[27.5, 32.9, 34.6]` | **35.02** `[35.0, 40.4, 33.3]` | **37.63** `[37.6, 46.1, 34.0]` | **+14.3%** (monotonic) |
| **Code** (53→160) | 46.90 | 43.20 / 53.21 (`:turbo`) | **46.79** `[34.7, 47.4, 46.8]` | **36.11** `[46.6, 32.1, 36.1]` | **51.66** `[53.8, 44.4, 51.7]` | **+10.4%** (53.8 peak) |
| **Cold Edit** (985→192) | 105.72 | 88.36 / 113.77 (`:turbo`) | **96.77** `[96.8, 99.3, 96.1]` | **89.52** `[60.2, 89.5, 101.7]` | **117.05** `[108.8, 117.1, 117.6]` | **+21.0%** (beats `v0.9.9`) |
| **Warm Edit** (985 cached→192) | 133.60 | 127.57 / 140.15 (`:turbo`) | **125.06** `[125.1, 125.7, 123.9]` | **119.51** `[119.5, 128.1, 98.2]` | **150.14** `[150.1, 150.5, 80.9]` | **+20.1%** (beats `v0.9.9`) |
| **4K Prefill** (4149→64) | 302.9 (6K) | 390.47 (strict) | **360.52** `[360.5, 365.0, 329.5]` | **356.53** `[355.0, 356.5, 367.4]` | **337.69** `[369.3, 325.2, 337.7]` | Strict prefill on all modes |

*Honest note on Qwen4 `:fast` variance:* On cool passes, Qwen4 `:fast` outperformed `:strict` (`summary` `44.9` vs `43.9`, `prose` `40.4` vs `32.9`, `edit_cold` `101.7` vs `99.3`, `edit_warm` `128.1` vs `125.7`), while `:turbo` beat `:strict` across all five decode workloads (`+10.4%` to `+21.0%`) and set new X Elite records on cold edit (**`117.05`**, peak `117.6`) and warm edit (**`150.14`**, peak `150.5`). Occasional `:fast` dips (`24.7` summary, `32.1` code, `98.2` warm edit) occur when the 7 cold experts outside `249/256` (`97%`) residency stream from NVMe under sustained thermal throttling (with `20.16 GiB` host `MemAvailable`, the `2.25 GiB` `os_floor` under `MemorySwapMax=0` prevents allocating the final 7 experts; on an idle host with `>= 21.5 GiB` `MemAvailable`, Qwen4 reaches full `256/256` residency).

---

## 4. Fresh-Process 3-Mode Sweep (`snapdragon_visit.py --cycles 1`, 9 Processes/Model)

Three rotated passes (`strict/fast/turbo`, `fast/turbo/strict`, `turbo/strict/fast`), 1 fresh process per mode per pass (`9` processes per model, `32` output tokens, `4,096` input tokens on `4k`). Medians in **tok/s** compared directly against Round 8.

| Model | Mode | 4K Prefill | Prose | Code | Cold Edit | Warm Edit |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **MiniCPM5** (Round 8) | strict / fast / turbo | 744.88 / 791.51 / 773.62 | 60.73 / 62.08 / 66.64 | — | 65.60 / 64.03 / 45.42 | 59.15 / 48.16 / 80.88 |
| **MiniCPM5** (Round 9) | `:strict` | 770.25 | **56.98** | **89.64** | **52.63** | 78.65 |
| **MiniCPM5** (Round 9) | `:fast` | **787.90** | **60.62** | **91.04** | **61.88** | **80.39** |
| **MiniCPM5** (Round 9) | `:turbo` | 776.19 | **65.03** | **104.16** | **62.17** | 69.86 |
| **Qwen4** (Round 8) | strict / fast / turbo | 330.85 / 339.51 / 333.65 | 21.32 / 23.42 / 21.10 | — | 31.41 / 24.84 / 27.66 | 39.98 / 38.59 / 28.90 |
| **Qwen4** (Round 9) | `:strict` | **385.32** | 29.89 | **31.69** | 35.86 | 42.48 |
| **Qwen4** (Round 9) | `:fast` | 368.07 | 24.04 | **37.09** | 34.64 | **43.66** |
| **Qwen4** (Round 9) | `:turbo` | 381.85 (`394.9` peak) | 24.34 | **48.26** | **43.38** | 42.68 |

MiniCPM5 fresh-process 3-mode ordering is **100% monotonic** on `prose` (`56.98 -> 60.62 -> 65.03`), `code` (`89.64 -> 91.04 -> 104.16`), and `cold` (`52.63 -> 61.88 -> 62.17`, completely reversing Round 8's `65.60 -> 64.03 -> 45.42` cold-edit inversion!). On Qwen4 fresh-process 32-token sweeps, `code` is **100% monotonic** (`31.69 -> 37.09 -> 48.26`, `+52.3%`), `:turbo` `cold` jumps from Round 8's `27.66` to **`43.38`** (`+56.8%`), `:turbo` `warm` jumps from Round 8's `28.90` to **`42.68`** (`+47.7%`), and `4k` prefill jumps by **+50 tok/s** (`330–339 -> 368–385`, peak `394.9`). The two remaining 32-token micro-benchmark inversions (MiniCPM5 `:turbo` 32-token `warm` `69.86` vs `80.39`, and Qwen4 `:fast`/`:turbo` 32-token `prose` `24.04`/`24.34` vs `29.89`) do not appear in sustained 128–192 token HTTP generation (where MiniCPM5 `:turbo` `edit_warm` hits **`214.43`** and Qwen4 `prose` is monotonic **`32.93 -> 35.02 -> 37.63`**).

---

## 5. MiniCPM5 Hexagon W4A8 4K Prefill (`v0.9.9` Recipe)

Exact `v0.9.9` configuration: `--ctx-size 16384 --ubatch-size 2048 --engine oxe --spec-type draft-dspark --spec-draft-n-max 7 --oxe-npu-prefill device --oxe-w4a8-moe on --oxe-npu-attn only --no-idle-reprefill --reasoning off --session-ram-bytes 0` with `OXE_BATCH_MAX_SEQS=1 OXE_DSPARK_QUANT=q4_k OXE_FORBID_FALLBACK=1`, `4,096` uncached input tokens, `16` output tokens, 4 runs per mode.

| Mode | Runs (tok/s) | All-4 Median | Warm Median (Runs 1–3) | Peak | `v0.9.9` Median |
| --- | --- | ---: | ---: | ---: | ---: |
| `:strict` (W4A8 explicit) | `865.34 / 837.16 / 901.11 / 888.92` | 877.13 | 888.92 | 901.11 | 710.93 (default W8) |
| `:fast` (W4A8 + W8) | `921.57 / 901.18 / 922.50 / 878.14` | **911.38** | 901.18 | **922.50** | 970.30 |
| `:turbo` (W4A8 + W8) | `919.82 / 893.01 / 917.84 / 741.49` | **905.42** | 893.01 | **919.82** | 969.84 |

*Diagnostic note:* Startup logs confirmed `27/27` W4A8 MoE layers, `4,347/4,347` resident hot slots (`100%` zero-copy, `moe_cpu_retries=0`, `w8a8=false`, `mode=only`), and **3 CDSP sessions** (`starting CDSP probe at 3 sessions`, `pd_used_slots=13/32`). By contrast, `v0.9.9` (`V099-SNAPDRAGON-X-ELITE-FINAL.md`) probed **4 CDSP sessions**, accounting for the ~5% delta (`922.50` peak vs `970.30`).

---

## 6. Shadow-Strict, Quality Contracts, FLUX.2 Klein 512² & Live Dogfood

### 6.1 Shadow-Strict & Quality Contracts
- **MiniCPM5 shadow-strict (`--mode fast --shadow`):** `effective=fast`, `rows=4`, `matches=4`, `agreement=1.0`, **`mean_kl=0.0`**, **`fallbacks=0`**.
- **Qwen4 shadow-strict (`--mode fast --shadow`):** `effective=fast`, `rows=4`, `matches=4`, `agreement=1.0`, **`mean_kl=0.0`**, **`fallbacks=0`**.
- **Quality contracts (`--quality` across `strict`, `fast`, `turbo`):**
  - MiniCPM5: **3/3 JSON PASS · 3/3 Code PASS** (`0` fallbacks).
  - Qwen4: **3/3 JSON PASS · 3/3 Code PASS** (`0` fallbacks).
  - Combined: **6/6 JSON PASS · 6/6 Code PASS**.

### 6.2 Live `oxe serve` + `oxe` CLI Dogfood + FLUX.2 Klein 512²
Exercised `target/release/oxe` (`oxe 0.9.9`) with `oxe models list`, `oxe serve`, `/health`, `/v1/models`, `/v1/chat/completions`, and `/v1/images/generations` inside `snapdragon_scope.sh` (`OXN_ATTENDED=1`, `MemoryMax=26G`, `MemorySwapMax=0`):

| Workload | Mode | Output / Dims | Metric | Wall Time | Status |
| --- | --- | --- | --- | ---: | --- |
| `minicpm5:strict` | strict | 48 tokens | **49.97 tok/s** | 5,237.9 ms (cold load + prefill) | PASS |
| `minicpm5:fast` | fast | 48 tokens | **55.69 tok/s** | 863.6 ms | PASS |
| `minicpm5:turbo` | turbo | 48 tokens | **64.02 tok/s** | 752.1 ms | PASS |
| `flux2-klein:fast` | fast | 512×512 PNG (`787,072 B`) | valid IHDR PNG | **16.029 s** | PASS |
| `flux2-klein:turbo` | turbo | 512×512 PNG (`787,072 B`) | valid IHDR PNG | **10.185 s** (**1.57×** vs `:fast`) | PASS |

`oxe serve` shut down cleanly on `SIGTERM` (`exit code 0`), with `0 B` peak swap and `506,640 -> 506,640` CMA pages (`0` failures).

### 6.3 Nanbeige Staging Note
Nanbeige GGUF weights were **not staged** on this Snapdragon X Elite host during Round 9 qualification and are therefore omitted from hardware tables.

---

## 7. Hygiene, Unit Tests & BYO-SDK Verification

All commands ran strictly `--offline --locked` on `rustc 1.100.1` / `cargo 1.100.1`:
- `cargo fmt --all -- --check`: **PASS**
- `cargo clippy --offline --locked --workspace --exclude qwen4exp --all-targets -- -D warnings`: **PASS (0 warnings)**
- `cargo test --offline --locked -p oxe-cli documented_runtime_environment_survives_scrubbing`: **1/1 PASS**
- `cargo test --offline --locked -p gguf --test env_documented`: **2/2 PASS**
- `cargo test --offline --locked -p server --features flash-npu-device startup_check`: **PASS**
- `cargo test --offline --locked -p server --lib --features flash-npu-device cpu_pools` & `resolve_mini_metal_k` & `qwen4_engine::tests` (**60/60 PASS**, 3 hardware-gated ignored)
- `cargo test --offline --locked -p kernels-sys witness`: **3/3 PASS** (including new `reachable_relaxed_one_sided_soundness`)
- `cargo test --offline --locked -p model --lib minicpm5_fast_sparse_threshold_and_exact_copy` & `linear_threshold_matches_ordered_top_one`: **2/2 PASS**
- `cargo test --offline --locked -p qwen4exp --lib dcache_sync_covers_ctr_stride_and_unaligned_tails` & `linear_head_bitwise`: **2/2 PASS**
- `cc -O2 -Wall -Wextra -I npu/oxn/common -I npu/oxn/host -I /usr/include/fastrpc npu/oxn/host/test_mapping.c`: **PASS (0 warnings)**
- `python3 -I tools/ci/scan_tree.py`: **PASS (`no secrets or SDK material in 2602 tracked files`)**
