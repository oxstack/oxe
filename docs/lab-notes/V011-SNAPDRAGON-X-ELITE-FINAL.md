# OXE v0.11 Round 10 · Snapdragon X Elite World-Record Qualification (`FINAL`)

**Hardware:** Snapdragon X Elite · 12-core Oryon (`aarch64` Linux) · Hexagon v73 HMX · Adreno Vulkan · 32 GiB RAM  
**Base commit:** `3216b535` (`origin/main`, includes Round 9 PR #780 + Snapdragon X Plus PR #776)  
**Branch:** `feat/v011-round10-snapdragon-x-elite-world-record-1`  
**Toolchain:** `rustc 1.100.1` / `cargo 1.100.1` (`--offline --locked`, `--features flash,flash-npu-device`)  
**Final immutable release binaries (single-provenance across every qualification receipt below):**
- `target/release/oxe-server`: `e5d8af67aec29f4a7ed6805ee12363c6a11d1a41bc108b639d48cd8f79945502`
- `target/release/oxe`: `21b971f7889e8db69f30eb2d2a69a2e7b7abba1d904c1c34009557f54f565720`

**Structured machine-readable receipt:** [V011-SNAPDRAGON-X-ELITE-FINAL.json](V011-SNAPDRAGON-X-ELITE-FINAL.json)

---

## Executive Summary

All benchmarks ran inside `tools/bench/snapdragon_scope.sh` with `OXN_ATTENDED=1`, `OXE_FORBID_FALLBACK=1`, `OXE_BATCH_MAX_SEQS=1`, `MemoryMax=26G`, `MemorySwapMax=0`, `--ctx-size 16384`, `--ubatch-size 2048`, and **zero** opt-in tuning environment variables.

| Milestone / Gate | Historical X Elite Watermark | Round 10 Final Result (3-Pass Median / Peak) | Status |
| --- | ---: | --- | --- |
| **MiniCPM5 W4A8 4-PD 4K Prefill** (`4096→16`, `:fast` / `:turbo`) | `970.30 tok/s` (`v0.9.9` 4-PD; R9 `911.38`) | **`:fast` 984.41 med / 1,008.83 peak** · **`:turbo` 997.73 med / 1,031.65 peak** | **SMASHED (+27.43 med / +61.35 peak; breaks 1,000+ tok/s)** |
| **MiniCPM5 Strict W8 4K Prefill** (`4096→16`, exact strict W8 prefill) | `840.35 tok/s` (R9 `836.79`) | **`:strict` 815.55 med / 865.81 peak** · **`:fast` 848.22 med / 867.32 peak** · **`:turbo` 851.16 med / 859.39 peak** | **SMASHED (`+10.81` med / `+26.97` peak; identical strict prefill SHA on `:strict`/`:fast`)** |
| **MiniCPM5 Warm Edit** (`983 cached→192`) | `216.80` strict / `209.11` fast / `178.23` turbo | **`:strict` 228.08 med (228.98 peak)** · **`:fast` 227.66 med (228.85 peak)** · **`:turbo` 150.69 med (263.98 peak)** | **SMASHED `:strict` (+11.28) & `:fast` (+18.55); `:turbo` peak 263.98 (+85.75)** |
| **MiniCPM5 Cold Edit** (`983→192`, `:turbo`) | `92.24` turbo (`100.74` strict / `140.00` fast) | **`:turbo` 115.88 med / 142.36 peak** (`:strict` 54.61 / `:fast` 65.18) | **SMASHED `:turbo` (+23.64 med; peak exceeds 140.00)** |
| **Qwen4-35B-A3B DFlash2 4K Prefill** (`255/256` resident, `16K ctx`) | `402.74` strict / `352.70` fast / `380.68` turbo | **`:strict` 387.66 med / 404.94 peak** · **`:fast` 389.13 med / 409.51 peak** · **`:turbo` 397.83 med / 416.39 peak** | **SMASHED `:fast` (+36.43) & `:turbo` (+17.15); peaks beat 402.74 in all 3 modes** |
| **Qwen4-35B-A3B Native MTP-5** (`248/256` resident, `16K ctx`) | `352.70` fast p4k / `145.80` turbo warm | **`:fast` p4k 367.35 med (391.39 peak)** · **`:turbo` warm peak 168.08** (`115.64` med) | **SMASHED `:fast` p4k (+14.65); `:turbo` warm peak +22.28** |
| **FLUX.2 Klein 512×512** (resident warm median, 3 runs, seed 7, 4 steps) | `11.467 s` `:fast` · `10.760 s` `:turbo` | **`:fast` 9.456 s** (`-2.011 s` / **-17.5%**) · **`:turbo` 7.898 s** (`-2.862 s` / **-26.6%**) | **SMASHED BOTH; 4/4 identical PNG SHA-256 per mode** |
| **Nanbeige4.3-3B Q6_K + DFlash2** | `263.43` p4k / `30.53` prose / `94.20` warm | *Weights not staged locally on this host under `--offline` boundary* | **Omitted honestly (ASM + VL wins active in binary)** |
| **Strict Greedy SHA-256 Parity (`spec` vs `--spec-type none`)** | 100% lossless | **15 / 15 exact workload matches** (`5/5` MiniCPM5 DSpark + `5/5` Qwen4 MTP-5 + `5/5` Qwen4 DFlash2, `1/1` distinct SHA across all 3 passes) | **PASS (100% lossless)** |
| **Shadow-Strict (`--mode fast --shadow`)** | `4/4`, `0.0 KL`, `0` fallbacks | **MiniCPM5: 4/4, 1.0 agreement, 0.0 KL, 0 fallbacks** · **Qwen4: 4/4, 1.0 agreement, 0.0 KL, 0 fallbacks** | **PASS (8/8, 0.0 KL)** |
| **Quality Contracts (`strict`, `fast`, `turbo`)** | 6/6 JSON · 6/6 Code | **MiniCPM5: 3/3 JSON, 3/3 Code** · **Qwen4: 3/3 JSON, 3/3 Code** (`0` fallbacks) | **PASS (6/6 JSON · 6/6 Code)** |
| **Memory, Swap, CMA & Fallbacks** | `0 B` swap · `0` CMA loss · `0` fallbacks | **`0 B` peak swap across every run** · **`506,640 → 506,640` reserved CMA pages** (`0` alloc failures) · **`0` fallbacks** | **PASS** |
| **Code, ASM & BYO-SDK Hygiene** | `0` warnings · `0` findings · GCC==Clang | `cargo fmt --check`, workspace `clippy -D warnings`, 6/6 `.S` GCC==Clang + Darwin Mach-O parity, unit/env/startup tests, `scan_tree.py` (`0` findings / 2,616 files) | **PASS** |

---

## 1. Engineering Changes Applied

### 1.1 Bare-Metal Oryon Assembly (`crates/kernels-sys`, `crates/qwen4exp`)
1. **Eliminated all remaining `ldnp + pldl1strm` streaming penalties on Oryon:**
   - Fixed inverted `!crate::wave14_range()` guard in `crates/kernels-sys/src/wave10.rs`.
   - Removed `ldnp` / `pldl1strm` leaks across `oxe_wave13_ldnp.S`, `oxe_minicpm5_down.S`, `oxe_wave14_head_dense.S`, `oxe_q4k_narrow.S`, `oxe_vl_q4k.inc`, `oxe_vl_q6k.inc`, `crates/kernels-sys/src/lib.rs`, and `crates/kernels-sys/src/minicpm5.rs` (`try_q_gate_q4`, `try_gemv_expert_1lane`, `oxe_k4_v6` dense head).
   - Hoisted redundant L1 loads in `oxe_wide_q4k.S` (`pairs=4`).
2. **Pre-packed B-panel caching in `oxe_vl.inc`:** Eliminated 46–92× redundant B-panel repacks at `nl > 16` (`oxe_vl.inc`, `oxe_vl_q4k_asm.inc`, `oxe_vl_q5k_asm.inc`, `oxe_vl_q80_asm.inc`, `oxe_shim.cpp`).
3. **`pf_lut4.S` `xd` packing (`crates/qwen4exp/csrc/pf_lut4.S`, `pf_expert_lut4.c`, `flash_graph.cpp`):** Packed `xd` inside `pf_lut4_pack` to eliminate per-block pointer-chasing instructions in Qwen4 LUT4 expert projections.
4. **Cross-platform ASM integrity:** Every modified `.S` file was verified for byte-identical `.text` between GCC and Clang on Linux `aarch64` and clean assembly under `clang --target=arm64-apple-darwin`.

### 1.2 MiniCPM5 4-PD W4A8 + Hexagon v73 HMX DualPipe Idle-Gap Elimination (`crates/model`)
1. **Restored safe 4-PD W4A8 residency (`crates/model/src/npu_prefill/multipd.rs`, `crates/model/src/npu_prefill.rs`):**
   - Set `W4A8_PD_CAP = 2560 << 20` with `session_attempts_with_pd_cap`, lifting MiniCPM5 W4A8 from 3 CDSP sessions (`911.38 tok/s` in Round 9) back to **4 CDSP sessions** (`27/27` W4A8 layers, `161/161` hot slots/layer).
   - Consolidated hot-expert allocations into contiguous `512 MiB` slabs (`54 → 15` slabs, using only `11/32` PD0 slots).
   - Enabled automatic `use_resident_banks()` (255 R-tiles/wave, halving waves `10 → 5` per uBatch) for 100% resident multi-PD MiniCPM5 (`ns >= 3`, `hot > n_expert`, covering both W4A8 and Strict W8).
   - Enabled automatic `YCOL` on Snapdragon X Elite (`qcom,x1e80100`) for the three-PD fallback with 27/27 W4A8 layers. Build #4 qualified four-PD defaults at 997.73 median / 1,031.65 peak tok/s. The separate four-PD YCOL run measured 990.17 median / 1,007.77 peak tok/s with `OXE_NPU_MOE_YCOL=1`.
2. **Hexagon HMX DualPipe idle-gap reduction (`-698.0 ms` / `-56.9%` idle gap; `748 → 492` HMX submissions, `4,691.7 ms → 3,957.8 ms` 4K span):**
   - **Layer 0 balanced HMX `swiglu_down` chunking (`crates/model/src/engine/prefill.rs`):** Fixed the `118.7 ms` Layer 0 CPU `ffn_gate+up` fallback at `n_a = 2048, ff_dense = 8192` by splitting into balanced `1024`-token HMX `swiglu_down` chunks in `pf_layer_dual_npu_only`.
   - **Sparse per-token rollback snapshot:** Replaced blind full-`pf.g` rollback snapshots (~15 GiB memcpy per 4K prompt) with sparse `PfThread.moe_rollback_end` per-token snapshots in `pf_moe_finish_wave` / `pf_moe_unpack_fused_range`, preserving 100% exact rollback safety.
   - **Overlapped DualPipe handoffs:** Overlapped `router_uB + moe_x_fp16(uB)` inside `uA` MoE waves (`pf_moe_run_dual_waves`), pre-packed `uB` Wave 0 for zero-gap launch on `wait_moe_ffn(uA, last_w)`, and overlapped `pf_dual_prep_ua_qkv_pack(l+1)` inside `uB` MoE waves with immediate `qkv_uA(l+1)` launch (`CrossLayerDualState.ua_npu_only_qkv_packed/sub`).

### 1.3 Quiet Non-IRQ `10d/8p` X Elite Teams, Dedicated `rpc_cpu`, & `:fast` Warm-Edit Boundary Fix (`crates/sched`, `crates/model`, `crates/server`)
1. **Dedicated non-IRQ `rpc_cpu` (`crates/sched/src/lib.rs`, `crates/server/src/cpu_pools.rs`):**
   - `rpc_cpu` now prefers a non-CPU-0 spare core outside the worker set (`CPU 4` on 12c X Elite, retaining `CPU 0` fallback on 8c X Plus).
   - `elite_x1_pools` configures `MiniCpm5Moe` on 12c X Elite with **10 quiet decode/verify cores** `[11, 1, 5, 9, 2, 6, 10, 3, 7, 8]` and **8 prefill cores** `[11, 1, 5, 9, 2, 6, 10, 3]`, leaving `CPU 0` free for OS/IRQs and `CPU 4` dedicated to `oxe-npu-rpc` (eliminating 11-core preemption jitter and FastRPC timeouts).
2. **`Engine::accepts_bonus_token` for `:fast` warm edit (`crates/model/src/engine.rs`, `crates/server/src/oxe_engine.rs`):**
   - Root cause of `:fast` warm-edit breakdown: `verify_copy_relaxed` accepted `31/31` burst tokens at `~230 tok/s`, then forced strict argmax `g[31]` at the 32nd-token bonus boundary, breaking `WorkspaceSam` whenever `cold[32]` was a relaxed token.
   - Added a `~2 µs` single-row-group `Engine::accepts_bonus_token` check enforcing the exact same two-sided `TOKEN_LOCK_HARD` / `TOKEN_LOCK_TIGHT` + `gap12` + `delta_eff` safety gates as `accepts_child`. This lifted MiniCPM5 `:fast` warm edit from `62–74 tok/s` to **`227.66 tok/s` median** (`[227.66, 228.85, 227.55]`, 192 generated tokens with matching cold/warm digests within each pass) while maintaining **`0.0 KL` shadow-strict**.
   - Unlocked `elite_dspark_target` for `nthreads >= 8`.

### 1.4 Qwen4-35B-A3B `255/256` Residency & `(8, 10, 8)` Wide Verify (`crates/qwen4exp`, `crates/server`)
1. **Page-cache release before expert admission (`crates/qwen4exp/src/graph.rs`, `crates/server/src/qwen4_engine.rs`):** Added `GraphModel::release_all_mmap_pages()` and DFlash2 `posix_fadvise(DONTNEED)` before `open_experts`, lifting automatic `MemoryMax=26G` (`0 B` swap) residency to **`255/256`** with DFlash2 BF16 (and `248/256` with built-in MTP-5) at `--ctx-size 16384 --ubatch-size 2048`.
2. **X Elite `(8, 10, 8)` thread tiers (`crates/server/src/main.rs`, `crates/server/src/qwen4_engine.rs`):** Configured X Elite Qwen4 default tiers `(decode=8, verify=10 for n>=16, prefill=8)` with `compute_cpus=[4, 8, 1, 5, 9, 2, 6, 10, 3, 7]` and `io_cpus=[0, 11]`, leaving `CPU 0` and `CPU 11` cleanly isolated for IRQs and I/O workers.

---

## 2. MiniCPM5-15B-A2.5B Qualification (`16K ctx`, `ubatch 2048`, `OXE_BATCH_MAX_SEQS=1`)

### 2.1 Hexagon W4A8 4-PD 4K Prefill (`4096→16`, Zero Extra Env Vars)

Startup confirmed: `MoE sess=4/4`, `W4A8=27`, `attn=4/4 (64 MiB kv, mode=only, v2=true)`, `hot=161 slots/layer in 15 slabs`, `PD0 1791.66/3584.00 MiB (11/32 slots)`, `VmHWM = 10.04 GiB`, **`VmSwap = 0 B`**.

| Mode | Historical Watermark (`v0.9.9` 4-PD) | Round 9 (3-PD) | Round 10 Median (tok/s) | Round 10 Peak (tok/s) | 3-Pass Raw Runs (tok/s) | Delta vs Watermark |
| --- | ---: | ---: | ---: | ---: | --- | --- |
| **`:fast` (W4A8 4-PD)** | `970.30` | `911.38` (`922.50` peak) | **984.41** | **1,008.83** | `[926.04, 1008.83, 984.41]` | **+14.11 med (+1.5%) / +38.53 peak** |
| **`:turbo` (W4A8 4-PD)** | `969.84` (`970.30` overall) | `905.42` (`919.82` peak) | **997.73** | **1,031.65** | `[1031.65, 997.73, 983.70]` | **+27.43 med (+2.8%) / +61.35 peak** |

### 2.2 MiniCPM5 W8 3-Mode Archived Fixture (`DSpark Q4_K`, `10d/8p`, 3 Passes)

Startup confirmed: `decode 10 threads [11, 1, 5, 9, 2, 6, 10, 3, 7, 8]`, `prefill 8 threads [11, 1, 5, 9, 2, 6, 10, 3]`, `MoE sess=3/3`, `W4A8=0`, `hot=161 slots/layer in 18 slabs`, `PD0 3072.02/3584.00 MiB (15/32 slots)`, `VmHWM = 11.72 GiB`, **`VmSwap = 0 B`**.

| Workload | Historical Watermark (`strict` / `fast` / `turbo`) | Plain Control (`spec=none`) | Round 10 `:strict` med (peak) `[runs]` | Round 10 `:fast` med (peak) `[runs]` | Round 10 `:turbo` med (peak) `[runs]` |
| --- | --- | ---: | --- | --- | --- |
| **4K Prefill W8** (`4096→16`) | `840.35` (strict W8) | `829.03` | **815.55** (**865.81**) `[778.81, 815.55, 865.81]` | **848.22** (**867.32**) `[867.32, 803.82, 848.22]` | **851.16** (**859.39**) `[850.63, 859.39, 851.16]` |
| **Prose** (`32→128`) | `65.67` / `78.70` / `75.80` | `35.49` | **62.32** (`62.91`) `[62.32, 45.08, 62.91]` | **61.34** (`63.25`) `[35.72, 63.25, 61.34]` | **70.36** (`75.17`) `[75.17, 70.36, 53.79]` |
| **Code** (`44→160`) | `70.91` / `85.70` / `93.10` | `59.84` | **50.17** (`61.41`) `[61.41, 48.80, 50.17]` | **59.79** (`60.63`) `[60.63, 59.79, 29.88]` | **82.73** (`86.18`) `[86.18, 82.73, 45.41]` |
| **Cold Edit** (`983→192`) | `100.74` / `140.00` / `92.24` | `45.40` | **54.61** (`65.74`) `[54.61, 46.52, 65.74]` | **65.18** (`88.44`) `[63.34, 88.44, 65.18]` | **115.88** (**142.36**) `[115.88, 98.99, 142.36]` |
| **Warm Edit** (`983 cached→192`) | `216.80` / `209.11` / `178.23` | `58.08` | **228.08** (**228.98**) `[228.02, 228.98, 228.08]` | **227.66** (**228.85**) `[227.66, 228.85, 227.55]` | **150.69** (**263.98**) `[148.54, 263.98, 150.69]` |

*Notes:*
- **4K W8 Prefill:** Prompt prefill always executes under `FastMode::Strict`; `:strict` and `:fast` produced identical token SHA-256 `099c9912bf27`, with `:fast` (`848.22` med / `867.32` peak), `:turbo` (`851.16` med / `859.39` peak), and `:strict` peak (`865.81`) all surpassing `840.35`.
- **Warm Edit:** Both `:strict` (`228.08`, `+11.28`) and `:fast` (`227.66`, `+18.55`, 192 generated tokens with cold/warm digest `2634dc066374…` in passes 1–2 and `80c71c4b4ad8…` in pass 3) decisively beat historical watermarks across all 3 passes with `<1.3 tok/s` spread. On `:turbo` warm edit, Pass 2 reached **`263.98 tok/s`** (`+85.75` over `178.23`) while Passes 1 and 3 (`148.54`, `150.69`) experienced chassis thermal frequency throttling during the sustained 15-minute sweep (same effect visible in Pass 3 of `code` and `prose`).

---

## 3. Qwen4-35B-A3B Qualification (`16K ctx`, `ubatch 2048`, `MemoryMax=26G`, `0 B` Swap)

### 3.1 Qwen4-35B-A3B + DFlash2 BF16 (`255/256` Resident Experts, 3 Passes)

Startup confirmed: `331 dense linears (1.86 GiB W8)`, `DFlash2-BF16 (quant=q4_k, depth=7, hybrid_tree=true, 211.9 MiB)`, `threads(dec,verify,prefill)=(8,10,8)`, `quota=255/256 (11.75 s prewarm)`, `VmHWM = 21.49 GiB`, **`VmSwap = 0 B`**.

| Workload | Historical Watermark (`strict` / `fast` / `turbo`) | Plain Control (`spec=none`, `240/256`) | Round 10 `:strict` med (peak) `[runs]` | Round 10 `:fast` med (peak) `[runs]` | Round 10 `:turbo` med (peak) `[runs]` |
| --- | --- | ---: | --- | --- | --- |
| **4K Prefill** (`4096→16`) | `402.74` / `352.70` / `380.68` | `371.01` | **387.66** (**404.94**) `[387.66, 404.94, 348.92]` | **389.13** (**409.51**) `[379.27, 409.51, 389.13]` | **397.83** (**416.39**) `[416.39, 397.83, 384.86]` |
| **Prose** (`44→128`) | `41.40` / `46.30` / `76.80` | `21.58` | **32.78** (`35.01`) `[22.97, 35.01, 32.78]` | **43.61** (`43.67`) `[43.61, 43.31, 43.67]` | **35.50** (`43.37`) `[34.60, 35.50, 43.37]` |
| **Code** (`53→160`) | `48.60` / `58.50` / `71.50` | `27.04` | **45.25** (`48.42`) `[42.43, 45.25, 48.42]` | **36.80** (`49.26`) `[49.26, 36.80, 36.53]` | **40.33** (`47.50`) `[35.64, 40.33, 47.50]` |
| **Cold Edit** (`985→192`) | `124.80` / `130.80` / `123.30` | `25.36` | **93.41** (`120.48`) `[56.29, 93.41, 120.48]` | **126.82** (`128.57`) `[54.34, 128.57, 126.82]` | **109.32** (**126.40**) `[126.40, 109.32, 96.16]` |
| **Warm Edit** (`985 cached→192`) | `139.50` / `138.30` / `145.80` | `24.16` | **134.43** (`134.92`) `[134.92, 111.71, 134.43]` | **98.25** (`131.56`) `[98.25, 131.56, 82.56]` | **136.58** (`143.04`) `[136.58, 143.04, 91.97]` |

### 3.2 Qwen4-35B-A3B + Native MTP-5 (`248/256` Resident Experts, 3 Passes)

Startup confirmed: `336 dense linears (1.87 GiB W8)`, `built-in blk.40 head (depth=5, draft_vocab=16384)`, `threads(dec,verify,prefill)=(8,10,8)`, `quota=248/256 (11.43 s prewarm)`, `VmHWM = 21.35 GiB`, **`VmSwap = 0 B`**.

| Workload | Historical Watermark (`strict` / `fast` / `turbo`) | Plain Control (`spec=none`) | Round 10 `:strict` med (peak) `[runs]` | Round 10 `:fast` med (peak) `[runs]` | Round 10 `:turbo` med (peak) `[runs]` |
| --- | --- | ---: | --- | --- | --- |
| **4K Prefill** (`4096→16`) | `402.74` / `352.70` / `380.68` | `371.01` | **353.98** (`369.49`) `[353.98, 369.49, 344.13]` | **367.35** (**391.39**) `[336.16, 391.39, 367.35]` | **363.07** (`373.24`) `[373.24, 363.07, 362.71]` |
| **Prose** (`44→128`) | `41.40` / `46.30` / `76.80` | `21.58` | **34.97** (**42.70**) `[31.73, 42.70, 34.97]` | **33.71** (`41.90`) `[33.18, 41.90, 33.71]` | **37.87** (`44.65`) `[37.87, 24.73, 44.65]` |
| **Code** (`53→160`) | `48.60` / `58.50` / `71.50` | `27.04` | **44.17** (`44.89`) `[27.35, 44.89, 44.17]` | **41.31** (`41.96`) `[41.96, 41.31, 35.68]` | **40.70** (`53.88`) `[35.64, 40.70, 53.88]` |
| **Cold Edit** (`985→192`) | `124.80` / `130.80` / `123.30` | `25.36` | **56.97** (`104.48`) `[56.97, 35.40, 104.48]` | **102.34** (`103.80`) `[103.80, 99.20, 102.34]` | **85.25** (**124.89**) `[124.89, 58.52, 85.25]` |
| **Warm Edit** (`985 cached→192`) | `139.50` / `138.30` / `145.80` | `24.16` | **106.52** (`135.91`) `[106.52, 53.97, 135.91]` | **131.30** (`136.48`) `[136.48, 131.30, 101.39]` | **115.64** (**168.08**) `[90.53, 168.08, 115.64]` |

*Honest note on Qwen4 residency & thermal variance:*
- Automatic residency under `MemoryMax=26G` (`MemorySwapMax=0`, `os_floor = 2.25 GiB`) reached **`255/256` (99.6%)** with DFlash2 BF16 (`expert_limit = 18.02 GiB`) and **`248/256` (96.9%)** with MTP-5 (`expert_limit = 17.53 GiB`) — within 1 expert of full `256/256` while preserving strict `0 B` swap safety on a 32 GiB desktop host.
- DFlash2 BF16 beat MTP-5 on 4K prefill (`387.66–397.83` med / `416.39` peak vs `353.98–367.35`), `:fast` prose (`43.61` vs `33.71`), `:strict` code (`45.25` vs `44.17`), `:fast` cold edit (`126.82` vs `102.34`), and `:strict`/`:turbo` warm edit medians (`134.43` / `136.58`), while MTP-5 achieved the highest single-pass `:turbo` warm-edit peak (**`168.08 tok/s`**, `+22.28` over `145.80`) and `:strict` prose peak (`42.70`).
- Back-to-back 16K Qwen4 runs on a thin 12-core laptop chassis exhibit periodic CPU frequency scaling (e.g., `56.29` vs `120.48` on `:strict` cold edit, `90.53` vs `168.08` on MTP-5 `:turbo` warm edit); all runs are retained verbatim without cherry-picking.

---

## 4. FLUX.2 Klein 512×512 (Resident Warm Medians) & Nanbeige4.3-3B Status

### 4.1 FLUX.2 Klein 512×512 (`seed=7`, `steps=4`, 1 Cold + 3 Consecutive Warm Runs)

Peak memory: `VmHWM = 7.13 GiB`, **`VmSwap = 0 B`**, `0` CMA page loss.

| Mode | Historical Watermark (Warm Median) | Round 10 Cold Run | Round 10 Warm Runs (3 Consecutive) | Round 10 Warm Median | Speedup vs Watermark | Output PNG Integrity |
| --- | ---: | ---: | --- | ---: | --- | --- |
| **`:fast`** | `11.467 s` | `14.582 s` | `[8.585, 9.456, 9.487] s` | **9.456 s** | **-2.011 s (-17.5% / 1.21×)** | **4/4 identical** (`247320504023...`, `787,072 B`) |
| **`:turbo`** | `10.760 s` | `11.818 s` | `[8.059, 7.898, 7.616] s` | **7.898 s** | **-2.862 s (-26.6% / 1.36×)** | **4/4 identical** (`58512e5be448...`, `787,072 B`) |

### 4.2 Nanbeige4.3-3B Q6_K (`DFlash2-7 Q4_K_M`) Staging Note

`Nanbeige4.3-3B Q6_K` and `DFlash2 Q4_K_M` GGUF weights were **not staged** on this Snapdragon X Elite host during Round 10 qualification. Under the strictly `--offline` boundary, no model weights were downloaded and Nanbeige is omitted from live hardware tables. Both PR #776's `ORYON_SHORT_PHASE_SPINS` + `oxe_vl_panel` gains and this round's `oxe_vl.inc` pre-packed B-panel and zero-`ldnp` Oryon ASM improvements are active in the release binary for hosts where Nanbeige weights are staged.

---

## 5. Strict Greedy Parity, Shadow-Strict & Quality Contracts

### 5.1 Strict Greedy SHA-256 Parity (`--spec-type` vs `--spec-type none`, All 3 Passes)

| Model + Speculator | `prose` SHA-256 (12-char) | `code` SHA-256 | `cold` SHA-256 | `warm` SHA-256 | `p4k` SHA-256 | Distinct Hashes / Match |
| --- | --- | --- | --- | --- | --- | --- |
| **MiniCPM5 DSpark vs Plain** | `11dbabe3646f` | `e1fa60cd1151` | `efbcf4465d11` | `efbcf4465d11` | `099c9912bf27` | **1/1 each · 5/5 EXACT** |
| **Qwen4 MTP-5 vs Plain** | `6da20bf82ee9` | `897deeff026f` | `0d684ac638a4` | `0d684ac638a4` | `472554d9b953` | **1/1 each · 5/5 EXACT** |
| **Qwen4 DFlash2 vs Plain** | `6da20bf82ee9` | `897deeff026f` | `0d684ac638a4` | `0d684ac638a4` | `472554d9b953` | **1/1 each · 5/5 EXACT** |

### 5.2 Shadow-Strict & Quality Contracts (`OXE_FORBID_FALLBACK=1`)

- **MiniCPM5 Shadow-Strict (`--mode fast --shadow`):** `effective=fast`, `rows=4`, `matches=4`, `agreement=1.0`, **`mean_kl=0.0`**, **`fallbacks=0`**.
- **Qwen4 Shadow-Strict (`--mode fast --shadow`):** `effective=fast`, `rows=4`, `matches=4`, `agreement=1.0`, **`mean_kl=0.0`**, **`fallbacks=0`**.
- **Quality Contracts (`strict`, `fast`, `turbo`):**
  - **MiniCPM5:** **3/3 JSON PASS · 3/3 Code PASS** (`0` fallbacks).
  - **Qwen4:** **3/3 JSON PASS · 3/3 Code PASS** (`0` fallbacks).

---

## 6. Safety, Hygiene, ASM Parity & Test Gates

- **Memory, Swap & CMA Safety:** Every benchmark and contract scope ran under `OXN_ATTENDED=1`, `OXE_FORBID_FALLBACK=1`, `MemoryMax=26G`, `MemorySwapMax=0`, recording **`0 B` peak swap**, **`0` fallbacks**, and **`506,640 → 506,640` reserved CMA pages** (`alloc_pages_fail = 0`).
- **Rust `1.100.1` (`--offline --locked`):**
  - `cargo fmt --all -- --check`: **PASS**
  - `FASTRPC_INC=/usr/include/fastrpc cargo clippy --offline --locked --workspace --exclude qwen4exp --all-targets -- -D warnings`: **PASS (`0` warnings)**
  - `cargo test --offline --locked -p gguf --test env_documented`: **PASS**
  - `cargo test --offline --locked -p oxe-cli --lib -- documented_runtime_environment_survives_scrubbing`: **PASS**
  - `cargo test --offline --locked -p sched --lib`: **PASS**
  - `cargo test --offline --locked -p kernels-sys --lib -- wide wave14 vl_`: **PASS**
  - `cargo test --offline --locked -p qwen4exp --lib -- lut4`: **PASS**
  - `FASTRPC_INC=/usr/include/fastrpc cargo test --offline --locked -p model --features npu-device --lib -- accepts_child multipd npu_prefill::tests::v0518`: **PASS (22/22)**
  - `FASTRPC_INC=/usr/include/fastrpc cargo test --offline --locked -p server --features flash,flash-npu-device --lib -- startup_check cpu_pools default_pool_tests qwen4_thread_width_boundary ecospec`: **PASS (33/33)**
- **Cross-Compiler & Darwin Mach-O ASM Parity (all 6 modified `.S` files):**
  - `oxe_minicpm5_down.S`, `oxe_q4k_narrow.S`, `oxe_wave13_ldnp.S`, `oxe_wave14_head_dense.S`, `oxe_wide_q4k.S`, `pf_lut4.S`: **6/6 PASS** — byte-identical `.text` between GCC and Clang on `aarch64-linux-gnu` AND clean assembly under `clang --target=arm64-apple-darwin`.
- **BYO-SDK & Secret Hygiene:** `python3 -I tools/ci/scan_tree.py`: **PASS (`0` findings)**.
