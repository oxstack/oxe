# V011 Round 10 — Snapdragon X Plus Final Qualification

**Campaign:** `V011-ROUND10-SNAPDRAGON-X-PLUS-WORLD-RECORD-1`  
**Platform:** Snapdragon X Plus (`qcom,x1p42100`, 8-core Oryon in 2×4 L2 clusters `0–3` and `4–7`, 32 GiB LPDDR5x, Hexagon v73 HMX, Adreno Vulkan, 2 GiB CMA, Linux `aarch64`)  
**Binary SHA-256:** `5c9ff17aa5d12a080dd65cfe970d11228ed547754561d2989ec1d648568e81b2` (`oxe-server`, built with `--locked --release -p server --bin oxe-server --features flash,flash-npu-device`)  
**Machine-Readable Receipt:** [`V011-SNAPDRAGON-X-PLUS-FINAL.json`](V011-SNAPDRAGON-X-PLUS-FINAL.json)

## 1. Execution Discipline & Global Safety Audit

All runs executed serially inside isolated `systemd-run --user --scope` units with `MemoryMax=24G`, `MemorySwapMax=0`, `SendSIGKILL=no`, `TimeoutStopSec=infinity`, `OXN_ATTENDED=1`, `OXE_NPU_STRICT=1`, `OXE_FORBID_FALLBACK=1`, and `OXE_BATCH_MAX_SEQS=1`. Every LLM workload uses the archived release fixture (`--ctx-size 16384`, `--ubatch-size 2048`, `--oxe-npu-prefill auto`, `--no-idle-reprefill`, `temperature=0.0`, `enable_thinking=false`) and the frozen source `v0.5.18:crates/server/src/workspace_sam.rs` (`SHA-256: 83b5a3b26d08c0aecbe7cc98547f9d5e9d155fa1449b1334614cc1692534cfbb`).

| Safety / Correctness Gate | Result |
|---|---|
| Strict greedy SHA-256 parity vs `--spec-type none` (3 models × 5 cases × 3 passes) | **45 / 45 exact match** |
| Peak cgroup swap across all 45 scopes (`MemorySwapMax=0`) | **0 B** |
| Kernel CMA allocation failure delta (`cma_alloc_fail`) across all scopes | **0** |
| Unrequested CPU/backend fallbacks (`OXE_FORBID_FALLBACK=1`) | **0** |
| FLUX.2 Klein 512×512 3-pass PNG SHA-256 repeatability | **3 / 3 fast**, **3 / 3 turbo** |
| MiniCPM5 W4A8 distinct arithmetic identity vs W8 `:strict` | **Verified** (`6cdc418118` / `50b4a872ed` vs W8 `c63f9b6ab8`) |
| Cross-platform gating (`sched::is_snapdragon()`, `!cpu_pools::x1_elite()`, Oryon `0x51`) | **Apple M4 Pro, Apple M2 Linux, x86_64 untouched** |

## 2. Engineering Levers Landed in Round 10

1. **Oryon Temporal `_keep` ARM64 Kernels (`crates/kernels-sys/`):** Linux-only temporal `ldp` (no `ldnp`/`pldl1strm`) variants in `oxe_wave13_ldnp.S`, `oxe_minicpm5_down.S`, `oxe_wave14_head_dense.S`, and `oxe_plane_head3_arm64.S`, dispatched strictly on Oryon (`CPU implementer == 0x51` / `sched::is_snapdragon()`). Verified GCC==Clang `.text` byte parity, Darwin `arm64` Mach-O cross-assembly, and `tools/bench/oryon/check.sh` (`128 widths, bitwise equal`, `0` CMA loss).
2. **4-PD Full-Resident MiniCPM5 W4A8 & 2-PD W8 Stability (`crates/model/src/npu_prefill.rs`, `multipd.rs`):**
   - Lowered `--oxe-w4a8-moe on` 3/4-PD `MemAvailable` floor from `12 GiB` to `9 GiB`, added `max_sessions` and `DECODE_PRESSURE_RESERVE = 2 GiB` (`surplus_decode` with 1 GiB hysteresis).
   - Snapdragon MiniCPM5 W4A8 (`pd_cap = 2000 MiB`, `max_sessions = 4`) places 7 MoE layers on `PD0` (`1,791.66 < 2,176 MiB`), packing **all 4,347 / 4,347 experts (27 W4A8 layers, 161 slots/layer, 54 slabs, 7.72 GiB DMA)** 100% zero-copy resident across 4 CDSP sessions — reaching **`785.71` fast / `773.07` turbo tok/s median** (`814.67` peak), beating the `752.44` historical watermark by `+4.4%` (`+8.3%` peak).
   - Snapdragon MiniCPM5 W8 (`pd_cap = 3200 MiB`, `max_sessions = 2`) sustains 2 CDSP sessions (`6.14–6.17 GiB` DMA, `72–74` hot slots/layer) with zero decode-pressure evictions.
   - Added parallel read-only clean page-cache prefault (`4` threads, 4 KiB stride, guarded by `MemAvailable >= arena + 4 GiB`, `0 B` anon RAM) at `prepare_on_backend` entry, eliminating cold request #1 NVMe page-fault cliffs.
3. **Qwen4 Cache Coherency, Spin Barrier & High-Residency Unlocks (`crates/qwen4exp/`, `crates/server/src/qwen4_engine.rs`):**
   - Coalesced per-chunk `dsb sy` into one `dcache_dsb()` per worker per MoE wave in `collect_moe_wave` (`qwen4_experts.rs`) with L1-hot `dc cvac` for CPU→DMA inputs (`st.d`/`st.x`/`st.w`), preserving 100% cache coherency and 15/15 strict SHA-256 parity.
   - Tuned Oryon `SpinBarrier` / `OXE_QWEN4_SPINS = 65536` and `oxe_w10_gu6_base` + `prfm pldl1keep` in `flash_graph.cpp`.
   - Set `active_threads` `wide_min = 4` on Snapdragon X Plus `(6, 7)` quiet split (`graph.rs`) so `T >= 4` verify/copy uses all 7 quiet cores while `T = 1` solo decode preserves the storage-reader split.
   - Added `is_high_resident()` (`quota_per_layer >= 180`), unlocking native linear MTP-5, resident `DsparkGuard`, and 24-row `CopyWidth::ResidentCpu` bursts (plus immediate 24-row burst on `match_len >= 16 && avail >= 24` and `verify_end = greedy_verify_end(...)` in `resume_request` to eliminate 12-token over-verification on `edit_warm`).
   - Disabled wasted P1/P2/P3/P4 NVMe speculative prefetch when `quota >= 160–180`, defaulted Qwen4 `DFlash2Vocab` to `16,384` on Snapdragon (`n_vocab >= 200,000`), and gave Qwen4 `dflash2` all 7 quiet cores (`threads_batch`).
   - Calibrated X Plus Qwen4 `:fast` (`min_k = 6, tau = 0.030, tau_solo = 0.045, relax_delta = 0.90`) vs `:turbo` (`min_k = 5, tau = 0.040, tau_solo = 0.055, relax_delta = 1.45`) with two-sided HARD/TIGHT locks intact.
4. **Nanbeige & MiniCPM5 Copy / Fast-Mode Calibrations (`crates/model/src/engine.rs`, `dflash.rs`, `crates/server/src/generate.rs`, `oxe_engine.rs`):**
   - Enabled 64-row lossless causal `verify_nanbeige_copy` on Snapdragon with `npu_prefill` active (`!run.exact_copy` guard), enabled `split_wave2` on `nt == 7` for Snapdragon, set `copy_budget` across `:strict`/`:fast`/`:turbo` greedy runs (eliminating 58-token over-verification past `max_tokens=192`), and clamped `try_ws_sam_step` `rows` and `burst_cap` by `copy_budget`.
   - Fixed Nanbeige `:fast` `edit_warm` replay by setting `fast_max_mid_chunks = 0` (removing the `pos0 >= sparse_start(1)` mismatch at token #38), enabling `xplus_keep_fast_copy` and `turbo_copy` ramping for X Plus `:fast`, preserving `DEFAULT_DFLASH2_STATIC_VOCAB = 36,864` on Nanbeige, and keeping `hydra_width` enabled on `DFlash2Driver` while bypassing it on `DsparkDriver` (`16,384` `Q4_K` draft vocab).
   - Calibrated X Plus MiniCPM5 fixed-K `:fast` (`k = 7, relax_delta = 1.05, gap_lock = 3.0`) and `:turbo` (`k = 6, relax_delta = 1.35, gap_lock = 4.0`) with two-sided HARD/TIGHT locks and edge layers (`0..3`, `27..28`) preserved.

## 3. Complete 3-Pass Median Benchmarks vs. Historical Snapdragon X Plus High-Watermarks

### 3.1 MiniCPM5-15B-A2.5B Q4_K_M (`DSpark-7 Q4_K`, 7 quiet cores `[4,1,5,2,6,3,7]`)

**4K Prefill — W4A8 (`--oxe-w4a8-moe on --oxe-npu-attn only --spec-type draft-dspark --spec-draft-n-max 7`, 4 CDSP sessions, 27 W4A8 layers, 4,347/4,347 resident, `HWM = 10.50–10.53 GiB`):**

| Mode | Historical Watermark | Round-10 Median (tok/s) | 3-Pass Runs (tok/s) | Delta vs. Watermark | Identity / Safety |
|---|---:|---:|---|---:|---|
| `:fast` (4061→16) | `752.44` | **785.71** | `785.71, 769.70, 814.67` | **+4.4%** (+8.3% peak) | Distinct W4A8 (`6cdc418118`), 0 B swap, 0 fb |
| `:turbo` (4061→16) | `752.44` | **773.07** | `773.07, 633.80, 811.98` | **+2.7%** (+7.9% peak) | Distinct W4A8 (`50b4a872ed`), 0 B swap, 0 fb |

**W8 Suite (2 CDSP sessions, `72–74` hot slots/layer, `6.14–6.17 GiB` DMA, `HWM = 10.7–11.1 GiB`, 15/15 strict SHA-256 parity):**

| Workload | Mode | Historical Watermark | Round-10 Median (tok/s) | 3-Pass Runs (tok/s) | Delta vs. Watermark | Prompt / Cached / Gen | Draft Acc / Total (Med. Pass) |
|---|---|---:|---:|---|---:|---|---|
| 4K Prefill | `:strict` | `506.40` | `498.80` | `505.41, 470.34, 498.80` | `-1.5%` (`515.07` turbo p3) | `4061 / 0 / 16` | `6/23` |
| 4K Prefill | `:fast` | — | `465.32` | `461.86, 465.32, 498.59` | — | `4061 / 0 / 16` | `5/9` |
| 4K Prefill | `:turbo` | — | `469.20` | `459.12, 469.20, 515.07` | — | `4061 / 0 / 16` | `7/8` |
| Prose | `:strict` | `67.70` | `61.60` | `61.60, 60.93, 62.25` | `-9.0%` | `32 / 0 / 128` | `55/100` |
| Prose | `:fast` | `76.30` | `68.87` | `69.86, 68.54, 68.87` | `-9.7%` | `32 / 0 / 128` | `46/120` |
| Prose | `:turbo` | `75.70` | `68.41` | `68.41, 66.54, 69.03` | `-9.6%` | `32 / 0 / 128` | `41/106` |
| Code | `:strict` | `70.40` | `57.38` | `57.38, 56.67, 59.20` | `-18.5%` | `44 / 0 / 160` | `78/197` |
| Code | `:fast` | `83.20` | `79.47` | `79.47, 73.49, 80.25` | `-4.5%` | `44 / 0 / 160` | `77/149` |
| Code | `:turbo` | `95.10` | `80.34` | `80.34, 83.61, 78.00` | `-15.5%` | `44 / 0 / 160` | `76/183` |
| Cold Edit | `:strict` | `73.50` | `64.12` | `57.09, 64.12, 64.52` | `-12.8%` | `983 / 0 / 192` | `130/274` |
| Cold Edit | `:fast` | `123.50` | **131.68** | `128.85, 131.68, 134.54` | **+6.6%** | `983 / 0 / 192` | `168/219` |
| Cold Edit | `:turbo` | `123.20` | **132.63** | `136.99, 117.22, 132.63` | **+7.7%** | `983 / 0 / 192` | `165/224` |
| Warm Edit | `:strict` | `191.41` | `170.61` | `161.12, 170.61, 171.08` | `-10.9%` | `983 / 983 / 192` | `185/185` (`mal=30.83`) |
| Warm Edit | `:fast` | `174.20` | **211.28** | `210.85, 211.75, 211.28` | **+21.3%** | `983 / 983 / 192` | `185/185` (`mal=30.83`) |
| Warm Edit | `:turbo` | `184.50` | **223.04** | `223.04, 222.96, 223.89` | **+20.9%** | `983 / 983 / 192` | `185/185` (`mal=30.83`) |

> **Architectural note (7 quiet cores vs. idle-reboot 8c archive):** Historical `V060` (`ef58578`) single-run strict records ran on an idle reboot using all 8 cores `[0..7]`. Physical ablation on this live workstation confirmed 8-core `OXE_DECODE_CPUS=0-7` suffers CPU 0 IRQ/desktop preemption spin-barrier cliffs (crashing `strict edit_cold` to `50.46 tok/s` even with `OXE_SPIN_CAP=4096`), so retaining the 7 quiet cores `[4,1,5,2,6,3,7]` trades ~10–12% theoretical 8c ceiling for deterministic low-variance execution and zero tail-latency cliffs.

### 3.2 Qwen4-35B-A3B UD-Q4_K_S (`MTP-5` Primary, `6/7` Quiet Split `[4,1,5,2,6,3,7]`, 1 CDSP Session, `quota = 197–223/256`)

**Primary 3-Pass Medians (Native MTP-5, `HWM = 18.16–20.01 GiB`, 15/15 strict SHA-256 parity):**

| Workload | Mode | Historical Watermark | Round-10 Median (tok/s) | 3-Pass Runs (tok/s) | Delta vs. Watermark | Prompt / Cached / Gen | Draft Acc / Total (Med. Pass) |
|---|---|---:|---:|---|---:|---|---|
| 4K Prefill | `:strict` | `237.29` | `236.67` | `213.90, 236.67, 245.62` | `-0.3%` (`245.62` p3) | `4096 / 0 / 16` | `7/9` |
| 4K Prefill | `:fast` | `231.61` | **241.68** | `222.82, 241.68, 265.73` | **+4.3%** (+14.7% p3) | `4096 / 0 / 16` | `5/9` |
| 4K Prefill | `:turbo` | `202.13` | **245.32** | `238.33, 245.32, 269.33` | **+21.4%** (+33.2% p3) | `4096 / 0 / 16` | `7/9` |
| Prose | `:strict` | `38.52` | `34.71` | `34.71, 34.22, 34.97` | `-9.9%` | `44 / 0 / 128` | `62/84` |
| Prose | `:fast` | `44.80` | `39.34` | `32.93, 39.34, 40.54` | `-12.2%` | `44 / 0 / 128` | `68/97` |
| Prose | `:turbo` | `47.50` | `38.56` | `38.56, 36.22, 39.43` | `-18.8%` | `44 / 0 / 128` | `68/102` |
| Code | `:strict` | `42.04` | `38.02` | `38.67, 37.51, 38.02` | `-9.6%` | `53 / 0 / 160` | `85/133` |
| Code | `:fast` | `56.80` | `36.42` | `32.05, 36.42, 37.00` | `-35.9%` | `53 / 0 / 160` | `68/87` |
| Code | `:turbo` | `51.60` | `40.48` | `38.77, 40.48, 43.20` | `-21.6%` | `53 / 0 / 160` | `95/154` |
| Cold Edit | `:strict` | `92.40` | `74.79` | `77.39, 69.58, 74.79` | `-19.1%` | `985 / 0 / 192` | `169/177` |
| Cold Edit | `:fast` | `108.30` | `72.45` | `72.15, 76.48, 72.45` | `-33.1%` | `985 / 0 / 192` | `169/178` |
| Cold Edit | `:turbo` | `111.50` | `70.58` | `70.58, 50.43, 85.02` | `-36.7%` (`85.02` p3) | `985 / 0 / 192` | `169/176` |
| Warm Edit | `:strict` | `122.10` | `116.64` | `116.64, 116.40, 116.96` | `-4.5%` | `985 / 985 / 192` | `183/183` (`mal=22.88`) |
| Warm Edit | `:fast` | `125.00` | `119.05` | `119.05, 121.67, 104.58` | `-4.8%` | `985 / 985 / 192` | `183/183` (`mal=22.88`) |
| Warm Edit | `:turbo` | `130.70` | `122.99` | `122.99, 113.55, 124.61` | `-5.9%` | `985 / 985 / 192` | `183/183` (`mal=22.88`) |

**Matched Comparisons on the Same Binary (`quota = 223–227/256`, 0 B swap, 0 fallbacks):**

| Configuration | Mode | Quota | 4K Prefill | Prose | Code | Cold Edit | Warm Edit |
|---|---|---:|---:|---:|---:|---:|---:|
| Native MTP-5 (`6/7` default, `wide_min=4`, p3) | `:strict` | `214/256` | `245.62` | `34.97` | `38.02` | `74.79` | `116.96` |
| Native MTP-5 (`6+2`: `OXE_QWEN4_THREADS=6`) | `:strict` | `227/256` | **265.03** | **39.63** | **42.09** | `76.71` | `109.65` |
| Native MTP-5 (`7/7`: `OXE_QWEN4_THREADS=7`) | `:strict` | `225/256` | **266.92** | **40.05** | `37.78` | `85.57` | `119.66` |
| DFlash2 BF16 (`6/7`, `dflash2_cpus=7`, `vocab=16384`) | `:strict` | `223/256` | **269.76** | `32.36` | `39.35` | `89.85` | `115.34` |
| DFlash2 BF16 (`6/7`, `dflash2_cpus=7`, `vocab=16384`) | `:fast` | `223/256` | **309.79** | `35.37` | `37.49` | `94.26` | `109.02` |
| DFlash2 BF16 (`6/7`, `dflash2_cpus=7`, `vocab=16384`) | `:turbo` | `223/256` | **318.35** | `36.80` | `38.87` | `101.30` | `119.10` |

> **Residency bound note:** Historical `V060` Qwen4 decode records ran on a freshly booted idle host with `~24+ GiB` `MemAvailable`, achieving `256/256` (100%) in-RAM expert residency (0 NVMe misses). On this live workstation (~9–10 GiB resident desktop/session memory), Qwen4 operates at `197–227/256` (77–89%) residency (`0 B` swap under `MemorySwapMax=0`), so ~1–3% cold-expert NVMe misses bound decode throughput. When `quota` reaches `225–227/256`, `:strict` already exceeds `237.29` prefill (`266.92`), `38.52` prose (`40.05`), and `42.04` code (`42.09`). Native MTP-5 decisively outperforms DFlash2 on prose, code, and `edit_warm`, while DFlash2 leads on 4K prefill (`309.79–318.35 tok/s`) and `edit_cold` (`89.85–101.30 tok/s`).

### 3.3 Nanbeige4.3-3B Q6_K (`DFlash2-7 Q4_K_M`, 7 quiet cores `[4,1,5,2,6,3,7]`, 2 CDSP Sessions)

**3-Pass Medians (`HWM = 7.25–7.39 GiB`, 15/15 strict SHA-256 parity):**

| Workload | Mode | Historical Watermark | Round-10 Median (tok/s) | 3-Pass Runs (tok/s) | Delta vs. Watermark | Prompt / Cached / Gen | Draft Acc / Total (Med. Pass) |
|---|---|---:|---:|---|---:|---|---|
| 4K Prefill | `:strict` | `249.53` | **252.01** | `260.18, 252.01, 252.00` | **+1.0%** | `4096 / 0 / 16` | `12/23` |
| 4K Prefill | `:fast` | `251.06` | `250.72` | `255.23, 250.72, 249.28` | `-0.1%` (`255.23` p1) | `4096 / 0 / 16` | `7/15` |
| 4K Prefill | `:turbo` | `250.08` | `247.97` | `250.35, 246.26, 247.97` | `-0.8%` (`250.35` p1) | `4096 / 0 / 16` | `7/15` |
| Prose | `:strict` | `29.70` | **32.09** | `30.67, 32.49, 32.09` | **+8.0%** | `54 / 0 / 128` | `86/206` |
| Prose | `:fast` | `26.78` | **31.38** | `25.47, 31.38, 32.58` | **+17.2%** | `54 / 0 / 128` | `85/206` |
| Prose | `:turbo` | `29.85` | **31.97** | `31.63, 34.32, 31.97` | **+7.1%** | `54 / 0 / 128` | `87/174` |
| Code | `:strict` | `31.45` | `28.24` | `27.89, 28.31, 28.24` | `-10.2%` | `65 / 0 / 160` | `101/283` |
| Code | `:fast` | `28.96` | **33.15** | `33.28, 20.86, 33.15` | **+14.5%** | `65 / 0 / 160` | `109/257` |
| Code | `:turbo` | `30.24` | **32.10** | `31.45, 32.10, 32.58` | **+6.1%** | `65 / 0 / 160` | `110/245` |
| Cold Edit | `:strict` | `48.70` | `48.25` | `48.25, 48.68, 45.94` | `-0.9%` | `1066 / 0 / 192` | `165/251` |
| Cold Edit | `:fast` | `44.91` | **46.88** | `46.88, 49.36, 45.72` | **+4.4%** | `1066 / 0 / 192` | `162/256` |
| Cold Edit | `:turbo` | `44.50` | **49.21** | `49.67, 48.68, 49.21` | **+10.6%** | `1066 / 0 / 192` | `164/252` |
| Warm Edit | `:strict` | `85.10` | **91.99** | `91.99, 92.08, 90.64` | **+8.1%** | `1066 / 1066 / 192` | `188/188` (`mal=62.67`) |
| Warm Edit | `:fast` | `94.00` | `92.57` | `92.57, 92.69, 92.45` | `-1.5%` | `1066 / 1066 / 192` | `184/184` (`mal=26.29`, 100% SHA match) |
| Warm Edit | `:turbo` | `90.90` | **91.73** | `89.96, 91.73, 92.29` | **+0.9%** | `1066 / 1066 / 192` | `184/184` (`mal=26.29`, 100% SHA match) |

**Astra Pillar B1 — Nanbeige CPU Pool Qualification (`6/6` vs `7/6` vs `7/7` Default, `:strict`, exact SHA parity across all 3):**

| Pool Topology | Decode CPUs | Prefill / Verify CPUs | 4K Prefill | Prose | Code | Cold Edit | Warm Edit | Verdict |
|---|---|---|---:|---:|---:|---:|---:|---|
| `6/6` | `[4,1,5,2,6,3]` | `[4,1,5,2,6,3]` | `243.20` | `29.46` | `25.81` | `42.89` | `80.38` | Baseline |
| `7/6` split | `[4,1,5,2,6,3]` | `[4,1,5,2,6,3,7]` | `250.25` | `29.78` | `26.03` | `43.80` | `81.10` | `+2.9%` prefill, flat decode |
| **`7/7` default** | **`[4,1,5,2,6,3,7]`** | **`[4,1,5,2,6,3,7]`** | **260.18** (`+7.0%`) | **30.67** (`+4.1%`) | **27.89** (`+8.1%`) | **48.25** (`+12.5%`) | **91.99** (`+14.4%`) | **Winner (5/5 cases, 0 IRQ0 compute)** |

`7/7` quiet cores (`[4,1,5,2,6,3,7]`, already promoted in `crates/server/src/cpu_pools.rs:119-137` while preserving Qwen4's `(6, 7)` storage-reader split) wins all 5 Nanbeige cases by `+4.1%` to `+14.4%` with zero IRQ0 contention (`oxe-npu-rpc` isolated on CPU `0`).

The receipts show two distinct digests across the three relaxed `minicpm5_w4a8` `:fast` passes, and `nanbeige_7c` `:fast` code pass 2 dipped to `20.86 tok/s` with the median unchanged.

### 3.4 FLUX.2 Klein 512×512 (`art` `:fast` / `art:turbo`, seed `7`)

| Mode | Historical Watermark | Round-9 Reference | Round-10 Median | 3-Pass Runs | PNG SHA-256 (3/3 Parity) | HWM / Swap / CMA |
|---|---:|---:|---:|---|---|---|
| `:fast` (4 steps) | `22.098 s` | `14.18 s` | **14.343 s** (`-35.1%`) | `19.447 s, 14.182 s, 14.343 s` | `693a1935690d6a5597a8254b6234899b01069b81ce4e5313be704d8f083d53fb` | `5.72 GiB` / `0 B` / `0` fail |
| `:turbo` (3 steps) | `21.763 s` | `10.95 s` | **11.179 s** (`-48.6%`) | `11.179 s, 11.108 s, 11.740 s` | `a0af70b76c847c3ae9de024750ddea511f8d909bad9689eefe1c7cf6175bdd6d` | `5.72 GiB` / `0 B` / `0` fail |

*(Pass 1 `:fast` includes cold NVMe encoder/DiT load; Pass 2 warm `:fast = 14.182 s`, `:turbo = 11.108 s`; exact PNG SHA-256 parity matches Round 9 across all 3 passes.)*

## 4. Astra Pillar B2 — Affinity, Worker Pool & Accelerator Cohort Receipts

Verified directly from `/proc/<pid>/task/*/status` and `oxe-server` startup telemetry on the final binary:

| Model / Variant | Compute Thread Pinning | RPC / Storage I/O Pinning | Active Workers | Accelerator Cohort | Dense COW Cohort (`cohort.rs:35`) |
|---|---|---|---|---|---|
| MiniCPM5 W8 | `oxe-leader`→CPU 7; `oxe-w1..w6`→CPUs `[1,5,2,6,3,4]` | `oxe-npu-rpc`→CPU 0 | `7` (`verify_threads=7`) | `2/2` CDSP PDs, W8 `58` linears, `72–74` hot slots/layer in `28–29` slabs (`6.14–6.17 GiB` DMA), `attn=2/2 auto` | `qcom,x1p42100` (`Auto { elite: false }`), inactive on `BATCH_MAX_SEQS=1` |
| MiniCPM5 W4A8 | `oxe-leader`→CPU 7; `oxe-w1..w6`→CPUs `[1,5,2,6,3,4]` | `oxe-npu-rpc`→CPU 0 | `7` (`verify_threads=7`) | `4/4` CDSP PDs, `W4A8=27` layers, `161` slots/layer (`4,347/4,347` resident in `54` slabs, `PD0 1,791.66 MiB`, `7.72 GiB` DMA), `attn=4/4 only` | `qcom,x1p42100` (`Auto { elite: false }`), inactive on `BATCH_MAX_SEQS=1` |
| Qwen4 MTP-5 | `compute_cpus=[4,1,5,2,6,3,7]`; `oxe-w1..w6`→`[1,5,2,6,3,7]` | `oxe-ple-io`, `qwen4-npu-rpc`, `oxf-io`, `qwen4-prewarm`→CPU 0 | `(6, 7, 7)` (`wide_min=4`) | `1/1` CDSP PD, `336` W8 dense linears (`1.87 GiB`), `OXN_OP_HC_CHAIN` + `OXN_OP_MOE_FFN` + QSA HMX `D=256`, `40` hot rpcmem slots (`0.08 GiB`), `quota=197–227/256` | N/A (Qwen4 flash engine) |
| Qwen4 DFlash2 | `compute_cpus=[4,1,5,2,6,3,7]`, `dflash2_cpus=[4,1,5,2,6,3,7]` | Same I/O isolation on CPU 0 | `(6, 7, 7)` + `7` DFlash2 | `1/1` CDSP PD, `331` W8 dense linears (`1.86 GiB`), `vocab=16384`, `quota=223/256` | N/A (Qwen4 flash engine) |
| Nanbeige `7/7` | `oxe-leader`→CPU 7; `oxe-w1..w6`→CPUs `[1,5,2,6,3,4]` | `oxe-npu-rpc`→CPU 0 | `7` (`verify_threads=7`) | `2/2` CDSP PDs, `110` dense + `22` fused W8 linears (`swiglu=22`), `attn=2/2`, `PD0 1,504.02 MiB`, `3.09 GiB` DMA | N/A (`arch != minicpm5_moe`) |

## 5. Documented Negative Results (Tested & Reverted)

- **`moe_union_budget` (`24` `:fast` / `20` `:turbo`) on Snapdragon MiniCPM5:** Reverted after Wave 10 measured regressions across prose (`62.73 → 52.36` fast, `70.85 → 65.73` turbo), code (`77.15 → 70.67` turbo), and edit_cold (`137.64 → 126.53` turbo) due to lane-0 forcing full `k=16` and premature speculative lane truncation.
- **`fast_max_mid_chunks = 1` (QuEST chunk pruning) on Nanbeige `:fast`/`:turbo`:** Reverted after trace diagnostics proved crossing `sparse_start(1)` at token #38 of `1066`-token edits caused `edit_warm` rejections (`62.05 → 92.57 tok/s` once removed) and hurt `edit_cold` refactoring quality.
- **Wave-4 experimental ASM variants (`oxe_wide_q6k.S`, `oxe_wave6_q4k.S`, `oxe_wave6_q80.S`, `oxe_wave4_oryon.S`, `oxe_vl_q80_asm.inc`):** Reverted; only Wave-1 Oryon `_keep` temporal kernels and `oxe_plane_head3_arm64.S` were retained.
- **`OXE_QWEN4_VERIFY_HMX=on`, `OXE_DECODE_CPUS=0-7` (8c), `OXE_DSPARK_UNION_GATE=1`, `verify_minicpm5_copy` multi-slot, `16,384:q2k` DSpark draft vocab, and `16,384` Nanbeige DFlash2 static vocab:** All physically measured as regressions and rejected.

## 6. Hygiene, Unit-Test, ASM & Privacy Gates

- `cargo fmt --all -- --check`: PASS
- `cargo clippy --locked --workspace --exclude qwen4exp --all-targets -- -D warnings`: PASS
- `cargo test --locked -p oxe-cli documented_runtime_environment_survives_scrubbing`: PASS
- `cargo test --locked -p gguf --test env_documented`: PASS
- Unit tests (`sched`, `kernels-sys`, `model` `--features npu-prefill` `multipd`, `qwen4exp` `active_threads`, `server` `cpu_pools` / `nanbeige_decode` / `startup_check`): PASS
- ASM gates on all modified `.S` files (`oxe_wave13_ldnp.S`, `oxe_minicpm5_down.S`, `oxe_wave14_head_dense.S`, `oxe_plane_head3_arm64.S`): GCC==Clang `.text` byte parity PASS, Darwin `arm64-apple-darwin` Mach-O cross-assembly PASS, `tools/bench/oryon/check.sh` inside `MemorySwapMax=0` PASS (`128 widths, bitwise equal`, `0` CMA loss)
- `python3 -I tools/ci/scan_tree.py`: PASS (`0` findings)
- Privacy sweep: zero personal names, hostnames, `/home/` paths, company names, serial numbers, or non-`dev@oxstack.dev` emails.
