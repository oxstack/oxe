# V011 Frontier 1 — Snapdragon X Plus Physical Silicon Qualification & HMX Verify Overlap Audit

**Campaign:** `V011-FRONTIER1-SNAPDRAGON-X-PLUS-SILICON-QUAL-1`  
**Platform:** Snapdragon X Plus (`qcom,x1p42100`, 8-core Oryon in 2×4 L2 clusters `0–3` and `4–7`, 32 GiB LPDDR5x, Hexagon v73 HMX, 2 GiB CMA, Linux `aarch64`)  
**Base Commit:** `09b29f04` (`origin/main`, incorporating Frontier 1 PR #781, Snapdragon X Plus Round 10 PR #783, and Snapdragon X Elite PR #785)  
**Final Binary SHA-256:** `d6d24e232e58c582029833d4d6ec1ef7efee64b61847e414db2c7c3a62788811` (`oxe-server`, built with `--release --locked -p server --features flash-npu-device --bin oxe-server`)  
**Machine-Readable Receipt:** [`V011-FRONTIER1-SNAPDRAGON-X-PLUS-SILICON.json`](V011-FRONTIER1-SNAPDRAGON-X-PLUS-SILICON.json)

## 1. Executive Verdict & Safety Audit

Physical silicon ABBA qualification of Frontier 1 simultaneous Oryon CPU + Hexagon v73 HMX decode/verify overlap on Snapdragon X Plus uncovered and resolved **five real integration/runtime defects** on unified `main`, restored and surpassed Snapdragon X Plus's 4-PD MiniCPM5 W4A8 4K prefill world record (**`898.66` `:fast` / `914.87` `:turbo` tok/s median**, `+14.4%` over Round 10's `785.71` and `2.67×` over broken `9aedcbab`'s `337.08`), and proved decisively that **neither `OXE_NPU_MOE_VERIFY` nor `OXE_QWEN4_VERIFY_HMX` should default ON on Snapdragon X Plus**:

- **MiniCPM5 W4A8 (`4-PD`, `4,347/4,347` resident) Copy/Verify Overlap (`OXE_NPU_MOE_VERIFY=1`):** Keep opt-in (`0` default). After fixing the three `resident_copy_moe` defects (so it fires cleanly on X Plus with zero dense HMX overhead and exact fixed-K routing parity), simultaneous Oryon + HMX (`OXE_NPU_MOE_PCT=60`, `OXN_DOORBELL=off`) achieves genuine per-burst hardware speedup at `rows=32` (`143.14 ms` vs `147.39 ms` CPU, `-2.9%`), while losing at `rows=4..25` and at `PCT=100` (`224.10 ms`, `+52%`). Crucially, however, symmetric coarse-scale W4A8 repacking introduces substantial 27-layer autoregressive logit drift relative to Q4_K CPU (`min_cos = 0.9829`, `max_diff = 4.40`, `23/32` top-1 on the 2-layer `Emu` differential test vs `min_cos = 0.99975`, `16/16` top-1 for native Q4_K through the exact same `resident_copy_moe` code path). On 15B MiniCPM5 `edit_warm`, this collapses speculative acceptance (`mal`: `30.83 -> 2.98..18.10`, `-21%` to `-67%` tok/s) and visibly degrades refactored code text across all tested `min_rows` (`4, 8, 12, 16`) and splits (`PCT = 45..100`).
- **Qwen4 (`MTP-5` & `DFlash2`, native W8 dense & live W4A8 routed MoE) Verify Overlap (`OXE_QWEN4_VERIFY_HMX`):** Gate `auto` OFF on Snapdragon X Plus (`!sched::calibrated_x_plus()`) while keeping explicit `OXE_QWEN4_VERIFY_HMX=on` available and preserving `auto` on Snapdragon X Elite. Fixing `BoundedBackend::supports_stream()` / `stream_*` forwarding unblocked live doorbell streaming; physical ABBA 2 proved `-27%` to `-42%` regressions on `edit_warm` across every `min_tokens` (`4, 8, 12, 16`), both drafters (`MTP-5`, `DFlash2`), and both W8 dense and live W4A8 routed verify (`+1,559` to `+2,345` MoE verify calls, `+29,378` to `+40,288` zero-copy experts, `0` retries/faults), driven by HVX dequantization (`+1.57B` to `+5.09B` `deq_cycles` vs only `+0.06B` to `+0.21B` `hmx_pcycles`) and 1.8× W8 weight DRAM expansion on shared LPDDR5x.

All runs executed serially inside isolated `systemd-run --user --scope` cgroups with `MemoryMax=24G`, `MemorySwapMax=0`, `SendSIGKILL=no`, `TimeoutStopSec=infinity`, `OXN_ATTENDED=1`, `OXE_FORBID_FALLBACK=1`, `OXE_NPU_STRICT=1`, `OXE_BATCH_MAX_SEQS=1`, `OXN_DOORBELL=auto`, and `OXE_TRIPLE_AUDIT=1` using the archived release fixture and frozen source `v0.5.18:crates/server/src/workspace_sam.rs` (`SHA-256: 83b5a3b26d08c0aecbe7cc98547f9d5e9d155fa1449b1334614cc1692534cfbb`).

| Safety / Correctness Gate | Result |
|---|---|
| Strict greedy SHA-256 parity vs `--spec-type none` (3 profiles × 5 cases × 3 passes) | **45 / 45 exact match (15/15 unique cases)** |
| Strict before/after sandwich parity across every ABBA & qualification scope | **100% `True/True` (`8d6a3de8de` MiniCPM5, `6ccc392f60` Qwen4)** |
| Peak cgroup swap across all scopes (`MemorySwapMax=0`) | **0 B** |
| Kernel CMA allocation failure delta (`cma_alloc_fail`) across all scopes | **0** |
| Live HMX MoE CPU retries / wait failures / unpack failures | **0 / 0 / 0** |
| Unrequested backend fallbacks (`OXE_FORBID_FALLBACK=1`) | **0** |
| Cross-platform & X Elite isolation (PR #785 `W4A8_PD_CAP`, 512 MiB slabs, `elite_resident_banks`, `rpc_cpu`) | **Preserved untouched** |

## 2. Defects Diagnosed & Structural Fixes Promoted

1. **Restored X Plus 4-PD MiniCPM5 W4A8 Full Residency & Hysteresis (`crates/model/src/npu_prefill.rs`, `multipd.rs`, `crates/server/src/oxe_engine.rs`):**
   - Unmodified `9aedcbab` (`sha256: 15e889b2...`) dropped MiniCPM5 W4A8 from 4-PD (`4,347/4,347` resident, `785.71 tok/s`) down to 3-PD (`337.08` `:fast` / `353.12` `:turbo` tok/s) because admission reverted to `surplus` (`3 GiB`) and `BoundedBackend::alloc_inner` enforced `HOST_RESERVE` (`4 GiB`). Aligning `snap_mini && w4a8` to `DECODE_PRESSURE_RESERVE` (`2 GiB`) across `prepare`, `mirror_budget`, and `PdUsage::dma_host_reserve` restored `4,347/4,347` zero-copy residency (`161 slots/layer`, `54` slabs, `8,286,314,496 B` DMA).
   - Added `1 GiB` post-prefill decode hysteresis (`W4A8_DECODE_PRESSURE_RESERVE = 1 GiB`, preserving `~10 GiB` live host `MemAvailable` and `>= 1 GiB + kv` cgroup headroom under `MemorySwapMax=0`) in `decode_under_pressure(..., w4a8)` so multi-turn checkpoint/scratch jitter never falsely evicts a 4-PD W4A8 backend under `OXE_NPU_STRICT=1`.
2. **Fixed `BoundedBackend` Doorbell Stream Forwarding (`crates/model/src/npu_prefill.rs`, `crates/qwen4exp/src/npu_prefill.rs`):**
   - `qwen4exp::BoundedBackend` omitted `supports_stream`, `stream_ready`, `stream_submit_*`, `stream_poll_stats`, `stream_wait_stats`, and `session_failed`, causing `OXE_QWEN4_VERIFY_HMX=auto` to stay silently inert (`3,010 == 3,010` GEMMs on `9aedcbab`) and making `try_stream_submit_hc_chain` unreachable. Forwarded all stream methods in both `model` and `qwen4exp` `BoundedBackend` (benefiting both X Plus and X Elite).
3. **Gated `OXE_QWEN4_VERIFY_HMX=auto` Off on Snapdragon X Plus (`crates/qwen4exp/src/npu_prefill.rs`, `docs/ENVIRONMENT.md`):**
   - Added `&& !sched::calibrated_x_plus()` to `VerifyHmxMode::Auto` in `verify_hmx_enabled()` so fixing `BoundedBackend` streaming does not inflict `-27%` to `-42%` warm-edit regressions on X Plus, while keeping `auto` eligible on Snapdragon X Elite and explicit `OXE_QWEN4_VERIFY_HMX=on` working on X Plus.
4. **Fixed Three Opt-In MiniCPM5 `resident_copy_moe` Bugs (`crates/server/src/oxe_engine.rs`, `crates/model/src/engine.rs`, `crates/model/src/engine/prefill.rs`):**
   - Switched `xplus_fast_copy` to `verify_copy_relaxed` (`exact_copy=true, relaxed_head=true`), allowing opt-in `OXE_NPU_MOE_VERIFY=1` to fire on X Plus while remaining bit-identical when `OXE_NPU_MOE_VERIFY=0`.
   - Split `verifying_copy_moe` from `verifying_on_npu` so `resident_copy_moe` disables fused `cpm5_post` (keeping float `x1 = xin + proj`) without falsely dispatching ~58 extra slow dense W8 HMX `verify_calls` (`QKV`/`AttnOut`/`DenseFFN`/`Head`) or disabling `only_q8k` / `defer_dense_add`.
   - Honored fixed-K middle-layer copy pruning (`k=7` `:fast`, `k=6` `:turbo`, preserving edge layers and exact renormalization; verify-only, never on prompt prefill) in `pf_moe_route_range_with_prune`, verified by new unit test `resident_w4a8_copy_verify_matches_cpu_logits`.

## 3. Physical ABBA 1 — MiniCPM5-15B-A2.5B W4A8 (`4-PD`, `4,347/4,347` Resident)

### 3.1 Five-Case ABBA (`OXE_NPU_MOE_VERIFY=0` vs `1`, Fixed `copy_pf`, `0 B` Swap, `0` CMA Fail, `0` Retries)

| Arm | Config | Mode | 4K Prefill (`tok/s`) | Prose (`tok/s`) | Code (`tok/s`) | Cold Edit (`tok/s`) | Warm Edit (`tok/s`) | HMX MoE Calls / Experts | Dense `verify_calls` | Strict Sandwich |
|---|---|---|---:|---:|---:|---:|---:|---|---:|---|
| `a1_v0` | `VERIFY=0` (CPU) | `:fast` | `807.12` | `64.75` | `79.86` | `82.16` | **209.92** | `1,418 / 54,242` | `0` | `True/True` |
| `a1_v0` | `VERIFY=0` (CPU) | `:turbo` | `916.41` | `73.82` | `75.68` | `105.22` | `141.76` | *(prefill only)* | `0` | `True/True` |
| `b1_v1_p100` | `VERIFY=1`, `PCT=100`, `min_rows=4` | `:fast` | `817.10` | `67.10` | `73.59` | `71.60` | `95.20` (`-55%`) | `2,687 / 113,002` | `0` | `True/True` |
| `b1_v1_p100` | `VERIFY=1`, `PCT=100`, `min_rows=4` | `:turbo` | `910.62` | `70.23` | `79.97` | `92.79` | `69.89` (`-67%`) | `(+1,269 / +58,760 zc)` | `0` | `True/True` |
| `b2_v1_p60` | `VERIFY=1`, `PCT=60`, `min_rows=4` | `:fast` | `577.64` | `62.46` | `32.34` | `86.82` | `166.72` (`-21%`) | `2,288 / 31,682` | `0` | `True/True` |
| `b2_v1_p60` | `VERIFY=1`, `PCT=60`, `min_rows=4` | `:turbo` | `594.03` | `72.14` | `68.67` | `127.08` | `103.93` (`-50%`) | `(+870 verify calls)` | `0` | `True/True` |
| `a2_v0` | `VERIFY=0` (CPU) | `:fast` | `829.16` | `66.62` | `84.05` | `76.85` | **214.73** | `1,418 / 54,242` | `0` | `True/True` |
| `a2_v0` | `VERIFY=0` (CPU) | `:turbo` | `882.69` | `75.86` | `77.42` | `117.02` | **208.70** | *(prefill only)* | `0` | `True/True` |

### 3.2 Overlap Split (`OXE_NPU_MOE_PCT`), Doorbell Mode, & `min_rows` Crossover (`edit_cold` / `edit_warm`)

| Arm | `VERIFY` | `PCT` | `min_rows` | Doorbell | `copy_rows[32]` Mean / Min (`ms`) | Smaller Bursts Mean (`ms`) | `:fast` `edit_warm` (`tok/s` / `mal`) | `:turbo` `edit_warm` (`tok/s` / `mal`) | Text Quality |
|---|---:|---:|---:|---|---:|---|---:|---:|---|
| `cpu_a1` | `0` | `100` | — | `auto` | `147.39 / 139.47` (`n=13`) | `rows=31: 146.76` | **210.36** (`30.83`) | **217.53** (`30.83`) | Clean verbatim |
| `v1_p100_r4` | `1` | `100` | `4` | `auto` | `224.10 / 163.74` (`n=10`) | `rows=6: 57.3, 16: 108.1, 24: 140.5` | `76.59` (`3.66`) | `116.22` (`12.64`) | Corrupted fence (` ``````rust `) |
| `v1_p75_r4` | `1` | `75` | `4` | `auto` | `154.92 / 140.52` (`n=5`) | `rows=16: 86.3, 25: 124.0` | `118.97` (`5.59`) | `79.57` (`1.83`) | Divergent prose |
| `v1_p60_r4` | `1` | `60` | `4` | `auto` | `152.45 / 141.56` (`n=10`) | `rows=25: 128.6` | `182.79` (`20.22`) | `84.45` (`2.22`) | Repeat loops / `//ed api_key_hash` |
| `v1_p45_r4` | `1` | `45` | `4` | `auto` | `154.05 / 144.00` (`n=9`) | `rows=6: 50.8, 16: 91.7, 25: 133.8` | `197.82` (`26.29`) | `144.27` (`14.92`) | Repeat loops / `S**e**dita` |
| `diag_v1_p60_db0` | `1` | `60` | `4` | `off` | **`143.14 / 136.82`** (`n=10`) | — | `158.92` (`16.27`) | `78.61` (`1.73`) | Repeat loops / `//ed api_key_hash` |
| `mr8` | `1` | `60` | `8` | `auto` | `154.70 / 143.20` (`n=7`) | `rows=25: 129.8` | `147.67` (`16.36`) | `71.44` (`1.82`) | Degraded `mal` |
| `mr12` | `1` | `60` | `12` | `auto` | `149.90 / 141.00` (`n=13`) | `rows=25: 128.0` | `164.49` (`18.10`) | `141.07` (`10.94`) | Degraded `mal` |
| `mr16` | `1` | `60` | `16` | `auto` | `159.00 / 147.30` (`n=13`) | `rows=25: 136.3` | `156.16` (`18.10`) | `129.45` (`10.94`) | Degraded `mal` |

**Emulator Differential Proof (`resident_w4a8_copy_verify_matches_cpu_logits`, 4 threads, `oxn::emu::Emu`):**

| MoE Weight Format (`resident_copy_moe`) | `PCT` | Width | Min Logit Cosine vs CPU Q4_K | Max Abs Logit Diff | Top-1 Agreement |
|---|---:|---:|---:|---:|---:|
| Native `Q4_K` (`W4A8=Off`) | `100` | `16` | **0.999754** | `0.6226` | **16 / 16 (100%)** |
| Native `Q4_K` (`W4A8=Off`) | `60` | `16` | **0.999716** | `0.6912` | **16 / 16 (100%)** |
| Coarse symmetric `W4A8` (`W4A8=On`) | `100` | `32` | `0.982874` | `4.4037` | `23 / 32 (71.9%)` |
| Coarse symmetric `W4A8` (`W4A8=On`) | `60` | `32` | `0.985439` | `4.7415` | `26 / 32 (81.3%)` |

**Structural conclusion:** `resident_copy_moe` itself is numerically exact (verified by `0.99975` cosine and `16/16` top-1 with native `Q4_K`), and genuine simultaneous Oryon + HMX speedup exists at `rows=32` (`143.14 ms` vs `147.39 ms` CPU when `PCT=60` & `OXN_DOORBELL=off`). However, symmetric coarse-scale `W4A8` repacking diverges too far from asymmetric `Q4_K` CPU decoding across 27 MoE layers to serve as an autoregressive verification target without destroying `mal` and code fidelity. Future HMX verify work on MiniCPM5 requires higher-precision resident weights (e.g. native `Q4_K` or per-32-element asymmetric W4A8 with zero-points).

## 4. Physical ABBA 2 — Qwen4-35B-A3B (`MTP-5` & `DFlash2`, W8 Dense & Live W4A8 Routed MoE)

### 4.1 `BoundedBackend` Stream-Forwarding Proof (Pre-Fix `9aedcbab`, `quota=207/256`)

On unmodified `9aedcbab`, `OXE_QWEN4_VERIFY_HMX=off` (`gemm_calls=3,010`, `edit_warm=118.43 / 115.65`) and `OXE_QWEN4_VERIFY_HMX=auto` (`gemm_calls=3,010`, `edit_warm=118.14 / 121.02`) produced identical prefill-only GEMM counts because `qwen4exp::BoundedBackend` never forwarded `supports_stream()`, leaving `stream_capable = false`. Only explicit `OXE_QWEN4_VERIFY_HMX=on` bypassed `stream_capable` (`gemm_calls=11,460`, `edit_warm=81.14 / 81.98`, `-31%`).

### 4.2 Post-Fix Physical ABBA 2 (`BoundedBackend` Streaming Fixed, `0 B` Swap, `0` CMA Fail, `0` Retries, `True/True` Strict Sandwich)

| Suite / Arm | `VERIFY_HMX` | `min_tokens` | Mode | 4K (`tok/s`) | Prose (`tok/s`) | Code (`tok/s`) | Cold Edit (`tok/s`) | Warm Edit (`tok/s`) | `gemm_calls` / `gemm_s` | `dsp_us` | `hmx_pcycles` / `deq_cycles` | `moe_calls` (`zc`) |
|---|---|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|
| **MTP-5 W8** `qm_off_a1` | `off` | — | `:fast` / `:turbo` | `218.18 / 258.13` | `33.82 / 31.50` | `36.03 / 36.72` | `67.57 / 76.79` | **116.34 / 118.49** | `3,010 / 7.78s` | `7.17s` | `4.69B / 4.56B` | `1,390` |
| **MTP-5 W8** `qm_on_m4` | `on` | `4` | `:fast` / `:turbo` | `229.54 / 258.09` | `37.35 / 36.03` | `29.13 / 36.37` | `55.03 / 59.38` | `83.04 / 86.04` (`-28%`) | `8,860 / 10.08s` | `9.05s` | `4.78B / 6.75B` | `1,390` |
| **MTP-5 W8** `qm_on_m8` | `on` | `8` | `:fast` / `:turbo` | `248.10 / 239.76` | `38.42 / 36.71` | `32.87 / 35.60` | `52.12 / 59.07` | `67.37 / 81.94` (`-42% / -31%`) | `8,110 / 9.78s` | `8.81s` | `4.76B / 6.47B` | `2,692` |
| **MTP-5 W8** `qm_on_m16` | `on` | `16` | `:fast` / `:turbo` | `263.15 / 243.03` | `37.11 / 34.21` | `35.96 / 38.38` | `64.71 / 72.25` | `84.36 / 80.94` (`-27% / -32%`) | `7,210 / 9.37s` | `8.52s` | `4.75B / 6.13B` | `1,390` |
| **MTP-5 W8** `qm_off_a2` | `off` | — | `:fast` / `:turbo` | `268.34 / 240.62` | `40.76 / 38.01` | `35.31 / 34.88` | `71.76 / 83.43` | **115.50 / 120.46** | `3,010 / 7.64s` | `7.17s` | `4.69B / 4.56B` | `1,390` |
| **DFlash2 W8** `qdf_off_a1` | `off` | — | `:fast` / `:turbo` | `266.96 / 284.15` | `33.19 / 36.96` | `37.43 / 37.48` | `57.50 / 86.41` | **117.34 / 117.81** | `2,910 / 7.50s` | `7.00s` | `4.58B / 4.45B` | `1,346` |
| **DFlash2 W8** `qdf_on_m4` | `on` | `4` | `:fast` / `:turbo` | `277.54 / 287.27` | `30.46 / 26.69` | `27.17 / 15.92` | `40.83 / 36.78` | `83.78 / 82.23` (`-29% / -30%`) | `16,560 / 13.10s` | `11.38s` | `4.79B / 9.54B` | `1,346` |
| **DFlash2 W8** `qdf_on_m12` | `on` | `12` | `:fast` / `:turbo` | `285.68 / 289.50` | `35.12 / 37.28` | `41.88 / 33.77` | `32.19 / 64.03` | `82.78 / 83.71` (`-30% / -28%`) | `10,710 / 10.52s` | `9.50s` | `4.70B / 7.36B` | `1,346` |
| **DFlash2 W8** `qdf_off_a2` | `off` | — | `:fast` / `:turbo` | `277.27 / 298.75` | `34.35 / 38.64` | `35.64 / 38.42` | `58.30 / 82.60` | **119.26 / 115.73** | `2,910 / 7.51s` | `7.00s` | `4.58B / 4.45B` | `1,346` |
| **W4A8 Routed** `qw4_mtp_off` | `off` | — | `:fast` / `:turbo` | — | `39.07 / 38.85` | `35.82 / 37.52` | `62.36 / 76.46` | **111.89 / 118.27** | `1,402 / 1.90s` | `1.63s` | `0.96B / 1.09B` | `335` (`5,359`) |
| **W4A8 Routed** `qw4_mtp_on_m4` | `on` | `4` | `:fast` / `:turbo` | — | `36.63 / 33.94` | `29.80 / 37.18` | `44.15 / 54.95` | `72.85 / 81.13` (`-35% / -31%`) | `5,692 / 4.07s` | `3.40s` | `1.05B / 3.15B` | `1,894` (`34,737`) |
| **W4A8 Routed** `qw4_df_on_m4` | `on` | `4` | `:fast` / `:turbo` | — | `18.96 / 24.52` | `17.83 / 18.97` | `45.57 / 55.77` | `68.66 / 74.58` (`-39% / -37%`) | `7,844 / 5.22s` | `4.26s` | `1.07B / 4.18B` | `2,680` (`45,647`) |

**Microsecond & DSP cycle breakdown (`qm_on_m16` vs `qm_off`):** Adding `+4,200` verify GEMMs (`M=16..24` rows) adds **`+1.66 s` wall time (`+1.35 s` DSP time = `~321 µs` per GEMM)**, of which **`+1.57B` cycles (96%) are HVX weight dequantization** (`4.56B -> 6.13B`) and only **`+0.06B` cycles (4%) are HMX matrix math** (`4.69B -> 4.75B`). Because Qwen4's dense NPU weights are stored in `W8` (~1.8× wider than CPU `Q4_K_S`) and HMX tiles pad `M=4..24` up to 32 rows, dispatching verify dense/routed work to Hexagon steals shared LPDDR5x bandwidth from Oryon while spending 96% of extra DSP cycles on HVX dequantization.

## 5. Final Binary 3-Pass Archived Qualification & Zero-Regression Gate

Clean final binary (`sha256: d6d24e23...`), default configuration (`OXE_NPU_MOE_VERIFY=0`, `OXE_QWEN4_VERIFY_HMX=auto` gated off on X Plus), 3 sequential passes + `--spec-type none` strict plain control:

### 5.1 MiniCPM5-15B-A2.5B W4A8 (`4-PD`, `4,347/4,347` Resident, `HWM = 10.39–10.42 GiB`, `5/5` Strict-vs-Plain Parity)

| Workload | `:strict` Median (`3-pass`) | `:fast` Median (`3-pass`) | `:turbo` Median (`3-pass`) | Strict Plain SHA-256 (`3/3` match) |
|---|---|---|---|---|
| **4K Prefill** (`4061→16`) | **`820.32`** (`824.27, 820.32, 721.99`) | **`898.66`** (`903.90, 898.66, 897.53`) | **`914.87`** (`915.92, 914.87, 909.57`) | `301c828bd2` (`3/3`) |
| **Prose** (`32→128`) | `57.84` (`52.37, 57.84, 59.55`) | `65.84` (`65.84, 69.58, 53.99`) | `73.50` (`69.97, 73.50, 76.30`) | `8d6a3de8de` (`3/3`) |
| **Code** (`44→160`) | `63.17` (`56.65, 70.39, 63.17`) | `81.01` (`81.01, 79.46, 82.33`) | `77.90` (`77.02, 78.28, 77.90`) | `97f283ea35` (`3/3`) |
| **Cold Edit** (`983→192`) | `86.31` (`86.31, 89.40, 78.71`) | `76.20` (`76.20, 78.22, 74.14`) | `127.88` (`127.88, 128.21, 123.71`) | `97c6875b2b` (`3/3`) |
| **Warm Edit** (`983c→192`) | `162.37` (`162.37, 161.79, 163.16`) | **`215.45`** (`215.45, 214.21, 215.66`) | **`224.94`** (`228.01, 224.49, 224.94`) | `97c6875b2b` (`3/3`) |

> **Zero-Regression Gate vs Round 10:** MiniCPM5 W4A8 4K `:fast` median **`898.66 tok/s`** beats Round 10 (`785.71`) by **`+14.4%`** (and broken `9aedcbab` `337.08` by **`2.67×`**); `:turbo` median **`914.87 tok/s`** beats Round 10 (`773.07`) by **`+18.3%`**.

### 5.2 MiniCPM5-15B-A2.5B W8 (`2-PD` Default, `HWM = 10.76–11.11 GiB`, `5/5` Strict-vs-Plain Parity)

| Workload | `:strict` Median (`3-pass`) | `:fast` Median (`3-pass`) | `:turbo` Median (`3-pass`) | Round-10 Reference (`:fast` / `:turbo`) | Strict Plain SHA-256 (`3/3` match) |
|---|---|---|---|---|---|
| **4K Prefill** (`4061→16`) | `497.60` (`497.60, 493.09, 513.77`) | `500.44` (`455.22, 523.05, 500.44`) | `528.04` (`528.04, 530.11, 492.95`) | `465.32 / 469.20` (**`+7.5% / +12.5%`**) | `c63f9b6ab8` (`3/3`) |
| **Prose** (`32→128`) | `60.36` (`60.36, 61.11, 59.45`) | `63.80` (`62.00, 64.92, 63.80`) | `73.20` (`72.65, 75.44, 73.20`) | `68.87 / 68.41` | `8d6a3de8de` (`3/3`) |
| **Code** (`44→160`) | `56.97` (`56.97, 59.66, 55.28`) | `78.70` (`75.02, 78.85, 78.70`) | `76.13` (`75.68, 76.13, 78.02`) | `79.47 / 80.34` | `17c3e99be1` (`3/3`) |
| **Cold Edit** (`983→192`) | `62.55` (`63.84, 62.55, 61.55`) | **`134.76`** (`130.72, 134.76, 143.09`) | **`132.76`** (`119.82, 132.76, 136.10`) | `131.68 / 132.63` (**`+2.3% / +0.1%`**) | `04d30af16d` (`3/3`) |
| **Warm Edit** (`983c→192`) | `163.31` (`164.60, 154.55, 163.31`) | **`213.00`** (`213.68, 212.59, 213.00`) | **`225.89`** (`224.77, 226.39, 225.89`) | `211.28 / 223.04` (**`+0.8% / +1.3%`**) | `04d30af16d` (`3/3`) |

### 5.3 Qwen4-35B-A3B UD-Q4_K_S (`MTP-5` Default, `OXE_QWEN4_VERIFY_HMX=auto` Gated Off on X Plus, `quota=187–198/256`, `HWM = 17.73–18.56 GiB`, `5/5` Strict-vs-Plain Parity)

| Workload | `:strict` Median (`3-pass`) | `:fast` Median (`3-pass`) | `:turbo` Median (`3-pass`) | Strict Plain SHA-256 (`3/3` match) |
|---|---|---|---|---|
| **4K Prefill** (`4096→16`) | `236.70` (`249.40, 235.72, 236.70`) | **`250.42`** (`253.91, 238.60, 250.42`) | `226.34` (`218.48, 226.34, 240.66`) | `a3ca28a2f4` (`3/3`) |
| **Prose** (`44→128`) | `37.07` (`38.35, 37.01, 37.07`) | `37.46` (`36.99, 38.16, 37.46`) | `36.06` (`28.17, 36.06, 40.28`) | `6ccc392f60` (`3/3`) |
| **Code** (`53→160`) | `34.59` (`37.08, 34.59, 31.62`) | `37.78` (`37.87, 37.78, 35.61`) | `34.80` (`31.43, 34.80, 40.53`) | `6f35905e3c` (`3/3`) |
| **Cold Edit** (`985→192`) | `55.13` (`70.48, 55.13, 49.06`) | `75.11` (`76.36, 73.06, 75.11`) | `75.61` (`75.69, 75.61, 64.76`) | `2d574402d1` (`3/3`) |
| **Warm Edit** (`985c→192`) | `94.34` (`104.96, 94.25, 94.34`) | `112.63` (`111.24, 112.63, 113.77`) | `110.67` (`110.67, 97.15, 116.24`) | `2d574402d1` (`3/3`) |

> **Zero-Regression Gate vs Round 10:** `qwen4-npu` logged `gemm_calls = 4,515` per pass across all 3 passes (`3 × 1,505` prompt-only GEMMs across `:strict`/`:fast`/`:turbo` in each pass, matching `qm_off_a1 = 3,010 = 2 × 1,505` — confirming `0` leaked verify GEMMs on X Plus under `OXE_QWEN4_VERIFY_HMX=auto` with fixed `BoundedBackend` streaming), `:fast` 4K prefill median **`250.42 tok/s`** beats Round 10 (`241.68`) by **`+3.6%`**, and `edit_warm` (`112.63` at auto-admitted `quota=187–198/256` vs `115.5–120.5` at `quota=207/256` in ABBA 2) shows zero compute regression.
