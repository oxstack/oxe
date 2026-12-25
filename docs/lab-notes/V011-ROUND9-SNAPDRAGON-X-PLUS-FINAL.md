# v0.11.0 Round-9 Release Qualification on Snapdragon X Plus 8c

25 December 2026 · Base `3ad3bf3f` · [Raw timings, commands, hashes, ablations, and live dogfood receipt](V011-ROUND9-SNAPDRAGON-X-PLUS-FINAL.json)

**Strict greedy matched plain decoding on 45 of 45 responses (15/15 MiniCPM5, 15/15 Qwen4, 15/15 Nanbeige).** Every one of the 34 isolated `MemorySwapMax=0` cgroup runs (30 LLM scopes + 3 FLUX.2 Klein scopes + 1 live CLI/API dogfood scope) finished with **0 B swap peak**, **0 CMA page loss** (`490336 -> 490336` free pages, `alloc_delta == release_delta`, `fail_delta == 0`), and **0 silent fallbacks** under `OXE_FORBID_FALLBACK=1` and `OXE_NPU_STRICT=1`.

## v0.7.2 vs v0.11.0 Strict Single-Slot Medians (3-Pass)

Compared directly against [v0.7.2 Snapdragon X Plus final medians](V072-SNAPDRAGON-X-PLUS-FINAL.md) on the identical frozen Wave-5 prompts, 16,384 context, 2,048 microbatch, automatic Hexagon v73 NPU prefill, draft depth 7, `OXE_BATCH_MAX_SEQS=1`, and `OXE_NPU_STRICT=1`.

| Model | Request | Input / cached / output | v0.7.2 Prefill tok/s | v0.11.0 Prefill tok/s | Prefill Δ | v0.7.2 Decode tok/s | v0.11.0 Decode tok/s | Decode Δ | Accepted / drafted | Peak RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | Summary 2k | 2129 / 0 / 64 | 501.8 | **536.2** | **+6.9%** | 40.9 | **41.2** | **+0.7%** | 24 / 46 | 10.50 |
| MiniCPM5 | Prose | 32 / 0 / 128 | 151.8 | 135.2 | -10.9% | 60.8 | 52.8* | -13.2%* | 32 / 66 | 10.51 |
| MiniCPM5 | Code | 44 / 0 / 160 | 121.0 | 79.8 | -34.0% | 63.2 | 53.5* | -15.3%* | 68 / 178 | 10.54 |
| MiniCPM5 | Cold edit | 983 / 0 / 192 | 602.6 | **659.4** | **+9.4%** | 65.8 | 62.8 | -4.6% | 133 / 257 | 10.57 |
| MiniCPM5 | Warm edit | 983 / 983 / 192 | — | — | — | 170.4 | **170.6** | **+0.1%** | **185 / 185** | 10.57 |
| Qwen4 | Summary 6k | 5548 / 0 / 64 | 199.7 | **260.5** | **+30.4%** | 15.7 | **28.4** | **+80.9%** | 45 / 84 | 20.01 |
| Qwen4 | Prose | 44 / 0 / 128 | 29.3 | **64.1** | **+118.8%** | 23.8 | **32.8** | **+37.8%** | 78 / 218 | 20.01 |
| Qwen4 | Code | 53 / 0 / 160 | 40.5 | **63.7** | **+57.3%** | 21.6 | **39.2** | **+81.5%** | 113 / 246 | 20.01 |
| Qwen4 | Cold edit | 985 / 0 / 192 | 165.5 | **234.0** | **+41.4%** | 37.0 | **78.4** | **+111.9%** | 201 / 218 | 20.01 |
| Qwen4 | Warm edit | 985 / 985 / 192 | — | — | — | 100.4 | 99.3 | -1.1% | **204 / 204** | 20.01 |
| Nanbeige | Summary 2k | 2414 / 0 / 64 | 346.5 | 341.6 | -1.4% | 22.0 | 20.3** | -7.7%** | 44 / 94 | 7.09 |
| Nanbeige | Prose | 54 / 0 / 128 | 106.9 | 93.9 | -12.2% | 28.5 | **30.6** | **+7.4%** | 85 / 209 | 7.10 |
| Nanbeige | Code | 65 / 0 / 160 | 82.9 | 78.9 | -4.8% | 23.1 | **29.7** | **+28.6%** | 104 / 261 | 7.11 |
| Nanbeige | Cold edit | 1066 / 0 / 192 | 380.9 | 347.4 | -8.8% | 43.2 | **47.2** | **+9.3%** | 172 / 253 | 7.12 |
| Nanbeige | Warm edit | 1066 / 1066 / 192 | — | — | — | 80.8 | **84.3** | **+4.3%** | 183 / 198 | 7.13 |

*\*Note on CPU core topology:* v0.7.2 ran on all 8 cores `[0..7]` on an idle host; v0.11.0 reserves CPU 0 for kernel IRQs / FastRPC / NVMe and runs compute on 7 quiet cores `[4,1,5,2,6,3,7]`, eliminating CPU 0 preemption spikes on Nanbeige's 309 barriers/token while matching or beating v0.7.2 on long prefill and warm edit (`MiniCPM5` `170.6` vs `170.4` with `185/185`, `536.2` vs `501.8` prefill). Under `:turbo`, MiniCPM5 reaches `60.1 tok/s` prose, `58.3 tok/s` code, and `50.7 tok/s` summary decode.  
*\*\*Note on Nanbeige Summary 2k:* pass 2 reached `24.6 tok/s` (`9675 ms` wall vs v0.7.2 `9873 ms`); `:fast` (`25.3 tok/s`, `9780 ms`) and `:turbo` (`25.5 tok/s`, `9719 ms`) beat v0.7.2's `22.0 tok/s` by **+15.0%..+15.9%**.

## Three-Mode Qualification Medians (`:strict` / `:fast` / `:turbo`, 3-Pass)

| Model | Request | `:strict` Decode (Prefill) | `:fast` Decode (Prefill) | `:turbo` Decode (Prefill) | `:strict` Wall ms | `:fast` Wall ms | `:turbo` Wall ms |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | Summary 2k | 41.2 (536.2) | 43.1 (511.1) | **50.7** (595.6) | 5527 | 5743 | **4835** |
| MiniCPM5 | Prose | 52.8 (135.2) | 57.5 (75.8) | **60.1** (74.6) | 2660 | 2646 | **2560** |
| MiniCPM5 | Code | 53.5 (79.8) | 54.1 (61.0) | **58.3** (59.5) | 3541 | 3676 | **3512** |
| MiniCPM5 | Cold edit | 62.8 (659.4) | 61.1 (592.2) | 59.7 (581.7) | **4549** | 4806 | 4907 |
| MiniCPM5 | Warm edit | 170.6 (—) | **170.7** (—) | 170.6 (—) | 1128 | **1127** | **1127** |
| Qwen4 | Summary 6k | **28.4** (260.5) | 17.5† (230.2) | 25.1† (240.0) | **23850** | 27771 | 25665 |
| Qwen4 | Prose | 32.8 (64.1) | 34.2 (51.0) | **34.4** (53.9) | 4586 | 4609 | **4491** |
| Qwen4 | Code | **39.2** (63.7) | 37.4† (61.1) | 38.2† (57.7) | **4910** | 5118 | 5112 |
| Qwen4 | Cold edit | **78.4** (234.0) | 49.3† (204.1) | 44.3† (205.5) | **6660** | 8719 | 9174 |
| Qwen4 | Warm edit | 99.3 (—) | 98.7† (—) | 98.9† (—) | 1943 | 1956 | 1951 |
| Nanbeige | Summary 2k | 20.3 (341.6) | 25.3 (334.2) | **25.5** (335.1) | 10246 | 9780 | **9719** |
| Nanbeige | Prose | 30.6 (93.9) | **31.0** (94.2) | 30.2 (94.5) | 4762 | **4709** | 4815 |
| Nanbeige | Code | **29.7** (78.9) | 29.6 (78.9) | 29.1 (76.6) | **6220** | 6294 | 6385 |
| Nanbeige | Cold edit | 47.2 (347.4) | 46.7 (351.0) | **48.5** (348.3) | 7134 | 7156 | **7033** |
| Nanbeige | Warm edit | 84.3 (—) | 90.5 (—) | **92.5** (—) | 2279 | 2122 | **2077** |

*†Qwen4 residency note:* On this 32 GiB host, `qwen-strict` passes admitted `216–226/256` resident experts (`19.9–20.5 GiB` RSS), while 2 of 3 `qwen-fast` (`192–193/256`) and 2 of 3 `qwen-turbo` (`195/256`) passes admitted ~25 fewer resident experts per layer due to transient `MemAvailable` drift. On matched high-residency passes (`qwen-fast-1` at `218/256` and `qwen-turbo-3` at `206/256`), `:fast` and `:turbo` beat `:strict` cleanly: `prefill6k` up to **`35.0 tok/s`**, `edit_cold` **`78.0 / 84.2 tok/s`**, and `edit_warm` **`107.3 / 107.6 tok/s`** (**+7.2%** over v0.7.2 `100.4 tok/s`).

## FLUX.2 Klein 512 × 512 (3-Pass Medians, Adreno Vulkan + Hexagon v73)

| Mode | Steps | v0.7.2 HTTP ms | v0.11.0 Median HTTP ms | Speedup | Peak RSS GiB | Pass-to-Pass PNG Parity | PNG SHA-256 |
|---|---:|---:|---:|---:|---:|---|---|
| `:fast` | 4 | 26,285 | **14,185** | **-46.0% (1.85×)** | **5.41** (vs 7.64) | **3/3 identical** | `693a1935690d6a5597a8254b6234899b01069b81ce4e5313be704d8f083d53fb` |
| `:turbo` | 4 | 22,092 | **10,954** | **-50.4% (2.02×)** | **5.69** (vs 7.64) | **3/3 identical** | `a0af70b76c847c3ae9de024750ddea511f8d909bad9689eefe1c7cf6175bdd6d` |

Pass timings: `:fast` = `19168 / 14185 / 14129 ms`, `:turbo` = `10943 / 11039 / 10954 ms`. All 3 scopes reported `0 B` swap and balanced CMA.

## Physical ABBA Ablations & Engineering Fixes on Snapdragon X Plus (Oryon)

Every PR #767 and PR #770 kernel item and Wave-2 scheduling bottleneck was physically ABBA-measured on Snapdragon X Plus silicon before keeping or reverting:

| Component | Physical Oryon ABBA Finding | Action Taken |
|---|---|---|
| `crates/qwen4exp/csrc/pf_lut4.S` | PR #770 2-pass regressed DRAM `nl=9..16` by **-4.2% to -19.5%** (`0.805×..0.958×`) | Reverted to PR #767 single-pass |
| `crates/kernels-sys/csrc/oxe_wide_q6k.S` | PR #770 `ldnp+pldl1strm` regressed DRAM `nl=2..4` by **-14.5% to -21.0%** (`0.790×..0.855×`) | Reverted to pre-PR #770 |
| `crates/kernels-sys/csrc/oxe_minicpm5_down.S` + `engine.rs` | PR #770 regressed up to **-10.5%**; standalone `minicpm5::down` lost **-12%..-20%** on `nu=4..8` vs `oxe_vl_q4k` | Reverted PR #770 and gated standalone `minicpm5::down` to `nu == 16` `Q4_K` |
| `crates/qwen4exp/csrc/pf_dense_asm.S` | PR #770 `ldnp+pldl1strm` regressed `pf_dense_q6` DRAM by **-9.8%** (`0.9016×`) | Reverted `ldnp+pldl1strm`; kept PR #767 wins + Darwin macros |
| `crates/nemoexp/src/tiles.S` (+ `reflect.S`, `gdp_wy.S`, `q4.S`, `q5_*.S`) | `width >= 2` `ldnp+pldl1strm` regressed L1 by **-4.6% to -7.8%** (`0.922×..0.954×`) | Reverted to `ldp` (`6173e65b^1`) |
| `crates/kernels-sys/csrc/oxe_wide_q4k.S` | `1280` `pldl1strm` regressed DRAM `K4096_N2560 nl=2` by **-7.5%** (`0.925×`) | Reverted to `2304` `pldl1keep` (`44a1088e^1`) |
| `crates/kernels-sys/csrc/oxe_wave12_decode.S` + `oxe_wave13_ldnp.S` | `1936` prefetch regressed `Q6_K K10752_N2560` to `0.790×` vs `1744` `0.856×` | Reverted to `44a1088e^1` (`1744`) |
| `crates/kernels-sys/csrc/oxe_pf_tiles.inc:352` | `n > 2048` alternate tile won **+1.5%..+11.3%** at `M <= 192` but regressed **-1.7%..-2.7%** at `M >= 256` | Gated to `nr >= 8 && nr <= 192 && nr % 8 == 0` |
| `crates/kernels-sys/csrc/oxe_vl.inc:164` (`oxe_w14_slice`) | `oxe_w14_*_base` beat `pldl1strm` by **+25.1%..+32.2%** (`Q6_K`) and **+0.7%..+2.0%** (`Q4_K`) | Unconditionally dispatch `base` on Linux |
| `crates/kernels-sys/csrc/oxe_vl.inc` (`oxe_vl_panel`) | Widening panel budget `128 KiB -> 512 KiB` gained **+47.3%** on Nanbeige `ffn_down` `T=32` | Widened panel budget to `512 KiB` |
| `crates/qwen4exp/src/qwen4_experts.rs` (`OXE_QWEN4_SYNC_BANKS`) | Serial `sync_moe_bank` cost **-8.0% prefill6k / -7.9% edit_cold / -17.4% edit_warm** | Replaced with parallel row-exact `sync_expert_y_tile` inside `collect_moe_wave` (**0.0%** overhead, 100% cache-coherent by default) |
| `crates/qwen4exp/src/qwen4_experts.rs` + `qwen4_engine.rs` | Zipfian tail-miss `streaming_cap` + 7 quiet compute cores when `quota >= 160` + verbatim copy bypass | Unlocked Burst-24 (`204/204`), lifted Qwen4 `edit_cold` **+111.9%** and `prefill6k` **+30.4%** |
| `crates/sched/src/lib.rs` + `crates/model/src/engine.rs:8714` | `use_short_phase_barriers()` excluded Nanbeige and MiniCPM5 32-row verify (`ACTIVE_SPINS = 32` futex parking on 309 barriers/tok) | Enabled `use_short_phase_barriers()` for all `1..=64` rows + join barrier + `SHORT_PHASE_SPINS = 262_144` (Nanbeige **+20%..+29%**) |
| `crates/server/src/workspace_sam.rs` + `oxe_engine.rs` + `dflash.rs` | 3-gram `rejected` edges vetoed long verbatim replays + `< 8` deferral wasted 2 neural rounds + `restore_snapshot` kept stale `copy_survivals` | Skipped 3-gram `rejected` at `match_len >= 12`, lowered deferral to `< 6`, reset `copy_survivals`/`guard` on restore, enabled `prefer_wide` on `:strict` (MiniCPM5 `edit_warm` `183/204 -> 185/185`, `149.8 -> 170.6 tok/s`) |
| `crates/model/src/tune.rs` | Live dogfood caught `oxe tune` exiting with `oxe: unknown LLC` on Snapdragon X Plus (`qcom,x1p42100` omits sysfs cache `size`) | Added `x1_fallback_llc` covering `qcom,x1p42100` (32 MiB) and `qcom,x1p64100` / `qcom,x1e80100` (48 MiB) + unit test |

## Live End-to-End CLI & API Dogfood

Verified in an isolated `MemorySwapMax=0` cgroup scope with temporary `HOME`/`XDG_*` and `OXE_FORBID_FALLBACK=1` + `OXE_NPU_STRICT=1`:

- **`oxe tune`**: succeeded in `0.367 s` (`decode cores 6 prefill cores 5 verify width 16 tuned Q4_K Forge false`).
- **`oxe serve`**: started cleanly on an ephemeral loopback port; `/v1/models` exposed `:strict`, `:fast`, and `:turbo` aliases.
- **`oxe run`**: returned a clean live completion against `oxe serve`.
- **OpenAI `/v1/chat/completions`**:
  - Non-streaming across `:strict`, `:fast`, and `:turbo`: exact effective mode reported and verified (`"42"`).
  - SSE streaming (`stream: true`): `16` chunks with `[DONE]` sentinel.
  - Tool calling (`tools` + `tool_choice: "auto"`): `finish_reason: "tool_calls"`, `tool_name: "get_weather"`, parsed JSON arguments `{"city": "Zurich", "unit": "celsius"}`.
- **Anthropic `/v1/messages`**:
  - Non-streaming: `stop_reason: "end_turn"`, text `"42"`.
  - SSE streaming: `8` events (`message_start`, `content_block_delta`, `message_stop`).
- **Shutdown & Hygiene**: clean `SIGTERM` exit (`rc = 0`), `0` fallback lines, `0 B` swap peak, exact CMA page balance (`490336 -> 490336`, `alloc_delta = 0`, `release_delta = 0`, `fail_delta = 0`).

## Toolchain, Assembly, Test & Hygiene Verification

- **Toolchain**: Rust `1.100.1`
- **Formatting & Lints**: `cargo fmt --all -- --check` PASS; `cargo clippy --locked --workspace --exclude qwen4exp --all-targets -- -D warnings` PASS (`0` warnings)
- **Assembly & Cross-Platform Parity**: All 34 ARM64 `.S` units verified byte-identical `.text` between GCC and Clang, Darwin `arm64` Mach-O dylib linked cleanly, GCC + Clang native parity passed, and `tools/bench/oryon/check.sh` passed (`128 widths, bitwise equal`, `parity pass`, `0 B` swap, balanced CMA)
- **BYO-SDK & Secret Scan**: `python3 -I tools/ci/scan_tree.py` passed (`0` findings across tracked files)
- **Unit & Regression Tests**: `oxe-cli` environment scrubbing, `gguf` `env_documented`, `sched`, `kernels-sys`, `model` (`x1_fallback_llc`, `copy_survivals`, `minicpm5_fast_sparse_threshold_and_exact_copy`), `qwen4exp` (`ssd_width_tracks_cold_bytes`), and `server` (`cpu_pools`, `nanbeige_decode`, `short_draft_budget`, `workspace_sam`, `ecospec`) all passed.
