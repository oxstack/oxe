# oxe

High-throughput CPU + Hexagon NPU inference for large mixture-of-experts GGUF models on
Snapdragon X laptops and mini-PCs under Linux (aarch64), including native `Qwen4-35B-A3B` and
Flash SSD-streamed MoE execution.

## Snapdragon X `v0.5.10` Performance — `llama.cpp` vs `oxe` Strict (Lossless) vs `oxe :fast`

Apples-to-apples benchmark on the **exact same machine, exact same GGUF files, exact same prompts, and exact same memory cgroup** (`MemorySwapMax=0`, `--ctx-size 16384`, `--ubatch-size 2048`, `temperature=0`, `enable_thinking=false`) on a **~$600 Lenovo IdeaCentre Mini** *(8-core Snapdragon X Plus `X1P42100`, 32 GiB unified RAM, Linux aarch64, SCMI MEMLAT active; 12-core Snapdragon X Elite `Yoga Slim 7x` numbers coming next)*:
- **Baseline (`llama.cpp`)**: upstream `ggml-org/llama.cpp` (`a4b2f3b`, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` -> `-mcpu=oryon-1+dotprod+i8mm`, `-t 8 -tb 8 -c 16384 -ub 2048 --jinja`).
- **`oxe v0.5.10` Strict *(Default — 100% Lossless)***: Wave 7 Hexagon v73 HMX NPU + Wave 3 Adreno Vulkan `vk_attn` + Hybrid GPU/CPU KV-head split + lossless `Tree-DFlash2`/`Tree-DSpark` + `SAM-15` + `WorkspaceSam` + `Ouroboros`.
- **`oxe v0.5.10 :fast` *(Opt-in Side-by-Side, 0 ms switch / 0 B extra RAM)***: served simultaneously on the **same loaded `oxe-server` process** (`<model>` + `<model>:fast`, zero reload, strict `fast_taint_pos` KV isolation), adding L1 relaxed speculative acceptance (`delta=0.20`, special-token locked on EOG/EOS/`<|im_end|>`/`<think>`/`<tool_call>`) and dynamic MoE tail-expert pruning (`tau=0.035`).

| Model & Quant | Workload | **`llama.cpp`** *(upstream `a4b2f3b`)* | **`oxe` Strict** *(100% lossless default)* | **`oxe :fast`** *(zero-reload near-lossless)* | Speedup vs `llama.cpp` *(Strict / `:fast`)* |
|---|---|---:|---:|---:|---:|
| **`Qwen4-35B-A3B`**<br>`UD-Q4_K_S` + `DFlash2`<br>*(35B MoE, 3B active; load: `20.6s → 4.5s`)* | **5.5K Prefill** *(TTFT)* | **55.8 tok/s** *(99.5s)* | **246.0 tok/s** *(22.5s; 1-sess peak **358.9**)* | **246.0 tok/s** *(strict prefill)* | **4.41×** *(peak **6.43×**)* |
| | **1K Edit Prefill** | **70.2 tok/s** | **207.5 tok/s** | **213.2 tok/s** | **2.96× – 3.04×** |
| | **5.5K Context Decode** | **17.7 tok/s** | **26.4 tok/s** | **42.0 tok/s** | **1.49× / 2.37×** |
| | **Prose Decode** | **20.1 tok/s** | **32.5 tok/s** | **39.2 tok/s** | **1.62× / 1.95×** |
| | **Code Decode** | **22.5 tok/s** | **36.2 tok/s** | **43.6 tok/s** | **1.61× / 1.94×** |
| | **Code-Edit Decode** *(cold / warm)* | **16.6 tok/s** | **78.9 / 102.2 tok/s** *(exact SHA)* | **87.5 / 102.7 tok/s** *(exact SHA)* | **4.75×–6.16× / 5.27×–6.19×** |
| **`MiniCPM5-15B-A2.5B`**<br>`Q4_K_M` + `DSpark`<br>*(15B MoE, 2.5B active; 5/5 bit-exact SHA)* | **2.1K Prefill** *(TTFT)* | **122.7 tok/s** *(17.4s)* | **415.1 tok/s** *(5.1s)* | **415.1 tok/s** *(strict prefill)* | **3.38×** |
| | **1K Edit Prefill** | **134.3 tok/s** | **432.2 tok/s** | **427.1 tok/s** | **3.22×** |
| | **Prose Decode** | **47.6 tok/s** | **63.9 tok/s** *(exact)* | **72.7 tok/s** | **1.34× / 1.53×** |
| | **Code Decode** | **47.8 tok/s** | **60.7 tok/s** *(exact)* | **68.6 tok/s** | **1.27× / 1.44×** |
| | **Code-Edit Decode** *(cold / warm)* | **29.1 tok/s** | **80.6 / 137.2 tok/s** *(exact)* | **99.0 / 142.6 tok/s** | **2.77×–4.71× / 3.40×–4.90×** |
| **`Nanbeige4.3-3B`**<br>`Q6_K` + `DFlash2`<br>*(3B looped 44L dense; 5/5 bit-exact SHA)* | **2.4K Prefill** *(TTFT)* | **71.1 tok/s** *(33.9s)* | **258.1 tok/s** *(9.3s)* | **257.8 tok/s** *(strict prefill)* | **3.63×** |
| | **1K Edit Prefill** | **80.5 tok/s** | **387.2 tok/s** | **385.1 tok/s** | **4.81×** |
| | **2.4K Context Decode** | **5.9 tok/s** | **23.4 tok/s** *(exact)* | **23.9 tok/s** *(exact)* | **3.97× / 4.05×** |
| | **Prose Decode** | **14.9 tok/s** | **19.9 – 31.2 tok/s** *(exact)* | **31.8 tok/s** | **1.34×–2.09× / 2.13×** |
| | **Code Decode** | **14.8 tok/s** | **28.7 tok/s** *(exact)* | **30.7 tok/s** | **1.94× / 2.07×** |
| | **Code-Edit Decode** *(cold / warm)* | **10.2 tok/s** | **40.5 / 63.2 tok/s** *(exact)* | **44.3 / 54.1 tok/s** | **3.97×–6.20× / 4.34×–5.30×** |

> **Zero-reload side-by-side `strict` + `:fast` serving (`v0.5.10`):**
> Add `fast_mode = true` to any model entry in `~/.config/oxe/models.toml` (or pass `--fast-alias <name>:fast` to `oxe-server`) to publish **both** `<model>` (100% strictly lossless default) and `<model>:fast` (near-lossless fast mode) in `/v1/models` from the **same resident process with 0 ms switch latency and 0 B extra RAM**. You can also toggle per request via HTTP header `X-Oxe-Mode: fast` or JSON `"oxe_fast": true`. Prompt prefill always runs strictly, special/control tokens (`EOS`/`EOG`, `<|im_end|>`, `<think>`, `<tool_call>`) remain strictly locked (`delta = 0`), and `fast_taint_pos` KV isolation guarantees that switching back from `:fast` to `strict` reuses 100% of the strict prompt KV while rewinding any fast-decoded suffix so strict output stays bit-exact.

> **Recommended standard lossless setup (Hexagon NPU + Adreno GPU + Lossless Speculation):**
> 1. **One-command BYO-SDK Hexagon NPU activation** (downloads Qualcomm's official Hexagon SDK 6.7.0.0 after you confirm Qualcomm's license, compiles our MIT `npu/oxn/dsp/` kernel locally into `liboxn_skel_v73.so`, and installs it — no Qualcomm files are ever redistributed by `oxe`):
>    ```sh
>    tools/setup-hexagon-npu.sh --download
>    # Or, if you already unpacked the Qualcomm Hexagon SDK locally:
>    tools/setup-hexagon-npu.sh --sdk /path/to/Hexagon_SDK
>    ```
>    *(Optional reversible Linux perf tuner for full Adreno + Oryon clocks: `sudo tools/snapdragon-perf-tune.sh --apply`.)*
> 2. **Place the companion draft GGUF next to your model** (auto-discovered — or pass `--draft-model`):
>    - **`Qwen4-35B-A3B` (`UD-Q4_K_S`)**: pair with `Qwen4-35B-A3B-DFlash2-BF16.gguf` (`Tree-DFlash2 + SAM-15 + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered, skips `blk.40` MTP to save ~593 MiB RAM) + `--oxe-npu-prefill device --ubatch-size 2048`.
>    - **`MiniCPM5-15B-A2.5B` (`Q4_K_M`)**: pair with `MiniCPM5-15B-A2.5B-DSpark.gguf` (`Tree-DSpark + SAM-15 + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 2048` *(Adreno Vulkan `vk_attn` auto-enabled by default!)*.
>    - **`Nanbeige4.3-3B` (`Q6_K`)**: pair with `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` (native `DFlash2 + SAM + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 2048` *(Adreno `vk_attn` Wave 3 `Q8 GQA=6` + Hybrid GPU/CPU KV-head split auto-enabled!)*.
>
> *(The public `linux-aarch64` release tarball ships with `--oxe-npu-prefill device` host support and auto-detected Adreno Vulkan attention already compiled in, and also works CPU-only out of the box if you skip NPU activation. See [step-by-step NPU setup](#replicating-qwen4-35b-a3b--memlat--hexagon-npu-prefill-on-snapdragon-x) below.)*

**What's new in `oxe v0.5.10` (Zero-Reload Side-by-Side `strict` + `:fast` Serving, Strictly-Lossless Hybrid GPU+CPU KV-Head Split Prefill & Upstream `llama.cpp` Benchmark):**
- **Zero-Reload Side-by-Side `<model>` + `<model>:fast` Serving & `fast_taint_pos` KV Isolation (`crates/server/`, `crates/oxe-cli/`, `crates/supervisor/`)**: `--fast-alias NAME` on `oxe-server`, `fast_mode = true` / `fast_alias` in `models.toml`, zero-restart alias routing in `oxe serve` and `oxe-supervisor`, per-request `X-Oxe-Mode: fast` / `"oxe_fast": true` overrides, `"mode": "strict"|"fast"` in `timings`, and `fast_taint_pos` KV + `StateStore`/`PrefixStore` isolation so switching `:fast → strict` reuses 100% of strict prompt KV while keeping strict output bit-exact.
- **Near-Lossless `:fast` Decode/Verify Levers (`crates/qwen4exp/`, `crates/model/`, `crates/server/`)**: zero-overhead L1 `cand_val` relaxed speculative acceptance (`delta = 0.20`) synchronized with Two-Wave Conditional `Head` and special-token locking (EOG/EOS, `<|im_end|>`, `<think>`, `<tool_call>`), isolated strict/fast `SpecCostModel` & `DFlash2Model` calibration EMAs, and dynamic decode/verify MoE router weight-threshold pruning (`tau = 0.035`, floors `6/8` Qwen4 / `10/16` MiniCPM5, NaN-safe combine guards) — lifting **Qwen4** to **`39.2` prose / `43.6` code / `42.0` 5.5K / `87.5–102.7` edit tok/s**, **MiniCPM5** to **`72.7` prose / `68.6` code / `99.0–142.6` edit tok/s**, and **Nanbeige** to **`31.8` prose / `30.7` code / `44.3` edit tok/s** with zero reload and zero extra RAM!
- **Strictly-Lossless Hybrid Adreno GPU + Oryon CPU KV-Head Split Prefill (`crates/model/src/engine/prefill.rs`)**: dispatches disjoint KV-head ranges concurrently (`5 GPU + 3 CPU` on 8c / `4 + 4` on 12c for `Nanbeige`, `1 GPU + 1 CPU` for `MiniCPM5` single-batch) across Adreno Vulkan `vk_attn` and Oryon CPU tiled attention with `0` bit mismatches (`cos = 0.99999997` / `0.99999956`) — lifting **Nanbeige** strict 2.4K prefill **`+14.9%`** (`224.7 → 258.1 tok/s`, **`3.63×`** vs `llama.cpp`!) and 1K edit prefill to **`387.2 tok/s`** (**`4.81×`** vs `llama.cpp`!) with **5/5 bit-exact SHA-256**!

**Previously in `oxe v0.5.9` (Wave 3 Adreno `Q8_DP4A_GQA6` (`14.25 KiB` LDS), `pf_layer_dual` `uB-Attn || uA-FFN` Overlap, 24-Wave Interleaved MoE, Qwen4 `T=9..16` Verify Fix & `C=64` GDN, Split `noinline` Large-K `oxe_vl` & `T=5..8` Two-Wave `Head`):**
- **Wave 3 Adreno Vulkan `VK_ATTN_Q8_DP4A_GQA6_SPV` (`crates/model/src/vk_attn.rs`)**: 2-pass Q14 `OpSUDotAccSat` pre-quant + `14.25 KiB <= 16 KiB` LDS (`2 WG/SP`, `0` register spills, zero head padding, `cos = 1.00000000`) cuts Nanbeige `Q8 GQA=6` GPU attention **`1.63×`** (`128.8 → 78.8 ms`, even `1.27×` faster than FP16!) and MiniCPM5 `Q8 GQA=8/16` **`1.21×`**, plus adds bit-exact KV-head range split API (`mt_prepare_head_range`).
- **DualPipe `uB-Attn || uA-FFN` Reorder + 24-Wave Interleaved MoE (`crates/model/src/engine/prefill.rs`, `npu_prefill.rs`)**: moved `uA` FFN (`Dense` & `Moe`) before `mt_wait(1)` so Hexagon HMX overlaps Adreno `uB` attention (eliminating the `1.75 s` MiniCPM5 / `1.4–2.0 s` Nanbeige idle bubble!), added causal-balanced `dual_na` (`1280/768` Nanbeige, `1152/896` MiniCPM5), raised `MAX_MOE_WAVES: 16 → 24` with interleaved CPU cold experts, fixed `dense_dual_fits` (`lm_head` exclusion), and gated slow `dense_q6k_plan` behind opt-in `OXE_NPU_DENSE_Q6K_MOE=1` — skyrocketing **MiniCPM5 2K prefill `+30.3%`** (`313.7 → 408.7 tok/s`), **Nanbeige 2.4K prefill `+47.6%`** (`152.2 → 224.7 tok/s`), and **Nanbeige 1K edit prefill `+70.5%`** (`217.3 → 370.4 tok/s`)!
- **Qwen4 `T=9..16` Verify Fast Path Fix, `92%` MoE Overlap, `C=64` GDN & `Qwen4VkQsa` v2 (`crates/qwen4exp/`)**: widened `qwen4_experts.rs` L1-fused verify & Mid-Verify Lane Drop from `<= 8` to `<= 16` (`SAM-15` / 2-block), raised `plan_moe_waves` `pct: 85 → 92%` for zero-copy hot experts, added `T=5..8` Two-Wave Conditional `Head` + `C=64` `fg_gdn_chunked_head_128` (`4x16` outer-product Gram + persistent `S_T`), and upgraded opt-in `Qwen4VkQsa` with `4.1×` parallel `build_union_4`, per-layer `KvSyncCache[10]`, and zero-copy `Q`/`Out`.
- **Split `noinline` Large-K `oxe_vl` Hoist, `nu=5..8` MoE Fix, `T=5..8` Two-Wave `Head` & `DsparkGuard` v2 (`crates/kernels-sys/`, `crates/model/`, `crates/server/`)**: split `oxe_vl_q4k` (`MAX_PRE_NB=64`) and `oxe_vl_q80` (`MAX_PRE_NB=384`) into `noinline` large-K helpers (0 stack bloat on `nb <= 16`, eliminating 1.6M wasted packs/draft on Nanbeige/Qwen4/MiniCPM5 drafters!), stopped `nu=5..8` MoE token-half double-DRAM reads, extended Two-Wave Conditional `Head` to `T=5..8` (`4+4`), tuned `DsparkGuard` (`LOW_STREAK_TRIGGER: 6 → 3`, also wired into `Qwen4Engine`), and defaulted BF16 `DFlash2Quant` to mixed MSE-`Q4_K` — pushing **MiniCPM5** `prose`/`code` above plain (`62.7 / 61.8`, `133.1` warm edit), **Nanbeige** to `26.4` 2.4K / `29.8` prose / `63.7` warm edit (**10/10 bit-exact SHA-256**!), and **Qwen4** to `41.7` code / `102.7` warm edit!

**Previously in `oxe v0.5.8` (Wave 7 Hexagon v73 DSP, Wave 2 Adreno `vk_attn`, Qwen4 4-Session Staging Diet & 400–640 Zero-Copy Hot Experts, GGUF Tokenizer-Filtered 100%-ASCII Hot Vocabs & Qwen4 Two-Wave Head):**
- **Wave 7 Hexagon v73 DSP Microkernel & Large-K Native Quant Tiling (`npu/oxn/dsp/`, `crates/model/src/npu_prefill.rs`)**: packed `[d*sc, dmin*mn]` HVX `Q4_K` (`0` spills) & hoisted `Q5_K` scales (`+13.6–15.5%` faster in `hexagon-sim`), eliminated all `20` `vmemu` unaligned loads in `Q6_K` (`-35.7%` VTCM loads, bit-exact across all 8 alignments), raised `oxn_moe_ffn.c` `C_gu: 4 → 8` (halving Gate/Up barriers on MiniCPM5 & Qwen4), added `kc_max=4096` K-tiling (`ffn_down` `3 × 3584` & `attn_output` `2 × 3072` in 1 `OXN_OP_BATCH` ioctl) + format-weighted `cb_outer` cost model — lifting Qwen4 5.5K prefill to **`358.9 tok/s`** and MiniCPM5 2K prefill to **`313.7 tok/s`** (`+11.2%`)!
- **Wave 2 Adreno Vulkan `vk_attn` (`crates/model/src/vk_attn.rs`, `engine/prefill.rs`, `engine.rs`)**: new native `GQA=6` (`1.69×` faster on live Adreno X1-45: `217.5 → 128.6 ms`, `cos = 1.00000000`, `LDS <= 16 KiB`, 0 spills) and 2-WG/SP `GQA=8/16` (`1.25×` faster: `81.9 → 65.3 ms`, `cos = 1.00000000`) FP32 shaders, cached zero-copy `VK_EXT_external_memory_host` `mt_*`/`mt_verify_*` handles with dynamic `2048` verify cutoff, and NEON-vectorized `mt_verify_merge_f16_vt`.
- **Qwen4 Multi-Session Staging Diet (`208 → 104 MiB/PD`), Fused `x+y+d` Po2 Slot, Per-Session `hot_n[s]` & `[1, 4, 3]` Auto-Expansion (`crates/qwen4exp/src/`)**: consolidated multi-session MoE `x+y+d` into a single strict Po2 `16 MiB` slot (`32 MiB` `w` on `ns >= 4`), removed the cross-session `min_s` hot-tier clamp, and added `os_floor` swap-headroom hardening — unlocking **`400` zero-copy hot experts (`10/layer`)** on 1-session boots and up to **`640` zero-copy hot experts (`13–17/layer`, `16×` more!)** on fragmented multi-session Purwa boots with zero OOMs!
- **Speculative Turbo v2 (`crates/model/src/dflash.rs`, `crates/qwen4exp/csrc/flash_graph.cpp`, `crates/server/src/qwen4_engine.rs`)**:
  - Fixed live DSpark Block-2 KV-read bug (`dflash.rs:3084`) and `DFlash2Driver::rewind` double-`commit_tree` panic (`dflash.rs:14944`), jumping MiniCPM5 `edit` to **`89.6–101.7 tok/s` cold / `130.3 tok/s` warm (`2.49×`, 4/4 bit-exact SHA-256)**!
  - Added `< 5 ms` GGUF tokenizer-filtered **100%-ASCII hot vocab cores** (`36,864+2,048dyn` for DFlash2, `48,128+2,048dyn` opt-in for DSpark, with automatic CJK `auto_widen`), calibrated `DsparkGuard` (`RATIO_THRESH=0.985` + `DFlash2Driver` guard), fixed Nanbeige's dense `SpecCostModel` prior (`c_tok = 16.9 ms/tok`), and added Qwen4 Two-Wave Conditional `Head` + cost-gated 2-block chaining — lifting **Nanbeige** `prose` **`23.9 → 29.8 tok/s` (`+24.7%`)**, `code` **`23.7 → 29.8 tok/s` (`+25.7%`)**, `edit` **`39.7 tok/s` (`2.45×`, 5/5 bit-exact SHA-256!)**, and **Qwen4** 6K decode to **`37.2 tok/s` (`1.91×`, exact!)**!

**Previously in `oxe v0.5.7` (Wave 6 Hexagon v73 DSP, DualPipe Default for MiniCPM5/Nanbeige, 16-Wave MoE Offload, Qwen4 `Q8_0` 1-Lane + L2 Strip-Mining & `oxe_vl_q6k` `qh`-Pairing):**
- **Wave 6 Hexagon v73 DSP Microkernel (`npu/oxn/dsp/`)**: inter-stage & inter-expert step-0 HVX dequant overlap during `s == n_steps - 1` HMX (`Gate → Up → Down → next Gate` reusing idle `wbuf[w_slot ^ 1]` with zero extra VTCM), lockstep dual-issue `Vqf32` SwiGLU (`0` HVX spills), Q6_K `v_d_sc` precompute (`-128` `vmpyi`/superblock), chunked work-stealing in `oxn_moe_ffn.c` & `oxn_gemm.c`, `OXN_W8A8` safe 3-pass 24-bit opt-in (`r64_cap_lim: 12 → 16`, `two_pass=false`), and `MAX_SLOTS - 1` reservation so hot-expert slabs never starve `OXN_OP_BATCH` — lifting Qwen4 warm `edit` **`92.6 → 100.5 tok/s` (`+8.5%`)**, MiniCPM5 2K prefill **`247 → 288.8 tok/s` (`+16.8%`)**, and Nanbeige 2K prefill **`130.7 → 154.4 tok/s` (`+18.1%`)**!
- **16-Wave MiniCPM5 HMX MoE + Auto DualPipe for MiniCPM5 (`n >= 1536`) & Pure-Dense Nanbeige (`crates/model/src/engine/prefill.rs`, `npu_prefill.rs`)**: raised `MAX_MOE_WAVES: 3 → 16` with `continue` skip-to-fit wave packing (**`1,580 → 7,342–10,398` HMX MoE experts** with `775–931` zero-copy hits per run!), defaulted `OXE_DUAL_MICROBATCH` ON (`n >= 1536` for MiniCPM5 keeping 1K edit prefill at **`435.0 tok/s`**, `n >= 512` for Nanbeige lifting 1K edit prefill to **`217.6 tok/s`** and 2K to **`154.4 tok/s`**), and upgraded non-MoE staging to strict Po2 `32 MiB`!
- **CPU Decode Roofline (`crates/qwen4exp/csrc/`, `crates/kernels-sys/csrc/oxe_vl_q6k.inc`, `crates/model/src/engine.rs`)**: unblocked `Q8_0`/`Q5_K` 1-lane dispatch + `T=9..16` outer L2 strip-mining in Qwen4 `flash_fuse_ffn.inc`/`flash_fuse_hc.inc` + L1 `strip_buf` with `stnp` writeback in `repack_mm_op` (lifting Qwen4 `code` to **`44.2 tok/s` (`1.62×`)** and 6K decode to **`28.1–31.0 tok/s` (`1.28×–1.31×`)**), added `qh`-slice pairing + `MAX_PRE_NB=48` in `oxe_vl_q6k.inc` (lifting Nanbeige 2K decode **`+27.9%`** to **`22.9 tok/s` (`2.26×`)** and `prose` to **`23.9–24.4 tok/s`**), and added Two-Wave Conditional `Head` (`T=9..16`) in `engine.rs`!
- **Speculative Turbo Upgrades (`crates/model/src/dflash.rs`)**: MSE-optimal `Q4_K` quantizer (`-31.7%` outlier MSE, opt-in `OXE_DSPARK_QUANT=q4_k` / `OXE_DFLASH2_QUANT=q4_k` for 16 GiB RAM savings), adaptive `48K+2K` hot vocab (`OXE_DSPARK_DRAFT_VOCAB=auto`), `SpecCostModel::reset_session()`, branching-tree projection in `observe_verify_tree`, piecewise Block-2 cost attribution, MoE 2-block economic gate, and `DsparkGuard` skip-draft hysteresis (keeping live-verified `Q8_0` / full-vocab defaults for maximum acceptance and **4/4 bit-exact SHA-256** on MiniCPM5 & Nanbeige).

**Previously in `oxe v0.5.6` (Zero-Reboot Multi-Session `OXN_OP_RESMODE` + Per-Session Qwen4 HMX MoE, Zero-Copy MiniCPM5 Hot Experts, Bit-Exact GQA Tiled Verify, DSpark BOS-Window Fix & Qwen4 Exact 2D Tree-DP):**
- **Multi-Session `OXN_OP_RESMODE` `HOLD` Handoff + Per-Session Qwen4 HMX MoE (`oxn`, `qwen4exp`, `model`)**: exposed `oxn_host_set_resmode` (`OXN_OP_RESMODE`) and LIFO `oxn_host_free_last` IOVA rollback, replaced round-robin `blk % ns` placement with contiguous session ranges (`0..13 → s0`, `14..26 → s1`, `27..40 → s2`) so VTCM+HMX stays `HOLD`-locked across consecutive layers with only 2 handoffs per chunk, unlocked multi-session `hc_out_act` + `direct_act` + **per-session Qwen4 `OXN_OP_MOE_FFN` staging across all 3 sessions (`sessions=[0, 1, 2]/3`, zero cross-session ping-pong!)** — jumping long-uptime 6K `Qwen4` prefill **`+22%` to `+48%`** (`202.1 → 246.5–298.4 tok/s`, **zero reboot needed**!).
- **MiniCPM5 Strict Power-of-2 Staging (`16/32 MiB`) + Zero-Leak Zero-Copy Hot-Expert Slabs + Bit-Exact GQA≥8 Multi-Lane Tiled Verify (`model`)**: eliminated Linux `iommu_dma_alloc_iova` power-of-2 rounding waste to unlock **`6–8` zero-copy hot-expert slots/layer** (`548–681` zero-copy HMX experts on Purwa!) with zero IOVA leaks, and lowered the bit-exact tiled-attention cutoff from `4096 → 1024` for multi-lane speculative verify (`T >= 2`, `GQA >= 8`) — jumping MiniCPM5 1K `edit` decode **`+40.3%`** (`54.9 → 77.0 tok/s`, **`1.50×`** over plain, **4/4 bit-exact SHA-256**) and 2K decode to **`47.3 tok/s`**!
- **DSpark `kv.start` BOS-Blinding & Reset Cost-Model Fix + `T=9..16` L2 Chunking + `Q4_K` `16K+2K` DFlash2 Draft Head (`dflash.rs`, `engine.rs`, `cache.rs`)**: persisted `kv_start` in wire-compatible `DsparkSnapshot`, ignored `< 64`-token live checkpoints after long prompts, reset `SpecCostModel` on `reset()` / `restore_snapshot()`, added `<= 256 KiB/core` `vl_l2_chunk` strip-mining for `T=9..16` verify, and switched DFlash2's default draft LM head to `Q4_K` `16384+2048dyn` — pushing `Nanbeige` to **`39.2–40.0 tok/s`** edit (`2.60×`, **4/4 bit-exact SHA-256**)!
- **Qwen4 Concave `256E/top-8` `Qwen4SpecCost` + Exact Sequoia 2D Tree-DP (`qwen4_engine.rs`)**: unified Qwen4's speculative cost model with `SpecCostModel::for_model(256, 8)` (calibrating online even when 100% of steps branch) and exact Sequoia 2D Tree-DP (`select_optimal_subtree_2d`), plus opt-in `OXE_SPEC_2BLOCK=1` 2-block DFlash2 chaining — lifting Qwen4 to **`39.4 tok/s`** code (`1.41×`) and up to **`101.1 tok/s`** warm edit!

**Previously in `oxe v0.5.5` (85× Multi-Turn Agentic TTFT, Wave 5 Hexagon DSP Unblocking, Qwen4 `T=9..16` L2 Fix, Ouroboros + Token Recycling & Zero-Fail Model Swaps):**
- **`19×–85×` Faster Multi-Turn Agentic TTFT (`cache.rs`, `generate.rs`, `service.rs`, `main.rs`)**: fixed `turn_checkpoints` being clamped to `0` (default `--ctx-checkpoints 12` / `--turn-checkpoints 8`), defaulted `--prefill-split messages` and `--idle-reprefill` ON (fixed `msg_split` + `idle-reprefill` interaction, lowered idle threshold to `64` tokens, preserved `PRIO_PRETHINK`, and extended idle re-prefill to `finish_reason == "tool_calls"`), added **0-ms 1-token exact KV rewind** for pure-attention models (`MiniCPM5`, `Nanbeige`, `>= 64` tok prefix), and moved `PRIO_ANCHOR` disk saves (`<= 512 MiB`) off the request path — cutting Turn-2 TTFT to **`322 ms` (`84.9×` faster)** on 6K Qwen4, **`389 ms` (`21.9×`)** on MiniCPM5, and **`957 ms` (`19.1×`)** on Nanbeige!
- **Wave 5 Hexagon DSP Unblocking & Auto Adreno `vk_attn` (`oxn`, `qwen4exp`, `model`)**: fixed `BoundedBackend` swallowing Wave 5 capability bits on both engines, wired **`OXN_OP_BATCH`** multi-op command lists + **`OXN_HC_F_OUT_ACT`** zero-repack HC chaining + native **`Q4_K`/`Q5_K`/`Q6_K`** dense HMX GEMMs (`-209 MiB` MiniCPM5 PD VA!) + adaptive **`128→64→32 MiB`** MoE/hot-expert slabs (pushing MiniCPM5 edit prefill to **`415.2 tok/s`** and Nanbeige to **`197.3 tok/s`**), fixed 3 `OXN_W8A8` wiring/safety bugs, auto-enabled Adreno `vk_attn` (prefill + new Split-KV Flash-Decoding `T=8..16` long-context verify shaders, `cos=1.00000000`), and added opt-in `OXE_NPU_VERIFY=1` Hexagon HMX dense speculative verify.
- **Qwen4 `T=9..16` `repack_mm_op` L2-Thrashing Fix (`flash_graph.cpp`)**: strip-mined both fused-argmax (`output.weight`) and dense `T=9..16` loops into L2-resident `64`/`128`-row slabs, eliminating `~1.35 GB` of redundant DRAM re-reads per verify step (100% bit-exact!).
- **`<2 MiB` Token Recycling + 16K Ouroboros Verified-Phrase Pool + Cross-Engine `WorkspaceSam` (`dflash.rs`, `qwen4_engine.rs`, `oxe_engine.rs`, `prefix_store.rs`)**: harvests every target-verified argmax across rejected verify branches/suffixes into zero-alloc candidate trees fed through exact Sequoia 2D Tree-DP (plus opt-in `OXE_SPEC_COPYRO=1` bandit-gated slot seeding), wires `WorkspaceSam` `SAM-15` into `OxeEngine` (`MiniCPM5` & `Nanbeige`), and seeds `WorkspaceSam` on disk `PrefixStore::load` cold restarts — pushing `MiniCPM5` to **`71.4 tok/s`** prose / **`69.9 tok/s`** code and `Qwen4` to **`85.6–86.7 tok/s`** edit (`3.10×`)!
- **Zero-Fail Hot-Swap Admission (`crates/supervisor/`)**: fixed `oxe-supervisor` accounting for the running child's reclaimable memory before refusing a model switch (`Qwen4 ↔ MiniCPM5` swaps cleanly on 32 GiB hosts with zero spurious 503s).

**Previously in `oxe v0.5.4`:**
- **Native `Nanbeige4.3-3B-Dflash2` + Unrolled Loop Taps (`+53.8%` code, `+16.4%` prose, `3.55×` edit, 3/3 bit-exact SHA-256)**: wired the 5-layer `dflash2` block-diffusion drafter (`Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`, auto-discovered) into `OxeEngine` with unrolled 44-layer tap capture `[0..44]` and fixed `inter_loop_norm_after` tap alignment.
- **`MAX_VERIFY=16` Widening, `T=16` Fused Qwen4 Kernels & `SAM-15` (`+17.6%` prose, `+12.2%` code, `+39.0%` edit on Qwen4 A/B)**: widened `FG_GRAPH_SLOTS` / `MAX_VERIFY_T` / `MAX_LANES` and all four fused Qwen4 C++ kernels (`flash_fuse_{ffn,hc,attn,gdn}.inc`) from `8 → 16` slots with `VL_MAX_LANES`-safe 8-lane chunked draft commits, single-owner `DecCache::meta` reclamation, and `SAM-15` burst verification (`15` speculative tokens in a single verify step).
- **Scoped Cross-Turn `WorkspaceSam` (`crates/server/src/workspace_sam.rs`)**: compact arena-packed Suffix Automaton LRU scoped strictly by `(api_key_hash, session)` (with `ephemeral` bypass and `/state-cache/clear` purge), unlocking `2×–4×` lossless bursts on multi-turn agentic code edits even across fresh prompts.
- **Zero-Alloc Sequoia 2D Tree-DP, Concave `160E/top-16` MoE Cost Model & Conditional 2-Block Chaining**: exact `raw_survivals` tree probability propagation, `sibling_alpha` branching calibration, concave MoE unique-expert verify pricing, and opt-in `OXE_SPEC_2BLOCK=1` conditional 2-block DSpark/DFlash2 chaining (`6/6` bit-exact SHA-256 on MiniCPM5).
- **Anon-Aware OOM-Immune Expert Residency (`qwen4_experts.rs`)**: caps `reclaimable_desktop` by actual swappable anonymous pages (`Active(anon) + Inactive(anon) - RssAnon`) so `oxe-server` stays 100% OOM-immune under `MemorySwapMax=0` even on hosts with large unswappable kernel/DMA footprints.

**Previously in `oxe v0.5.3`:**
- **Wave 5 Hexagon v73 DSP microkernel (`npu/oxn/dsp/`)**: wired 45 TOPS INT8 HMX (`OXN_OP_GEMM_W8A8` with 4-thread HVX FWHT-64 + dynamic INT8 quant, opt-in via `OXN_W8A8`), native `Q4_K`/`Q5_K`/`Q6_K`/`LUT4` dense GEMM on HMX + `cb`-outer weight-stationary loop (`2–4×` less weight DDR traffic on large-K projections), `OXN_OP_BATCH` multi-op command list (up to 64 chained ops in 1 FastRPC ioctl + 1 HMX/HVX lock), and `abuf[2]` inter-slice overlap + `OXN_HC_F_OUT_ACT` in `oxn_hc_chain.c`.
- **Tri-heterogeneous async Adreno GPU prefill (`vk_attn.rs`, `vk_qsa.rs`)**: bank-conflict-free swizzled SPIR-V (**`1.184×`** faster live Adreno F16 / **`1.118×`** faster Q8_0 DP4A, `cos=1.00000000`), fused MiniCPM5 `attn_gate` epilogue (zero GPU overhead), 2-slot ping-pong async `VkGqaAttn` DualPipe overlapping Adreno GPU with Hexagon HMX + Oryon CPU, and fixed/upgraded async `Qwen4VkQsa` to 2-pass Q14 `OpSUDotAccSat` (`4.1×` lower error, `cos=0.99999997`, zero `SpinBarrier` stalls).
- **Zero-failure CMA/FastRPC fallback & Snapdragon Linux perf tuner**: automatic graceful fallback to CPU prefill with actionable `cma=512M` diagnostics when Linux CMA is exhausted (`OXE_NPU_STRICT=1` for strict CI fail-fast), plus reversible [`tools/snapdragon-perf-tune.sh`](tools/snapdragon-perf-tune.sh) (`--status` / `--apply` / `--revert` for Adreno `280 → 1107 MHz` governor and CPU `boost=1`).

**Previously in `oxe v0.5.2`:**
- **Qwen4 Oryon decode roofline & Tree-DFlash2 Turbo (+18% prose, +21% code, +57% edit vs v0.5.1)**: persistent L2-cluster-strided `sched::Pool` executor for `ex_run` (`--wrap=GOMP_barrier` ~200 ns spin barriers), `ROPE` in `ex_pure` (`-20` barriers), HC/ShExp barrier collapse, Exact Union-Pool Verify QSA (`OXE_QSA_VERIFY_UNION=1`), GDN `PRFM`+`STNP`, O(1) incremental pool updates, Mid-Verify Lane Dropping on trees, `Q8_0` DFlash2 default with `32K+2K` hot-vocab draft LM head, and Hybrid `SAM(min>=2) + N-gram + DFlash2` unified trees.
- **Oryon microkernels, MiniCPM5/Nanbeige `AttnCore+AttnOut` fusion & Hybrid Tree-DSpark (+84% MiniCPM5 edit, +17% Nanbeige 2K)**: cross-row-group `PRFM` (`nb<=2`) across `Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`, hoisted `oxe_vl_q6k_1lane`, new SDOT `oxe_vl_q80_1lane` + `q5k`/`q80_nlanes`, fused `AttnCore+AttnOut` (`-28` barriers/tok on MiniCPM5, `-44` on Nanbeige), 3-CL `KV8` prefetch + 2-pass `fchunk_q8`, and Hybrid `SAM(min>=2) + N-gram + DSpark` unified trees (`62.5 → 115.1 tok/s` edit!).
- **Bare-metal FastRPC poll mode, VTCM double-buffer fix & 2.68× faster Adreno staging**: enabled Linux `FASTRPC_POLL_MODE` / `RPC_POLL_QOS` (`OXN_POLL_MODE=1` default), fixed `pick_c()` double-buffer VTCM pricing (`22 → 6` weight passes on `K=8192` = `3.67×` fewer DDR passes), and cut Adreno `vk_attn` CPU staging overhead `2.68×` (`1.90 → 0.71 ms`).
- **MIT-audited `npu/oxn/dsp/` + 1-command BYO-SDK setup**: published our audited MIT Hexagon v73 DSP microkernel source in `npu/oxn/dsp/` (`scan_tree.py`: 0 findings) and upgraded `tools/setup-hexagon-npu.sh` with `--download` (interactive Qualcomm EULA confirmation → auto-download → local `liboxn_skel_v73.so` compile → install).

**Previously in `oxe v0.5.1`:**
- **Qwen4 1-lane kernels & 8-core `T=1` L1 fusion (+30–36% prose/edit on 8c X Plus)**: dedicated `oxe_vl_q5k_1lane` / `oxe_vl_q6k_1lane` kernels, generalized 2-wave `run_t1_l1_fused` for `nth < TOP_K` (8c machines), Linux L2-cluster striding in `ex_tp`/`ex_run`, online EV `SpecCostModel::prune_dflash2_tree` with fixed shared `verify_galloc` owner safety, 21-barrier DFlash2 fusion, and 100µs pool spin.
- **MiniCPM5 zero-copy `verify_tree` & 12-core Yoga decode split (+19% long-context Tree-DSpark)**: eliminated the `1.45–3.36 GiB/step` full-prefix KV `memcpy` storm during tree verification, split `--engine oxe` into 8-core L2-strided decode (`[0,4,8,1,5,9,2,6]` on 12c X Elite) + 12-core prefill pools, fixed `12×` redundant `qkv_row_split` Q-packing, and added `SpecCostModel` Tree-DSpark pruning + `-11` DSpark barriers.
- **Nanbeige4.3-3B 3.58× lossless edit & 95.6% NPU offload**: fixed `fits_staging` (`24 MiB` + cooperative `chunk_n` auto-tiling so `--ubatch-size 2048` offloads 95.6% vs 9.9% of FLOPs to Hexagon NPU), native `Q6_K` dense FFN on NPU (`cos=0.99992`, `-1.4 GiB` RSS, fits in 1 CDSP session), Adreno `vk_attn` `GQA=6` (`cos=1.00000000`), default `KV8 + fattn_q8` (`-47%` KV RAM, `+21%` 2K decode), and zero-RAM lossless `SAM` (`52.2 tok/s` edit, optional `OXE_NANBEIGE_SPEC=loop1`).

**Core `oxe v0.5.x` Snapdragon X architecture (zero quality loss):**
- **Lossless `Tree-DFlash2 + SAM` (Qwen4) & `Tree-DSpark + SAM` (MiniCPM5)**: block-diffusion tree drafters + Suffix Automaton (`SAM`) + 8-slot tree verification with exact virtual-pool QSA top-K scoring past 2,048 tokens and Mid-Verify Lane Dropping — hitting **100+ tok/s** on both 35B and 15B MoE models on code-editing workloads with **100% bit-exact SHA-256 parity**.
- **In-VTCM Hexagon v73 `OXN_OP_HC_CHAIN` + `pre_gated` + `shexp_chain` + BF16 QSA fusion**: chains `hc_down → pre-gated scale·SiLU → hc_up` and shared-expert SwiGLU directly inside Hexagon's 8 MiB VTCM, fuses BF16 QSA indexer projections (`331` dense linears, `1.86 GiB` W8), and overlaps `OXN_OP_MOE_FFN` multi-wave HMX routed MoE with Oryon CPU attention via `Direct-to-NpuAct` ping-pong and DualPipe two-microbatch pipelining (`OXE_DUAL_MICROBATCH=1`).
- **Zero-dependency Adreno Vulkan GQA=16 Attention (`OXE_VK_ATTN=1`)**: dynamically loads `libvulkan.so.1` (Mesa Turnip, zero Vulkan SDK build dependency) with exact FP32 online softmax (`cos_sim = 1.00000000`) to accelerate MiniCPM5's 32:2 GQA=16 attention directly on Adreno X1-85 / X1-45 while Hexagon HMX runs dense + MoE projections.
- **Zero-reboot adaptive FastRPC capacity & swap-aware RAM residency**: automatically steps down FastRPC slab sizes (`128 → 64 → 32 MiB`) and expands across CDSP User PDs (`1 → 3 → 5` sessions) when a long-uptime host fragments DMA VA space, while keeping 100% expert residency on 32 GiB machines even alongside desktop apps (`SwapFree`-aware budget under `MemorySwapMax=0`).
- **Native `MiniCPM5-15B-A2.5B` & `Nanbeige4.3-3B` (looped 2-loop 44L transformer)**: full Hexagon NPU + ARMv8.6 `i8mm` support alongside `Qwen4-35B-A3B`, `Qwen3.6-35B-A3B`, `Ornith-1.5-35B-A3B`, and `Qwen3.8-Flash-Next`.
- **Compact zero-loss KV & async `io_uring` `O_DIRECT` I/O**: `Q8_0` K + `Q4_0` V (`12.7 KiB/tok`, up to **256K context**), 64 MiB bounded `O_DIRECT` PLE row cache, 4-worker `io_uring` expert I/O, background preemptible expert pre-warm, and 3-cluster strided Oryon thread placement (`<=8` decode threads / up to `16` prefill threads).

### Snapdragon X Hardware Sizing (16 GiB vs 32 GiB Shared RAM)

| Machine RAM | Recommended Setup | Typical Context | Notes |
|---|---|---|---|
| **32 GiB** *(X Elite / X Plus)* | **`Qwen4-35B-A3B` `UD-Q4_K_S` + `Tree-DFlash2 + SAM`** (flagship) or **`MiniCPM5-15B-A2.5B` `Q4_K_M` + `Tree-DSpark + SAM`** (multitasking) | **64K – 256K** | 256/256 experts 100% resident (`20.9–21.9 GiB` RSS for Qwen4, `10.6–12.0 GiB` for MiniCPM5) + Hexagon HMX (`--ubatch-size 2048`) + SSD prefix cache. |
| **16 GiB** *(X Elite / X Plus)* | **`MiniCPM5-15B-A2.5B` `Q4_K_M` + `Tree-DSpark + SAM`** (best 16 GiB MoE, `~10.6–12.0 GiB` RSS) or **`Nanbeige4.3-3B` `Q6_K`** (ultra-compact) | **16K – 64K** | Fits comfortably inside 16 GiB unified RAM with zero swapping and full Hexagon NPU + Adreno `vk_attn` acceleration; Qwen4 `UD-IQ2_M` / SSD-streamed `UD-IQ3_S` also supported. |

This repository is the engine, split out of [oxstack/ox-llm](https://github.com/oxstack/ox-llm)
at tag `final-monorepo`. History before the split is in oxstack/ox-llm and, earlier,
oxstack/snapdragon-engine.

## What is in the repository

| Binary / crate | What it is |
|---|---|
| `oxe` (`crates/oxe-cli`) | The command-line tool: `oxe serve` and `oxe models add` (see [docs/SERVE.md](docs/SERVE.md)), plus `gen`, `trace`, `compare`, `verify`, `bench` and `cache`. |
| `oxe-server` (`crates/server`) | An OpenAI-compatible HTTP server in llama-server shapes, over an `Engine` trait. |
| `local-ai-memlat-boot` (`crates/memlat`) | The MEMLAT boot-default tool; see [crates/memlat/README.md](crates/memlat/README.md). |

The following CPU engines run behind `oxe-server`:

- **`--engine oxe`** (`crates/model`, with `crates/kernels-sys` and `crates/sched`): `MiniCPM5-15B-A2.5B`
  (with lossless `Tree-DSpark + SAM`, Hexagon HMX dense+MoE offload, and Adreno `vk_attn` GQA=16),
  `Nanbeige4.3-3B` (looped 2-loop 44L dense transformer with Hexagon HMX), `Ornith-1.5-35B-A3B`,
  and `Qwen3.6-35B-A3B`. A static per-model plan, repacked int8 `i8mm` kernels, tiled attention,
  batched prefill, speculation and prefix/session reuse.
- **`--engine flash`** (`crates/qwen4exp`): Qwen3.8-Flash-Next (125B MoE). Dense weights in RAM,
  experts streamed from NVMe through a cache, `O_DIRECT` reads on a dedicated IO core, memory
  admission measured before start.

- **`--engine qwen4`** (also built by the `flash` feature): Qwen4-35B-A3B text inference with
  mapped experts and SSD-backed n-gram embeddings. See [registering the GGUF](docs/SERVE.md#qwen4-35b-a3b-on-snapdragon).

`--engine stub` serves the tokenizer and chat template only, with no weights; the model-free tests
and `tools/openai-contract` use it.

## Requirements

- Linux on aarch64. The packaged binaries target ARMv8.6-A cores with dotprod, i8mm, fp16 and
  bf16. The Snapdragon X Elite (X1E80100) is the original performance baseline. Native
  Qwen4-35B-A3B text inference at 16K context is also verified on the Lenovo IdeaCentre Mini
  01Q8X10 (Snapdragon X Plus X1P42100).
- CPU by default. The release binaries also include an opt-in zero-dependency Vulkan 1.2 W8
  block-32 prefill path (`--oxe-gpu-prefill vulkan`, dynamically loading `libvulkan.so.1`) for
  Adreno GPUs, and opt-in BYO-SDK Hexagon v73 HMX host support (`--oxe-npu-prefill device`,
  dynamically loading open-source `libcdsprpc.so`; no Qualcomm Hexagon SDK binaries are bundled).
- Model weights are not part of this repository: bring your own GGUF files.

## Install from a release tarball

Each [release](https://github.com/oxstack/oxe/releases) has one Linux aarch64 tarball, built by
GitHub Actions from the tagged source (`.github/workflows/release.yml`). It unpacks to a directory
named after the tarball, holding `usr/bin/oxe`, `usr/bin/oxe-server` and
`usr/bin/local-ai-memlat-boot`, the licences and a `README.txt` that records the source commit,
the workflow run, the toolchain and the minimum glibc.

```sh
sha256sum -c SHA256SUMS
gh attestation verify oxe-vX.Y.Z-linux-aarch64.tar.gz --repo oxstack/oxe \
  --signer-workflow oxstack/oxe/.github/workflows/release.yml
tar xzf oxe-vX.Y.Z-linux-aarch64.tar.gz
cd oxe-vX.Y.Z-linux-aarch64
./usr/bin/oxe --version
```

The attestation states that this repository's release workflow built the tarball and from which
commit and tag; it needs GitHub CLI 2.49 or newer. `SHA256SUMS` lists the tarball's SHA-256, and
`README.txt` inside it lists the SHA-256 of each binary.

**Rolling dev builds.** Every push to main publishes a `dev` prerelease
(`.github/workflows/dev-build.yml`), signed and sum-checked the same way.
`tools/lab/dev-update.sh` installs the newest one under `~/.local/state/oxe/dev-builds/default/`
and switches its `current` symlink; it does not touch `PATH` or any stable install.

## Build from source

Linux aarch64, Rust (CI pins 1.100.1 via `tools/ci/setup_toolchain.sh`) and GCC 16 for the vendored C
kernels. `.cargo/config.toml` sets `target-cpu=oryon-1`; change it for another core (the per-target
setting and the owner gate are in [docs/CPU-TARGET-AND-PLACEMENT.md](docs/CPU-TARGET-AND-PLACEMENT.md)).

```sh
cargo build --release --locked -p server --bin oxe-server
cargo build --release --locked -p oxe-cli --bin oxe
```

The model-free tests are the workspace minus the Flash crate:

```sh
cargo test --release --locked --workspace --exclude qwen4exp
```

The ARM64 release includes the native Flash and Qwen4 CPU engines. To reproduce that
server from public sources, install CMake and Ninja alongside GCC and Rust, then run:

```sh
export OXF_GGML_PROD="$PWD/target/ggml-prod"
tools/ci/build_ggml_prod.sh "$(mktemp -d)"
cargo build --release --locked -p server --bin oxe-server --features flash
```

## Quick start

Register a model, then serve it:

```sh
oxe models add            # register a GGUF file; see docs/SERVE.md
oxe serve                 # OpenAI-compatible server on 127.0.0.1:8090
```

Model arguments, cache and API-key handling are in [docs/SERVE.md](docs/SERVE.md). Use it from
`ox` as a local provider:

```sh
ox provider add oxe --base-url http://127.0.0.1:8090/v1 --wire chat_completions --env-key OXE_API_KEY
```

`oxe-server` binds `127.0.0.1` by default, accepts only loopback `Host` names and refuses a
non-loopback bind without an API key file (`--api-key-file` or `OXE_API_KEY_FILE`).

## MEMLAT boot tool

`local-ai-memlat-boot` selects and falls back between a MEMLAT device-tree overlay and the stock
boot default, and rebuilds the overlay across kernel updates. It is a native binary with no Python
runtime dependency; installation, the policy file and the hooks are described in
[crates/memlat/README.md](crates/memlat/README.md). Selecting MEMLAT changes how the laptop boots,
so install it only with the policy you mean to run.

## NPU crates and the Hexagon SDK

The NPU host transport (`crates/oxn`, `npu/oxn/host/oxn_host.{c,h}`, `crates/image-npu`) is MIT
licensed and compiles against the open-source BSD-3
[`qualcomm/fastrpc`](https://github.com/qualcomm/fastrpc) ABI headers (`FASTRPC_INC`, fetched via
`tools/ci/fetch_fastrpc_inc.sh` in release builds). The release `oxe-server` binary ships with
`flash-npu-device` host support precompiled so users who already hold a Qualcomm Hexagon SDK
installation can enable `--oxe-npu-prefill device` without rebuilding from source. `libcdsprpc.so`
is loaded lazily via `dlopen()` only when `--oxe-npu-prefill device` is explicitly passed. No
Qualcomm Hexagon SDK, QAIRT headers, IDL, stubs, shells, or DSP skeletons are part of this
repository or its release tarballs.

### Replicating Qwen4-35B-A3B + MEMLAT + Hexagon NPU prefill on Snapdragon X

On a 32 GiB Snapdragon X machine (e.g. Lenovo IdeaCentre Mini 01Q8X10, X1P42100 Purwa) running
Linux aarch64:

1. **Install `oxe` + `oxe-server` and the user systemd service.**
   Extract the `linux-aarch64` release tarball into `~/.local/bin/` (or build from source), then
   install the user unit so `oxe serve` runs in the background with `MemorySwapMax=0`:

   ```sh
   install -Dm644 packaging/systemd/oxe.service ~/.config/systemd/user/oxe.service
   systemctl --user daemon-reload
   ```

2. **Enable MEMLAT (SCMI `protocol@80`) for full LPDDR5X bandwidth.**
   Without SCMI memory-latency scaling (`ddr` / `llcc` / `ddr-qos` devfreq devices), LPDDR5X
   bandwidth is capped well below hardware limits (~90 GB/s vs ~127 GB/s on Purwa). On supported
   Hamoa laptops use `local-ai-memlat-boot` ([crates/memlat/README.md](crates/memlat/README.md));
   on Purwa boards whose upstream DTB does not yet include `/firmware/scmi/protocol@80`, apply a
   matching MEMLAT DTB overlay (or boot pre-hook that regenerates it on kernel updates) and verify
   `/sys/class/devfreq/{ddr,llcc,ddr-qos}` are active.

3. **Register `UD-Q4_K_S` (or `UD-IQ3_S` / `UD-IQ2_M`) with `--engine qwen4`.**
   The `qwen4` engine stores compact K/V (`Q8_0` K + `Q4_0` V, `kv_bytes_per_position = 11520` /
   ~`12.7 KiB/tok` total, saving ~1.0 GiB at 64K context vs F16), streams the 11.5 GiB n-gram
   embedding table via async `io_uring` `O_DIRECT` with a bounded 64 MiB Clock row cache,
   auto-sizes an in-RAM routed-expert LFU cache (with zero-barrier L1-fused decode, LPT-sorted
   lock-free prefill waves, ARMv8.6 `i8mm` `SMMLA` kernels for `Q4_K`/`Q5_K`/`IQ4_XS`/`IQ3_S`,
   and 4-worker `io_uring` `O_DIRECT` reads for misses), and enables built-in `blk.40` MTP
   speculative tree decoding (with expert-aware tree cost model, fused catch-up + draft `i=0`,
   32K cross-turn prompt-lookup drafting, and persisted `blk.40` KV inside SSD prefix-cache
   snapshots) by default. Register the GGUF with `oxe models add` (see
   [docs/SERVE.md](docs/SERVE.md#qwen4-35b-a3b-on-snapdragon)), use `--ubatch-size 2048` (with
   Hexagon NPU DualPipe) or `--ubatch-size 512` (CPU-only) plus `--prefix-cache` for fast repeat
   TTFT, and start the service:

   ```sh
   systemctl --user enable --now oxe.service
   ```

4. **Optional: enable Adreno Vulkan W8 prefill (`--oxe-gpu-prefill vulkan`).**
   Built into the public `flash` binary with zero build-time Vulkan SDK dependencies (dynamically
   loads `libvulkan.so.1`, embeds its SPIR-V W8 block-32 shader at `1.0625 B/weight` — 1.9× less
   RAM than FP16, zero-dequant direct `Q8_0` transpose — and uses
   `VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC` so every linear stays within Adreno Turnip's 128 MiB
   `maxStorageBufferRange`). Pass `--oxe-gpu-prefill vulkan` (or `auto`) to run Adreno concurrently
   with the Oryon CPU cores — or combine with `--oxe-npu-prefill device` for simultaneous
   **tri-heterogeneous CPU + Hexagon HMX + Adreno Vulkan** prefill while keeping 256/256 experts
   100% resident (`0.33 GiB` W8 in TRI mode, `0.66 GiB` standalone). Note that on smaller Adreno
   X1-45 parts (Purwa X1P-42-100), `--oxe-npu-prefill device` alone is typically fastest due to
   shared LPDDR5X/TDP contention with Oryon + Hexagon HMX. Any Vulkan error latches permanent CPU
   fallback.

5. **Optional: enable Hexagon v73 HMX prefill offload (`--oxe-npu-prefill`).**
   The public `linux-aarch64` release tarball already builds `oxe-server` with
   `--features flash,flash-npu-device` (MIT host code + BSD-3 `qualcomm/fastrpc` ABI headers; no
   Qualcomm SDK binaries are bundled). For the CPU emulator test path (no SDK needed):

   ```sh
   export OXF_GGML_PROD="$PWD/target/ggml-prod"
   cargo test --locked -p qwen4exp --features npu-prefill --lib
   ```

   For live CDSP hardware offload, install your distro's open-source `fastrpc` package
   (`libcdsprpc.so`), obtain `fastrpc_shell_unsigned_3` (matching your device's booted
   `qccdsp8380.mbn` firmware build ID) and your v73 DSP skeleton (`liboxn_skel_v73.so`) under your
   own Qualcomm Hexagon SDK licence, and run the BYO-SDK helper script:

   ```sh
   # Recommended: one-command download (prompts to accept Qualcomm's SDK license),
   # local build of npu/oxn/dsp/ -> liboxn_skel_v73.so, and install:
   tools/setup-hexagon-npu.sh --download

   # Or point at an already-downloaded Qualcomm Hexagon SDK:
   tools/setup-hexagon-npu.sh --sdk /path/to/Hexagon_SDK

   # Or install prebuilt DSP files directly:
   tools/setup-hexagon-npu.sh \
     --shell /path/to/fastrpc_shell_unsigned_3 \
     --skel  /path/to/liboxn_skel_v73.so
   ```

   **Building DSP skeletons directly on ARM64 Linux (`qemu-x86_64` / `box64`):** The MIT-licensed
   DSP microkernel source lives in [`npu/oxn/dsp/`](npu/oxn/dsp/) with
   [`npu/oxn/dsp/build.sh`](npu/oxn/dsp/build.sh). Qualcomm's official
   [Hexagon SDK 6.7.0.0 Linux archive](https://softwarecenter.qualcomm.com/api/download/software/sdks/Hexagon_SDK/Linux/Debian/6.7.0.0/Hexagon_SDK_Linux_6.7.0.zip)
   ships x86_64 `hexagon-clang` toolchains under Qualcomm's licence. `build.sh` runs natively on
   x86_64 hosts (`--build-only` to cross-compile) and automatically detects `binfmt_misc`
   `qemu-x86_64` or `box64` on Snapdragon ARM64 Linux hosts. To load a user-local skeleton without
   touching `/usr/share/qcom/hexagon/v73`, pass `--dest ~/.local/lib/oxe/dsp` and add
   `DSP_LIBRARY_PATH = "/home/$USER/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"` under
   `[environment]` in `~/.config/oxe/models.toml`.

   (To build `oxe-server` from source with Hexagon device prefill enabled instead of using the
   release tarball:)

   ```sh
   export OXF_GGML_PROD="$PWD/target/ggml-prod"
   tools/ci/fetch_fastrpc_inc.sh /tmp/fastrpc
   export FASTRPC_INC=/tmp/fastrpc/inc
   cargo build --release --locked -p server --bin oxe-server --features flash,flash-npu-device
   ```

   Add `--oxe-npu-prefill device` and the companion lossless drafter (`--draft-model`) to your
   models in `~/.config/oxe/models.toml`, along with an `[environment]` table (since `oxe serve`
   clears ambient environment variables when spawning `oxe-server`):

   ```toml
   [environment]
   OXN_ATTENDED = "1"
   FASTRPC_LIB = "/usr/lib/libcdsprpc.so"
   DSP_LIBRARY_PATH = "/home/YOUR_USER/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"
   OXE_VK_ATTN = "1"

   [models.qwen4-35b-a3b-local]
   model = "/path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
   arguments = [
     "--engine", "qwen4",
     "--draft-model", "/path/to/Qwen4-35B-A3B-DFlash2-BF16.gguf",
     "--ctx-size", "65536",
     "--ubatch-size", "2048",
     "--oxe-npu-prefill", "device",
     "--oxe-idle-release-secs", "600",
     "--ctx-checkpoints", "2",
     "--session-ram-bytes", "0",
     "--prefix-cache", "default",
   ]

   [models.minicpm5-15b-local]
   model = "/path/to/MiniCPM5-15B-A2.5B-Q4_K_M.gguf"
   arguments = [
     "--draft-model", "/path/to/MiniCPM5-15B-A2.5B-DSpark.gguf",
     "--ctx-size", "65536",
     "--ubatch-size", "2048",
     "--oxe-npu-prefill", "device",
     "--prefix-cache", "default",
   ]
   ```

   Then run `systemctl --user restart oxe.service`.

   - `device` (or `device:w8`): fuses GDN `attn_qkv + attn_gate`, shared-expert
     `ffn_gate_shexp + ffn_up_shexp`, and BF16 QSA indexer projections (`attn_kv_index_qk.fused`),
     packs 331 dense trunk / HyperConnection / shared-expert / QSA projections in W8 (~1.86 GiB
     DMA-buf), and runs **DualPipe two-microbatch CPU↔HMX prefill** (`OXE_DUAL_MICROBATCH=1`,
     optimal at `--ubatch-size 2048` = `1024 + 1024` halves) alongside:
     - **In-VTCM `OXN_OP_HC_CHAIN` + `pre_gated` + `shexp_chain` (op 16, capability bit 2)**:
       chains `hc_down → pre-gated scale(0.25)·SiLU → hc_up` and shared-expert SwiGLU directly
       inside Hexagon's 8 MiB VTCM with `Direct-to-NpuAct` ping-pong (zero DRAM round-trips for
       intermediate activations; safely falls back on older skels).
     - **Fused routed-MoE Hexagon HMX offload (`OXN_OP_MOE_FFN = 15`) + zero-copy `rpcmem` hot
       experts (`MOE_F_PER_EXPERT_WSLOT`, capability bit 1)**: maps 11–12 hottest experts/layer on
       Qwen4 (~0.78 GiB) or 35 hottest experts/layer on MiniCPM5 directly in zero-copy `rpcmem`
       while staging remaining experts in 2-bank multi-wave pipelined buffers across `block_lut4_r4`,
       `Q4_K_8x8`, `Q5_K_8x8`, and `Q6_K`. On long-uptime fragmented hosts, automatically steps down
       FastRPC slab size (`128 → 64 → 32 MiB`) and expands across `1 → 3 → 5` CDSP sessions with
       zero reboot required.
     - **Lossless `Tree-DFlash2 + SAM` & `Tree-DSpark + SAM` + memory optimizations**: auto-discovers
       companion draft GGUFs, runs 8-slot tree verification with exact virtual-pool QSA top-K scoring
       past 2,048 tokens and Mid-Verify Lane Dropping, swap-aware expert residency, reclaimed prefill
       scratch, and compact `12.7 KiB/tok` KV (`Q8_0` K + `Q4_0` V, up to 256K ctx).

     Measured `v0.5.0` steady-state (`--ctx-size 65536`, `--ubatch-size 2048`, MEMLAT active,
     100% bit-exact Plain ↔ Tree SHA-256 parity, 0 fallbacks, 0 errors):
     - **Snapdragon X Elite (Lenovo Yoga Slim 7x, 12-core Hamoa, 32 GiB LPDDR5X-8448, Adreno X1-85, CPU + Hexagon HMX)**:
       - **`Qwen4-35B-A3B` (`UD-Q4_K_S` + `Tree-DFlash2 + SAM`)**: **`424.4 tok/s`** steady median
         6K Rust prefill (**`430.5 tok/s`** peak, **`+14%`** vs `v0.4.1` `373.8` and **`+70%`** vs
         `v0.4.0`), **`100.0 tok/s`** edit decode (**`3.66×`**), **`57.7 tok/s`** code decode
         (**`2.22×`**), **`32.0 tok/s`** prose (**`1.28×`**), **`28.9 tok/s`** 6K Rust (**`1.10×`**),
         **`20.9–21.9 GiB`** VmHWM (256/256 experts 100% resident).
       - **`MiniCPM5-15B-A2.5B` (`Q4_K_M` + `Tree-DSpark + SAM` + Adreno `OXE_VK_ATTN=1`)**:
         **`514.0 tok/s`** edit / **`401.6 tok/s`** 2K Rust / **`272.0 tok/s`** 5.6K Rust prefill,
         **`101.2 tok/s`** edit decode (**`2.07×`**), **`76.4 tok/s`** code (**`1.41×`**),
         **`46.2–48.2 tok/s`** prose, **`10.6–12.0 GiB`** VmHWM.
     - **Snapdragon X Plus (Lenovo IdeaCentre Mini 01Q8X10, 8-core Purwa, 32 GiB LPDDR5X-8448, Adreno X1-45, CPU + Hexagon HMX)**:
       - **`MiniCPM5-15B-A2.5B` (`Q4_K_M` + `Tree-DSpark + SAM` + `OXE_VK_ATTN=1`)**: **`370.2 tok/s`**
         edit / **`315.3 tok/s`** 2K Rust / **`218.1 tok/s`** 5K Rust prefill, **`120.8 tok/s`** edit
         decode (**`2.43×`**), **`74.2 tok/s`** code (**`1.32×`**), **`57.0 tok/s`** prose,
         **`10.0–11.2 GiB`** RSS.
       - **`Qwen4-35B-A3B` (`UD-Q4_K_S` + `Tree-DFlash2 + SAM`)**: **`308.7 tok/s`** 1-session prefill
         (**`261.0 tok/s`** unrebooted 3-session dense fallback), up to **`2.74×`** lossless edit
         speedup, **`21.0 GiB`** RSS (**`11.2 GiB`** free @ 128K).
       - **`Nanbeige4.3-3B` (`Q6_K`, looped 44L dense)**: **`123.8 tok/s`** prose / **`117.2 tok/s`**
         2.3K prefill across 88 Hexagon HMX linears (**`0`** errors).
   - `device:fp16`: stores priority trunk projections in FP16 (up to 3.0 GiB budget) for slightly
     higher prefill throughput at ~1 GiB less expert-cache headroom.
   - **Licensing note for end users**: `oxe-server` and `crates/oxn` are MIT-licensed and use only
     the open-source BSD-3 [`qualcomm/fastrpc`](https://github.com/qualcomm/fastrpc) headers/runtime
     (`libcdsprpc.so`). Qualcomm's proprietary `fastrpc_shell_unsigned_3` and any Hexagon DSP
     skeleton compiled against the Qualcomm Hexagon SDK (`liboxn_skel_v73.so`) are **never**
     redistributed here — install the Qualcomm Hexagon SDK under Qualcomm's own terms and supply
     those two files locally.
   - Any CDSP/FastRPC error latches permanent CPU fallback for that session without failing
     requests.

## Layout

```
crates/
  kernels-sys/        cc build of the vendored ggml kernel subset, FFI and reference tests
  gguf/               mmap GGUF reader
  sched/              pinned thread pool, spin barrier, LPT balancer
  model/              MoE descriptor, load-time repack, static plan, MTP, attention
  tokenizer/ chat/    GGUF BPE tokenizer; chat templates and tool-call parser
  server/             oxe-server (engines: stub, oxe, flash)
  oxe-cli/            oxe: serve, models, gen, trace, compare, verify, bench, cache
  qwen4exp/           Flash graph, expert cache, IO queue (feature flash)
  memlat/             local-ai-memlat-boot
  int8-gemm/ image-*/ oxi image engine work (experimental)
  oxn/                NPU host API and CPU emulation of the HMX GEMM contract
vendor/               verbatim extracts, each with its own PROVENANCE.md
docs/                 environment table, portability probes, engine notes
```

The environment variables of the engine are documented in [docs/ENVIRONMENT.md](docs/ENVIRONMENT.md).
The local HTTP completion backend design is [docs/EXTERNAL-ENGINE-CONTRACT.md](docs/EXTERNAL-ENGINE-CONTRACT.md)
(design only). Historical engine notes are in [docs/lab-notes/](docs/lab-notes/).

## Correctness

Every change declares its class before it is measured: **lossless** (bit-identical logits or state
against the reference or the previous path), **reorder** (different float order, mean KLD within
twice the reference's own batch noise) or **lossy** (opt-in only). Bit identity is the bug
detector. [CONTRIBUTING.md](CONTRIBUTING.md) states the measurement rules and the checks a pull
request runs.

## Issues

Open work is tracked as issues: #27 for local model handling and #28 for engine performance and
hardware. Report security problems as described in [SECURITY.md](SECURITY.md).

## Licence

MIT; see [LICENSE](LICENSE). Copyright (c) 2026 Oscar Nordström (n0rpan).

Vendored code keeps the licence of its source: `vendor/ggml-subset/` and `vendor/ggml-flash/` are
MIT, and the image crates port code from stable-diffusion.cpp (MIT). Code ported from llama.cpp is
named in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights, vendor runtimes and the Hexagon
SDK are not included and have their own terms.

Snapdragon and Hexagon are trademarks of Qualcomm Incorporated. This is an independent project,
not affiliated with, sponsored by, or endorsed by Qualcomm.
