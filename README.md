# oxe

High-throughput CPU + Hexagon NPU inference for large mixture-of-experts GGUF models on
Snapdragon X laptops and mini-PCs under Linux (aarch64), including native `Qwen4-35B-A3B` and
Flash SSD-streamed MoE execution.

## Snapdragon X `v0.5.17` Performance — `llama.cpp` vs `oxe` Strict (Lossless) vs `:fast` vs `:turbo`

Apples-to-apples benchmark on the **exact same machine, exact same GGUF files, exact same prompts, and exact same memory cgroup** (`MemorySwapMax=0`, `--ctx-size 16384`, `--ubatch-size 2048`, `temperature=0`, `enable_thinking=false`) across **12-core Snapdragon X Elite (`X1E80100`, 32 GiB RAM, Hexagon v73 HMX, 6-SP Adreno X1-85)** and **8-core Snapdragon X Plus (`X1P42100`, 32 GiB RAM, Hexagon v73 HMX, 2-SP Adreno X1-45)** under Linux `aarch64` with SCMI MEMLAT active:
- **Baseline (`llama.cpp`)**: upstream `ggml-org/llama.cpp` (`a4b2f3b`, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` -> `-mcpu=oryon-1+dotprod+i8mm`, `-t 8 -tb 8 -c 16384 -ub 2048 --jinja`).
- **`oxe v0.5.17` Strict *(Default — 100% Lossless)***: **Wave 12B Hexagon v73 DSP Mega-Kernels** (`585.8 tok/s` MiniCPM5 Strict W8 prefill + opt-in `OXN_W4A8_MOE=auto` **`669.2 tok/s`** warm / **`717.9 tok/s`** peak, `0` HVX spills, `0` T0 HVX ops!) + **16-Lane Single-Unpack SMMLA Everywhere** (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q3_K`/`LUT4` + `415 MiB` Qwen4 `Q6_K` `lm_head` + tree-aware fused `fg_ssm_conv_silu_l2_op` removing 60–90 verify barriers → **`147.4 tok/s`** X Elite 12c Qwen4 warm edit, **`8.88×`** `llama.cpp`!) + **100% Bit-Exact `1,000,000`-Token (`1M`) Qwen4 NVMe-Paged QSA in `868.7 MiB` RAM** (`0.89–0.94 ms` `io_uring READ_FIXED` gather, `7.50 GiB` RAM saved!) + **Qwen4 `T >= 12` 12c/8c Pareto Verify Split** + **Wave 10B `CAP_ATTN_V2` FlashAttention-2** + **Tightened Two-Wave Conditional `Head`** + **EcoSpec** + **16 GiB Rocket I/O**.
- **`oxe v0.5.17` `:fast` & `:turbo` *(Opt-in Side-by-Side, 0 ms switch / 0 B extra RAM)***: served simultaneously on the **same loaded `oxe-server` process** (`<model>`, `<model>:fast`, `<model>:turbo`, zero reload, strict `fast_taint_pos` KV isolation) with **Nanbeige4.3-3B Loop-1 Self-Speculative Cascade (`99.3–100.4 tok/s`, `6.7×` `llama.cpp`!)**, **Quest `4×64` outward `i8` NEON `SDOT` sub-page selector (`17.3 µs`/128K, 16K NIAH `cos = 1.00000000`)**, **DuoAttention retrieval/streaming head mask**, sink-pinned `i8mm` `Q8_0` PV, Gap12-adaptive relaxation, 64 KiB 2-bit lock tiers, and opt-in **Wave 12B `OXN_W4A8_MOE=auto`** (`669.2 tok/s` warm / `717.9` peak MiniCPM5 prefill) + **Wave 11B `OXN_W8A8=auto`** (MiniCPM5 & Qwen4 dense HMX).
- **Verified Overhead, Memory & Idle Gate (`v0.5.17`, `MemorySwapMax=0`)**:
  - **Added `oxe` HTTP/OpenAI overhead** (`wall − (prompt_ms + decode_ms)`): **`0.67–0.72 ms`** median on Snapdragon X Elite 12c (`0.9–2.4 ms` on Snapdragon X Plus 8c).
  - **Peak `VmHWM` / `RSS`**: **`6.51 GiB`** (`Nanbeige4.3-3B`), **`10.59 GiB`** (`MiniCPM5` Strict; `17.04 GiB` opt-in `W4A8` host bank), **`22.23 GiB`** (`Qwen4-35B-A3B` Strict; **`868.7 MiB` KV RAM at `1M` ctx** with NVMe QSA!).
  - **Idle CPU footprint**: **`0.000%`** on Snapdragon X Elite 12c (`0, 0, 0` `oxe-leader` idle wakeups).

| Model & Quant | Workload | **`llama.cpp`** *(upstream `a4b2f3b`)* | **`oxe` Strict** *(100% lossless default)* | **`oxe :fast`** *(zero-reload near-lossless)* | **`oxe :turbo`** *(zero-reload max speed)* | Speedup vs `llama.cpp` *(Strict / Peak)* |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B`**<br>`UD-Q4_K_S` + `DFlash2`<br>*(35B MoE, 3B active; X Plus 8c / X Elite 12c; up to **1M ctx** in `868.7 MiB` KV RAM)* | **5.5K Prefill** *(TTFT)* | **55.8 tok/s** *(99.5s)* | **278.2 tok/s** *(X Elite 12c **375.2–378.7**, `IQ2_M` **391.5**!)* | **378.7 tok/s** *(strict prefill)* | **378.7 tok/s** *(strict prefill)* | **5.00×** *(X Elite **6.79×**)* |
| | **5.5K Context Decode** | **17.7 tok/s** | **28.7 tok/s** *(X Elite **35.0**)* | **38.6 tok/s** | **44.7 tok/s** | **1.98× / 2.53×** |
| | **Prose Decode** | **20.1 tok/s** | **34.9 tok/s** *(X Elite **62.6**!)* | **47.6 tok/s** | **36.0 tok/s** | **3.11×** |
| | **Code Decode** *(fresh / repeat)* | **22.5 tok/s** | **32.9** *(X Elite **61.4–65.4** fresh / **108.8** repeat!)* | **38.2 tok/s** *(X Elite **50.2**)* | **42.2 tok/s** *(X Elite **55.7**)* | **2.91×** *(X Elite **4.84×**)* |
| | **Code-Edit Decode** *(cold / warm)* | **16.6 tok/s** | **72.1 / 90.6 tok/s** *(X Elite **147.4** warm 16-lane SMMLA!)* | **73.6 / 94.7 tok/s** | **77.4 / 92.9 tok/s** | **5.46×** *(X Elite **8.88×**)* |
| **`MiniCPM5-15B-A2.5B`**<br>`Q4_K_M` + `DSpark`<br>*(15B MoE, 2.5B active; 100% bit-exact SHA)* | **2.1K Prefill** *(Strict W8 / W4A8 opt-in)* | **122.7 tok/s** | **471.8 tok/s** *(X Elite **585.8** Strict W8; **669.2** warm / **717.9** peak `OXN_W4A8_MOE=auto`!)* | **585.8 tok/s** *(strict prefill)* | **585.8 tok/s** *(strict prefill)* | **4.77×** *(W4A8 **5.45× / 5.85×**)* |
| | **2.1K Context Decode** | **40.3 tok/s** | **42.7 – 44.4 tok/s** *(exact)* | **46.9 – 51.0 tok/s** | **52.9 tok/s** | **1.10× / 1.31×** |
| | **Prose Decode** | **47.6 tok/s** | **63.2 tok/s** *(X Elite **54.7**, exact)* | **70.6 – 72.7 tok/s** | **78.8 tok/s** | **1.33× / 1.66×** |
| | **Code Decode** *(greedy / `T=0.7`)* | **47.8 tok/s** | **64.2** *(X Elite **62.9–65.4**)* / **66.2** (`1.10×` Leviathan) | **72.2 tok/s** | **88.4 tok/s** *(X Elite **78.9**)* | **1.37× / 1.85×** |
| | **Code-Edit Decode** *(cold / warm)* | **29.1 tok/s** | **131.3 / 164.4 tok/s** *(X Elite **210.3 – 225.9** 12c Burst-31, 100% bit-exact!)* | **107.9 / 125.3 tok/s** | **129.0 / 132.9 tok/s** | **5.65×** *(X Elite **7.76×**)* |
| **`Nanbeige4.3-3B`**<br>`Q6_K` + `DFlash2`<br>*(3B looped 44L dense; 100% bit-exact SHA)* | **2.4K / 1K Prefill** *(2K chunk)* | **71.1 / 80.5 tok/s** | **334.3 / 385.1 tok/s** *(**426.8** 2K; Wave 11B FFN `12.8 TOPS`!)* | **334.3 / 385.1 tok/s** *(strict prefill)* | **334.3 / 386.6 tok/s** *(strict prefill)* | **4.70× / 5.30×** |
| | **Prose Decode** | **14.9 tok/s** | **26.6 – 28.5 tok/s** *(exact)* | **100.4 tok/s** *(Loop-1 cascade!)* | **99.8 tok/s** | **1.91× / 6.74×** |
| | **Code Decode** | **14.8 tok/s** | **31.3 tok/s** *(exact)* | **99.3 tok/s** *(Loop-1 cascade!)* | **99.6 tok/s** | **2.11× / 6.73×** |
| | **Code-Edit Decode** *(cold / warm)* | **10.2 tok/s** | **78.8 / 90.2 tok/s** *(**5.6×** Plain, 100% bit-exact!)* | **88.0 tok/s** | **88.0 tok/s** | **8.84× / 8.84×** |

> **Zero-reload side-by-side `strict` + `:fast` + `:turbo` serving:**
> Add `fast_mode = true` to any model entry in `~/.config/oxe/models.toml` (or pass `--fast-alias <name>:fast --turbo-alias <name>:turbo` to `oxe-server`) to publish **`<model>`**, **`<model>:fast`**, and **`<model>:turbo`** in `/v1/models` from the **same resident process with 0 ms switch latency and 0 B extra RAM**. You can also override per request with HTTP header `X-Oxe-Mode: fast|turbo` or JSON `"oxe_mode": "fast"|"turbo"`.

### Quality & Precision Modes (`strict` vs `:fast` vs `:turbo`)

Every mode runs **100% strictly lossless prompt prefill** and shares the exact same resident weights. Switching back from `:fast` or `:turbo` to `strict` automatically reuses the strict prompt KV cache while rewinding any relaxed suffix (`fast_taint_pos` KV isolation), so strict output stays bit-exact.

| Mode | Quality & Guarantees | What Changes Under the Hood | Best Used For |
|---|---|---|---|
| **`<model>` *(Strict, default)*** | **100% strictly lossless** — mathematically identical tokens to plain autoregression (`temperature=0` bit-exact SHA-256; `temperature>0` exact Leviathan rejection sampling). | Zero approximations: full MoE routing, full attention, exact speculative verification (`delta = 0`), Hexagon HMX + Adreno `vk_attn` + `Tree-DFlash2`/`Tree-DSpark` + `SAM-15`. | Production coding, exact edits, math/logic, final verification, and anything requiring zero quality drift. |
| **`<model>:fast`** *(near-lossless)* | **Near-lossless** — preserves code logic, negations, tool JSON, stop tokens, and exact numbers (`0–9`) while allowing minor phrasing flexibility only when the model itself is already uncertain between near-tied words. | Gap12-adaptive relaxed verification (`delta = 0.80`, locks out automatically when top-1 beats top-2 by `>= 3.0`), **two-sided hard lock (`delta = 0`) on EOG/EOS/special/control tokens, digits `0–9`, comparison/logic operators (`= < > ! & |`), and logical/control keywords (`not`/`true`/`false`/`null`/`return`/`break`)**, tight `0.35×` margin on punctuation/delimiters/identifiers, gentle MoE tail-expert pruning on middle layers (`tau = 0.035`, edge layers untouched, floor `6/8` Qwen4 / `8/16` MiniCPM5), and QSA `512` / `>= 4K` landmark sparse attention. | Interactive agentic coding, everyday chat, drafting, and long-context iteration where you want `+25%–70%` faster decode with virtually indistinguishable quality. |
| **`<model>:turbo`** *(max speed)* | **High-speed / slight quality trade-off** — still keeps digits `0–9`, logic/comparison operators, negations, stop tokens, and `<tool_call>`/`<think>` markers strictly locked (`delta = 0`), but accepts broader synonym/wording substitutions and prunes more tail MoE experts & long-context attention chunks. May occasionally diverge more on subtle multi-step reasoning or tight edge-case code compared to `strict`/`:fast`. | Wider Gap12 relaxation (`delta = 1.40`, `gap_lock = 4.5`), stronger middle-layer MoE tail pruning (`tau = 0.05`, floor `5/8` Qwen4 / `6/16` MiniCPM5), and tighter decode attention windows (QSA `256` / 1 mid landmark chunk past 4K). | Rapid brainstorming, boilerplate scaffolding, summaries, bulk exploration, and latency-critical interactive loops where raw tok/s beats exact phrasing. |

> **Recommended standard lossless setup (Hexagon NPU + Adreno GPU + Lossless Speculation):**
> 1. **One-command BYO-SDK Hexagon NPU activation** (downloads Qualcomm's official Hexagon SDK 6.7.0.0 after you confirm Qualcomm's license, compiles our MIT `npu/oxn/dsp/` kernel locally into `liboxn_skel_v73.so`, and installs it — no Qualcomm files are ever redistributed by `oxe`):
>    ```sh
>    tools/setup-hexagon-npu.sh --download
>    # Or, if you already unpacked the Qualcomm Hexagon SDK locally:
>    tools/setup-hexagon-npu.sh --sdk /path/to/Hexagon_SDK
>    ```
>    *(Optional reversible Linux perf tuner for full Adreno + Oryon clocks: `sudo tools/snapdragon-perf-tune.sh --apply`, or persistent non-root FastRPC permissions via `sudo tools/setup-hexagon-npu.sh --install-udev`.)*
> 2. **Place the companion draft GGUF next to your model** (auto-discovered — or pass `--draft-model`):
>    - **`Qwen4-35B-A3B` (`UD-Q4_K_S`)**: pair with `Qwen4-35B-A3B-DFlash2-BF16.gguf` (`Tree-DFlash2 + SAM-15 + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered, skips `blk.40` MTP to save ~593 MiB RAM) + `--oxe-npu-prefill device --ubatch-size 2048`.
>    - **`MiniCPM5-15B-A2.5B` (`Q4_K_M`)**: pair with `MiniCPM5-15B-A2.5B-DSpark.gguf` (`Tree-DSpark + SAM-15 + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 2048` *(Adreno Vulkan `vk_attn` auto-enabled by default!)*.
>    - **`Nanbeige4.3-3B` (`Q6_K`)**: pair with `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` (native `DFlash2 + SAM + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 2048` *(Adreno `vk_attn` Wave 3 `Q8 GQA=6` + Hybrid GPU/CPU KV-head split auto-enabled!)*.
>
> *(The public `linux-aarch64` release tarball ships with `--oxe-npu-prefill device` host support and auto-detected Adreno Vulkan attention already compiled in, and also works CPU-only out of the box if you skip NPU activation. See [step-by-step NPU setup](#replicating-qwen4-35b-a3b--memlat--hexagon-npu-prefill-on-snapdragon-x) below.)*

### What's New in `oxe v0.5.17`

- **Wave 12B MiniCPM5 `W4A8` MoE Prefill Breaker (`npu/oxn/dsp/oxn_moe_ffn.c`, `oxn_moe_w4a8_hvx.h`, `crates/model/src/npu_prefill.rs`, `engine/prefill.rs`)**:
  - Eliminated the `~700 ms` single-thread repacking stall by building `W4a8HostBank` before `LayerHotCache::new()` and threading zero-repack host-bank `memcpy` through `LayerHotCache::new()` and all 4 `update_and_promote()` sites; auto-raised `OXE_NPU_MOE_PCT` to `85%` (`min_np = 8`) for `MOE_KIND_W4A8`.
  - Collapsed the double serial `Up → Down` HVX barrier into a single fused barrier, removed pre-HMX UDMA waits via non-blocking `moe_dma_ready()`, and overlapped `obuf` DDR writebacks (`0` HVX stack spills, `0` T0 HVX ops, **`+10.0%–10.3%`** on live Hexagon v73 at real MiniCPM5 `R=1..2`, **`2.96×–3.32×`** over `Q4_K`, **`11.70 TOPS`** on `2560×1024`).
  - Live 12-core Snapdragon X Elite (`X1E80100`) 2.1K MiniCPM5 prefill jumped from `440–464 tok/s` (`v0.5.16`) to **`669.2 tok/s` warm median (`717.9 tok/s` peak, `695.0` cold — `+15.5%` over `v0.5.16`'s `579.3 tok/s` record!)**, while default `:strict` W8 also climbed to **`585.8 tok/s`** (**9/9 bit-exact SHA-256**).
- **16-Lane Single-Unpack SMMLA Everywhere + Qwen4 `T=1..25` Parity & Barrier Elimination (`crates/kernels-sys/`, `crates/qwen4exp/`)**:
  - Lifted `OXE_VL_MAX_LANES` from `8 → 16` across all 5 quant types (`Q4_K`/`Q5_K`/`Q6_K`/`Q8_0`/`Q3_K` with `MAX_PRE_NB = 48` for large `K`), `pf_expert_lut4_vl`, Qwen4's `415 MiB` `Q6_K` `lm_head`, `flash_fuse_hc.inc`, `flash_fuse_ffn.inc`, and `qwen4_experts.rs` — pushing **12-core Snapdragon X Elite Qwen4 Strict warm rename to a new `147.4 tok/s` record (`+12.7%` over `v0.5.16`'s `130.7 tok/s`, `8.88×` `llama.cpp`!)**.
  - Made fused `fg_ssm_conv_silu_l2_op` verify- and tree-aware (removing **60–90 verify barriers**), widened `fg_sigmoid_op` scalar `expf` to `4 * FG_GRAPH_SLOTS`, and widened `fuse_router_op`'s `vec_dot` path to `nt <= FG_GRAPH_SLOTS` (`3/3` bit-exact SHA-256 on warm rename).
- **Qwen4 Wave 11B `W8A8` Dense HMX + RAM-Headroom-Bounded `W4a8HostBank` (`crates/qwen4exp/src/npu_prefill.rs`, `qwen4_experts.rs`, `crates/server/src/qwen4_engine.rs`)**:
  - Wired opt-in `OXN_W8A8=auto` (`k_blk = 512` wrap-safe signed 24-bit HMX + fused `W8A8_F_SWIGLU` `shexp` with cross-session 4-PD safety) onto Qwen4's dense linears with full `arith_id`, `state_id`, and `ARITH_KNOBS` isolation, plus demand-paged CLOCK `W4a8HostBank` (`OXE_W4A8_HOST_BANK_MB`, strictly bounded below `post_load_avail - 5 GiB` for zero-OOM `MemorySwapMax=0`).
- **Tightened Two-Wave Conditional `Head` + Opt-in 0-ULP Two-Wave Split-Loop Nanbeige Verify (`crates/model/src/engine.rs`, `dflash.rs`)**:
  - Tightened Two-Wave Conditional `Head` to `min(6, first_low_prob_lane)` at `surv <= 0.25` (100% bit-exact), and added opt-in 0-ULP `OXE_NANBEIGE_SPLIT_VERIFY=auto|1` (kept `off` by default after empirical 8-core `Nanbeige4.3-3B` testing showed 2× Loop-2 weight streaming on Wave B regresses DRAM-bound decode). *(See [GitHub Releases](https://github.com/oxstack/oxe/releases) for earlier `v0.5.x` changelogs.)*

### Core Snapdragon X Architecture

- **Lossless Speculation**: `Tree-DFlash2` (Qwen4, Nanbeige) & `Tree-DSpark` (MiniCPM5) + `SAM-15` + cross-turn `WorkspaceSam` + `Ouroboros` / Token Recycling + exact Sequoia 2D Tree-DP + exact Leviathan `T>0` rejection sampling.
- **Tri-Heterogeneous Compute**: Hexagon v73 HMX (`OXN_OP_HC_CHAIN`, `OXN_OP_MOE_FFN`, `OXN_OP_BATCH`, native `Q4_K`/`Q5_K`/`Q6_K` & W8, zero-copy hot-expert `rpcmem` slabs) + zero-dependency Mesa Turnip Adreno Vulkan `vk_attn` (`GQA=6/8/16`, `Q8 DP4A`, Hybrid GPU+CPU KV-head split) + ARMv8.6 Oryon `i8mm`/`dotprod` NEON microkernels & DualPipe overlap.
- **Zero-Reboot & OOM-Immune Memory Management**: automatic FastRPC slab/session expansion (`128 → 32 MiB`, `1 → 4` CDSP PDs), `SwapFree`-aware expert residency under `MemorySwapMax=0`, `Q8_0`/`Q4_0` compact KV (up to 256K context), async `io_uring` `O_DIRECT` SSD streaming, and multi-turn `StateStore`/`PrefixStore` caching (`320–400 ms` turn-2 TTFT).

### Snapdragon X Hardware Sizing (16 GiB vs 32 GiB Shared RAM)

| Machine RAM | Recommended Setup | Typical Context | Notes |
|---|---|---|---|
| **32 GiB** *(X Elite / X Plus)* | **`Qwen4-35B-A3B` `UD-Q4_K_S` + `Tree-DFlash2 + SAM`** (flagship) or **`MiniCPM5-15B-A2.5B` `Q4_K_M` + `Tree-DSpark + SAM`** (multitasking) | **64K – 256K** | 256/256 experts 100% resident (`20.9–21.9 GiB` RSS for Qwen4, `10.6–12.0 GiB` for MiniCPM5) + Hexagon HMX (`--ubatch-size 2048`) + SSD prefix cache. |
| **16 GiB** *(X Elite / X Plus)* | **`MiniCPM5-15B-A2.5B` `Q4_K_M` + `Tree-DSpark + SAM`** (best 16 GiB MoE, `~10.6–12.0 GiB` RSS) or **`Nanbeige4.3-3B` `Q6_K`** (ultra-compact) | **16K – 64K** | Fits comfortably inside 16 GiB unified RAM with zero swapping and full Hexagon NPU + Adreno `vk_attn` acceleration; Qwen4 `UD-IQ2_M` / SSD-streamed `UD-IQ3_S` also supported. |

### 1,000,000-Token (`1M`) Bit-Exact Context in `868.7 MiB` KV RAM (`22.5×` Less RAM than `llama.cpp`)

With `OXE_QWEN4_NVME_KV=auto`, `oxe` keeps Qwen4-35B-A3B's tiny Indexer-K (`610.4 MiB`) + a bounded `256 MiB` Clock hot cache in RAM while streaming cold 4 KiB-aligned K/V pages from NVMe via `io_uring READ_FIXED` (`0.89–0.94 ms` steady gather, **0-ULP bit-exact `memcmp == 0`**):

| Engine / KV Configuration (`Qwen4-35B-A3B` `UD-Q4_K_S`, `1M` ctx) | KV Cache RAM | Total RAM Needed (Model + KV + Runtime) | Fits in 32 GiB RAM (`MemorySwapMax=0`)? |
|---|---:|---:|---|
| **Standard `llama.cpp` default (`FP16` KV)** | **~19.7 GiB** (`19.07 GiB` K/V + `0.60 GiB` Indexer-K) | **~41–43 GiB** | **No** (OOMs / swaps heavily) |
| **`llama.cpp` quantized KV (`-ctk q8_0 -ctv q4_0`)** | **8.34 GiB** (`7.75 GiB` K/V + `0.60 GiB` Indexer-K) | **~30–31 GiB** | Barely / OOMs with desktop + OS |
| **`oxe` NVMe-Paged QSA (`0-ULP` bit-exact)** | **`868.7 MiB` (`0.85 GiB`)** *(**22.5×** smaller than FP16!)* | **~22–23 GiB** | **Yes** — ~9 GiB free headroom, zero swap |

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

   `oxe models add` automatically wires `--oxe-npu-prefill auto`, `--ubatch-size 2048`, and any
   companion lossless drafter (`--draft-model`), and `oxe serve` automatically injects
   `OXN_ATTENDED=1`, `FASTRPC_LIB`, and `DSP_LIBRARY_PATH` plus enables Wave 10 HMX
   FlashAttention-2 (`OXE_NPU_ATTN=auto`) and Adreno Vulkan prefill (`OXE_VK_ATTN=auto`) out of
   the box while keeping `:strict` speculative verify 100% on CPU for bit-exact parity. To pin
   the full configuration explicitly in `~/.config/oxe/models.toml` (including side-by-side
   `:fast` and `:turbo` aliases):

   ```toml
   [environment]
   OXN_ATTENDED = "1"
   FASTRPC_LIB = "/usr/lib/libcdsprpc.so"
   DSP_LIBRARY_PATH = "/home/YOUR_USER/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"

   [models.qwen4-35b-a3b-local]
   model = "/path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
   fast_mode = true
   turbo_mode = true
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
   fast_mode = true
   turbo_mode = true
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
       companion draft GGUFs, runs adaptive tree/burst verification (`Burst-24` Qwen4 / `Burst-31`
       MiniCPM5) with exact virtual-pool QSA top-K scoring past 2,048 tokens and Mid-Verify Lane
       Dropping, swap-aware expert residency, reclaimed prefill scratch, and compact `12.7 KiB/tok`
       KV (`Q8_0` K + `Q4_0` V, up to 256K ctx).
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
