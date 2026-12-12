# oxe

High-throughput CPU + Hexagon NPU inference for large mixture-of-experts GGUF models on
Snapdragon X laptops and mini-PCs under Linux (aarch64), including native `Qwen4-35B-A3B` and
Flash SSD-streamed MoE execution.

## Snapdragon X `v0.5.14` Performance — `llama.cpp` vs `oxe` Strict (Lossless) vs `:fast` vs `:turbo`

Apples-to-apples benchmark on the **exact same machine, exact same GGUF files, exact same prompts, and exact same memory cgroup** (`MemorySwapMax=0`, `--ctx-size 16384`, `--ubatch-size 2048`, `temperature=0`, `enable_thinking=false`) on a **~$600 Lenovo IdeaCentre Mini** *(8-core Snapdragon X Plus `X1P42100`, 32 GiB unified RAM, Linux aarch64, SCMI MEMLAT active)*, with **12-core Snapdragon X Elite (Lenovo Yoga Slim 7x, 6-SP Adreno X1-85)** cross-validation below:
- **Baseline (`llama.cpp`)**: upstream `ggml-org/llama.cpp` (`a4b2f3b`, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` -> `-mcpu=oryon-1+dotprod+i8mm`, `-t 8 -tb 8 -c 16384 -ub 2048 --jinja`).
- **`oxe v0.5.14` Strict *(Default — 100% Lossless)***: **Wave 10 Hexagon v73 HMX FlashAttention-2 (`OXN_OP_ATTN = 19`, `cos = 0.9999999`)** in DualPipe (`OXE_NPU_ATTN=auto` — zero-copy `Attn(OUT_HMX_TILES) → out_proj` + 3-way `HMX || Adreno || CPU` overlap!) + Wave 9 HMX (`43/43` Nanbeige `OXN_GF_SWIGLU`, `OXN_MOE_F_GATHER_ROWS`) + Wave 4 Adreno Vulkan `vk_attn` + **0-ULP bit-exact `i8mm` `SMMLA` `QK^T`** + lossless `Tree-DFlash2`/`Tree-DSpark` + MoE adaptive **Burst-31 / Burst-24** + exact Leviathan `T>0` sampled speculation.
- **`oxe v0.5.14` `:fast` & `:turbo` *(Opt-in Side-by-Side, 0 ms switch / 0 B extra RAM)***: served simultaneously on the **same loaded `oxe-server` process** (`<model>`, `<model>:fast`, `<model>:turbo`, zero reload, strict `fast_taint_pos` KV isolation) with **zero-redecode `i8mm` USMMLA `Q8_0` PV + attention-sink (`pos < 4`) & tail (`16`) FP32 pinning (`47×–1,356×` lower outlier error, `cos = 1.00000000`, `1.61×–3.67×` faster PV!)**, Gap12-adaptive relaxation, 64 KiB 2-bit digit/operator/negation/special lock tiers, and layer-adaptive/singleton MoE pruning.
- **Verified Overhead, Memory & Idle Gate (`v0.5.14`, `MemorySwapMax=0`)**:
  - **Added `oxe` HTTP/OpenAI overhead** (`wall − (prompt_ms + decode_ms)`): **`1.07–1.97 ms`** median on `snapdragon-x-plus`, **`0.95–1.11 ms`** median on `Yoga`!
  - **Peak `VmHWM` / `RSS`**: **`7.06 GiB`** (`Nanbeige4.3-3B`), **`10.74–10.95 GiB`** (`MiniCPM5-15B-A2.5B`), **`14.76–22.04 GiB`** (`Qwen4-35B-A3B`).
  - **Idle CPU footprint**: **`0.00%–0.25%`** across ALL 3 models (Qwen4 dropped **`24×`** from `6.00% → 0.25%`; Yoga MiniCPM5 **`0.00%`**!).

| Model & Quant | Workload | **`llama.cpp`** *(upstream `a4b2f3b`)* | **`oxe` Strict** *(100% lossless default)* | **`oxe :fast`** *(zero-reload near-lossless)* | **`oxe :turbo`** *(zero-reload max speed)* | Speedup vs `llama.cpp` *(Strict / Peak)* |
|---|---|---:|---:|---:|---:|---:|
| **`Qwen4-35B-A3B`**<br>`UD-Q4_K_S` + `DFlash2`<br>*(35B MoE, 3B active; 8c Mini / 12c Yoga)* | **5.5K Prefill** *(TTFT)* | **55.8 tok/s** *(99.5s)* | **278.2 tok/s** *(19.9s; Yoga 1-PD **302.9–316.1**)* | **278.2 tok/s** *(strict prefill)* | **278.2 tok/s** *(strict prefill)* | **5.00×** *(Yoga **5.66×**)* |
| | **5.5K Context Decode** | **17.7 tok/s** | **28.7 tok/s** *(Yoga **32.3**)* | **38.6 tok/s** | **44.7 tok/s** | **1.62× / 2.53×** |
| | **Prose Decode** | **20.1 tok/s** | **29.6 – 34.9 tok/s** *(exact SHA)* | **47.6 tok/s** | **33.1 – 36.0 tok/s** | **1.74× / 2.37×** |
| | **Code Decode** *(greedy / `T=0.7`)* | **22.5 tok/s** | **31.7 – 32.9** *(Yoga **50.5**)* / **35.7** *(Yoga **54.6**)* | **38.2 tok/s** *(Yoga **50.2**)* | **42.2 tok/s** *(Yoga **55.7**)* | **1.59×** *(Yoga **2.48×**)* |
| | **Code-Edit Decode** *(cold / warm)* | **16.6 tok/s** | **72.1 / 89.2 – 90.6 tok/s** *(exact SHA)* | **73.6 / 94.7 tok/s** | **77.4 / 92.9 tok/s** | **5.46× / 5.70×** |
| **`MiniCPM5-15B-A2.5B`**<br>`Q4_K_M` + `DSpark`<br>*(15B MoE, 2.5B active; 4/4 bit-exact SHA)* | **2.1K Prefill** *(2K chunk)* | **122.7 tok/s** | **460.9 – 471.8 tok/s** *(**535.7** 2K; Yoga **530.0**)* | **471.8 tok/s** *(strict prefill)* | **471.8 tok/s** *(strict prefill)* | **3.85×** *(chunk **4.37×**)* |
| | **2.1K Context Decode** | **40.3 tok/s** | **42.7 – 44.4 tok/s** *(exact)* | **46.9 – 51.0 tok/s** | **52.9 tok/s** | **1.10× / 1.31×** |
| | **Prose Decode** | **47.6 tok/s** | **63.2 tok/s** *(exact)* | **70.6 – 72.7 tok/s** | **78.8 tok/s** | **1.33× / 1.66×** |
| | **Code Decode** *(greedy / `T=0.7`)* | **47.8 tok/s** | **60.1 – 62.3** / **66.2** (`1.10×` Leviathan) | **72.2 tok/s** | **76.7 tok/s** | **1.30× / 1.60×** |
| | **Code-Edit Decode** *(cold / warm)* | **29.1 tok/s** | **114.2 / 160.8 – 164.3 tok/s** *(exact Burst-31!)* | **96.0 / 125.3 tok/s** | **129.0 / 132.9 tok/s** | **5.65× / 5.65×** |
| **`Nanbeige4.3-3B`**<br>`Q6_K` + `DFlash2`<br>*(3B looped 44L dense; 4/4 bit-exact SHA)* | **2.4K / 1K Prefill** *(2K chunk)* | **71.1 / 80.5 tok/s** | **322.5 – 334.3 / 385.1 tok/s** *(**426.8** 2K chunk!)* | **334.0 / 382.7 tok/s** *(strict prefill)* | **334.3 / 386.6 tok/s** *(strict prefill)* | **4.70× / 5.30×** |
| | **Prose Decode** | **14.9 tok/s** | **27.1 – 28.5 tok/s** *(exact)* | **26.9 tok/s** | **26.2 – 27.4 tok/s** | **1.91×** |
| | **Code Decode** *(greedy / `T=0.7`)* | **14.8 tok/s** | **29.5** *(+19.4% `i8mm` SMMLA!)* / **21.7** | **30.8 tok/s** *(sink-pinned `I16`)* | **29.4 – 29.7 tok/s** | **1.99× / 2.08×** |
| | **Code-Edit Decode** *(cold / warm)* | **10.2 tok/s** | **44.1 / 63.7 – 76.7 tok/s** *(exact)* | **46.1 / 82.7 tok/s** | **44.3 / 82.8 tok/s** | **7.52× / 8.12×** |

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

### What's New in `oxe v0.5.14`

- **Wave 10 Hexagon v73 HMX FlashAttention-2 (`OXN_OP_ATTN = 19`, `npu/oxn/dsp/oxn_attn.c`, `crates/oxn/`, `crates/model/`)**:
  - Whole-KV-head VTCM-resident (`<= 8192` tok) + streaming causal FlashAttention-2 exploiting Hexagon's `oxn_out_idx == oxn_act_idx` layout identity (zero transpose between HMX `QK^T` → 4×HVX FP32 online softmax → HMX `PV`), fused `ATTN_F_GATED` sigmoid, and zero-copy `OXN_OP_BATCH Attn(OUT_HMX_TILES) → out_proj` chaining (**`cos = 0.9999999`** vs FP32, **`1.06–1.10 TFLOPS`** live on silicon, **`2.55×–3.8×`** faster than Adreno X1-45!).
  - Wired into DualPipe (`OXE_NPU_ATTN=auto|hybrid|only|off`) with full Wave 9 skeleton backward compatibility: lifts **MiniCPM5 2.1K prefill to `460.9–471.8 tok/s`** (`535.7 tok/s` 2K chunk on `snapdragon-x-plus`, **`530.0 tok/s` median on 12-core Yoga**), **`+17%–28%`** in 2-session fallback, and **`+32%–40%`** on GPU-off Nanbeige!
- **Zero-Redecode `i8mm` `Q8_0` Attention (`v0.6.0` Backports #1 & #3, `crates/kernels-sys/`, `crates/model/src/engine/fattn.rs`)**:
  - **0-ULP bit-exact `i8mm` `SMMLA` `QK^T`** (`oxe_dot_q8_tile_hoist_smmla`) accelerating **both `:strict` and `:fast`** (**Nanbeige strict code decode jumped `+19.4%` from `24.7 → 29.5 tok/s`**, exact SHA-256!).
  - **Attention-sink (`pos < 4`) + recency-tail (`16`) FP32 pinning in `i8mm` USMMLA `Q8_0` PV (`oxe_pv_q8_int_pinned`)** for `:fast`/`:turbo` (`47×–1,356×` lower outlier error, `cos = 1.00000000`, `1.61×–3.67×` faster PV; lifts **Nanbeige `:fast` code to `30.8 tok/s`**!).
- **`0.00%–0.25%` Idle CPU Quiescence & Zero Overhead (`crates/qwen4exp/src/io.rs`, `crates/sched/src/lib.rs`)**:
  - Fixed `oxf-io0..3` and `DetachedPool` timeout spin resets plus `qwen4-prewarm` 20 Hz wakeups — dropping **Qwen4 idle CPU `24×` from `6.00% → 0.25%`** and **MiniCPM5 to `0.00%–0.25%`**, with **`0.95–1.97 ms` median HTTP/Oxe overhead**!
- **OX Stack Website Showcase Contract (`docs/website-showcase.md`, `AGENTS.md`, closes #67)**: publishes structured `oxe-benchmarks` JSON directly from `oxstack/oxe` for automatic sync to `https://oxstack.eu/oxe`. *(See [GitHub Releases](https://github.com/oxstack/oxe/releases) for earlier `v0.5.x` changelogs.)*

### Core Snapdragon X Architecture

- **Lossless Speculation**: `Tree-DFlash2` (Qwen4, Nanbeige) & `Tree-DSpark` (MiniCPM5) + `SAM-15` + cross-turn `WorkspaceSam` + `Ouroboros` / Token Recycling + exact Sequoia 2D Tree-DP + exact Leviathan `T>0` rejection sampling.
- **Tri-Heterogeneous Compute**: Hexagon v73 HMX (`OXN_OP_HC_CHAIN`, `OXN_OP_MOE_FFN`, `OXN_OP_BATCH`, native `Q4_K`/`Q5_K`/`Q6_K` & W8, zero-copy hot-expert `rpcmem` slabs) + zero-dependency Mesa Turnip Adreno Vulkan `vk_attn` (`GQA=6/8/16`, `Q8 DP4A`, Hybrid GPU+CPU KV-head split) + ARMv8.6 Oryon `i8mm`/`dotprod` NEON microkernels & DualPipe overlap.
- **Zero-Reboot & OOM-Immune Memory Management**: automatic FastRPC slab/session expansion (`128 → 32 MiB`, `1 → 4` CDSP PDs), `SwapFree`-aware expert residency under `MemorySwapMax=0`, `Q8_0`/`Q4_0` compact KV (up to 256K context), async `io_uring` `O_DIRECT` SSD streaming, and multi-turn `StateStore`/`PrefixStore` caching (`320–400 ms` turn-2 TTFT).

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
