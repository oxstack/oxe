# oxe · Multi-Silicon Local AI Engine

Run Qwen4-35B, MiniCPM5-15B, Nanbeige4.3-3B, and FLUX.2 Klein locally on **Snapdragon X Elite and Snapdragon X Plus (Linux)** or **Apple Silicon (macOS and Linux)** with **oxe v0.11.2**. On Snapdragon X Elite, MiniCPM5 reached **228.08 tok/s** on lossless `:strict` warm edits in the v0.10.0 benchmark (**48.84×** vs llama.cpp v1.2.0).

[Download for Mac (.dmg)](https://github.com/oxstack/oxe/releases/download/v0.11.2/OXE-Arcade-v0.11.2-darwin-aarch64.dmg) · [Why choose oxe?](#why-choose-oxe) · [Install](#quick-start) · [Compare hardware](#oxe-v0100-vs-llamacpp-v120) · [Generate images](#local-images-and-deep-hibernation) · [Serve models](docs/SERVE.md) · [MCP setup](docs/AI_SETUP.md)

## Choosing a mode

| Chat mode | Best for | Speed and quality | RAM, disk and switching |
| --- | --- | --- | --- |
| **Exact** · base ID or `:strict` | Coding, math, verification | Lossless for the installed model, with repeatable results at the same settings and seed. | Uses the model's usual memory. |
| **Fast** · `:fast` | Everyday work with long prompts | Starts replying sooner on supported hardware. Quality stays close to Exact, with protections for code syntax and tool calls when checking guesses. | Accelerator settings can require extra working RAM or a model reload. |
| **Turbo** · `:turbo` | Rapid iteration, summarization | Aims for the fastest replies by loosening checks on guesses. Optional shortcuts for long prompts can reduce accuracy, as can the looser checks for math, code and facts. | Helper models can use extra RAM and disk. A different launch profile reloads the model. |
| **1M Context** · `:1m` | Whole repositories, large documents | Keeps exact math and supports a 1M-token context. Older parts of the conversation take longer to read back. | Moves older chat history to SSD to save RAM. Reloads the model on switch. |

Run `oxe models list` for the configured route IDs, context limits and switch costs. Routes that share a loaded model switch instantly. [Serving and mode setup](docs/SERVE.md#choosing-a-mode)

## What’s new in v0.11.2

- **Snapdragon Qwen4 Hexagon MoE fallback fix (`2.7–3.5×`) & standalone DSP auto-probe:** Standalone `oxe-server --engine qwen4 --oxe-npu-prefill device` now auto-loads the bundled Hexagon v73 skeleton (`caps=0xffffffff`) without manual `ADSP_LIBRARY_PATH`, and empty 32 GiB `OXN_W4A8_MOE=1` admission cleanly falls back to native Hexagon HMX MoE (`12` hot rpcmem slots/layer, `ubatch=2048`) instead of dropping all 40 layers to CPU. On **Snapdragon X Plus** (32 GiB, ABBA), 4K `OXN_W4A8_MOE=1` fallback jumped **105.70 → 286.88 tok/s cold (2.71×)** and **114.62 → 398.08 tok/s warm (3.47×)**, and 10K jumped **104.30 → 320.00 tok/s cold (3.07×)** and **112.06 → 362.51 tok/s warm (3.23×)** (`384/384` strict parity, `0 B` swap; native non-fallback repeats stayed flat at `409.65` warm 4K `:fast` median). On **Snapdragon X Elite** (32 GiB, single-pass 65K `DFlash2-BF16` real-world check), 4K `OXN_W4A8_MOE=1` fallback jumped **69.3 → 149.8 tok/s cold (2.16×)** and **128.5 → 357.6 tok/s warm (2.78×)**, while default `:strict` reached **335.3 tok/s** warm 4K prefill / **73.9 tok/s** DFlash2 decode (vs `322.0 / 70.3` on `v0.11.1`) and **263.7 / 61.7 tok/s** at 10K (vs `260.3 / 59.8`). [#823](https://github.com/oxstack/oxe/pull/823) · [Track A X Plus lab note](docs/lab-notes/V012-MOE-TRACK-A-X-PLUS.md) · [X Elite single-pass check](docs/lab-notes/V0112-QWEN4-X-ELITE-CHECK.md)
- **Plain-language mode selection everywhere:** Clear Exact (`:strict`), Fast (`:fast`), Turbo (`:turbo`), and 1M Context (`:1m`) guidance across `oxe models list`, `oxe status`, `oxe doctor`, `oxe setup`, `oxe use`, `/v1/models`, OXE Arcade, and docs, plus explicit `--model ID` selection for `:turbo`/`:1m` in `oxe use`. [#822](https://github.com/oxstack/oxe/pull/822)
- **Prompt-repeat cache-taint isolation & archived MoE prefill lab notes:** Fixed `cache.rs` so exact prompt repeats never pair clean Token #1 logits with `:turbo`-tainted live or parked KV sessions, and archived physical Snapdragon X Plus negative-result measurements for layer-major super-batching, streaming grouped W4A8, and `:turbo` pyramid routing. [#827](https://github.com/oxstack/oxe/pull/827) · [Full v0.11.2 changelog](CHANGELOG.md#v0112)

## What’s new in v0.11.1

- **MiniCPM5 18K–64K Hexagon NPU attention, decode & zero HTTP 500s:** Dynamic Hexagon NPU attention KV staging keeps long coding-agent contexts on the NPU past 16K up to 64K and fixes the decode-pressure NPU restore HTTP 500 seen in v0.11.0. On **Snapdragon X Elite** (32 GiB), pooled strict 18K–21K decode jumped **19.08 → 29.37 tok/s (+53.9%)** in the 256-token pair, mean warm edits fell **644.94 → 514.39 ms** (`:strict`) and **844.32 → 673.80 ms** (`:fast`), and all **201/201** requests succeeded (`356/356` strict parity, `0 B` swap, exact CMA recovery; worst-case edit variance under contention and a `1.42%` strict prefill dip are noted in the receipt). On **Snapdragon X Plus**, `:fast` 18K cold prefill dropped **112.99 → 40.34 s (2.80×)**, 21K warm prefill jumped **51.40 → 214.31 tok/s (4.17×)**, 256-token 20.1K sustained `:fast` decode rose **6.95 → 26.26 tok/s (3.78×)** (while 64-token automatic `:fast` pooled warm decode dipped `26.06 → 20.73 tok/s`), and fixed-grouping `:strict` 21K RSS+DMA dropped **-3.46 GiB**. [#819](https://github.com/oxstack/oxe/pull/819) · [#820](https://github.com/oxstack/oxe/pull/820) · [X Elite replay](docs/lab-notes/MINICPM5-X-ELITE-REPLAY.md) · [X Plus long-context](docs/lab-notes/MINICPM5-SNAPDRAGON-LONG.md)
- **FITQ 2.0 multi-silicon upgrades & honest GGUF vs FITQ 2.0 guide:** Batched Apple Metal FITQ 2.0 shaders, Apple M2 Linux Vulkan cooperative-matrix FITQ 2.0, Oryon ARM64 kernels, Hexagon prefill pipelining, BF16 KL packing, and native Qwen4 MTP-5/SAM/ToolSam — paired with [docs/FITQ2.md](docs/FITQ2.md) showing GGUF remains fastest on Snapdragon while FITQ 2.0 targets RAM-constrained Apple Silicon Metal / GPU workloads. [#810](https://github.com/oxstack/oxe/pull/810)–[#817](https://github.com/oxstack/oxe/pull/817) · [Full v0.11.1 changelog](CHANGELOG.md#v0111)
- **Qwen4 DFlash2-Agent benchmark note:** Measured **+34.6% to +44.1%** on coding-agent & tool-calling turns (trading `-8.2%` to `-14.7%` on plain prose/non-tool edits) with drop-in `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` on Snapdragon X Plus. [#818](https://github.com/oxstack/oxe/pull/818) · [DFlash2-Agent lab note](docs/lab-notes/V012-QWEN4-DFLASH2-AGENT-X-PLUS.md)

## What’s new in v0.11.0

- **Native FITQ 2.0.** Pack large models in tiles with `oxe pack-fitq2`, choose a KL-calibrated **3.0–3.5 bpw** budget and open local models from OXE Arcade. In a Snapdragon X Plus preview, Qwen4 restored a parked 96-token prefix from RAM in **46.5 ms** versus **9,712.1 ms** for replay in v0.10.2 (**209× faster**). All 26 strict output IDs matched plain decoding. [Native parity](docs/lab-notes/V011-W3-FITQ2-NATIVE-PARITY-1.md) · [Mixed bitrate](docs/lab-notes/V011-W3-MIXED-35BPW-KLD-1.md)
- **Metal on Apple M4 Pro.** With a populated pipeline archive and an intervening shader compile, median preparation fell from **707.3 to 40.0 ms** (17.7× faster). Opt-in Bitonic Top-64 selection (`OXE_METAL_TOPK=1`) ran **3.51–3.52× faster** and QSA took less GPU time at **18/18** tested sizes. The opt-in FITQ 2.0 shader cut four-row `Fq3p5` projection time **27.7%**. The small end-to-end fixture was faster on CPU. [Pipeline measurements](docs/lab-notes/V0110-W1-METAL-PSO-BITONIC-1.md) · [FITQ shader timings](docs/lab-notes/V011-W3-FITQ2-METAL-1.md)
- **Coding agents and concurrent chats.** Codex, Claude Code and Chat Completions now use target-verified tool drafts. On Snapdragon X Elite, continuous `:strict` Qwen4 batching defaults to four clients (`37.22` shared / `40.40` unrelated aggregate tok/s), and eight clients (`OXE_BATCH_MAX_SEQS=8`) with a shared prompt prefix delivered **50.63 aggregate tok/s** end to end versus **27.06** for one chat. In a separate test, the opt-in DFlash2 ↔ MTP-3 cascade with MTPV1 shortlists gained **9.59%** in pooled decode, while slowing strict warm edits and relaxed code generation. [HTTP batching](docs/lab-notes/V011-W1-CONTINUOUS-BATCHING-1.md) · [Cascade results](docs/lab-notes/V011-W2-SPEC-CASCADE-MTPV1-1.md)
- **Snapdragon and Apple M2 Linux.** In relaxed `:fast`/`:turbo` modes (`OXN_W4A8_MOE`, off for `:strict`), Qwen4 falls back to CPU per layer when W4A8 experts do not fit. Grouped HMX verification remains opt-in for relaxed modes. On a fanless Apple M2, median cold `:strict` 4K prefill rose **8.06%** for MiniCPM5 and **2.24%** for Nanbeige including thermal pauses. [W4A8 measurements](docs/lab-notes/V011-W2-W4A8-PARTIAL-VERIFY-1.md) · [Apple M2 measurements](docs/lab-notes/V011-W4-M2-LINUX-PREFILL-1.md)
- **Desktop and updates.** Check expert residency, batch width and time to first tool call in `oxe status` and OXE Arcade. Linux aims to free more memory before loading large models. `oxe update` detects stalls and resumes interrupted downloads. [Full v0.11.0 changelog](CHANGELOG.md#v0110)

[See the v0.11.0 benchmark conditions](#v0110-preview-measurements)

## What’s new in v0.10.2

- **Linux desktop headroom.** In v0.10.2, `OXE_DESKTOP_RECLAIM=auto` uses cgroup v2 to move cold desktop pages into swap before model launch, protect the compositor and audio memory floors, and keep `oxe.service` at `MemorySwapMax=0`. This helps keep 35B MoE models fully resident on 32 GiB Linux desktops. [#796](https://github.com/oxstack/oxe/pull/796)

## What’s new in v0.10.1

- **OXE Arcade on ARM64 Linux** can update its native bundle in-app. Standalone `oxe` installs can also update Arcade from the idle timer and prune old engine versions that are no longer needed for rollback. [#792](https://github.com/oxstack/oxe/pull/792)
- **Cold conversation restores** use bounded parallel KV prefetch. On Snapdragon X Elite, median Qwen4-35B-A3B UD-Q4_K_S preload time fell **11.6%–25.5%** versus v0.10.0 across 4K–65K restored tokens. [#793](https://github.com/oxstack/oxe/pull/793) · [Cold-restore measurements](https://github.com/oxstack/oxe/blob/7d85e66893a91883734579749cd20d22b4635d31/docs/lab-notes/V0101-TRACK13-PERMALLOY-ARM64-1.md#cold-conversation-restore)

## Why choose oxe?

- **True Multi-Silicon Execution (Zero Vendor SDK):** Bare-metal hand-written ARM64 `.S` assembly + 45 TOPS Hexagon v73 HMX NPU (compiled with upstream open LLVM, zero proprietary Qualcomm SDK) + Apple Metal/SME2 + Adreno Vulkan.
- **Lossless chat by default.** Exact preserves the installed model's output, with greedy parity checks and optional `"exactness": true` or `"verify": true` receipts. Fast and Turbo offer shorter waits on supported hardware.
- **Zero-Swap, Zero-CMA-Loss Memory & Thermal Safety:** Hard-bounded SLRU residency, `0 B` swap under `MemorySwapMax=0`, `0 B` net CMA loss, thermal-protected 16 GiB execution (`0` major faults on Apple M2 Linux), and deep hibernation so LLMs, FLUX.2 Klein image generation (**7.90 s** `512²` on X Elite), and speech coexist cleanly on a single laptop.
- **Drop-In Local Coding & Desktop Stack (`OXE Arcade` + OpenAI/Anthropic/Codex APIs):** Signed & Apple-notarized macOS `.dmg` + ARM64 Linux bundle, native `/v1/chat/completions`, `/v1/responses` (Codex CLI), and `/v1/messages` (Claude Code), live throughput telemetry, one-click **Advertise to Clients**, **Unload from RAM**, and **Home Fleet** clustering.

## oxe v0.10.0 vs llama.cpp v1.2.0

**tok/s** · Higher is faster. The oxe rows are verified 3-pass medians from the v0.10.0 benchmark campaign on physical silicon. LLMs default to 100% lossless **`:strict`** decoding (verified exact against plain greedy decoding across all four chips with `0 B` swap and `0` CMA allocation failures). Reloadable **`:fast` / `:turbo`** rows show the faster speed-mode median when it beats `:strict`. Speed modes can trade exact token identity through lossy W4A8 HMX prefill or relaxed speculative verification with two-sided control locks. [Pinned v0.10.0 results and lab notes](https://github.com/oxstack/oxe/blob/df598fa65444445d2244efc4281ad797e248cfd4/README.md#oxe-v0100-vs-llamacpp-v120)

| Hardware and model | Engine | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|
| **Snapdragon X Elite** · Qwen4-35B-A3B | **oxe :strict** | **387.66** (6.79×) | **32.78** (15.11×) | **45.25** (20.48×) | **93.41** (42.85×) | **134.43** (61.67×) |
| *32 GiB · Linux · UD-Q4_K_S · DFlash2 `255/256` resident* | **oxe :fast/:turbo** | **397.83** (6.97×) :turbo | **43.61** (20.10×) :fast | — | **126.82** (58.17×) :fast | **136.58** (62.65×) :turbo |
| *Hexagon v73 HMX + 12c Oryon* | llama.cpp v1.2.0 | 57.11 | 2.17 | 2.21 | 2.18 | 2.18 |
| **Snapdragon X Elite** · MiniCPM5-15B-A2.5B | **oxe :strict** | **815.55** (8.05×) | **62.32** (13.04×) | **50.17** (10.16×) | **54.61** (11.69×) | **228.08** (48.84×) |
| *32 GiB · Linux · Q4_K_M + DSpark · 16K ctx* | **oxe :fast/:turbo** | **997.73** (9.85×) :turbo | **70.36** (14.72×) :turbo | **82.73** (16.75×) :turbo | **115.88** (24.81×) :turbo | — |
| *4-PD W4A8 HMX + 10d/8p Oryon* | llama.cpp v1.2.0 | 101.34 | 4.78 | 4.94 | 4.67 | 4.67 |
| **Apple M4 Pro** · Qwen4-35B-A3B | **oxe :strict** | **707.18** (1.34×) | **75.06** (1.72×) | **81.14** (1.86×) | **139.68** (3.19×) | **164.96** (3.79×) |
| *48 GiB · macOS Metal · UD-Q4_K_S* | **oxe :fast/:turbo** | **708.27** (1.34×) :turbo | **77.52** (1.77×) :fast | **89.54** (2.05×) :turbo | **139.79** (3.19×) :turbo | **165.34** (3.80×) :fast |
| *20-core Metal · 16K prefill `716.47` :strict / `727.27` :turbo* | llama.cpp v1.2.0 | 528.09 | 43.74 | 43.62 | 43.76 | 43.54 |
| **Snapdragon X Plus** · MiniCPM5-15B-A2.5B | **oxe :strict** | **497.60** (4.69×) | **60.36** (1.40×) | **56.97** (1.21×) | **62.55** (2.28×) | **163.31** (6.64×) |
| *32 GiB · Linux · Q4_K_M + DSpark* | **oxe :fast/:turbo** | **914.87** (8.63×) :turbo | **73.50** (1.71×) :turbo | **81.01** (1.72×) :fast | **134.76** (4.92×) :fast | **225.89** (9.18×) :turbo |
| *4-PD W4A8 + 2-PD W8 · 7 quiet Oryon cores* | llama.cpp a4b2f3b | 106.0 | 43.1 | 47.0 | 27.4 | 24.6 |
| **Snapdragon X Plus** · Qwen4-35B-A3B | **oxe :strict** | **236.67** | **34.71** (1.71×) | **38.02** (1.78×) | **74.79** (4.48×) | **116.64** (10.51×) |
| *32 GiB · Linux · UD-Q4_K_S · MTP-5* | **oxe :fast/:turbo** | **245.32** :turbo | **39.34** (1.94×) :fast | **40.48** (1.90×) :turbo | — | **122.99** (11.08×) :turbo |
| *DFlash2 `:turbo` 4K `318.35`* | llama.cpp archived | — | 20.3 | 21.3 | 16.7 | 11.1 |
| **Snapdragon X Plus** · Nanbeige4.3-3B | **oxe :strict** | **252.01** | **32.09** (2.34×) | **28.24** (2.00×) | **48.25** (4.73×) | **91.99** (9.20×) |
| *32 GiB · Linux · Q6_K + DFlash2 · 7/7 quiet cores* | **oxe :fast/:turbo** | — | — | **33.15** (2.35×) :fast | **49.21** (4.82×) :turbo | **92.57** (9.26×) :fast |
| *Hexagon v73 HMX* | llama.cpp archived | — | 13.7 | 14.1 | 10.2 | 10.0 |
| **Apple M2** · MiniCPM5-15B-A2.5B | **oxe :strict** | **107.85** (2.76×) | **27.05** (2.40×) | **36.60** (2.87×) | **46.78** (5.68×) | **84.88** (4.97×) |
| *16 GiB · Omarchy Linux CPU · thermal protection ON* | **oxe :fast/:turbo** | **109.31** (2.80×) :fast | **30.46** (2.70×) :turbo | **43.75** (3.43×) :turbo | **52.68** (6.39×) :turbo | **97.89** (5.73×) :turbo |
| *0 major faults · 0 B swap* | llama.cpp v1.2.0 | 39.07 | 11.29 | 12.74 | 8.24 | 17.09 |
| **Apple M2** · Nanbeige4.3-3B | **oxe :strict** | **52.03** (2.02×) | **9.70** (1.40×) | **24.65** (3.39×) | **25.24** (3.73×) | **45.15** (6.64×) |
| *16 GiB · Omarchy Linux CPU · Q6_K + DFlash2* | **oxe :fast/:turbo** | **52.26** (2.03×) :turbo | **9.82** (1.41×) :turbo | **26.37** (3.63×) :turbo | **28.28** (4.18×) :turbo | **45.51** (6.69×) :turbo |
| *0 B swap* | llama.cpp v1.2.0 | 25.70 | 6.95 | 7.27 | 6.76 | 6.80 |

- **Snapdragon X Elite peaks & verification:** Qwen4 peaks at **416.39 tok/s** 4K `:turbo` (`7.29×`) and **168.08 tok/s** MTP-5 `:turbo` warm edit (`77.1×`). MiniCPM5 4-PD W4A8 4K reaches **984.41** `:fast` and **1,031.65 tok/s** `:turbo` peak (`10.18×`; W8 `:turbo` **851.16**); `:turbo` cold edit peaks at **142.36** and warm edit peaks at **263.98 tok/s** (`56.5×`, while `:strict` median **228.08** leads overall). Verified **15/15** strict greedy SHA-256 parity vs plain, **8/8** shadow-strict (`0.0 KL`), **6/6** JSON + **6/6** code contracts, **0 B** swap, and **0** CMA allocation failures.
- **Snapdragon X Plus notes:** MiniCPM5 `:strict` (`497.60`–`163.31`) plus `:fast` Cold edit (`134.76`) and `:turbo` Warm edit (`225.89`) come from 2-PD W8, while lossy 4-PD W4A8 (`4,347/4,347` resident experts) supplies 4K (`898.66` `:fast` / `914.87` `:turbo`), Prose (`73.50` `:turbo`), and Code (`81.01` `:fast`). Qwen4 MTP-5 rows use the higher-residency (`197–223/256`) [X Plus Final](docs/lab-notes/V011-SNAPDRAGON-X-PLUS-FINAL.md) receipt (where DFlash2 `:turbo` reaches **318.35 tok/s** 4K prefill). Verified **45/45** strict greedy SHA-256 parity, **0 B** swap, and **0** CMA allocation failures.
- **Apple M4 Pro & Apple M2 notes:** M4 Pro Qwen4 16K prefill reaches **716.47** `:strict` / **727.27** `:turbo` (`63/63` strict same-backend parity across Frontier 2). Apple M2 Linux runs under automatic thermal pacing with **0** major faults across all 164 timed requests of the primary matrix (and `0` on the conditioned repeat; unconditioned `nano-archive` had 2), **0 B** swap, and **128/128** strict parity across the initial and repeat matrices.

### More v0.10.0 Flagship Workloads · Apple M4 Pro MiniCPM5 Metal, FLUX.2 Klein & Mistral 95B

- **Apple M4 Pro · MiniCPM5-15B-A2.5B Metal & CPU/SME2 ([Frontier 2](docs/lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md), [M4 Pro Final](docs/lab-notes/V011-APPLE-M4-PRO-FINAL.md)):** Opt-in resident Metal (`OXE_MINI_METAL_DECODE=on`) hits **1,005.64 tok/s** 4K prefill plain (**82.72** Prose, **82.01** Code) and **231.83 tok/s** `:strict` warm edit with DSpark (**231.84** `:fast`, **231.94** `:turbo`, **136.80** `:strict` cold edit; `15/15` strict same-backend parity), while cutting first-draft Metal submit overhead **>110×** (**`106.63 ms → 0.96 ms`** median excluding GPU execution; end-to-end first-draft wall time `117.33 ms → 13.88 ms`, `8.45×`). Default CPU/SME2 decode (with Metal prefill and adaptive `DsparkGuard` plain-cooldown) reaches **102.50** Prose / **102.76** Code / **132.68** Cold edit / **228.69** Warm edit in same-day `:strict` A/B (`90.7` / `88.8` / `126.4` / `196.8` pooled across 6 qualification passes; `221.4` `:turbo` warm edit).
- **FLUX.2 Klein 4B Image Generation (`512×512` & `1024×1024`):**
  - **Snapdragon X Elite (`512²`, resident warm median, 4 steps, seed 7):** **7.90 s** (`7.898 s`) `:turbo` (`-26.6%` vs `10.76 s`) and **9.46 s** (`9.456 s`) `:fast` (`-17.5%` vs `11.47 s`), `4/4` byte-identical PNG SHA-256 per mode, `0 B` swap, `0` CMA loss ([X Elite lab note](docs/lab-notes/V011-SNAPDRAGON-X-ELITE-FINAL.md)).
  - **Snapdragon X Plus (`512²`, 3-pass median, seed 7):** **11.18 s** (`11.179 s`) `:turbo` (`-48.6%` vs `21.76 s`) and **14.34 s** (`14.343 s`) `:fast` (`-35.1%` vs `22.10 s`), `3/3` byte-identical PNG SHA-256 per mode, `0 B` swap, `0` CMA allocation failures ([X Plus lab note](docs/lab-notes/V011-SNAPDRAGON-X-PLUS-FINAL.md)).
  - **Apple M4 Pro (`1024²`, synthetic full-depth Metal engineering replay, 4 steps + 64×64 Winograd VAE):** **28.81 s** (`28.808 s` median total: `27.26–27.47 s` DiT + `1.43–1.46 s` VAE), `0 B` allocation growth, exact latent & RGB SHA-256 ([M4 Pro Frontier 2](docs/lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md)).
- **Apple M4 Pro · Batched Qwen4 Metal (`B=4` / `B=8`):** `B=4` reaches **104.27 aggregate tok/s** (`+6.99%`) and `B=8` reaches **106.45 aggregate tok/s** (`4/4` solo-Metal parity, `0 B` Metal growth, peak RSS `15.65 GiB`, [v0.9.9 M4 Pro lab note](docs/lab-notes/V099-APPLE-M4-PRO.md), [APEX W6-1](docs/APEX-W6-1.md)).
- **Snapdragon X Elite · Mistral NemoChonk-Nano-95B (`32 GiB`):** **66.24 tok/s** warm edit (`31.30` Rust, `24.49` Prose) in **22.95 GiB** decode RSS with `OXQ2H-TITAN` keeping all 14,848 experts resident (`:fast`, v0.9.4, zero expert misses).

## What’s new in v0.10.0

- **Snapdragon X Elite — 1,000+ tok/s 4-PD W4A8 Prefill, 228 tok/s Lossless Warm Edits, 7.90 s Klein & Zero-`ldnp` Oryon ASM:** Restored 4-PD W4A8 residency (`27/27` layers, `161` hot slots/layer in 15 contiguous `512 MiB` slabs) and eliminated **56.9%** of Hexagon HMX DualPipe idle gaps (balanced Layer 0 HMX SwiGLU chunking, sparse rollback snapshots, and overlapped cross-layer handoffs), pushing MiniCPM5 4K prefill to **997.73 tok/s** median (**1,031.65** peak, `9.85×`/`10.18×` vs `llama.cpp`) and W8 `:strict` to **815.55** median (**865.81** peak). Dedicated non-IRQ `10d/8p` pools + `rpc_cpu`, `Engine::accepts_bonus_token` (restoring `:fast` warm edit burst continuity to `227.66` with `0.0 KL` shadow-strict), Qwen4 page-cache release (`255/256` resident DFlash2 under `MemoryMax=26G`), and zero-`ldnp` Oryon `.S` kernels lift MiniCPM5 `:strict` warm edits to **228.08 tok/s** (**263.98** `:turbo` peak), Qwen4 warm edits to **134.43** `:strict` / **136.58** `:turbo` (**168.08** MTP-5 peak), and FLUX.2 Klein `512²` to **7.90 s** `:turbo` / **9.46 s** `:fast` ([#780](https://github.com/oxstack/oxe/pull/780), [#785](https://github.com/oxstack/oxe/pull/785), [X Elite lab note](docs/lab-notes/V011-SNAPDRAGON-X-ELITE-FINAL.md)).
- **Snapdragon X Plus — 914.87 tok/s 4-PD W4A8, 225.89 tok/s Warm Edits, 7/7 Quiet Nanbeige & Frontier 1 Audit:** Restored full 4-PD W4A8 residency (`4,347/4,347` resident experts) with decode-pressure hysteresis to reach **914.87** `:turbo` / **898.66** `:fast` 4K prefill (`8.63×` vs archived `llama.cpp`), **225.89** `:turbo` warm edit (`9.18×`), and **134.76** `:fast` cold edit (`4.92×`). Shipped Oryon temporal `_keep` kernels, `7/7` quiet Nanbeige pools (`252.01` 4K, `91.99` `:strict` / `92.57` `:fast` warm edit), Qwen4 `is_high_resident()` 24-row copy bursts (`116.64` `:strict` / `122.99` `:turbo` warm edit; `318.35` DFlash2 `:turbo` 4K), FLUX.2 Klein `512²` at **11.18 s** `:turbo` / **14.34 s** `:fast`, and fixed `BoundedBackend` doorbell stream forwarding while gating `OXE_QWEN4_VERIFY_HMX=auto` off on X Plus based on physical ABBA proof ([#776](https://github.com/oxstack/oxe/pull/776), [#783](https://github.com/oxstack/oxe/pull/783), [#789](https://github.com/oxstack/oxe/pull/789), [X Plus Final](docs/lab-notes/V011-SNAPDRAGON-X-PLUS-FINAL.md), [Frontier 1 Audit](docs/lab-notes/V011-FRONTIER1-SNAPDRAGON-X-PLUS-SILICON.md)).
- **Apple M4 Pro — Qwen4 89.54 Code / 165.34 Warm Edit, MiniCPM5 231.83 Metal & >110× Lower First-Draft Overhead:** Default-on Metal step tiles & batch QSA lift Qwen4 to **707.18–708.27** 4K (`716.47–727.27` 16K), **75.06–77.52** Prose, **81.14–89.54** Code, **139.68–139.79** Cold edit, and **164.96–165.34** Warm edit (`3.80×` vs `llama.cpp`). Opt-in resident Metal MiniCPM5 reaches **1,005.64** 4K prefill and **231.83 tok/s** `:strict` warm edit while cutting first-draft Metal submit overhead **>110×** (`106.63 ms → 0.96 ms` excluding GPU execution; wall time `117.33 ms → 13.88 ms`, `8.45×`); default CPU/SME2 decode adds adaptive `DsparkGuard` plain-cooldown (`+24%–26%` A/B on prose/code/cold edit); synthetic Klein `1024²` Metal replay hits **28.81 s** with `0 B` growth ([#778](https://github.com/oxstack/oxe/pull/778), [#782](https://github.com/oxstack/oxe/pull/782), [#784](https://github.com/oxstack/oxe/pull/784), [M4 Pro Frontier 2](docs/lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md), [M4 Pro Final](docs/lab-notes/V011-APPLE-M4-PRO-FINAL.md)).
- **Apple M2 Linux (16 GiB) — Thermal-Protected 109.31 tok/s MiniCPM5 & 52.26 tok/s Nanbeige, 0 Major Faults:** Dense Q6_K scale reuse, fused PV softmax, weighted P/E core work-claiming, and guarded file-cache conditioning lift MiniCPM5 to **107.85–109.31** 4K (`2.80×`), **36.60–43.75** Code (`3.43×`), **46.78–52.68** Cold edit (`6.39×`), and **84.88–97.89** Warm edit (`5.73×`) and Nanbeige to **52.03–52.26** 4K (`2.03×`), **24.65–26.37** Code (`3.63×`), and **45.15–45.51** Warm edit (`6.69×`) under automatic thermal pacing with `0` major faults, `0 B` swap, and `128/128` strict parity ([#779](https://github.com/oxstack/oxe/pull/779), [#786](https://github.com/oxstack/oxe/pull/786), [M2 Linux Final](docs/lab-notes/V011-APPLE-M2-LINUX-FINAL.md)).
- **Pre-release checks.** Hardened OXE Arcade lifecycle & login handoff, CLI binary resolution, Metal command encoders & archive fallback, NPU cache maintenance, Linux release `npu-device` builds, and tag-vs-manifest release preflight verification ([#787](https://github.com/oxstack/oxe/pull/787), [#788](https://github.com/oxstack/oxe/pull/788), [#790](https://github.com/oxstack/oxe/pull/790)).

## What’s new in v0.9.9

- **Apple Silicon Metal — MiniCPM5 + DSpark, Batched Qwen4, Nano Resident Graph & Resident Klein `1024²`:** Opt-in resident Metal MiniCPM5 reaches **997.97 tok/s** 4K prefill (**85.82** Prose plain, **140.05** Cold edit / **185.68** Warm edit with DSpark, persistent draft bindings `-36.8%`, 5,888/5,888 exact tokens, 0 B growth; [#685](https://github.com/oxstack/oxe/pull/685)). Qwen4 Metal gains fused expert norms, shape-gated attention tiles (`OXE_METAL_STEP_TILES=1` reaches **76.91** Prose / **82.19** Code / **136.41** Cold edit / **729.39** 16K prefill), and batched strict Metal (`B=4` **104.27** / `B=8` **106.45** aggregate tok/s with `OXE_METAL_BATCH_QSA=1`; [#676](https://github.com/oxstack/oxe/pull/676), [#679](https://github.com/oxstack/oxe/pull/679), [#696](https://github.com/oxstack/oxe/pull/696)). Also ships Nano-95B resident Metal graph (`-41%` M=7, 0 B alloc) with opt-in Spectral W1 & sparse OXMX4Z W2 ([#683](https://github.com/oxstack/oxe/pull/683), [#687](https://github.com/oxstack/oxe/pull/687)), Apple Silicon FITQ2 Metal heads & accelerated ordered ARM64 QSA ([#664](https://github.com/oxstack/oxe/pull/664), [#693](https://github.com/oxstack/oxe/pull/693)), and Resident Klein `1024²` Metal DiT (`3.62×`) + FP16 Winograd VAE (`1.73×`) engineering replay ([#694](https://github.com/oxstack/oxe/pull/694), [v0.9.9 M4 Pro lab note](docs/lab-notes/V099-APPLE-M4-PRO.md)).
- **Snapdragon X Elite & X Plus — Hexagon v73 Ring Dispatch, VTCM Supergraph, Bare-Metal ARM64 `.S` & Adreno FQ6:** Fresh physical Snapdragon X Elite runs reach **813.46 tok/s** (`8.03×` vs llama.cpp, `+7.0%` vs v0.9.7, 27 active layers) on MiniCPM5 `:fast` W4A8 4K prefill and **194.19 tok/s** (`41.58×`, **59.73** Prose, **60.50** Code) on fixed 11-core `:strict` warm edits with **57/57** strict greedy parity, **0 B** swap, and **0 B** net CMA loss ([v0.9.9 X Elite lab note](docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md)). Under the hood, v0.9.9 lands Hexagon v73 doorbell ring dispatch (`3.78×` Nano ring / `2.67×` batched auxiliary FastRPC), VTCM supergraph + fused W8A8 RMS+Quant, 4-worker HVX/HMX VAE ResBlocks, dual-bank `O_DIRECT` + `io_uring` registered bounce reads, bare-metal ARM64 `.S` zero-copy Spectral W1 (`1.86×` R8), 4-pointer `MXFP4`, ARM64 batch dispatch & I8MM tiles (`0/45` regressions on X Elite), and Adreno FQ6 + packed KV8 + split greedy overlap ([#660](https://github.com/oxstack/oxe/pull/660)–[#662](https://github.com/oxstack/oxe/pull/662), [#666](https://github.com/oxstack/oxe/pull/666), [#669](https://github.com/oxstack/oxe/pull/669), [#670](https://github.com/oxstack/oxe/pull/670), [#673](https://github.com/oxstack/oxe/pull/673), [#686](https://github.com/oxstack/oxe/pull/686), [#688](https://github.com/oxstack/oxe/pull/688), [#690](https://github.com/oxstack/oxe/pull/690), [#692](https://github.com/oxstack/oxe/pull/692), [#695](https://github.com/oxstack/oxe/pull/695)).
- **FITQ 2.0 End-to-End Multi-Silicon Stack:** Native FITQ 2.0 discovery, verified pulls, memory-aware admission, and accelerated execution across ARM64 A8 trellis / 8-row strips, Hexagon v73 HMX/HVX mixed-code VTCM expert fusion, Adreno Vulkan packed mixed dots, and Apple Silicon Metal heads ([#602](https://github.com/oxstack/oxe/pull/602)–[#633](https://github.com/oxstack/oxe/pull/633), [#659](https://github.com/oxstack/oxe/pull/659), [#664](https://github.com/oxstack/oxe/pull/664), [#693](https://github.com/oxstack/oxe/pull/693)).
- **Universal Zero-Loss Speculation, Execution Spine & Control Plane:** Unified `oxe-core` execution spine, `CriticalPathLedger`, `/_control/v1/decisions` ring buffer & `oxe decisions` CLI, unified `plan.json` routing, zero-drop `oxe serve` env forwarding, hard-bounded SLRU slab pool, lossless KV paging & persistent mesh KV handoff (`WireGroup`), universal speculative series (`VerifyForest`, `TokenHealer`, `DraftPolicy`, dual-order sticky suffix), packed ragged batched verification, and live `Eagle3Graft` 3-tap MTP + `LazyCompanionPool` + multi-sibling Leviathan ([#649](https://github.com/oxstack/oxe/pull/649), [#658](https://github.com/oxstack/oxe/pull/658), [#663](https://github.com/oxstack/oxe/pull/663), [#671](https://github.com/oxstack/oxe/pull/671), [#672](https://github.com/oxstack/oxe/pull/672), [#674](https://github.com/oxstack/oxe/pull/674), [#675](https://github.com/oxstack/oxe/pull/675), [#677](https://github.com/oxstack/oxe/pull/677), [#678](https://github.com/oxstack/oxe/pull/678), [#680](https://github.com/oxstack/oxe/pull/680), [#682](https://github.com/oxstack/oxe/pull/682), [#684](https://github.com/oxstack/oxe/pull/684), [#689](https://github.com/oxstack/oxe/pull/689), [#691](https://github.com/oxstack/oxe/pull/691), [#698](https://github.com/oxstack/oxe/pull/698)).
- **OXE Arcade Desktop & Release Reliability:** Plain-English Exact / Fast / Turbo controls, Playground `Thinking` reasoning-content streaming, live Fleet transport & memory telemetry, `QuitGuard` parallel graceful shutdown of owned engine and fleet services, Linux bundled-install update guard, and a permanent `oxe-arcade-linux-aarch64.tar.gz` latest download alias alongside the signed macOS DMG ([#630](https://github.com/oxstack/oxe/pull/630), [#697](https://github.com/oxstack/oxe/pull/697)).

## What’s new in v0.9.8

- **Linux AArch64 release `oxe` now ships with `npu-device`:** Enables live Hexagon v73 & W4A8/W8A8 capability probing in `oxe serve` / `GET /_control/v1/advertise` so OXE Arcade's **Advertise to Clients** UI and automatic reloadable `:fast` / `:turbo` W4A8 routes work out of the box on Snapdragon X Linux (matching `oxe-server`'s `npu-device` build, and adding `"device:fp16"` parity to the capability probe).

## What’s new in v0.9.7

- **OXE Arcade "Advertise to Clients" UI & Zero-Env Reloadable `:fast` / `:turbo` W4A8:** Choose advertised routes (`:strict`, `:fast`, `:turbo`, `:1m`), client default, context window, prefill mode, CPU placement, and KV mode directly from OXE Arcade's **Models** page (with live `/v1/models` preview and loopback-only `GET`/`PUT /_control/v1/advertise` atomic writes — zero manual JSON or environment variables). On Hexagon v73 MoE hosts, `:fast` / `:turbo` automatically reload into 27-layer W4A8 HMX prefill (**760.40 tok/s** median / **854.66** peak in v0.9.7 preview `298d51e3` on Snapdragon X Elite, **0 B** process DMA-BUF after release, 3/3 real-prompt functional smoke checks; lossy accuracy trade-off vs lossless `:strict`), while `:strict` remains 100% lossless ([PR #597](https://github.com/oxstack/oxe/pull/597), [v0.9.7 preview lab note](https://github.com/oxstack/oxe/blob/v0.9.7/docs/lab-notes/V097-SNAPDRAGON-X-ELITE.md)).
- **Strict MiniCPM5 & DSpark ARM64 `.S` Decode Speedup (`0-ULP`):** Enabled short-phase spin barriers across all 92 DSpark barrier sites, eliminated all silent Wave-12 fallbacks across 180 real MiniCPM5 projection shapes, fixed `OXE_DYNAMIC_TILES` (`plane_head` preservation + hoisted `hrow` Q8_K quantization), fixed `oxe_wide_q4k.S` `ldnp` eviction and `oxe_wave9.S` inner-loop overhead, reduced `plane_head` cross-cluster atomic cadence 8×, and tiled `> 16`-lane `.S` batches cleanly. In v0.9.7 preview `298d51e3`, cuts DSpark draft step **-18.3% to -25.1%** on 12-core Snapdragon X Elite (**+7.7%** ABBA geometric mean across Plain/Prose/Rust/Cold/Warm edit on 11 quiet cores, **100.74** Cold edit / **172.91–180.93** Warm edit, **+20.8%** strict Code on Snapdragon X Plus) with **0-ULP** bitwise parity across 12 full-vocabulary captures (`T=1–16`) and 228/228 DSpark checks ([PR #598](https://github.com/oxstack/oxe/pull/598)).
- **Production Defaults & Platform Saboteur Fixes:** Fixed OXE Arcade's Linux background systemd unit (`MemorySwapMax=0` + `LimitMEMLOCK=infinity`), kept `--oxe-npu-prefill auto` active for self-spec models with DualPipe-ready ubatch sizing, unified `OXE_METAL=on|auto` across MLX / Qwen4 / MiniCPM5 / Nanbeige, removed the 256-token Metal resident prefill cliff on Apple Silicon, fixed Snapdragon 12c CPU pool placement (IRQ-0-free prefill, `verify_phases`, Qwen4/Nemo `(8,8)`/`(6,6)` tiers), enabled `--prefix-cache`/`--state-cache` defaults for Qwen4/Nemo/MLX, fixed Qwen4 `"qwen4"` auto cache tiering, and defaulted NemoChonk `mtp_sampled = true` so Arcade chats speculate out of the box ([PR #599](https://github.com/oxstack/oxe/pull/599)).

## What’s new in v0.9.6

- **MiniCPM5 · Snapdragon X Elite & X Plus 4K Cold Prefill (Multi-PD Hexagon v73 + Coalesced Tails):** Three-PD zero-copy residency (`161/161` resident expert slots/layer), parallel ARM64 `.S` gather/unpack/pack + ordered BF16 router, and coalesced CPU MoE tails (`Strict 92% / min_np=2`, `-68.5%` tail) lift physical 12-core Snapdragon X Elite Strict 4K prefill to **854.34 tok/s peak (834.02 mean) Strict Hybrid** and **603.9 tok/s Strict HMX-only** on Snapdragon X Plus (note: HMX-only and CPU prefill differ numerically across backends). Opt-in experimental `OXN_W4A8_MOE=on` (`100% / min_np=1`, `0 ms` CPU MoE tail across 10/10 runs) reaches **986.08 tok/s peak (940.67 mean)** on Snapdragon X Elite and **741.1 tok/s** on Snapdragon X Plus as a **lossy accuracy trade-off** (measured `KL(strict ‖ W4A8) = 0.153` with changed greedy winners on Snapdragon X Plus; kept opt-in; [PR #573](https://github.com/oxstack/oxe/pull/573), [PR #578](https://github.com/oxstack/oxe/pull/578), [PR #586](https://github.com/oxstack/oxe/pull/586), [PR #590](https://github.com/oxstack/oxe/pull/590), [PR #594](https://github.com/oxstack/oxe/pull/594), [v0.9.6 showdown lab note](https://github.com/oxstack/oxe/blob/v0.9.6/docs/lab-notes/V096-SNAPDRAGON-TSUNAMI-SHOWDOWN.md), [X Plus 3-PD note](https://github.com/oxstack/oxe/blob/v0.9.6/docs/lab-notes/SNAPDRAGON-TSUNAMI-L3-3WAY-PREFILL.md)).
- **MiniCPM5 · Pure Hand-Written ARM64 `.S` Decode, Verify & DSpark (`0-ULP` `:strict`):** Wave 14 multi-thread range fix, `oxe_w13_gu4` / `oxe_cpm5_down` streaming prefetch, `Split-Wave-2` + core-proportional quotas + `epart` `+64 B` L1D anti-alias stride, standalone ARM64 `.S` `Q4_K`/`Q5_K`/`Q6_K` wide verification (`1.069×` `Q4_K` & `1.048×` `Q6_K` release geomean over prior assembly, `+8.6%` live Snapdragon X Plus strict DSpark), seven-lane DSpark `.S` (`Q2_K` `1.84×`, `0-ULP` glibc NEON sigmoid), paired `Q/Gate/K/V` `.S`, and `Q8_0` 4-row router panel partition fix — verified **0-ULP bitwise identical across all 710 MB of full-vocabulary logits (`T=1–16`) and 164/164 speculative runs** ([PR #576](https://github.com/oxstack/oxe/pull/576), [PR #580](https://github.com/oxstack/oxe/pull/580), [PR #585](https://github.com/oxstack/oxe/pull/585), [PR #589](https://github.com/oxstack/oxe/pull/589), [PR #591](https://github.com/oxstack/oxe/pull/591), [PR #592](https://github.com/oxstack/oxe/pull/592), [PR #593](https://github.com/oxstack/oxe/pull/593)).
- **Apple M4 Pro · MiniCPM5 & Qwen4 Native Metal:** Specialized narrow & 3-row Metal `Q4_K`/`Q6_K` panels (`13.73 ms` 4K plain step, `224.7 GB/s` `Q6_K` down, `64/64` exact live GPU DSpark parity), batched Qwen4 private chat heads, async Nano experts (`+17.4%`), and exact `Q6_K` bit-plane screening ([PR #568](https://github.com/oxstack/oxe/pull/568), [PR #571](https://github.com/oxstack/oxe/pull/571), [PR #575](https://github.com/oxstack/oxe/pull/575), [PR #579](https://github.com/oxstack/oxe/pull/579), [PR #588](https://github.com/oxstack/oxe/pull/588)).
- **Cross-Model & Opt-In Tooling:** Quiet IRQ-0-free Qwen4 & Mistral 5 Nano pools + NEON 512-expert routing ([PR #583](https://github.com/oxstack/oxe/pull/583)), `RepoSam` + `PLD+` + Snapdragon clock boost & tmpfiles hygiene ([PR #574](https://github.com/oxstack/oxe/pull/574)), `OXQ3P002` `3-in-3` opt-in `:fast` packing (`-36%` to `-41.5%` kernel latency, [PR #577](https://github.com/oxstack/oxe/pull/577), [PR #582](https://github.com/oxstack/oxe/pull/582)), dynamic FastRPC VTCM lease handoff + `cpm5-dump-l25` teacher capture (`0 B` process DMA-BUF after release, [PR #587](https://github.com/oxstack/oxe/pull/587)), and physical Adreno GQA16 workgroup-indexing fix keeping `OXE_VK_ATTN_F16` safely opt-in ([PR #595](https://github.com/oxstack/oxe/pull/595)).

## What’s new in v0.9.5

- **Live throughput everywhere (any client, any text engine):** `oxe-server` tracks lock-free prefill and decode `tok/s` across serial, fair-sliced, and batched inference and streams live updates over `/_control/v1/events` only when observed (zero background polling when idle/unobserved). Visible in `oxe status`, `oxe status --watch` (`-w`), and **OXE Arcade**'s Home screen + sidebar across all tabs ([PR #557](https://github.com/oxstack/oxe/pull/557)).
- **Unload from RAM (OXE Arcade + CLI + API):** Gracefully unload idle models on demand via `POST /_control/v1/unload`, `oxe unload`, or the **Unload from RAM** button in OXE Arcade (Home and Models) — refuses safely with `409 Conflict` while inference is active, publishes `Empty` over SSE, and keeps the supervisor ready for the next load ([PR #560](https://github.com/oxstack/oxe/pull/560)).
- **Qwen4 head-gated short copies & Linux ARM64 confident-copy shortcut:** Short `3–7` token copies now require first-token agreement with DFlash2 / native MTP before overriding neural drafts, high-confidence (`>= 0.50`) agreeing `3–5` token matches propose up to 7 tokens without poisoning calibration, and the confident-copy shortcut is enabled on fully resident Linux ARM64 alongside Metal ([PR #558](https://github.com/oxstack/oxe/pull/558)).
- **Apple M4 Pro · Qwen4 Metal short-window MoE compaction & projection tiles (opt-in `OXE_METAL_MOE_TILES=1`):** Joint top-8 selection & expert compaction through 8 rows plus specialized 2/3/4/8-row projection tiles — `+2.12%` Prose / `+3.91%` Code / `+7.52%` Cold Edit / `166.8 GB/s` T=4 MoE / `156.2 GB/s` M=8 MoE with 0-ULP parity across all 731 post-prefill rows ([Strike #8 lab note](https://github.com/oxstack/oxe/blob/c6dc493e81567edfffbec322951b29cf442c37f9/docs/lab-notes/QWEN4-M4-STRIKE8.md), prefill look-ahead removed in [`9b21e778`](https://github.com/oxstack/oxe/commit/9b21e778); kept opt-in).

## What’s new in v0.9.4

- **Apple M4 Pro · Qwen4-35B-A3B Native Metal (0-ULP lossless):** Default-ON Strikes #4–#6 ([PR #536](https://github.com/oxstack/oxe/pull/536), [PR #539](https://github.com/oxstack/oxe/pull/539), [Strike #6 lab note](https://github.com/oxstack/oxe/blob/v0.9.4/docs/lab-notes/QWEN4-M4-STRIKE6.md)) lift Metal throughput across four ABBA blocks (21,504 ctx, strict native MTP-3) to **74.87 Prose / 79.91 Code / 120.96 Cold Edit / 152.33 Warm Edit / 727.23 16K prefill tok/s** (`159–162 GB/s` M=4 routed MoE, 0-ULP across 841 plain and 1,132 MTP rows). Opt-in `OXE_METAL_STEP_TILES=1` ([Strike #7 lab note](https://github.com/oxstack/oxe/blob/v0.9.4/docs/lab-notes/QWEN4-M4-STRIKE7.md)) cuts M=6 attention by **83.4%** (`3.784 → 0.627 ms`) for **128.17 Cold Edit** (`+6.93%`) and **155.63 Warm Edit tok/s** (`+3.90%`, 0-ULP; kept opt-in due to a `-1.50%` 12-seed sampling delta).
- **Apple M4 Pro · Mistral 5 Metal DSA + TQ4 & `oxq2h`:** Native Metal DSA + Block-H64 `TQ4` ([PR #541](https://github.com/oxstack/oxe/pull/541)) runs all 8 DSA layers in **10.91 ms at 128K** (`153,600/153,600` exact indices) with **`1.49 GiB` KV at 524K context**. The standalone `crates/oxq2h` Metal backend ([oxq2h README](https://github.com/oxstack/oxe/blob/v0.9.4/crates/oxq2h/README.md), [PR #543](https://github.com/oxstack/oxe/pull/543), [PR #548](https://github.com/oxstack/oxe/pull/548)) reaches **115.69 GB/s** (`OXVQ4-6` `ReLU²`) and **126.59 GB/s** (`Trellis`) with **4.81–9.88×** byte-identical GPU packing (`713K tiles/s` double-buffered `Legacy`, `96/96` bitwise parity vs ARM64).
- **Snapdragon X Elite · 95B Mistral 5 in RAM (`OXQ2H-TITAN`, opt-in `:fast`):** Packs all **14,848 / 14,848** real experts into **20.00 GiB** ([PR #524](https://github.com/oxstack/oxe/pull/524), `22.95 GiB` resident decode RSS, **0 expert misses**, **0 post-first-token storage reads**, 0 B swap, greedy 8K ctx, 128 output tokens, 0 reused KV) — reaching **23.5–24.5 Prose / 24.7–25.0 Code / 65.0–66.2 Warm Edit tok/s** at 10c and **27.04 Plain / 31.30 Code tok/s** at 9c Rayon ([PR #553](https://github.com/oxstack/oxe/pull/553)). Note: v1 `SyAv` `:fast` trades multilingual fidelity (`3/6` vs `4/6` strict `MXFP4` on greedy multilingual checks); [PR #550](https://github.com/oxstack/oxe/pull/550) restores resident `OXQ2H` experts in DMTP drafts, [PR #517](https://github.com/oxstack/oxe/pull/517) adds bare-metal ARM64 `TQ4` KV (`3.76×` RAM cut), [PR #537](https://github.com/oxstack/oxe/pull/537) speeds up 128K DSA (`2.32–4.10×`), and [PR #538](https://github.com/oxstack/oxe/pull/538) adds standalone thin bundles.
- **Snapdragon X Elite · Qwen4-35B-A3B `:strict` & ARM64 ASM:** Full 3-cluster `36 MiB` L2 placement with disjoint I/O ([PR #546](https://github.com/oxstack/oxe/pull/546)) and bounded barrier waits across short decode + MTP entry points ([PR #553](https://github.com/oxstack/oxe/pull/553)) cut Code voluntary context switches **16×** (`~192K → ~11.8K`), reaching **97.27 Cold Edit / 127.46 Warm Edit / 36.09 Prose tok/s** with **40/40** greedy plain parity (`0` divergences). Also ships `OXE_URING_SQPOLL` off by default ([PR #527](https://github.com/oxstack/oxe/pull/527)), `OXE_QWEN4_PLE_PACKED=auto` (`4.3–18.5×` cold PLE, [PR #530](https://github.com/oxstack/oxe/pull/530)), full `T=2..8` shared-weight ARM64 `SDOT`/`SMMLA` verification ([PR #531](https://github.com/oxstack/oxe/pull/531), [PR #533](https://github.com/oxstack/oxe/pull/533), [PR #534](https://github.com/oxstack/oxe/pull/534)), and zero-`SCVTF` ARM64 `TBL/TBX + SDOT` `OXVQ4-6` ([PR #549](https://github.com/oxstack/oxe/pull/549)).
- **Reliability fixes:** Fresh 1-token Qwen4 MTP prompts now route through initial prefill ([PR #551](https://github.com/oxstack/oxe/pull/551)), macOS Metal wake rechecks temporary wired-memory teardown ([PR #551](https://github.com/oxstack/oxe/pull/551)), and Linux `--features npu-prefill` builds stay clean ([PR #552](https://github.com/oxstack/oxe/pull/552)).

## Mistral NemoChonk-Nano-95B-A7B-Preview (v0.9.3 / v0.9.4 · Snapdragon X Elite · 32 GiB)

On the [Linux Yoga preview build](https://github.com/oxstack/oxe/blob/v0.9.3/docs/lab-notes/V093-SNAPDRAGON-X-ELITE-FINAL.md), **`:fast` used 4.72 GiB less peak RAM** and sped up Rust and warm edits. Prose slowed by 3.19%, so `:strict` remains the default. Rates are tok/s within oxe. A dash means no reported measurement.

| Mode | 4K HMX | Prose | Rust code | Prose MTP-3 | Warm edit SAM-24 | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|
| `:strict` · q45_had + MXFP4 | 146.47 | 21.57 | 13.46 | 17.98 | 35.31 | **19.74 GiB** |
| `:fast` · q45_had + OXSTQ2-2.5 STQ-Trellis | — | 20.88 | **21.00 (+56.0%)** | — | **47.23 (+33.8%)** | **15.02 GiB** |
| `:fast` (v0.9.4 opt-in) · `all_q4_head_q5` + OXQ2H-TITAN (14,848/14,848 resident) | — | **24.49** (10c) | **31.30** (9c) | — | **66.24** (10c) | **23.53 GiB** (22.95 decode) |
| `:strict` · checkpoint-exact bf16 dense control | 77.65 | 7.60 | — | — | 12.08 | 19.66 GiB |

Workloads ran greedy decoding at an 8,192-token context with `cache_prompt` disabled (**0 reused KV tokens**, one warmup pass excluded per process): 4K HMX `4,096 → 16`, Prose `35 → 128`, Rust `75 → 128`, and Warm edit SAM-24 `260 → 128` (three passes; one pass for bf16). All nine fast requests recorded **zero warm SSD expert misses** with 0 kB swap, and speculation matched plain decoding within each tested mode (`3/3` MTP-3, `3/3` compact SAM-24, `3/3` fast SAM-24). Changing quantization can change outputs.

## More in v0.9.3

- [Snapdragon X](https://github.com/oxstack/oxe/blob/v0.9.3/docs/lab-notes/V093-SNAPDRAGON-X-ELITE-FINAL.md) recovered Linux huge pages without a reboot, raising Qwen4 coverage from 69.9% to 90.1%. Qwen4 defaults to (8,8,8) on 12-core X Elite and (6,6,6) on 8-core X Plus.
- [Apple M4 Pro](https://github.com/oxstack/oxe/blob/v0.9.3/docs/lab-notes/V093-APPLE-M4-PRO-FINAL.md) peaked at **16.51 GiB** RSS, down a reported 0.85 GiB in the same-day comparison and 3.05 GiB from the historical v0.9.1 peak of 19.56 GiB. Same-day rates were 0.01–1.36% lower.
- Run `oxe status` to inspect the local server.

## v0.9.1 comparison notes

**[Snapdragon X Elite · 12 cores · Linux · 32 GiB · Hexagon v73 HMX](https://github.com/oxstack/oxe/blob/85c667ed98c54acf44a761a53d6a85c70d0e51c0/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md)** · Post-reboot Yoga `961776f6` matched plain oxe on 45/45 greedy requests with 0 B swap. Qwen4 held 256/256 experts per layer and peaked at **21.53 vs 24.26 GiB** server RSS, excluding separate DSP allocations. MiniCPM5 and Nanbeige used 262,144 and 131,072 positions. The [archived llama.cpp CPU runs](https://github.com/oxstack/oxe/blob/6d09d53ef9e952e95dee2e8b54281a08486249b5/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md#text-diagnostics) used 16,384 positions on the same Yoga with matching weights and prompt IDs. That earlier session reported memory pressure after an oxe abort.

**[Apple M4 Pro · macOS · 48 GiB · Metal](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M4-PRO-FINAL.md)** · `8f76eb43` led 7/7 Q4 rates, including **655.86 vs 506.49 tok/s** at 16,320 tokens (1.29×, +64.4% over v0.9.0). Median peak RSS fell by 4.35 GiB to **19.56 vs 23.91 GiB**. Both quants and two agent schedules matched plain replay on 58/58 requests (42 + 16). A [separate Q4 audit](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-M4-PRO-7FOR7-SWEEP.md) measured mean KL of 0.002503 from FP32.

Qwen4 Q3_K_XXS with a Q4 second shard reached **649.45 tok/s** at 16K and **122.83 / 154.54 tok/s** on cold / warm edits (+160.4%, +7.2%, +6.45% vs v0.9.0). No matching llama.cpp Q3 run was available.

**[Apple M2 · Omarchy Linux · 16 GiB](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md)** · `8f76eb43` led 10/10 rates with 780/780 greedy IDs matching plain oxe and 0 B swap. MiniCPM5 median peak anonymous RSS was **574.6 vs 760.5 MiB** (v0.9.0 used 1,322.5 MiB). Nanbeige median peak RSS was **5.710 vs 7.735 GiB**.

**Qwen4 agent turns** · Time to first content, including restore on restart. Lower is faster. Each build ran one pass per size.

| Build | 8K cold | 8K edit | 16K edit | 16K restart |
|---|---:|---:|---:|---:|
| [Yoga `8f76eb43` · partial residency](https://github.com/oxstack/oxe/blob/85c667ed98c54acf44a761a53d6a85c70d0e51c0/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md#historical-qwen4-agent-turns) | 38.8 / 149.3 s | 22.7 / 164.2 s (7.24×) | 41.4 / 342.6 s (8.28×) | 1,590 / 2,494 ms |
| [Yoga `22d9b79c` · 8/8 wins](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-AGENT-TTFT.md) | 44.0 / 165.9 s | 24.2 / 177.3 s (7.33×) | 51.8 / 368.6 s (7.12×) | 689 / 2,326 ms (3.37×) |

M4 Pro default won 5/8 turns, including 8K and 16K restarts at **245 vs 290 ms** and **309 vs 316 ms**. The opt-in 24K preview won 4/8, with edits at **7.26 vs 15.81 s** (2.18×) and **14.21 vs 32.02 s** (2.25×).

**[FLUX.2 Klein 4B · Yoga · 512×512](https://github.com/oxstack/oxe/blob/85c667ed98c54acf44a761a53d6a85c70d0e51c0/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md#flux2-klein-4b-q8_0)** · With 72/80 linears on HMX, parallel packing and stage caching, `:fast` took **14.42 s cold / 11.47 s warm** (three-pair medians, 10.59 s best warm). One warm `:turbo` request took 10.76 s. All eight PNGs were byte-identical for this prompt and seed.

## What’s new in v0.9.1

- On **Snapdragon X Linux**, oxe won [all eight agent turns](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-AGENT-TTFT.md). In a separate [Nanbeige scheduling test](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-PR315-LIVE.md), fair slicing cut interactive time to first token by 51% (462 → 227 ms) in one competing pair. With 16.56 GiB available, chat stayed resident through S2-Pro speech synthesis. The next chat streamed its first token in 441 ms without reloading.
- On **M4 Pro Metal**, oxe raised Qwen4 16K prefill over v0.9.0 by [64.4% on Q4 and 160.4% on Q3](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M4-PRO-FINAL.md). The [recurrent replay fix](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-M4-PRO-REBASE.md) removed a 143 ms reset delay seen with 23 accepted rows. Afterward all work outside timed engine calls took at most 2.42 ms in three diagnostics.
- On **M2 Linux**, oxe automatically chose lossless SAM under [MiniCPM5 memory pressure](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md). Median peak anonymous RSS fell from 1,322.5 to 574.6 MiB versus v0.9.0. Prose, code and cold edit ran at 6.04×, 4.11× and 3.12× their previous rates.
- **Coding agents** can connect in one click from [OXE Arcade](apps/oxe-arcade/README.md) or via `oxe setup` followed by `claude-code`, `codex`, `cursor`, `opencode` or `continue`. [#330](https://github.com/oxstack/oxe/pull/330) fixes a Qwen4 warm-edit crash at a bucket boundary.
- **[Local images](#local-images-and-deep-hibernation)** now include a 14-op diffusion transformer interpreter with CPU, Metal and Hexagon HMX paths.

Use the base model ID for **lossless LLM decoding**. Greedy verification keeps the target choice and rejection sampling preserves its distribution. On X Elite, experimental strict CPU [Qwen4 multi-root decoding](https://github.com/oxstack/oxe/blob/9904884430129bc3da78ba2abeaa161935eaac64/docs/lab-notes/V091-YOGA-PR314-REVERIFY.md) matched isolated calls on **760/760 full-vocabulary FP32 row hashes (0 ULP)**. For strict greedy requests, set `"exactness": true` for a [SHA-256 receipt](docs/SERVE.md#strict-greedy-exactness-receipts) covering positions, token IDs and winning logits, or `"verify": true` to check it against plain replay.

Start `oxe serve`, then run [`oxe use claude` or `oxe use codex`](docs/SERVE.md#use-claude-code-or-codex-locally). In Arcade, choose **Use in Claude Code** or **Use in Codex**, try **Playground**, or pair machines in [Home Fleet](docs/CLUSTER.md). For persistent settings, [connect coding agents](docs/SERVE.md#connect-coding-agents) with `oxe setup` or Arcade.

## Quick start

**macOS (Apple Silicon · recommended)** · [Download OXE Arcade (.dmg)](https://github.com/oxstack/oxe/releases/download/v0.11.2/OXE-Arcade-v0.11.2-darwin-aarch64.dmg) — signed and Apple-notarized disk image for macOS 15+ arm64. Drag **OXE Arcade** into Applications. The app bundles `oxe` and `oxe-server` with no GitHub CLI (`gh`), Homebrew, or Terminal setup required. Pull LLMs or **FLUX.2 Klein** in one click with live resumable download progress, or open **Settings** to choose **Install 'oxe' in Terminal**, enable login services, and install signed updates with **Install & Restart**.

**Linux Desktop** · Download the [OXE Arcade Linux ARM64 bundle](https://github.com/oxstack/oxe/releases/download/v0.11.2/oxe-arcade-v0.11.2-linux-aarch64.tar.gz) for Wayland/X11, or install the CLI and background service below.

**Command line**

The installer selects the [latest stable release](https://github.com/oxstack/oxe/releases). Install GitHub CLI (`gh` with `attestation verify`) first. The installer checks the archive with `sha256sum` or `shasum -a 256` and verifies its build provenance before extraction. Use v0.9.0 or later for the commands below.

**One-command install (engine + recommended model)**

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh -s -- --with-model auto
```

**Engine only** · [stable v0.11.2](https://github.com/oxstack/oxe/releases/tag/v0.11.2) or signed [rolling dev](https://github.com/oxstack/oxe/releases/tag/dev)

```sh
# Stable
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh
# Dev
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh -s -- --channel dev
```

**Switch channels** on an existing channel-aware install with `oxe update --channel dev`. Return with `oxe update --channel stable`, even if stable is older. Manual and scheduled updates remember your choice.

- **Linux aarch64** · To supply a GGUF, replace the final `sh` in the stable command with `sh -s -- --model /path/to/model.gguf` or append `--model /path/to/model.gguf` to the dev command. The user service listens on loopback port 8090. The Linux package includes the open LLVM v73 skeleton for Snapdragon. The device still needs firmware, the matching shell and FastRPC.
- **macOS 15+ arm64** · The native macos-15 workflow builds the Sigstore-attested `darwin-aarch64` archive with static OpenMP and no Homebrew runtime dependencies. Supply `--model /path/to/model.gguf` for a user LaunchAgent or use the printed foreground command.
- For MiniCPM5 and Nanbeige, place a matching draft beside your GGUF for automatic speculation. Check available aliases with `curl -fsS http://127.0.0.1:8090/v1/models`.

Run `oxe update --check` to check for releases or `oxe update` to install one. Service installs schedule [idle updates](docs/SERVE.md#updates) every six hours. Both use `gh attestation verify` and the release provenance bundle by default. Starting with v0.9.2, standalone stable macOS installs without `gh` verify both binaries against the installed CLI’s Apple Developer ID team. Dev updates and `--require-attestation` always require `gh`. Pass `--no-auto-update` to skip scheduling or `--no-service` to skip both services.

### Pull and chat

Use `oxe pull auto` to register a model and any required drafter, then `oxe run auto` to chat. Run `oxe start --check` to probe hardware and time a short reply. The `oxe serve` router handles concurrent requests and supports native Anthropic `/v1/messages` alongside OpenAI routes. Universal GGUF expands architecture support. Compatible Hugging Face safetensors and MLX-4bit checkpoints can also load from local directories.

On a fresh install, `oxe run auto` picks a model for your RAM, downloads the required files and opens a strict chat. Keep `oxe-server` beside `oxe` for local inference.

```sh
oxe pull --list                         # RAM, disk space, companions and URLs
oxe pull auto --dry-run                 # preview the selected files
oxe pull auto                           # download and register without starting a chat
oxe run auto                            # interactive chat
oxe run qwen4 "Explain RoPE in 3 bullets"
oxe run minicpm5 --endpoint http://127.0.0.1:8090
```

`run` uses a listening server at `127.0.0.1:8090` or starts a temporary local engine and stops it on exit. A running server uses its own catalog. Restart `oxe serve` after adding models so it reads the new entries. In chat, use `/model` to see the active ID, `/stats` for the last turn’s prefill and decode tok/s, `/clear` to reset history, and `/exit` or Ctrl-D to leave. One-shot replies stream to stdout.

`pull` stores each model under `~/.local/share/oxe/models/<id>/` by default. Set `OXE_MODELS_DIR` or pass `--dir DIR` to change the root. Rerun after an interruption to resume. Presets verify the installer’s SHA-256 pins before renaming each `.part` file. Registration uses the same engine admission checks as `oxe models add`. Both commands accept `--config PATH` for a different `models.toml`.

For another public repo, use `oxe pull hf:owner/repo[:quant_or_file]`. For example, `oxe pull hf:openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M --dry-run` queries metadata only. The default preference is Q4_K_M, Q4_K_S, then Q6_K. A split file selects all its shards. Run the printed `owner--repo` ID after pulling. The engine must support the GGUF architecture. Use the curated aliases below for automatic companion downloads.

## Models & Companion Drafters

`auto` uses detected RAM. Choose a preset with `--with-model qwen4`, `minicpm5` or `nanbeige`. Allow about 32, 10 or 4 GiB of disk space respectively. [Preview paths, resume downloads or change directories](docs/SERVE.md#install-a-model).

| Preset | Detected RAM | Model | Companion |
|---|---|---|---|
| `qwen4` | ≥30 GiB | Qwen4-35B-A3B UD-Q4_K_S [1/2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf) · [2/2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf) | Built-in `blk.40` MTP + SAM, no companion required |
| `minicpm5` | 15 to <30 GiB | [MiniCPM5-15B-A2.5B Q4_K_M](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf) | [DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/resolve/main/MiniCPM5-15B-A2.5B-DSpark.gguf) |
| `nanbeige` | 8 to <15 GiB | [Nanbeige4.3-3B Q6_K](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q6_K.gguf) | [DFlash2 Q4_K_M](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/resolve/main/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf) |
| [`oxe pull flux`](docs/IMAGES.md) | ~13 GiB recommended | [FLUX.2-klein 4B Q8_0](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q8_0.gguf) | [Qwen3 encoder](https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf) · [VAE](https://huggingface.co/unsloth/FLUX.2-VAE/resolve/main/split_files/vae/flux2-vae.safetensors) |
| Manual image | — | [Ideogram-4.6-dev snapshot](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | [Prepare weights](docs/IMAGES.md) |
| Manual speech | — | [Fish Speech S2-Pro snapshot](https://huggingface.co/fishaudio/s2-pro/tree/1de9996b6be38b745688de084d87a5633f714e4e) | [Audio setup](docs/SERVE.md#audio-preview-in-v071) |

<details>
<summary>Manual downloads with the optional Hugging Face CLI</summary>

Run the block for your model. For MiniCPM5 and Nanbeige, keep the chat drafter beside the target so `oxe models add` auto-pairs it without draft flags. Pass shard 1 for Qwen4. Run `oxe doctor` to check that the configured drafter file exists and is nonempty.

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf --local-dir qwen4
hf download unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf --local-dir qwen4
oxe models add qwen4/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf --id qwen4
```

```sh
hf download openbmb/MiniCPM5-15B-A2.5B-GGUF MiniCPM5-15B-A2.5B-Q4_K_M.gguf --local-dir minicpm5
hf download openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF MiniCPM5-15B-A2.5B-DSpark.gguf --local-dir minicpm5
oxe models add minicpm5/MiniCPM5-15B-A2.5B-Q4_K_M.gguf --id minicpm5
```

```sh
hf download Nanbeige/Nanbeige4.3-3B-GGUF Nanbeige4.3-3B-Q6_K.gguf --local-dir nanbeige
hf download Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf --local-dir nanbeige
oxe models add nanbeige/Nanbeige4.3-3B-Q6_K.gguf --id nanbeige
```

Review each repository's license and access requirements before downloading image or speech weights. Follow the linked setup guides after download.

```sh
hf download unsloth/FLUX.2-klein-4B-GGUF flux-2-klein-4b-Q8_0.gguf --local-dir klein
hf download unsloth/Qwen3-4B-GGUF Qwen3-4B-Q8_0.gguf --local-dir klein
hf download unsloth/FLUX.2-VAE split_files/vae/flux2-vae.safetensors --local-dir klein
```

```sh
hf download ideogram-ai/Ideogram-4.6-dev --local-dir ideogram
```

```sh
hf download fishaudio/s2-pro --revision 1de9996b6be38b745688de084d87a5633f714e4e --local-dir s2-pro
```

</details>

## Serving paths

| Platform | Serving path | Engineering notes |
|---|---|---|
| Snapdragon X · Linux | Oryon ARM64 assembly and 45 TOPS Hexagon v73 HMX NPU prefill | [Zero-SDK Open LLVM](docs/lab-notes/ZERO-SDK-OPEN-LLVM-HEXAGON.md) and [live Rust Hexagon JIT tile tests](docs/lab-notes/MAGIC1-LIVE-RUST-HEXAGON-HMX-JIT.md) |
| Apple Silicon · macOS | Resident Metal prefill for eligible MiniCPM5, Nanbeige and Qwen4 prompts, plus default Metal decode for eligible Qwen4 models | [Wave 5A](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) · [v0.7.0 CPU with eligible SME2](docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.md) |
| Apple Silicon · Linux | ARM64 assembly with performance cores for decode | [Pure-Rust direct SPIR-V 1.6 JIT](docs/lab-notes/MOONSHOT-SPIRV-JIT-V2.md) runs separately from strict inference |

### GGUF vs FITQ 2.0 — when to use which

- **Default to GGUF (`UD-Q4_K_S`, `Q4_K_M`, `Q6_K`) everywhere — especially on Snapdragon X Linux.** In our [Snapdragon X Plus showdown](docs/lab-notes/V012-FITQ2-VS-GGUF-X-PLUS-SHOWDOWN.md) (`5f303dbb`, `:strict`, `8,192` ctx, `0 B` swap), GGUF `UD-Q4_K_S` beats FITQ 2.0 3 bpw by **1.84–3.00×** (vs 1-PD) and **1.87–4.15×** (vs 2-PD) across cold 4K prefill (`289.46` vs `96.51`/`93.52` tok/s) and decode (`38.62` vs `16.45`/`16.49` Rust code, `114.07` vs `54.64`/`27.52` warm edit), because GGUF runs our hand-tuned Oryon `.S` kernels, Hexagon v73 HMX prefill, and compressed PLE tables.
- **Use FITQ 2.0 on Apple Silicon Metal (or GPU) when RAM-constrained.** FITQ 2.0 is designed for **sub-4-bit (`2.5–3.75 bpw`) quality-per-bit and lower resident footprint** (measured at `15.90` vs `19.31 GiB` peak process RSS on 32 GiB Linux with `256/256` vs `210/256` experts resident) so larger models or longer KV caches stay in memory without spilling — not as a 2× speedup over GGUF. On Apple M4 Pro Metal, isolated synthetic `Fq3p5` GPU dispatches beat `Q4_K` by **1.13–1.47×** (end-to-end production Metal throughput unmeasured). See [docs/FITQ2.md](docs/FITQ2.md) for the full breakdown and hardware guidance.

Use the OpenAI-compatible `/v1/chat/completions`, `/v1/responses` (for modern Codex CLI `wire_api = "responses"`), `/v1/images/generations` and `/v1/images/edits` routes. [`oxe serve`](docs/SERVE.md#endpoints) adds experimental Fish speech at `/v1/audio/speech`, WebSocket sessions at `/v1/realtime` and fixture-only `/v1/audio/transcriptions`. Inspect the catalog and resident state at `/props` or `/_local/status`.

For multiple hosts, [`oxe cluster`](docs/CLUSTER.md) discovers macOS and Linux nodes, plans model placement, and routes OpenAI and Anthropic requests through one endpoint with session affinity and failover.

Both `oxe-server` and `oxe serve` accept [Anthropic Messages](docs/SERVE.md#anthropic-messages) directly. To try Claude Code on a keyless loopback listener, replace `lab` with a text model ID from `/v1/models`.

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8090 ANTHROPIC_API_KEY=local-only claude --model lab
```

## v0.11.0 preview measurements

These tests cover individual changes merged for v0.11.0. The [four-chip comparison with llama.cpp](#oxe-v0100-vs-llamacpp-v120) uses the original v0.10.0 campaign.

| Hardware and workload | Baseline | Preview | What changed |
|---|---:|---:|---|
| Snapdragon X Plus · Qwen4-35B-A3B FITQ2 3 bpw · RAM resume | 9,712.1 ms | 46.5 ms | Restore a snapshot instead of replaying 96 tokens |
| Snapdragon X Elite · Qwen4-35B-A3B UD-Q4_K_S · shared prefix | 27.06 tok/s | 50.63 tok/s | One → eight clients (`OXE_BATCH_MAX_SEQS=8`, default 4: 37.22 tok/s) |
| Snapdragon X Elite · same model · unrelated prompts | 28.58 tok/s | 55.97 tok/s | One → eight clients (`OXE_BATCH_MAX_SEQS=8`, default 4: 40.40 tok/s) |
| Apple M2 · MiniCPM5-15B-A2.5B Q4_K_M · cold 4K prefill | 106.798 tok/s | 115.406 tok/s | +8.06% with SAM-15 |
| Apple M2 · Nanbeige4.3-3B Q6_K · cold 4K prefill | 38.590 tok/s | 39.455 tok/s | +2.24% with DFlash2 |

- **[Snapdragon X Plus](docs/lab-notes/V011-W3-FITQ2-NATIVE-PARITY-1.md)** used a 4 GiB streamed expert cache, Hexagon prefill and MTP depth two. The first request generated 12 tokens. A one-token edit generated six after another chat parked the session. The timer covers the RAM hit alone. The full warm prompt took 489.8 ms. The v0.10.2 repeat took 9,539.8 ms to resume.
- **[Snapdragon X Elite](docs/lab-notes/V011-W1-CONTINUOUS-BATCHING-1.md#192-output-tokens-per-client)** ran one trial per width on the same Linux build (`6a334803`), with 240/256 experts per layer, Hexagon prefill, CPU decode, no prompt cache and no speculation. Linux defaults to `OXE_BATCH_MAX_SEQS=auto` (4 clients: `37.22` shared / `40.40` unrelated aggregate tok/s); the 8-client rows used `OXE_BATCH_MAX_SEQS=8`. Each client sent 70–71 shared-prefix or 30–36 unrelated prompt tokens and received 192 tokens. Timing includes queueing, prefill and the last response. All 9,630 completed `:strict` token IDs in the matrix matched solo references.
- **[Apple M2](docs/lab-notes/V011-W4-M2-LINUX-PREFILL-1.md)** ran two ABBA blocks on a fanless 16 GiB Linux system, comparing `0577b322` with `b2d69a11`. Medians cover all 4,096 prompt tokens with cold KV and thermal pauses. Each request generated two tokens. Nanbeige used a 640% CPU quota in both arms. All 4,128 generated IDs across the wider strict suite matched plain controls. MiniCPM5 four-turn decode fell 3.05%.

## Multi-silicon benchmarks

These **v0.9.1 preview** runs compare the same hardware, model weights and prompts against [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf). Apple rates are three-pass medians in tok/s on oxe `8f76eb43`. Prefill covers the whole uncached prompt. Decode excludes prompt time. Warm edits repeat the cold request.

### Snapdragon X Elite · Linux · 32 GiB

[Qwen4-35B-A3B UD-Q4_K_S](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-AGENT-TTFT.md) on 12 cores with Hexagon v73 HMX (`22d9b79c`) delivered the first token sooner on **8/8 turns**, a **2.74×–7.33×** speedup over native CPU llama.cpp. Each cell shows **oxe / llama.cpp** in seconds, lower is better.

| Transcript | Cold | Append | Tool edit | Restart with restore |
|---|---:|---:|---:|---:|
| 8K | 43.99 / 165.91 | 0.493 / 2.473 | 24.21 / 177.34 | 0.505 / 2.175 |
| 16K | 96.47 / 358.66 | 1.134 / 3.108 | 51.79 / 368.64 | 0.689 / 2.326 |

One pass per size with frozen prompt IDs, 20,480 context and up to 64 greedy outputs. Timing starts after readiness and excludes startup and prior slot save. The 16,456-token edit reused 8,192 tokens on oxe and zero on llama.cpp. Text and IDs matched across engines on three turns. The eight oxe receipts cover strict generation on oxe alone.

For the eight-core Snapdragon X Plus, see the [v0.9.0 Linux measurements](docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md).

### Apple M4 Pro · macOS · 48 GiB

[Qwen4-35B-A3B UD-Q4_K_S on Metal](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M4-PRO-FINAL.md) led **7/7** rates. Warm edit was **3.49×** as fast with 985 vs 981 cached tokens. Median peak process RSS was 19.56 vs 23.91 GiB (4.35 GiB less), excluding some unified memory costs.

| Engine | 4K prefill | 16K prefill | Prose | Code | Cold edit | Warm edit | Sampled |
|---|---:|---:|---:|---:|---:|---:|---:|
| oxe | 651.6 | 655.9 | 68.8 | 71.8 | 116.7 | 152.1 | 79.6 |
| llama.cpp v1.2.0 | 528.1 | 506.5 | 43.7 | 43.6 | 43.8 | 43.5 | 43.7 |

Prefill used 4,096 or 16,320 inputs → 64 outputs. Both engines flagged truncation on the longer run. Prose used 44 → 128, code 53 → 160, edits 985 → 192 and sampled prose 44 → 48 (temperature 0.6, seed 42).

Q3_K_XXS with the UD-Q4_K_S second shard reached **649.5 tok/s** at 16K and **122.8 / 154.5 tok/s** on cold / warm edits. Each quant matched plain Metal on 21/21 requests including three seeded samples. A separate [Q4 numerical audit](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-M4-PRO-7FOR7-SWEEP.md) measured mean KL of 0.002503 from FP32 across 64 positions. Explicit `OXE_METAL_QWEN_PREFILL=1` opts into native dense Q3_K, Q4_K and Q4_0 projections.

Default Q4 won **5/8** agent turns, including restarts at 245 and 309 ms (8K and 16K). It trailed on both appends and the 16K edit. The opt-in 24K preview (`OXE_METAL_QWEN_LONG=1`) won **4/8**, with midpoint reuse bringing edits to 7.26 and 14.21 s. Each schedule matched its own plain replay on all eight turns.

### Apple M2 · Linux · 16 GiB

[Omarchy CPU results](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md) led **10/10** rates with **0 B swap**. Both models together matched plain oxe on **780/780 greedy token IDs**. MiniCPM5 prefill ran at 2.42× llama.cpp and warm edit at 4.32×. Nanbeige reached 1.79× and 5.55× respectively with about 2.03 GiB less peak RSS.

| Model | Engine | 4K prefill | Prose | Code | Cold edit | Warm edit | Peak RSS GiB |
|---|---|---:|---:|---:|---:|---:|---:|
| MiniCPM5-15B-A2.5B Q4_K_M | oxe | 94.4 | 14.8 | 19.0 | 13.2 | 73.8 | 8.152 |
| | llama.cpp v1.2.0 | 39.1 | 11.3 | 12.7 | 8.2 | 17.1 | 7.986 |
| Nanbeige4.3-3B Q6_K | oxe | 46.0 | 9.0 | 17.4 | 9.45 | 37.8 | 5.710 |
| | llama.cpp v1.2.0 | 25.7 | 6.95 | 7.3 | 6.8 | 6.8 | 7.735 |

Prefill used 4,096 → 2 tokens. The short decode tests generated 32 tokens from 21/22/122 inputs for MiniCPM5 prose/code/edit and 22/24/123 for Nanbeige. Warm repeats reused the full prompt on oxe and all but one token on llama.cpp.

The v0.9.0 regression check remains open. On Yoga, MiniCPM5 prose fell 1.6%, warm edit fell 4.4% and Nanbeige code fell 6.5%. Peak RSS rose 0.3% for Qwen4 and 0.4% for MiniCPM5. M4 Pro peak RSS rose on both quantizations and three rates dipped by up to 0.54%. M2 Nanbeige code fell 7.18%, with smaller declines in prefill and warm edit.

## Local images and deep hibernation

Use [`oxe image inspect` and `oxe image add`](docs/IMAGES.md) with compatible local models. Generate with `oxe image MODEL "a letterpress card" card.png 512x512`. Inspection recognizes Hugging Face snapshots and ComfyUI prefixes. Z-Image-Turbo needs a local manifest. FLUX.1 Schnell and Dev are fixed-prompt previews with manual conditioning and registration.

FLUX.2 Klein and Ideogram 4.6 default to `:fast`. Choose `:turbo` for speed or `:strict` for reference rendering. Accelerated image modes can change pixels. [Chat hibernation](docs/SERVE.md#scheduling)

In an earlier Snapdragon X Elite Linux experiment, FLUX.2 Klein 4B at 512×512 used 72/80 HMX linear layers, parallel packing and cached conditioning and VAE stages. [Three paired HTTP runs](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-HMX-PARALLEL-PACK.md) gave medians of **21.26 s cold / 18.46 s warm**. A separate rebased warm run took **17.43 s**. On one card prompt, [PSNR against strict CPU](https://github.com/oxstack/oxe/blob/957ad138f1d990c71f503b803e1a888a9db07052/docs/lab-notes/V091-YOGA-HMX-FLUX-72.md) rose from 21.141 to 22.092 dB (+0.95 dB) over the earlier HMX placement.

## Platform setup

### Optional 2-step boost for peak Hexagon NPU + 32 GiB speed

`oxe` works out of the box on CPU (with all 11 waves of hand-scheduled ARM64 assembly + lossless speculation + continuous batching). To unlock the **45 TOPS Hexagon v73 HMX NPU** and full **256/256 resident experts on Qwen4-35B-A3B** (32 GiB machines):

```sh
# 1. If your release lacks the v73 skeleton, build it with upstream LLVM.
# The matching device shell and FastRPC runtime must already be installed.
tools/setup-hexagon-npu.sh --open-llvm --build-llvm --dest "$HOME/.local/lib/oxe/dsp"

# 2. On 32 GiB Omarchy Linux (systemd-boot or Limine), raise Hexagon DMA CMA to 2 GiB, then reboot:
sudo omarchy-boot-cmdline set oxe-cma cma=2G@0x0-0x1000000000 && sudo omarchy-boot-rebuild
```

*(Verify after reboot with `grep -i cma /proc/meminfo` → `CmaTotal: 2097152 kB`. See [docs/SERVE.md](docs/SERVE.md#enabling-2-gib-cma-for-hexagon-npu-on-snapdragon-x-omarchy) for non-Omarchy distros and [Hexagon SDK details](#npu-crates-and-the-hexagon-sdk) below.)*

## macOS arm64

On Darwin, oxe sets `OMP_NUM_THREADS` to the performance-core count (up to eight) when unset. It defaults to `KMP_BLOCKTIME=0` unless you set a block time or `OMP_WAIT_POLICY`.

Apple Silicon M1–M4 requires macOS 15+ arm64. M1, M1 Pro, M1 Max and M1 Ultra use
NEON DotProd and Metal V3 for eligible prompts. M2–M4 use I8MM, BF16 and SME2
when detected at runtime. On 8 GiB Macs start with Nanbeige4.3-3B. Allow at
least 16 GiB for 15B and 32 GiB for 35B.

Use a native arm64 Rust toolchain and the command line developer tools.
Run the hardware probe before building.

```sh
sh install.sh --check
cargo build --release --locked --bin oxe --bin oxe-server
target/release/oxe-server --model /path/to/model.gguf --host 127.0.0.1 --port 8080
```

Use `target/release/oxe serve --help` for supervised serving and
`target/release/oxe image --help` for image generation. Supply model weights
separately. The Darwin archive installs user binaries without a system service.
See the [native validation and benchmark notes](docs/lab-notes/V070-MACOS-APPLE-M4-PRO.md)
for the optional Flash build, scheduling behavior and test scope.

## Apple Silicon Linux preview

On a 16 GiB Apple M2 running Linux aarch64, build this checkout to try the
[measured CPU paths](docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md).
The installer downloads the latest stable release. Use its hardware probe to
check compatibility first.

```sh
sh install.sh --check
cargo build --locked --release --bin oxe-server
target/release/oxe-server --model /path/to/model.gguf --ctx-size 16384 --ubatch-size 1024 --host 127.0.0.1 --port 8090
```

For Nanbeige or MiniCPM5, keep a matching DFlash2 or DSpark draft beside the model for automatic discovery.
The server uses performance cores for decode and verification and all allowed
cores for prompt segments of at least 64 tokens. Use
`--oxe-cpus 4,5,6,7` on the tested M2 to pin a single team or add
`--oxe-prefill-cpus 0,1,2,3,4,5,6,7` for a separate prompt team. CPU attention
is the Apple Linux default because forced Vulkan attention changed greedy output.

> **Recommended drafting setup:**
> - **`Qwen4-35B-A3B` (`UD-Q4_K_S`)**: use built-in `blk.40` MTP + widened SAM. To reuse an existing DFlash2 file, pass `--draft-model /path/to/Qwen4-35B-A3B-DFlash2-BF16.gguf`. For coding-agent and tool-calling loops, an agent-tuned drop-in DFlash2 checkpoint (`dari-ai/Qwen4-35B-A3B-DFlash2-Agent`) measured **+34.6% to +44.1%** on tool/agent turns (with `-8.2%` to `-14.7%` on plain prose/non-tool edits) in a Snapdragon X Plus ABBA check ([lab note](docs/lab-notes/V012-QWEN4-DFLASH2-AGENT-X-PLUS.md)).
> - **`MiniCPM5-15B-A2.5B` (`Q4_K_M`)**: pair with `MiniCPM5-15B-A2.5B-DSpark.gguf` (`Tree-DSpark + SAM-15 + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 4096` *(Adreno Vulkan `vk_attn` auto-enabled by default!)*.
> - **`Nanbeige4.3-3B` (`Q6_K`)**: pair with `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` (native `DFlash2 + SAM + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 4096` *(Adreno `vk_attn` Wave 3 `Q8 GQA=6` + Hybrid GPU/CPU KV-head split auto-enabled!)*.
>
> *(Optional reversible Linux perf tuner for full Adreno + Oryon clocks: `sudo tools/snapdragon-perf-tune.sh --apply`, or persistent non-root FastRPC permissions via `sudo tools/setup-hexagon-npu.sh --install-udev`. See [step-by-step NPU setup](#replicating-qwen4-35b-a3b--memlat--hexagon-npu-prefill-on-snapdragon-x) below.)*

### Snapdragon X Hardware Sizing (16 GiB vs 32 GiB Shared RAM)

| RAM | Suggested starting point |
|---|---|
| 32 GiB | Qwen4 UD-Q4_K_S with built-in MTP. Check expert residency after prewarm. |
| 16 GiB | Start with Nanbeige for desktop headroom. For Qwen4, review the [capped Q3_K_XXS test](docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md) before downloading. |

For a separate [1M-token context](docs/SERVE.md#optional-1m-token-context), use the NVMe-backed worker. This is a capacity setting. The release benchmarks above used shorter prompts.

## What is in the repository

| Binary / crate | What it is |
|---|---|
| `oxe` (`crates/oxe-cli`) | The command-line tool: `oxe serve` and `oxe models add` (see [docs/SERVE.md](docs/SERVE.md)), the offline [`oxe compile`](docs/OXE2.md) weight compiler, plus `gen`, `trace`, `compare`, `verify`, `bench` and `cache`. |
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
  Adreno GPUs, and opt-in Hexagon v73 HMX host support (`--oxe-npu-prefill device`,
  dynamically loading open-source `libcdsprpc.so`; no Qualcomm Hexagon SDK binaries are bundled).
- Model weights are not part of this repository: bring your own GGUF files.

## Install from a release tarball

The [release workflow](.github/workflows/release.yml) packages Linux aarch64 and macOS 15+ arm64 separately.
Both archives contain `usr/bin/oxe`, `usr/bin/oxe-server`, licences and a README.
Linux also includes `usr/bin/local-ai-memlat-boot` and documents the minimum glibc version.

Download `SHA256SUMS` and your platform archive from the same release. Replace
`vX.Y.Z` with the tag and use `darwin` in place of `linux` on macOS.
With only one archive downloaded, check its entry in the combined manifest.

```sh
awk '$2 == "oxe-vX.Y.Z-linux-aarch64.tar.gz"' SHA256SUMS | sha256sum -c -
gh attestation verify oxe-vX.Y.Z-linux-aarch64.tar.gz --repo oxstack/oxe \
  --signer-workflow oxstack/oxe/.github/workflows/release.yml
tar xzf oxe-vX.Y.Z-linux-aarch64.tar.gz
cd oxe-vX.Y.Z-linux-aarch64
./usr/bin/oxe --version
```

On macOS use `shasum -a 256 -c -` for the checksum step. Continue only if both checks succeed.
The attestation identifies the release workflow, commit and tag. The Linux archive also
lists per-binary checksums in `README.txt`.

**Rolling dev builds.** Every push to main publishes a `dev` prerelease
(`.github/workflows/dev-build.yml`), signed and sum-checked the same way.
`tools/lab/dev-update.sh` installs the newest one under `~/.local/state/oxe/dev-builds/default/`
and switches its `current` symlink; it does not touch `PATH` or any stable install.

## Build from source

### Apple Silicon on macOS

The prebuilt macOS release installed by `install.sh` already includes `--features flash`
for Qwen4 with Metal and native MTP. For a source build, use Apple clang from the Xcode
Command Line Tools, Rust 1.100.1 and Homebrew:

```sh
brew install cmake ninja libomp
export OXF_GGML_PROD="$PWD/target/ggml-prod"
tools/ci/build_ggml_prod.sh "$(mktemp -d)"
cargo build --release --locked -p server --bin oxe-server --features flash
cargo build --release --locked -p oxe-cli --bin oxe
```

Leave `OpenMP_ROOT` unset when running `build_ggml_prod.sh` so `libggml-cpu.a` uses its built-in
threadpool rather than OpenMP (`crates/qwen4exp/build.rs` links Homebrew's static `libomp.a`
automatically; add `LIBRARY_PATH=/opt/homebrew/opt/libomp/lib` only if your linker cannot find it).
Check `target/release/oxe-server --help` for `Compiled flash: yes`.
On Apple Silicon, Qwen4 defaults to a prefill microbatch of 2048.
Eligible Qwen4-35B models also use Metal for strict decode and speculative
verification with fully resident experts and compact Q8 KV. Set
`OXE_METAL_QWEN_STEP=0` before startup to keep Metal prefill and use CPU steps.
See the [M4 Pro results and trade-offs](docs/lab-notes/V090-WAVE14A-METAL-DEFAULT-CROWN.md)
and [eligibility requirements](docs/ENVIRONMENT.md).

### Linux aarch64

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

## Register and serve models manually

With a binaries-only installation, register a model and serve it on port 8090.

```sh
oxe models add /path/to/model.gguf
oxe start --check         # verify a chat and print prefill and decode tok/s
oxe start                 # run oxe serve on 127.0.0.1:8090
```

Use `--model ID` with `--check` to select a text model. Set `max_concurrent = 2` in its
[`models.toml` entry](docs/SERVE.md#scheduling) to forward two chats at once (default 1).

Model arguments, cache and API-key handling are in [docs/SERVE.md](docs/SERVE.md). Use it from
`ox` as a local provider:

```sh
ox provider add oxe --base-url http://127.0.0.1:8090/v1 --wire chat_completions --env-key OXE_API_KEY
```

`oxe-server` binds `127.0.0.1` by default, accepts only loopback `Host` names and refuses a
non-loopback bind without an API key file (`--api-key-file` or `OXE_API_KEY_FILE`).

## Upstream Snapdragon X Kernel & Toolchain Fixes

[FastRPC queue RFC and validation guide](docs/upstream/LINUX-FASTRPC-QUEUE.md)
for Snapdragon X Elite (X1E80100) and X Plus (X1P42100) covers CDSP round trips,
Adreno X1-45/X1-85 DMA-BUF sharing and MEMLAT experiments. Hardware validation is pending.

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
`flash-npu-device` host support precompiled. With a compatible v73 skeleton and shell,
enable `--oxe-npu-prefill device` without rebuilding the server. `libcdsprpc.so`
is loaded via `dlopen()` for device prefill. Release CI builds the [MIT v73
skeleton](docs/HEXAGON-NPU.md) with upstream LLVM directly into the tarball.
The repository contains no compiled skeleton. Qualcomm SDK material and the
firmware-specific shell are excluded from both the tree and the release.

**Native ARM64 build without the SDK.** Build [upstream LLVM with Hexagon
support](docs/lab-notes/ZERO-SDK-OPEN-LLVM-HEXAGON.md) once, then run
`tools/setup-hexagon-npu.sh --open-llvm --dest "$HOME/.local/lib/oxe/dsp"`
with the matching device shell already installed. For CI or a build without
device access, use `--open-llvm --build-only --out /tmp/oxn-open-dsp`.
Pass `--llvm-bin DIR` for a custom LLVM installation.

On 32 GiB Snapdragon X systems running Omarchy, [enable 2 GiB CMA for Hexagon](docs/SERVE.md#enabling-2-gib-cma-for-hexagon-npu-on-snapdragon-x-omarchy)
to give zero-copy `rpcmem` buffers 4× the previous 512 MiB capacity. These commands
work with both systemd-boot and Limine.

```sh
sudo omarchy-boot-cmdline set oxe-cma cma=2G@0x0-0x1000000000
sudo omarchy-boot-rebuild
# reboot, then verify:
grep -i cma /proc/meminfo   # expect CmaTotal: 2097152 kB
```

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
   `qccdsp8380.mbn` firmware build ID) and choose a local build or install mode.
   SDK builds require your own Qualcomm Hexagon SDK licence.

   ```sh
   # Native build with the upstream toolchain described above
   tools/setup-hexagon-npu.sh --open-llvm

   # One-command download (prompts to accept Qualcomm's SDK license),
   # local build of npu/oxn/dsp/ -> liboxn_skel_v73.so, and install:
   tools/setup-hexagon-npu.sh --download

   # Or point at an already-downloaded Qualcomm Hexagon SDK:
   tools/setup-hexagon-npu.sh --sdk /path/to/Hexagon_SDK

   # Or install prebuilt DSP files directly:
   tools/setup-hexagon-npu.sh \
     --shell /path/to/fastrpc_shell_unsigned_3 \
     --skel  /path/to/liboxn_skel_v73.so
   ```

   **Using the Qualcomm SDK on ARM64 Linux (`qemu-x86_64` / `box64`):** The MIT-licensed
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

   `oxe models add` automatically wires `--oxe-npu-prefill auto`, `--ubatch-size 2048`, and the
   default drafter for the selected model, and `oxe serve` automatically injects
   `OXN_ATTENDED=1`, `FASTRPC_LIB`, and `DSP_LIBRARY_PATH` plus enables Wave 10 HMX
   FlashAttention-2 (`OXE_NPU_ATTN=auto`) and Adreno Vulkan prefill (`OXE_VK_ATTN=auto`) out of
   the box while keeping strict speculative verify 100% on CPU for bit-exact parity. To pin
   the full configuration, use this example in `~/.config/oxe/models.toml`.

   ```toml
   [environment]
   OXN_ATTENDED = "1"
   FASTRPC_LIB = "/usr/lib/libcdsprpc.so"
   DSP_LIBRARY_PATH = "/home/YOUR_USER/.local/lib/oxe/dsp;/usr/share/qcom/hexagon/v73"

   [models.qwen4-35b-a3b-local]
   model = "/path/to/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf"
   arguments = [
     "--engine", "qwen4",
     "--spec-type", "mtp", "--draft", "3",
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
     redistributed here. Supply the matching shell locally and build the skeleton with
     upstream LLVM or your licensed SDK.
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

MIT; see [LICENSE](LICENSE). Copyright (c) 2026 Oscar Nordström.

Vendored code keeps the licence of its source: `vendor/ggml-subset/` and `vendor/ggml-flash/` are
MIT, and the image crates port code from stable-diffusion.cpp (MIT). Code ported from llama.cpp is
named in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES). Model weights, vendor runtimes and the Hexagon
SDK are not included and have their own terms.

Snapdragon and Hexagon are trademarks of Qualcomm Incorporated. This is an independent project,
not affiliated with, sponsored by, or endorsed by Qualcomm.
