# oxe · Multi-Silicon Local AI Engine

Run a coding assistant on Snapdragon X Linux or Apple Silicon with macOS or Linux. In the M4 Pro preview, oxe strict processed a 3,942-token MiniCPM5 prompt at **984.1 tok/s** versus **836.5 tok/s** for llama.cpp Metal. [Wave 5A results](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md)

[Install](#quick-start) · [Compare four chips](#multi-silicon-benchmarks) · [Generate images](#local-images-and-deep-hibernation) · [Serve models](docs/SERVE.md)

## Quick start

The installer selects the [latest stable release](https://github.com/oxstack/oxe/releases). Install GitHub CLI (`gh` with `attestation verify`) first. The installer checks the archive with `sha256sum` or `shasum -a 256` and verifies its build provenance before extraction. Features marked v0.7.1 require a build that includes them.

**One-command install (engine + recommended model + drafter)**

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh -s -- --with-model auto
```

**Engine only** · [stable](https://github.com/oxstack/oxe/releases/latest) or signed [rolling dev](https://github.com/oxstack/oxe/releases/tag/dev)

```sh
# Stable
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh
# Dev
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh -s -- --channel dev
```

**Switch channels** on an existing channel-aware install with `oxe update --channel dev`. Return with `oxe update --channel stable`, even if stable is older. Manual and scheduled updates remember your choice.

- **Linux aarch64** · To supply a GGUF, replace the final `sh` in the stable command with `sh -s -- --model /path/to/model.gguf` or append `--model /path/to/model.gguf` to the dev command. The user service listens on loopback port 8090. The v0.7.0 package includes the open LLVM v73 skeleton for Snapdragon. The device still needs firmware, the matching shell and FastRPC.
- **macOS 15+ arm64** · The native macos-15 workflow builds the Sigstore-attested `darwin-aarch64` archive with static OpenMP and no Homebrew runtime dependencies. Supply `--model /path/to/model.gguf` for a user LaunchAgent or use the printed foreground command.
- Place a matching draft beside your GGUF for automatic speculation. Check available aliases with `curl -fsS http://127.0.0.1:8090/v1/models`.

Starting with v0.7.1, run `oxe update --check` to check for releases or `oxe update` to install one. Service installs schedule [idle updates](docs/SERVE.md#updates) every six hours. Both manual and scheduled updates require `gh attestation verify` and the release provenance bundle before extraction. Pass `--no-auto-update` to skip scheduling or `--no-service` to skip both services.

### Pull and chat (v0.7.2 preview)

With a build that includes these commands, start with `oxe run auto`. On a fresh install it picks a model for your RAM, downloads its companion drafter and opens a strict chat. Keep `oxe-server` beside `oxe` for local inference.

```sh
oxe pull --list                         # RAM, disk space, companions and URLs
oxe pull auto --dry-run                 # preview this machine’s pair
oxe pull auto                           # download and register without starting a chat
oxe run auto                            # interactive chat
oxe run qwen4 "Explain RoPE in 3 bullets"
oxe run minicpm5 --endpoint http://127.0.0.1:8090
```

`run` uses a listening server at `127.0.0.1:8090` or starts a temporary local engine and stops it on exit. A running server uses its own catalog. Restart `oxe serve` after adding models so it reads the new entries. In chat, use `/model` to see the active ID, `/stats` for the last turn’s prefill and decode tok/s, `/clear` to reset history, and `/exit` or Ctrl-D to leave. One-shot replies stream to stdout.

`pull` stores each model under `~/.local/share/oxe/models/<id>/` by default. Set `OXE_MODELS_DIR` or pass `--dir DIR` to change the root. Rerun after an interruption to resume. Presets verify the installer’s SHA-256 pins before renaming each `.part` file. Registration uses the same engine admission checks as `oxe models add`. Both commands accept `--config PATH` for a different `models.toml`.

For another public repo, use `oxe pull hf:owner/repo[:quant_or_file]`. For example, `oxe pull hf:openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M --dry-run` queries metadata only. The default preference is Q4_K_M, Q4_K_S, then Q6_K. A split file selects all its shards. Run the printed `owner--repo` ID after pulling. The engine must support the GGUF architecture. Use the curated aliases below for automatic companion downloads.

## Models & Companion Drafters

`auto` uses detected RAM. Choose a specific pair with `--with-model qwen4`, `minicpm5` or `nanbeige`. Allow about 33, 10 or 4 GiB of disk space respectively. [Preview paths, resume downloads or change directories](docs/SERVE.md#install-a-model).

| Preset | Detected RAM | Model | Companion |
|---|---|---|---|
| `qwen4` | ≥30 GiB | Qwen4-35B-A3B UD-Q4_K_S [1/2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf) · [2/2](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/main/UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf) | [DFlash2 BF16](https://huggingface.co/gufo-org/Qwen4-35B-A3B-DFlash2-GGUF/resolve/main/Qwen4-35B-A3B-DFlash2-BF16.gguf) |
| `minicpm5` | 15 to <30 GiB | [MiniCPM5-15B-A2.5B Q4_K_M](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF/resolve/main/MiniCPM5-15B-A2.5B-Q4_K_M.gguf) | [DSpark](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-DSpark-GGUF/resolve/main/MiniCPM5-15B-A2.5B-DSpark.gguf) |
| `nanbeige` | 8 to <15 GiB | [Nanbeige4.3-3B Q6_K](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-GGUF/resolve/main/Nanbeige4.3-3B-Q6_K.gguf) | [DFlash2 Q4_K_M](https://huggingface.co/Nanbeige/Nanbeige4.3-3B-Dflash2-GGUF/resolve/main/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf) |
| Manual image | — | [FLUX.2-klein 4B Q8_0](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q8_0.gguf) | [Qwen3 encoder](https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf) · [VAE](https://huggingface.co/unsloth/FLUX.2-VAE/resolve/main/split_files/vae/flux2-vae.safetensors) |
| Manual image | — | [Ideogram-4.6-dev snapshot](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | [Prepare weights](docs/IMAGES.md) |
| Manual speech | — | [Fish Speech S2-Pro snapshot](https://huggingface.co/fishaudio/s2-pro/tree/1de9996b6be38b745688de084d87a5633f714e4e) | [Audio setup](docs/SERVE.md#audio-preview-in-v071) |

<details>
<summary>Manual downloads with the optional Hugging Face CLI</summary>

Run the block for your model. Keep the chat drafter beside the target so `oxe models add` auto-pairs it without draft flags. Pass shard 1 for Qwen4. Run `oxe doctor` (v0.7.1) to check that the configured drafter file exists and is nonempty.

```sh
hf download unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf --local-dir qwen4
hf download unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_S/Qwen4-35B-A3B-UD-Q4_K_S-00002-of-00002.gguf --local-dir qwen4
hf download gufo-org/Qwen4-35B-A3B-DFlash2-GGUF Qwen4-35B-A3B-DFlash2-BF16.gguf --local-dir qwen4/UD-Q4_K_S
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
| Apple Silicon · macOS | v0.7.1 preview · Resident Metal prefill by default for eligible MiniCPM5, Nanbeige and Qwen4 prompts | [Wave 5A](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) · [v0.7.0 CPU with eligible SME2](docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.md) |
| Apple Silicon · Linux | ARM64 assembly with performance cores for decode | [Pure-Rust direct SPIR-V 1.6 JIT](docs/lab-notes/MOONSHOT-SPIRV-JIT-V2.md) runs separately from strict inference |

Use the OpenAI-compatible `/v1/chat/completions`, `/v1/responses` (for modern Codex CLI `wire_api = "responses"`), `/v1/images/generations` and `/v1/images/edits` routes. In the v0.7.1 preview, [`oxe serve`](docs/SERVE.md#endpoints) adds experimental Fish speech at `/v1/audio/speech`, WebSocket sessions at `/v1/realtime` and fixture-only `/v1/audio/transcriptions`. Inspect the catalog and resident state at `/props` or `/_local/status`.

## Multi-silicon benchmarks

**v0.7.0 results · v0.7.1 X Elite and macOS previews.** The default strict mode reached **757.7 tok/s** on a whole MiniCPM5 prompt and **197.0 tok/s** decoding a repeated edit on X Elite. In the [v0.7.0 M4 Pro CPU comparison](https://github.com/oxstack/oxe/blob/de25d5eb8a5e79d64f965830d5edd4d14f6322a0/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.md), Qwen4 strict decoded cold edits at **3.43×** and warm edits at **3.74×** the Metal rate. Prompt processing can reverse the result.

The X Elite preview reports three-pass medians in tok/s. X Plus and M2 Linux report one observation per cell. Prefill covers the whole uncached summary (MiniCPM5 2,129 or Nanbeige 2,414 input → 64 output). Edits measure decode over 192 output tokens. Cold reuses zero prompt tokens. The X Elite server stays resident between passes. Warm repeats the edit with all 983 MiniCPM5, 985 Qwen4 or 1,066 Nanbeige input tokens cached in oxe. llama.cpp reprocessed one token on MiniCPM5 and Nanbeige and four on Qwen4 where measured.

MiniCPM5-15B-A2.5B Q4_K_M uses DSpark, Qwen4-35B-A3B UD-Q4_K_S uses DFlash2 BF16 and Nanbeige4.3-3B Q6_K uses DFlash2 Q4_K_M. LLMs default to strict, 0-ULP lossless decoding. Greedy checks compare response text with plain oxe on the same build. They establish neither logit equality nor cross-engine parity. Prefill always stays strict.

For daily chat, try `:fast`. For brainstorming, try `:turbo`. Both stop copying at the first disagreement with their own target. Both can be slower and can change output, including code and tool arguments. Use the base model for exact decoding. On M4 Pro, three-pass MiniCPM5 code medians were 116.0 / 118.0 / 121.6 tok/s in strict / fast / turbo order. 5 of 16 workloads followed that speed order. See the [tier rules and M4 Pro measurements](docs/lab-notes/V071-MONOTONIC-FAST-TURBO.md).

¹ [Archived Snapdragon CPU reference](https://github.com/oxstack/oxe/blob/23cf397a257f3be137d6a7fd8fc401727914c9f6/README.md#L79-L94) from the v0.6.0 suite. No new llama.cpp run on X Elite. X Plus used a fresh local CPU baseline. Apple M2 reused archived CPU and Vulkan runs. All llama.cpp comparisons use a4b2f3b.

### [Snapdragon X Elite 12c](https://github.com/oxstack/oxe/blob/9f9df1e6b2c3f286869c9ccc9b0c254502c2d3e6/docs/lab-notes/V071-SNAPDRAGON-TIERS.md) · 32 GiB

Linux · Hexagon prefill · v0.7.1 preview 8bee144. Three-pass medians. All 30 strict responses matched plain. Measured on a live desktop; The llama.cpp CPU reference is archived.

| Workload | oxe strict | :fast | :turbo | oxe plain | llama.cpp CPU¹ |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 · prefill | **757.7** | 761.3 | 626.1 | 668.3 | 122.7 |
| MiniCPM5 · warm edit | **197.0** | 113.9 | 111.0 | 50.2 | — |
| Qwen4 · cold edit | **102.6** | 107.8 | 120.8 | 30.4 | — |
| Qwen4 · warm edit | **87.5** | 111.0 | 111.9 | 29.8 | — |

### [Snapdragon X Plus 8c](https://github.com/oxstack/oxe/blob/0a9b320e069641c141bd150878b8067ce9dbc2ea/docs/lab-notes/V070-X-PLUS-SHOWCASE.md) · 32 GiB

Linux · Preview build 329009e. Strict matched 194/194 controls including batch slots. On the Qwen4 summary follow-up, llama.cpp CPU led 16.7 to 12.4 tok/s.

| Workload | oxe strict | :fast | :turbo | llama.cpp CPU |
|---|---:|---:|---:|---:|
| MiniCPM5 · prefill | **576.1** | 643.7 | 671.0 | 118.6 |
| MiniCPM5 · warm edit | **175.2** | 107.7 | 184.5 | 24.6 |
| Qwen4 · cold edit | **92.1** | 104.1 | 108.5 | 16.7 |
| Qwen4 · warm edit | **105.5** | 121.6 | 122.5 | 11.1 |

### Apple M4 Pro · macOS · v0.7.1 preview

**[Wave 5A preview · 4d0b7a4](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) · [HTTP measurements and hashes](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.json)**

Apple M4 Pro (8P + 4E, 48 GiB), macOS 27.2.1 arm64. Each oxe result is the median for that metric across five strict HTTP passes (`731e998`) against the single Wave 4A llama.cpp Metal run at `a4b2f3b` with identical weights and request hashes. The release build used Flash, a 16,384-token context, temperature zero and `OXE_METAL=auto`. We left `OXE_METAL_RESIDENT`, `OXE_METAL_QWEN_PREFILL` and `OXE_METAL_PREFILL` unset.

**MiniCPM5 and Nanbeige** use strict resident Metal V3 prefill by default for eligible cold prompts on macOS Apple Silicon. Unsupported prompts fall back to CPU. Set `OXE_METAL_RESIDENT=0` to disable resident prefill.

**Qwen4** uses resident Metal prefill by default on eligible Apple Silicon requests with prewarmed experts. Set `OXE_METAL_QWEN_PREFILL=0` to disable it for Qwen4. Decode runs on CPU.

Each pair shows **oxe strict / llama.cpp Metal**. oxe led 4 of 4 uncached summary prefills and 16 of 16 HTTP wall times. Cold edits start fresh. Warm edits repeat the input with caching enabled, so the remaining prompt lengths differ by engine.

| Workload | Input → output | Prefill (tok/s) | Decode (tok/s) | HTTP wall (ms) |
|---|---:|---:|---:|---:|
| MiniCPM5 summary | 2,129 → 64 | 998.2 / 894.9 | 75.0 / 87.5 | 2,982 / 3,106 |
| MiniCPM5 summary | 3,942 → 64 | 984.1 / 836.5 | 80.8 / 84.1 | 4,787 / 5,467 |
| Qwen4 summary | 5,548 → 64 | 645.9 / 561.8 | 61.2 / 42.0 | 9,593 / 11,383 |
| Nanbeige summary | 2,414 → 64 | 375.5 / 349.6 | 35.2 / 33.4 | 8,232 / 8,799 |
| MiniCPM5 cold edit | 983 → 192 | 918.3 / 934.0 | 120.4 / 93.6 | 2,671 / 3,095 |
| MiniCPM5 warm edit | 983 → 192 | — | 219.4 / 92.3 | 877 / 2,084 |
| Qwen4 cold edit | 985 → 192 | 567.4 / 576.0 | 146.6 / 42.7 | 3,031 / 6,189 |
| Qwen4 warm edit | 985 → 192 | — | 175.0 / 43.4 | 1,099 / 4,454 |
| Nanbeige cold edit | 1,066 → 192 | 376.6 / 371.1 | 56.2 / 35.0 | 6,246 / 8,331 |
| Nanbeige warm edit | 1,066 → 192 | — | 90.4 / 35.1 | 2,125 / 5,481 |

**Qwen4 strict.** The 5,548-token summary took 9,593 / 11,383 ms (oxe / llama.cpp Metal). The warm edit completed **4.05× faster** with oxe (1,099 / 4,454 ms for 192 output tokens). The [lab notes](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) compare CPU and Metal prefill and explain how the different continuations affected draft acceptance.

**Strict checks.** All 16 greedy speculative responses matched plain oxe on the same backend and repeated exactly. Checks covered request and response hashes, finish reason and token usage. Sampled speculation was untested. The full-vocabulary logit hashes for 64 predictions per summary matched Wave 4A. On those trajectories resident Metal had lower mean KL divergence than oxe CPU against both independent FP32 and llama.cpp Metal references.

<details>
<summary>Historical v0.7.0 M4 Pro CPU results · tok/s</summary>

[Apple M4 Pro · macOS](https://github.com/oxstack/oxe/blob/de25d5eb8a5e79d64f965830d5edd4d14f6322a0/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.md) · 48 GiB

With eligible SME2, 15/15 strict responses matched plain oxe. In this CPU run, llama.cpp Metal led all summary prefills. Qwen4 cold edits finished in 4.97 s on oxe versus 6.14 s on Metal. Metal finished cold MiniCPM5 and Nanbeige edits first.

| Workload | oxe strict | :fast | :turbo | llama.cpp CPU | llama.cpp Metal |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 · prefill | **323.7** | 344.3 | 327.3 | 180.3 | 820.9 |
| MiniCPM5 · warm edit | **207.1** | 175.4 | 170.2 | 71.4 | 93.1 |
| Qwen4 · cold edit | **147.9** | 150.7 | 163.0 | 41.6 | 43.1 |
| Qwen4 · warm edit | **160.2** | 162.7 | 167.7 | 42.0 | 42.8 |

</details>

### [Apple M2 · Linux](https://github.com/oxstack/oxe/blob/c7e7a052e8bf6566fa31cfad291bd5730182a2db/docs/lab-notes/V070-APPLE-M2-VS-LLAMACPP.md) · 16 GiB

CPU · 14/14 strict matches. Archived llama.cpp Vulkan runs offloaded 16/29 MiniCPM5 layers and all 45 Nanbeige layers. Both relaxed modes changed all 14 responses.

| Workload | oxe strict | :fast | :turbo | llama.cpp CPU | llama.cpp Vulkan |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 · prefill | **156.03** | 150.07 | 151.55 | 55.6 | 85.08 |
| MiniCPM5 · warm edit | **85.38** | 36.04 | 73.21 | 18.64 | 21.37 |
| Nanbeige · prefill | **65.56** | 63.07 | 61.2 | 24.22 | 71.48 |
| Nanbeige · warm edit | **35.82** | 24.34 | 36.78 | 5.56 | 8.87 |

## Local images and deep hibernation

Image models default to **fast**. Use `flux2-klein` or `flux2-klein:fast` for the same accelerated path, `flux2-klein:strict` for the unpacked FP32 reference, or `flux2-klein:turbo` for more aggressive approximation. In [models.toml](docs/IMAGES.md#register-and-serve), set `fast_mode = false` to make the base image ID strict. LLMs still default to strict.

On a 32 GiB Snapdragon X Plus, one chat process put Qwen4 to sleep, made a FLUX.2 Klein image and reused **39/39** live positions without recomputing a previous token.

| Chat RSS before → asleep | Sleep | 256×256 HTTP including sleep | Wake admission | Full second turn including wake |
|---|---|---|---|---|
| 17.369 → **0.997 GiB** | 1,435.01 ms | **19.4799 s** | 1,927.09 ms | 8.1166 s |

The four-step request was **17.91× faster** than the earlier 348.7998 s run with compiler load and a different expert quota. A separate 512×512 request took **22.5335 s** on an already listening image server, excluding the handoff. [Handoff timings and reproduction](docs/lab-notes/WAVE-HMX-IMAGE-10X.md) · [Image setup](docs/IMAGES.md)

The project also reports **1.54 GiB** asleep with **10,560** live KV positions in a [separate long session](docs/lab-notes/V071-FISH-AUDIO-REALTIME1-MINI-BLUEPRINT.md). The timed table above covers the short HTTP test.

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
[measured CPU paths](docs/lab-notes/V070-APPLE-M2-FIRST-CLASS.md) before release.
The installer downloads the latest stable release. Use its hardware probe to
check compatibility first.

```sh
sh install.sh --check
cargo build --locked --release --bin oxe-server
target/release/oxe-server --model /path/to/model.gguf --ctx-size 16384 --ubatch-size 1024 --host 127.0.0.1 --port 8090
```

Keep a matching DFlash2 or DSpark draft beside the model for automatic discovery.
The server uses performance cores for decode and verification and all allowed
cores for prompt segments of at least 64 tokens. Use
`--oxe-cpus 4,5,6,7` on the tested M2 to pin a single team or add
`--oxe-prefill-cpus 0,1,2,3,4,5,6,7` for a separate prompt team. CPU attention
is the Apple Linux default because forced Vulkan attention changed greedy output.

> **Recommended companion draft GGUFs (auto-discovered when placed beside your model, or pass `--draft-model`):**
> - **`Qwen4-35B-A3B` (`UD-Q4_K_S`)**: pair with `Qwen4-35B-A3B-DFlash2-BF16.gguf` (`Tree-DFlash2 + SAM-15 + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered, skips `blk.40` MTP to save ~593 MiB RAM) + `--oxe-npu-prefill device --ubatch-size 2048`.
> - **`MiniCPM5-15B-A2.5B` (`Q4_K_M`)**: pair with `MiniCPM5-15B-A2.5B-DSpark.gguf` (`Tree-DSpark + SAM-15 + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 4096` *(Adreno Vulkan `vk_attn` auto-enabled by default!)*.
> - **`Nanbeige4.3-3B` (`Q6_K`)**: pair with `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` (native `DFlash2 + SAM + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 4096` *(Adreno `vk_attn` Wave 3 `Q8 GQA=6` + Hybrid GPU/CPU KV-head split auto-enabled!)*.
>
> *(Optional reversible Linux perf tuner for full Adreno + Oryon clocks: `sudo tools/snapdragon-perf-tune.sh --apply`, or persistent non-root FastRPC permissions via `sudo tools/setup-hexagon-npu.sh --install-udev`. See [step-by-step NPU setup](#replicating-qwen4-35b-a3b--memlat--hexagon-npu-prefill-on-snapdragon-x) below.)*

### Snapdragon X Hardware Sizing (16 GiB vs 32 GiB Shared RAM)

| Machine RAM | Recommended Setup | Typical Context | Notes |
|---|---|---|---|
| **32 GiB** *(X Elite / X Plus)* | **`Qwen4-35B-A3B` `UD-Q4_K_S` + `Tree-DFlash2 + SAM`** (flagship) or **`MiniCPM5-15B-A2.5B` `Q4_K_M` + `Tree-DSpark + SAM`** (multitasking) | **64K – 1M** | 256/256 experts 100% resident (`22.1 GiB` RSS for Qwen4, `10.5 GiB` for MiniCPM5) + Hexagon HMX + `868.7 MiB` NVMe-paged 1M QSA cache. |
| **16 GiB** *(X Elite / X Plus)* | **`MiniCPM5-15B-A2.5B` `Q4_K_M` + `Tree-DSpark + SAM`** (`10.54 GiB` RSS at `16K`; verified **`10.99 GiB`** at `64K` F16 / **`11.64 GiB`** at `128K` `kv8` / **`13.26 GiB`** at `256K` `kv8`!), **`Nanbeige4.3-3B` `Q6_K`** (`6.51 GiB` RSS), or **SSD-streamed `Qwen4-35B-A3B` `UD-Q4_K_S` + `DFlash2-BF16`** (**`9.10 GiB`** Peak `VmHWM` at `1,048,576`-token configured context!) | **16K – 1M** | `MiniCPM5` (`10.54–11.64 GiB` up to `128K` `kv8`) and `Nanbeige` (`6.51 GiB`) run 100% resident with `4.4–9.5 GiB` free for OS + IDE; verified SSD-streamed `Qwen4-35B-A3B` (`86/256` resident experts + `4× io_uring SQPOLL O_DIRECT` + `898.32 MiB` NVMe-paged 1M QSA) runs in **`9.10 GiB` Peak `VmHWM`** (zero swap under `MemoryMax=13G, MemorySwapMax=0`) — leaving `~6.9 GiB` free on a 16 GiB laptop! |

### 1M-token context with 868.7 MiB of resident cache

[Capacity and memory evidence from v0.5.18](https://github.com/oxstack/oxe/blob/b019b8c8db4b0bbfcad5f2d2afaafa4f710d8d26/README.md#L88-L96). The bit-exact test covers paged attention against its in-memory reference. The llama.cpp totals are estimates.

With `OXE_QWEN4_NVME_KV=auto`, `oxe` keeps Qwen4-35B-A3B's tiny Indexer-K (`610.4 MiB`) + a bounded `256 MiB` Clock hot cache in RAM while streaming cold 4 KiB-aligned K/V pages from NVMe via `io_uring READ_FIXED` (`0.89–0.94 ms` steady gather, **0-ULP bit-exact `memcmp == 0`**):

| Engine / KV Configuration (`Qwen4-35B-A3B` `UD-Q4_K_S`, `1M` configured ctx) | KV Cache RAM | Total RAM Needed (Model + KV + Runtime) | Fits in 16 / 32 GiB RAM (`MemorySwapMax=0`)? |
|---|---:|---:|---|
| **Standard `llama.cpp` default (`FP16` KV)** | **~19.7 GiB** (`19.07 GiB` K/V + `0.60 GiB` Indexer-K) | **~41–43 GiB** | **No** (exceeds both 16 GiB and 32 GiB) |
| **`llama.cpp` quantized KV (`-ctk q8_0 -ctv q4_0`)** | **8.34 GiB** (`7.75 GiB` K/V + `0.60 GiB` Indexer-K) | **~30–31 GiB** | No on 16 GiB; barely / OOMs with desktop on 32 GiB |
| **`oxe` 32 GiB Resident + NVMe-Paged QSA (`0-ULP` bit-exact)** | **`868.7 MiB` (`0.85 GiB`)** | **~22–23 GiB** *(256/256 experts in RAM)* | **Yes on 32 GiB** — ~9 GiB free headroom, zero swap |
| **`oxe` 16 GiB SSD-Streamed + NVMe-Paged QSA *(verified `v0.5.18`, `1,048,576` configured ctx)*** | **`898.32 MiB` (`0.88 GiB`)** *(index + hot cache + DMA buf at `1,048,576` pos)* | **`9.10 GiB` Peak `VmHWM`** *(`8.98 GiB` `VmRSS`, `86/256` experts + `4× io_uring`)* | **Yes on 16 GiB** — ~6.9 GiB free (`MemoryMax=13G, MemorySwapMax=0`, `UD-Q4_K_S` + `DFlash2-BF16`, strict mode, Hexagon device prefill, **1,306 uncached Rust input → 75 output tokens** at `88.5` prefill / `16.1` decode tok/s, generated Rust compiled & passed `729/729` tests) |

### Verified 16 GiB Context Capacity (`MiniCPM5-15B-A2.5B` `Q4_K_M` + `DSpark`, `v0.5.18`)

Measured on **12-core Snapdragon X Elite (`X1E80100`)** with the signed `v0.5.18` binary in fresh page-cache-evicted `MemorySwapMax=0` cgroups (strict mode, Hexagon device prefill, **248 uncached input tokens → 19–25 output tokens**, verifying configured context capacity with zero OOM and zero swap):

| Configured Context (`--ctx-size`) | KV Type | Cgroup Cap (`MemorySwapMax=0`) | Peak `VmHWM` / `VmRSS` | Cgroup Peak | Memory-Limit Events |
|---:|---|---:|---:|---:|---:|
| **`65,536` (`64K`)** | `F16` *(default lossless)* | `13 GiB` | **`10.99 GiB`** (`11,524,632 KiB`) | `11.87 GiB` | `0` *(~4.1–5.0 GiB free on 16 GiB)* |
| **`131,072` (`128K`)** | `OXE_KV_TYPE=kv8` | `13 GiB` | **`11.64 GiB`** (`12,204,592 KiB`) | `12.51 GiB` | `0` *(~3.5–4.4 GiB free on 16 GiB)* |
| **`262,144` (`256K`)** | `OXE_KV_TYPE=kv8` | `14 GiB` | **`13.26 GiB`** (`13,903,248 KiB`) | `14.00 GiB` | `79` *(fits w/ 0 OOM, 0 swap; tight desktop)* |

This repository is the engine, split out of [oxstack/ox-llm](https://github.com/oxstack/ox-llm)
at tag `final-monorepo`. History before the split is in oxstack/ox-llm and, earlier,
oxstack/snapdragon-engine.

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
