# oxe · Multi-Silicon Local AI Engine

Run a coding assistant on Snapdragon X Linux or Apple Silicon with macOS or Linux. The base LLM uses **strict, 0-ULP lossless decoding**. [X Elite measurements](docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md) put a repeated MiniCPM5 edit at **921 ms** for 192 output tokens with 983 cached. On [M4 Pro](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md), oxe beat llama.cpp Metal on **16/16** median HTTP times.

[Install](#quick-start) · [Compare four chips](#multi-silicon-benchmarks) · [Generate images](#local-images-and-deep-hibernation) · [Serve models](docs/SERVE.md)

## Quick start

The installer selects the [latest stable release](https://github.com/oxstack/oxe/releases). Install GitHub CLI (`gh` with `attestation verify`) first. The installer checks the archive with `sha256sum` or `shasum -a 256` and verifies its build provenance before extraction. Use v0.7.2 or later for the commands below.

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

### Pull and chat in v0.7.2

Use `oxe pull auto` to register a model and its drafter, then `oxe run auto` to chat. Run `oxe start --check` to probe hardware and time a short reply. The `oxe serve` router handles concurrent requests and supports native Anthropic `/v1/messages` alongside OpenAI routes. Universal GGUF expands architecture support. Compatible Hugging Face safetensors and MLX-4bit checkpoints can also load from local directories.

On a fresh install, `oxe run auto` picks a model for your RAM, downloads its companion drafter and opens a strict chat. Keep `oxe-server` beside `oxe` for local inference.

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
| Apple Silicon · macOS | Resident Metal prefill by default for eligible MiniCPM5, Nanbeige and Qwen4 prompts | [Wave 5A](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) · [v0.7.0 CPU with eligible SME2](docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.md) |
| Apple Silicon · Linux | ARM64 assembly with performance cores for decode | [Pure-Rust direct SPIR-V 1.6 JIT](docs/lab-notes/MOONSHOT-SPIRV-JIT-V2.md) runs separately from strict inference |

Use the OpenAI-compatible `/v1/chat/completions`, `/v1/responses` (for modern Codex CLI `wire_api = "responses"`), `/v1/images/generations` and `/v1/images/edits` routes. [`oxe serve`](docs/SERVE.md#endpoints) adds experimental Fish speech at `/v1/audio/speech`, WebSocket sessions at `/v1/realtime` and fixture-only `/v1/audio/transcriptions`. Inspect the catalog and resident state at `/props` or `/_local/status`.

For multiple hosts, [`oxe cluster`](docs/CLUSTER.md) discovers macOS and Linux nodes, plans model placement, and routes OpenAI and Anthropic requests through one endpoint with session affinity and failover.

Both `oxe-server` and `oxe serve` accept [Anthropic Messages](docs/SERVE.md#anthropic-messages) directly. To try Claude Code on a keyless loopback listener, replace `lab` with a text model ID from `/v1/models`.

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8090 ANTHROPIC_API_KEY=local-only claude --model lab
```

## Multi-silicon benchmarks

The v0.7.2 release candidate used [8f3a8b6](https://github.com/oxstack/oxe/commit/8f3a8b62027a07cf38b3f7e1625b935b73117cbd) with a separate DSP fix for X Elite Nanbeige. Base LLM IDs select strict, 0-ULP lossless verification. Greedy checks compare visible responses with plain oxe on the same backend. They do not measure logit ULP distances or test sampling.

Each oxe rate and HTTP time is the independent median of three fresh speculative servers at temperature zero with 16,384 tokens of context. Prefill covers the entire uncached prompt. Decode covers generated tokens. Cold edits reuse nothing. Warm edits repeat the same prompt with full oxe cache reuse. Wall time covers the nonstreaming loopback request through the response.

MiniCPM5-15B-A2.5B Q4_K_M uses DSpark, Qwen4-35B-A3B UD-Q4_K_S uses a DFlash2 BF16 file and Nanbeige4.3-3B Q6_K uses DFlash2 Q4_K_M.

### Snapdragon X Elite · Linux · 32 GiB

12 cores · Hexagon v73. MiniCPM5 and Qwen4 each matched 18/18. Nanbeige matched 18/18 after the Q6_K fix. [Original runs](docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md) used automatic NPU prefill. The Hexagon v73 Q6_K synchronization fix restored parity. The [post-fix Nanbeige runs](https://github.com/oxstack/oxe/blob/de59cf23bd07c0db64885d45f31297f968105865/docs/lab-notes/V072-NANBEIGE-YOGA-PARITY.md) also passed 10/10 stress cases and 10,240/10,240 hardware replays. Only the three full post-fix passes contribute Nanbeige medians. The original suite recorded 1.33 ms median HTTP time beyond prompt and decode.

| Model | Summary in → out | Prefill tok/s | Edit in → out | Cold decode tok/s | Warm decode tok/s | Warm HTTP ms |
|---|---:|---:|---:|---:|---:|---:|
| [MiniCPM5](docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md) | 2,129 → 64 | 426.2 | 983 → 192 | 67.66 | 208.80 | 921 |
| [Qwen4](docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md) | 5,548 → 64 | 302.9 | 985 → 192 | 105.72 | 133.60 | 1,441 |
| [Nanbeige](https://github.com/oxstack/oxe/blob/de59cf23bd07c0db64885d45f31297f968105865/docs/lab-notes/V072-NANBEIGE-YOGA-PARITY.md) | 2,414 → 64 | 339.7 | 1,066 → 192 | 39.40 | 90.61 | 2,120 |

### Snapdragon X Plus · Linux · 32 GiB

8 cores · Hexagon v73. All 45 responses matched. Qwen4 kept 223–226 of 256 experts per layer resident in speculative runs. [Single-slot runs](docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md) used the installed v0.7.1 DSP and automatic W8 dense prefill. Both Snapdragon benchmark scopes recorded 0 B swap.

| Model | Summary in → out | Prefill tok/s | Edit in → out | Cold decode tok/s | Warm decode tok/s | Warm HTTP ms |
|---|---:|---:|---:|---:|---:|---:|
| [MiniCPM5](docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md) | 2,129 → 64 | 501.8 | 983 → 192 | 65.8 | 170.4 | 1,128 |
| [Qwen4](docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md) | 5,548 → 64 | 199.7 | 985 → 192 | 37.0 | 100.4 | 1,923 |
| [Nanbeige](docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md) | 2,414 → 64 | 346.5 | 1,066 → 192 | 43.2 | 80.8 | 2,378 |

### Apple M4 Pro · macOS · 48 GiB

Automatic Metal · 48/48 matches. Against fresh llama.cpp Metal runs, oxe won 16/16 HTTP wall times, 14/16 decode rates and 7/13 prefills. [Three-pass medians](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) compare oxe with llama.cpp Metal `a4b2f3b` on macOS 27.2.1. Defender used CPU during all 48 strict requests. Its effect is unknown. Median HTTP time beyond server prefill and decode was 7.925 ms, including other request work. Peak process RSS was 20.94 GiB and sampled idle CPU was 0%.

Each pair shows **oxe / llama.cpp Metal**. Warm cache reuse differs across engines.

| Request | Tokens in / out | Prefill tok/s | Decode tok/s | HTTP ms |
| --- | ---: | ---: | ---: | ---: |
| [MiniCPM5 summary 2k](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 2129 / 64 | 990.7 / 899.4 | 98.2 / 89.4 | 2805 / 3079 |
| [MiniCPM5 prose](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 32 / 128 | 235.3 / 303.6 | 119.3 / 96.8 | 1220 / 1418 |
| [MiniCPM5 code](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 44 / 160 | 258.9 / 344.9 | 121.1 / 97.8 | 1499 / 1754 |
| [MiniCPM5 edit cold](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 983 / 192 | 914.9 / 922.9 | 131.4 / 93.0 | 2564 / 3119 |
| [MiniCPM5 edit warm](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 983 / 192 | — | 219.0 / 93.4 | 882 / 2073 |
| [MiniCPM5 summary 4k](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 3942 / 64 | 979.2 / 834.1 | 80.3 / 82.5 | 4826 / 5499 |
| [Qwen4 summary 6k](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 5548 / 64 | 615.8 / 564.9 | 57.4 / 42.0 | 10138 / 11332 |
| [Qwen4 prose](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 44 / 128 | 144.0 / 131.4 | 56.4 / 42.8 | 2581 / 3305 |
| [Qwen4 code](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 53 / 160 | 177.2 / 165.3 | 63.5 / 43.3 | 2815 / 3994 |
| [Qwen4 edit cold](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 985 / 192 | 547.3 / 573.9 | 131.5 / 42.8 | 3341 / 6181 |
| [Qwen4 edit warm](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 985 / 192 | — | 167.7 / 42.5 | 1154 / 4558 |
| [Nanbeige summary 2k](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 2414 / 64 | 375.3 / 350.4 | 30.4 / 33.3 | 8533 / 8783 |
| [Nanbeige prose](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 54 / 128 | 183.0 / 292.9 | 40.0 / 36.2 | 3512 / 3689 |
| [Nanbeige code](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 65 / 160 | 204.3 / 248.2 | 38.6 / 36.3 | 4492 / 4648 |
| [Nanbeige edit cold](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 1066 / 192 | 375.4 / 362.0 | 53.7 / 34.9 | 6437 / 8413 |
| [Nanbeige edit warm](docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) | 1066 / 192 | — | 85.5 / 34.9 | 2256 / 5513 |

### Apple M2 · Linux · 16 GiB

CPU · 30/30 matches. MiniCPM5 ran under memory pressure with 0 B of benchmark swap. The llama.cpp CPU results show one fresh pass. [Fresh comparisons](docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md) used llama.cpp 1.1.1-dev with an unknown commit. MiniCPM5 incurred 3.94–5.42 million major faults per completed pass. Two incomplete attempts were excluded. Nanbeige is the better fit here.

Each pair shows **oxe / llama.cpp CPU**. The CPU baseline ran once and reevaluated one token on warm edits.

| Model | Summary in → out | Prefill tok/s | Edit in → out | Cold decode tok/s | Warm decode tok/s | Warm HTTP ms |
|---|---:|---:|---:|---:|---:|---:|
| [MiniCPM5](docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md) | 2,129 → 64 | 21.97 / 27.71 | 983 → 192 | 5.39 / 9.19 | 6.90 / 8.71 | 27,815 / 22,589 |
| [Nanbeige](docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md) | 2,414 → 64 | 52.58 / 29.60 | 1,066 → 192 | 19.285 / 5.05 | 32.12 / 5.06 | 5,980 / 37,933 |

A [separate llama.cpp Vulkan probe](docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md#vulkan-probe) on Borealis (derived from Honeykrisp) offloaded all 45 Nanbeige layers. Prose (54 in → 128 out) reached 63.46 prefill and 9.48 decode tok/s versus 38.61 and 12.52 for oxe CPU. Vulkan was outside the parity checks.

## Local images and deep hibernation

Both `flux2-klein` and `ideogram-46` default to **`:fast`**. [Image setup](docs/IMAGES.md#register-and-serve)

| 512×512 · seed 7 | `:fast` (default) | `:turbo` | `:strict` |
|---|---:|---:|---:|
| [Ideogram 4.6 · X Elite](docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md#ideogram-46) | 69.28 s | 48.56 s | Unmeasured |
| [FLUX.2 Klein · X Plus](docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md#flux2-klein-at-512--512) | 26.29 s | 22.09 s | Unmeasured |

Each cell represents one run. Ideogram used W4A8 with a warm packed cache and timed the job before export (8 then 6 steps). FLUX timed four steps over HTTP, fast first and turbo second on one server. The FLUX PNG hashes matched for this seed. Accelerated modes can change pixels. `:strict` selects the FP32 reference.

### Historical handoff measurements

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

On Darwin, v0.7.2 sets `OMP_NUM_THREADS` to the performance-core count (up to eight) when unset. It defaults to `KMP_BLOCKTIME=0` unless you set a block time or `OMP_WAIT_POLICY`.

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

### Apple Silicon on macOS

The prebuilt macOS release installed by `install.sh` already includes `--features flash`
for Qwen4 with Metal and DFlash2. For a source build, use Apple clang from the Xcode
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

   `oxe models add` automatically wires `--oxe-npu-prefill auto`, `--ubatch-size 2048`, and any
   companion lossless drafter (`--draft-model`), and `oxe serve` automatically injects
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
