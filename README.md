# oxe · Multi-Silicon Local AI Engine

Run a local coding assistant on Snapdragon X Linux, Apple M4 Pro with macOS or Apple M2 with Omarchy Linux. On [X Elite](docs/lab-notes/V080-BENCH-X-ELITE.md), MiniCPM5 decoded a repeated 192-token edit at **194.92 tok/s** with all 983 input tokens cached. Use the base model ID for strict, lossless decoding.

[Install](#quick-start) · [Compare four chips](#multi-silicon-benchmarks) · [Generate images](#local-images-and-deep-hibernation) · [Serve models](docs/SERVE.md) · [MCP setup](docs/AI_SETUP.md)

## What’s new in v0.8.0

- **[Local coding](docs/SERVE.md#use-claude-code-or-codex-locally)** · Start `oxe serve`, then run `oxe use claude` or `oxe use codex`. The launcher selects a strict local model for that client process only. For persistent settings, [connect coding agents](docs/SERVE.md#connect-coding-agents) with `oxe setup` or Arcade.
- **[OXE Arcade](apps/oxe-arcade/README.md)** ships in v0.8.0 as a native GPUI desktop app for Linux and Apple Silicon macOS. Choose **Use in Claude Code** or **Use in Codex** with one click, try **Playground** (Chat · Talk · Create), or pair computers in **Home Fleet** without a terminal. You can run the engine in the background at login.
  - **Linux** supports Wayland, including Omarchy. Arcade uses `oxe update` to update the engine.
  - **Apple Silicon macOS** · Open the signed, notarized and stapled `.dmg` and drag Arcade to Applications. In Settings, click **Install 'oxe' in Terminal** to add `oxe` to your PATH. Arcade checks for updates automatically. Choose **Install & Restart** to verify and install the update.
- **[Home Fleet](docs/CLUSTER.md)** connects machines over `oxe://` with automatic Helsinki relay enrollment. iroh 1.7.0 prefers hybrid post-quantum `X25519MLKEM768`. Experimental **Shared Prefill** streams KV data back while the worker processes the prompt. [Streaming versus batch handoff](docs/lab-notes/V080-MESH-STREAMING-KV-HANDOFF.md) reduced exposed fetch wait by 92.9%–98.4% at 2K–8K on emulated links on one X Elite. Total time sometimes rose.
- **Qwen4-35B-A3B** drafts with its own `blk.40` native MTP head and widened SAM. The default uses one checkpoint (two GGUF shards) and skips the 3.5 GB DFlash2 download. In earlier controlled sweeps, native drafting beat DFlash2 on [four of five X Elite decode medians](docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-SWEEP-X-ELITE.md). On M4 Pro, [warm prefill reached **609.2 tok/s**](docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-SWEEP-M4-PRO.md) on 5,548 fresh tokens through the 40-layer Metal chain, up 52.3% over the earlier native build.
- **Release archives** pair Zero-SDK Open-LLVM Hexagon v73 on `linux-aarch64` with [Apple Developer ID signing and notarization](https://github.com/oxstack/oxe/issues/198) on `darwin-aarch64`. Both use Sigstore attestations for SLSA build provenance.
- **Sampling and model support** include unified lossless rejection sampling at T > 0, Qwen3.8-Flash-Next readiness with `blk.48` MTP, opt-in MLX-4bit on Metal (`OXE_METAL=on`), a [persistent M4 Core ML W8 cache](docs/lab-notes/V080-M4-ANE-PERSISTENT-IMAGE-FFN.md) for experimental image projections and experimental [M2 Linux H14 ANE drafting and Honeykrisp Vulkan](docs/lab-notes/V080-M2-ANE-AND-VULKAN-FUSION.md).

## Quick start

The installer selects the [latest stable release](https://github.com/oxstack/oxe/releases). Install GitHub CLI (`gh` with `attestation verify`) first. The installer checks the archive with `sha256sum` or `shasum -a 256` and verifies its build provenance before extraction. Use v0.8.0 or later for the commands below.

**One-command install (engine + recommended model)**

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
- For MiniCPM5 and Nanbeige, place a matching draft beside your GGUF for automatic speculation. Check available aliases with `curl -fsS http://127.0.0.1:8090/v1/models`.

Starting with v0.7.1, run `oxe update --check` to check for releases or `oxe update` to install one. Service installs schedule [idle updates](docs/SERVE.md#updates) every six hours. Both manual and scheduled updates require `gh attestation verify` and the release provenance bundle before extraction. Pass `--no-auto-update` to skip scheduling or `--no-service` to skip both services.

### Pull and chat in v0.8.0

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
| Manual image | — | [FLUX.2-klein 4B Q8_0](https://huggingface.co/unsloth/FLUX.2-klein-4B-GGUF/resolve/main/flux-2-klein-4b-Q8_0.gguf) | [Qwen3 encoder](https://huggingface.co/unsloth/Qwen3-4B-GGUF/resolve/main/Qwen3-4B-Q8_0.gguf) · [VAE](https://huggingface.co/unsloth/FLUX.2-VAE/resolve/main/split_files/vae/flux2-vae.safetensors) |
| Manual image | — | [Ideogram-4.6-dev snapshot](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) | [Prepare weights](docs/IMAGES.md) |
| Manual speech | — | [Fish Speech S2-Pro snapshot](https://huggingface.co/fishaudio/s2-pro/tree/1de9996b6be38b745688de084d87a5633f714e4e) | [Audio setup](docs/SERVE.md#audio-preview-in-v071) |

<details>
<summary>Manual downloads with the optional Hugging Face CLI</summary>

Run the block for your model. For MiniCPM5 and Nanbeige, keep the chat drafter beside the target so `oxe models add` auto-pairs it without draft flags. Pass shard 1 for Qwen4. Run `oxe doctor` (v0.7.1) to check that the configured drafter file exists and is nonempty.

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
| Apple Silicon · macOS | Resident Metal prefill by default for eligible MiniCPM5, Nanbeige and Qwen4 prompts | [Wave 5A](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) · [v0.7.0 CPU with eligible SME2](docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.md) |
| Apple Silicon · Linux | ARM64 assembly with performance cores for decode | [Pure-Rust direct SPIR-V 1.6 JIT](docs/lab-notes/MOONSHOT-SPIRV-JIT-V2.md) runs separately from strict inference |

Use the OpenAI-compatible `/v1/chat/completions`, `/v1/responses` (for modern Codex CLI `wire_api = "responses"`), `/v1/images/generations` and `/v1/images/edits` routes. [`oxe serve`](docs/SERVE.md#endpoints) adds experimental Fish speech at `/v1/audio/speech`, WebSocket sessions at `/v1/realtime` and fixture-only `/v1/audio/transcriptions`. Inspect the catalog and resident state at `/props` or `/_local/status`.

For multiple hosts, [`oxe cluster`](docs/CLUSTER.md) discovers macOS and Linux nodes, plans model placement, and routes OpenAI and Anthropic requests through one endpoint with session affinity and failover.

Both `oxe-server` and `oxe serve` accept [Anthropic Messages](docs/SERVE.md#anthropic-messages) directly. To try Claude Code on a keyless loopback listener, replace `lab` with a text model ID from `/v1/models`.

```sh
ANTHROPIC_BASE_URL=http://127.0.0.1:8090 ANTHROPIC_API_KEY=local-only claude --model lab
```

## Multi-silicon benchmarks

The v0.8.0 candidate used [ff74bc3](https://github.com/oxstack/oxe/commit/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087) before the version bump. M2 reported the previous package version. The other three builds used the release stamp.

**202/202 strict greedy SHA-256 parity checks passed** across the four chips. X Elite matched 43/43 and X Plus 48/48. M4 Pro matched 48 GGUF and nine MLX requests against plain decoding, plus three cold-start Metal token replays and three streamed MLX text replays. M2 matched 24 default and 24 loaded H14 cases against the corresponding plain controls. Linux benchmark scopes recorded **0 B peak swap** under `MemorySwapMax=0`. Other processes used swap.

Rates are medians of three runs in tok/s. Prefill covers the whole uncached edit prompt. Cold and warm decode measure sustained generation on the first edit and its fully cached repeat. Snapdragon used Hexagon v73 prefill. M4 Pro received token IDs directly. M2 used one CPU server per configuration for three passes. Peak GiB is maximum process RSS across the measured workload and excludes separate DSP allocations.

Qwen4-35B-A3B UD-Q4_K_S uses built-in MTP and SAM, MiniCPM5-15B-A2.5B Q4_K_M uses DSpark and Nanbeige4.3-3B Q6_K uses DFlash2 Q4_K_M. Prose and code inputs respectively used 44/53, 32/44 and 54/65 tokens. Output limits were 128 for prose and 160 for code, or 64 for both on M2. Sampled prose used 128 tokens on Snapdragon, 48 on M4 Pro and 64 on M2. It measures speed only.

Median loopback HTTP time beyond server prefill and decode was 1.44 ms on X Elite, 1.142–1.397 ms by model on X Plus and 0.99 ms on M4 Pro. These nonstreaming measurements include client work and exclude proxy overhead. M4 Pro also excludes tokenization. Idle CPU samples were zero on X Plus, M4 Pro and M2. On X Elite, Qwen4 used two CPU ticks in five seconds and the other models used zero.

Response hashes check the measured outputs. Separate **0-ULP** tests compared finite FP32 logits against unsharded references for the [scalar mesh decoder (109,440/109,440)](docs/lab-notes/V080-CREATIVE-SHARED-INFERENCE-MVP.md), [MLX shards (58,799,232 per configuration)](docs/lab-notes/V080-MESH-REAL-MODEL-SHARDING.md), [GGUF shards (418,043,904)](docs/lab-notes/V080-MESH-GGUF-SHARDING.md) and [streaming and batch KV handoff (103,403,520)](docs/lab-notes/V080-MESH-STREAMING-KV-HANDOFF.md).

### Snapdragon X Elite · Linux · 32 GiB

12 cores · Hexagon v73. Qwen4 kept all 256 experts per layer resident for chat. [Protocol](docs/lab-notes/V080-BENCH-X-ELITE.md) · [Raw timings and hashes](https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json)

| Model | Edit in → out | Prefill | Cold decode | Warm decode | Prose | Code | Prose T=0.6 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | 985 → 192 | 267.04 | 81.92 | 119.30 | 40.38 | 47.90 | 40.13 | 21.79 |
| MiniCPM5 | 983 → 192 | 644.84 | 60.55 | 194.92 | 54.75 | 65.25 | 49.01 | 11.17 |
| Nanbeige | 1,066 → 192 | 281.47 | 26.44 | 72.49 | 26.30 | 21.19 | 19.22 | 7.48 |

### Snapdragon X Plus · Linux · 32 GiB

8 cores · Hexagon v73. Qwen4 kept 223, 224 and 229 of 256 experts per layer resident. Other experts may require storage reads. [Protocol](docs/lab-notes/V080-BENCH-X-PLUS.md) · [Raw timings and hashes](https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json)

| Model | Edit in → out | Prefill | Cold decode | Warm decode | Prose | Code | Prose T=0.6 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | 985 → 192 | 153.27 | 36.48 | 66.50 | 30.44 | 28.49 | 26.31 | 19.86 |
| MiniCPM5 | 983 → 192 | 629.67 | 68.92 | 187.76 | 58.13 | 67.14 | 54.13 | 10.84 |
| Nanbeige | 1,066 → 192 | 337.81 | 44.50 | 83.00 | 28.54 | 24.21 | 23.97 | 7.21 |

Qwen4 processed 4,096 and 16,384 uncached tokens at **177.21** and **200.79 tok/s** respectively on X Plus, with 64 output tokens each.

### Apple M4 Pro · macOS · 48 GiB

**Wave 15A preview · Qwen4 on M4 Pro.** On [this development build](https://github.com/oxstack/oxe/commit/d1b652d53e2fc2e79bbcafafe6c49818bdb139e6), default Metal beat CPU steps on all seven three-run medians. A fully cached 985-token edit generated 192 tokens at **145.00 vs 141.38 tok/s**. Cold edit reached 116.65 vs 70.49, prose 67.58 vs 66.16, code 71.92 vs 65.50 and sampled prose 79.64 vs 63.22 tok/s. Uncached 4,096 and 16,384-token requests including 64 generated tokens took **7.67 vs 8.72 s** and **39.14 vs 41.01 s**. CPU won one warm-edit pair and had a faster median 16K decode tail. Metal peak RSS reached 19.02 GiB vs 20.90 GiB. Both measured 0.00% median idle CPU.

Both arms used strict Qwen4-35B-A3B-UD-Q4_K_S on macOS 27.3, 48 GiB, 16 GPU cores, 256/256 experts per layer, Q8 KV, context 18,432, ubatch 2,048, native MTP depth three and automatic Metal prefill. Set `OXE_METAL_QWEN_STEP=0` before startup for CPU steps. Pretokenized prose, code and sampled prose used 44 → 128, 53 → 160 and 44 → 48 tokens. All 36 greedy and six seeded responses (T=0.6, seed 42) matched their own backend’s plain output. Separately, llama.cpp Metal and oxe Metal agreed on 64/64 teacher-forced top choices with 0.001506 decode KL. [Method and trade-offs](https://github.com/oxstack/oxe/blob/fe318b3de75463612a5bb586d52ec93d8134a9b4/docs/lab-notes/V090-WAVE15A-METAL-7FOR7-SWEEP.md) · [Timings and hashes](https://github.com/oxstack/oxe/blob/fe318b3de75463612a5bb586d52ec93d8134a9b4/docs/lab-notes/V090-WAVE15A-METAL-7FOR7-SWEEP.json)

**Historical v0.8.0 measurements**

**Qwen4 warm prefill reached [609.2 tok/s](docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-SWEEP-M4-PRO.md)** on 5,548 uncached tokens through the 40-layer Metal chain. The [native MTP sweep](docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-SWEEP-M4-PRO.json) used three passes with 64 output tokens each. The median includes the entire prompt after server prewarm.

Automatic Metal · pretokenized GGUF requests. Peak RSS includes weight packing. [Protocol](docs/lab-notes/V080-BENCH-M4-PRO.md) · [Raw timings and hashes](https://github.com/oxstack/oxe/blob/11dfaf04cbbd576764fb7dd88dbfaa7c8d8a961c/docs/lab-notes/V080-BENCH-M4-PRO.json)

| Model | Edit in → out | Prefill | Cold decode | Warm decode | Prose | Code | Prose T=0.6 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | 985 → 192 | 441.45 | 139.27 | 156.65 | 65.48 | 66.96 | 70.57 | 19.56 |
| MiniCPM5 | 983 → 192 | 864.86 | 130.81 | 203.48 | 112.89 | 114.30 | 78.40 | 17.02 |
| Nanbeige | 1,066 → 192 | 367.21 | 48.56 | 84.26 | 37.32 | 35.67 | 47.28 | 6.98 |

In the separate release sweep, Qwen4 measured **346.8 tok/s** on the cold first request (4K, 4,096 tokens, including first-use work) and **390.2 tok/s** on the mixed-tail run (16K, 16,384 tokens, starting with 4,096 on Metal). Both prompts were uncached and generated 64 tokens each. With `OXE_METAL=on`, Qwen2.5-3B-Instruct-4bit MLX with SAM decoded a 278 → 128 copy task at **130.97 tok/s**. SAM slowed short prose and long-input decode versus plain MLX.

### Apple M2 · Linux · 16 GiB

Omarchy · CPU. MiniCPM5 incurred millions of major page faults. Evicted weights can return from disk even with swap disabled. [Protocol](docs/lab-notes/V080-BENCH-M2-LINUX.md) · [Raw timings and hashes](https://github.com/oxstack/oxe/blob/dab835d62b4a08766f93c87655c4843d9d03f3f4/docs/lab-notes/V080-BENCH-M2-LINUX.json)

| Model | Edit in → out | Prefill | Cold decode | Warm decode | Prose | Code | Prose T=0.6 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 983 → 64 | 32.46 | 4.53 | 17.52 | 4.47 | 7.74 | 5.53 | 8.24 |
| Nanbeige | 1,066 → 64 | 65.79 | 10.07 | 27.29 | 16.28 | 13.00 | 19.07 | 5.61 |

With H14 loaded, MiniCPM5 code decode reached **6.51 tok/s**. Nanbeige needed file-backed weights for H14 and reached **11.51 tok/s** versus **14.34** with file-backed CPU drafting. The release sweep did not benchmark Vulkan.

## Local images and deep hibernation

FLUX.2 Klein and Ideogram 4.6 default to `:fast`. Choose `:turbo` for speed or `:strict` for reference rendering. Accelerated modes can change pixels. The [X Elite image checks](docs/lab-notes/V080-BENCH-X-ELITE.md#image-sanity-checks) used one 512×512 request per mode at seed 7. The strict Ideogram request was cancelled. [Image setup](docs/IMAGES.md#register-and-serve)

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

On Darwin, v0.8.0 sets `OMP_NUM_THREADS` to the performance-core count (up to eight) when unset. It defaults to `KMP_BLOCKTIME=0` unless you set a block time or `OMP_WAIT_POLICY`.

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

For Nanbeige or MiniCPM5, keep a matching DFlash2 or DSpark draft beside the model for automatic discovery.
The server uses performance cores for decode and verification and all allowed
cores for prompt segments of at least 64 tokens. Use
`--oxe-cpus 4,5,6,7` on the tested M2 to pin a single team or add
`--oxe-prefill-cpus 0,1,2,3,4,5,6,7` for a separate prompt team. CPU attention
is the Apple Linux default because forced Vulkan attention changed greedy output.

> **Recommended drafting setup:**
> - **`Qwen4-35B-A3B` (`UD-Q4_K_S`)**: use built-in `blk.40` MTP + widened SAM. To reuse an existing DFlash2 file, pass `--draft-model /path/to/Qwen4-35B-A3B-DFlash2-BF16.gguf`.
> - **`MiniCPM5-15B-A2.5B` (`Q4_K_M`)**: pair with `MiniCPM5-15B-A2.5B-DSpark.gguf` (`Tree-DSpark + SAM-15 + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 4096` *(Adreno Vulkan `vk_attn` auto-enabled by default!)*.
> - **`Nanbeige4.3-3B` (`Q6_K`)**: pair with `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` (native `DFlash2 + SAM + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 4096` *(Adreno `vk_attn` Wave 3 `Q8 GQA=6` + Hybrid GPU/CPU KV-head split auto-enabled!)*.
>
> *(Optional reversible Linux perf tuner for full Adreno + Oryon clocks: `sudo tools/snapdragon-perf-tune.sh --apply`, or persistent non-root FastRPC permissions via `sudo tools/setup-hexagon-npu.sh --install-udev`. See [step-by-step NPU setup](#replicating-qwen4-35b-a3b--memlat--hexagon-npu-prefill-on-snapdragon-x) below.)*

### Snapdragon X Hardware Sizing (16 GiB vs 32 GiB Shared RAM)

| Machine RAM | Recommended setup | Memory planning |
|---|---|---|
| 32 GiB | Qwen4 UD-Q4_K_S with built-in MTP and widened SAM | Check expert residency after prewarm. The X Plus runs kept fewer experts in memory than X Elite. |
| 16 GiB | MiniCPM5 Q4_K_M with DSpark or Nanbeige Q6_K with DFlash2 | Choose Nanbeige for more desktop headroom. See the historical capacity tests below for SSD-streamed Qwen4. |

### 1M-token context with 868.7 MiB of resident cache

[Capacity and memory evidence from v0.5.18](https://github.com/oxstack/oxe/blob/b019b8c8db4b0bbfcad5f2d2afaafa4f710d8d26/README.md#L88-L96). The bit-exact test covers paged attention against its in-memory reference. The llama.cpp totals are estimates.

With `OXE_QWEN4_NVME_KV=auto`, `oxe` keeps Qwen4-35B-A3B's tiny Indexer-K (`610.4 MiB`) + a bounded `256 MiB` Clock hot cache in RAM while streaming cold 4 KiB-aligned K/V pages from NVMe via `io_uring READ_FIXED` (`0.89–0.94 ms` steady gather, **bit-exact `memcmp == 0`**):

| Engine / KV Configuration (`Qwen4-35B-A3B` `UD-Q4_K_S`, `1M` configured ctx) | KV Cache RAM | Total RAM Needed (Model + KV + Runtime) | Fits in 16 / 32 GiB RAM (`MemorySwapMax=0`)? |
|---|---:|---:|---|
| **Standard `llama.cpp` default (`FP16` KV)** | **~19.7 GiB** (`19.07 GiB` K/V + `0.60 GiB` Indexer-K) | **~41–43 GiB** | **No** (exceeds both 16 GiB and 32 GiB) |
| **`llama.cpp` quantized KV (`-ctk q8_0 -ctv q4_0`)** | **8.34 GiB** (`7.75 GiB` K/V + `0.60 GiB` Indexer-K) | **~30–31 GiB** | No on 16 GiB; barely / OOMs with desktop on 32 GiB |
| **`oxe` 32 GiB Resident + NVMe-Paged QSA (bit-exact)** | **`868.7 MiB` (`0.85 GiB`)** | **~22–23 GiB** *(256/256 experts in RAM)* | **Yes on 32 GiB** — ~9 GiB free headroom, zero swap |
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
