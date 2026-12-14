# oxe

High-throughput CPU + Hexagon NPU inference for large mixture-of-experts GGUF models on
Snapdragon X laptops and mini-PCs under Linux (aarch64), including native `Qwen4-35B-A3B` and
Flash SSD-streamed MoE execution. [Apple Silicon Linux](#apple-silicon-linux-preview)
also supports CPU inference on the tested M2.

For native CPU inference on macOS 15 or later, see [macOS arm64](#macos-arm64).

For experimental local generation and editing on the same listener, see [Images](docs/IMAGES.md).

## Quick start on Snapdragon X

On **Linux aarch64** with Snapdragon X Plus or X Elite and 16 or 32 GiB RAM, install the latest stable release in one line without sudo:

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh
```

The installer verifies `SHA256SUMS` and, when `gh` is installed, the GitHub Sigstore release attestation. It links `oxe` and `oxe-server` into `~/.local/bin` and enables a loopback-only user service on port 8090 with swap disabled (`MemorySwapMax=0`).
Supply your own GGUF at `~/.local/share/oxe/model.gguf` and run `systemctl --user start oxe.service` if the file was missing at install time, or pass an existing model immediately by ending the pipeline with `sh -s -- --model "/path/to/model.gguf"`.
Place a compatible DFlash2 or DSpark companion beside it for automatic **100% strictly lossless** speculative decoding, and run `curl -fsS http://127.0.0.1:8090/v1/models` to see `<model>` (strict default), `<model>:fast`, and `<model>:turbo` served side by side from one resident model (zero reload, zero extra RAM).
From a checkout, use `sh install.sh --check` for hardware checks, `--dry-run` for the unit preview, `--prefix DIR` for a custom install root, or `--no-service` for binaries only.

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

Use a native arm64 Rust toolchain and the command line developer tools. The CPU
build needs DotProd, I8MM and BF16. Run the hardware probe before building.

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
is the Apple default because forced Vulkan attention changed greedy output.

## Snapdragon X `v0.6.0` Performance — `llama.cpp` vs `oxe` Strict (Lossless) vs `:fast` vs `:turbo`

Apples-to-apples clean-boot benchmark on the **exact same GGUF files, exact same prompts (`git show v0.5.18:crates/server/src/workspace_sam.rs`), and exact same zero-swap cgroup** (`MemorySwapMax=0`, `--ctx-size 16384`, `--ubatch-size 2048` / `4096`, `temperature=0`, `enable_thinking=false`) across **12-core Snapdragon X Elite (`X1E80100`, 32 GiB RAM, Hexagon v73 HMX Wave 20, `cma=2G`)** and **8-core Snapdragon X Plus (`X1P42100`, 32 GiB RAM, Hexagon v73 HMX Wave 20, `cma=2G`)** under Linux `aarch64` with SCMI MEMLAT active:
- **Baseline (`llama.cpp`)**: upstream `ggml-org/llama.cpp` (`a4b2f3b`, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` → `-mcpu=oryon-1+dotprod+i8mm`, `-t 8 -tb 8 -c 16384 -ub 2048 --jinja`).
- **`oxe v0.6.0` Strict *(Default — 100% Lossless)***: **ARM64 Bare-Metal Assembly Waves 1–11** + **Wave 20 Hexagon v73 HMX DSP** (`+93.8%` W8A8 dense prefill) + **2 GiB CMA full 256/256 Qwen4 expert residency & 331 W8 NPU device linears** + **Fast Qwen4 Snapshot Reuse (`2.83–3.02 ms` warm checkpoint, zero major faults)** + **Horizon 2.0 Adaptive Tree Fusion** + **Multi-Slot Batched Speculative Decoding (`B=1..8`, `111.0 tok/s` aggregate on X Elite 12c / `101.2 tok/s` on X Plus 8c)** + **Configured `256K` `Q8_0/Q4_0` KV** — verified across **106/106 (`100.0%`) exact greedy SHA-256 matches** (`53/53` X Elite 12c + `53/53` X Plus 8c: `20/20` single-slot + `30/30` concurrent batched slots + `3/3` W8A8 each).
- **`oxe v0.6.0` `:fast` & `:turbo` *(Opt-in Side-by-Side, 0 ms switch / 0 B extra RAM)***: served simultaneously on the **same loaded `oxe-server` process** (`<model>`, `<model>:fast`, `<model>:turbo`, lossless strict prefill + `fast_taint_pos` KV isolation), pushing **Qwen4-35B-A3B** warm code edit to **`145.8 tok/s` (`8.78×` `llama.cpp`)**, cold code edit to **`130.8 tok/s` (`7.88×` `llama.cpp`)**, and fresh Rust to **`64.1 tok/s` (`2.85×` `llama.cpp`)**; **MiniCPM5-15B** cold code edit to **`140.0 tok/s` (`4.81×` `llama.cpp`)** and fresh Rust to **`95.1 tok/s` (`1.99×` `llama.cpp`)**; and **Nanbeige4.3-3B** warm code edit to **`97.2 tok/s` (`9.53×` `llama.cpp`)**.
- **Verified Overhead, Memory & Zero-Swap Gate (`v0.6.0`, `MemorySwapMax=0`)**:
  - **Added `oxe` HTTP/OpenAI overhead** (`wall − (prompt_ms + decode_ms)`): **`1.084 ms`** median across 80 serial requests on Snapdragon X Elite 12c (**`1.148 ms`** on Snapdragon X Plus 8c).
  - **Peak `VmHWM` (`MemorySwapMax=0`, `0 KiB` swap across all 33 benchmark server processes)**: **`7.26–7.35 GiB`** (`Nanbeige4.3-3B`), **`11.97–12.22 GiB`** (`MiniCPM5-15B` 16K) / **`12.74–13.19 GiB`** (`MiniCPM5-15B` configured **`256K`** `Q8_0/Q4_0` KV), **`21.49–22.05 GiB`** (`Qwen4-35B-A3B` 256/256 full-resident; **`868.7 MiB` KV RAM at `1M` ctx** verified in `v0.5.18`).
  - **Idle CPU & CMA recovery**: **`0.000%`** idle CPU over 10 seconds on unloaded `oxe.service`, loaded `MiniCPM5`, and loaded `Nanbeige` (`0.2%–0.3%` on loaded `Qwen4`); `CmaFree` recovered 100% cleanly after exit (`2,026,556 → 2,026,560 KiB` on X Elite 12c; `1,961,328 → 1,961,344 KiB` on X Plus 8c).
  - **Full clean-boot `v0.6.0` dual-silicon lab evidence**: [V060-X-ELITE-SHOWCASE.md](docs/lab-notes/V060-X-ELITE-SHOWCASE.md) (`53/53` parity) · [V060-X-PLUS-SHOWCASE.md](docs/lab-notes/V060-X-PLUS-SHOWCASE.md) (`53/53` parity) · [X-PLUS-WAVE20-DSP-PINGPONG.md](docs/lab-notes/X-PLUS-WAVE20-DSP-PINGPONG.md) (0-ULP Wave 20 DSP audit).

| Model & Quant | Workload | **`llama.cpp`** *(upstream `a4b2f3b`)* | **`oxe v0.6.0` Strict** *(100% lossless default)* | **`oxe v0.6.0 :fast`** *(zero-reload near-lossless)* | **`oxe v0.6.0 :turbo`** *(zero-reload max speed)* | Speedup vs `llama.cpp` *(Strict / Peak)* |
|---|---|---:|---:|---:|---:|---:|
| **`MiniCPM5-15B-A2.5B`**<br>`Q4_K_M` + `DSpark`<br>*(15B MoE, 2.5B active; fits in **16 GiB** RAM; `100%` exact SHA)* | **2.1K / 4.1K Prefill** *(Strict W8 NPU)* | **122.7 tok/s** | **X Elite 12c: `692.4`** (`722.8` plain) / **`664.0`** 4.1K (`725.1` plain) · **X Plus 8c: `562.8`** (`684.5` plain) / **`506.4`** 4.1K | **697.9 / 703.9 tok/s** *(strict prefill)* | **719.5 / 709.0 tok/s** *(strict prefill)* | **5.64×** *(Peak **5.89×**)* |
| | **Prose Decode** | **47.6 tok/s** | **X Plus 8c: `67.7`** · **X Elite 12c: `61.5`** *(exact)* | **78.7 tok/s** *(X Plus **74.7**)* | **75.7 tok/s** *(X Plus)* | **1.42× / 1.65×** |
| | **Code Decode** *(fresh Rust)* | **47.8 tok/s** | **X Plus 8c: `67.4`** · **X Elite 12c: `61.4`** *(exact)* | **85.7 tok/s** *(X Plus **83.2**)* | **95.1 tok/s** *(X Plus · Elite **91.6**)* | **1.41× / 1.99×** |
| | **Code-Edit Decode** *(cold / warm)* | **29.1 tok/s** | **X Elite 12c: `80.5 / 204.7 tok/s`** · **X Plus 8c: `67.7 / 176.9 tok/s`** *(100% lossless!)* | **140.0 / 197.0 tok/s** *(X Plus **115.5 / 174.2**)* | **82.1 / 173.6 tok/s** | **7.03× strictly lossless!** |
| | **8-Slot Batched Spec Decode** *(`B=8`, short / shared COW)* | — | **X Elite 12c: `111.0 / 68.2 tok/s`** · **X Plus 8c: `101.2 / 61.6 tok/s`** *(`30/30` exact SHA on both!)* | — | — | **1.99×–2.80×** *(vs `B=1`)* |
| | **Configured 256K Context** *(`Q8_0 K / Q4_0 V`, 2.1K prompt)* | — | **X Elite 12c: `13.19 GiB` VmHWM**, `552.4` prefill / `40.4` decode · **X Plus 8c: `12.74 GiB` VmHWM**, `432.9` prefill / `50.8` decode | — | — | **`0 KiB` swap** *(2.1K populated)* |
| **`Qwen4-35B-A3B`**<br>`UD-Q4_K_S` + `DFlash2`<br>*(35B MoE, 3B active; 256/256 resident + 331 NPU linears with `cma=2G`; up to **1M ctx** in `868.7 MiB` KV RAM)* | **5.5K Prefill** *(Strict NPU)* | **55.8 tok/s** *(99.5 s prefill)* | **X Elite 12c: `266.8`** · **X Plus 8c: `200.6`** | **338.0 tok/s** *(X Plus **312.6**, strict prefill)* | **354.3 tok/s** *(strict prefill, 15.7 s prefill!)* | **4.78×** *(`:turbo` **6.35×**)* |
| | **5.5K Context Decode** *(turn 1 / turn 2)* | **— / 17.7 tok/s** | **X Elite 12c: `44.1 / 32.5 tok/s`** · **X Plus 8c: `36.8 / 18.1 tok/s`** *(exact)* | **59.6 / 48.7 tok/s** *(X Plus **63.0 / 33.3**)* | **36.4 / 42.9 tok/s** | **1.84× / 2.75×** *(turn 2)* |
| | **Prose Decode** | **20.1 tok/s** | **X Elite 12c: `40.8 tok/s`** · **X Plus 8c: `23.4 tok/s`** *(exact)* | **45.4 tok/s** *(X Plus **44.8**)* | **44.7 tok/s** | **2.03× / 2.26×** |
| | **Code Decode** *(fresh Rust)* | **22.5 tok/s** | **X Elite 12c: `44.3 tok/s`** · **X Plus 8c: `34.9 tok/s`** *(exact)* | **54.5 tok/s** *(X Plus **56.8**)* | **64.1 tok/s** *(X Plus **45.2**)* | **1.97× / 2.85×** |
| | **Code-Edit Decode** *(cold / warm)* | **16.6 tok/s** | **X Elite 12c: `105.3 / 137.3 tok/s`** · **X Plus 8c: `92.4 / 122.1 tok/s`** *(100% lossless!)* | **130.8 / 138.3 tok/s** *(X Plus **108.3 / 125.0**)* | **123.3 / 145.8 tok/s** *(X Plus **111.5 / 130.7**)* | **8.27× / 8.78×** |
| **`Nanbeige4.3-3B`**<br>`Q6_K` + `DFlash2`<br>*(3B looped 44L dense; fits in **16 GiB** RAM; `100%` exact SHA)* | **2.4K Prefill** *(W8 / Wave 20 W8A8)* | **71.1 tok/s** | **X Elite 12c: `413.6`** W8 / **`361.5`** W8A8 · **X Plus 8c: `354.5`** W8 / **`338.5`** W8A8 | **440.9 tok/s** *(strict prefill)* | **441.6 tok/s** *(strict prefill)* | **5.82×** *(`:turbo` **6.21×**)* |
| | **Prose Decode** | **14.9 tok/s** | **X Elite 12c: `29.1 tok/s`** · **X Plus 8c: `28.1 tok/s`** *(exact)* | **17.6 tok/s** | **20.5 tok/s** | **1.95×** |
| | **Code Decode** *(fresh Rust)* | **14.8 tok/s** | **X Elite 12c: `26.1 tok/s`** · **X Plus 8c: `24.6 tok/s`** *(exact)* | **18.2 tok/s** | **20.5 tok/s** | **1.76×** |
| | **Code-Edit Decode** *(cold / warm)* | **10.2 tok/s** | **X Elite 12c: `50.7 / 94.2 tok/s`** · **X Plus 8c: `46.1 / 77.8 tok/s`** *(100% lossless!)* | **35.7 / 97.2 tok/s** *(X Plus **29.9 / 76.9**)* | **39.8 / 74.1 tok/s** | **9.24× / 9.53×** |

> **Zero-reload side-by-side `strict` + `:fast` + `:turbo` serving:**
> The server publishes `<model>`, `<model>:fast` and `<model>:turbo` by default. Use `--fast-alias` and `--turbo-alias` to customize names. In `oxe serve`, set `fast_mode = false` or `turbo_mode = false` to suppress an automatically derived alias. You can also override per request with HTTP header `X-Oxe-Mode: fast|turbo` or JSON `"oxe_mode": "fast"|"turbo"`.

### Quality & Precision Modes (`strict` vs `:fast` vs `:turbo`)

Every mode runs **100% strictly lossless prompt prefill** and shares the exact same resident weights. Switching back from `:fast` or `:turbo` to `strict` automatically reuses the strict prompt KV cache while rewinding any relaxed suffix (`fast_taint_pos` KV isolation), so strict output stays bit-exact.

| Mode | Quality & Guarantees | What Changes Under the Hood | Best Used For |
|---|---|---|---|
| **`<model>` *(Strict, default)*** | **100% strictly lossless** — mathematically identical tokens to plain autoregression (`temperature=0` bit-exact SHA-256; `temperature>0` exact Leviathan rejection sampling). | Zero approximations: full MoE routing, full attention, exact speculative verification (`delta = 0`), Hexagon HMX Wave 20 + Adreno `vk_attn` + `Tree-DFlash2`/`Tree-DSpark` + `SAM-15` + Horizon 2.0. | Production coding, exact edits, math/logic, final verification, and anything requiring zero quality drift. |
| **`<model>:fast`** *(near-lossless)* | **Near-lossless** — preserves code logic, negations, tool JSON, stop tokens, and exact numbers (`0–9`) while allowing minor phrasing flexibility only when the model itself is already uncertain between near-tied words. | Gap12-adaptive relaxed verification (`delta = 0.80`, locks out automatically when top-1 beats top-2 by `>= 3.0`), **two-sided hard lock (`delta = 0`) on EOG/EOS/special/control tokens, digits `0–9`, comparison/logic operators (`= < > ! & |`), and logical/control keywords (`not`/`true`/`false`/`null`/`return`/`break`)**, tight `0.35×` margin on punctuation/delimiters/identifiers, gentle MoE tail-expert pruning on middle layers (`tau = 0.035`, edge layers untouched, floor `6/8` Qwen4 / `8/16` MiniCPM5), and QSA `512` / `>= 4K` landmark sparse attention. | Interactive agentic coding, everyday chat, drafting, and long-context iteration where you want faster decode with virtually indistinguishable quality. |
| **`<model>:turbo`** *(max speed)* | **High-speed / slight quality trade-off** — still keeps digits `0–9`, logic/comparison operators, negations, stop tokens, and `<tool_call>`/`<think>` markers strictly locked (`delta = 0`), but accepts broader synonym/wording substitutions and prunes more tail MoE experts & long-context attention chunks. May occasionally diverge more on subtle multi-step reasoning or tight edge-case code compared to `strict`/`:fast`. | Wider Gap12 relaxation (`delta = 1.40`, `gap_lock = 4.5`), stronger middle-layer MoE tail pruning (`tau = 0.05`, floor `5/8` Qwen4 / `6/16` MiniCPM5), and tighter decode attention windows (QSA `256` / 1 mid landmark chunk past 4K). | Rapid brainstorming, boilerplate scaffolding, summaries, bulk exploration, and latency-critical interactive loops where raw tok/s beats exact phrasing. |

> **Recommended companion draft GGUFs (auto-discovered when placed beside your model, or pass `--draft-model`):**
> - **`Qwen4-35B-A3B` (`UD-Q4_K_S`)**: pair with `Qwen4-35B-A3B-DFlash2-BF16.gguf` (`Tree-DFlash2 + SAM-15 + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered, skips `blk.40` MTP to save ~593 MiB RAM) + `--oxe-npu-prefill device --ubatch-size 2048`.
> - **`MiniCPM5-15B-A2.5B` (`Q4_K_M`)**: pair with `MiniCPM5-15B-A2.5B-DSpark.gguf` (`Tree-DSpark + SAM-15 + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 4096` *(Adreno Vulkan `vk_attn` auto-enabled by default!)*.
> - **`Nanbeige4.3-3B` (`Q6_K`)**: pair with `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` (native `DFlash2 + SAM + WorkspaceSam + TokenRecycler/Ouroboros`, auto-discovered) + `--oxe-npu-prefill device --ubatch-size 4096` *(Adreno `vk_attn` Wave 3 `Q8 GQA=6` + Hybrid GPU/CPU KV-head split auto-enabled!)*.
>
> *(Optional reversible Linux perf tuner for full Adreno + Oryon clocks: `sudo tools/snapdragon-perf-tune.sh --apply`, or persistent non-root FastRPC permissions via `sudo tools/setup-hexagon-npu.sh --install-udev`. See [step-by-step NPU setup](#replicating-qwen4-35b-a3b--memlat--hexagon-npu-prefill-on-snapdragon-x) below.)*

### What's New in `oxe v0.6.0`

- **Bare-Metal ARM64 Assembly Waves 7–11 (`crates/kernels-sys/csrc/oxe_wave*.S`, `crates/qwen4exp/csrc/flash_wave*.inc`)**:
  - Extends our 0-ULP hand-scheduled Oryon assembly through Wave 11 across decode, wide verify (`M=1..16`), and prefill rooflines: **fused Gate+Up+SwiGLU → direct `Q8_K` + multi-lane shared-expert fusion (`3.303×` resident `Q6_K M=16`, `1.976×` resident `Q4_K M=16`)**, **`1.216–1.307×`** FP16 `8×16` prefill attention, **`1.155–1.164×`** `Q4_0 V` expansion, **`1.039–1.091×`** Qwen4 expert `SMMLA`, and **`1.45×`** MoE combine — pushing **MiniCPM5-15B strict lossless warm edit to `204.7 tok/s` (`7.03×` `llama.cpp`)** and **Qwen4-35B-A3B strict lossless cold/warm edit to `105.3 / 137.3 tok/s` (`6.34× / 8.27×` `llama.cpp`)**!
- **Wave 18–20 Hexagon v73 HMX DSP & `cma=2G` Full Qwen4 Residency (`npu/oxn/dsp/`)**:
  - Wave 20 replaces scalar loops in `oxn_hmx_w8a8.c` with HVX-native scale broadcasts and interleaved signed 24-bit HMX reconstruction, slashing HVX prep/combine **4.14×** and boosting **Nanbeige 3B W8A8 prefill `+93.76%`** (`185.8 → 359.9 tok/s` on X Plus 8c, `361.5 tok/s` on X Elite 12c, 0-ULP full-row SHA-256 verified!). Raising Hexagon DMA CMA to `2 GiB` (`cma=2G@0x0-0x1000000000`) unlocks **full `256/256` expert residency + 331 W8 NPU device linears on Qwen4-35B-A3B**, hitting **`266.8 tok/s` strict** (**`338.0` on `:fast` / `354.3` on `:turbo`**, both using strict prefill arithmetic, **`6.35×` `llama.cpp`**) and **`44.1 tok/s`** 5.5K summary strict decode (**`2.92×`** faster than `v0.5.19`)!
- **Multi-Slot Batched Speculative Decoding (`B=1..8`) + Shared-Prefix COW + Exact Serial Prefix Parity (`crates/server/`, `crates/model/`)**:
  - Packs `B=2..8` concurrent strict HTTP sessions into `M≤16` wide verification with per-slot SAM & COW DSpark snapshot cloning (`OXE_BATCH_SPEC=auto|on|off`), delivering **`111.0 tok/s` aggregate** (`B=8` short bursts) and **`68.2 tok/s`** (`906`-token shared-prefix COW) on X Elite 12c (`101.2 / 61.6 tok/s` on X Plus 8c) with **60/60 (100%) exact SHA-256 parity** across both silicon tiers — plus fixed serial prefix-reuse KV rewind alignment to the cold prefill quantization grid!
- **Fast Qwen4 Snapshot Reuse, Horizon 2.0 Adaptive Tree Fusion & Configured `256K` `Q8_0/Q4_0` KV (`crates/qwen4exp/`, `crates/model/`, `crates/server/`)**:
  - Eliminated Qwen4's redundant 66 MB checkpoint zero-fill and restored frequency-based verify expert admission (`ckpt_ms` down to **`2.83–3.02 ms`** with zero major faults; isolated request counters still register minor faults on fresh pages; warm edit up to **`137.3 tok/s`** strict / **`145.8 tok/s`** `:turbo`), added **Horizon 2.0** adaptive neural + WorkspaceSAM + episodic tree fusion (`OXE_SPEC_TREE=off|auto|on`), validated **`256K` configured context (`--oxe-kv-quant q4_0`, 2.1K input / 64 output populated)** at **`12.74–13.19 GiB` process `VmHWM` with `0 KiB` swap**, and enforced zero-warning `--all-features` Clippy + `hyperdrive` (`glslang`) CI gating. *(See [GitHub Releases](https://github.com/oxstack/oxe/releases) for earlier `v0.5.x` changelogs.)*

### Core Snapdragon X Architecture

- **Lossless Speculation**: `Tree-DFlash2` (Qwen4, Nanbeige) & `Tree-DSpark` (MiniCPM5) + `SAM-15` + cross-turn `WorkspaceSam` + `Ouroboros` / Token Recycling + exact Sequoia 2D Tree-DP + exact Leviathan `T>0` rejection sampling.
- **Tri-Heterogeneous Compute**: Hexagon v73 HMX (`OXN_OP_HC_CHAIN`, `OXN_OP_MOE_FFN`, `OXN_OP_BATCH`, native `Q4_K`/`Q5_K`/`Q6_K`, `W8`, and `100%`-resident zero-copy `W4A8` `rpcmem` slabs) + zero-dependency Mesa Turnip Adreno Vulkan `vk_attn` (`GQA=6/8/16`, `Q8 DP4A`, Hybrid GPU+CPU KV-head split) + ARMv8.6 Oryon `i8mm`/`dotprod` 16-lane SMMLA microkernels & DualPipe overlap.
- **Zero-Reboot & OOM-Immune Memory Management**: automatic FastRPC slab/session expansion (`128 → 32 MiB`, `1 → 4` CDSP PDs), `SwapFree`-aware expert residency under `MemorySwapMax=0`, `Q8_0`/`Q4_0` compact KV, 1M-token NVMe-paged QSA in `868.7 MiB` KV RAM, async `io_uring` `O_DIRECT` SSD streaming, and multi-turn `StateStore`/`PrefixStore` caching (`320–400 ms` turn-2 TTFT).

### Snapdragon X Hardware Sizing (16 GiB vs 32 GiB Shared RAM)

| Machine RAM | Recommended Setup | Typical Context | Notes |
|---|---|---|---|
| **32 GiB** *(X Elite / X Plus)* | **`Qwen4-35B-A3B` `UD-Q4_K_S` + `Tree-DFlash2 + SAM`** (flagship) or **`MiniCPM5-15B-A2.5B` `Q4_K_M` + `Tree-DSpark + SAM`** (multitasking) | **64K – 1M** | 256/256 experts 100% resident (`22.1 GiB` RSS for Qwen4, `10.5 GiB` for MiniCPM5) + Hexagon HMX + `868.7 MiB` NVMe-paged 1M QSA cache. |
| **16 GiB** *(X Elite / X Plus)* | **`MiniCPM5-15B-A2.5B` `Q4_K_M` + `Tree-DSpark + SAM`** (`10.54 GiB` RSS at `16K`; verified **`10.99 GiB`** at `64K` F16 / **`11.64 GiB`** at `128K` `kv8` / **`13.26 GiB`** at `256K` `kv8`!), **`Nanbeige4.3-3B` `Q6_K`** (`6.51 GiB` RSS), or **SSD-streamed `Qwen4-35B-A3B` `UD-Q4_K_S` + `DFlash2-BF16`** (**`9.10 GiB`** Peak `VmHWM` at `1,048,576`-token configured context!) | **16K – 1M** | `MiniCPM5` (`10.54–11.64 GiB` up to `128K` `kv8`) and `Nanbeige` (`6.51 GiB`) run 100% resident with `4.4–9.5 GiB` free for OS + IDE; verified SSD-streamed `Qwen4-35B-A3B` (`86/256` resident experts + `4× io_uring SQPOLL O_DIRECT` + `898.32 MiB` NVMe-paged 1M QSA) runs in **`9.10 GiB` Peak `VmHWM`** (zero swap under `MemoryMax=13G, MemorySwapMax=0`) — leaving `~6.9 GiB` free on a 16 GiB laptop! |

### 1,000,000-Token (`1M`) Bit-Exact Context in `868.7 MiB` KV RAM (`22.5×` Less RAM than `llama.cpp`)

With `OXE_QWEN4_NVME_KV=auto`, `oxe` keeps Qwen4-35B-A3B's tiny Indexer-K (`610.4 MiB`) + a bounded `256 MiB` Clock hot cache in RAM while streaming cold 4 KiB-aligned K/V pages from NVMe via `io_uring READ_FIXED` (`0.89–0.94 ms` steady gather, **0-ULP bit-exact `memcmp == 0`**):

| Engine / KV Configuration (`Qwen4-35B-A3B` `UD-Q4_K_S`, `1M` configured ctx) | KV Cache RAM | Total RAM Needed (Model + KV + Runtime) | Fits in 16 / 32 GiB RAM (`MemorySwapMax=0`)? |
|---|---:|---:|---|
| **Standard `llama.cpp` default (`FP16` KV)** | **~19.7 GiB** (`19.07 GiB` K/V + `0.60 GiB` Indexer-K) | **~41–43 GiB** | **No** (exceeds both 16 GiB and 32 GiB) |
| **`llama.cpp` quantized KV (`-ctk q8_0 -ctv q4_0`)** | **8.34 GiB** (`7.75 GiB` K/V + `0.60 GiB` Indexer-K) | **~30–31 GiB** | No on 16 GiB; barely / OOMs with desktop on 32 GiB |
| **`oxe` 32 GiB Resident + NVMe-Paged QSA (`0-ULP` bit-exact)** | **`868.7 MiB` (`0.85 GiB`)** *(**22.5×** smaller than FP16!)* | **~22–23 GiB** *(256/256 experts in RAM)* | **Yes on 32 GiB** — ~9 GiB free headroom, zero swap |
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
