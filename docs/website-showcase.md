# oxe

## Homepage
### Local LLM inference at Snapdragon X silicon speed
Run large MoE and dense GGUF models natively on Snapdragon X mini PCs and laptops under Linux—combining Oryon `i8mm` CPU kernels, Hexagon v73 HMX NPU prefill, Adreno Vulkan attention, and 100% lossless speculative decoding behind an OpenAI-compatible API.

[Explore oxe](/oxe)

## Hero
### Run 15B–35B models locally on a Snapdragon X mini PC
`oxe` is a Linux `aarch64` inference engine engineered from the silicon up for Snapdragon X hardware. Default strict mode delivers mathematically identical output to plain autoregression with zero quality loss, `~1 ms` HTTP overhead, and `~0%` idle CPU, while opt-in `:fast` and `:turbo` aliases run side-by-side in the same resident process with zero reload and zero extra RAM.

- [See the benchmarks](#benchmarks)
- [How we measured](#methodology)
- [Get started](#quickstart)

## Benchmarks
### Strict lossless speed vs `llama.cpp` on Snapdragon X
Matched results on Snapdragon X Linux (`aarch64`, `MemorySwapMax=0`) across a 32 GiB Lenovo IdeaCentre Mini (8-core Snapdragon X Plus `X1P42100`) and a 32 GiB Lenovo Yoga Slim 7x (12-core Snapdragon X Elite `X1E80100`) using identical GGUF weights, prompts, context (`16384`), and greedy decoding (`temperature=0`, `enable_thinking=false`). All strict-mode runs match plain autoregression with zero quality loss; `oxe` adds `0.95–1.97 ms` median HTTP overhead and `0.00%–0.25%` idle CPU (`0` idle leader wakeups).

```oxe-benchmarks
{
  "schemaVersion": 1,
  "release": "v0.5.15",
  "releaseLabel": "Measured with oxe v0.5.15",
  "sourceLabel": "View this page’s source on GitHub",
  "charts": [
    {
      "metric": "prefill",
      "title": "Qwen4-35B-A3B whole-prompt prefill (5.5K Rust)",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 5.5K-token Rust prompt · cold uncached whole-prompt prefill · Wave 11 Hexagon HMX + 4-PD Lease (12-core X Elite / 8-core X Plus)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.15 strict (12-core X Elite, Wave 11 HMX)", "value": 380.2, "highlight": true },
        { "label": "oxe v0.5.15 strict (8-core X Plus, HMX)", "value": 278.2 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 55.8 }
      ],
      "evidence": {
        "label": "See the v0.5.15 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.15/README.md"
      }
    },
    {
      "metric": "prefill",
      "title": "MiniCPM5-15B-A2.5B whole-prompt prefill (2.1K Rust)",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 2.1K-token Rust prompt · Wave 10B+11A Hexagon HMX FlashAttention-2 + MoE Mega-Kernels (12-core X Elite)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.15 strict W8 (100% bit-exact)", "value": 569.2, "highlight": true },
        { "label": "oxe v0.5.15 Wave 11B W8A8 (opt-in)", "value": 596.8 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 122.7 }
      ],
      "evidence": {
        "label": "See the v0.5.15 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.15/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "MiniCPM5-15B-A2.5B warm code-edit generation",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 192-token Rust refactor · exact Burst-31 + 16-lane Q4_K SMMLA (100% bit-exact SHA-256)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.15 strict (12-core X Elite, bit-exact)", "value": 198.7, "highlight": true },
        { "label": "oxe v0.5.15 strict (8-core X Plus, bit-exact)", "value": 164.4 },
        { "label": "llama.cpp", "value": 29.1 }
      ],
      "evidence": {
        "label": "See the v0.5.15 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.15/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Qwen4-35B-A3B warm code-edit generation",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 192-token Rust refactor · Tree-DFlash2 + EcoSpec + SAM-15 (8c top-8 MoE sweet spot)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.15 strict (12-core X Elite)", "value": 113.7, "highlight": true },
        { "label": "oxe v0.5.15 strict (8-core X Plus)", "value": 90.6 },
        { "label": "llama.cpp", "value": 16.6 }
      ],
      "evidence": {
        "label": "See the v0.5.15 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.15/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Nanbeige4.3-3B sustained code generation",
      "context": "Nanbeige4.3-3B Q6_K · 160-token Rust implementation · 100% lossless strict vs opt-in Loop-1 self-speculative cascade (:fast)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.15 strict (100% bit-exact)", "value": 31.3, "highlight": true },
        { "label": "oxe v0.5.15 :fast (Loop-1 cascade)", "value": 99.3 },
        { "label": "llama.cpp", "value": 14.8 }
      ],
      "evidence": {
        "label": "See the v0.5.15 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.15/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Nanbeige4.3-3B warm code-edit generation",
      "context": "Nanbeige4.3-3B Q6_K · 192-token Rust refactor · 100% bit-exact SHA-256 (5.6x plain autoregression)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.15 strict (100% bit-exact)", "value": 90.2, "highlight": true },
        { "label": "llama.cpp", "value": 10.2 }
      ],
      "evidence": {
        "label": "See the v0.5.15 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.15/README.md"
      }
    }
  ]
}
```

## Methodology
### How we measured
All primary numbers were measured on a **Lenovo IdeaCentre Mini 01Q8X10** (8-core Qualcomm Snapdragon X Plus `X1P42100`, 32 GiB LPDDR5X-8448 unified RAM, Hexagon v73 HMX, 2-SP Adreno X1-45, Linux `aarch64`, SCMI MEMLAT active) and cross-validated on a **Lenovo Yoga Slim 7x** (12-core Snapdragon X Elite `X1E80100`, 32 GiB RAM, 6-SP Adreno X1-85).

- **Matched baseline:** upstream `ggml-org/llama.cpp` (`a4b2f3b`, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` targeting `oryon-1+dotprod+i8mm`, `-t 8 -tb 8 -c 16384 -ub 2048 --jinja`) running the exact same GGUF files and prompts inside the exact same `systemd-run --user --scope -p MemorySwapMax=0` cgroup.
- **Models & settings:** `Qwen4-35B-A3B` (`UD-Q4_K_S` + `Qwen4-35B-A3B-DFlash2-BF16.gguf`), `MiniCPM5-15B-A2.5B` (`Q4_K_M` + `MiniCPM5-15B-A2.5B-DSpark.gguf`), and `Nanbeige4.3-3B` (`Q6_K` + `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`), all at `--ctx-size 16384 --ubatch-size 2048 --oxe-npu-prefill device`, `temperature=0`, `enable_thinking=false`.
- **Correctness & operational gates:** Every strict-mode generation is checked for bit-exact SHA-256 parity against plain autoregression (`12/12` Yoga + `4/4` Mini bit-exact on MiniCPM5, `4/4` bit-exact on Nanbeige; exact Leviathan rejection sampling at `T > 0`). Opt-in `:fast` and `:turbo` modes share the same resident process with strict `fast_taint_pos` KV isolation and keep prompt prefill 100% lossless. Every release verifies Peak `VmHWM` (`7.06 GiB` Nanbeige, `10.35–10.97 GiB` MiniCPM5, `14.76–22.04 GiB` Qwen4), median HTTP/Oxe added overhead (`0.95–1.97 ms`), and settled idle CPU (`0.00%–0.25%`, `0` idle leader wakeups).
- **Source evidence:** Full per-workload tables, quality-mode definitions, and replication commands live in [README.md](https://github.com/oxstack/oxe/blob/v0.5.15/README.md).

## Quickstart
### Run oxe on Snapdragon X
Download the signed `linux-aarch64` binary release (which includes Hexagon NPU host support and auto-detected Adreno Vulkan attention out of the box), activate your local Hexagon v73 DSP kernel via Qualcomm's BYO-SDK helper (`tools/setup-hexagon-npu.sh --download`), and serve models over `http://127.0.0.1:8090/v1`:

- [Read the setup and serving guide](SERVE.md)
- [Download the latest release](https://github.com/oxstack/oxe/releases)
- [Browse the environment & tuning reference](ENVIRONMENT.md)
