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
Matched single-machine results on a 32 GiB Lenovo IdeaCentre Mini (8-core Snapdragon X Plus `X1P42100`, Linux `aarch64`, `MemorySwapMax=0`) using identical GGUF weights, prompts, context (`16384`), and greedy decoding (`temperature=0`, `enable_thinking=false`). All strict-mode runs match plain autoregression with zero quality loss; `oxe` adds `1.07–1.97 ms` median HTTP overhead and `0.00%–0.25%` idle CPU.

```oxe-benchmarks
{
  "schemaVersion": 1,
  "release": "v0.5.14",
  "releaseLabel": "Measured with oxe v0.5.14",
  "sourceLabel": "View this page’s source on GitHub",
  "charts": [
    {
      "metric": "prefill",
      "title": "Qwen4-35B-A3B whole-prompt prefill (5.5K Rust)",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 5.5K-token Rust prompt · cold uncached whole-prompt prefill · 8-core Snapdragon X Plus (32 GiB)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.14 strict (Hexagon HMX + CPU)", "value": 278.2, "highlight": true },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 55.8 }
      ],
      "evidence": {
        "label": "See the v0.5.14 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.14/README.md"
      }
    },
    {
      "metric": "ttft",
      "title": "Qwen4-35B-A3B time to first token (5.5K Rust)",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 5.5K-token Rust prompt · wall-clock request to first token · lower is faster",
      "unit": "s",
      "series": [
        { "label": "oxe v0.5.14 strict", "value": 19.9, "highlight": true },
        { "label": "llama.cpp", "value": 99.5 }
      ],
      "evidence": {
        "label": "See the v0.5.14 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.14/README.md"
      }
    },
    {
      "metric": "prefill",
      "title": "MiniCPM5-15B-A2.5B whole-prompt prefill (2.1K Rust)",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 2.1K-token Rust prompt · Wave 10 Hexagon HMX FlashAttention-2 hybrid · 8-core X Plus (530.0 tok/s on 12-core X Elite)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.14 strict (Wave 10 HMX + Adreno)", "value": 471.8, "highlight": true },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 122.7 }
      ],
      "evidence": {
        "label": "See the v0.5.14 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.14/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "MiniCPM5-15B-A2.5B sustained prose generation",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 128-token prose generation · 100% lossless strict vs opt-in zero-reload :fast / :turbo",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.14 strict (100% lossless)", "value": 63.2, "highlight": true },
        { "label": "oxe v0.5.14 :fast (near-lossless)", "value": 72.7 },
        { "label": "oxe v0.5.14 :turbo (max speed)", "value": 78.8 },
        { "label": "llama.cpp", "value": 47.6 }
      ],
      "evidence": {
        "label": "See the v0.5.14 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.14/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "MiniCPM5-15B-A2.5B warm code-edit generation",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 192-token Rust refactor · warm session reuse (exact Burst-31 + SAM-15, bit-exact SHA-256)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.14 strict (Burst-31, bit-exact)", "value": 160.8, "highlight": true },
        { "label": "llama.cpp", "value": 29.1 }
      ],
      "evidence": {
        "label": "See the v0.5.14 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.14/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Nanbeige4.3-3B sustained code generation",
      "context": "Nanbeige4.3-3B Q6_K · 160-token Rust implementation · bit-exact i8mm SMMLA QK^T & Tree-DFlash2",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.14 strict (100% lossless)", "value": 29.5, "highlight": true },
        { "label": "oxe v0.5.14 :fast (sink-pinned i8mm PV)", "value": 30.8 },
        { "label": "llama.cpp", "value": 14.8 }
      ],
      "evidence": {
        "label": "See the v0.5.14 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.14/README.md"
      }
    }
  ]
}
```

## Methodology
### How we measured
All primary numbers were measured on a **Lenovo IdeaCentre Mini 01Q8X10** (8-core Qualcomm Snapdragon X Plus `X1P42100`, 32 GiB LPDDR5X-8448 unified RAM, Hexagon v73 HMX, 2-SP Adreno X1-45, Linux `aarch64`, SCMI MEMLAT active), with cross-validation on a **Lenovo Yoga Slim 7x** (12-core Snapdragon X Elite `X1E80100`, 32 GiB RAM, 6-SP Adreno X1-85).

- **Matched baseline:** upstream `ggml-org/llama.cpp` (`a4b2f3b`, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` targeting `oryon-1+dotprod+i8mm`, `-t 8 -tb 8 -c 16384 -ub 2048 --jinja`) running the exact same GGUF files and prompts inside the exact same `systemd-run --user --scope -p MemorySwapMax=0` cgroup.
- **Models & settings:** `Qwen4-35B-A3B` (`UD-Q4_K_S` + `Qwen4-35B-A3B-DFlash2-BF16.gguf`), `MiniCPM5-15B-A2.5B` (`Q4_K_M` + `MiniCPM5-15B-A2.5B-DSpark.gguf`), and `Nanbeige4.3-3B` (`Q6_K` + `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`), all at `--ctx-size 16384 --ubatch-size 2048 --oxe-npu-prefill device`, `temperature=0`, `enable_thinking=false`.
- **Correctness & operational gates:** Every strict-mode generation is checked for bit-exact SHA-256 parity against plain autoregression (`4/4` bit-exact on MiniCPM5 and Nanbeige; exact Leviathan rejection sampling at `T > 0`). Opt-in `:fast` and `:turbo` modes share the same resident process with strict `fast_taint_pos` KV isolation and keep prompt prefill 100% lossless. Every release verifies Peak `VmHWM` (`7.06 GiB` Nanbeige, `10.95 GiB` MiniCPM5, `14.76–22.04 GiB` Qwen4), median HTTP/Oxe added overhead (`1.07–1.97 ms`), and settled idle CPU (`0.00%–0.25%`).
- **Source evidence:** Full per-workload tables, quality-mode definitions, and replication commands live in [README.md](https://github.com/oxstack/oxe/blob/v0.5.14/README.md).

## Quickstart
### Run oxe on Snapdragon X
Download the signed `linux-aarch64` binary release (which includes Hexagon NPU host support and auto-detected Adreno Vulkan attention out of the box), activate your local Hexagon v73 DSP kernel via Qualcomm's BYO-SDK helper (`tools/setup-hexagon-npu.sh --download`), and serve models over `http://127.0.0.1:8090/v1`:

- [Read the setup and serving guide](SERVE.md)
- [Download the latest release](https://github.com/oxstack/oxe/releases)
- [Browse the environment & tuning reference](ENVIRONMENT.md)
