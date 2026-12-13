# oxe

## Homepage
### Local AI on Snapdragon X
Run large language models on Snapdragon X laptops and mini PCs. Optimized for Omarchy Linux, with up to 1 million tokens of context on Qwen4-35B-A3B using a 32 GiB system.

[Explore oxe](/oxe)

## Hero
### One million tokens of context on a Snapdragon PC
Run Qwen4-35B-A3B on a 32 GiB Snapdragon X laptop or mini PC. OXE keeps the context cache under 1 GiB of RAM by paging it to SSD. Optimized for Omarchy Linux, with an OpenAI-compatible API.

- [Get started](#quickstart)
- [See the benchmarks](#benchmarks)

## Benchmarks
### Prompt and generation speed on Snapdragon X
These speed tests used a 16K context on 32 GiB Snapdragon X Elite and X Plus systems. OXE and the `llama.cpp` baseline used the same model files and prompts for each comparison.

```oxe-benchmarks
{
  "schemaVersion": 1,
  "release": "v0.5.17",
  "releaseLabel": "Measured with oxe v0.5.17",
  "sourceLabel": "View this page’s source on GitHub",
  "memoryComparison": {
    "title": "What fits in 32 GiB?",
    "context": "Total engine RAM at 1M-token context · Qwen4-35B-A3B UD-Q4_K_S · oxe v0.5.17",
    "reference": {
      "label": "32 GiB installed RAM",
      "gib": 32
    },
    "series": [
      {
        "label": "OXE · SSD-backed cache",
        "basis": "Reported engine RSS range",
        "minGiB": 22,
        "maxGiB": 23,
        "highlight": true
      },
      {
        "label": "llama.cpp · quantized cache",
        "basis": "Estimated total · Q8_0 keys, Q4_0 values",
        "minGiB": 30,
        "maxGiB": 31
      },
      {
        "label": "llama.cpp · default FP16 cache",
        "basis": "Estimated total · FP16 keys and values",
        "minGiB": 41,
        "maxGiB": 43
      }
    ],
    "cache": {
      "label": "of RAM for the context cache",
      "mib": 868.7,
      "detail": "OXE keeps the attention index and frequently used cache pages in RAM. It reads the remaining pages from an NVMe SSD as needed."
    },
    "evidence": {
      "label": "See the memory breakdown",
      "url": "https://github.com/oxstack/oxe/blob/45c700bcc264e8a6569bc77afd11cb41c510fd39/README.md#L90-L98"
    }
  },
  "charts": [
    {
      "metric": "prefill",
      "title": "Qwen4-35B-A3B whole-prompt prefill (5.5K Rust)",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 5.5K-token Rust prompt · uncached whole-prompt prefill · Wave 12B Hexagon HMX (12-core X Elite / 8-core X Plus)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.17 strict (12-core X Elite, Wave 12B HMX)", "value": 378.7, "highlight": true },
        { "label": "oxe v0.5.17 strict (8-core X Plus, HMX)", "value": 278.2 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 55.8 }
      ],
      "evidence": {
        "label": "See the v0.5.17 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.17/README.md"
      }
    },
    {
      "metric": "prefill",
      "title": "MiniCPM5-15B-A2.5B whole-prompt prefill (2.1K Rust)",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 2.1K-token Rust prompt · Wave 12B Hexagon HMX FlashAttention-2 + Zero-Repack W4A8 MoE Mega-Kernels (12-core X Elite)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.17 strict W8 (100% bit-exact)", "value": 585.8, "highlight": true },
        { "label": "oxe v0.5.17 Wave 12B W4A8 MoE (opt-in warm / 717.9 peak)", "value": 669.2 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 122.7 }
      ],
      "evidence": {
        "label": "See the v0.5.17 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.17/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "MiniCPM5-15B-A2.5B warm code-edit generation",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 192-token Rust refactor · exact Burst-31 + 16-lane Q4_K SMMLA (100% bit-exact SHA-256)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.17 strict (12-core X Elite, bit-exact)", "value": 225.9, "highlight": true },
        { "label": "oxe v0.5.17 strict (8-core X Plus, bit-exact)", "value": 164.4 },
        { "label": "llama.cpp", "value": 29.1 }
      ],
      "evidence": {
        "label": "See the v0.5.17 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.17/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Qwen4-35B-A3B warm code-edit generation",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 160-token Rust refactor · 16-lane single-unpack SMMLA + Tree-DFlash2 + EcoSpec + SAM-15 (3/3 bit-exact SHA-256)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.17 strict (12-core X Elite, 16-lane SMMLA)", "value": 147.4, "highlight": true },
        { "label": "oxe v0.5.17 strict (8-core X Plus)", "value": 90.6 },
        { "label": "llama.cpp", "value": 16.6 }
      ],
      "evidence": {
        "label": "See the v0.5.17 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.17/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Nanbeige4.3-3B sustained code generation",
      "context": "Nanbeige4.3-3B Q6_K · 160-token Rust implementation · 100% lossless strict vs opt-in Loop-1 self-speculative cascade (:fast)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.17 strict (100% bit-exact)", "value": 31.3, "highlight": true },
        { "label": "oxe v0.5.17 :fast (Loop-1 cascade)", "value": 99.3 },
        { "label": "llama.cpp", "value": 14.8 }
      ],
      "evidence": {
        "label": "See the v0.5.17 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.17/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Nanbeige4.3-3B warm code-edit generation",
      "context": "Nanbeige4.3-3B Q6_K · 192-token Rust refactor · 100% bit-exact SHA-256 (5.6x plain autoregression)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.17 strict (100% bit-exact)", "value": 90.2, "highlight": true },
        { "label": "llama.cpp", "value": 10.2 }
      ],
      "evidence": {
        "label": "See the v0.5.17 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.17/README.md"
      }
    }
  ]
}
```

## Methodology
### How we measured
All primary numbers were measured on **12-core Qualcomm Snapdragon X Elite (`X1E80100`, 32 GiB LPDDR5X unified RAM, Hexagon v73 HMX, 6-SP Adreno X1-85)** and **8-core Qualcomm Snapdragon X Plus (`X1P42100`, 32 GiB LPDDR5X-8448 unified RAM, Hexagon v73 HMX, 2-SP Adreno X1-45)** under Linux `aarch64` with SCMI MEMLAT active.

- **Matched baseline:** upstream `ggml-org/llama.cpp` (`a4b2f3b`, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` targeting `oryon-1+dotprod+i8mm`, `-t 8 -tb 8 -c 16384 -ub 2048 --jinja`) running the exact same GGUF files and prompts inside the exact same `systemd-run --user --scope -p MemorySwapMax=0` cgroup.
- **Models & settings:** `Qwen4-35B-A3B` (`UD-Q4_K_S` + `Qwen4-35B-A3B-DFlash2-BF16.gguf`, supporting up to **1,000,000-token bit-exact NVMe-paged QSA in `868.7 MiB` KV RAM** via `OXE_QWEN4_NVME_KV=auto`), `MiniCPM5-15B-A2.5B` (`Q4_K_M` + `MiniCPM5-15B-A2.5B-DSpark.gguf`), and `Nanbeige4.3-3B` (`Q6_K` + `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`), all at `--ctx-size 16384 --ubatch-size 2048 --oxe-npu-prefill device`, `temperature=0`, `enable_thinking=false`.
- **Correctness & operational gates:** Every strict-mode generation is checked for bit-exact SHA-256 parity against plain autoregression (`9/9` X Elite 12c + `3/3` X Plus 8c bit-exact on MiniCPM5, `3/3` bit-exact on Nanbeige, `3/3` X Elite 12c + `2/3` X Plus 8c on Qwen4; exact Leviathan rejection sampling at `T > 0`; `0-ULP` `memcmp == 0` verified at 1M-context NVMe QSA). Opt-in `:fast` and `:turbo` modes share the same resident process with strict `fast_taint_pos` KV isolation and keep prompt prefill 100% lossless. Every release verifies Peak `VmHWM` (`6.51 GiB` Nanbeige, `10.59 GiB` MiniCPM5 Strict / `17.04 GiB` `W4A8` host bank, `22.23 GiB` Qwen4 Strict), median HTTP/Oxe added overhead (`0.67–0.72 ms` X Elite 12c, `0.9–2.4 ms` X Plus 8c), and settled idle CPU (`0.000%`, `0` idle leader wakeups).
- **Source evidence:** Full per-workload tables, 1M-context NVMe QSA architecture, quality-mode definitions, and replication commands live in [README.md](https://github.com/oxstack/oxe/blob/v0.5.17/README.md).

### Long-context memory
The 1M-token comparison uses Qwen4-35B-A3B `UD-Q4_K_S` with `OXE_QWEN4_NVME_KV=auto`. OXE’s 22–23 GiB is the reported engine RSS range. The `llama.cpp` ranges are estimates that include weights, KV cache, and runtime. Installed RAM also serves the OS and other applications. The 868.7 MiB figure covers OXE’s resident attention index and cache pages. The reported bit-exact check compares the SSD-paged attention path to its in-memory reference. [Memory figures and verification details](https://github.com/oxstack/oxe/blob/45c700bcc264e8a6569bc77afd11cb41c510fd39/README.md#L90-L98).

## Quickstart
### Run oxe on Snapdragon X
Download the signed `linux-aarch64` binary release (which includes Hexagon NPU host support and auto-detected Adreno Vulkan attention out of the box), activate your local Hexagon v73 DSP kernel via Qualcomm's BYO-SDK helper (`tools/setup-hexagon-npu.sh --download`), and serve models over `http://127.0.0.1:8090/v1`:

- [Read the setup and serving guide](SERVE.md)
- [Download the latest release](https://github.com/oxstack/oxe/releases)
- [Browse the environment & tuning reference](ENVIRONMENT.md)
