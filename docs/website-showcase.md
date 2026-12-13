# oxe

## Homepage
### Local AI on Snapdragon X
Run local models on 16 GiB and 32 GiB Snapdragon X laptops and mini PCs. Optimized for Omarchy Linux.

[Explore oxe](/oxe)

## Hero
### Run local AI on your Snapdragon PC
Run local models on 16 GiB and 32 GiB Snapdragon X laptops and mini PCs. For Qwen4-35B-A3B, OXE keeps a 1M-token context cache under 1 GiB of RAM by paging it to SSD. Optimized for Omarchy Linux, with an OpenAI-compatible API.

- [Get started](#quickstart)
- [See the benchmarks](#benchmarks)

## Benchmarks
### Prompt and generation speed on Snapdragon X
The speed tests used Snapdragon X Elite and X Plus systems. RAM badges describe the configuration that fits each tier. Where shown, the `llama.cpp` baseline uses the same model files and prompts.

```oxe-benchmarks
{
  "hardwareTiers": {
    "title": "Choose by RAM",
    "tiers": [
      {
        "title": "16 GiB Snapdragon X laptops and mini PCs",
        "detail": "Everyday coding, 64K–256K resident context, and up to 1M-token streamed context",
        "capacityGiB": 16,
        "models": [
          {
            "name": "MiniCPM5-15B-A2.5B",
            "ram": {
              "minGiB": 10.54,
              "maxGiB": 11.64,
              "basis": "Reported peak VmHWM · 16K F16 to 128K KV8 context"
            },
            "detail": "Resident weights for daily coding with verified long context on 12-core X Elite (Q4_K_M + DSpark, strict mode, Hexagon prefill, MemorySwapMax=0): 10.54 GiB at 16K (858.7 tok/s cold W4A8 / 688.1 strict W8 prefill, 225.9 tok/s warm code edit), 10.99 GiB at 64K F16, 11.64 GiB at 128K KV8 (0 limit hits under 13 GiB), and 13.26 GiB at 256K KV8 (configured-context fit checked with 248 uncached input → 19–25 output tokens).",
            "evidence": {
              "label": "See the v0.5.18 MiniCPM5 speed and 16 GiB context fits",
              "url": "https://github.com/oxstack/oxe/blob/bcc47bc37c4e51c0159c689e5a99c4f098fe33db/README.md#L99-L107"
            }
          },
          {
            "name": "Nanbeige4.3-3B",
            "ram": {
              "minGiB": 6.51,
              "maxGiB": 6.51,
              "basis": "Reported peak RSS · 16K context · oxe v0.5.18"
            },
            "detail": "A smaller resident model (Q6_K + DFlash2, 16K configured context) that leaves more room for your editor. On the published code workload, opt-in :fast reached 99.3 tok/s and strict warm code edit reached 90.2 tok/s.",
            "evidence": {
              "label": "See the v0.5.18 Nanbeige results",
              "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md#L13-L33"
            }
          },
          {
            "name": "Qwen4-35B-A3B with SSD streaming",
            "ram": {
              "minGiB": 9.1,
              "maxGiB": 9.1,
              "basis": "Reported peak VmHWM · 1M configured context · 16 GiB cgroup"
            },
            "detail": "Qwen4-35B-A3B UD-Q4_K_S + DFlash2-BF16 (strict mode, Hexagon device prefill) streaming cold experts from NVMe (86/256 resident) with 1,048,576-token configured context paged to SSD (898.32 MiB cache RAM). Verified on 12-core X Elite inside MemoryMax=13G, MemorySwapMax=0 on a 1,306-token uncached Rust prompt → 75 output tokens at 88.5 tok/s prefill and 16.1 tok/s decode (generated Rust passed 729/729 tests), leaving roughly 6.9 GiB free.",
            "evidence": {
              "label": "See the verified 16 GiB 1M-context measurement",
              "url": "https://github.com/oxstack/oxe/blob/bcc47bc37c4e51c0159c689e5a99c4f098fe33db/README.md#L86-L97"
            }
          }
        ]
      },
      {
        "title": "32 GiB Snapdragon X laptops and mini PCs",
        "detail": "Full 35B model in RAM and room for long context",
        "capacityGiB": 32,
        "models": [
          {
            "name": "Qwen4-35B-A3B",
            "ram": {
              "minGiB": 22,
              "maxGiB": 23,
              "basis": "Reported engine RSS · 1M context"
            },
            "detail": "Keep model weights resident and page the context cache to SSD. The engine leaves roughly 9 GiB of nominal capacity for the OS and apps. Separate X Elite speed tests reached 375.0 tok/s prefill, 57.5 tok/s 5.5K-context decode, and 147.4 tok/s on a warm code edit.",
            "evidence": {
              "label": "See the Qwen4 memory and speed results",
              "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md#L13-L96"
            }
          }
        ]
      }
    ],
    "groups": [
      {
        "id": "everyday",
        "title": "Everyday coding on 16 GiB"
      },
      {
        "id": "flagship",
        "title": "35B performance with weights in RAM"
      }
    ]
  },
  "schemaVersion": 1,
  "release": "v0.5.18",
  "releaseLabel": "Measured with oxe v0.5.18",
  "sourceLabel": "View this page’s source on GitHub",
  "memoryComparison": {
    "title": "What fits in 32 GiB?",
    "context": "Total engine RAM at 1M-token context · Qwen4-35B-A3B UD-Q4_K_S · oxe v0.5.18",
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
      "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md#L88-L96"
    }
  },
  "charts": [
    {
      "metric": "prefill",
      "title": "Qwen4-35B-A3B whole-prompt prefill (5.5K Rust)",
      "buyerGroup": "flagship",
      "ramBadge": "32 GiB resident benchmark · 16 GiB streaming option",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 5.5K-token Rust prompt · uncached whole-prompt prefill · Wave 12B Hexagon HMX (12-core X Elite / 8-core X Plus)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.18 strict (12-core X Elite, Wave 12B HMX)", "value": 375.0, "highlight": true },
        { "label": "oxe v0.5.18 strict (8-core X Plus, HMX)", "value": 278.2 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 55.8 }
      ],
      "evidence": {
        "label": "See the v0.5.18 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md"
      }
    },
    {
      "metric": "prefill",
      "title": "MiniCPM5-15B-A2.5B whole-prompt prefill (2.1K / 4.1K Rust)",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB · 10.54 GiB peak RSS",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 12-core Snapdragon X Elite · 4K-row Hexagon HMX strict W8 vs opt-in 100%-resident W4A8 MoE · 10.54 GiB peak RSS",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.18 W4A8 MoE (opt-in cold / 845.4 warm / 886.9 peak)", "value": 858.7, "highlight": true },
        { "label": "oxe v0.5.18 strict W8 (4.1K, 100% bit-exact)", "value": 688.1 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 122.7 }
      ],
      "evidence": {
        "label": "See the v0.5.18 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md#L11-L29"
      }
    },
    {
      "metric": "decode",
      "title": "MiniCPM5-15B-A2.5B warm code-edit generation",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 192-token Rust refactor · exact Burst-31 + 16-lane Q4_K SMMLA (100% bit-exact SHA-256)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.18 strict (12-core X Elite, bit-exact)", "value": 225.9, "highlight": true },
        { "label": "oxe v0.5.18 strict (8-core X Plus, bit-exact)", "value": 164.4 },
        { "label": "llama.cpp", "value": 29.1 }
      ],
      "evidence": {
        "label": "See the v0.5.18 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Qwen4-35B-A3B warm code-edit generation",
      "buyerGroup": "flagship",
      "ramBadge": "32 GiB resident benchmark · 16 GiB streaming option",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 160-token Rust refactor · 16-lane single-unpack SMMLA + Tree-DFlash2 + EcoSpec + SAM-15 (12/12 bit-exact SHA-256)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.18 strict (12-core X Elite, 16-lane SMMLA)", "value": 147.4, "highlight": true },
        { "label": "oxe v0.5.18 strict (8-core X Plus)", "value": 90.6 },
        { "label": "llama.cpp", "value": 16.6 }
      ],
      "evidence": {
        "label": "See the v0.5.18 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Qwen4-35B-A3B 5.5K long-context code review decode",
      "buyerGroup": "flagship",
      "ramBadge": "32 GiB resident benchmark · 16 GiB streaming option",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 5.5K-token Rust context · 0-ULP position-bucketed QSA + Tree-DFlash2 (12/12 bit-exact SHA-256)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.18 strict (12-core X Elite, bit-exact)", "value": 57.5, "highlight": true },
        { "label": "oxe v0.5.18 strict (8-core X Plus, bit-exact)", "value": 28.7 },
        { "label": "llama.cpp", "value": 17.7 }
      ],
      "evidence": {
        "label": "See the v0.5.18 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Nanbeige4.3-3B sustained code generation",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB",
      "context": "Nanbeige4.3-3B Q6_K · 6.51 GiB RSS · 160-token Rust implementation · 100% lossless strict vs opt-in Loop-1 self-speculative cascade (:fast)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.18 strict (100% bit-exact)", "value": 31.3, "highlight": true },
        { "label": "oxe v0.5.18 :fast (Loop-1 cascade)", "value": 99.3 },
        { "label": "llama.cpp", "value": 14.8 }
      ],
      "evidence": {
        "label": "See the v0.5.18 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md"
      }
    },
    {
      "metric": "decode",
      "title": "Nanbeige4.3-3B warm code-edit generation",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB",
      "context": "Nanbeige4.3-3B Q6_K · 6.51 GiB RSS · 192-token Rust refactor · 100% bit-exact SHA-256 (5.6x plain autoregression)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.18 strict (100% bit-exact)", "value": 90.2, "highlight": true },
        { "label": "llama.cpp", "value": 10.2 }
      ],
      "evidence": {
        "label": "See the v0.5.18 benchmark table",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md"
      }
    }
  ]
}
```

## Methodology
### How we measured
All primary numbers were measured on **12-core Qualcomm Snapdragon X Elite (`X1E80100`, 32 GiB LPDDR5X unified RAM, Hexagon v73 HMX, 6-SP Adreno X1-85)** and **8-core Qualcomm Snapdragon X Plus (`X1P42100`, 32 GiB LPDDR5X-8448 unified RAM, Hexagon v73 HMX, 2-SP Adreno X1-45)** under Linux `aarch64` with SCMI MEMLAT active.

- **Matched baseline:** upstream `ggml-org/llama.cpp` (`a4b2f3b`, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` targeting `oryon-1+dotprod+i8mm`, `-t 8 -tb 8 -c 16384 -ub 2048 --jinja`) running the exact same GGUF files and prompts inside the exact same `systemd-run --user --scope -p MemorySwapMax=0` cgroup.
- **Models & settings:** `Qwen4-35B-A3B` (`UD-Q4_K_S` + `Qwen4-35B-A3B-DFlash2-BF16.gguf`, supporting up to **1,000,000-token bit-exact NVMe-paged QSA in `868.7 MiB` KV RAM** via `OXE_QWEN4_NVME_KV=auto`), `MiniCPM5-15B-A2.5B` (`Q4_K_M` + `MiniCPM5-15B-A2.5B-DSpark.gguf`), and `Nanbeige4.3-3B` (`Q6_K` + `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`), all at `--ctx-size 16384 --ubatch-size 2048` (and `4096` for `v0.5.18` 4K-row prefill) `--oxe-npu-prefill device`, `temperature=0`, `enable_thinking=false`.
- **Correctness & operational gates:** Every strict-mode generation is checked for bit-exact SHA-256 parity against plain autoregression (**`12/12` `100.0%` bit-exact** on Qwen4 across prose, fresh Rust, warm rename, and 5.5K context via 0-ULP position-bucketed QSA; **`12/12` + `6/6` at 4,096 tokens bit-exact** on MiniCPM5; `3/3` bit-exact on Nanbeige; exact Leviathan rejection sampling at `T > 0`; `0-ULP` `memcmp == 0` verified at 1M-context NVMe QSA). Opt-in `:fast` and `:turbo` modes share the same resident process with strict `fast_taint_pos` KV isolation and keep prompt prefill 100% lossless. Every release verifies Peak `VmHWM` (`6.51 GiB` Nanbeige, **`10.54 GiB` MiniCPM5 100%-resident 3-PD `W4A8`** / `10.57 GiB` Strict, `22.09 GiB` Qwen4 Strict), median HTTP/Oxe added overhead (`0.65–1.05 ms` X Elite 12c, `0.9–2.4 ms` X Plus 8c), and settled idle CPU (`0.000%`, `0` idle leader wakeups).
- **Source evidence:** Full per-workload tables, 1M-context NVMe QSA architecture, quality-mode definitions, and replication commands live in [README.md](https://github.com/oxstack/oxe/blob/v0.5.18/README.md).

### Long-context memory
The 1M-token comparison uses Qwen4-35B-A3B `UD-Q4_K_S` with `OXE_QWEN4_NVME_KV=auto`. OXE’s 22–23 GiB is the reported engine RSS range. The `llama.cpp` ranges are estimates that include weights, KV cache, and runtime. Installed RAM also serves the OS and other applications. The 868.7 MiB figure covers OXE’s resident attention index and cache pages. The reported bit-exact check compares the SSD-paged attention path to its in-memory reference. [Memory figures and verification details](https://github.com/oxstack/oxe/blob/v0.5.18/README.md#L88-L96).

## Quickstart
### Run oxe on Snapdragon X
Download the signed `linux-aarch64` binary release (which includes Hexagon NPU host support and auto-detected Adreno Vulkan attention out of the box), activate your local Hexagon v73 DSP kernel via Qualcomm's BYO-SDK helper (`tools/setup-hexagon-npu.sh --download`), and serve models over `http://127.0.0.1:8090/v1`:

- [Read the setup and serving guide](SERVE.md)
- [Download the latest release](https://github.com/oxstack/oxe/releases)
- [Browse the environment & tuning reference](ENVIRONMENT.md)
