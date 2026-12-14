# oxe

## Homepage
### Local AI on Snapdragon X
Run local models on 16 GiB and 32 GiB Snapdragon X laptops and mini PCs. Optimized for Omarchy Linux.

[Explore oxe](/oxe)

## Hero
### Run local AI on your Snapdragon PC
Run local models on 16 GiB and 32 GiB Snapdragon X laptops and mini PCs with one-line install (`strict`, `:fast`, and `:turbo` side by side). For Qwen4-35B-A3B, OXE keeps a 1M-token context cache under 1 GiB of RAM by paging it to SSD. Optimized for Omarchy Linux, with an OpenAI-compatible API.

- [Get started](#quickstart)
- [See the benchmarks](#benchmarks)

## Benchmarks
### Prompt and generation speed on Snapdragon X
The speed tests used Snapdragon X Elite (12-core `X1E80100`) and Snapdragon X Plus (8-core `X1P42100`) systems. RAM badges describe the configuration that fits each tier. Where shown, the `llama.cpp` baseline uses the same model files and prompts (`v0.5.18` canonical Rust & prose suite).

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
              "maxGiB": 12.21,
              "basis": "Reported peak VmHWM · 16K–128K context"
            },
            "detail": "Resident weights for daily coding on 12-core X Elite and 8-core X Plus (Q4_K_M + DSpark, strict default + :fast/:turbo, Hexagon prefill, MemorySwapMax=0): in v0.5.19 reached 773.8 tok/s strict W8 (804.9 peak) and 787.6 tok/s opt-in W4A8 repeat prefill on X Elite 12c (636.7–676.1 strict W8 on X Plus 8c), 70.5 strict / 93.1 :turbo fresh Rust code, and 172.1 strict / 202.6 :fast warm code edit. Verified v0.5.18 16 GiB context fits: 10.99 GiB at 64K F16, 11.64 GiB at 128K KV8, and 13.26 GiB at 256K KV8.",
            "evidence": {
              "label": "See the v0.5.19 MiniCPM5 showcase and 16 GiB context fits",
              "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md"
            }
          },
          {
            "name": "Nanbeige4.3-3B",
            "ram": {
              "minGiB": 7.23,
              "maxGiB": 7.28,
              "basis": "Reported peak VmHWM · 16K context · oxe v0.5.19"
            },
            "detail": "A smaller resident model (Q6_K + DFlash2, 16K configured context) that leaves more room for your editor. In v0.5.19 on 12-core X Elite, 2.4K prefill reached 455.0 tok/s plain / 441.8 :fast / 418.5 strict (375.6–393.6 on X Plus 8c), strict prose reached 31.0 tok/s, and warm code edit reached 89.3 tok/s strict and 102.6 tok/s :fast (10.06x llama.cpp).",
            "evidence": {
              "label": "See the v0.5.19 Nanbeige results",
              "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md"
            }
          },
          {
            "name": "Qwen4-35B-A3B with SSD streaming",
            "ram": {
              "minGiB": 9.1,
              "maxGiB": 9.1,
              "basis": "Reported peak VmHWM · 1M configured context · 16 GiB cgroup · oxe v0.5.18"
            },
            "detail": "Qwen4-35B-A3B UD-Q4_K_S + DFlash2-BF16 (strict mode, Hexagon device prefill) streaming cold experts from NVMe (86/256 resident) with 1,048,576-token configured context paged to SSD (898.32 MiB cache RAM). Verified in v0.5.18 on 12-core X Elite inside MemoryMax=13G, MemorySwapMax=0 on a 1,306-token uncached Rust prompt → 75 output tokens at 88.5 tok/s prefill and 16.1 tok/s decode (generated Rust passed 729/729 tests), leaving roughly 6.9 GiB free.",
            "evidence": {
              "label": "See the verified v0.5.18 16 GiB 1M-context measurement",
              "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md#L86-L97"
            }
          }
        ]
      },
      {
        "title": "32 GiB Snapdragon X laptops and mini PCs",
        "detail": "Flagship 35B MoE model with room for long context",
        "capacityGiB": 32,
        "models": [
          {
            "name": "Qwen4-35B-A3B",
            "ram": {
              "minGiB": 19.82,
              "maxGiB": 20.66,
              "basis": "Reported peak VmHWM · 16K context · oxe v0.5.19"
            },
            "detail": "Run the 35B MoE flagship with bit-exact strict parity across both X Elite 12c and X Plus 8c (20.66 GiB VmHWM on X Elite 12c, 19.82 GiB on X Plus 8c; 22–23 GiB at 1M SSD-paged context verified in v0.5.18). In v0.5.19 reached 239.4 strict / 261.3 peak tok/s 5.5K prefill under partial R4 residency (238/256), 43.0 strict / 58.5 :fast fresh Rust code, and 107.2 strict / 122.0 :turbo warm code edit (112.1 strict on X Plus 8c).",
            "evidence": {
              "label": "See the v0.5.19 Qwen4 dual-silicon showcase",
              "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md"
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
        "title": "35B performance on 32 GiB"
      }
    ]
  },
  "schemaVersion": 1,
  "release": "v0.5.19",
  "releaseLabel": "Measured with oxe v0.5.19",
  "sourceLabel": "View this page’s source on GitHub",
  "memoryComparison": {
    "title": "What fits in 32 GiB?",
    "context": "Total engine RAM at 1M-token context · Qwen4-35B-A3B UD-Q4_K_S · verified in oxe v0.5.18",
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
      "label": "See the v0.5.18 1M-context memory breakdown",
      "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md#L88-L96"
    }
  },
  "charts": [
    {
      "metric": "prefill",
      "title": "MiniCPM5-15B-A2.5B whole-prompt prefill (2.1K Rust)",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB · 11.9–12.2 GiB peak VmHWM",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 2,129-token uncached Rust prompt · Hexagon v73 HMX strict W8 (ub=4096) & opt-in 3-PD W4A8 MoE",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.19 strict W8 (12-core X Elite, peak 804.9 / W4A8 repeat 787.6)", "value": 773.8, "highlight": true },
        { "label": "oxe v0.5.19 strict W8 (8-core X Plus, peak 676.1 / W4A8 repeat 744.1)", "value": 636.7 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 122.7 }
      ],
      "evidence": {
        "label": "See the v0.5.19 dual-silicon showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "MiniCPM5-15B-A2.5B warm code-edit generation",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 192-token Rust refactor · ARM64 ASM Waves 1–6 + warm-edit speculative gate (100% bit-exact strict vs zero-reload :fast)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.19 :fast (12-core X Elite, zero-reload)", "value": 202.6, "highlight": true },
        { "label": "oxe v0.5.19 strict (8-core X Plus 176.7 / 12-core X Elite 172.1, bit-exact)", "value": 176.7 },
        { "label": "llama.cpp", "value": 29.1 }
      ],
      "evidence": {
        "label": "See the v0.5.19 dual-silicon showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "MiniCPM5-15B-A2.5B fresh Rust code generation",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 160-token uncached Rust LRU implementation · ARM64 ASM Waves 1–6 + DSpark (strict vs :fast vs :turbo)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.19 :turbo (12-core X Elite, zero-reload)", "value": 93.1, "highlight": true },
        { "label": "oxe v0.5.19 strict (12-core X Elite 70.5 / 8-core X Plus 70.4, bit-exact)", "value": 70.5 },
        { "label": "llama.cpp", "value": 47.8 }
      ],
      "evidence": {
        "label": "See the v0.5.19 dual-silicon showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "prefill",
      "title": "Nanbeige4.3-3B whole-prompt prefill (2.4K Rust)",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB · 7.23–7.28 GiB peak VmHWM",
      "context": "Nanbeige4.3-3B Q6_K · 2,414-token uncached Rust prompt · Hexagon v73 HMX (ub=4096)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.19 strict (12-core X Elite plain 455.0 / :fast 441.8 / strict 418.5)", "value": 455.0, "highlight": true },
        { "label": "oxe v0.5.19 strict (8-core X Plus 375.6 / :fast 393.6)", "value": 375.6 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 71.1 }
      ],
      "evidence": {
        "label": "See the v0.5.19 Nanbeige showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "Nanbeige4.3-3B warm code-edit generation",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB",
      "context": "Nanbeige4.3-3B Q6_K · 7.23–7.28 GiB VmHWM · 192-token Rust refactor · zero-reload :fast vs 100% bit-exact strict",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.19 :fast (12-core X Elite, zero-reload)", "value": 102.6, "highlight": true },
        { "label": "oxe v0.5.19 strict (12-core X Elite, 100% bit-exact)", "value": 89.3 },
        { "label": "llama.cpp", "value": 10.2 }
      ],
      "evidence": {
        "label": "See the v0.5.19 Nanbeige showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "prefill",
      "title": "Qwen4-35B-A3B whole-prompt prefill (5.5K Rust)",
      "buyerGroup": "flagship",
      "ramBadge": "32 GiB benchmark · 16 GiB streaming option",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 5,548-token uncached Rust prompt · single-wave global HMX overlap under partial R4 residency (238/256 12c, 231/256 8c; 100% cross-silicon SHA-256 parity)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.19 strict (12-core X Elite, 239.4 strict / 261.3 peak)", "value": 239.4, "highlight": true },
        { "label": "oxe v0.5.19 strict (8-core X Plus, 224.1 strict / 242.5 peak)", "value": 224.1 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 55.8 }
      ],
      "evidence": {
        "label": "See the v0.5.19 Qwen4 showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "Qwen4-35B-A3B warm code-edit generation",
      "buyerGroup": "flagship",
      "ramBadge": "32 GiB benchmark · 16 GiB streaming option",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 192-token Rust refactor · ARM64 ASM Waves 1–6 + Tree-DFlash2 + warm-edit speculative gate (100% bit-exact strict)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.19 :turbo (12-core X Elite, zero-reload)", "value": 122.0, "highlight": true },
        { "label": "oxe v0.5.19 strict (8-core X Plus 112.1 / 12-core X Elite 107.2, bit-exact)", "value": 112.1 },
        { "label": "llama.cpp", "value": 16.6 }
      ],
      "evidence": {
        "label": "See the v0.5.19 Qwen4 showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-PLUS-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "Qwen4-35B-A3B fresh Rust code generation",
      "buyerGroup": "flagship",
      "ramBadge": "32 GiB benchmark · 16 GiB streaming option",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 160-token uncached Rust LRU implementation · exact union prefill + Tree-DFlash2 (strict vs :fast)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.5.19 :fast (12-core X Elite, zero-reload)", "value": 58.5, "highlight": true },
        { "label": "oxe v0.5.19 strict (12-core X Elite, bit-exact)", "value": 43.0 },
        { "label": "llama.cpp", "value": 22.5 }
      ],
      "evidence": {
        "label": "See the v0.5.19 Qwen4 showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md"
      }
    }
  ]
}
```

## Methodology
### How we measured
All `v0.5.19` primary numbers were measured on **12-core Qualcomm Snapdragon X Elite (`X1E80100`, 32 GiB LPDDR5X unified RAM, Hexagon v73 HMX, 6-SP Adreno X1-85)** and **8-core Qualcomm Snapdragon X Plus (`X1P42100`, 32 GiB LPDDR5X-8448 unified RAM, Hexagon v73 HMX, 2-SP Adreno X1-45)** under Linux `aarch64` with SCMI MEMLAT active.

- **Matched baseline:** upstream `ggml-org/llama.cpp` (`a4b2f3b`, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` targeting `oryon-1+dotprod+i8mm`, `-t 8 -tb 8 -c 16384 -ub 2048 --jinja`) running the exact same GGUF files and canonical `v0.5.18` prompts (`git show v0.5.18:crates/server/src/workspace_sam.rs`) inside the exact same `systemd-run --user --scope -p MemorySwapMax=0` cgroup.
- **Models & settings:** `MiniCPM5-15B-A2.5B` (`Q4_K_M` + `MiniCPM5-15B-A2.5B-DSpark.gguf`), `Qwen4-35B-A3B` (`UD-Q4_K_S` + `Qwen4-35B-A3B-DFlash2-BF16.gguf`, supporting up to **1,000,000-token bit-exact NVMe-paged QSA in `868.7 MiB` KV RAM** verified in `v0.5.18`), and `Nanbeige4.3-3B` (`Q6_K` + `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`), all at `--ctx-size 16384 --oxe-npu-prefill device --spec-draft-n-max 7`, `temperature=0`, `enable_thinking=false`.
- **Correctness & operational gates (`v0.5.19`):** Every strict-mode generation matched plain autoregression by exact SHA-256 (**`21/21` `100.0%` on Snapdragon X Elite 12c** and **`20/20` `100.0%` on Snapdragon X Plus 8c**, including cross-ubatch `2048` vs `4096` and cross-silicon identical Qwen4 5.5K SHA-256, plus `18/18` full-logit 0-ULP request configurations audited in [X-ELITE-WAVE5-6-17-LIVE.md](https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/X-ELITE-WAVE5-6-17-LIVE.md)). Opt-in `:fast` and `:turbo` modes share the same resident process with **10/10 verified `:turbo` → `strict` KV taint isolation** and keep prompt prefill 100% lossless. Measured Peak `VmHWM` (`7.23–7.28 GiB` Nanbeige, `11.66–12.21 GiB` MiniCPM5, `19.82–20.66 GiB` Qwen4), median HTTP/Oxe added overhead (`1.12 ms` across 84 requests on X Elite 12c, `1.50–2.31 ms` on X Plus 8c), and settled idle CPU (`0.000%` across MiniCPM5, Nanbeige, and Qwen4 plain/ub4096).
- **Source evidence:** Full per-workload tables, raw JSON captures, SHA-256 digests, and replication commands live in [README.md](https://github.com/oxstack/oxe/blob/v0.5.19/README.md), [V0519-X-ELITE-SHOWCASE.md](https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-ELITE-SHOWCASE.md), and [V0519-X-PLUS-SHOWCASE.md](https://github.com/oxstack/oxe/blob/v0.5.19/docs/lab-notes/V0519-X-PLUS-SHOWCASE.md).

### Long-context memory
The 1M-token comparison uses Qwen4-35B-A3B `UD-Q4_K_S` with `OXE_QWEN4_NVME_KV=auto` (verified in `v0.5.18`). OXE’s 22–23 GiB is the reported engine RSS range. The `llama.cpp` ranges are estimates that include weights, KV cache, and runtime. Installed RAM also serves the OS and other applications. The 868.7 MiB figure covers OXE’s resident attention index and cache pages. The reported bit-exact check compares the SSD-paged attention path to its in-memory reference. [Memory figures and verification details](https://github.com/oxstack/oxe/blob/v0.5.18/README.md#L88-L96).

## Quickstart
### Run oxe on Snapdragon X
Install the signed `linux-aarch64` release with one line (verifies `SHA256SUMS` + Sigstore attestation, enables the `MemorySwapMax=0` loopback service on `http://127.0.0.1:8090/v1`, and publishes strict, `:fast`, and `:turbo` side by side), then activate your local Hexagon v73 DSP kernel via Qualcomm's BYO-SDK helper (`tools/setup-hexagon-npu.sh --download`):

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh
```

- [Read the setup and serving guide](SERVE.md)
- [Download the latest release](https://github.com/oxstack/oxe/releases)
- [Browse the environment & tuning reference](ENVIRONMENT.md)
