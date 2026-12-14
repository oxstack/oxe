# oxe

## Homepage
### Local AI on Snapdragon X
Run local coding and 35B MoE models on 16 GiB and 32 GiB Snapdragon X laptops and mini PCs—up to 6.3× faster than `llama.cpp` on cold code edits and up to 7.0×–9.2× faster on warm repeated-prompt edits, strictly lossless. Optimized for Omarchy Linux.

[Explore oxe](/oxe)

## Hero
### Run local AI on your Snapdragon PC
Run local models on 16 GiB and 32 GiB Snapdragon X laptops and mini PCs with one-line install and an OpenAI-compatible API. On 12-core Snapdragon X Elite, `oxe v0.6.0` hits 105.3 tok/s on cold Qwen4-35B-A3B code edits (6.3× `llama.cpp`) and up to 204.7 tok/s on warm repeated-prompt MiniCPM5-15B edits (7.0× `llama.cpp`)—100% lossless—while keeping a 1M-token context cache under 1 GiB of RAM.

- [Get started](#quickstart)
- [See the benchmarks](#benchmarks)

## Benchmarks
### Prompt and generation speed on Snapdragon X
Every chart compares `oxe v0.6.0` on 12-core Snapdragon X Elite (`X1E80100`) and 8-core Snapdragon X Plus (`X1P42100`) against upstream `llama.cpp` (`a4b2f3b`, `-DGGML_NATIVE=ON`) running the exact same GGUF files, prompts, and zero-swap cgroup (`MemorySwapMax=0`). Strict mode is the default and verified 106/106 (100%) exact SHA-256 identical to unspeculated output.

```oxe-benchmarks
{
  "hardwareTiers": {
    "title": "Choose by RAM",
    "tiers": [
      {
        "title": "16 GiB Snapdragon X laptops and mini PCs",
        "detail": "Everyday coding, 64K–256K zero-swap context, concurrent batching, and up to 1M-token streamed context",
        "capacityGiB": 16,
        "models": [
          {
            "name": "MiniCPM5-15B-A2.5B",
            "ram": {
              "minGiB": 11.13,
              "maxGiB": 13.19,
              "basis": "Reported peak VmHWM · 16K–256K configured ctx (2.1K prompt populated; excludes driver allocs) · oxe v0.6.0"
            },
            "detail": "Resident weights for daily coding on 12-core X Elite and 8-core X Plus (Q4_K_M + DSpark, strict default + :fast/:turbo, Hexagon NPU prefill, MemorySwapMax=0): in v0.6.0 reached 204.7 tok/s strictly lossless warm code edit on X Elite 12c (7.03x llama.cpp) and 176.9 on X Plus 8c, 140.0 :fast cold edit, 95.1 :turbo fresh Rust, 692.4 strict / 722.8 plain 2.1K prefill (5.64x–5.89x llama.cpp), and 111.0 tok/s aggregate 8-slot batched speculative decode (100% exact SHA-256). Validated 256K configured context (Q8_0 K / Q4_0 V, 2,129 input + 64 output populated, VmHWM excluding separate driver allocations) at 12.74–13.19 GiB with 0 KiB swap (full-window occupancy not tested).",
            "evidence": {
              "label": "See the v0.6.0 MiniCPM5 dual-silicon showcase",
              "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
            }
          },
          {
            "name": "Nanbeige4.3-3B",
            "ram": {
              "minGiB": 7.26,
              "maxGiB": 7.35,
              "basis": "Reported peak VmHWM · 16K context · oxe v0.6.0"
            },
            "detail": "Compact resident model (Q6_K + DFlash2, 16K configured context) that leaves over 8 GiB free on 16 GiB systems. In v0.6.0 on 12-core X Elite, 2.4K prefill reached 413.6 tok/s strict and 441.6 tok/s on :turbo (strict prefill arithmetic; 5.82x–6.21x llama.cpp; Wave 20 W8A8 hit 361.5 tok/s), cold code edit reached 50.7 tok/s strict, and warm code edit reached 94.2 tok/s strict (9.24x llama.cpp) and 97.2 tok/s :fast (9.53x llama.cpp).",
            "evidence": {
              "label": "See the v0.6.0 Nanbeige results",
              "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
            }
          },
          {
            "name": "Qwen4-35B-A3B with SSD streaming",
            "ram": {
              "minGiB": 9.1,
              "maxGiB": 9.1,
              "basis": "Reported peak VmHWM · 1M configured context · 16 GiB cgroup · oxe v0.5.18"
            },
            "detail": "Qwen4-35B-A3B UD-Q4_K_S + DFlash2-BF16 (strict mode, Hexagon device prefill) streaming cold experts from NVMe (86/256 resident) with 1,048,576-token configured context paged to SSD (898.32 MiB cache RAM). Verified in v0.5.18 on 12-core X Elite inside MemoryMax=13G, MemorySwapMax=0 on a 1,306-token uncached Rust prompt -> 75 output tokens at 88.5 tok/s prefill and 16.1 tok/s decode (generated Rust passed 729/729 tests), leaving roughly 6.9 GiB free.",
            "evidence": {
              "label": "See the verified v0.5.18 16 GiB 1M-context measurement",
              "url": "https://github.com/oxstack/oxe/blob/v0.5.18/README.md#L86-L97"
            }
          }
        ]
      },
      {
        "title": "32 GiB Snapdragon X laptops and mini PCs",
        "detail": "Full 256/256 resident 35B MoE flagship with 2 GiB Hexagon CMA and 1M SSD-paged context",
        "capacityGiB": 32,
        "models": [
          {
            "name": "Qwen4-35B-A3B",
            "ram": {
              "minGiB": 21.49,
              "maxGiB": 22.05,
              "basis": "Reported peak VmHWM · 16K context · 256/256 resident · oxe v0.6.0"
            },
            "detail": "Run the 35B MoE flagship with all 256/256 experts resident and 331 W8 NPU device linears enabled via 2 GiB CMA (22.05 GiB peak VmHWM on X Elite 12c, 21.49 GiB on X Plus 8c; 22–23 GiB at 1M SSD-paged context verified in v0.5.18). In v0.6.0 reached 266.8 strict / 338.0 :fast / 354.3 :turbo tok/s on 5.5K prefill (strict prefill arithmetic; 4.78x–6.35x llama.cpp), 44.3 strict / 64.1 :turbo fresh Rust, 105.3 strict / 130.8 :fast cold edit (6.34x–7.88x llama.cpp), and 137.3 strict / 145.8 :turbo warm edit (8.27x–8.78x llama.cpp).",
            "evidence": {
              "label": "See the v0.6.0 Qwen4 dual-silicon showcase",
              "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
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
  "release": "v0.6.0",
  "releaseLabel": "Measured with oxe v0.6.0",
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
      "ramBadge": "Fits in 16 GiB · 11.97–12.22 GiB peak VmHWM",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 2,129-token uncached Rust prompt · Hexagon v73 HMX strict W8 (ub=4096, cma=2G)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.6.0 strict (12-core X Elite: 692.4 strict / 722.8 plain)", "value": 692.4, "highlight": true },
        { "label": "oxe v0.6.0 strict (8-core X Plus: 562.8 strict / 684.5 plain)", "value": 562.8 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 122.7 }
      ],
      "evidence": {
        "label": "See the v0.6.0 dual-silicon showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "MiniCPM5-15B-A2.5B warm code-edit generation",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB · 7.03x llama.cpp lossless",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 192-token Rust refactor · 100% exact strict SHA-256 on both 12-core X Elite and 8-core X Plus",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.6.0 strict (12-core X Elite, 100% lossless)", "value": 204.7, "highlight": true },
        { "label": "oxe v0.6.0 strict (8-core X Plus, 100% lossless)", "value": 176.9 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 29.1 }
      ],
      "evidence": {
        "label": "See the v0.6.0 dual-silicon showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "MiniCPM5-15B-A2.5B fresh Rust code generation",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB · 11.97–12.22 GiB VmHWM (16K ctx)",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · 160-token uncached Rust LRU implementation · strict default vs zero-reload :fast and :turbo",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.6.0 :turbo (8-core X Plus 95.1 / 12-core X Elite 91.6, zero-reload)", "value": 95.1, "highlight": true },
        { "label": "oxe v0.6.0 :fast (12-core X Elite 85.7 / 8-core X Plus 83.2, zero-reload)", "value": 85.7 },
        { "label": "oxe v0.6.0 strict (8-core X Plus 67.4 / 12-core X Elite 61.4, lossless)", "value": 67.4 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 47.8 }
      ],
      "evidence": {
        "label": "See the v0.6.0 dual-silicon showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-PLUS-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "MiniCPM5-15B-A2.5B 8-slot concurrent batched decode",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB · 10.4–11.0 GiB peak VmHWM",
      "context": "MiniCPM5-15B-A2.5B Q4_K_M · B=8 simultaneous HTTP clients (aggregate tok/s incl. prefill & HTTP, 100% exact strict SHA-256 across all 30/30 slots per host)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.6.0 strict B=8 (12-core X Elite, 13.9 tok/s/slot, 100% exact)", "value": 111.0, "highlight": true },
        { "label": "oxe v0.6.0 strict B=8 (8-core X Plus, 12.7 tok/s/slot, 100% exact)", "value": 101.2 },
        { "label": "oxe v0.6.0 strict B=1 serial baseline (12-core X Elite)", "value": 55.7 }
      ],
      "evidence": {
        "label": "See the v0.6.0 HTTP batching results",
        "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "prefill",
      "title": "Nanbeige4.3-3B whole-prompt prefill (2.4K Rust)",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB · 7.26–7.35 GiB peak VmHWM",
      "context": "Nanbeige4.3-3B Q6_K · 2,414-token uncached Rust prompt · Hexagon v73 HMX Wave 20 (ub=4096)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.6.0 :turbo (12-core X Elite, strict prefill arithmetic)", "value": 441.6, "highlight": true },
        { "label": "oxe v0.6.0 strict (12-core X Elite 413.6 / 8-core X Plus 354.5)", "value": 413.6 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 71.1 }
      ],
      "evidence": {
        "label": "See the v0.6.0 Nanbeige showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "Nanbeige4.3-3B warm code-edit generation",
      "buyerGroup": "everyday",
      "ramBadge": "Fits in 16 GiB · 9.24x–9.53x llama.cpp",
      "context": "Nanbeige4.3-3B Q6_K · 7.26–7.35 GiB VmHWM · 192-token Rust refactor · zero-reload :fast vs 100% lossless strict",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.6.0 :fast (12-core X Elite, zero-reload)", "value": 97.2, "highlight": true },
        { "label": "oxe v0.6.0 strict (12-core X Elite 94.2 / 8-core X Plus 77.8, lossless)", "value": 94.2 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 10.2 }
      ],
      "evidence": {
        "label": "See the v0.6.0 Nanbeige showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "prefill",
      "title": "Qwen4-35B-A3B whole-prompt prefill (5.5K Rust)",
      "buyerGroup": "flagship",
      "ramBadge": "32 GiB benchmark · 16 GiB streaming option",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 5,548-token uncached Rust prompt · 256/256 resident experts + 331 W8 NPU linears (cma=2G, strict lossless prefill)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.6.0 :turbo (12-core X Elite, strict prefill arithmetic, 15.7 s prefill)", "value": 354.3, "highlight": true },
        { "label": "oxe v0.6.0 :fast (8-core X Plus, strict prefill arithmetic)", "value": 312.6 },
        { "label": "oxe v0.6.0 strict (12-core X Elite 266.8 / 8-core X Plus 200.6)", "value": 266.8 },
        { "label": "llama.cpp (Oryon CPU baseline, 99.5 s prefill)", "value": 55.8 }
      ],
      "evidence": {
        "label": "See the v0.6.0 Qwen4 showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "Qwen4-35B-A3B warm code-edit generation",
      "buyerGroup": "flagship",
      "ramBadge": "32 GiB benchmark · 8.27x–8.78x llama.cpp",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · 192-token Rust refactor · 256/256 resident + 2.83–3.02 ms warm snapshot reuse (0 major faults) + Tree-DFlash2 (strict vs :turbo)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.6.0 :turbo (12-core X Elite 145.8 / 8-core X Plus 130.7, zero-reload)", "value": 145.8, "highlight": true },
        { "label": "oxe v0.6.0 strict (12-core X Elite 137.3 / 8-core X Plus 122.1, lossless)", "value": 137.3 },
        { "label": "llama.cpp (Oryon CPU baseline)", "value": 16.6 }
      ],
      "evidence": {
        "label": "See the v0.6.0 Qwen4 showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
      }
    },
    {
      "metric": "decode",
      "title": "Qwen4-35B-A3B cold code-edit & fresh Rust generation",
      "buyerGroup": "flagship",
      "ramBadge": "32 GiB benchmark · 16 GiB streaming option",
      "context": "Qwen4-35B-A3B UD-Q4_K_S · uncached 192-token Rust refactor (cold edit: 105.3 strict / 130.8 :fast vs 16.6 llama.cpp) and 160-token fresh Rust LRU (44.3 strict / 64.1 :turbo vs 22.5 llama.cpp)",
      "unit": "tok/s",
      "series": [
        { "label": "oxe v0.6.0 :fast cold edit (12-core X Elite, 7.88x llama.cpp)", "value": 130.8, "highlight": true },
        { "label": "oxe v0.6.0 strict cold edit (12-core X Elite 105.3 / 8-core X Plus 92.4, lossless)", "value": 105.3 },
        { "label": "oxe v0.6.0 :turbo fresh Rust (12-core X Elite 64.1 / strict 44.3 vs 22.5 llama.cpp)", "value": 64.1 },
        { "label": "llama.cpp cold edit (Oryon CPU baseline)", "value": 16.6 }
      ],
      "evidence": {
        "label": "See the v0.6.0 Qwen4 showcase",
        "url": "https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md"
      }
    }
  ]
}
```

## Methodology
### How we measured
All `v0.6.0` primary numbers were measured on clean-boot **12-core Qualcomm Snapdragon X Elite (`X1E80100`, 32 GiB LPDDR5X unified RAM, Hexagon v73 HMX Wave 20, `cma=2G`)** and **8-core Qualcomm Snapdragon X Plus (`X1P42100`, 32 GiB LPDDR5X unified RAM, Hexagon v73 HMX Wave 20, `cma=2G`)** under Linux `aarch64` with SCMI MEMLAT active.

- **Matched baseline:** upstream `ggml-org/llama.cpp` (`a4b2f3b`, `-DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON` targeting `oryon-1+dotprod+i8mm`, `-t 8 -tb 8 -c 16384 -ub 2048 --jinja`) running the exact same GGUF files and canonical `v0.5.18` prompts (`git show v0.5.18:crates/server/src/workspace_sam.rs`) inside the exact same `systemd-run --user --scope -p MemorySwapMax=0` cgroup.
- **Models & settings:** `MiniCPM5-15B-A2.5B` (`Q4_K_M` + `MiniCPM5-15B-A2.5B-DSpark.gguf`), `Qwen4-35B-A3B` (`UD-Q4_K_S` + `Qwen4-35B-A3B-DFlash2-BF16.gguf`, supporting up to **1,000,000-token bit-exact NVMe-paged QSA in `868.7 MiB` KV RAM** verified in `v0.5.18`), and `Nanbeige4.3-3B` (`Q6_K` + `Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf`), all at `--ctx-size 16384 --oxe-npu-prefill device --spec-draft-n-max 7`, `temperature=0`, `enable_thinking=false` (plus `MiniCPM5` configured `64K`/`128K`/`256K` `--oxe-kv-quant q4_0` capacity checks and `B=1,2,4,8` concurrent HTTP speculative batching).
- **Correctness & operational gates (`v0.6.0`):** Every strict-mode greedy response matched plain autoregression byte-for-byte by exact SHA-256 across **106/106 (`100.0%`) checks** (**`53/53` on Snapdragon X Elite 12c** and **`53/53` on Snapdragon X Plus 8c**: `20/20` single-slot + `30/30` batched HTTP slots + `3/3` W8A8 each). Opt-in `:fast` and `:turbo` modes share the same resident process with zero reload, keep prompt prefill 100% lossless, and isolate relaxed KV behind `fast_taint_pos`. Measured Peak `VmHWM` (`7.26–7.35 GiB` Nanbeige, `11.97–12.22 GiB` MiniCPM5 16K / `12.74–13.19 GiB` 256K `Q8_0/Q4_0`, `21.49–22.05 GiB` Qwen4 256/256 resident), `0 KiB` swap across all 33 benchmark scopes, median HTTP/Oxe added overhead (`1.084 ms` on X Elite 12c, `1.148 ms` on X Plus 8c), and `0.000%` idle CPU over 10 seconds on unloaded `oxe.service`, loaded `MiniCPM5`, and loaded `Nanbeige` (`0.2%–0.3%` on loaded `Qwen4`) with 100% CMA recovery on both hosts.
- **Source evidence:** Full per-workload tables, raw JSON captures, SHA-256 digests, and replication commands live in [README.md](https://github.com/oxstack/oxe/blob/v0.6.0/README.md), [V060-X-ELITE-SHOWCASE.md](https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-ELITE-SHOWCASE.md), and [V060-X-PLUS-SHOWCASE.md](https://github.com/oxstack/oxe/blob/v0.6.0/docs/lab-notes/V060-X-PLUS-SHOWCASE.md).

### Long-context memory
The 1M-token comparison uses Qwen4-35B-A3B `UD-Q4_K_S` with `OXE_QWEN4_NVME_KV=auto` (verified in `v0.5.18`). OXE’s 22–23 GiB is the reported engine RSS range. The `llama.cpp` ranges are estimates that include weights, KV cache, and runtime. Installed RAM also serves the OS and other applications. The 868.7 MiB figure covers OXE’s resident attention index and cache pages. The reported bit-exact check compares the SSD-paged attention path to its in-memory reference. [Memory figures and verification details](https://github.com/oxstack/oxe/blob/v0.5.18/README.md#L88-L96).

## Quickstart
### Run oxe on Snapdragon X
Install the signed `linux-aarch64` release with one line (verifies `SHA256SUMS` + Sigstore attestation, enables the `MemorySwapMax=0` loopback service on `http://127.0.0.1:8090/v1`, and publishes strict, `:fast`, and `:turbo` side by side):

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh
```

Optional 2-step boost for the 45 TOPS Hexagon v73 HMX NPU and full 256/256 Qwen4 residency on 32 GiB Omarchy Linux:

```sh
tools/setup-hexagon-npu.sh --download
sudo omarchy-boot-cmdline set oxe-cma cma=2G@0x0-0x1000000000 && sudo omarchy-boot-rebuild
```

- [Read the setup and serving guide](SERVE.md)
- [Download the latest release](https://github.com/oxstack/oxe/releases)
- [Browse the environment & tuning reference](ENVIRONMENT.md)
