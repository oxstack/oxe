# oxe

## Homepage
### Edit code on your own machine
Run a local coding assistant on Snapdragon X Linux, Apple M4 Pro with macOS or Apple M2 with Omarchy Linux. On X Elite, MiniCPM5 decoded a repeated 192-token edit at **194.92 tok/s** with all 983 input tokens cached. Use **Home Fleet** to connect machines over `oxe://` and try experimental **Shared Prefill**. With **OXE Arcade** in v0.8.0, launch Claude Code or Codex with one click on Linux or Apple Silicon macOS.

[Compare results and install oxe](/oxe)

## Hero
### Run a local coding assistant
On Snapdragon X Elite Linux, MiniCPM5 decoded 192 tokens at **194.92 tok/s** on a repeated edit with 983 cached tokens. Run `oxe use claude` or `oxe use codex` to connect your coding tool to a local model.

**OXE Arcade** ships in v0.8.0 for Linux and Apple Silicon macOS. Choose **Use in Claude Code** or **Use in Codex**, try **Playground** (Chat · Talk · Create), or pair computers in **Home Fleet** without using the command line.

**Home Fleet** connects machines over `oxe://`. iroh 1.7.0 prefers hybrid post-quantum key exchange. Experimental **Shared Prefill** streams KV data back while the worker processes the prompt.

- [Install oxe](#quickstart)
- [Compare hardware](#benchmarks)

## Benchmarks
### Find your chip
Compare **oxe strict** with **oxe plain** on Snapdragon and historical **llama.cpp** runs on Apple. Cold edits start fresh. Warm edits repeat the prompt. Prefill covers the whole uncached input. Higher is faster. [How we measured](#methodology)

```oxe-benchmarks
{
  "hardwareTiers": {
    "title": "Choose a model for your RAM",
    "tiers": [
      {
        "title": "16 GiB · Apple M2 on Linux",
        "detail": "Start with Nanbeige. MiniCPM5 repeatedly read weights from disk on this busy desktop.",
        "capacityGiB": 16,
        "models": [
          {
            "name": "Nanbeige4.3-3B",
            "ram": {
              "minGiB": 5.61,
              "maxGiB": 5.61,
              "basis": "v0.8.0 candidate · peak server VmHWM across chat and 4K prefill. Evicted pages excluded."
            },
            "detail": "Q6_K + DFlash2 · smaller working set",
            "evidence": {
              "label": "View memory measurements",
              "url": "https://github.com/oxstack/oxe/blob/dab835d62b4a08766f93c87655c4843d9d03f3f4/docs/lab-notes/V080-BENCH-M2-LINUX.json"
            }
          },
          {
            "name": "MiniCPM5-15B-A2.5B",
            "ram": {
              "minGiB": 8.24,
              "maxGiB": 8.24,
              "basis": "v0.8.0 candidate · peak server VmHWM across chat and 4K prefill. Evicted pages excluded."
            },
            "detail": "Q4_K_M + DSpark · general coding",
            "evidence": {
              "label": "View memory measurements",
              "url": "https://github.com/oxstack/oxe/blob/dab835d62b4a08766f93c87655c4843d9d03f3f4/docs/lab-notes/V080-BENCH-M2-LINUX.json"
            }
          }
        ]
      },
      {
        "title": "32 GiB · Snapdragon X Elite",
        "detail": "Allow extra room for the OS and separate Hexagon allocations.",
        "capacityGiB": 32,
        "models": [
          {
            "name": "Qwen4-35B-A3B",
            "ram": {
              "minGiB": 21.79,
              "maxGiB": 21.79,
              "basis": "v0.8.0 candidate · peak server VmHWM across chat and 4K–32K prefill. Separate DSP allocations excluded."
            },
            "detail": "UD-Q4_K_S + built-in MTP · Hexagon prefill",
            "evidence": {
              "label": "View memory measurements",
              "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json"
            }
          }
        ]
      }
    ],
    "groups": [
      {
        "id": "elite",
        "title": "Snapdragon X Elite · Linux",
        "detail": "12 cores · Hexagon v73. Qwen4 kept all 256 experts per layer resident for chat.",
        "intent": "Edit code with a 35B model"
      },
      {
        "id": "plus",
        "title": "Snapdragon X Plus · Linux",
        "detail": "8 cores · Hexagon v73. Qwen4 kept 223, 224 and 229 of 256 experts per layer resident. Other experts may require storage reads.",
        "intent": "Compare coding workloads on eight cores"
      },
      {
        "id": "m4",
        "title": "Apple M4 Pro · macOS",
        "detail": "Metal · oxe v0.8.0 preview vs llama.cpp from v0.7.0. Separate runs. Qwen4 warm prefill uses the 40-layer Metal chain.",
        "intent": "Compare long prompts and cached edits"
      },
      {
        "id": "m2",
        "title": "Apple M2 · Linux",
        "detail": "Omarchy CPU · oxe v0.8.0 preview (64 output tokens) vs llama.cpp from v0.7.2 (192). Separate runs. MiniCPM5 repeatedly read weights from disk.",
        "intent": "Code within 16 GiB"
      }
    ]
  },
  "schemaVersion": 1,
  "release": "v0.8.0",
  "releaseLabel": "oxe v0.8.0 · release candidate measurements · strict LLMs",
  "sourceLabel": "View the data behind this page",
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
      "detail": "All 256 experts stay resident. The attention index and hot pages stay in RAM while NVMe holds cold pages. Swap usage was 0 B. Paged attention matched its in-memory reference bit for bit. The 1M figure describes configured capacity.",
      "fp16GiB": 19.7
    },
    "evidence": {
      "label": "See the v0.5.18 1M-context memory breakdown",
      "url": "https://github.com/oxstack/oxe/blob/b019b8c8db4b0bbfcad5f2d2afaafa4f710d8d26/README.md#L88-L96"
    }
  },
  "charts": [
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · edit prefill",
      "context": "985 → 192 · UD-Q4_K_S",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 267.04,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 281.77
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · cold edit",
      "context": "985 → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 81.92,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 30.57
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · warm edit",
      "context": "985 → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 119.3,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 30.79
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · edit prefill",
      "context": "983 → 192 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 644.84,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 641.51
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · cold edit",
      "context": "983 → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 60.55,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 48.32
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · warm edit",
      "context": "983 → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 194.92,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 49.18
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · edit prefill",
      "context": "1,066 → 192 · Q6_K",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 281.47,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 219.14
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · cold edit",
      "context": "1,066 → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 26.44,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 14.52
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · warm edit",
      "context": "1,066 → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 72.49,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 14.95
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · edit prefill",
      "context": "985 → 192 · UD-Q4_K_S",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 153.27,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 188.83
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · cold edit",
      "context": "985 → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 36.48,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 28.53
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · warm edit",
      "context": "985 → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 66.5,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 30.24
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · edit prefill",
      "context": "983 → 192 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 629.67,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 652.47
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · cold edit",
      "context": "983 → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 68.92,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 50.23
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · warm edit",
      "context": "983 → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 187.76,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 49.53
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · edit prefill",
      "context": "1,066 → 192 · Q6_K",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 337.81,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 362.05
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · cold edit",
      "context": "1,066 → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 44.5,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 15.16
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · warm edit",
      "context": "1,066 → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 83.0,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 15.93
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · 4K prefill",
      "context": "4,096 fresh → 64 · UD-Q4_K_S",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 177.21,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 218.34
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · 16K prefill",
      "context": "16,384 fresh → 64 · UD-Q4_K_S",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 200.79,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 224.24
        }
      ],
      "evidence": {
        "label": "v0.8.0 · strict and plain",
        "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 · warm prefill",
      "context": "5,548 fresh → 64 · UD-Q4_K_S",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 609.2,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 531.36
        }
      ],
      "evidence": {
        "label": "v0.7.0 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 · cold edit",
      "context": "985 → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 139.27,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 43.07
        }
      ],
      "evidence": {
        "label": "v0.7.0 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 · warm edit",
      "context": "985 → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 156.65,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 42.85
        }
      ],
      "evidence": {
        "label": "v0.7.0 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5 · edit prefill",
      "context": "983 → 192 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 864.86,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 933.8
        }
      ],
      "evidence": {
        "label": "v0.7.0 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5 · cold edit",
      "context": "983 → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 130.81,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 93.62
        }
      ],
      "evidence": {
        "label": "v0.7.0 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5 · warm edit",
      "context": "983 → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 203.48,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 93.1
        }
      ],
      "evidence": {
        "label": "v0.7.0 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Nanbeige · edit prefill",
      "context": "1,066 → 192 · Q6_K",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 367.21,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 370.95
        }
      ],
      "evidence": {
        "label": "v0.7.0 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Nanbeige · cold edit",
      "context": "1,066 → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 48.56,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 35.12
        }
      ],
      "evidence": {
        "label": "v0.7.0 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Nanbeige · warm edit",
      "context": "1,066 → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 84.26,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 35.12
        }
      ],
      "evidence": {
        "label": "v0.7.0 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 · edit prefill",
      "context": "983 → 64 vs 192 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 32.46,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 28.82
        }
      ],
      "evidence": {
        "label": "v0.7.2 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.json"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 · cold edit",
      "context": "983 → 64 vs 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 4.53,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 9.19
        }
      ],
      "evidence": {
        "label": "v0.7.2 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.json"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 · warm edit",
      "context": "983 → 64 vs 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 17.52,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 8.71
        }
      ],
      "evidence": {
        "label": "v0.7.2 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.json"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige · edit prefill",
      "context": "1,066 → 64 vs 192 · Q6_K",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 65.79,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 32.71
        }
      ],
      "evidence": {
        "label": "v0.7.2 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.json"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige · cold edit",
      "context": "1,066 → 64 vs 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 10.07,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 5.05
        }
      ],
      "evidence": {
        "label": "v0.7.2 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.json"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige · warm edit",
      "context": "1,066 → 64 vs 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 27.29,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 5.06
        }
      ],
      "evidence": {
        "label": "v0.7.2 · llama.cpp baseline",
        "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.json"
      }
    }
  ],
  "highlights": [
    {
      "value": "194.92",
      "unit": "tok/s",
      "label": "Snapdragon X Elite · MiniCPM5",
      "context": "Warm edit · 983 cached → 192",
      "url": "https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.md"
    },
    {
      "value": "187.76",
      "unit": "tok/s",
      "label": "Snapdragon X Plus · MiniCPM5",
      "context": "Warm edit · 983 cached → 192",
      "url": "https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.md"
    },
    {
      "value": "609.2",
      "unit": "tok/s",
      "label": "Apple M4 Pro · Qwen4",
      "context": "Warm prefill · 5,548 fresh tokens",
      "url": "https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-SWEEP-M4-PRO.md"
    },
    {
      "value": "27.29",
      "unit": "tok/s",
      "label": "Apple M2 · Nanbeige",
      "context": "Warm edit · 1,066 cached → 64",
      "url": "https://github.com/oxstack/oxe/blob/dab835d62b4a08766f93c87655c4843d9d03f3f4/docs/lab-notes/V080-BENCH-M2-LINUX.md"
    }
  ],
  "handoff": {
    "title": "Earlier chat-to-image handoff",
    "detail": "Historical X Plus test at 256×256. See the X Elite receipt for separate v0.8.0 image checks.",
    "steps": [
      [
        "Qwen4 active",
        "17.369 GiB",
        "Chat process RSS"
      ],
      [
        "Deep sleep",
        "0.997 GiB",
        "1,435.01 ms to sleep"
      ],
      [
        "FLUX.2",
        "19.48 s",
        "Image HTTP including sleep"
      ],
      [
        "Qwen4 resumes",
        "39/39",
        "Live positions · 1,927.09 ms wake admission"
      ]
    ],
    "url": "https://github.com/oxstack/oxe/blob/23cf397a257f3be137d6a7fd8fc401727914c9f6/docs/lab-notes/WAVE-HMX-IMAGE-10X.md"
  },
  "platforms": [
    "Snapdragon X Elite · Linux",
    "Snapdragon X Plus · Linux",
    "Apple M4 Pro · macOS",
    "Apple M2 · Linux"
  ],
  "verification": "202/202 strict greedy SHA-256 checks · X Elite 43 · X Plus 48 · M4 Pro 63 including six replays · M2 48"
}
```

## Methodology
### How we measured
Snapdragon pairs three strict runs (median) with one plain run without speculation. The Apple charts pair strict medians with single historical llama.cpp runs from [v0.7.0 on M4 Pro](https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V070-APPLE-M4-PRO-VS-LLAMACPP.json) and [v0.7.2 on M2 Linux](https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.json). These are cross-release comparisons. M4 Pro used pretokenized requests for the release sweep and chat for llama.cpp. M2 generated 64 tokens with oxe and 192 with llama.cpp. Warm edits reused the full prompt in oxe and all but one to four tokens in llama.cpp. Compare decode rates separately from total response time.

The v0.8.0 candidate used [ff74bc3](https://github.com/oxstack/oxe/commit/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087) before the version bump. M2 reported the previous package version. The other three builds used the release stamp.

**202/202 strict greedy SHA-256 parity checks passed** across the four chips. X Elite matched 43/43 and X Plus 48/48. M4 Pro matched 48 GGUF and nine MLX requests against plain decoding, plus three cold-start Metal token replays and three streamed MLX text replays. M2 matched 24 default and 24 loaded H14 cases against the corresponding plain controls. Linux benchmark scopes recorded **0 B peak swap** under `MemorySwapMax=0`. Other processes used swap.

In the tables below, rates are medians of three runs in tok/s. Prefill covers the whole uncached edit prompt. Cold and warm decode measure sustained generation on the first edit and its fully cached repeat. Snapdragon used Hexagon v73 prefill. M4 Pro received token IDs directly. M2 used one CPU server per configuration for three passes. Peak GiB is maximum process RSS across the measured workload and excludes separate DSP allocations.

Qwen4-35B-A3B UD-Q4_K_S uses built-in MTP and SAM, MiniCPM5-15B-A2.5B Q4_K_M uses DSpark and Nanbeige4.3-3B Q6_K uses DFlash2 Q4_K_M. Prose and code inputs respectively used 44/53, 32/44 and 54/65 tokens. Output limits were 128 for prose and 160 for code, or 64 for both on M2. Sampled prose used 128 tokens on Snapdragon, 48 on M4 Pro and 64 on M2. It measures speed only.

Median loopback HTTP time beyond server prefill and decode was 1.44 ms on X Elite, 1.142–1.397 ms by model on X Plus and 0.99 ms on M4 Pro. These nonstreaming measurements include client work and exclude proxy overhead. M4 Pro also excludes tokenization. Idle CPU samples were zero on X Plus, M4 Pro and M2. On X Elite, Qwen4 used two CPU ticks in five seconds and the other models used zero.

Response hashes check the measured outputs. Separate **0-ULP** tests compared finite FP32 logits against unsharded references for the [scalar mesh decoder (109,440/109,440)](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/lab-notes/V080-CREATIVE-SHARED-INFERENCE-MVP.md), [MLX shards (58,799,232 per configuration)](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/lab-notes/V080-MESH-REAL-MODEL-SHARDING.md), [GGUF shards (418,043,904)](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/lab-notes/V080-MESH-GGUF-SHARDING.md) and [streaming and batch KV handoff (103,403,520)](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/lab-notes/V080-MESH-STREAMING-KV-HANDOFF.md).

#### Snapdragon X Elite · Linux · 32 GiB

12 cores · Hexagon v73. Qwen4 kept all 256 experts per layer resident for chat. [Protocol](https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.md) · [Raw timings and hashes](https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.json)

| Model | Edit in → out | Prefill | Cold decode | Warm decode | Prose | Code | Prose T=0.6 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | 985 → 192 | 267.04 | 81.92 | 119.30 | 40.38 | 47.90 | 40.13 | 21.79 |
| MiniCPM5 | 983 → 192 | 644.84 | 60.55 | 194.92 | 54.75 | 65.25 | 49.01 | 11.17 |
| Nanbeige | 1,066 → 192 | 281.47 | 26.44 | 72.49 | 26.30 | 21.19 | 19.22 | 7.48 |

#### Snapdragon X Plus · Linux · 32 GiB

8 cores · Hexagon v73. Qwen4 kept 223, 224 and 229 of 256 experts per layer resident. Other experts may require storage reads. [Protocol](https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.md) · [Raw timings and hashes](https://github.com/oxstack/oxe/blob/eb2f5070e3863a4a893ab2f6372ace4af09b1c8e/docs/lab-notes/V080-BENCH-X-PLUS.json)

| Model | Edit in → out | Prefill | Cold decode | Warm decode | Prose | Code | Prose T=0.6 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | 985 → 192 | 153.27 | 36.48 | 66.50 | 30.44 | 28.49 | 26.31 | 19.86 |
| MiniCPM5 | 983 → 192 | 629.67 | 68.92 | 187.76 | 58.13 | 67.14 | 54.13 | 10.84 |
| Nanbeige | 1,066 → 192 | 337.81 | 44.50 | 83.00 | 28.54 | 24.21 | 23.97 | 7.21 |

Qwen4 processed 4,096 and 16,384 uncached tokens at **177.21** and **200.79 tok/s** respectively on X Plus, with 64 output tokens each.

#### Apple M4 Pro · macOS · 48 GiB

**Qwen4 warm prefill reached [609.2 tok/s](https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-SWEEP-M4-PRO.md)** on 5,548 uncached tokens through the 40-layer Metal chain. The [native MTP sweep](https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-SWEEP-M4-PRO.json) used three passes with 64 output tokens each. The median includes the entire prompt after server prewarm.

Automatic Metal · pretokenized GGUF requests. Peak RSS includes weight packing. [Protocol](https://github.com/oxstack/oxe/blob/11dfaf04cbbd576764fb7dd88dbfaa7c8d8a961c/docs/lab-notes/V080-BENCH-M4-PRO.md) · [Raw timings and hashes](https://github.com/oxstack/oxe/blob/11dfaf04cbbd576764fb7dd88dbfaa7c8d8a961c/docs/lab-notes/V080-BENCH-M4-PRO.json)

| Model | Edit in → out | Prefill | Cold decode | Warm decode | Prose | Code | Prose T=0.6 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen4 | 985 → 192 | 441.45 | 139.27 | 156.65 | 65.48 | 66.96 | 70.57 | 19.56 |
| MiniCPM5 | 983 → 192 | 864.86 | 130.81 | 203.48 | 112.89 | 114.30 | 78.40 | 17.02 |
| Nanbeige | 1,066 → 192 | 367.21 | 48.56 | 84.26 | 37.32 | 35.67 | 47.28 | 6.98 |

In the separate release sweep, Qwen4 measured **346.8 tok/s** on the cold first request (4K, 4,096 tokens, including first-use work) and **390.2 tok/s** on the mixed-tail run (16K, 16,384 tokens, starting with 4,096 on Metal). Both prompts were uncached and generated 64 tokens each. With `OXE_METAL=on`, Qwen2.5-3B-Instruct-4bit MLX with SAM decoded a 278 → 128 copy task at **130.97 tok/s**. SAM slowed short prose and long-input decode versus plain MLX.

**v0.9.0 development update — default-on Metal Qwen4 decode and verification:** Eligible fully resident Qwen4-35B-A3B models (`UD-Q4_K_S`, 256/256 experts, Q8 KV, context 18,432, ubatch 2,048, native MTP depth 3, pretokenized requests) now run strict Metal steps by default on Apple Silicon (`OXE_METAL_QWEN_STEP=0` restores CPU steps with Metal prefill). In three-run interleaved A/B medians on M4 Pro, default Metal beat CPU steps on Prose (**68.31** vs 66.06 tok/s, +3.41%), Code (**71.91** vs 68.46 tok/s, +5.04%), Cold Edit (**104.21** vs 70.40 tok/s, +48.02%), Sampled T=0.6 (**79.83** vs 66.25 tok/s, +20.50%), 16K prefill wall (**39.89 s** vs 40.09 s, 425.12 vs 420.36 tok/s), and 4K prefill rate (**620.65** vs 619.48 tok/s), while lowering median peak RSS from **21.30 to 19.04 GiB** at **0.00% median idle CPU**. Trade-offs: Warm Edit trailed CPU by 1.47% (**141.43** vs 143.54 tok/s) and 4K total wall time trailed by 1.84% (8.16 s vs 8.02 s). All 42 benchmark streams and 14 post-promotion streams matched their respective plain oracles; teacher-forced comparison matched `llama.cpp` Metal **64/64** top-1 with **0.001506** decode KL (and 0.003108 vs 0.003568 all-64 KL against independent FP32). These v0.9.0 development measurements are separate from the historical v0.8.0 preview table above. [Wave 14A lab note](https://github.com/oxstack/oxe/blob/f8648b75a985121c3c112dc6a05ebd9fd00f2ae0/docs/lab-notes/V090-WAVE14A-METAL-DEFAULT-CROWN.md) · [Raw results and hashes](https://github.com/oxstack/oxe/blob/f8648b75a985121c3c112dc6a05ebd9fd00f2ae0/docs/lab-notes/V090-WAVE14A-METAL-DEFAULT-CROWN.json)

#### Apple M2 · Linux · 16 GiB

Omarchy · CPU. MiniCPM5 incurred millions of major page faults. Evicted weights can return from disk even with swap disabled. [Protocol](https://github.com/oxstack/oxe/blob/dab835d62b4a08766f93c87655c4843d9d03f3f4/docs/lab-notes/V080-BENCH-M2-LINUX.md) · [Raw timings and hashes](https://github.com/oxstack/oxe/blob/dab835d62b4a08766f93c87655c4843d9d03f3f4/docs/lab-notes/V080-BENCH-M2-LINUX.json)

| Model | Edit in → out | Prefill | Cold decode | Warm decode | Prose | Code | Prose T=0.6 | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 | 983 → 64 | 32.46 | 4.53 | 17.52 | 4.47 | 7.74 | 5.53 | 8.24 |
| Nanbeige | 1,066 → 64 | 65.79 | 10.07 | 27.29 | 16.28 | 13.00 | 19.07 | 5.61 |

With H14 loaded, MiniCPM5 code decode reached **6.51 tok/s**. Nanbeige needed file-backed weights for H14 and reached **11.51 tok/s** versus **14.34** with file-backed CPU drafting. The release sweep did not benchmark Vulkan.

#### What’s new in v0.8.0

- **[Local coding](https://github.com/oxstack/oxe/blob/378d3080116341f27cac091e72476c787ef80723/docs/SERVE.md#use-claude-code-or-codex-locally)** · Start `oxe serve`, then run `oxe use claude` or `oxe use codex`. The launcher selects a strict local model for that client process only.
- **[OXE Arcade](https://github.com/oxstack/oxe/blob/90a56a005b1a6372397a23efba6dfc2288460881/apps/oxe-arcade/README.md)** ships in v0.8.0 as a native GPUI desktop app for Linux and Apple Silicon macOS. Choose **Use in Claude Code** or **Use in Codex** with one click, try **Playground** (Chat · Talk · Create), or pair computers in **Home Fleet** without a terminal. You can run the engine in the background at login.
  - **Linux** supports Wayland, including Omarchy. Arcade uses `oxe update` to update the engine.
  - **Apple Silicon macOS** · Open the signed, notarized and stapled `.dmg` and drag Arcade to Applications. In Settings, click **Install 'oxe' in Terminal** to add `oxe` to your PATH. Arcade checks for updates automatically. Choose **Install & Restart** to verify and install the update.
- **Qwen4-35B-A3B** drafts with its own `blk.40` native MTP head and widened SAM. The default uses one checkpoint (two GGUF shards) and skips the 3.5 GB DFlash2 download. In earlier controlled sweeps, native drafting beat DFlash2 on [four of five X Elite decode medians](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-SWEEP-X-ELITE.md). On M4 Pro, [warm prefill reached **609.2 tok/s**](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/lab-notes/V080-QWEN4-NATIVE-MTP-SAM-SWEEP-M4-PRO.md) on 5,548 fresh tokens through the 40-layer Metal chain, up 52.3% over the earlier native build.
- **Release archives** pair Zero-SDK Open-LLVM Hexagon v73 on `linux-aarch64` with [Apple Developer ID signing and notarization](https://github.com/oxstack/oxe/issues/198) on `darwin-aarch64`. Both use Sigstore attestations for SLSA build provenance.
- **[Home Fleet](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/CLUSTER.md)** connects machines over `oxe://` with automatic Helsinki relay enrollment. iroh 1.7.0 prefers hybrid post-quantum `X25519MLKEM768`. Experimental **Shared Prefill** streams KV data back while the worker processes the prompt. [Streaming versus batch handoff](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/lab-notes/V080-MESH-STREAMING-KV-HANDOFF.md) reduced exposed fetch wait by 92.9%–98.4% at 2K–8K on emulated links on one X Elite. Total time sometimes rose.
- **Sampling and model support** include unified lossless rejection sampling at T > 0, Qwen3.8-Flash-Next readiness with `blk.48` MTP, opt-in MLX-4bit on Metal (`OXE_METAL=on`), a [persistent M4 Core ML W8 cache](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/lab-notes/V080-M4-ANE-PERSISTENT-IMAGE-FFN.md) for experimental image projections and experimental [M2 Linux H14 ANE drafting and Honeykrisp Vulkan](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/lab-notes/V080-M2-ANE-AND-VULKAN-FUSION.md).

#### Generate images on Snapdragon X Linux

FLUX.2 Klein and Ideogram 4.6 default to `:fast`. Choose `:turbo` for speed or `:strict` for reference rendering. Accelerated modes can change pixels. The [X Elite image checks](https://github.com/oxstack/oxe/blob/7e7028569e4eba532e97a19b812963df3762b102/docs/lab-notes/V080-BENCH-X-ELITE.md#image-sanity-checks) used one 512×512 request per mode at seed 7. The strict Ideogram request was cancelled. [Image setup](https://github.com/oxstack/oxe/blob/ff74bc36b5f5317011fa4bbc28d2b5c160bc0087/docs/IMAGES.md#register-and-serve)

## Quickstart
### Install oxe and a model
Use `oxe pull auto` to register a model and any required drafter, then `oxe run auto` to chat. Run `oxe start --check` to probe hardware and time a short reply. The `oxe serve` router handles concurrent requests and supports native Anthropic `/v1/messages` alongside OpenAI routes. Universal GGUF expands architecture support. Compatible Hugging Face safetensors and MLX-4bit checkpoints can also load from local directories.

For v0.8.0, install GitHub CLI with `gh attestation verify`. The installer verifies the latest stable archive and chooses a model for your RAM.

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh -s -- --with-model auto
oxe doctor
curl -fsS http://127.0.0.1:8090/v1/models
```

Automatic selection starts with Nanbeige at 8 GiB, MiniCPM5 at 15 GiB and Qwen4 at 30 GiB. [Check disk requirements](../README.md#models--companion-drafters). Use the base ID returned by the listener for strict chat. For example, on the Qwen4 preset run

```sh
curl -fsS http://127.0.0.1:8090/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4","temperature":0,"messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```

- **Snapdragon X Elite and X Plus · Linux arm64** — The Open-LLVM Hexagon v73 build needs no Qualcomm SDK. The device still needs firmware, the matching shell and FastRPC.
- **Apple Silicon · macOS 15+ arm64** — The archive runs without Homebrew dependencies. [Mac requirements](../README.md#macos-arm64)
- **Apple Silicon · Linux** — [Linux preview and setup](../README.md#apple-silicon-linux-preview)

#### Update or try the preview

Run `oxe update --check` to check or `oxe update` to install. Service installs check for idle updates every six hours unless you pass `--no-auto-update`. For the [signed rolling build](https://github.com/oxstack/oxe/releases/tag/dev), append `--channel dev` to the installer command or run `oxe update --channel dev`. Return with `oxe update --channel stable`.

#### Give Qwen4 a separate 1M-token context

On Linux with an NVMe SSD, add `long_ctx_1m = true` under `[models.qwen4]` in `~/.config/oxe/models.toml`, before the allocation budget table. Free port 8090 by stopping the standalone service or install with `--no-service`. Start or restart `oxe serve` and select `qwen4:1m`. The separate strict worker pages cold KV to SSD and leaves the base window unchanged. [Context setup](SERVE.md#optional-1m-token-context)

#### Add images and audio

[Register image manifests](IMAGES.md) for generation and edits. The same listener supports experimental Fish speech and realtime sessions. Transcription accepts fixtures only. [Audio setup](SERVE.md#audio-preview-in-v071) · [Serving guide](SERVE.md) · [Build from source](../README.md#build-from-source)
