# oxe

## Homepage
### Code and create locally
Run models on Snapdragon X Linux or Apple Silicon with macOS or Linux. In the M4 Pro preview, oxe strict processed a 3,942-token MiniCPM5 prompt at **984.1 tok/s** versus **836.5 tok/s** for llama.cpp Metal.

[Explore oxe](/oxe)

## Hero
### Edit code on your own hardware
Run local AI on Snapdragon X Linux and Apple Silicon with macOS or Linux. In the M4 Pro preview, oxe strict processed a 3,942-token MiniCPM5 prompt at **984.1 tok/s** versus **836.5 tok/s** for llama.cpp Metal.

- [Get started](#quickstart)
- [Compare hardware](#benchmarks)

## Benchmarks
### Find your chip
Compare whole-prompt prefill and decode in tokens per second. Higher is faster. Strict is lossless by default. The optional fast and turbo modes can change text. [How we measured](#methodology)

```oxe-benchmarks
{
  "hardwareTiers": {
    "title": "Choose a model for your RAM",
    "tiers": [
      {
        "title": "16 GiB · Apple M2 on Linux",
        "detail": "Start with a resident coding model. Leave room for your editor and OS.",
        "capacityGiB": 16,
        "models": [
          {
            "name": "MiniCPM5-15B-A2.5B",
            "ram": {
              "minGiB": 10.55,
              "maxGiB": 10.55,
              "basis": "v0.7.0 peak process VmHWM · 16K context · serial summaries, prose and edits across draft modes. Excludes external driver allocations."
            },
            "detail": "Q4_K_M + DSpark · general coding",
            "evidence": {
              "label": "View memory measurements",
              "url": "https://github.com/oxstack/oxe/blob/c7e7a052e8bf6566fa31cfad291bd5730182a2db/docs/lab-notes/V070-APPLE-M2-VS-LLAMACPP.md"
            }
          },
          {
            "name": "Nanbeige4.3-3B",
            "ram": {
              "minGiB": 6.2,
              "maxGiB": 6.2,
              "basis": "v0.7.0 peak process VmHWM · 16K context · serial summaries, prose and edits across draft modes. Excludes external driver allocations."
            },
            "detail": "Q6_K + DFlash2 · smaller working set",
            "evidence": {
              "label": "View memory measurements",
              "url": "https://github.com/oxstack/oxe/blob/c7e7a052e8bf6566fa31cfad291bd5730182a2db/docs/lab-notes/V070-APPLE-M2-VS-LLAMACPP.md"
            }
          }
        ]
      },
      {
        "title": "32 GiB · Snapdragon X Elite",
        "detail": "Keep all 256 Qwen4 experts resident with 2 GiB CMA.",
        "capacityGiB": 32,
        "models": [
          {
            "name": "Qwen4-35B-A3B",
            "ram": {
              "minGiB": 20.79,
              "maxGiB": 20.79,
              "basis": "v0.7.1 preview peak process VmHWM · 16K context · serial summary, prose, code and edits with DFlash2. Excludes external driver allocations."
            },
            "detail": "UD-Q4_K_S + DFlash2 BF16 · device prefill",
            "evidence": {
              "label": "View memory measurements",
              "url": "https://github.com/oxstack/oxe/blob/0b8cc8eb5b50e6ec06d9f8e812fd577c33ac52b8/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
            }
          }
        ]
      }
    ],
    "groups": [
      {
        "id": "elite",
        "title": "Snapdragon X Elite 12c",
        "detail": "Linux · v0.7.1 preview 8bee144 · Hexagon v73 HMX prefill. Three-pass medians in tok/s. All 30 strict responses matched plain oxe. The llama.cpp CPU reference is archived.",
        "intent": "Run a resident 35B model"
      },
      {
        "id": "plus",
        "title": "Snapdragon X Plus 8c",
        "detail": "Linux · Preview build 329009e. Strict matched 194/194 controls including batch slots. On the Qwen4 summary follow-up, llama.cpp CPU led 16.7 to 12.4 tok/s.",
        "intent": "Compare coding workloads on eight cores"
      },
      {
        "id": "m4",
        "title": "Apple M4 Pro · macOS",
        "detail": "Wave 5A preview · 4d0b7a4. Resident Metal prefill is on by default for eligible MiniCPM5, Nanbeige and Qwen4 prompts. oxe led 4 of 4 summary prefills and 16 of 16 HTTP wall times against llama.cpp Metal.",
        "intent": "Compare long prompts and cached edits"
      },
      {
        "id": "m2",
        "title": "Apple M2 · Linux",
        "detail": "CPU · 14/14 strict matches. Archived llama.cpp Vulkan runs offloaded 16/29 MiniCPM5 layers and all 45 Nanbeige layers. Both relaxed modes changed all 14 responses.",
        "intent": "Code within 16 GiB"
      }
    ]
  },
  "schemaVersion": 1,
  "release": "v0.7.0",
  "releaseLabel": "v0.7.1 previews · X Elite and M4 Pro · v0.7.0 X Plus and M2",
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
      "detail": "The attention index and hot pages stay in RAM. Cold pages live on NVMe. The paged attention check matched the in-memory reference bit for bit. The configured context describes capacity.",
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
      "title": "MiniCPM5 · prefill",
      "context": "2,129 fresh → 64 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 830.6,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 845.8,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 851.4,
          "highlight": false
        },
        {
          "label": "oxe plain",
          "value": 796.2,
          "highlight": false
        },
        {
          "label": "llama.cpp CPU¹",
          "value": 122.7,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/0b8cc8eb5b50e6ec06d9f8e812fd577c33ac52b8/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · warm edit",
      "context": "983 cached → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 168.3,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 108.8,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 160.0,
          "highlight": false
        },
        {
          "label": "oxe plain",
          "value": 48.4,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/0b8cc8eb5b50e6ec06d9f8e812fd577c33ac52b8/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · cold edit",
      "context": "985 fresh → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 35.8,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 34.7,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 38.5,
          "highlight": false
        },
        {
          "label": "oxe plain",
          "value": 19.1,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/0b8cc8eb5b50e6ec06d9f8e812fd577c33ac52b8/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · warm edit",
      "context": "985 cached → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 32.8,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 38.8,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 34.7,
          "highlight": false
        },
        {
          "label": "oxe plain",
          "value": 19.5,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/0b8cc8eb5b50e6ec06d9f8e812fd577c33ac52b8/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux · preview",
      "title": "MiniCPM5 · prefill",
      "context": "2,129 fresh → 64 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 576.1,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 643.7,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 671.0,
          "highlight": false
        },
        {
          "label": "llama.cpp CPU",
          "value": 118.6,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/0a9b320e069641c141bd150878b8067ce9dbc2ea/docs/lab-notes/V070-X-PLUS-SHOWCASE.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux · preview",
      "title": "MiniCPM5 · warm edit",
      "context": "983 cached → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 175.2,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 107.7,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 184.5,
          "highlight": false
        },
        {
          "label": "llama.cpp CPU",
          "value": 24.6,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/0a9b320e069641c141bd150878b8067ce9dbc2ea/docs/lab-notes/V070-X-PLUS-SHOWCASE.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux · preview",
      "title": "Qwen4 · cold edit",
      "context": "985 fresh → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 92.1,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 104.1,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 108.5,
          "highlight": false
        },
        {
          "label": "llama.cpp CPU",
          "value": 16.7,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/0a9b320e069641c141bd150878b8067ce9dbc2ea/docs/lab-notes/V070-X-PLUS-SHOWCASE.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux · preview",
      "title": "Qwen4 · warm edit",
      "context": "985 cached → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 105.5,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 121.6,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 122.5,
          "highlight": false
        },
        {
          "label": "llama.cpp CPU",
          "value": 11.1,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/0a9b320e069641c141bd150878b8067ce9dbc2ea/docs/lab-notes/V070-X-PLUS-SHOWCASE.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5 · 2,129 prefill",
      "context": "2,129 fresh → 64 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 998.2,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 894.9,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Wave 5A preview · HTTP runs",
        "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5 · 3,942 prefill",
      "context": "3,942 fresh → 64 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 984.1,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 836.5,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Wave 5A preview · HTTP runs",
        "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 · prefill",
      "context": "5,548 fresh → 64 · UD-Q4_K_S",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 645.9,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 561.8,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Wave 5A preview · HTTP runs",
        "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Nanbeige · prefill",
      "context": "2,414 fresh → 64 · Q6_K",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 375.5,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 349.6,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Wave 5A preview · HTTP runs",
        "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5 · cold edit",
      "context": "983 fresh → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 120.4,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 93.6,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Wave 5A preview · HTTP runs",
        "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5 · warm edit",
      "context": "983 cached → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 219.4,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 92.3,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Wave 5A preview · HTTP runs",
        "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 · cold edit",
      "context": "985 fresh → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 146.6,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 42.7,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Wave 5A preview · HTTP runs",
        "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 · warm edit",
      "context": "985 cached → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 175.0,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 43.4,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Wave 5A preview · HTTP runs",
        "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Nanbeige · cold edit",
      "context": "1,066 fresh → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 56.2,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 35.0,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Wave 5A preview · HTTP runs",
        "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Nanbeige · warm edit",
      "context": "1,066 cached → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 90.4,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 35.1,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Wave 5A preview · HTTP runs",
        "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS · preview",
      "title": "MiniCPM5 · code decode",
      "context": "44 fresh → 160 · Q4_K_M · 3-pass medians",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 116.0,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 118.0,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 121.6,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Tier preview · 5 of 16 workloads sped up at each step",
        "url": "https://github.com/oxstack/oxe/blob/97f9007e66dd27358a43c212756953456b1f22e2/docs/lab-notes/V071-MONOTONIC-FAST-TURBO.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 · prefill",
      "context": "2,129 fresh → 64 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 156.03,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 150.07,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 151.55,
          "highlight": false
        },
        {
          "label": "llama.cpp CPU",
          "value": 55.6,
          "highlight": false
        },
        {
          "label": "llama.cpp Vulkan",
          "value": 85.08,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/c7e7a052e8bf6566fa31cfad291bd5730182a2db/docs/lab-notes/V070-APPLE-M2-VS-LLAMACPP.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 · warm edit",
      "context": "983 cached → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 85.38,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 36.04,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 73.21,
          "highlight": false
        },
        {
          "label": "llama.cpp CPU",
          "value": 18.64,
          "highlight": false
        },
        {
          "label": "llama.cpp Vulkan",
          "value": 21.37,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/c7e7a052e8bf6566fa31cfad291bd5730182a2db/docs/lab-notes/V070-APPLE-M2-VS-LLAMACPP.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige · prefill",
      "context": "2,414 fresh → 64 · Q6_K",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 65.56,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 63.07,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 61.2,
          "highlight": false
        },
        {
          "label": "llama.cpp CPU",
          "value": 24.22,
          "highlight": false
        },
        {
          "label": "llama.cpp Vulkan",
          "value": 71.48,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/c7e7a052e8bf6566fa31cfad291bd5730182a2db/docs/lab-notes/V070-APPLE-M2-VS-LLAMACPP.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige · warm edit",
      "context": "1,066 cached → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 35.82,
          "highlight": true
        },
        {
          "label": ":fast",
          "value": 24.34,
          "highlight": false
        },
        {
          "label": ":turbo",
          "value": 36.78,
          "highlight": false
        },
        {
          "label": "llama.cpp CPU",
          "value": 5.56,
          "highlight": false
        },
        {
          "label": "llama.cpp Vulkan",
          "value": 8.87,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/c7e7a052e8bf6566fa31cfad291bd5730182a2db/docs/lab-notes/V070-APPLE-M2-VS-LLAMACPP.md"
      }
    }
  ],
  "highlights": [
    {
      "value": "830.6",
      "unit": "tok/s",
      "label": "Strict prefill",
      "context": "X Elite · MiniCPM5 · 2,129 uncached tokens",
      "url": "https://github.com/oxstack/oxe/blob/0b8cc8eb5b50e6ec06d9f8e812fd577c33ac52b8/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
    },
    {
      "value": "168.3",
      "unit": "tok/s",
      "label": "Warm edit",
      "context": "X Elite · MiniCPM5 · 983 cached, 192 out",
      "url": "https://github.com/oxstack/oxe/blob/0b8cc8eb5b50e6ec06d9f8e812fd577c33ac52b8/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
    },
    {
      "value": "4.05",
      "unit": "×",
      "label": "Faster warm edit · wall time",
      "context": "M4 Pro preview · Qwen4 strict vs llama.cpp Metal",
      "url": "https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md"
    },
    {
      "value": "17.91",
      "unit": "×",
      "label": "Faster image request",
      "context": "X Plus · 256² vs earlier run under load",
      "url": "https://github.com/oxstack/oxe/blob/23cf397a257f3be137d6a7fd8fc401727914c9f6/docs/lab-notes/WAVE-HMX-IMAGE-10X.md"
    },
    {
      "value": "0.997",
      "unit": "GiB",
      "label": "Qwen4 asleep",
      "context": "X Plus · 39 live positions retained",
      "url": "https://github.com/oxstack/oxe/blob/23cf397a257f3be137d6a7fd8fc401727914c9f6/docs/lab-notes/WAVE-HMX-IMAGE-10X.md"
    },
    {
      "value": "868.7",
      "unit": "MiB",
      "label": "1M-token context",
      "context": "v0.5.18 · resident cache only",
      "url": "https://github.com/oxstack/oxe/blob/b019b8c8db4b0bbfcad5f2d2afaafa4f710d8d26/README.md#L88-L96"
    }
  ],
  "handoff": {
    "title": "Make an image. Keep the conversation.",
    "detail": "Snapdragon X Plus · 32 GiB · Linux. Four FLUX.2 Klein steps at 256×256 took 19.4799 s including sleep, down from 348.7998 s with compiler load and a different expert quota. A listening image server took 22.5335 s at 512×512 without switching.",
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
    "Snapdragon X · Linux",
    "Apple Silicon · macOS",
    "Apple Silicon · Linux"
  ],
  "verification": "100% of tested strict greedy responses matched plain oxe · X Elite preview 30/30 · X Plus 194/194 including batch checks · M4 Pro preview 16/16 · M2 14/14"
}
```

## Methodology
### How we measured
**[Wave 5A preview · 4d0b7a4](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) · [HTTP measurements and hashes](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.json)**

Apple M4 Pro (8P + 4E, 48 GiB), macOS 27.2.1 arm64. Each Wave 5A result for oxe is the median for that metric across five strict HTTP passes (`731e998`) against the single Wave 4A llama.cpp Metal run at `a4b2f3b` with identical weights and request hashes. The release build used Flash, a 16,384-token context, temperature zero and `OXE_METAL=auto`. We left `OXE_METAL_RESIDENT`, `OXE_METAL_QWEN_PREFILL` and `OXE_METAL_PREFILL` unset.

**MiniCPM5 and Nanbeige** use strict resident Metal V3 prefill by default for eligible cold prompts on macOS Apple Silicon. Unsupported prompts fall back to CPU. Set `OXE_METAL_RESIDENT=0` to disable resident prefill.

**Qwen4** uses resident Metal prefill by default on eligible Apple Silicon requests with prewarmed experts. Set `OXE_METAL_QWEN_PREFILL=0` to disable it for Qwen4. Decode runs on CPU.

For the four uncached summaries (64 output tokens each), oxe led llama.cpp Metal on 4 of 4 prefills. The 5,548-token Qwen4 prompt reached 645.9 vs 561.8 tok/s. Cold edits start fresh. Warm edits repeat the input with caching enabled. The charts compare edit decode because the engines reuse different amounts of the prompt.

**Qwen4 strict.** The 5,548-token summary took 9,593 / 11,383 ms (oxe / llama.cpp Metal). The warm edit completed **4.05× faster** with oxe (1,099 / 4,454 ms for 192 output tokens). The [lab notes](https://github.com/oxstack/oxe/blob/4d0b7a45d958ce4e1eb744de9bfbf04400331f86/docs/lab-notes/V071-APPLE-M4-PRO-METAL-PREFILL-WAVE5.md) compare CPU and Metal prefill and explain how the different continuations affected draft acceptance.

**Strict checks.** All 16 greedy speculative responses matched plain oxe on the same backend and repeated exactly. Checks covered request and response hashes, finish reason and token usage. Sampled speculation was untested. The full-vocabulary logit hashes for 64 predictions per summary matched Wave 4A. On those trajectories resident Metal had lower mean KL divergence than oxe CPU against both independent FP32 and llama.cpp Metal references.

**M4 Pro decode tiers · v0.7.1 preview** · [Tier rules and checks](https://github.com/oxstack/oxe/blob/97f9007e66dd27358a43c212756953456b1f22e2/docs/lab-notes/V071-MONOTONIC-FAST-TURBO.md) · [144 HTTP observations](https://github.com/oxstack/oxe/blob/97f9007e66dd27358a43c212756953456b1f22e2/docs/lab-notes/V071-MONOTONIC-FAST-TURBO.json)

Use the base model (strict) for exact decoding. Try `:fast` for daily chat or `:turbo` for brainstorming. Both keep prefill strict but can change generated text, including code and tool arguments. Only **5 of 16 workloads** got faster at each step from strict to `:fast` to `:turbo`. Strict was fastest on the MiniCPM5 cold edit.

These are median decode rates in tok/s across three passes on Apple M4 Pro (48 GiB, macOS arm64). We measured build `08a792be4441` before the rebase with Metal on auto, a 16,384-token context and nonstreaming local HTTP at temperature zero. Each model started with a fresh server per pass. Tier order rotated across passes and may affect results. Only warm edits reused the preceding cold edit’s full prompt.

| Model and request | Input → output tokens | Strict | `:fast` | `:turbo` |
|---|---:|---:|---:|---:|
| MiniCPM5 summary | 2,129 → 64 | 74.9 | 100.5 | 101.8 |
| MiniCPM5 prose | 32 → 128 | 117.0 | 128.0 | 126.6 |
| MiniCPM5 code | 44 → 160 | 116.0 | 118.0 | 121.6 |
| MiniCPM5 cold edit | 983 → 192 | 142.4 | 119.8 | 118.9 |
| MiniCPM5 warm edit | 983 → 192 | 212.5 | 215.3 | 217.7 |
| MiniCPM5 long summary | 3,942 → 64 | 84.1 | 90.4 | 90.1 |
| Qwen4 summary | 5,548 → 64 | 68.3 | 81.1 | 84.0 |
| Qwen4 prose | 44 → 128 | 58.1 | 101.9 | 82.6 |
| Qwen4 code | 53 → 160 | 69.1 | 105.3 | 76.6 |
| Qwen4 cold edit | 985 → 192 | 156.5 | 155.5 | 158.0 |
| Qwen4 warm edit | 985 → 192 | 178.3 | 176.5 | 174.1 |
| Nanbeige summary | 2,414 → 64 | 35.7 | 36.1 | 35.9 |
| Nanbeige prose | 54 → 128 | 42.9 | 42.2 | 41.2 |
| Nanbeige code | 65 → 160 | 39.2 | 41.0 | 39.6 |
| Nanbeige cold edit | 1,066 → 192 | 57.4 | 58.7 | 55.5 |
| Nanbeige warm edit | 1,066 → 192 | 89.5 | 90.7 | 91.1 |

All 48 strict greedy requests matched the Wave 5 plain oxe reference on the same backend across request and response hashes, finish reason and token usage. These checks cover greedy decoding only.

On Snapdragon X Elite we measured three passes per mode over local HTTP with greedy decoding. [See the complete results and response hashes](https://github.com/oxstack/oxe/blob/0b8cc8eb5b50e6ec06d9f8e812fd577c33ac52b8/docs/lab-notes/V071-SNAPDRAGON-TIERS.md). The Qwen4 strict warm edit fell from 139.5 tok/s in a single v0.7.0 clean-boot run to 32.8 tok/s on this live desktop. The runs differ in host state and repeat count. On X Plus and M2 Linux, each speed is one server observation in tok/s. Prefill covers the whole uncached summary (MiniCPM5 2,129, Qwen4 5,548 or Nanbeige 2,414 input → 64 output). Edits measure decode over 192 output tokens. Cold edits reuse zero prompt tokens. On X Elite the server stays resident across passes. Warm repeats the edit with all 983 MiniCPM5, 985 Qwen4 or 1,066 Nanbeige input tokens cached in oxe. llama.cpp reprocessed one token on MiniCPM5 and Nanbeige and four on Qwen4 where measured.

MiniCPM5-15B-A2.5B Q4_K_M uses DSpark, Qwen4-35B-A3B UD-Q4_K_S uses DFlash2 BF16 and Nanbeige4.3-3B Q6_K uses DFlash2 Q4_K_M. Strict is the lossless default. Greedy checks compare response text with plain oxe on the same build. They establish neither logit equality nor cross-engine parity. `:fast` and `:turbo` can change output and can be slower. Prefill always stays strict.

¹ [Archived Snapdragon CPU reference](https://github.com/oxstack/oxe/blob/23cf397a257f3be137d6a7fd8fc401727914c9f6/README.md#L79-L94) from the v0.6.0 suite. No new llama.cpp run on X Elite. X Plus used a fresh local CPU baseline. Apple M2 reused archived CPU and Vulkan runs. All llama.cpp comparisons use a4b2f3b.

## Quickstart
### Run oxe locally
The installer selects the latest stable release. The M4 Pro preview requires a build that includes Wave 5A. For the features below, check that [v0.7.0 is published](https://github.com/oxstack/oxe/releases) or build from source.

```sh
curl -fsSL https://raw.githubusercontent.com/oxstack/oxe/main/install.sh | sh
```

- **Linux aarch64** · Supply a GGUF with `sh -s -- --model /path/to/model.gguf` in place of the final `sh`. The user service listens on loopback port 8090. The v0.7.0 package includes the open LLVM v73 skeleton for Snapdragon. The device still needs firmware, the matching shell and FastRPC.
- **macOS 15+ arm64** · The native macos-15 workflow builds the Sigstore-attested `darwin-aarch64` archive with static OpenMP and no Homebrew runtime dependencies. Start it with `oxe-server --model /path/to/model.gguf --host 127.0.0.1 --port 8090`.
- Place a matching draft beside your GGUF for automatic speculation. Check available aliases with `curl -fsS http://127.0.0.1:8090/v1/models`.

[Serving guide](SERVE.md) · [Image setup](IMAGES.md) · [Build from source](../README.md#build-from-source)
