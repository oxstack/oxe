# oxe

## Homepage
### Edit code on your own machine
Run a local coding assistant on Snapdragon X Linux or Apple Silicon with macOS or Linux. On M4 Pro, a repeated Qwen4 edit took **1.18 s** with strict oxe versus **4.50 s** with llama.cpp Metal.

[Compare results and install oxe](/oxe)

## Hero
### Run a local coding assistant
Use the base model ID for strict, 0-ULP lossless decoding on Snapdragon X Linux or Apple Silicon with macOS or Linux. In the M4 Pro preview, Qwen4 finished a cached 192-token edit **3.82× faster** than llama.cpp Metal.

- [Install oxe](#quickstart)
- [Compare hardware](#benchmarks)

## Benchmarks
### Find your chip
Compare whole-prompt prefill and sustained decode in tokens per second. Higher is faster. Warm edits reuse the previous prompt. [How we measured](#methodology)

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
              "minGiB": 22.1,
              "maxGiB": 22.1,
              "basis": "v0.7.0 peak process VmHWM · 16K context · serial summaries, prose and edits across draft modes. Excludes external driver allocations."
            },
            "detail": "UD-Q4_K_S + DFlash2 BF16 · device prefill",
            "evidence": {
              "label": "View memory measurements",
              "url": "https://github.com/oxstack/oxe/blob/387bd95cdd323a591cbb3232c63aae3a41c4e44e/docs/lab-notes/V070-X-ELITE-SHOWCASE.md"
            }
          }
        ]
      }
    ],
    "groups": [
      {
        "id": "m4",
        "title": "Apple M4 Pro · macOS",
        "detail": "v0.7.2 preview · 48 GiB · automatic Metal. Strict oxe led llama.cpp Metal on 16/16 HTTP wall times, 16/16 decode rates and 6/13 whole-prompt prefills by three-pass median.",
        "intent": "Compare long prompts and cached edits"
      },
      {
        "id": "elite",
        "title": "Snapdragon X Elite 12c",
        "detail": "Linux · Hexagon prefill · v0.7.1 preview 8bee144. Three-pass medians. All 30 strict responses matched plain. Measured on a live desktop. The llama.cpp CPU reference is archived.",
        "intent": "Run a resident 35B model"
      },
      {
        "id": "plus",
        "title": "Snapdragon X Plus 8c",
        "detail": "Linux · Preview build 329009e. Strict matched 194/194 controls including batch slots. On the Qwen4 summary follow-up, llama.cpp CPU led 16.7 to 12.4 tok/s.",
        "intent": "Compare coding workloads on eight cores"
      },
      {
        "id": "m2",
        "title": "Apple M2 · Linux",
        "detail": "CPU · 14/14 strict matches. Archived llama.cpp Vulkan runs offloaded 16/29 MiniCPM5 layers and all 45 Nanbeige layers.",
        "intent": "Code within 16 GiB"
      }
    ]
  },
  "schemaVersion": 1,
  "release": "v0.7.2-preview",
  "releaseLabel": "oxe v0.7.2 preview · M4 Pro and Ideogram · earlier Snapdragon and M2 LLM runs",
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
      "title": "MiniCPM5 · prefill",
      "context": "2,129 fresh → 64 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 757.7,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 668.3,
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
        "url": "https://github.com/oxstack/oxe/blob/9f9df1e6b2c3f286869c9ccc9b0c254502c2d3e6/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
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
          "value": 197.0,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 50.2,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/9f9df1e6b2c3f286869c9ccc9b0c254502c2d3e6/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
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
          "value": 102.6,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 30.4,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/9f9df1e6b2c3f286869c9ccc9b0c254502c2d3e6/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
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
          "value": 87.5,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 29.8,
          "highlight": false
        }
      ],
      "evidence": {
        "label": "Run details and hashes",
        "url": "https://github.com/oxstack/oxe/blob/9f9df1e6b2c3f286869c9ccc9b0c254502c2d3e6/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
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
          "value": 993.6,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 895.8
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5 · 2K summary decode",
      "context": "2,129 fresh → 64 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 95.3,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 87.6
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
          "value": 912.8,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 835.2
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
          "value": 668.8,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 557.1
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
          "value": 361.1,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 350.1
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
          "value": 140.3,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 92
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
          "value": 212.9,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 92.7
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
          "value": 139,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 43.1
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
          "value": 163.8,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 42.9
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
          "value": 54.7,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 34.9
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
          "value": 87,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 33.7
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
          "value": 118.6,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 97.6
        }
      ],
      "evidence": {
        "label": "M4 Pro preview · selected defaults",
        "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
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
      "value": "3.82",
      "unit": "×",
      "label": "Faster warm edit · wall time",
      "context": "M4 Pro preview · Qwen4 · 1,176 vs 4,497 ms with llama.cpp Metal",
      "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md"
    },
    {
      "value": "757.7",
      "unit": "tok/s",
      "label": "Strict prefill",
      "context": "X Elite preview · MiniCPM5 · 2,129 uncached tokens",
      "url": "https://github.com/oxstack/oxe/blob/9f9df1e6b2c3f286869c9ccc9b0c254502c2d3e6/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
    },
    {
      "value": "197.0",
      "unit": "tok/s",
      "label": "Warm edit",
      "context": "X Elite preview · MiniCPM5 · 983 cached, 192 out",
      "url": "https://github.com/oxstack/oxe/blob/9f9df1e6b2c3f286869c9ccc9b0c254502c2d3e6/docs/lab-notes/V071-SNAPDRAGON-TIERS.md"
    },
    {
      "value": "45.6",
      "unit": "×",
      "label": "Ideogram 4.6 · turbo",
      "context": "X Elite preview · 47.06 s vs 2,144 s historical FP32 reference",
      "url": "https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-IDEOGRAM-100X-HVX-ASM.md"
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
  "verification": "Strict greedy responses matched plain oxe · M4 Pro 48/48 · X Elite 30/30 · X Plus 194/194 including batch checks · M2 14/14"
}
```

## Methodology
### How we measured
#### Apple M4 Pro · macOS 27.2.1 · 48 GiB

The [v0.7.2 preview](https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.md) led llama.cpp Metal on **16/16 HTTP wall times** and **16/16 decode rates**. It led on **6/13 whole-prompt prefills**. The MiniCPM5 2K summary decoded at **95.3 vs 87.6 tok/s**. The 4K lead was only 82.8 vs 82.5 tok/s. Small differences can reverse between runs.

The [three-pass HTTP measurements](https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-M4-SME2-PRODUCTION.json) rotated the selected defaults (`de8d8c3`), the earlier main build (`bbdb118`) and llama.cpp Metal (`a4b2f3b`). Each started a fresh process per model and pass. We used independent medians, a 16,384-token context, temperature zero and automatic Metal. Wall time excludes startup. Summaries requested 64 tokens, prose 128, code 160 and edits 192. Warm edits immediately repeated the cold prompt.

| Warm edit | Selected defaults | Earlier main | llama.cpp Metal |
|---|---:|---:|---:|
| Qwen4 · decode tok/s | 163.8 | 180.8 | 42.9 |
| MiniCPM5 · decode tok/s | 212.9 | 226.6 | 92.7 |
| Qwen4 · HTTP ms | 1,176 | 1,064 | 4,497 |

Both strict builds matched plain oxe on **48/48** greedy responses each. Checks covered request and response hashes, finish reason and usage. Strict speculation preserves the target’s greedy token choice. These checks establish visible-response parity only. They do not compare full logits across engines or test sampling.

#### Snapdragon X and Apple M2 · Linux

The X Elite preview reports three-pass medians in tok/s. X Plus and M2 Linux report one observation per cell. Prefill covers the whole uncached summary (MiniCPM5 2,129 or Nanbeige 2,414 input → 64 output). Edits measure decode over 192 output tokens. Cold reuses zero prompt tokens. The X Elite server stays resident between passes. Warm repeats the edit with all 983 MiniCPM5, 985 Qwen4 or 1,066 Nanbeige input tokens cached in oxe. llama.cpp reprocessed one token on MiniCPM5 and Nanbeige and four on Qwen4 where measured.

MiniCPM5-15B-A2.5B Q4_K_M uses DSpark, Qwen4-35B-A3B UD-Q4_K_S uses DFlash2 and Nanbeige4.3-3B Q6_K uses DFlash2 Q4_K_M. The M4 Pro Qwen4 draft file was BF16 and the server reported mixed Q4_K.

¹ [Archived Snapdragon CPU reference](https://github.com/oxstack/oxe/blob/23cf397a257f3be137d6a7fd8fc401727914c9f6/README.md#L79-L94) from the v0.6.0 suite. No new llama.cpp run on X Elite. X Plus used a fresh local CPU baseline. Apple M2 reused archived CPU and Vulkan runs. All llama.cpp comparisons use a4b2f3b.

#### Generate images with Ideogram 4.6 and FLUX.2 Klein

Both `ideogram-46` and `flux2-klein` use `:fast` by default. Choose `:strict` for the unpacked FP32 reference or `:turbo` for maximum speed. The accelerated modes can change pixels.

| Ideogram 4.6 · X Elite | Job time | Speedup |
|---|---:|---:|
| `:strict` · historical reference | 2,144 s | 1× |
| `:fast` · default · 8 steps | 67.02 s | 32.0× |
| `:turbo` · 6 steps | 47.06 s | 45.6× |

The [Ideogram preview](https://github.com/oxstack/oxe/blob/a06d6c6ec480da406d23942beca15a7b5fbbfd4d/docs/lab-notes/V072-IDEOGRAM-100X-HVX-ASM.md) measured one 512×512 letterpress card per accelerated mode on Snapdragon X Elite Linux. Both ran with seed 7, a warm packed cache and a fresh process. The default image ID selects fast mode. These timings also require the W4A8 manifest option and a compatible Hexagon v73 build. Job time excludes export. Both accelerated images showed legible OXE lettering with different outlines. The FLUX.2 Klein handoff above is a separate X Plus test.

## Quickstart
### Install oxe and a model
Install GitHub CLI with `gh attestation verify`. The installer verifies the latest stable archive and chooses a model and companion drafter for your RAM.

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
