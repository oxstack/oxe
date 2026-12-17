# oxe

## Homepage
### Edit code on Snapdragon X Linux
Run Qwen4 locally on a Snapdragon X Elite. A cold edit decoded at **82.75 tok/s** with 985 fresh input tokens and 192 output tokens. Compare X Plus, Apple M4 Pro on macOS and Apple M2 on Linux.

[Compare results and install oxe](/oxe)

## Hero
### Run a local coding assistant
On Snapdragon X Elite Linux with 32 GiB, Qwen4 UD-Q4_K_S decoded a cold edit at **82.75 tok/s**. Start `oxe serve`, then run `oxe use claude` or `oxe use codex`. On Linux and Apple Silicon macOS, **OXE Arcade v0.9.0** opens either tool from the desktop.

- [Install oxe](#quickstart)
- [Compare hardware](#benchmarks)

## Benchmarks
### Find your chip
Compare strict LLM decoding across workloads. Prefill covers the entire uncached prompt. Cold edits start fresh and warm edits reuse all input. Higher tok/s is faster. [How we measured](#methodology)

```oxe-benchmarks
{
  "hardwareTiers": {
    "title": "Choose a model for your RAM",
    "tiers": [
      {
        "title": "32 GiB · Snapdragon X Elite",
        "detail": "Leave room for the desktop and Hexagon.",
        "capacityGiB": 32,
        "models": [
          {
            "name": "Qwen4 UD-Q4_K_S",
            "ram": {
              "minGiB": 21.45,
              "maxGiB": 21.45,
              "basis": "Peak server VmHWM across chat and 4,096-token prefill, excluding separate DSP allocations."
            },
            "detail": "Fully resident experts · native MTP",
            "evidence": {
              "label": "View the report",
              "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
            }
          },
          {
            "name": "MiniCPM5 Q4_K_M",
            "ram": {
              "minGiB": 17.0,
              "maxGiB": 17.0,
              "basis": "Peak server VmHWM across chat and 4,096-token prefill, excluding separate DSP allocations."
            },
            "detail": "DSpark · general coding",
            "evidence": {
              "label": "View the report",
              "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
            }
          }
        ]
      },
      {
        "title": "16 GiB limit · Snapdragon X Elite",
        "detail": "Process group capped on a 32 GiB laptop. Check the shard pairing before downloading.",
        "capacityGiB": 16,
        "models": [
          {
            "name": "Qwen4 Q3_K_XXS",
            "ram": {
              "minGiB": 12.55,
              "maxGiB": 12.55,
              "basis": "Peak server VmHWM across chat under the 16 GiB cap, excluding separate DSP allocations."
            },
            "detail": "Partial residency · SSD reads on misses",
            "evidence": {
              "label": "View the report",
              "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
            }
          }
        ]
      },
      {
        "title": "16 GiB · Apple M2 Linux",
        "detail": "Start with Nanbeige for more desktop headroom.",
        "capacityGiB": 16,
        "models": [
          {
            "name": "Nanbeige Q6_K",
            "ram": {
              "minGiB": 5.12,
              "maxGiB": 5.12,
              "basis": "Peak server VmHWM across short requests and 128-token prefill."
            },
            "detail": "DFlash2 · CPU",
            "evidence": {
              "label": "View the report",
              "url": "https://github.com/oxstack/oxe/blob/ea479c4916202f8a89a208c888d678898f244702/docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md"
            }
          },
          {
            "name": "MiniCPM5 Q4_K_M",
            "ram": {
              "minGiB": 8.22,
              "maxGiB": 8.22,
              "basis": "Peak server VmHWM across short requests and 128-token prefill."
            },
            "detail": "DSpark · paging observed",
            "evidence": {
              "label": "View the report",
              "url": "https://github.com/oxstack/oxe/blob/ea479c4916202f8a89a208c888d678898f244702/docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md"
            }
          }
        ]
      }
    ],
    "groups": [
      {
        "id": "elite",
        "title": "Snapdragon X Elite · Linux",
        "detail": "Preview c720bd72 · Hexagon prefill. All Q4 experts resident. Q3 streamed under a 16 GiB limit on the same 32 GiB laptop.",
        "intent": "Edit code with a 35B model"
      },
      {
        "id": "plus",
        "title": "Snapdragon X Plus · Linux",
        "detail": "Eight cores · Hexagon prefill. Qwen4 partially resident. Automatic batching at 5ca5967b preceded the scheduling fix.",
        "intent": "Compare coding workloads on eight cores"
      },
      {
        "id": "m4",
        "title": "Apple M4 Pro · macOS",
        "detail": "Pure Metal by default on eligible resident Qwen4 models. The CPU control kept automatic prefill.",
        "intent": "Compare long prompts and cached edits"
      },
      {
        "id": "m2",
        "title": "Apple M2 · Linux",
        "detail": "Omarchy CPU · MiniCPM5 repeatedly read weights from disk. The FIFO control disables multi-stream scheduling.",
        "intent": "Code within 16 GiB"
      }
    ]
  },
  "schemaVersion": 1,
  "release": "v0.9.0",
  "releaseLabel": "oxe v0.9.0 · release measurements · strict LLMs",
  "sourceLabel": "View the data behind this page",
  "memoryComparison": {
    "title": "How much RAM did MiniCPM5 use?",
    "context": "Snapdragon X Elite · Q4_K_M · 262,144 positions configured · short chat and 4,096-token prefill",
    "reference": {
      "label": "32 GiB installed RAM",
      "gib": 32
    },
    "series": [
      {
        "label": "oxe · DSpark",
        "basis": "Measured peak server RSS · FP16 target KV",
        "minGiB": 16.98,
        "maxGiB": 17.0,
        "highlight": true
      },
      {
        "label": "oxe · plain",
        "basis": "Measured peak server RSS · FP16 target KV",
        "minGiB": 14.54,
        "maxGiB": 14.54
      }
    ],
    "cache": {
      "label": "for the configured FP16 target KV budget",
      "mib": 7168,
      "detail": "Calculated from 28,672 bytes per position. Only touched pages count towards server RSS. The runs did not fill the context. Separate DSP allocations are excluded.",
      "fp16GiB": 7
    },
    "evidence": {
      "label": "See X Elite registration and VmHWM counters",
      "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.json"
    }
  },
  "charts": [
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 UD-Q4_K_S · prefill",
      "context": "4,096 fresh → 16",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "v0.9.0",
          "value": 348.85,
          "highlight": true
        },
        {
          "label": "v0.8.0",
          "value": 326.74
        }
      ],
      "evidence": {
        "label": "Preview · c720bd72",
        "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 UD-Q4_K_S · edit",
      "context": "985 → 192 · warm reuses all input",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Cold",
          "value": 82.75,
          "highlight": true
        },
        {
          "label": "Warm",
          "value": 116.66
        }
      ],
      "evidence": {
        "label": "Preview · c720bd72",
        "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "16 GiB cap · 32 GiB host",
      "title": "Qwen4 Q3_K_XXS · edit",
      "context": "985 → 192 · warm reuses all input",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Cold",
          "value": 49.5,
          "highlight": true
        },
        {
          "label": "Warm",
          "value": 54.86
        }
      ],
      "evidence": {
        "label": "Preview · c720bd72",
        "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · prefill",
      "context": "4,096 fresh → 16",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "v0.9.0",
          "value": 563.0,
          "highlight": true
        },
        {
          "label": "v0.8.0",
          "value": 542.17
        }
      ],
      "evidence": {
        "label": "Preview · c720bd72",
        "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · edit",
      "context": "983 → 192 · warm reuses all input",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Cold",
          "value": 70.31,
          "highlight": true
        },
        {
          "label": "Warm",
          "value": 161.27
        }
      ],
      "evidence": {
        "label": "Preview · c720bd72",
        "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige Q6_K · prefill",
      "context": "4,096 fresh → 16",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "v0.9.0",
          "value": 256.1,
          "highlight": true
        },
        {
          "label": "v0.8.0",
          "value": 263.43
        }
      ],
      "evidence": {
        "label": "Preview · c720bd72",
        "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige Q6_K · edit",
      "context": "1,066 → 192 · warm reuses all input",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Cold",
          "value": 39.76,
          "highlight": true
        },
        {
          "label": "Warm",
          "value": 70.27
        }
      ],
      "evidence": {
        "label": "Preview · c720bd72",
        "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 UD-Q4_K_S · prefill",
      "context": "4,096 fresh → 64",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "v0.9.0 auto",
          "value": 184.86,
          "highlight": true
        },
        {
          "label": "v0.8.0 single",
          "value": 177.21
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/f71b1c1df6cfc5b9ae0fa21dfd891b7041c70c3e/docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 UD-Q4_K_S · cold edit",
      "context": "985 fresh → 192",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "v0.9.0 auto",
          "value": 35.69,
          "highlight": true
        },
        {
          "label": "v0.8.0 single",
          "value": 36.48
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/f71b1c1df6cfc5b9ae0fa21dfd891b7041c70c3e/docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · prefill",
      "context": "2,129 fresh → 64",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "v0.9.0 auto",
          "value": 507.22,
          "highlight": true
        },
        {
          "label": "v0.8.0 single",
          "value": 518.23
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/f71b1c1df6cfc5b9ae0fa21dfd891b7041c70c3e/docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · cold edit",
      "context": "983 fresh → 192",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "v0.9.0 auto",
          "value": 57.86,
          "highlight": true
        },
        {
          "label": "v0.8.0 single",
          "value": 68.92
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/f71b1c1df6cfc5b9ae0fa21dfd891b7041c70c3e/docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige Q6_K · prefill",
      "context": "2,414 fresh → 64",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "v0.9.0 auto",
          "value": 320.55,
          "highlight": true
        },
        {
          "label": "v0.8.0 single",
          "value": 327.6
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/f71b1c1df6cfc5b9ae0fa21dfd891b7041c70c3e/docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige Q6_K · cold edit",
      "context": "1,066 fresh → 192",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "v0.9.0 auto",
          "value": 40.98,
          "highlight": true
        },
        {
          "label": "v0.8.0 single",
          "value": 44.5
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/f71b1c1df6cfc5b9ae0fa21dfd891b7041c70c3e/docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · prefill",
      "context": "4,096 fresh → 64",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "Metal",
          "value": 589.08,
          "highlight": true
        },
        {
          "label": "CPU steps",
          "value": 567.59
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 Metal · prefill",
      "context": "4,096 fresh → 64",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "Q3_K_XXS",
          "value": 659.89,
          "highlight": true
        },
        {
          "label": "UD-Q4_K_S",
          "value": 589.08
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · long prefill",
      "context": "16,320 fresh → 64",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "Metal",
          "value": 398.99,
          "highlight": true
        },
        {
          "label": "CPU steps",
          "value": 406.11
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 Metal · long prefill",
      "context": "16,320 fresh → 64",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "Q3_K_XXS",
          "value": 249.44,
          "highlight": true
        },
        {
          "label": "UD-Q4_K_S",
          "value": 398.99
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · prose",
      "context": "44 fresh → 128",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Metal",
          "value": 68.39,
          "highlight": true
        },
        {
          "label": "CPU steps",
          "value": 49.99
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 Metal · prose",
      "context": "44 fresh → 128",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Q3_K_XXS",
          "value": 62.11,
          "highlight": true
        },
        {
          "label": "UD-Q4_K_S",
          "value": 68.39
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · cold edit",
      "context": "985 fresh → 192",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Metal",
          "value": 117.09,
          "highlight": true
        },
        {
          "label": "CPU steps",
          "value": 69.83
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 Metal · cold edit",
      "context": "985 fresh → 192",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Q3_K_XXS",
          "value": 114.62,
          "highlight": true
        },
        {
          "label": "UD-Q4_K_S",
          "value": 117.09
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 UD-Q4_K_S · warm edit",
      "context": "985 cached → 192",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Metal",
          "value": 143.52,
          "highlight": true
        },
        {
          "label": "CPU steps",
          "value": 144.96
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "Qwen4 Metal · warm edit",
      "context": "985 cached → 192",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Q3_K_XXS",
          "value": 145.17,
          "highlight": true
        },
        {
          "label": "UD-Q4_K_S",
          "value": 143.52
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · prefill",
      "context": "128 fresh → 2",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "Default",
          "value": 38.44,
          "highlight": true
        },
        {
          "label": "FIFO",
          "value": 49.99
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/ea479c4916202f8a89a208c888d678898f244702/docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · cold edit",
      "context": "122 fresh → 32",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Default",
          "value": 5.67,
          "highlight": true
        },
        {
          "label": "FIFO",
          "value": 6.13
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/ea479c4916202f8a89a208c888d678898f244702/docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 Q4_K_M · warm edit",
      "context": "122 cached → 32",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Default",
          "value": 37.69,
          "highlight": true
        },
        {
          "label": "FIFO",
          "value": 73.51
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/ea479c4916202f8a89a208c888d678898f244702/docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige Q6_K · prefill",
      "context": "128 fresh → 2",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "Default",
          "value": 45.62,
          "highlight": true
        },
        {
          "label": "FIFO",
          "value": 76.98
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/ea479c4916202f8a89a208c888d678898f244702/docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige Q6_K · cold edit",
      "context": "123 fresh → 32",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Default",
          "value": 8.99,
          "highlight": true
        },
        {
          "label": "FIFO",
          "value": 9.35
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/ea479c4916202f8a89a208c888d678898f244702/docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige Q6_K · warm edit",
      "context": "123 cached → 32",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "Default",
          "value": 38.06,
          "highlight": true
        },
        {
          "label": "FIFO",
          "value": 37.73
        }
      ],
      "evidence": {
        "label": "v0.9.0 · 5ca5967b",
        "url": "https://github.com/oxstack/oxe/blob/ea479c4916202f8a89a208c888d678898f244702/docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md"
      }
    }
  ],
  "highlights": [
    {
      "value": "82.75",
      "unit": "tok/s",
      "label": "Snapdragon X Elite · Linux · Qwen4 UD-Q4_K_S",
      "context": "Cold edit · 985 fresh → 192",
      "url": "https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md"
    },
    {
      "value": "507.22",
      "unit": "tok/s",
      "label": "Snapdragon X Plus · Linux · MiniCPM5 Q4_K_M",
      "context": "Summary prefill · 2,129 fresh → 64",
      "url": "https://github.com/oxstack/oxe/blob/f71b1c1df6cfc5b9ae0fa21dfd891b7041c70c3e/docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md"
    },
    {
      "value": "68.39",
      "unit": "tok/s",
      "label": "Apple M4 Pro · macOS · Qwen4 UD-Q4_K_S",
      "context": "Metal prose · 44 fresh → 128",
      "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
    },
    {
      "value": "38.06",
      "unit": "tok/s",
      "label": "Apple M2 · Linux · Nanbeige Q6_K",
      "context": "Warm edit · 123 cached → 32",
      "url": "https://github.com/oxstack/oxe/blob/ea479c4916202f8a89a208c888d678898f244702/docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md"
    }
  ],
  "handoff": {
    "title": "Release idle memory on M4 Pro",
    "detail": "Qwen4 UD-Q4_K_S · separate opt-in test. The default timer is off.",
    "steps": [
      [
        "Generate",
        "4,096 → 64",
        "Uncached prompt"
      ],
      [
        "After generation",
        "14.28 GiB",
        "Median RSS"
      ],
      [
        "After eight seconds",
        "3.69 GiB",
        "Four-second release timer"
      ],
      [
        "Replay",
        "3/3",
        "Uncached results matched plain"
      ]
    ],
    "url": "https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md"
  },
  "platforms": [
    "Snapdragon X Elite · Linux",
    "Snapdragon X Plus · Linux",
    "Apple M4 Pro · macOS",
    "Apple M2 · Linux"
  ],
  "verification": "Against plain decoding · X Elite 57/57 greedy · X Plus 48/48 greedy · M4 Pro 21/21 per Qwen4 Metal quant including seeded samples · M2 780/780 greedy IDs"
}
```

## Methodology
### How we measured

Each chart shows median throughput across three fresh v0.9.0 servers. The first token count is input and the second is output. Decode rates exclude prompt processing. Greedy checks compare speculative output with plain decoding on the same backend. They do not establish full-logit equality or prove sampling distributions.

Qwen4-35B-A3B used native MTP. The Q3_K_XXS tests paired the GSQ-RCO first shard with the UD-Q4_K_S n-gram shard. The pull preset uses a different BF16 table. MiniCPM5-15B-A2.5B used DSpark and Nanbeige4.3-3B used DFlash2.

#### Snapdragon X Elite · Linux · 32 GiB

[Preview at c720bd72](https://github.com/oxstack/oxe/blob/1111531bdc8ee7002a2e1851c72eb784ede8ba0f/docs/lab-notes/V090-SNAPDRAGON-X-ELITE-FINAL.md) used RAM-aware `oxe models add` defaults. The 12-core laptop reserved desktop headroom with eight decode and ten prefill threads for MiniCPM5 and Nanbeige. Fully resident Qwen4 enables calibrated greedy MTP trees. Q3 under a 16 GiB process limit admitted 199, 217 and 223 minimum expert slots per layer. The v0.8.0 baseline used explicit tuning and one prefill measurement. Context sizes and scheduling differed.

#### Snapdragon X Plus · Linux · 32 GiB

[Automatic batching at 5ca5967b](https://github.com/oxstack/oxe/blob/f71b1c1df6cfc5b9ae0fa21dfd891b7041c70c3e/docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md) compared with v0.8.0 at one sequence. MiniCPM5 and Nanbeige repeated edits missed the cache. HTTP medians rose from 1,024 to 2,769 ms and 2,315 to 5,909 ms respectively. One sequence restored reuse. This run predates the [batching fix](https://github.com/oxstack/oxe/pull/302). Qwen4 reused all 985 tokens.

#### Apple M4 Pro · macOS · 48 GiB

[Pure Metal at 5ca5967b](https://github.com/oxstack/oxe/blob/0e8c0b13c484f9c38295ce01bfb303a12ba2c875/docs/lab-notes/V090-APPLE-M4-PRO-FINAL.md) ran both eligible Qwen4 quantizations by default. The host still gathers embeddings and drafts tokens. CPU steps retained automatic prefill. The 16,320-token prompt left room for 64 outputs. Each Metal configuration matched 18 greedy and three seeded plain requests. Use `--oxe-idle-release-secs 4` to reproduce the separate RAM reclamation test.

#### Apple M2 · Linux · 16 GiB

[CPU defaults at 5ca5967b](https://github.com/oxstack/oxe/blob/ea479c4916202f8a89a208c888d678898f244702/docs/lab-notes/V090-APPLE-M2-LINUX-FINAL.md) matched 12/12 concurrent chat replies. Several single-stream medians fell below FIFO. Paging and run order limit comparisons.

#### What’s new in v0.9.0

Multi-stream chat defaults to a 250 ms quantum. Arcade and the CLI share [one setting](SERVE.md#scheduling). Run `oxe update` to migrate legacy v0.8 draft-depth pins in managed Qwen4 services and generated native MTP catalog entries.

#### Generate images on Snapdragon X Linux

Image models default to `:fast`. Choose `:turbo` for speed or `:strict` for reference rendering. FLUX.2 Klein 4B at 512×512 took 30.41 s by default on X Elite and 23.230 s on X Plus. Both image runs used 5ca5967b.

## Quickstart
### Install oxe and a model
Use `oxe pull auto` to register a model and any required drafter, then `oxe run auto` to chat. Run `oxe start --check` to probe hardware and time a short reply. The `oxe serve` router handles concurrent requests and supports native Anthropic `/v1/messages` alongside OpenAI routes. Universal GGUF expands architecture support. Compatible Hugging Face safetensors and MLX-4bit checkpoints can also load from local directories.

For v0.9.0, install GitHub CLI with `gh attestation verify`. The installer verifies the latest stable archive and chooses a model for your RAM.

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
