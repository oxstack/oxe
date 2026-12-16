# oxe

## Homepage
### Edit code on your own machine
Run MiniCPM5 locally on Snapdragon X Linux or Apple Silicon with macOS or Linux. On X Elite, a 192-token edit took **921 ms** with all 983 prompt tokens cached.

[Compare results and install oxe](/oxe)

## Hero
### Run a local coding assistant
On Snapdragon X Elite Linux, MiniCPM5 completed a repeated 192-token edit in **921 ms** with all 983 prompt tokens cached. Run the same strict workflow on X Plus Linux, Apple Silicon macOS or Apple M2 Linux.

- [Install oxe](#quickstart)
- [Compare hardware](#benchmarks)

## Benchmarks
### Find your chip
Compare whole-prompt prefill and sustained decode in tokens per second. Higher is faster. Warm edits reuse the previous prompt. Snapdragon compares strict speculation with plain oxe. Apple compares oxe with llama.cpp. [How we measured](#methodology)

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
              "minGiB": 5.48,
              "maxGiB": 5.48,
              "basis": "v0.7.2 candidate · maximum strict process VmHWM across three 16K-context runs of summaries, prose, code and edits. Excludes separate DSP allocations."
            },
            "detail": "Q6_K + DFlash2 · smaller working set",
            "evidence": {
              "label": "View memory measurements",
              "url": "https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.json"
            }
          },
          {
            "name": "MiniCPM5-15B-A2.5B",
            "ram": {
              "minGiB": 8.07,
              "maxGiB": 8.07,
              "basis": "v0.7.2 candidate · maximum strict process VmHWM across three 16K-context runs of summaries, prose, code and edits. Excludes separate DSP allocations. Memory pressure limited residency."
            },
            "detail": "Q4_K_M + DSpark · general coding",
            "evidence": {
              "label": "View memory measurements",
              "url": "https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.json"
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
              "minGiB": 21.93,
              "maxGiB": 21.93,
              "basis": "v0.7.2 candidate · maximum strict process VmHWM across three 16K-context runs of summaries, prose, code and edits. Excludes separate DSP allocations."
            },
            "detail": "UD-Q4_K_S + DFlash2 BF16 · device prefill",
            "evidence": {
              "label": "View memory measurements",
              "url": "https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.json"
            }
          }
        ]
      }
    ],
    "groups": [
      {
        "id": "elite",
        "title": "Snapdragon X Elite · Linux",
        "detail": "12 cores · Hexagon v73. MiniCPM5 and Qwen4 each matched 18/18. Nanbeige matched 18/18 after the Q6_K fix.",
        "intent": "Edit code with a 35B model"
      },
      {
        "id": "plus",
        "title": "Snapdragon X Plus · Linux",
        "detail": "8 cores · Hexagon v73. All 45 responses matched. Qwen4 kept 223–226 of 256 experts per layer resident in speculative runs.",
        "intent": "Compare coding workloads on eight cores"
      },
      {
        "id": "m4",
        "title": "Apple M4 Pro · macOS",
        "detail": "Automatic Metal · 48/48 matches. Against fresh llama.cpp Metal runs, oxe won 16/16 HTTP wall times, 14/16 decode rates and 7/13 prefills. Defender was active.",
        "intent": "Compare long prompts and cached edits"
      },
      {
        "id": "m2",
        "title": "Apple M2 · Linux",
        "detail": "CPU · 30/30 matches. MiniCPM5 ran under memory pressure with 0 B of benchmark swap. The llama.cpp CPU bars show one fresh pass.",
        "intent": "Code within 16 GiB"
      }
    ]
  },
  "schemaVersion": 1,
  "release": "v0.7.2",
  "releaseLabel": "oxe v0.7.2 · release candidate measurements · strict LLMs",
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
          "value": 426.2,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 449.4
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · cold edit",
      "context": "983 fresh → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 67.66,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 50.5
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md"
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
          "value": 208.8,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 48.0
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · prefill",
      "context": "5,548 fresh → 64 · UD-Q4_K_S",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 302.9,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 273.3
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md"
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
          "value": 105.72,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 29.5
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md"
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
          "value": 133.6,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 30.8
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · prefill",
      "context": "2,414 fresh → 64 · Q6_K",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 339.7,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 314.2
        }
      ],
      "evidence": {
        "label": "Post-fix measurements",
        "url": "https://github.com/oxstack/oxe/blob/de59cf23bd07c0db64885d45f31297f968105865/docs/lab-notes/V072-NANBEIGE-YOGA-PARITY.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · cold edit",
      "context": "1,066 fresh → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 39.4,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 14.9
        }
      ],
      "evidence": {
        "label": "Post-fix measurements",
        "url": "https://github.com/oxstack/oxe/blob/de59cf23bd07c0db64885d45f31297f968105865/docs/lab-notes/V072-NANBEIGE-YOGA-PARITY.md"
      }
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · warm edit",
      "context": "1,066 cached → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 90.61,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 15.2
        }
      ],
      "evidence": {
        "label": "Post-fix measurements",
        "url": "https://github.com/oxstack/oxe/blob/de59cf23bd07c0db64885d45f31297f968105865/docs/lab-notes/V072-NANBEIGE-YOGA-PARITY.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · prefill",
      "context": "2,129 fresh → 64 · Q4_K_M",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 501.8,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 521.0
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · cold edit",
      "context": "983 fresh → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 65.8,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 52.1
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "MiniCPM5 · warm edit",
      "context": "983 cached → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 170.4,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 51.3
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · prefill",
      "context": "5,548 fresh → 64 · UD-Q4_K_S",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 199.7,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 165.9
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · cold edit",
      "context": "985 fresh → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 37.0,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 23.5
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Qwen4 · warm edit",
      "context": "985 cached → 192 · UD-Q4_K_S",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 100.4,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 29.6
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · prefill",
      "context": "2,414 fresh → 64 · Q6_K",
      "metric": "prefill",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 346.5,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 367.1
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · cold edit",
      "context": "1,066 fresh → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 43.2,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 15.3
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md"
      }
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB · Linux",
      "title": "Nanbeige · warm edit",
      "context": "1,066 cached → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 80.8,
          "highlight": true
        },
        {
          "label": "oxe plain",
          "value": 11.4
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md"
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
          "value": 990.7,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 899.4
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 131.4,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 93.0
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 219.0,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 93.4
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 615.8,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 564.9
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 131.5,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 42.8
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 167.7,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 42.5
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 375.3,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 350.4
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 53.7,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 34.9
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 85.5,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 34.9
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 98.2,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 89.4
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 979.2,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 834.1
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
      }
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB · macOS",
      "title": "MiniCPM5 · code decode",
      "context": "44 fresh → 160 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 121.1,
          "highlight": true
        },
        {
          "label": "llama.cpp Metal",
          "value": 97.8
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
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
          "value": 21.97,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 27.71
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "MiniCPM5 · cold edit",
      "context": "983 fresh → 192 · Q4_K_M",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 5.39,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 9.19
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md"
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
          "value": 6.9,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 8.71
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md"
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
          "value": 52.58,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 29.6
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md"
      }
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB · Linux",
      "title": "Nanbeige · cold edit",
      "context": "1,066 fresh → 192 · Q6_K",
      "metric": "decode",
      "unit": "tok/s",
      "series": [
        {
          "label": "oxe strict",
          "value": 19.285,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 5.05
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md"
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
          "value": 32.12,
          "highlight": true
        },
        {
          "label": "llama.cpp CPU",
          "value": 5.06
        }
      ],
      "evidence": {
        "label": "Measurements and hashes",
        "url": "https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md"
      }
    }
  ],
  "highlights": [
    {
      "value": "208.8",
      "unit": "tok/s",
      "label": "X Elite · MiniCPM5",
      "context": "Warm edit · 983 cached → 192 in 921 ms",
      "url": "https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md"
    },
    {
      "value": "170.4",
      "unit": "tok/s",
      "label": "X Plus · MiniCPM5",
      "context": "Warm edit · 983 cached → 192 in 1,128 ms",
      "url": "https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md"
    },
    {
      "value": "16/16",
      "unit": "wins",
      "label": "M4 Pro · HTTP wall time",
      "context": "Qwen4 warm edit · 1,154 vs 4,558 ms with llama.cpp Metal",
      "url": "https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md"
    },
    {
      "value": "32.12",
      "unit": "tok/s",
      "label": "M2 · Nanbeige",
      "context": "Warm edit · 1,066 cached → 192 in 5,980 ms",
      "url": "https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md"
    }
  ],
  "handoff": {
    "title": "Earlier chat-to-image handoff",
    "detail": "Historical X Plus test at 256×256. The v0.7.2 image measurements below use 512×512 and exclude chat handoff.",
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
  "verification": "Greedy responses matched plain oxe · X Elite 36/36 plus 18/18 after the Nanbeige fix · X Plus 45/45 · M4 Pro 48/48 · M2 30/30"
}
```

## Methodology
### How we measured
The v0.7.2 release candidate used [8f3a8b6](https://github.com/oxstack/oxe/commit/8f3a8b62027a07cf38b3f7e1625b935b73117cbd) with a separate DSP fix for X Elite Nanbeige. Base LLM IDs select strict, 0-ULP lossless verification. Greedy checks compare visible responses with plain oxe on the same backend. They do not measure logit ULP distances or test sampling.

Each oxe rate and HTTP time is the independent median of three fresh speculative servers at temperature zero with 16,384 tokens of context. Prefill covers the entire uncached prompt. Decode covers generated tokens. Cold edits reuse nothing. Warm edits repeat the same prompt with full oxe cache reuse. Wall time covers the nonstreaming loopback request through the response.

MiniCPM5-15B-A2.5B Q4_K_M uses DSpark, Qwen4-35B-A3B UD-Q4_K_S uses a DFlash2 BF16 file and Nanbeige4.3-3B Q6_K uses DFlash2 Q4_K_M.

#### Snapdragon X Elite · Linux · 32 GiB

12 cores · Hexagon v73. MiniCPM5 and Qwen4 each matched 18/18. Nanbeige matched 18/18 after the Q6_K fix. [Original runs](https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md) used automatic NPU prefill. The [post-fix Nanbeige runs](https://github.com/oxstack/oxe/blob/de59cf23bd07c0db64885d45f31297f968105865/docs/lab-notes/V072-NANBEIGE-YOGA-PARITY.md) also passed 10/10 stress cases and 10,240/10,240 hardware replays. Only the three full post-fix passes contribute Nanbeige medians. The original suite recorded 1.33 ms median HTTP time beyond prompt and decode. The plain bars show one control pass per model.

#### Snapdragon X Plus · Linux · 32 GiB

8 cores · Hexagon v73. All 45 responses matched. Qwen4 kept 223–226 of 256 experts per layer resident in speculative runs. [Single-slot runs](https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md) used the installed v0.7.1 DSP and automatic W8 dense prefill. Both Snapdragon benchmark scopes recorded 0 B swap. The plain bars show one control pass per model.

#### Apple M4 Pro · macOS · 48 GiB

Automatic Metal · 48/48 matches. Against fresh llama.cpp Metal runs, oxe won 16/16 HTTP wall times, 14/16 decode rates and 7/13 prefills. [Three-pass medians](https://github.com/oxstack/oxe/blob/96b702bb6628fa682831957354f9542dd7a01611/docs/lab-notes/V072-APPLE-M4-PRO-FINAL.md) compare oxe with llama.cpp Metal `a4b2f3b` on macOS 27.2.1. Defender used CPU during all 48 strict requests. Its effect is unknown. Median HTTP time beyond server prefill and decode was 7.925 ms, including other request work. Peak process RSS was 20.94 GiB and sampled idle CPU was 0%.

Each pair shows **oxe / llama.cpp Metal**. Warm cache reuse differs across engines.

| Request | Tokens in / out | Prefill tok/s | Decode tok/s | HTTP ms |
| --- | ---: | ---: | ---: | ---: |
| MiniCPM5 summary 2k | 2129 / 64 | 990.7 / 899.4 | 98.2 / 89.4 | 2805 / 3079 |
| MiniCPM5 prose | 32 / 128 | 235.3 / 303.6 | 119.3 / 96.8 | 1220 / 1418 |
| MiniCPM5 code | 44 / 160 | 258.9 / 344.9 | 121.1 / 97.8 | 1499 / 1754 |
| MiniCPM5 edit cold | 983 / 192 | 914.9 / 922.9 | 131.4 / 93.0 | 2564 / 3119 |
| MiniCPM5 edit warm | 983 / 192 | — | 219.0 / 93.4 | 882 / 2073 |
| MiniCPM5 summary 4k | 3942 / 64 | 979.2 / 834.1 | 80.3 / 82.5 | 4826 / 5499 |
| Qwen4 summary 6k | 5548 / 64 | 615.8 / 564.9 | 57.4 / 42.0 | 10138 / 11332 |
| Qwen4 prose | 44 / 128 | 144.0 / 131.4 | 56.4 / 42.8 | 2581 / 3305 |
| Qwen4 code | 53 / 160 | 177.2 / 165.3 | 63.5 / 43.3 | 2815 / 3994 |
| Qwen4 edit cold | 985 / 192 | 547.3 / 573.9 | 131.5 / 42.8 | 3341 / 6181 |
| Qwen4 edit warm | 985 / 192 | — | 167.7 / 42.5 | 1154 / 4558 |
| Nanbeige summary 2k | 2414 / 64 | 375.3 / 350.4 | 30.4 / 33.3 | 8533 / 8783 |
| Nanbeige prose | 54 / 128 | 183.0 / 292.9 | 40.0 / 36.2 | 3512 / 3689 |
| Nanbeige code | 65 / 160 | 204.3 / 248.2 | 38.6 / 36.3 | 4492 / 4648 |
| Nanbeige edit cold | 1066 / 192 | 375.4 / 362.0 | 53.7 / 34.9 | 6437 / 8413 |
| Nanbeige edit warm | 1066 / 192 | — | 85.5 / 34.9 | 2256 / 5513 |

#### Apple M2 · Linux · 16 GiB

CPU · 30/30 matches. MiniCPM5 ran under memory pressure with 0 B of benchmark swap. The llama.cpp CPU bars show one fresh pass. [Fresh comparisons](https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md) used llama.cpp 1.1.1-dev with an unknown commit. MiniCPM5 incurred 3.94–5.42 million major faults per completed pass. Two incomplete attempts were excluded. Nanbeige is the better fit here.

A [separate llama.cpp Vulkan probe](https://github.com/oxstack/oxe/blob/eeb3adf98cccc5ba6b207f645eec9890fdb67260/docs/lab-notes/V072-APPLE-M2-LINUX-FINAL.md#vulkan-probe) on Borealis (derived from Honeykrisp) offloaded all 45 Nanbeige layers. Prose (54 in → 128 out) reached 63.46 prefill and 9.48 decode tok/s versus 38.61 and 12.52 for oxe CPU. Vulkan was outside the parity checks.

#### Generate images on Snapdragon X Linux

| 512×512 · seed 7 | `:fast` (default) | `:turbo` | `:strict` |
|---|---:|---:|---:|
| [Ideogram 4.6 · X Elite](https://github.com/oxstack/oxe/blob/57b481d3edeaf567d01d32496eef28d75e0bb008/docs/lab-notes/V072-SNAPDRAGON-X-ELITE-FINAL.md#ideogram-46) | 69.28 s | 48.56 s | Unmeasured |
| [FLUX.2 Klein · X Plus](https://github.com/oxstack/oxe/blob/96d49e949adc1fd7ce597bd469cdf34b5ab696d7/docs/lab-notes/V072-SNAPDRAGON-X-PLUS-FINAL.md#flux2-klein-at-512--512) | 26.29 s | 22.09 s | Unmeasured |

Each cell represents one run. Ideogram used W4A8 with a warm packed cache and timed the job before export (8 then 6 steps). FLUX timed four steps over HTTP, fast first and turbo second on one server. The FLUX PNG hashes matched for this seed. Accelerated modes can change pixels. `:strict` selects the FP32 reference.

## Quickstart
### Install oxe and a model
Use `oxe pull auto` to register a model and its drafter, then `oxe run auto` to chat. Run `oxe start --check` to probe hardware and time a short reply. The `oxe serve` router handles concurrent requests and supports native Anthropic `/v1/messages` alongside OpenAI routes. Universal GGUF expands architecture support. Compatible Hugging Face safetensors and MLX-4bit checkpoints can also load from local directories.

For v0.7.2, install GitHub CLI with `gh attestation verify`. The installer verifies the latest stable archive and chooses a model and companion drafter for your RAM.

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
