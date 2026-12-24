# oxe

## Homepage
### Code locally on Snapdragon and Mac
Qwen4 handles warm edits at **140.15 tok/s** on Snapdragon X Elite and **167.39 tok/s** on Apple M4 Pro. Compare exact and speed modes on four chips.

[Explore oxe](/oxe)

## Hero
### Why choose oxe?
Keep your code on your machine. Run Qwen4 at **64.3×** the warm edit throughput of llama.cpp on Snapdragon X Elite, or switch to lossless `:strict` and still get **58.52×**.

- [Compare results](#benchmarks)
- [Get Arcade for Mac](https://github.com/oxstack/oxe/releases/latest/download/OXE-Arcade-darwin-aarch64.dmg)
- [Linux & CLI](#quickstart)

## Benchmarks
### oxe vs llama.cpp

| Hardware and model | Engine | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|
| Snapdragon X Elite · Qwen4-35B-A3B | oxe :strict | 390.47 (6.84×) | 33.74 (15.55×) | 43.20 (19.55×) | 88.36 (40.53×) | 127.57 (58.52×) |
| Speed mode | oxe :fast/:turbo | 380.68 :turbo | 44.90 (20.69×) :fast | 53.21 (24.08×) :turbo | 113.77 (52.19×) :turbo | 140.15 (64.29×) :turbo |
| 32 GiB · Linux · UD-Q4_K_S | llama.cpp v1.2.0 | 57.11 | 2.17 | 2.21 | 2.18 | 2.18 |
| Snapdragon X Elite · MiniCPM5-15B-A2.5B | oxe :strict | 710.93 (7.02×) | 60.15 (12.58×) | 50.87 (10.30×) | 91.11 (19.51×) | 166.22 (35.59×) |
| Speed mode | oxe :fast/:turbo | 970.30 (9.57×) :fast | 68.31 (14.29×) :turbo | 64.96 (13.15×) :fast | 92.24 (19.75×) :turbo | 209.11 (44.78×) :fast |
| 32 GiB · Linux · Q4_K_M + DSpark | llama.cpp v1.2.0 | 101.34 | 4.78 | 4.94 | 4.67 | 4.67 |
| Apple M4 Pro · Qwen4-35B-A3B | oxe :strict | 710.18 (1.34×) | 73.81 (1.69×) | 77.25 (1.77×) | 127.03 (2.90×) | 152.88 (3.51×) |
| Speed mode | oxe :fast/:turbo | — | — | — | 143.31 (3.27×) :turbo | 167.39 (3.84×) :turbo |
| 48 GiB · Metal · UD-Q4_K_S | llama.cpp v1.2.0 | 528.09 | 43.74 | 43.62 | 43.76 | 43.54 |
| Snapdragon X Plus · MiniCPM5-15B-A2.5B | oxe :strict | 483.15 (4.56×) | 49.91 (1.16×) | 49.95 (1.06×) | 69.88 (2.55×) | 125.31 (5.09×) |
| Speed mode | oxe :fast/:turbo | 752.44 (7.10×) :fast | 57.16 (1.33×) :turbo | 54.09 (1.15×) :fast | 112.52 (4.11×) :fast | 155.85 (6.34×) :fast |
| 32 GiB · Linux · Q4_K_M + DSpark | llama.cpp a4b2f3b | 106.0 | 43.1 | 47.0 | 27.4 | 24.6 |
| Snapdragon X Plus · Qwen4-35B-A3B | oxe :strict | 237.29 | 38.52 (1.90×) | 42.04 (1.97×) | 67.82 (4.06×) | 92.25 (8.31×) |
| Speed mode | oxe :fast/:turbo | — | 41.69 (2.05×) :turbo | 45.64 (2.14×) :turbo | 72.74 (4.36×) :fast | 94.78 (8.54×) :turbo |
| 32 GiB · Linux · UD-Q4_K_S | llama.cpp archived | — | 20.3 | 21.3 | 16.7 | 11.1 |
| Snapdragon X Plus · Nanbeige4.3-3B | oxe :strict | 249.53 | 27.80 (2.03×) | 25.38 (1.80×) | 41.04 (4.02×) | 70.56 (7.06×) |
| Speed mode | oxe :fast/:turbo | 251.06 :fast | 29.85 (2.18×) :turbo | 30.24 (2.14×) :turbo | 44.91 (4.40×) :fast | — |
| 32 GiB · Linux · Q6_K + DFlash2 | llama.cpp archived | — | 13.7 | 14.1 | 10.2 | 10.0 |
| Apple M2 · MiniCPM5-15B-A2.5B | oxe :strict | 85.32 (2.18×) | 12.46 (1.10×) | 13.22 (1.04×) | 7.23 (0.88×) | 63.23 (3.70×) |
| Speed mode | oxe :fast/:turbo | 95.36 (2.44×) :turbo | 15.11 (1.34×) :turbo | 17.63 (1.38×) :turbo | 11.35 (1.38×) :turbo | 75.00 (4.39×) :turbo |
| 16 GiB · Linux CPU · Q4_K_M + SAM | llama.cpp v1.2.0 | 39.07 | 11.29 | 12.74 | 8.24 | 17.09 |
| Apple M2 · Nanbeige4.3-3B | oxe :strict | 49.29 (1.92×) | 10.32 (1.49×) | 19.88 (2.73×) | 9.25 (1.37×) | 38.92 (5.72×) |
| Speed mode | oxe :fast/:turbo | 49.37 (1.92×) :turbo | 11.11 (1.60×) :turbo | 19.90 (2.74×) :turbo | 12.30 (1.82×) :fast | — |
| 16 GiB · Linux CPU · Q6_K + DFlash2 | llama.cpp v1.2.0 | 25.70 | 6.95 | 7.27 | 6.76 | 6.80 |

- **X Elite** ran MiniCPM5 at 16K context with 11 decode cores. Both Snapdragon chips used W4A8 HMX for MiniCPM5 fast prefill. Qwen4 prefill on X Elite was faster in strict mode than turbo (380.68 tok/s).
- **M4 Pro** used default Metal settings for Qwen4. A Metal fallback bug affected prose and code in `:fast` and `:turbo`. Those results are omitted pending a fix targeted for v0.9.10. With Tiles=1, strict prose, code and cold edits reached 76.91, 82.19 and 136.41 tok/s. At 16K, prefill reached 727.21 tok/s.
- **Metal throughput** for MiniCPM5 in plain strict mode was 1,005.17 tok/s on prefill and 107.19 on prose. DSpark reached 188.99 in strict and 203.79 in fast on warm edits. Qwen4 delivered 106.45 aggregate tok/s at B=8.
- **X Plus** uses archived llama.cpp runs, including a4b2f3b for MiniCPM5. Qwen4 and Nanbeige have no matching prefill baseline. Their 4K rates appear under Find your chip.
- **M2** MiniCPM5 cold edits in strict mode reached 0.88× the baseline. Turbo reached 1.38×.

### More flagship workloads

These runs have no matching llama.cpp baseline. The Mistral figures include earlier full-residency measurements.

#### Snapdragon X Elite · Mistral NemoChonk-Nano-95B

**66.24 tok/s** on warm edits with a 95B MoE in 32 GiB of RAM. Rust reached **31.30** and prose **24.49 tok/s** in [v0.9.4](lab-notes/V094-SNAPDRAGON-X-ELITE.md) `:fast`. OXQ2H-TITAN kept all 14,848 experts resident in 22.95 GiB with zero misses.

In [v0.9.3](lab-notes/V093-SNAPDRAGON-X-ELITE-FINAL.md) `:strict`, q45_had + MXFP4 used 19.74 GiB. HMX reached **146.47** on 4K prefill, with 21.57 on prose, 13.46 on code and **35.31 tok/s** on warm edits.

#### Apple M4 Pro · MiniCPM5-15B on Metal

**1,005 tok/s** on 4K prefill with plain Metal in `:strict`. Prose reached **107.2 tok/s** and code reached **101.38 tok/s**.

With DSpark, warm edits hit **189.0 tok/s** in `:strict` and **203.8 tok/s** in `:fast`, peaking at 222.16 tok/s. Resident memory stayed within 9.1–10.0 GiB with 0 B growth.

#### Apple M4 Pro · Batched Qwen4

**106.5 tok/s** across eight requests on Metal. Four requests reached **104.27 tok/s** (+6.99%). Neither batch increased memory use.

#### Apple M4 Pro · FLUX.2 Klein 4B

**3.62×** for four DiT steps on resident Metal at 1024². A synthetic full-depth engineering replay cut DiT time from 116.37 to 32.11 seconds. Winograd accelerated the VAE **1.73×**, from 4.21 to 2.44 seconds.

### Find your chip

Explore throughput on each platform, including workloads without a baseline.

```oxe-benchmarks
{
  "schemaVersion": 1,
  "release": "v0.9.9",
  "releaseLabel": "Measured on oxe v0.9.9",
  "sourceLabel": "View the pinned showcase on GitHub",
  "platforms": [
    "Snapdragon X Elite",
    "Apple M4 Pro",
    "Snapdragon X Plus",
    "Apple M2"
  ],
  "verification": "Strict mode matched every tested token. Both Snapdragon runs used 0 B swap and lost 0 B of CMA memory.",
  "highlights": [
    {
      "value": "64.3×",
      "unit": "warm edit",
      "label": "Qwen4 · X Elite",
      "context": "140.15 tok/s in :turbo vs 2.18 in llama.cpp",
      "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-SNAPDRAGON-X-ELITE-FINAL.md"
    },
    {
      "value": "9.57×",
      "unit": "4K prefill",
      "label": "MiniCPM5 · X Elite",
      "context": "970 tok/s with :fast on Hexagon HMX",
      "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-SNAPDRAGON-X-ELITE-FINAL.md"
    },
    {
      "value": "3.84×",
      "unit": "warm edit",
      "label": "Qwen4 · M4 Pro",
      "context": "167 tok/s with :turbo on Metal",
      "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-APPLE-M4-PRO-FINAL.md"
    },
    {
      "value": "95B",
      "unit": "in 23 GiB",
      "label": "Mistral · X Elite",
      "context": "NemoChonk-Nano · fully resident in :fast (v0.9.4)",
      "url": "https://github.com/oxstack/oxe/blob/60d6768157fb85321ed80d335eaa7f63ce24a376/docs/lab-notes/V094-SNAPDRAGON-X-ELITE.md"
    }
  ],
  "charts": [
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB",
      "metric": "decode",
      "unit": "tok/s",
      "title": "Warm edits · exact",
      "context": "Lossless decoding on Oryon",
      "evidence": {
        "label": "X Elite lab notes",
        "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-SNAPDRAGON-X-ELITE-FINAL.md"
      },
      "series": [
        {
          "label": "MiniCPM5",
          "value": 166.22,
          "highlight": true
        },
        {
          "label": "Qwen4",
          "value": 127.57,
          "highlight": false
        }
      ]
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB",
      "metric": "decode",
      "unit": "tok/s",
      "title": "Mistral · partial residency",
      "context": "8.8–10.9 GiB RSS · 12/12 parity",
      "evidence": {
        "label": "X Elite RC lab notes",
        "url": "https://github.com/oxstack/oxe/blob/60d6768157fb85321ed80d335eaa7f63ce24a376/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md"
      },
      "series": [
        {
          "label": "4K prefill",
          "value": 113.03,
          "highlight": true
        },
        {
          "label": "Prose",
          "value": 23.19,
          "highlight": false
        },
        {
          "label": "Code",
          "value": 20.41,
          "highlight": false
        },
        {
          "label": "Warm edit",
          "value": 49.94,
          "highlight": false
        }
      ]
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB",
      "metric": "prefill",
      "unit": "tok/s",
      "title": "MiniCPM5 · 4K prefill",
      "context": "Strict Metal throughput",
      "evidence": {
        "label": "Metal lab notes",
        "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-APPLE-M4-PRO-FINAL.md"
      },
      "series": [
        {
          "label": "Plain",
          "value": 1005.17,
          "highlight": true
        },
        {
          "label": "DSpark",
          "value": 984.42,
          "highlight": false
        }
      ]
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB",
      "metric": "decode",
      "unit": "tok/s",
      "title": "MiniCPM5 · DSpark",
      "context": "Metal decoding by workload",
      "evidence": {
        "label": "Metal lab notes",
        "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-APPLE-M4-PRO-FINAL.md"
      },
      "series": [
        {
          "label": "Prose · :turbo",
          "value": 85.95,
          "highlight": false
        },
        {
          "label": "Cold edit · :strict",
          "value": 124.93,
          "highlight": false
        },
        {
          "label": "Cold edit · :turbo",
          "value": 130.23,
          "highlight": false
        },
        {
          "label": "Warm edit · :strict",
          "value": 188.99,
          "highlight": false
        },
        {
          "label": "Warm edit · :fast",
          "value": 203.79,
          "highlight": true
        }
      ]
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB",
      "metric": "prefill",
      "unit": "tok/s",
      "title": "4K prefill · exact",
      "context": "Hexagon HMX",
      "evidence": {
        "label": "X Plus lab notes",
        "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-SNAPDRAGON-X-PLUS-FINAL.md"
      },
      "series": [
        {
          "label": "MiniCPM5",
          "value": 483.15,
          "highlight": true
        },
        {
          "label": "Qwen4",
          "value": 237.29,
          "highlight": false
        },
        {
          "label": "Nanbeige",
          "value": 249.53,
          "highlight": false
        }
      ]
    },
    {
      "buyerGroup": "plus",
      "ramBadge": "32 GiB",
      "metric": "prefill",
      "unit": "tok/s",
      "title": "4K prefill · speed mode",
      "context": "Fast prefill on X Plus",
      "evidence": {
        "label": "X Plus lab notes",
        "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-SNAPDRAGON-X-PLUS-FINAL.md"
      },
      "series": [
        {
          "label": "MiniCPM5 · :fast",
          "value": 752.44,
          "highlight": true
        },
        {
          "label": "Nanbeige · :fast",
          "value": 251.06,
          "highlight": false
        }
      ]
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB",
      "metric": "decode",
      "unit": "tok/s",
      "title": "Warm edits · exact",
      "context": "CPU decoding",
      "evidence": {
        "label": "M2 lab notes",
        "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-APPLE-M2-LINUX-FINAL.md"
      },
      "series": [
        {
          "label": "MiniCPM5",
          "value": 63.23,
          "highlight": true
        },
        {
          "label": "Nanbeige",
          "value": 38.92,
          "highlight": false
        }
      ]
    },
    {
      "buyerGroup": "m2",
      "ramBadge": "16 GiB",
      "metric": "decode",
      "unit": "tok/s",
      "title": "Code · turbo",
      "context": "CPU decoding",
      "evidence": {
        "label": "M2 lab notes",
        "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-APPLE-M2-LINUX-FINAL.md"
      },
      "series": [
        {
          "label": "MiniCPM5",
          "value": 17.63,
          "highlight": false
        },
        {
          "label": "Nanbeige",
          "value": 19.9,
          "highlight": true
        }
      ]
    }
  ],
  "hardwareTiers": {
    "title": "What fits in your RAM?",
    "groups": [
      {
        "id": "elite",
        "title": "Snapdragon X Elite",
        "detail": "Linux · Hexagon v73 HMX + 12 Oryon cores · 96/96 strict parity"
      },
      {
        "id": "m4",
        "title": "Apple M4 Pro",
        "detail": "macOS · Metal · 2,208/2,208 exact tokens per model · 0 B growth"
      },
      {
        "id": "plus",
        "title": "Snapdragon X Plus",
        "detail": "Linux · Hexagon v73 HMX + 8 Oryon cores · 45/45 strict parity"
      },
      {
        "id": "m2",
        "title": "Apple M2",
        "detail": "Omarchy Linux · CPU · 780/780 strict parity · 0 B swap"
      }
    ],
    "tiers": [
      {
        "title": "48 GiB · Apple M4 Pro",
        "capacityGiB": 48,
        "detail": "macOS · Metal · 2,208/2,208 exact tokens per model · 0 B growth",
        "models": [
          {
            "name": "Qwen4-35B",
            "detail": "Metal · 0 B growth at B=4 and B=8",
            "evidence": {
              "label": "Metal lab notes",
              "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-APPLE-M4-PRO-FINAL.md"
            }
          },
          {
            "name": "MiniCPM5-15B",
            "detail": "Resident Metal · 0 B growth",
            "evidence": {
              "label": "Metal lab notes",
              "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-APPLE-M4-PRO-FINAL.md"
            },
            "ram": {
              "minGiB": 9.1,
              "maxGiB": 10,
              "basis": "RSS"
            }
          }
        ]
      },
      {
        "title": "32 GiB · Snapdragon X Elite",
        "capacityGiB": 32,
        "detail": "Linux · Hexagon v73 HMX + 12 Oryon cores · 96/96 strict parity",
        "models": [
          {
            "name": "Qwen4-35B",
            "detail": "256/256 experts resident · 40/40 warm layers",
            "evidence": {
              "label": "X Elite lab notes",
              "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-SNAPDRAGON-X-ELITE-FINAL.md"
            }
          },
          {
            "name": "MiniCPM5-15B",
            "detail": "16K context · DSpark · 11 decode cores",
            "evidence": {
              "label": "X Elite lab notes",
              "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-SNAPDRAGON-X-ELITE-FINAL.md"
            }
          },
          {
            "name": "Mistral NemoChonk-Nano-95B",
            "detail": "OXQ2H-TITAN · full residency in :fast",
            "evidence": {
              "label": "Mistral lab notes",
              "url": "https://github.com/oxstack/oxe/blob/60d6768157fb85321ed80d335eaa7f63ce24a376/docs/lab-notes/V094-SNAPDRAGON-X-ELITE.md"
            },
            "ram": {
              "minGiB": 22.95,
              "maxGiB": 22.95,
              "basis": "RSS"
            }
          }
        ]
      },
      {
        "title": "32 GiB · Snapdragon X Plus",
        "capacityGiB": 32,
        "detail": "Linux · Hexagon v73 HMX + 8 Oryon cores · 45/45 strict parity",
        "models": [
          {
            "name": "MiniCPM5-15B",
            "detail": "DSpark · W4A8 fast prefill",
            "evidence": {
              "label": "X Plus lab notes",
              "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-SNAPDRAGON-X-PLUS-FINAL.md"
            }
          },
          {
            "name": "Qwen4-35B",
            "detail": "85% resident",
            "evidence": {
              "label": "X Plus lab notes",
              "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-SNAPDRAGON-X-PLUS-FINAL.md"
            }
          },
          {
            "name": "Nanbeige4.3-3B",
            "detail": "Q6_K with DFlash2",
            "evidence": {
              "label": "X Plus lab notes",
              "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-SNAPDRAGON-X-PLUS-FINAL.md"
            }
          }
        ]
      },
      {
        "title": "16 GiB · Apple M2 Linux",
        "capacityGiB": 16,
        "detail": "Omarchy Linux · CPU · 780/780 strict parity · 0 B swap",
        "models": [
          {
            "name": "MiniCPM5-15B",
            "detail": "SAM · llama.cpp used 7.99 GiB",
            "evidence": {
              "label": "M2 lab notes",
              "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-APPLE-M2-LINUX-FINAL.md"
            },
            "ram": {
              "minGiB": 7.15,
              "maxGiB": 7.15,
              "basis": "RSS"
            }
          },
          {
            "name": "Nanbeige4.3-3B",
            "detail": "DFlash2 · llama.cpp used 7.74 GiB",
            "evidence": {
              "label": "M2 lab notes",
              "url": "https://github.com/oxstack/oxe/blob/main/docs/lab-notes/V099-APPLE-M2-LINUX-FINAL.md"
            },
            "ram": {
              "minGiB": 5.71,
              "maxGiB": 5.71,
              "basis": "RSS"
            }
          }
        ]
      }
    ]
  }
}
```

## Methodology
### How we measured

The comparison uses physical runs of oxe v0.9.9 (`60d67681`). Each multiplier compares the fastest shown rate with llama.cpp on the same chip, model and workload. X Plus uses archived baselines. All other comparisons use llama.cpp v1.2.0. Rates and multipliers are rounded separately.

**4K prefill** measures prompt processing. **Prose** and **Code** measure generation. **Cold edit** starts fresh. **Warm edit** reuses cached tokens.

**Exact** uses `:strict` for lossless decoding. **Speed mode** shows the faster measured `:fast` or `:turbo` result when it beats strict. These modes can change the output. On Apple M2, oxe used 10.5%–26.1% less RAM than llama.cpp.

For full setup, run-by-run logs and parity tables, see the v0.9.9 lab notes for [Snapdragon X Elite](lab-notes/V099-SNAPDRAGON-X-ELITE-FINAL.md), [Apple M4 Pro](lab-notes/V099-APPLE-M4-PRO-FINAL.md), [Snapdragon X Plus](lab-notes/V099-SNAPDRAGON-X-PLUS-FINAL.md), and [Apple M2 Linux](lab-notes/V099-APPLE-M2-LINUX-FINAL.md).

## Quickstart
### Install oxe and a model
#### macOS (Apple Silicon · recommended)

[Download OXE Arcade (.dmg)](https://github.com/oxstack/oxe/releases/latest/download/OXE-Arcade-darwin-aarch64.dmg) — signed and Apple-notarized disk image for macOS 15+ arm64. Drag **OXE Arcade** into Applications. The app bundles `oxe` and `oxe-server` with no GitHub CLI (`gh`), Homebrew, or Terminal setup required.

Inside Arcade, start the local engine, pull LLMs or **FLUX.2 Klein** in one click with live resumable download progress, and connect coding agents. Open **Settings** to add `oxe` to Terminal (`Install 'oxe' in Terminal`), enable login services, and install signed updates with **Install & Restart**.

#### Linux & CLI installer

[Download OXE Arcade for ARM64 Linux](https://github.com/oxstack/oxe/releases/latest/download/oxe-arcade-linux-aarch64.tar.gz) for the desktop app.

Use `oxe pull auto` to register a model and any required drafter, then `oxe run auto` to chat. Run `oxe start --check` to probe hardware and time a short reply. The `oxe serve` router handles concurrent requests and supports native Anthropic `/v1/messages` alongside OpenAI routes. Universal GGUF expands architecture support. Compatible Hugging Face safetensors and MLX-4bit checkpoints can also load from local directories.

For the command-line installer, install GitHub CLI with `gh attestation verify`. The installer verifies the latest stable archive and chooses a model for your RAM.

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

- **Snapdragon X Elite and X Plus · Linux arm64** — The Open-LLVM Hexagon v73 build needs no vendor SDK. The device still needs firmware, the matching shell and FastRPC.
- **Apple Silicon · macOS 15+ arm64** — Use the [signed OXE Arcade DMG](https://github.com/oxstack/oxe/releases/latest/download/OXE-Arcade-darwin-aarch64.dmg) (no `gh` or Homebrew needed), or the standalone CLI archive without Homebrew dependencies. [Mac requirements](../README.md#macos-arm64)
- **Apple Silicon · Linux** — [Linux preview and setup](../README.md#apple-silicon-linux-preview)

#### Update or try the preview

Run `oxe update --check` to check or `oxe update` to install. Service installs check for idle updates every six hours unless you pass `--no-auto-update`. For the [signed rolling build](https://github.com/oxstack/oxe/releases/tag/dev), append `--channel dev` to the installer command or run `oxe update --channel dev`. Return with `oxe update --channel stable`.

#### Give Qwen4 a separate 1M-token context

On Linux with an NVMe SSD, add `long_ctx_1m = true` under `[models.qwen4]` in the model configuration file, before the allocation budget table. Free port 8090 by stopping the standalone service or install with `--no-service`. Start or restart `oxe serve` and select `qwen4:1m`. The separate strict worker pages cold KV to SSD and leaves the base window unchanged. [Context setup](SERVE.md#optional-1m-token-context)

#### Add images and audio

[Register image manifests](IMAGES.md) for generation and edits. The same listener supports experimental Fish speech and realtime sessions. Transcription accepts fixtures only. [Audio setup](SERVE.md#audio-preview-in-v071) · [Serving guide](SERVE.md) · [Build from source](../README.md#build-from-source)
