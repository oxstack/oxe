# oxe

## Homepage
### Run coding agents locally
Serve Qwen4 with **oxe v0.11.2** on Snapdragon X Linux or Apple Silicon macOS. In a Snapdragon X Elite preview, continuous `:strict` batching defaults to four chats (**37.22 tok/s** shared prefix) and reached **50.63 tok/s** across eight chats (`OXE_BATCH_MAX_SEQS=8`), up from **27.06 tok/s** for one chat.

[Explore oxe](/oxe)

## Hero
### Connect Codex and Claude Code to one local Qwen4 model
Serve several chats on Snapdragon X Linux or Apple Silicon macOS. In the [v0.11.0 preview](../README.md#v0110-preview-measurements) on Snapdragon X Elite Linux, continuous `:strict` batching defaults to four chats (**37.22 tok/s** shared prefix) and reached **50.63 tok/s** across eight chats (`OXE_BATCH_MAX_SEQS=8`) versus **27.06 tok/s** for one chat, including prompt processing.

- [Compare results](#benchmarks)
- [Get Arcade for Mac](https://github.com/oxstack/oxe/releases/download/v0.11.2/OXE-Arcade-v0.11.2-darwin-aarch64.dmg)
- [Linux & CLI](#quickstart)

## Benchmarks
### oxe vs llama.cpp

These throughput results are from the v0.10.0 benchmark campaign on four physical chips. [Pinned v0.10.0 benchmark evidence](https://github.com/oxstack/oxe/blob/df598fa65444445d2244efc4281ad797e248cfd4/README.md#oxe-v0100-vs-llamacpp-v120)

| Hardware and model | Engine | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|---:|
| Snapdragon X Elite · Qwen4-35B-A3B | oxe :strict | 387.66 (6.79×) | 32.78 (15.11×) | 45.25 (20.48×) | 93.41 (42.85×) | 134.43 (61.67×) |
| Speed mode | oxe :fast/:turbo | 397.83 (6.97×) :turbo | 43.61 (20.10×) :fast | — | 126.82 (58.17×) :fast | 136.58 (62.65×) :turbo |
| 32 GiB · Linux · UD-Q4_K_S | llama.cpp v1.2.0 | 57.11 | 2.17 | 2.21 | 2.18 | 2.18 |
| Snapdragon X Elite · MiniCPM5-15B-A2.5B | oxe :strict | 815.55 (8.05×) | 62.32 (13.04×) | 50.17 (10.16×) | 54.61 (11.69×) | 228.08 (48.84×) |
| Speed mode | oxe :fast/:turbo | 997.73 (9.85×) :turbo | 70.36 (14.72×) :turbo | 82.73 (16.75×) :turbo | 115.88 (24.81×) :turbo | — |
| 32 GiB · Linux · Q4_K_M + DSpark | llama.cpp v1.2.0 | 101.34 | 4.78 | 4.94 | 4.67 | 4.67 |
| Apple M4 Pro · Qwen4-35B-A3B | oxe :strict | 707.18 (1.34×) | 75.06 (1.72×) | 81.14 (1.86×) | 139.68 (3.19×) | 164.96 (3.79×) |
| Speed mode | oxe :fast/:turbo | 708.27 (1.34×) :turbo | 77.52 (1.77×) :fast | 89.54 (2.05×) :turbo | 139.79 (3.19×) :turbo | 165.34 (3.80×) :fast |
| 48 GiB · Metal · UD-Q4_K_S | llama.cpp v1.2.0 | 528.09 | 43.74 | 43.62 | 43.76 | 43.54 |
| Snapdragon X Plus · MiniCPM5-15B-A2.5B | oxe :strict | 497.60 (4.69×) | 60.36 (1.40×) | 56.97 (1.21×) | 62.55 (2.28×) | 163.31 (6.64×) |
| Speed mode | oxe :fast/:turbo | 914.87 (8.63×) :turbo | 73.50 (1.71×) :turbo | 81.01 (1.72×) :fast | 134.76 (4.92×) :fast | 225.89 (9.18×) :turbo |
| 32 GiB · Linux · Q4_K_M + DSpark · 4-PD W4A8 + 2-PD W8 | llama.cpp a4b2f3b | 106.0 | 43.1 | 47.0 | 27.4 | 24.6 |
| Snapdragon X Plus · Qwen4-35B-A3B | oxe :strict | 236.67 | 34.71 (1.71×) | 38.02 (1.78×) | 74.79 (4.48×) | 116.64 (10.51×) |
| Speed mode | oxe :fast/:turbo | 245.32 :turbo | 39.34 (1.94×) :fast | 40.48 (1.90×) :turbo | — | 122.99 (11.08×) :turbo |
| 32 GiB · Linux · UD-Q4_K_S | llama.cpp archived | — | 20.3 | 21.3 | 16.7 | 11.1 |
| Snapdragon X Plus · Nanbeige4.3-3B | oxe :strict | 252.01 | 32.09 (2.34×) | 28.24 (2.00×) | 48.25 (4.73×) | 91.99 (9.20×) |
| Speed mode | oxe :fast/:turbo | — | — | 33.15 (2.35×) :fast | 49.21 (4.82×) :turbo | 92.57 (9.26×) :fast |
| 32 GiB · Linux · Q6_K + DFlash2 | llama.cpp archived | — | 13.7 | 14.1 | 10.2 | 10.0 |
| Apple M2 · MiniCPM5-15B-A2.5B | oxe :strict | 107.85 (2.76×) | 27.05 (2.40×) | 36.60 (2.87×) | 46.78 (5.68×) | 84.88 (4.97×) |
| Speed mode | oxe :fast/:turbo | 109.31 (2.80×) :fast | 30.46 (2.70×) :turbo | 43.75 (3.43×) :turbo | 52.68 (6.39×) :turbo | 97.89 (5.73×) :turbo |
| 16 GiB · Linux CPU · Q4_K_M + DSpark/SAM | llama.cpp v1.2.0 | 39.07 | 11.29 | 12.74 | 8.24 | 17.09 |
| Apple M2 · Nanbeige4.3-3B | oxe :strict | 52.03 (2.02×) | 9.70 (1.40×) | 24.65 (3.39×) | 25.24 (3.73×) | 45.15 (6.64×) |
| Speed mode | oxe :fast/:turbo | 52.26 (2.03×) :turbo | 9.82 (1.41×) :turbo | 26.37 (3.63×) :turbo | 28.28 (4.18×) :turbo | 45.51 (6.69×) :turbo |
| 16 GiB · Linux CPU · Q6_K + DFlash2 | llama.cpp v1.2.0 | 25.70 | 6.95 | 7.27 | 6.76 | 6.80 |

- **X Elite** ran MiniCPM5 at 16K context with 10d/8p Oryon pools and 4-PD W4A8 HMX (`997.73` median / `1,031.65` peak `:turbo`, `984.41` `:fast`; W8 `:turbo` `851.16`; `:turbo` cold edit peaked at `142.36` and warm edit peaked at `263.98`, while `:strict` median `228.08` led overall). Qwen4 held `255/256` experts resident with DFlash2, peaking at `416.39` 4K `:turbo` (`7.29×`) and `168.08` MTP-5 `:turbo` warm edit (`77.1×`).
- **M4 Pro** ran Qwen4 with default Metal settings across all three modes, reaching `716.47` `:strict` and `727.27` `:turbo` on 16K prefill. Opt-in resident Metal MiniCPM5 reached `1,005.64` 4K prefill and `231.83` `:strict` warm edit while cutting first-draft Metal submit overhead `>110×` (`106.63 ms → 0.96 ms` excluding GPU execution; end-to-end first-draft wall time `117.33 ms → 13.88 ms`, `8.45×`).
- **X Plus** used archived llama.cpp runs (`a4b2f3b` for MiniCPM5; Qwen4 and Nanbeige have no matching 4K baseline). For MiniCPM5, 2-PD W8 supplied `:strict` plus `:fast` cold edit (`134.76`) and `:turbo` warm edit (`225.89`), while lossy 4-PD W4A8 supplied 4K (`914.87` `:turbo` / `898.66` `:fast`), prose (`73.50` `:turbo`), and code (`81.01` `:fast`). Qwen4 MTP-5 rows use the higher-residency (`197–223/256`) X Plus Final receipt (where DFlash2 `:turbo` reached `318.35` 4K prefill), and Nanbeige ran on 7/7 quiet Oryon cores.
- **M2** ran under automatic thermal protection on 16 GiB Omarchy Linux with `0` major faults across all 164 timed requests of the primary matrix (and `0` on the conditioned repeat; unconditioned `nano-archive` had 2), `0 B` swap, and wins across all 10/10 strict and speed-mode workloads.

### More flagship workloads

These runs have no matching llama.cpp baseline. The Mistral figures include earlier full-residency measurements.

#### Snapdragon X Elite · Mistral NemoChonk-Nano-95B

**66.24 tok/s** on warm edits with a 95B MoE in 32 GiB of RAM. Rust reached **31.30** and prose **24.49 tok/s** in [v0.9.4](lab-notes/V094-SNAPDRAGON-X-ELITE.md) `:fast`. OXQ2H-TITAN kept all 14,848 experts resident in 22.95 GiB with zero misses.

In [v0.9.3](lab-notes/V093-SNAPDRAGON-X-ELITE-FINAL.md) `:strict`, q45_had + MXFP4 used 19.74 GiB. HMX reached **146.47** on 4K prefill, with 21.57 on prose, 13.46 on code and **35.31 tok/s** on warm edits.

#### Apple M4 Pro · MiniCPM5-15B on Metal

**1,005.64 tok/s** on 4K prefill with plain Metal in `:strict` (`82.72` prose, `82.01` code). With opt-in resident Metal + DSpark, warm edits hit **231.83 tok/s** in `:strict` (`231.84` `:fast`, `231.94` `:turbo`; `136.80` `:strict` cold edit), and first-draft Metal submit overhead fell from **106.63 ms to 0.96 ms** (`>110×` lower overhead excluding GPU execution; end-to-end first-draft wall time `117.33 ms → 13.88 ms`, `8.45×`; [Frontier 2 lab note](lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md)).

Default CPU/SME2 decode (with Metal prefill and adaptive drafter pause) reached **102.50** prose, **102.76** code, and **228.69 tok/s** warm edits in same-day `:strict` A/B (`90.7` / `88.8` / `196.8` pooled; [M4 Pro final lab note](lab-notes/V011-APPLE-M4-PRO-FINAL.md)).

#### Apple M4 Pro · Batched Qwen4

**106.45 tok/s** across eight requests (`B=8`) on Metal. Four requests (`B=4`) reached **104.27 tok/s** (`+6.99%`). Neither batch increased memory use (`0 B` growth; [v0.9.9 M4 Pro lab note](lab-notes/V099-APPLE-M4-PRO.md)).

#### FLUX.2 Klein 4B · Snapdragon & Apple M4 Pro

On Snapdragon X Elite at `512²` (warm medians, 4 steps, seed 7), FLUX.2 Klein reached **7.90 s** (`7.898 s`) in `:turbo` and **9.46 s** (`9.456 s`) in `:fast` with `4/4` byte-identical PNG SHA-256 per mode, `0 B` swap, and `0` CMA loss ([X Elite lab note](lab-notes/V011-SNAPDRAGON-X-ELITE-FINAL.md)).

On Snapdragon X Plus at `512²`, 3-pass medians reached **11.18 s** (`11.179 s`) in `:turbo` and **14.34 s** (`14.343 s`) in `:fast` (`3/3` identical PNG SHA-256; [X Plus lab note](lab-notes/V011-SNAPDRAGON-X-PLUS-FINAL.md)). On Apple M4 Pro, a synthetic full-depth `1024²` resident Metal engineering replay completed four DiT steps plus 64×64 Winograd VAE decode in **28.81 s** median with `0 B` allocation growth ([Frontier 2 lab note](lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md)).

### Find your chip

Explore throughput on each platform, including workloads without a baseline.

```oxe-benchmarks
{
  "schemaVersion": 1,
  "release": "v0.10.0",
  "releaseLabel": "Measured on oxe v0.10.0",
  "sourceLabel": "View the pinned showcase on GitHub",
  "platforms": [
    "Snapdragon X Elite",
    "Apple M4 Pro",
    "Snapdragon X Plus",
    "Apple M2"
  ],
  "verification": "Strict mode matched plain greedy decoding across all four chips (15/15 X Elite + 8/8 shadow-strict 0.0 KL, 45/45 X Plus, 63/63 M4 Pro, 128/128 M2 Linux). Every Linux scope recorded 0 B swap and 0 CMA allocation failures.",
  "highlights": [
    {
      "value": "62.65×",
      "unit": "warm edit",
      "label": "Qwen4 · X Elite",
      "context": "136.58 tok/s in :turbo (134.43 lossless :strict) vs 2.18 in llama.cpp",
      "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-SNAPDRAGON-X-ELITE-FINAL.md"
    },
    {
      "value": "9.85×",
      "unit": "4K prefill",
      "label": "MiniCPM5 · X Elite",
      "context": "997.73 tok/s median (1,031.65 peak) with 4-PD W4A8 on Hexagon HMX",
      "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-SNAPDRAGON-X-ELITE-FINAL.md"
    },
    {
      "value": "3.80×",
      "unit": "warm edit",
      "label": "Qwen4 · M4 Pro",
      "context": "165.34 tok/s in :fast (164.96 lossless :strict) on Metal",
      "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md"
    },
    {
      "value": "95B",
      "unit": "in 23 GiB",
      "label": "Mistral · X Elite",
      "context": "NemoChonk-Nano · 66.24 tok/s warm edit, fully resident in :fast (v0.9.4)",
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
        "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-SNAPDRAGON-X-ELITE-FINAL.md"
      },
      "series": [
        {
          "label": "MiniCPM5",
          "value": 228.08,
          "highlight": true
        },
        {
          "label": "Qwen4",
          "value": 134.43,
          "highlight": false
        }
      ]
    },
    {
      "buyerGroup": "elite",
      "ramBadge": "32 GiB",
      "metric": "prefill",
      "unit": "tok/s",
      "title": "MiniCPM5 · 4K prefill",
      "context": "Hexagon v73 HMX (4-PD W4A8 & 3-PD W8)",
      "evidence": {
        "label": "X Elite lab notes",
        "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-SNAPDRAGON-X-ELITE-FINAL.md"
      },
      "series": [
        {
          "label": ":turbo W4A8",
          "value": 997.73,
          "highlight": true
        },
        {
          "label": ":fast W4A8",
          "value": 984.41,
          "highlight": false
        },
        {
          "label": ":strict W8",
          "value": 815.55,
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
        "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md"
      },
      "series": [
        {
          "label": "Plain",
          "value": 1005.64,
          "highlight": true
        },
        {
          "label": "DSpark",
          "value": 962.56,
          "highlight": false
        }
      ]
    },
    {
      "buyerGroup": "m4",
      "ramBadge": "48 GiB",
      "metric": "decode",
      "unit": "tok/s",
      "title": "MiniCPM5 · Metal DSpark",
      "context": "Opt-in resident Metal (>110× lower first-draft overhead)",
      "evidence": {
        "label": "Metal lab notes",
        "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md"
      },
      "series": [
        {
          "label": "Prose · :strict",
          "value": 73.05,
          "highlight": false
        },
        {
          "label": "Code · :strict",
          "value": 73.72,
          "highlight": false
        },
        {
          "label": "Cold edit · :strict",
          "value": 136.8,
          "highlight": false
        },
        {
          "label": "Warm edit · :strict",
          "value": 231.83,
          "highlight": false
        },
        {
          "label": "Warm edit · :turbo",
          "value": 231.94,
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
      "context": "Hexagon v73 HMX",
      "evidence": {
        "label": "X Plus lab notes",
        "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-SNAPDRAGON-X-PLUS-FINAL.md"
      },
      "series": [
        {
          "label": "MiniCPM5",
          "value": 498.8,
          "highlight": true
        },
        {
          "label": "Nanbeige",
          "value": 252.01,
          "highlight": false
        },
        {
          "label": "Qwen4",
          "value": 236.67,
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
      "context": "4-PD W4A8 vs 2-PD W8 MiniCPM5 HMX",
      "evidence": {
        "label": "X Plus Frontier 1 lab notes",
        "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-FRONTIER1-SNAPDRAGON-X-PLUS-SILICON.md"
      },
      "series": [
        {
          "label": "MiniCPM5 W4A8 · :turbo",
          "value": 914.87,
          "highlight": true
        },
        {
          "label": "MiniCPM5 W4A8 · :fast",
          "value": 898.66,
          "highlight": false
        },
        {
          "label": "MiniCPM5 W8 · :turbo",
          "value": 528.04,
          "highlight": false
        },
        {
          "label": "MiniCPM5 W8 · :strict",
          "value": 497.6,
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
      "context": "Thermal-protected CPU · 0 major faults",
      "evidence": {
        "label": "M2 lab notes",
        "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-APPLE-M2-LINUX-FINAL.md"
      },
      "series": [
        {
          "label": "MiniCPM5",
          "value": 84.88,
          "highlight": true
        },
        {
          "label": "Nanbeige",
          "value": 45.15,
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
      "context": "Thermal-protected CPU · 0 B swap",
      "evidence": {
        "label": "M2 lab notes",
        "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-APPLE-M2-LINUX-FINAL.md"
      },
      "series": [
        {
          "label": "MiniCPM5",
          "value": 43.75,
          "highlight": true
        },
        {
          "label": "Nanbeige",
          "value": 26.37,
          "highlight": false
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
        "detail": "Linux · Hexagon v73 HMX + 12 Oryon cores · 15/15 strict parity · 0 B swap"
      },
      {
        "id": "m4",
        "title": "Apple M4 Pro",
        "detail": "macOS · Metal · 63/63 strict parity · 0 B growth on Klein 1024²"
      },
      {
        "id": "plus",
        "title": "Snapdragon X Plus",
        "detail": "Linux · Hexagon v73 HMX + 8 Oryon cores · 45/45 strict parity · 0 B swap"
      },
      {
        "id": "m2",
        "title": "Apple M2",
        "detail": "Omarchy Linux · CPU · 128/128 strict parity · 0 major faults · 0 B swap"
      }
    ],
    "tiers": [
      {
        "title": "48 GiB · Apple M4 Pro",
        "capacityGiB": 48,
        "detail": "macOS · Metal · 63/63 strict parity · 0 B growth on Klein 1024²",
        "models": [
          {
            "name": "Qwen4-35B",
            "detail": "Metal · 165.34 tok/s warm edit · 0 B growth at B=4 and B=8",
            "evidence": {
              "label": "Metal lab notes",
              "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md"
            }
          },
          {
            "name": "MiniCPM5-15B",
            "detail": "Metal 1,005.64 4K · 231.83 :strict warm edit · CPU/SME2 default",
            "evidence": {
              "label": "Metal lab notes",
              "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md"
            }
          }
        ]
      },
      {
        "title": "32 GiB · Snapdragon X Elite",
        "capacityGiB": 32,
        "detail": "Linux · Hexagon v73 HMX + 12 Oryon cores · 15/15 strict parity · 0 B swap",
        "models": [
          {
            "name": "Qwen4-35B",
            "detail": "255/256 experts resident with DFlash2 · 248/256 with MTP-5",
            "evidence": {
              "label": "X Elite lab notes",
              "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-SNAPDRAGON-X-ELITE-FINAL.md"
            },
            "ram": {
              "minGiB": 21.35,
              "maxGiB": 21.49,
              "basis": "RSS"
            }
          },
          {
            "name": "MiniCPM5-15B",
            "detail": "16K context · 4-PD W4A8 & 3-PD W8 · 10d/8p Oryon",
            "evidence": {
              "label": "X Elite lab notes",
              "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-SNAPDRAGON-X-ELITE-FINAL.md"
            },
            "ram": {
              "minGiB": 10.04,
              "maxGiB": 11.72,
              "basis": "RSS"
            }
          },
          {
            "name": "Mistral NemoChonk-Nano-95B",
            "detail": "OXQ2H-TITAN · 66.24 tok/s warm edit · full residency in :fast (v0.9.4)",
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
        "detail": "Linux · Hexagon v73 HMX + 8 Oryon cores · 45/45 strict parity · 0 B swap",
        "models": [
          {
            "name": "MiniCPM5-15B",
            "detail": "DSpark · 4-PD W4A8 (914.87 tok/s) & 2-PD W8",
            "evidence": {
              "label": "X Plus Frontier 1 lab notes",
              "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-FRONTIER1-SNAPDRAGON-X-PLUS-SILICON.md"
            },
            "ram": {
              "minGiB": 10.39,
              "maxGiB": 11.11,
              "basis": "RSS"
            }
          },
          {
            "name": "Qwen4-35B",
            "detail": "MTP-5 · 77–89% resident · 0 B swap",
            "evidence": {
              "label": "X Plus lab notes",
              "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-SNAPDRAGON-X-PLUS-FINAL.md"
            },
            "ram": {
              "minGiB": 17.73,
              "maxGiB": 20.01,
              "basis": "RSS"
            }
          },
          {
            "name": "Nanbeige4.3-3B",
            "detail": "Q6_K + DFlash2 · 7/7 quiet Oryon cores",
            "evidence": {
              "label": "X Plus lab notes",
              "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-SNAPDRAGON-X-PLUS-FINAL.md"
            },
            "ram": {
              "minGiB": 7.25,
              "maxGiB": 7.39,
              "basis": "RSS"
            }
          }
        ]
      },
      {
        "title": "16 GiB · Apple M2 Linux",
        "capacityGiB": 16,
        "detail": "Omarchy Linux · CPU · 128/128 strict parity · 0 major faults · 0 B swap",
        "models": [
          {
            "name": "MiniCPM5-15B",
            "detail": "Warm file cache · DSpark/SAM · 0 major faults · 0 B swap",
            "evidence": {
              "label": "M2 lab notes",
              "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-APPLE-M2-LINUX-FINAL.md"
            },
            "ram": {
              "minGiB": 9.49,
              "maxGiB": 9.57,
              "basis": "RSS"
            }
          },
          {
            "name": "Nanbeige4.3-3B",
            "detail": "DFlash2 · 4.92 GiB short / 6.15 GiB 4K · 0 B swap",
            "evidence": {
              "label": "M2 lab notes",
              "url": "https://github.com/oxstack/oxe/blob/ea7b8f0e5b291e39fc28e72a2ab33041aa982a51/docs/lab-notes/V011-APPLE-M2-LINUX-FINAL.md"
            },
            "ram": {
              "minGiB": 4.92,
              "maxGiB": 6.15,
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

The comparison draws from 3-pass physical lab-note receipts archived on `main` at `ea7b8f0e` (each linked lab note records its exact measured binary and base commit; post-hardening Snapdragon X Elite verification confirmed zero regressions). Each multiplier compares the shown rate with llama.cpp on the same chip, model and workload. X Plus uses archived baselines (`a4b2f3b` for MiniCPM5; archived runs for Qwen4 and Nanbeige). All other comparisons use llama.cpp v1.2.0. Rates and multipliers are rounded separately.

**4K prefill** measures prompt processing. **Prose** and **Code** measure generation. **Cold edit** starts fresh. **Warm edit** reuses cached tokens.

**Exact** uses `:strict` for 100% lossless decoding. **Speed mode** shows the faster measured `:fast` or `:turbo` result when it beats strict. Speed modes can change outputs (for example, lossy 4-PD W4A8 HMX prefill or relaxed speculative verification guarded by two-sided control and syntax locks).

For full setup, run-by-run logs and parity tables, see the v0.10.0 lab notes for [Snapdragon X Elite](lab-notes/V011-SNAPDRAGON-X-ELITE-FINAL.md), [Snapdragon X Plus Frontier 1](lab-notes/V011-FRONTIER1-SNAPDRAGON-X-PLUS-SILICON.md), [Snapdragon X Plus Final](lab-notes/V011-SNAPDRAGON-X-PLUS-FINAL.md), [Apple M4 Pro Frontier 2](lab-notes/V011-FRONTIER2-APPLE-M4-PRO-FINAL.md), [Apple M4 Pro Final](lab-notes/V011-APPLE-M4-PRO-FINAL.md), and [Apple M2 Linux](lab-notes/V011-APPLE-M2-LINUX-FINAL.md).

#### v0.11.2 preview measurements

- **Snapdragon X Plus Linux · Qwen4-35B-A3B Hexagon MoE fallback & Oryon tuning (`#823`).** Standalone `--engine qwen4 --oxe-npu-prefill device` now auto-loads the bundled Hexagon v73 skeleton (`caps=0xffffffff`), and empty 32 GiB `OXN_W4A8_MOE=1` admission cleanly falls back to native Hexagon HMX MoE (`12` hot rpcmem slots/layer, `ubatch=2048`) instead of dropping all 40 layers to CPU. In paired ABBA on Snapdragon X Plus (32 GiB), explicit `OXN_W4A8_MOE=1` zero-admission fallback jumped from **105.70 to 286.88 tok/s** cold (**2.71×**) and **114.62 to 398.08 tok/s** warm (**3.47×**) at 4K, and from **104.30 to 320.00 tok/s** cold (**3.07×**) and **112.06 to 362.51 tok/s** warm (**3.23×**) at 10,357 tokens (`384/384` strict greedy parity, `30,218` MoE calls with `0` retries/swap, peak scope memory `19.65 → 19.24 GiB`; native non-fallback repeats stayed flat at `409.65` warm 4K `:fast` median). [Track A X Plus lab note](https://github.com/oxstack/oxe/blob/4fd26199262181fd013332667f3216d2d98a9d2a/docs/lab-notes/V012-MOE-TRACK-A-X-PLUS.md)
- **Snapdragon X Elite Linux · Qwen4-35B-A3B + DFlash2 65K single-pass check (`#823`, `#827`).** In a single-pass real-world server check on Snapdragon X Elite (32 GiB, `Qwen4-35B-A3B-UD-Q4_K_S` + `DFlash2-BF16`, 65K ctx, NVMe-paged QSA KV, Hexagon v73, `--prefix-cache off`, `cache_prompt=false`, `n_predict=128` main / `16` fallback, `v0.11.1` vs `v0.11.2`), explicit `OXN_W4A8_MOE=1` zero-admission fallback rose from **69.3 to 149.8 tok/s** cold (**2.16×**) and **128.5 to 357.6 tok/s** warm (**2.78×**) with `40/40` layers kept on Hexagon HMX (`20.92 → 20.29 GiB` HWM). Without manual `ADSP_LIBRARY_PATH`, default `:strict` reached **335.3 tok/s** warm 4K prefill / **73.9 tok/s** DFlash2 decode (vs `322.0 / 70.3` on `v0.11.1`), **263.7 tok/s** warm 10K prefill / **61.7 tok/s** decode (vs `260.3 / 59.8`), and **155.5 tok/s** cold 4K prefill during 35 s startup prewarm (vs `120.4`). [X Elite single-pass check](https://github.com/oxstack/oxe/blob/v0.11.2/docs/lab-notes/V0112-QWEN4-X-ELITE-CHECK.md)
- **Plain-language mode selection & prompt-repeat cache-taint fix (`#822`, `#827`).** CLI (`oxe models list`, `oxe status`, `oxe doctor`, `oxe setup`, `oxe use`), HTTP APIs, and OXE Arcade now explain Exact (`:strict`), Fast (`:fast`), Turbo (`:turbo`), and 1M Context (`:1m`) trade-offs consistently; exact prompt repeats now strictly match cached Token #1 logits to the selected live or parked KV taint tier.

#### v0.11.1 preview measurements

- **Snapdragon X Elite Linux · MiniCPM5-15B long-context & warm edits (`#819`, `#820`).** Dynamic Hexagon NPU attention KV staging and consistent decode-pressure KV reservation eliminated the `v0.11.0` 64K/long-append HTTP 500 (**201/201** updated-server HTTP 200), raised pooled strict 18K–21K decode from **19.08 to 29.37 tok/s (+53.9%)** (`128.79 → 103.99 s` across three turns), and cut mean warm edits from **644.94 to 514.39 ms** (`:strict`) and **844.32 to 673.80 ms** (`:fast`) with `356/356` strict parity, `0 B` swap, and exact CMA recovery (`506,640 → 506,640`; worst-case edit spikes under live desktop contention and a `1.42%` strict prefill dip are noted in the receipt). [X Elite replay](https://github.com/oxstack/oxe/blob/0d4e2bbd11279e88a68c6c146b2cca7f109910cb/docs/lab-notes/MINICPM5-X-ELITE-REPLAY.md)
- **Snapdragon X Plus Linux · MiniCPM5-15B 18K–64K (`#819`).** Fast 18K cold prefill dropped from **112.99 to 40.34 s (2.80×)**, 21K warm prefill rose from **51.40 to 214.31 tok/s (4.17×)**, 256-token 20.1K sustained `:fast` decode rose from **6.95 to 26.26 tok/s (3.78×)** (while 64-token automatic `:fast` pooled warm decode dipped `26.06 → 20.73 tok/s`), fixed-grouping `:strict` 21K RSS+DMA fell **17.26 → 13.80 GiB (-3.46 GiB)**, and 8K warm edits dropped **438 → 304 ms** (`356/356` strict parity, `0 B` swap, exact CMA recovery; isolated 65,536-token prefill reached **151.09 tok/s** with `868` device attention calls). [X Plus long-context](https://github.com/oxstack/oxe/blob/0d4e2bbd11279e88a68c6c146b2cca7f109910cb/docs/lab-notes/MINICPM5-SNAPDRAGON-LONG.md)

#### v0.11.0 preview measurements

These [preview results and test conditions](../README.md#v0110-preview-measurements) cover separate workloads from the v0.10.0 charts.

- **Snapdragon X Elite Linux.** Qwen4-35B-A3B UD-Q4_K_S used Hexagon prefill and CPU decode with 240/256 experts per layer. Linux defaults to four concurrent clients (`OXE_BATCH_MAX_SEQS=auto`: **37.22** shared / **40.40** unrelated aggregate tok/s), while eight clients (`OXE_BATCH_MAX_SEQS=8`) reached **50.63** / **55.97** tok/s. Each client sent 70–71 tokens with a shared code prefix and received 192 tokens. One run per width measured aggregate throughput including queueing and prefill, with speculation and prompt reuse off. All 9,630 completed strict IDs in the [192-token matrix](https://github.com/oxstack/oxe/blob/6b302bcb0c7beaccbcdaf552904b7f1d7832fa09/docs/lab-notes/V011-W1-CONTINUOUS-BATCHING-1.md#192-output-tokens-per-client) matched solo references.
- **Snapdragon X Plus Linux.** With a 4 GiB streamed expert cache, Qwen4-35B-A3B FITQ2 3 bpw resumed a parked 96-token prefix from RAM in **46.5 ms** versus **9,712.1 ms** for v0.10.2 replay. The full warm prompt took 489.8 ms. All 26 strict output IDs matched plain decode. [Resume test](https://github.com/oxstack/oxe/blob/6b302bcb0c7beaccbcdaf552904b7f1d7832fa09/docs/lab-notes/V011-W3-FITQ2-NATIVE-PARITY-1.md)
- **Snapdragon X Plus Linux · Qwen4 DFlash2-Agent (`oxe-server v0.11.0`, `:strict`, CPU decode).** In a five-prompt paired ABBA check comparing `RadixArk/Qwen4-35B-A3B-Dflash2` against the drop-in `dari-ai/Qwen4-35B-A3B-DFlash2-Agent` drafter (`--oxe-npu-prefill off`, `8,192` ctx, `0 B` swap), DFlash2-Agent improved coding-agent loop decode from **23.15 to 33.35 tok/s (+44.1%)** and structured tool calls from **32.29 to 43.45 tok/s (+34.6%)**, while matching Rust code (**45.02 → 44.82 tok/s**, `-0.4%`) and trailing on plain prose (**29.77 → 27.32 tok/s**, `-8.2%`) and non-tool code edits (**54.13 → 46.20 tok/s**, `-14.7%`). Output SHA-256 matched across all four arms on the three non-tool prompts; the two tool-calling prompts matched token counts (`83` and `90`) but included per-request random `tool_calls[].id` UUIDs in the hashed JSON response rather than stripped raw token IDs. [DFlash2-Agent lab note](https://github.com/oxstack/oxe/blob/64d08f7afaa7fc60be3f8c7e178caa21800c9924/docs/lab-notes/V012-QWEN4-DFLASH2-AGENT-X-PLUS.md)
- **Apple M2 Linux.** On a fanless 16 GiB system, median cold `:strict` CPU prefill rose from **106.798 to 115.406 tok/s** for MiniCPM5-15B-A2.5B Q4_K_M and **38.590 to 39.455 tok/s** for Nanbeige4.3-3B Q6_K. Timing included all 4,096 prompt tokens and thermal pauses. Each request generated two tokens. Both Nanbeige builds used the same CPU quota. All 4,128 generated IDs across the [strict suite](https://github.com/oxstack/oxe/blob/6b302bcb0c7beaccbcdaf552904b7f1d7832fa09/docs/lab-notes/V011-W4-M2-LINUX-PREFILL-1.md) matched plain controls; MiniCPM5 four-turn decode dipped 3.05%, and neither model showed a sustained decode gain.

#### Cold conversation restores in v0.10.1

Parallel KV prefetch reduced median Qwen4-35B-A3B UD-Q4_K_S cold conversation preload time by **11.6%–25.5%** versus v0.10.0 across 4K–65K restored tokens on Snapdragon X Elite. [#793](https://github.com/oxstack/oxe/pull/793) · [Cold-restore measurements](https://github.com/oxstack/oxe/blob/7d85e66893a91883734579749cd20d22b4635d31/docs/lab-notes/V0101-TRACK13-PERMALLOY-ARM64-1.md#cold-conversation-restore)

#### Why choose oxe?

- **True multi-silicon execution (zero vendor SDK):** Bare-metal hand-written ARM64 `.S` assembly, 45 TOPS Hexagon v73 HMX NPU (open LLVM, zero proprietary SDK), Apple Metal/SME2, and Adreno Vulkan in one engine.
- **Lossless `:strict` by default, reloadable `:fast` and `:turbo` on demand:** Every model defaults to exact `:strict` decoding with SHA-256 greedy parity and optional `"exactness": true` / `"verify": true` receipts, while `:fast` and `:turbo` unlock 4-PD W4A8 HMX prefill, WorkspaceSAM, DSpark, DFlash2, and native MTP-5 speculation on demand without sacrificing control.
- **Zero-swap, zero-CMA-loss memory and thermal safety:** Hard-bounded SLRU residency, `0 B` swap under `MemorySwapMax=0`, `0 B` net CMA loss, thermal-protected 16 GiB execution (`0` major faults on Apple M2 Linux), and deep hibernation so LLMs, FLUX.2 Klein image generation (`7.90 s` `512²` on X Elite), and speech share a single laptop safely.
- **Drop-in local coding and desktop stack:** Signed and Apple-notarized **OXE Arcade** macOS `.dmg` and ARM64 Linux bundle, native `/v1/chat/completions`, `/v1/responses` (Codex CLI), and `/v1/messages` (Claude Code), live throughput telemetry, one-click **Advertise to Clients**, **Unload from RAM**, and **Home Fleet** clustering.

## Quickstart
### Install oxe and a model
#### macOS (Apple Silicon · recommended)

[Download OXE Arcade (.dmg)](https://github.com/oxstack/oxe/releases/download/v0.11.2/OXE-Arcade-v0.11.2-darwin-aarch64.dmg) — signed and Apple-notarized disk image for macOS 15+ arm64. Drag **OXE Arcade** into Applications. The app bundles `oxe` and `oxe-server` with no GitHub CLI (`gh`), Homebrew, or Terminal setup required.

Inside Arcade, start the local engine, pull LLMs or **FLUX.2 Klein** in one click with live resumable download progress, and connect coding agents. Open **Settings** to add `oxe` to Terminal (`Install 'oxe' in Terminal`), enable login services, and install signed updates with **Install & Restart**.

#### Linux & CLI installer

[Download OXE Arcade for ARM64 Linux](https://github.com/oxstack/oxe/releases/download/v0.11.2/oxe-arcade-v0.11.2-linux-aarch64.tar.gz) for the desktop app.

- **Linux desktop headroom.** Before a large model loads, `OXE_DESKTOP_RECLAIM=auto` can move cold desktop pages to swap while protecting the compositor and audio services. The engine keeps `MemorySwapMax=0`. Check the last reclaim and live expert residency with `oxe status`. [#801](https://github.com/oxstack/oxe/pull/801)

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
- **Apple Silicon · macOS 15+ arm64** — Use the [signed OXE Arcade DMG](https://github.com/oxstack/oxe/releases/download/v0.11.2/OXE-Arcade-v0.11.2-darwin-aarch64.dmg) (no `gh` or Homebrew needed), or the standalone CLI archive without Homebrew dependencies. [Mac requirements](../README.md#macos-arm64)
- **Apple Silicon · Linux** — [Linux preview and setup](../README.md#apple-silicon-linux-preview)

#### Update or try the preview

In v0.10.1, native OXE Arcade on ARM64 Linux gets in-app updates. Standalone `oxe` installs can also update Arcade from the idle timer and prune old engine versions that are no longer needed for rollback. [#792](https://github.com/oxstack/oxe/pull/792)

Run `oxe update --check` to check or `oxe update` to install. Service installs check for idle updates every six hours unless you pass `--no-auto-update`. For the [signed rolling build](https://github.com/oxstack/oxe/releases/tag/dev), append `--channel dev` to the installer command or run `oxe update --channel dev`. Return with `oxe update --channel stable`.

#### Give Qwen4 a separate 1M-token context

On Linux with an NVMe SSD, add `long_ctx_1m = true` under `[models.qwen4]` in the model configuration file, before the allocation budget table. Free port 8090 by stopping the standalone service or install with `--no-service`. Start or restart `oxe serve` and select `qwen4:1m`. The separate strict worker pages cold KV to SSD and leaves the base window unchanged. [Context setup](SERVE.md#optional-1m-token-context)

#### Add images and audio

[Register image manifests](IMAGES.md) for generation and edits. The same listener supports experimental Fish speech and realtime sessions. Transcription accepts fixtures only. [Audio setup](SERVE.md#audio-preview-in-v071) · [Serving guide](SERVE.md) · [Build from source](../README.md#build-from-source)
