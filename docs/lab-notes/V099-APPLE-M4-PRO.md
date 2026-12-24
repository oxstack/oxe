# OXE v0.9.9 — Apple M4 Pro Physical Benchmarks

**Hardware:** Apple M4 Pro · 48 GiB unified memory · 273 GB/s · macOS 27.3 ARM64 · Metal  
**Measured commit:** [`aa108762`](https://github.com/oxstack/oxe/commit/aa108762c57e6573b83976ca54f8d66ee63ad110) (`v0.9.9` release candidate)  
**Date:** 24 December 2026

- **Qwen4-35B-A3B UD-Q4_K_S (`:strict` Metal):** **13,568/13,568** emitted token IDs matched plain decoding; **96/96** archived greedy score digests matched; 16/16 timed server processes passed.
- **MiniCPM5-15B-A2.5B Q4_K_M (`:strict` Metal + DSpark):** **5,888/5,888** emitted token IDs matched plain decoding; **40/40** greedy score digests matched; **16/16** bitwise widths; **10/10** replay checks at **0 B** Metal growth.
- **Batched Qwen4 Metal (`B=4` / `B=8`):** **104.27** (`B=4`, `+6.99%`) / **106.45** (`B=8`) aggregate tok/s with `OXE_METAL_BATCH_QSA=1`, 4/4 solo-Metal parity, **0 B** Metal growth.
- **FLUX.2 Klein 4B `1024²` Resident Metal (synthetic full-depth engineering replay):** 4-step DiT **116.370 s → 32.106 s** (**3.62×**, 62.733 dB PSNR, 0 B growth); Winograd VAE **4.212 s → 2.439 s** (**1.73×**, 65.168 dB RGB PSNR, 0 B growth).
- **OXE Arcade (native macOS ARM64):** **68/68** tests passed + doctests passed; live resident Metal `oxe serve`, `/v1/models`, `/v1/chat/completions`, `/status`, `/_control/v1/status`, and `oxe status` all passed.

## 1. Summary table

Whole-prompt prefill and sustained generation in **tok/s** (higher is better). All measured language-model configurations run lossless `:strict`.

| Model | Engine | 4K prefill | Prose | Code | Cold edit | Warm edit | Sampled |
|---|---|---:|---:|---:|---:|---:|---:|
| **Qwen4-35B-A3B UD-Q4_K_S** | **oxe v0.9.9** | **712.29** | **70.17** | **80.20** | **129.00** | **152.03** | **77.68** |
| | oxe v0.9.9 (`OXE_METAL_STEP_TILES=1`) | 710.48 | **76.91** | **82.19** | **136.41** | 153.73 | 77.52 |
| | oxe v0.9.4 (archived) | 709.24 | 74.87 | 79.91 | 120.96 | 152.33 | 77.91 |
| | llama.cpp 1.2.0 (archived) | 528.09 | 43.74 | 43.62 | 43.76 | 43.54 | 43.73 |
| | **Speedup vs llama.cpp (default)** | **1.35×** | **1.60×** | **1.84×** | **2.95×** | **3.49×** | **1.78×** |
| **MiniCPM5-15B-A2.5B Q4_K_M** | **oxe v0.9.9 Metal plain** | **997.97** | **85.82** | **84.90** | 82.03 | 82.02 | — |
| | **oxe v0.9.9 Metal + DSpark** | 975.35 | 74.93 | 79.92 | **140.05** | **185.68** | — |

The v0.9.4 and llama.cpp rows are historical baselines from the repository README. MiniCPM5 Metal decode and verification remain opt-in (`OXE_METAL=on`), and no equivalent Apple M4 Pro MiniCPM5 llama.cpp baseline was published in the historical table.

## 2. Qwen4-35B-A3B UD-Q4_K_S — Metal ABBA comparison

**21,504 context · native MTP-3 · strict · arithmetic means across four ABBA blocks** (8 default processes, 4 `Tiles=auto` processes, 4 `Tiles=1` processes).

| Workload | v0.9.4 | Default | Tiles `auto` | Tiles `1` | Default vs v0.9.4 |
|---|---:|---:|---:|---:|---:|
| 4K prefill | 709.24 | **712.29** | 709.38 | 710.48 | +0.43% |
| 16K prefill | 727.23 | 727.21 | 721.66 | **729.39** | ≈0.00% |
| Prose | 74.87 | 70.17 | 74.40 | **76.91** | −6.28% |
| Code | 79.91 | 80.20 | 81.87 | **82.19** | +0.36% |
| Cold edit | 120.96 | 129.00 | 135.12 | **136.41** | +6.65% |
| Warm edit | 152.33 | 152.03 | **154.39** | 153.73 | −0.20% |
| Sampled | 77.91 | 77.68 | **77.72** | 77.52 | −0.30% |
| Peak RSS, GiB | — | 13.25 | 13.25 | 13.29 | — |

### Median wall-clock TTFT

| Workload | Default | Tiles `auto` | Tiles `1` |
|---|---:|---:|---:|
| 4K | 5.753 s | 5.779 s | 5.777 s |
| 16K | 22.420 s | 22.727 s | 22.432 s |
| Prose | 323.00 ms | 381.92 ms | 316.79 ms |
| Code | 272.34 ms | 299.45 ms | 272.56 ms |
| Cold edit | 1,497.73 ms | 1,496.76 ms | 1,491.69 ms |
| Warm edit | 2.40 ms | 2.48 ms | 2.50 ms |
| Sampled | 211.57 ms | 262.95 ms | 277.57 ms |

### Strict parity

| Verification | Result |
|---|---:|
| Timed server processes | 16/16 passed |
| Requests | 112/112 |
| Emitted IDs against plain decoding | **13,568/13,568** |
| Archived input hashes | 112/112 |
| Archived output hashes | 112/112 |
| Archived greedy score digests | **96/96** |
| Expert capacity | 256/256 per layer, all processes |
| Warm-edit KV reuse | 985/985 tokens |
| Cold-request KV reuse | 0 tokens |

All 16 processes reproduced the archived [Strike #6 fixture](QWEN4-M4-STRIKE6.json), including the fixed-seed sampled request. Default cold edit improved **+6.65%** over v0.9.4 while default prose dipped **−6.28%**; opt-in `OXE_METAL_STEP_TILES=1` delivered the highest prose (**76.91**), code (**82.19**), and cold-edit (**136.41**) throughput.

## 3. Batched Qwen4 Metal throughput

**Aggregate tok/s**, eight timed decode ticks, independent synthetic prompts, strict greedy, eight threads, context 512 ([APEX W6-1 methodology](../APEX-W6-1.md)).

| Streams | A1 | B1 | B2 | A2 | Default mean | `OXE_METAL_BATCH_QSA=1` mean |
|---|---:|---:|---:|---:|---:|---:|
| 1 | 49.246 | 49.379 | 48.930 | 49.500 | 49.37 | 49.15 |
| 2 | 74.830 | 78.439 | 76.524 | 73.531 | 74.18 | **77.48** |
| **4** | 97.326 | 104.857 | 103.679 | 97.588 | **97.46** | **104.27** |
| 8 | 102.773 | 105.444 | 107.453 | 101.226 | 102.00 | **106.45** |
| 16 | Refused | Refused | Refused | Refused | — | — |

- **`B=4` gain:** **+6.99%** (`97.46 → 104.27 tok/s`), 4/4 `metal_swarm_greedy` processes passed solo-Metal parity, **0 B** Metal allocation growth between ticks 4 and 8 across all admitted widths, peak RSS **15.65 GiB**, and memory admission cleanly refused `B=16`.

## 4. MiniCPM5-15B-A2.5B Q4_K_M — Resident Metal and DSpark

**FP16 KV · strict · two ABBA blocks (`ABBA ABBA`, 8 timed processes, 40 HTTP requests).**

| Workload | Plain mean | DSpark mean | Plain median | DSpark median |
|---|---:|---:|---:|---:|
| 4K prefill | **997.97** | 975.35 | 997.89 | 975.37 |
| Prose | **85.82** | 74.93 | 85.90 | 74.93 |
| Code | **84.90** | 79.92 | 84.76 | 80.71 |
| Cold edit | 82.03 | **140.05** | 82.16 | 143.49 |
| Warm edit | 82.02 | **185.68** | 82.00 | 185.64 |
| Peak RSS, GiB | 9.14 | 10.02 | — | — |

DSpark improved cold-edit throughput by **+70.7%** and warm-edit throughput by **+126.4%**; plain Metal was faster on prose and code.

### Median TTFT

| Workload | Plain | DSpark |
|---|---:|---:|
| 4K | 4.111 s | 4.204 s |
| Prose | 119.32 ms | 110.56 ms |
| Code | 135.03 ms | 134.94 ms |
| Cold edit | 1,023.18 ms | 1,049.41 ms |
| Warm edit | 1.65 ms | 2.33 ms |

### Strict verification and allocation replay

| Check | Result |
|---|---:|
| Emitted IDs against independent plain control | **5,888/5,888** |
| Greedy score digests | **40/40** |
| Bitwise logits, hidden taps and KV | **16/16 widths** |
| Multi-span, tree, restore, copy, partial commit & resident-prefix continuation | Passed |
| Allocation checks | **10/10 at 0 B growth** |

Real-weight `mini_decode` replay (8 warm calls/width, 4,352 context, FP16 KV, dev profile, peak RSS **8.78 GiB**):

| Width | Verify ms/call | Decode ms/call | Metal growth |
|---|---:|---:|---:|
| 1 | 11.927 | 12.997 | 0 B |
| 2 | 18.111 | 17.918 | 0 B |
| 4 | 25.730 | 26.750 | 0 B |
| 8 | 41.213 | 47.116 | 0 B |
| 16 | 68.322 | 85.807 | 0 B |

## 5. FLUX.2 Klein 4B — 1024² Resident Metal (engineering component replay)

Full-depth synthetic fixtures following the [Klein Metal methodology](KLEIN-M4-W5-6M.md) (no real Klein checkpoint was present on the test machine; real-checkpoint end-to-end prompt-to-image wall time remains unmeasured on this host).

### Four-step DiT replay (ABBA)

| Metric | Baseline | Resident Metal |
|---|---:|---:|
| Mean forward | 29,092.28 ms | **8,026.44 ms** |
| Mean four-step wall time | 116.370 s | **32.106 s** |
| Speedup | 1× | **3.62×** |
| Final trajectory PSNR vs baseline | — | **62.733 dB** |
| Net Metal growth | 0 B | **0 B** |

### Winograd VAE replay

| Measurement | Baseline mean | Resident mean | Speedup |
|---|---:|---:|---:|
| Warm decode | 4.212 s | **2.439 s** | **1.73×** |
| Including setup | 4.162 s | **2.569 s** | **1.62×** |

RGB PSNR against CPU: **65.168 dB** (worst patch **62.455 dB**), **0 B** Metal growth, peak RSS **3.20 GiB**.

## 6. OXE Arcade and live server smoke

- Release `oxe` and `oxe-server` (with Flash) built cleanly on macOS ARM64 (`oxe-server` SHA-256 `1672cd02d7934ee1924ecc040f1f7348f0a3eb3f5d0e6b93a6c4ac98e109e500`).
- `apps/oxe-arcade`: `cargo check --all-targets` passed; `cargo test` passed **68/68** (0 failed, 0 ignored) + doctests passed.
- Live resident Metal `oxe serve`: `GET /v1/models` (200), `POST /v1/chat/completions` (200, 16 tokens, 256/256 resident experts/layer, 40 Metal layers confirmed), `GET /status` (200), `GET /_control/v1/status` (200), `oxe status` (exit 0), graceful shutdown (exit 0).

## 7. Methodology

```sh
export CARGO_INCREMENTAL=0
export RUSTUP_TOOLCHAIN=1.100.1
export CARGO_PROFILE_RELEASE_LTO=off
export CARGO_PROFILE_RELEASE_CODEGEN_UNITS=8

cargo build --release --locked \
  -p server -p oxe-cli \
  --features server/flash \
  --bin oxe --bin oxe-server
```

- Archived `v0.5.18` prompt fixtures (`4K: 4096/64`, `16K: 16384/64`, `Prose: 44/128` Qwen4 / `32/128` MiniCPM5, `Code: 53/160` Qwen4 / `44/160` MiniCPM5, `Cold/Warm edit: 985/192` Qwen4 / `983/192` MiniCPM5, `Sampled: 44/48` at T=0.6 seed 42).
- Fresh server process and isolated runtime cache per arm, strict mode, reasoning disabled, idle reprefill disabled, repeat penalty 1. Only warm edit reuses prompt KV. Arithmetic means for throughput; medians for TTFT; no timed observations discarded.
