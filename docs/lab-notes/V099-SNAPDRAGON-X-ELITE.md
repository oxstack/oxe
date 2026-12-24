# OXE v0.9.9 — Snapdragon X Elite Physical Benchmarks

**Hardware:** Snapdragon X Elite · 12-core Oryon · Hexagon v73 · Adreno X1-85 · 32 GiB · Linux AArch64  
**Measured commit:** [`aa108762`](https://github.com/oxstack/oxe/commit/aa108762c57e6573b83976ca54f8d66ee63ad110) (`v0.9.9` release candidate, `OX_BUILD_VERSION=0.9.9`)  
**Date:** 24 December 2026

- **Strict correctness:** **57/57** strict greedy comparisons matched same-build plain controls (**7,392** generated tokens, 0 divergences), plus **3/3** sampled Qwen4 matches (T=0.6, seed 42) and **12/12** within-mode NemoChonk fast matches.
- **MiniCPM5 W4A8 HMX-only 4K prefill (`:fast`):** **813.46 tok/s** median (**819.43** run 2, **8.03×** vs archived llama.cpp 1.2.0 `101.34`, **+7.0%** vs v0.9.7 preview `760.40`), all 27 W4A8 layers active.
- **MiniCPM5 strict fixed 11-core decode (`:strict`):** **59.73** Prose / **60.50** Code / **56.33** Cold edit / **194.19** Warm edit tok/s (**41.58×** vs archived llama.cpp `4.67`), **12/12** plain parity.
- **Memory & FastRPC hygiene:** **0 B** benchmark-scope swap (`MemorySwapMax=0`, `MemoryMax=26 GiB`), **0 B** net reserved CMA loss (`506,640 → 506,640` pages), **0** CMA allocation failures, **27/27** clean server exits, live `oxe serve` + `oxe status` + Adreno X1-85 detection all passed.

> **Host memory qualification:** During this session the 32 GiB host had ~18.0 GiB available RAM before server launch, which prevented full 256/256 Qwen4 residency (admitting ~52% residency) and required 16,384 context for MiniCPM5. Accordingly, the main README and website showcase retain the fully resident v0.9.4 Qwen4 and NemoChonk OXQ2H-TITAN headlines while publishing the explicitly qualified v0.9.9 MiniCPM5 W4A8 (`813.46 tok/s`) and fixed 11-core strict (`194.19 tok/s` warm edit) results.

## 1. Summary of fresh measurements

Three-run medians in **tok/s** (higher is better). Prefill measures the complete uncached 4,096-token prompt; decode columns measure server generation throughput. Peak RSS is the maximum timed server process high-water mark (excluding separate DSP allocations).

| Model and configuration | 4K prefill | Prose | Code | Cold edit | Warm edit | Sampled | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|
| MiniCPM5 Q4_K_M · `:fast` W4A8 HMX-only (16K ctx) | **813.46** | — | — | — | — | — | 10.65 GiB |
| MiniCPM5 Q4_K_M · `:strict` fresh Hexagon prefill (16K ctx) | **516.26** | — | — | — | — | — | 9.65 GiB |
| MiniCPM5 Q4_K_M · `:strict` fixed 11-core CPU (16K ctx) | — | **59.73** | **60.50** | **56.33** | **194.19** | — | 10.40 GiB |
| MiniCPM5 Q4_K_M · `:strict` automatic CPU + Hexagon (16K ctx, host pressure) | 243.70 | 19.94 | 30.58 | 5.94 | 85.28 | — | 9.94 GiB |
| Qwen4 UD-Q4_K_S · `:strict` MTP-5 · 52% resident (16K ctx) | 220.25 | 13.62 | 24.09 | 27.98 | 35.58 | 21.34 | 13.11 GiB |
| NemoChonk 95B · `:strict` MXFP4 (8K ctx) | 110.67 | 5.12 | 5.41 | — | 24.66 | — | 11.11 GiB |
| NemoChonk 95B · `:fast` OXQ2H partial residency (8K ctx) | 113.03 | 23.19 | 20.41 | — | 49.94 | — | 10.90 GiB |

## 2. MiniCPM5-15B-A2.5B Q4_K_M

### Fresh 4K prefill (4,096 → 16, 0 KV reuse, 16,384 ctx, ubatch 2,048)

| Configuration | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| Strict Hexagon HMX | 516.26 | 467.64 | 549.68 | **516.26** |
| Fast W4A8 HMX-only (27 active layers, lossy trade-off) | 813.46 | 819.43 | 771.78 | **813.46** |
| v0.9.7 preview strict (archived, 262K ctx) | 667.83 | 701.95 | 658.63 | 667.83 |
| v0.9.7 preview W4A8 (archived, 262K ctx) | 756.10 | 760.40 | 854.66 | 760.40 |
| llama.cpp 1.2.0 (archived CPU) | — | — | — | 101.34 |

W4A8 measured **+57.6%** faster than fresh strict Hexagon prefill and **8.03×** the archived llama.cpp 1.2.0 baseline.

### Strict fixed 11-core decode

DSpark Q4_K draft (depth 7), `OXE_DYNAMIC_TILES=off`, `--oxe-npu-prefill off`, `--oxe-cpus 11,1,5,9,2,6,10,3,7,8,4`.

| Workload | Plain | Run 1 | Run 2 | Run 3 | Median | Parity |
|---|---:|---:|---:|---:|---:|---:|
| Prose 32→128 | 32.29 | 59.97 | 27.53 | 59.73 | **59.73** | 3/3 |
| Code 44→160 | 57.69 | 48.48 | 60.50 | 61.87 | **60.50** | 3/3 |
| Cold edit 983→192 | 53.81 | 70.62 | 56.33 | 52.18 | **56.33** | 3/3 |
| Warm edit 983→192 (983/983 reused) | 54.17 | 195.54 | 193.51 | 194.19 | **194.19** | 3/3 |

### Automatic CPU pool + Hexagon prefill (under host memory pressure)

| Workload | Run 1 | Run 2 | Run 3 | Median | Parity |
|---|---:|---:|---:|---:|---:|
| Prose | 19.94 | 13.55 | 32.88 | 19.94 | 3/3 |
| Code | 30.58 | 29.41 | 48.67 | 30.58 | 3/3 |
| Cold edit | 3.78 | 40.78 | 5.94 | 5.94 | 3/3 |
| Warm edit | 11.76 | 103.48 | 85.28 | 85.28 | 3/3 |
| 4K prefill | 243.70 | 239.53 | 277.12 | 243.70 | 3/3 |

One automatic-pool run accumulated ~2.79 million major page faults (52.89 GB reads) due to concurrent host memory pressure; all completed runs were retained without trimming.

## 3. Qwen4-35B-A3B UD-Q4_K_S (partial residency ~52%)

Strict native MTP-5, 16,384 context, ubatch 2,048, 8 compute workers, 4 I/O workers, Hexagon device prefill. Expert cache admitted 133/256 (9.38 GiB, 0/40 fully warm layers) under host memory pressure vs 256/256 in the archived v0.9.4 run.

| Workload | Run 1 | Run 2 | Run 3 | v0.9.9 median (52% res.) | v0.9.4 (256/256 res.) | llama.cpp 1.2.0 |
|---|---:|---:|---:|---:|---:|---:|
| 4K prefill 4096→16 | 224.67 | 198.32 | 220.25 | **220.25** | 389.81 | 57.11 |
| Prose 44→128 | 11.59 | 13.62 | 15.69 | **13.62** | 36.09 | 2.17 |
| Code 53→160 | 22.56 | 24.09 | 24.66 | **24.09** | 42.03 | 2.21 |
| Cold edit 985→192 | 27.98 | 26.60 | 28.25 | **27.98** | 97.27 | 2.18 |
| Warm edit 985→192 | 38.23 | 35.58 | 31.15 | **35.58** | 127.46 | 2.18 |
| Sampled 44→128 | 20.39 | 23.90 | 21.34 | **21.34** | 42.39 | 2.22 |

**Parity:** **15/15** greedy + **3/3** sampled matches against plain control and historical reference token arrays; warm edit reused 985/985 tokens; peak RSS **13.11 GiB**; **0 B** swap.

## 4. Mistral NemoChonk-Nano-95B-A7B

8,192 context, 0 KV reuse, fresh server per workload, one excluded warmup/control + three timed requests. Strict used `q45_had` + MXFP4; fast used `all_q4_head_q5` + cached OXQ2H pack (partial residency under host pressure).

| Mode | Workload | Run 1 | Run 2 | Run 3 | Median | Peak RSS |
|---|---|---:|---:|---:|---:|---:|
| Strict MXFP4 | HMX 4096→16 | 110.67 | 111.24 | 109.05 | **110.67** | 11.11 GiB |
| Strict MXFP4 | Prose 35→128 | 5.08 | 5.12 | 5.26 | **5.12** | 10.65 GiB |
| Strict MXFP4 | Rust 75→128 | 5.30 | 5.70 | 5.41 | **5.41** | 10.65 GiB |
| Strict MXFP4 | Warm edit 260→128 | 22.51 | 24.66 | 25.16 | **24.66** | 10.92 GiB |
| Fast OXQ2H | HMX 4096→16 | 112.72 | 119.15 | 113.03 | **113.03** | 6.76 GiB |
| Fast OXQ2H | Prose 35→128 | 23.19 | 21.04 | 23.22 | **23.19** | 10.90 GiB |
| Fast OXQ2H | Rust 75→128 | 22.77 | 16.19 | 20.41 | **20.41** | 10.60 GiB |
| Fast OXQ2H | Warm edit 260→128 | 8.43 | 50.02 | 49.94 | **49.94** | 8.75 GiB |

Both 4K configurations confirmed nonzero HMX DSP execution time on every pass; strict matched plain **12/12** and fast matched its plain reference **12/12** (runs 2 and 3 of fast edit recorded 0 expert misses).

## 5. Strict correctness ledger

| Suite | Sequences matched | Generated tokens matched |
|---|---:|---:|
| MiniCPM5 automatic strict | 15/15 | 2,064 |
| MiniCPM5 fixed 11-core strict | 12/12 | 2,016 |
| MiniCPM5 isolated strict 4K | 3/3 | 48 |
| Qwen4 strict greedy | 15/15 | 2,064 |
| NemoChonk strict | 12/12 | 1,200 |
| **Total strict greedy** | **57/57** | **7,392** |
| Qwen4 sampled, seed 42 | 3/3 | 384 |
| NemoChonk fast within-mode | 12/12 | 1,200 |

## 6. Build, teardown, and live supervisor smoke

```sh
export OXN_ATTENDED=1
export CARGO_NET_OFFLINE=true
export CARGO_BUILD_JOBS=8
export FASTRPC_INC=/usr/include/fastrpc
export OX_BUILD_VERSION=0.9.9

cargo build --offline --locked --release \
  -p server --bin oxe-server \
  --features flash,flash-npu-device

cargo build --offline --locked --release \
  -p oxe-cli --bin oxe \
  --features npu-device
```

- **Binary SHA-256:** `oxe-server` `9e8f76eca9685945c08198673de9be83c2e50fb7dabeeb172c782e09ca1ac9dd`, `oxe` `2350f1abb1aad7b3abee938ea11d6c3b059e1267ea14333a244c53b2cbae98e2`, Hexagon v73 DSP `81a38eb64588c693f421b44bdc492d82e33904145d4662c096c173b945434145`.
- **Teardown:** `MemoryMax=26 GiB`, `MemorySwapMax=0 B`, largest benchmark scope peak `15.27 GiB`, swap `0 B`, reserved CMA before/after `506,640 / 506,640` pages (`0 B` net loss), `0` CMA failures, visible same-user DMA-BUF balance `0 B`, `27/27` clean server exits.
- **Live supervisor smoke:** `oxe serve --allow-empty` + `GET /status` + `GET /_control/v1/status` + `oxe status` all passed with Adreno X1-85 detected and exit 0 on graceful shutdown.
