# OXE v0.9.9 · Physical benchmark report

**Snapdragon X Elite · 12-core Oryon · Hexagon v73 · 32 GiB · Linux AArch64**

**Measured commit:** [`60d67681`](https://github.com/oxstack/oxe/commit/60d6768157fb85321ed80d335eaa7f63ce24a376) · 24 December 2026

- **MiniCPM5:** 970.30 tok/s W4A8 prefill, 68.31 tok/s turbo prose, 209.11 tok/s fast warm edit.
- **Qwen4:** Full 256/256 expert residency achieved. 390.47 tok/s strict prefill, 53.21 tok/s turbo code, 113.77 tok/s turbo cold edit and 140.15 tok/s turbo warm edit.
- **Strict correctness:** 96/96 timed greedy responses matched same-build plain token arrays.
- **Benchmark safety:** 0 B scope swap, 0 B net reserved CMA loss, zero CMA allocation failures, zero lingering servers.

## 1. Website-ready results

Three-run medians in **tok/s**. All completed runs retained. Higher is better.

### MiniCPM5-15B-A2.5B Q4_K_M + DSpark Q4_K

16,384 context · depth 7 · fixed 11-core decode.

| Workload | llama.cpp 1.2.0¹ | `:strict` | `:fast` | `:turbo` | Best vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| 4K prefill² | 101.34 | 710.93 | **970.30** | 969.84 | **9.57×** |
| Prose 32→128 | 4.78 | 60.15 | 58.50 | **68.31** | 14.29× |
| Rust code 44→160 | 4.94 | 50.87 | **64.96** | 63.04 | 13.15× |
| Cold edit 983→192³ | 4.67 | 91.11 | 68.96 | **92.24** | 19.75× |
| Warm edit 983→192³ | 4.67 | 166.22 | **209.11** | 160.33 | **44.78×** |

¹ Archived native CPU baseline.  
² Separate Hexagon processes. Strict uses default W8, fast and turbo use explicitly enabled W4A8 MoE with HMX-only attention.  
³ Matched edit-only experiment with Hexagon prefill enabled. Prose and code use CPU-only prefill.

### Qwen4-35B-A3B UD-Q4_K_S + native MTP-5

16,384 context · **256/256 experts resident · 40/40 fully warm layers** · 18.06 GiB expert cache.

| Workload | llama.cpp 1.2.0 | `:strict` | `:fast` | `:turbo` | Best vs llama.cpp |
|---|---:|---:|---:|---:|---:|
| 4K prefill 4096→16 | 57.11 | **390.47** | 352.70 | 380.68 | 6.84× |
| Prose 44→128 | 2.17 | 33.74 | **44.90** | 42.90 | 20.69× |
| Rust code 53→160 | 2.21 | 43.20 | 48.35 | **53.21** | 24.08× |
| Cold edit 985→192 | 2.18 | 88.36 | 101.39 | **113.77** | 52.19× |
| Warm edit 985→192 | 2.18 | 127.57 | 122.80 | **140.15** | **64.29×** |

All three modes shared one fully resident Qwen4 server.

### Relaxed-mode gains over strict

| Model | Mode | Prose | Code | Cold edit | Warm edit |
|---|---|---:|---:|---:|---:|
| MiniCPM5 | Fast | −2.7% | +27.7% | −24.3% | **+25.8%** |
| MiniCPM5 | Turbo | +13.6% | +23.9% | +1.2% | −3.5% |
| Qwen4 | Fast | **+33.1%** | +11.9% | +14.7% | −3.7% |
| Qwen4 | Turbo | +27.1% | **+23.2%** | **+28.8%** | +9.9% |

## 2. MiniCPM5 cold-edit investigation

**Hexagon prefill substantially recovered the historical cold-edit performance.** The controlled 11-core comparison measured 64.13 → 91.11 tok/s strict, a **42.1% improvement**.

Identical edit-only schedules, 16K context, ubatch 2048, dynamic tiles off, three passes per mode.

| Prefill | Cores | Mode | Cold edit | Warm edit | Cold prompt ms |
|---|---:|---|---:|---:|---:|
| CPU | 11 | Strict | 64.13 | 169.26 | 2,422.5 |
| CPU | 11 | Fast | 68.31 | 186.95 | 2,341.9 |
| CPU | 11 | Turbo | 66.91 | 178.23 | 2,317.6 |
| Hexagon | 8 | Strict | 87.17 | 153.07 | 1,527.7 |
| Hexagon | 8 | Fast | 67.07 | 188.97 | 1,333.7 |
| Hexagon | 8 | Turbo | 87.60 | 153.45 | 1,336.8 |
| Hexagon | 11 | Strict | **91.11** | 166.22 | 1,369.2 |
| Hexagon | 11 | Fast | 68.96 | **209.11** | 1,333.6 |
| Hexagon | 11 | Turbo | **92.24** | 160.33 | 1,361.7 |

### Historical comparison

| Build | Strict cold | Strict warm |
|---|---:|---:|
| v0.9.7 archived, fixed 11 | 100.74 | 172.92 |
| v0.9.9 `aa108762`, CPU prefill | 56.33 | 194.19 |
| v0.9.9 `60d67681`, matched CPU | 64.13 | 169.26 |
| v0.9.9 `60d67681`, matched Hexagon | **91.11** | **166.22** |

The fresh Hexagon result is 61.7% above the previous 56.33 measurement and 9.6% below v0.9.7.

**Interpretation:** Prefill routing and memory pressure explain substantial variation. Eleven cores improved strict cold decode by 4.5% over eight cores. CPU and Hexagon produced different strict continuations, each matching its own plain control, so the experiment cannot establish that prefill alone caused the historical regression.

## 3. All primary timed runs

Values are run 1 / run 2 / run 3, in tok/s.

### MiniCPM5

| Workload | Strict | Fast | Turbo |
|---|---|---|---|
| 4K prefill | 710.93 / 648.59 / 834.68 | 912.88 / 970.30 / 970.51 | 928.91 / 969.84 / 969.91 |
| Prose | 36.92 / 61.41 / 60.15 | 64.51 / 58.29 / 58.50 | 68.31 / 67.25 / 68.72 |
| Code | 37.59 / 50.87 / 62.27 | 64.92 / 64.96 / 66.72 | 60.32 / 63.04 / 66.15 |
| Cold, CPU | 73.77 / 39.52 / 62.66 | 66.80 / 68.80 / 69.68 | 66.97 / 67.29 / 65.00 |
| Warm, CPU | 172.33 / 154.66 / 112.57 | 192.51 / 182.22 / 182.72 | 167.50 / 164.20 / 165.68 |
| Cold, Hexagon 11 | 91.11 / 88.56 / 92.85 | 71.11 / 68.96 / 52.79 | 72.62 / 92.24 / 95.33 |
| Warm, Hexagon 11 | 182.29 / 166.22 / 157.83 | 216.51 / 209.11 / 195.37 | 162.90 / 160.33 / 156.20 |

### Qwen4 · 256/256 resident

| Workload | Strict | Fast | Turbo |
|---|---|---|---|
| 4K prefill | 196.85 / 393.40 / 390.47 | 322.36 / 384.71 / 352.70 | 380.68 / 394.99 / 360.08 |
| Prose | 32.44 / 33.74 / 39.15 | 44.90 / 45.93 / 42.88 | 42.90 / 32.18 / 47.56 |
| Code | 38.18 / 43.20 / 43.60 | 48.35 / 48.71 / 47.96 | 52.80 / 53.21 / 53.83 |
| Cold edit | 88.36 / 97.23 / 82.75 | 101.39 / 102.87 / 100.81 | 113.77 / 115.44 / 76.06 |
| Warm edit | 130.81 / 127.16 / 127.57 | 122.80 / 124.62 / 122.32 | 140.15 / 141.07 / 135.17 |

The first 196.85 tok/s strict prefill and the 76.06 tok/s turbo cold edit are included.

## 4. Hexagon W4A8 and W8A8 verification

MiniCPM5, 4,096 uncached input tokens, 16 generated tokens.

| Route | Run 1 | Run 2 | Run 3 | Median |
|---|---:|---:|---:|---:|
| Strict W8 | 710.93 | 648.59 | 834.68 | 710.93 |
| Fast W4A8 + W8 | 912.88 | 970.30 | 970.51 | **970.30** |
| Turbo W4A8 + W8 | 928.91 | 969.84 | 969.91 | **969.84** |
| Turbo W4A8 + explicit W8A8 | 844.33 | 946.35 | 953.52 | 946.35 |

- W4A8 activated all 27 routed layers and 4,347/4,347 resident slots.
- The primary W4A8 process confirmed four device sessions, `mode=only`, `w8a8=false`.
- Explicit `--oxe-w8a8 on` confirmed `w8a8=true` and `w8a8-3p-swiglu-v2`.
- The turbo alias alone did not activate W8A8.
- Fast W4A8 measured **36.5% above strict W8** and **19.3% above the earlier 813.46 tok/s release-candidate measurement**.

W4A8 and W8A8 change prefill arithmetic. They require separate accuracy qualification.

## 5. Draft acceptance and output quality

Each cell reports **accepted draft tokens per engine call / percentage of proposed draft tokens accepted**, pooled across three requests. The counters include speculative copy and SAM paths, so accepted lengths can exceed the neural draft depth.

| Model / workload | Strict | Fast | Turbo |
|---|---:|---:|---:|
| Mini prose | 0.72 / 44.2% | 0.66 / 45.6% | 0.59 / 53.4% |
| Mini code | 1.32 / 38.9% | 1.07 / 41.8% | 1.09 / 40.1% |
| Mini cold, Hexagon 11 | 4.67 / 68.2% | 2.10 / 47.3% | 4.73 / 68.1% |
| Mini warm, Hexagon 11 | 27.14 / 87.6% | 31.00 / 100% | 27.14 / 87.6% |
| Qwen prose | 1.54 / 31.1% | 1.12 / 58.9% | 0.89 / 60.3% |
| Qwen code | 1.86 / 36.8% | 1.39 / 60.5% | 1.47 / 59.6% |
| Qwen cold | 10.28 / 87.4% | 9.58 / 93.8% | 9.66 / 93.0% |
| Qwen warm | 24.00 / 100% | 19.60 / 100% | 19.57 / 100% |

### Exact output agreement

| Test | Fast vs strict | Turbo vs strict |
|---|---:|---:|
| Mini prose | 0/3 | 0/3 |
| Mini code | 0/3 | 0/3 |
| Mini cold + warm, Hexagon 11 | 0/6 | **6/6** |
| Qwen prose | 0/3 | 0/3 |
| Qwen code | 0/3 | 0/3 |
| Qwen cold + warm | **6/6** | **6/6** |
| Qwen 4K answer | 0/3 | 0/3 |

All timed responses reached their requested token counts and contained nonempty text without replacement characters. Inspected prose remained topical, code began plausible Rust LRU implementations, and edit responses addressed the requested rename. MiniCPM5 frequently prefaced the edit with explanation. Qwen4 returned Rust directly.

The fixed output limits truncate implementations and edits. Compilation, complete refactoring and semantic correctness were not established. Fast and turbo remain lossy modes.

**Strict parity:** 96/96 exact token-array comparisons across both memory conditions against 14 freshly generated plain controls. This covers greedy decoding only.

## 6. Memory-pressure measurements retained

The first benchmark sequence began with substantially less available RAM. These measurements are separate three-run medians.

### Qwen4 · 113/256 resident

**44.14% residency**, 7.97 GiB expert cache, 0/40 fully warm layers. All modes shared the same server.

| Workload | Strict | Fast | Turbo |
|---|---:|---:|---:|
| 4K prefill | 180.80 | 199.53 | 183.36 |
| Prose | 20.10 | 20.55 | 25.78 |
| Code | 20.88 | 22.81 | 25.90 |
| Cold edit | 23.15 | 23.25 | 33.23 |
| Warm edit | 29.08 | 27.31 | 40.88 |

Full residency increased strict cold edit from 23.15 to 88.36 tok/s and warm edit from 29.08 to 127.57 tok/s.

### MiniCPM5 · initial memory conditions

| Workload | Strict | Fast | Turbo |
|---|---:|---:|---:|
| 4K prefill | 562.69 | 832.41 | 951.76 |
| CPU prose | 56.16 | 47.53 | 67.55 |
| CPU code | 62.93 | 61.25 | 56.87 |
| CPU cold | 64.28 | 68.15 | 60.28 |
| CPU warm | 167.29 | 200.07 | 172.68 |
| Matched CPU cold | 65.82 | 69.50 | 69.40 |
| Matched CPU warm | 181.84 | 215.31 | 179.82 |
| Hexagon 11 cold | 2.42 | 2.17 | 2.58 |
| Hexagon 11 warm | 5.94 | 12.07 | 5.26 |
| Hexagon 8 cold | 13.09 | 2.34 | 2.17 |
| Hexagon 8 warm | 37.90 | 11.05 | 3.65 |

The initial Hexagon edit suites recorded approximately 25.71 million and 20.40 million major faults on 11 and 8 cores respectively. The 8-core turbo cold edit reached a low of **0.996 tok/s**. Host memory availability recovered during its final pass.

The subsequent low-pressure matched suites recorded 360, 90 and 48 major faults for Hexagon 11, Hexagon 8 and CPU 11 respectively.

## 7. Exact execution configuration

### Offline release build

```bash
export CARGO_NET_OFFLINE=true
export OXN_ATTENDED=1
export OX_BUILD_VERSION=0.9.9
export FASTRPC_INC=/usr/include/fastrpc
export RUSTC_WRAPPER=

cargo build --offline --locked --release -j8 \
  -p server --bin oxe-server \
  --features flash,flash-npu-device
```

Full measured HEAD was `60d6768157fb85321ed80d335eaa7f63ce24a376`. The local checkout lacked the tag reference. The requested commit was verified directly. The installed local v73 DSP skeleton was used.

### Shared server configuration

```bash
systemd-run --user --scope \
  -p MemoryMax=26G -p MemorySwapMax=0
```

Each scope contained the benchmark harness and its server.

```text
--host 127.0.0.1 --port 29871
--ctx-size 16384 --ubatch-size 2048
--no-idle-reprefill --reasoning off
--session-ram-bytes 0
```

```text
OXN_ATTENDED=1
OXE_BATCH_MAX_SEQS=1
OXE_NPU_STRICT=1
OXE_TIMING_DIAG=1
OXE_TIMING_DIAG_WARMUP=0
FASTRPC_LIB=/usr/lib/libcdsprpc.so
```

Private disk-backed cache and local DSP search path.

### MiniCPM5

```text
--engine oxe
--alias mini
--fast-alias mini:fast
--turbo-alias mini:turbo
--spec-type draft-dspark
--spec-draft-n-max 7
--draft-model MiniCPM5-15B-A2.5B-DSpark.gguf
```

`OXE_DSPARK_QUANT=q4_k`

| Route | Additional configuration |
|---|---|
| Fixed CPU | `OXE_DYNAMIC_TILES=off --oxe-npu-prefill off --oxe-cpus 11,1,5,9,2,6,10,3,7,8,4` |
| Hexagon 11 | `OXE_DYNAMIC_TILES=off --oxe-npu-prefill auto --oxe-cpus 11,1,5,9,2,6,10,3,7,8,4` |
| Hexagon 8 | `OXE_DYNAMIC_TILES=off --oxe-npu-prefill auto --oxe-cpus 11,1,5,9,2,6,10,3` |
| Strict 4K | `--oxe-npu-prefill device` |
| W4A8 4K | `--oxe-npu-prefill device --oxe-w4a8-moe on --oxe-npu-attn only` |
| W4A8 + W8A8 | Same W4A8 flags plus `--oxe-w8a8 on` |

### Qwen4

```text
OXE_PREWARM=1

--engine qwen4
--alias qwen
--fast-alias qwen:fast
--turbo-alias qwen:turbo
--draft-model none
--spec-type mtp
--spec-draft-n-max 5
--oxe-npu-prefill device
--ctx-checkpoints 2
```

Eight compute workers, four I/O workers, 336 W8 dense linears, fused Hexagon MoE and QSA attention offload. Native MTP depth 5 confirmed.

### Request protocol

- Archived v0.5.18 source at `5bc2afab`, all seven template hashes verified.
- Archived prompt token-ID hashes verified before timing.
- Thinking disabled, `/apply-template` followed by nonstreaming `/completion`.
- Temperature 0, repeat penalty 1, returned token arrays.
- Three passes with rotated strict/fast/turbo ordering.
- Fresh sessions except paired cold/warm edits.
- Every warm edit reused exactly 983/983 or 985/985 prompt tokens. Every other timed request reported zero cached prompt tokens.
- Rates use server `prompt_per_second` and `predicted_per_second`, rounded to two decimals.

## 8. Host RAM and teardown accounting

Exact `free -h` free/available columns before each suite.

| Suite | Initial free / available | Recovered free / available |
|---|---:|---:|
| Mini CPU decode | 6.4Gi / 15Gi | 25Gi / 26Gi |
| Mini strict HMX | 11Gi / 16Gi | 25Gi / 26Gi |
| Mini W4A8 | 12Gi / 16Gi | 17Gi / 26Gi |
| Mini W4A8 + W8A8 | — | 18Gi / 26Gi |
| Qwen MTP-5 | 10Gi / 16Gi | 17Gi / 26Gi |
| Mini edit Hexagon 11 | 16Gi / 16Gi | 25Gi / 26Gi |
| Mini edit Hexagon 8 | 16Gi / 16Gi | 16Gi / 26Gi |
| Mini edit CPU 11 | 11Gi / 16Gi | 16Gi / 25Gi |

Plain controls began with free/available RAM of 16Gi/26Gi for CPU, 24Gi/25Gi for Hexagon 11, 16Gi/25Gi for Hexagon 8, 16Gi/25Gi for strict HMX and 17Gi/26Gi for Qwen4.

| Safety check | Result |
|---|---|
| Before build, free / available | 13Gi / 15Gi |
| Final free / available | 25Gi / 25Gi |
| Successful benchmark/control server exits | **20/20, SIGTERM, exit 0** |
| Benchmark scope swap peak | **0 B** |
| Reserved CMA available pages | **506,640 → 506,640** |
| Net reserved CMA loss | **0 B** |
| CMA allocation failures | **0 → 0** |
| Lingering `oxe-server` processes | **0** |
| Temporary benchmark cache and files | Removed |
| Git working tree | Clean |
| Downloads, commits, pushes, PRs | None |

**Two qualifications:** The host already had 10Gi swap in use before benchmarking and still displayed 10Gi afterward. Exact host swap usage increased by 80,316 KiB across the session. Every benchmark scope independently recorded zero swap.

One additional CPU startup failed with SIGBUS during temporary RAM-backed weight-cache creation, before serving any request. Its scope recorded zero swap and unchanged CMA. The partial cache was removed and subsequent runs used a private disk-backed cache.

## 9. Publication recommendation

Lead with **970.30 tok/s MiniCPM5 W4A8 prefill**, **209.11 tok/s fast cached edit**, and **140.15 tok/s fully resident Qwen4 turbo cached edit**. Keep the strict results adjacent and identify relaxed-mode accuracy trade-offs.

The archived llama.cpp comparisons use the repository’s [v0.9.1 baseline methodology](https://github.com/oxstack/oxe/blob/6d09d53ef9e952e95dee2e8b54281a08486249b5/docs/lab-notes/V091-SNAPDRAGON-X-ELITE-FINAL.md), with the [v0.9.7 historical MiniCPM5 results](https://github.com/oxstack/oxe/blob/60d6768157fb85321ed80d335eaa7f63ce24a376/docs/lab-notes/V097-SNAPDRAGON-X-ELITE.md) and [earlier v0.9.9 candidate measurements](https://github.com/oxstack/oxe/blob/60d6768157fb85321ed80d335eaa7f63ce24a376/docs/lab-notes/V099-SNAPDRAGON-X-ELITE.md).

The fresh measurements above are reported here only. No repository files were modified or published.
