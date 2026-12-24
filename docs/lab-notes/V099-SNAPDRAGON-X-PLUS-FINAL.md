# oxe v0.9.9 — Snapdragon X Plus benchmarks

**Snapdragon X Plus · 8-core Oryon · Hexagon v73 · 32 GiB · Linux AArch64**

[Release `v0.9.9` · `60d67681`](https://github.com/oxstack/oxe/commit/60d6768157fb85321ed80d335eaa7f63ce24a376) · 24 December 2026 · Physical hardware measurements

**45/45 strict greedy parity checks passed.** All 153 measured requests completed. Every benchmark scope recorded zero swap, and teardown showed zero net CMA loss.

## 1. Whole-prompt prefill

**Input tokens per second ↑** · Three-run medians · Zero cached input tokens · 64 output tokens

| Model | Input tokens | llama.cpp | `:strict` | `:fast` | `:turbo` |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 Q4_K_M | 4,061 | 106.0 | 483.15 | 493.54 | 495.81 |
| MiniCPM5 Q4_K_M · W4A8 HMX-only | 4,061 | 106.0 | — | **752.44** | — |
| Qwen4 UD-Q4_K_S | 4,096 | — | **237.29** | 231.61 | 202.13 |
| Nanbeige Q6_K | 4,096 | — | 249.53 | **251.06** | 250.08 |

MiniCPM5 delivered **4.56×** the archived llama.cpp prefill throughput in strict mode and **7.10×** with the separate fast W4A8 configuration.

The W4A8 measurements were **766.05, 742.73 and 752.44 tok/s**. All three are included. Device logs confirmed 27 W4A8 MoE layers, 4,347/4,347 resident hot experts and NPU-only attention.

## 2. Sustained single-request decode

**Output tokens per second ↑** · Three-run medians · Greedy decoding

| Model | Workload | Input / cached / output | llama.cpp | `:strict` | `:fast` | `:turbo` |
|---|---|---:|---:|---:|---:|---:|
| **MiniCPM5** | Prose | 32 / 0 / 128 | 43.1 | 49.91 | 54.46 | **57.16** |
| | Code | 44 / 0 / 160 | 47.0 | 49.95 | **54.09** | 52.24 |
| | Cold edit | 983 / 0 / 192 | 27.4 | 69.88 | **112.52** | 71.86 |
| | Warm edit | 983 / 983 / 192 | 24.6 | 125.31 | **155.85** | 130.69 |
| **Qwen4** | Prose | 44 / 0 / 128 | 20.3 | 38.52 | 38.99 | **41.69** |
| | Code | 53 / 0 / 160 | 21.3 | 42.04 | 37.72 | **45.64** |
| | Cold edit | 985 / 0 / 192 | 16.7 | 67.82 | **72.74** | 63.04 |
| | Warm edit | 985 / 985 / 192 | 11.1 | 92.25 | 90.33 | **94.78** |
| **Nanbeige** | Prose | 54 / 0 / 128 | 13.7 | 27.80 | 26.78 | **29.85** |
| | Code | 65 / 0 / 160 | 14.1 | 25.38 | 28.96 | **30.24** |
| | Cold edit | 1,066 / 0 / 192 | 10.2 | 41.04 | **44.91** | 44.50 |
| | Warm edit | 1,066 / 1,066 / 192 | 10.0 | **70.56** | 53.47 | 46.81 |

All 27 speculative warm-edit requests achieved full prompt reuse. Warm edits measure repeated-workload performance and should be published separately from cold generation.

### Strict-mode speedup over archived llama.cpp

| Model | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|
| MiniCPM5 | 1.16× | 1.06× | 2.55× | 5.09× |
| Qwen4 | 1.90× | 1.97× | 4.06× | 8.31× |
| Nanbeige | 2.03× | 1.80× | 4.02× | 7.06× |

The llama.cpp measurements are archived single observations. The oxe measurements are fresh three-run medians. The archived warm-edit cache counts were 982, 981 and 1,065 tokens respectively.

## 3. Exactness and output quality

Each speculative strict response was compared against an independently launched, unspeculated plain server using the identical request.

| Model | Strict vs plain | Fast vs strict | Turbo vs strict |
|---|---:|---:|---:|
| MiniCPM5 | **15/15** | 0/15 | 6/15 |
| Qwen4 | **15/15** | 6/15 | 6/15 |
| Nanbeige | **15/15** | 3/15 | 3/15 |
| **Total** | **45/45** | **9/45** | **15/45** |

The separate MiniCPM5 fast W4A8 summaries matched standard strict output **0/3** times.

### Exact relaxed-mode agreement by workload

Each cell reports matching assistant outputs out of three, in `:fast` / `:turbo` order.

| Model | 4K summary | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 3 | 0 / 3 |
| Qwen4 | 0 / 0 | 0 / 0 | 0 / 0 | 3 / 3 | 3 / 3 |
| Nanbeige | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 | 3 / 3 |

**Coherence observations**

- All 30 prose responses addressed suffix automata. All 30 code responses addressed LRU caches. All 60 edit responses contained the requested `ScopedSam` rename.
- Reviewed excerpts remained on topic across modes. Relaxed outputs exhibited wording, formatting and implementation differences.
- All six relaxed Nanbeige summaries ended with a Unicode replacement character at the 64-token cutoff.
- Every measured response reached its configured output limit. These truncated responses cannot establish complete implementation correctness or semantic equivalence.

Strict parity covers assistant content, complete assistant message, finish reason and usage, including cached-token counts. It establishes visible greedy parity for these workloads. Logit equality and positive-temperature distributional equivalence were outside this measurement.

## 4. Peak process memory

Highest observed server `VmHWM` across the three passes, in KiB. Plain uses its single control pass.

| Model | Plain | `:strict` | `:fast` | `:turbo` |
|---|---:|---:|---:|---:|
| MiniCPM5 | 10,321,996 | 11,252,236 | 11,326,056 | 11,326,828 |
| Qwen4 | 18,888,312 | 20,579,108 | 20,810,136 | 18,749,464 |
| Nanbeige | 4,576,448 | 6,463,936 | 6,484,804 | 6,481,308 |

The separate MiniCPM5 fast W4A8 prefill server peaked at **10,869,552 KiB**.

Process RSS excludes separate driver allocations. The maximum observed process RSS across all measured servers was **19.85 GiB**, on Qwen4 fast.

### Qwen4 expert residency

All ten Qwen4 starts completed expert prewarm before measurement. Each reported zero of 40 layers fully warm. The percentages below are the configured minimum resident expert quotas per layer.

| Route | Pass 1 | Pass 2 | Pass 3 |
|---|---:|---:|---:|
| Plain | 206/256 · 80.46875% | — | — |
| `:strict` | 216/256 · 84.375% | 217/256 · 84.765625% | 217/256 · 84.765625% |
| `:fast` | 220/256 · 85.9375% | 219/256 · 85.546875% | 218/256 · 85.15625% |
| `:turbo` | 193/256 · 75.390625% | 190/256 · 74.21875% | 189/256 · 73.828125% |

**Important comparison caveat:** Qwen4 turbo ran with substantially lower expert residency. Its prefill and decode differences cannot be attributed exclusively to the mode change.

## 5. Reproduction methodology

### Build identity

- **Release** — `v0.9.9`
- **Commit** — `60d6768157fb85321ed80d335eaa7f63ce24a376`
- **Architecture** — Linux AArch64, Oryon-1 release target
- **Accelerator** — Physical Hexagon v73, verified through device initialization and execution logs
- **Model acquisition** — Existing local GGUF files only. No downloads.

```bash
export OX_BUILD_VERSION=0.9.9
export OXN_ATTENDED=1
export FASTRPC_LIB=/usr/lib/libcdsprpc.so

cargo build --locked --release -p server --bin oxe-server \
  --features flash,flash-npu-device
```

The build used cached open FastRPC headers. Runtime selected the cached v73 DSP skeleton ahead of the system DSP library.

### Server isolation and common flags

Every server ran in an independent user scope.

```bash
systemd-run --user --scope --expand-environment=no \
  -p MemoryMax=24G -p MemorySwapMax=0
```

```text
OXN_ATTENDED=1
OXE_NPU_STRICT=1
OXE_BATCH_MAX_SEQS=1
FASTRPC_LIB=/usr/lib/libcdsprpc.so
```

```text
--host 127.0.0.1
--port 29842
--alias lab
--fast-alias lab:fast
--turbo-alias lab:turbo
--ubatch-size 2048
--oxe-npu-prefill auto
--no-idle-reprefill
```

The strict route used the base alias `lab`. Relaxed requests used `lab:fast` and `lab:turbo`. Response timing metadata confirmed every requested mode.

### Model-specific configuration

| Model | Context | Exact speculative configuration |
|---|---:|---|
| MiniCPM5-15B-A2.5B Q4_K_M | 16,384 | `--engine oxe --spec-type draft-dspark --spec-draft-n-max 7 --draft-model <DSpark.gguf>` |
| Qwen4-35B-A3B UD-Q4_K_S | 18,432 | `--engine qwen4 --draft-model none`, `OXE_PREWARM=1`, native `blk.40` MTP depth 5 |
| Nanbeige4.3-3B Q6_K | 16,384 | `--engine oxe --spec-type draft-dflash2 --spec-draft-n-max 7 --draft-model <Dflash2-Q4_K_M.gguf>` |

Plain controls used `--spec-type none`. The separate MiniCPM5 W4A8 measurement added `--oxe-w4a8-moe on --oxe-npu-attn only` to the fast DSpark configuration.

MiniCPM5 and Nanbeige selected six decode threads and seven prefill threads. Qwen4 selected six compute threads and two I/O workers.

### Prompt suite and timing

| Workload | Frozen source construction | Output limit |
|---|---|---:|
| MiniCPM5 4K | 14,500 Unicode characters, archived 4K method-summary template | 64 |
| Qwen4 4K | 14,264 Unicode characters, archived data-structure summary template | 64 |
| Nanbeige 4K | 12,601 Unicode characters, tokenizer-sized data-structure summary | 64 |
| Prose | Archived suffix-automata explanation | 128 |
| Code | Archived Rust bounded LRU implementation | 160 |
| Cold edit | First 3,200 Unicode characters, `WorkspaceSam` → `ScopedSam` | 192 |
| Warm edit | Identical edit and session, prompt reuse enabled | 192 |

- Frozen [v0.5.18 Rust source](https://github.com/oxstack/oxe/blob/v0.5.18/crates/server/src/workspace_sam.rs), SHA-256 `83b5a3b26d08c0aecbe7cc98547f9d5e9d155fa1449b1334614cc1692534cfbb`.
- Archived request hashes verified for all four decode workloads, MiniCPM5 4K and Qwen4 4K.
- Nanbeige used the archived summary template with a freshly tokenizer-sized 4K excerpt.
- Non-streaming chat completions, temperature `0.0`, thinking disabled, `cache_prompt=false` except warm edits.
- One fresh plain control server and three fresh servers per mode and model. Three additional fresh fast W4A8 servers measured MiniCPM5 prefill.
- Fixed model order of MiniCPM5, Nanbeige and Qwen4. Fixed route order of plain, strict, fast, turbo, followed by the separate W4A8 measurement where applicable.
- Whole-prompt prefill uses server `prompt_per_second`. Decode uses server `predicted_per_second`.
- Median of three physical observations per published oxe throughput cell, rounded to two decimal places. **No slow measured runs discarded.**

### Archived comparison evidence

- [v0.7.0 Snapdragon X Plus showcase and llama.cpp measurements](https://github.com/oxstack/oxe/blob/60d6768157fb85321ed80d335eaa7f63ce24a376/docs/lab-notes/V070-X-PLUS-SHOWCASE.md)
- [v0.9.0 Snapdragon X Plus methodology and parity controls](https://github.com/oxstack/oxe/blob/60d6768157fb85321ed80d335eaa7f63ce24a376/docs/lab-notes/V090-SNAPDRAGON-X-PLUS-FINAL.md)
- [Upstream llama.cpp `a4b2f3b`](https://github.com/ggml-org/llama.cpp/commit/a4b2f3b199bf8aef260b04c13ddddad32225a0ea) — native Release build, eight CPU threads, one slot, zero GPU layers.

The archived Nanbeige and Qwen4 summary baselines used 2,414 and 5,548 input tokens respectively. Their 4K comparison cells are intentionally empty.

## 6. Safety and teardown verification

| Check | Observed result |
|---|---|
| Measured requests | **153/153 completed** |
| Strict greedy controls | **45/45 passed** |
| Measurement server processes | 33 |
| Additional untimed setup launch | 1 |
| Graceful SIGTERM exits | **34/34, status 0** |
| Benchmark scope memory limit | 24 GiB |
| Benchmark scope swap limit | 0 B |
| Benchmark scope peak swap | **0 B** |
| Benchmark process swap | **0 B** |
| CMA free before first launch | 1,158,212 KiB |
| CMA free after final cleanup | 1,940,864 KiB |
| Net CMA loss | **0 B** |
| Lingering benchmark servers | **0** |
| Private port 29842 | Released |
| Existing service on port 8090 | Preserved, same listener |
| Temporary benchmark files and packed caches | Removed |
| Git working tree | Clean |
| Commits, pushes, PRs | None |

**Host-wide memory caveat:** The host already had swap in use before benchmarking. Host swap usage increased from 1,882,384 KiB at initial inspection to 7,004,636 KiB after cleanup. Every benchmark cgroup individually remained at zero swap. Host paging and changing available memory are limitations on cross-mode performance attribution.

One untimed setup launch encountered a PID-marker expansion issue. It exited cleanly following SIGTERM before receiving any benchmark requests. The corrected launcher completed the entire measured suite.

---

**Publication takeaway:** On Snapdragon X Plus, oxe v0.9.9 achieved **483.15 tok/s strict MiniCPM5 prefill**, **752.44 tok/s fast W4A8 prefill**, and **125.31 tok/s strict repeated-edit decode**, with **45/45 strict greedy parity checks across all three models**. Relaxed modes delivered workload-dependent gains and changed generated text.
