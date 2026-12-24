# oxe v0.9.9 — Apple M2 Linux benchmarks

**Apple M2 · 16 GiB · Omarchy Linux ARM64**  
24 December 2026 · [v0.9.9 (`60d67681`)](https://github.com/oxstack/oxe/commit/60d6768157fb85321ed80d335eaa7f63ce24a376) · CPU inference

**Strict mode beats the archived llama.cpp v1.2.0 baseline in 9 of 10 workloads**, with **780/780 greedy token IDs** and **30/30 response texts** matching independent plain decoding. All 20 server processes completed with **0 B swap and zero OOM kills**.

## Performance

Three-run medians in tokens per second. Higher is better. Bold indicates the highest median per workload.

### MiniCPM5-15B-A2.5B Q4_K_M · SAM

| Engine | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0¹ | 39.07 | 11.29 | 12.74 | 8.24 | 17.09 |
| oxe v0.9.9 `:strict` | 85.32 | 12.46 | 13.22 | 7.23 | 63.23 |
| oxe v0.9.9 `:fast` | 92.42 | 14.65 | 14.21 | 9.48 | 72.13 |
| oxe v0.9.9 `:turbo` | **95.36** | **15.11** | **17.63** | **11.35** | **75.00** |

| Speedup vs llama.cpp | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| `:strict` | 2.18× | 1.10× | 1.04× | 0.88× | 3.70× |
| `:fast` | 2.37× | 1.30× | 1.12× | 1.15× | 4.22× |
| `:turbo` | 2.44× | 1.34× | 1.38× | 1.38× | 4.39× |

**Observation.** Turbo leads all five MiniCPM5 workloads. Strict cold edit trails llama.cpp by 12.3%. The automatic memory-pressure policy skipped the available DSpark companion and enabled SAM in all nine measured launches.

### Nanbeige4.3-3B Q6_K · DFlash2

| Engine | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0¹ | 25.70 | 6.95 | 7.27 | 6.76 | 6.80 |
| oxe v0.9.9 `:strict` | 49.29 | 10.32 | 19.88 | 9.25 | **38.92** |
| oxe v0.9.9 `:fast` | 49.04 | 10.62 | 19.73 | **12.30** | 10.15 |
| oxe v0.9.9 `:turbo` | **49.37** | **11.11** | **19.90** | 11.77 | 10.14 |

| Speedup vs llama.cpp | 4K prefill | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| `:strict` | 1.92× | 1.49× | 2.73× | 1.37× | 5.72× |
| `:fast` | 1.91× | 1.53× | 2.71× | 1.82× | 1.49× |
| `:turbo` | 1.92× | 1.60× | 2.74× | 1.74× | 1.49× |

**Observation.** Strict delivers the strongest warm-edit performance. Fast and turbo run approximately 74% slower than strict on this workload despite full prompt reuse. Strict accepted 30 drafted warm-edit tokens in every pass, compared with 20–22 for the relaxed modes.

¹ Archived [llama.cpp v1.2.0 benchmark](docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.md), commit `7b923e60`, measured 18 December 2026. Baseline medians independently recalculated from the archived [raw JSON](docs/lab-notes/V091-APPLE-M2-LINUX-FINAL.json). Only oxe was freshly measured.

## Memory

Process peak RSS in GiB, including file-backed pages. Each cell reports the median and maximum across three launches.

| Model | Engine | Peak RSS median | Peak RSS maximum | Swap |
|---|---|---:|---:|---:|
| MiniCPM5 | llama.cpp v1.2.0¹ | 7.986 | 8.131 | 0 B |
| MiniCPM5 | `:strict` | 7.151 | 7.167 | 0 B |
| MiniCPM5 | `:fast` | 7.175 | 7.198 | 0 B |
| MiniCPM5 | `:turbo` | 7.165 | 7.189 | 0 B |
| Nanbeige | llama.cpp v1.2.0¹ | 7.735 | 7.907 | 0 B |
| Nanbeige | `:strict` | 5.713 | 5.715 | 0 B |
| Nanbeige | `:fast` | 5.733 | 5.733 | 0 B |
| Nanbeige | `:turbo` | 5.736 | 5.736 | 0 B |

Strict median peak RSS was **10.5% lower** for MiniCPM5 and **26.1% lower** for Nanbeige than the archived llama.cpp measurements.

The independent plain controls peaked at 7.332 GiB and 4.253 GiB respectively. RSS depends on file residency and available memory.

## Correctness and output agreement

Each mode produced 390 output IDs across 15 requests per model. ID agreement counts identical token IDs at corresponding output positions. Text agreement requires an identical complete returned string.

| Model | Comparison | Matching IDs | ID agreement | Identical texts |
|---|---|---:|---:|---:|
| MiniCPM5 | `:strict` vs plain | **390/390** | **100%** | **15/15** |
| MiniCPM5 | `:fast` vs strict | 258/390 | 66.15% | 6/15 |
| MiniCPM5 | `:turbo` vs strict | 225/390 | 57.69% | 6/15 |
| Nanbeige | `:strict` vs plain | **390/390** | **100%** | **15/15** |
| Nanbeige | `:fast` vs strict | 298/390 | 76.41% | 10/15 |
| Nanbeige | `:turbo` vs strict | 229/390 | 58.72% | 7/15 |

### Exact text agreement by workload

| Model and mode | 4K | Prose | Code | Cold edit | Warm edit |
|---|---:|---:|---:|---:|---:|
| MiniCPM5 `:fast` | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 |
| MiniCPM5 `:turbo` | 0/3 | 0/3 | 0/3 | 3/3 | 3/3 |
| Nanbeige `:fast` | 3/3 | 1/3 | 3/3 | 0/3 | 3/3 |
| Nanbeige `:turbo` | 3/3 | 0/3 | 3/3 | 0/3 | 1/3 |

### Output coherence

- **MiniCPM5.** All three modes produced coherent prose and plausible partial Python continuations. Both relaxed modes preserved the requested variable rename in all six edit samples. Prose wording and code initialization differed from strict.
- **Nanbeige.** Prose remained readable. Every mode reproduced the same incomplete, repeated `pass` code stub. Strict edits began with explanatory prose despite the code-only instruction. Fast cold edits repeatedly duplicated introductory wording. Turbo edits exhibited repetition or unintended function changes.
- **Scope.** The strict result establishes greedy parity on these fixtures and this CPU backend. The 32-token samples cannot establish complete program correctness, general output quality, sampled-distribution equivalence or full-logit parity.

## Reproduction methodology

| Setting | Configuration |
|---|---|
| Hardware | Apple M2 · 16 GiB · Omarchy Linux ARM64 |
| Kernel | `7.3.0-11-1-ARCH` |
| Release | `v0.9.9` · `60d6768157fb85321ed80d335eaa7f63ce24a376` |
| Compiler | Rust 1.99.1 |
| Backend | CPU, performance governors |
| Decode | 4 workers, cores 4–7 |
| Prefill | 8 workers, cores 0–7 |
| Context | 16,384 tokens |
| MiniCPM5 | Q4_K_M, automatic SAM-15, DSpark skipped under memory pressure |
| Nanbeige | Q6_K, DFlash2 Q4_K_M, depth 7, block 8 |
| Sampling | Greedy, temperature 0, EOS ignored |
| Repetitions | Three independent server launches per mode and model |
| Controls | One independent `--spec-type none` launch per model |
| Memory | Fresh systemd scopes with `MemorySwapMax=0`, host swap disabled |

The remote release tag was verified against the checkout. All four cached GGUF SHA-256 hashes matched the archived evidence.

### Release build

```bash
OX_BUILD_VERSION=0.9.9 CARGO_INCREMENTAL=0 \
cargo build --locked --release -p server \
  --features flash --bin oxe-server -j4
```

Binary SHA-256:

```text
ed003380cbb6ad0633e108cbd0cd861a41e77d40037c814f0b0ce80341f70feb
```

### Server and mode routing

```bash
./oxe-server --model "$MODEL" --port 18769 \
  --alias bench:strict \
  --fast-alias bench:fast \
  --turbo-alias bench:turbo
```

| Mode | Request `model` | Additional server flags |
|---|---|---|
| `:strict` | `bench:strict` | None |
| `:fast` | `bench:fast` | None |
| `:turbo` | `bench:turbo` | None |
| Plain control | `bench:strict` | `--spec-type none` |

All requests used `POST /completion`. Every response's `timings.mode`, input count, output count and cache count were checked. The archived request bodies were reused with the model alias added. `exactness` remained omitted.

### Prompt fixtures

| Workload | MiniCPM5 input | Nanbeige input | Output | Prompt reuse |
|---|---:|---:|---:|---|
| 4K prefill | 4,096 | 4,096 | 2 | Disabled |
| Prose | 21 | 22 | 32 | Disabled |
| Code | 22 | 24 | 32 | Disabled |
| Cold edit | 122 | 123 | 32 | Disabled |
| Warm edit | 122 | 123 | 32 | Full |

- Prefill used contiguous token IDs 1024–5119 and the server's whole-prompt `prompt_per_second`.
- Decode used `predicted_per_second` over 32 output tokens, excluding prompt processing and startup.
- Warm edit immediately repeated the cold edit. Both models reused every prompt token.
- Mode order rotated through strict/fast/turbo, fast/turbo/strict and turbo/strict/fast. MiniCPM5 ran first.
- Cooling followed the archive's 55 °C target with a maximum 45-second wait. Launch temperatures ranged from 54.38–54.94 °C for MiniCPM5 and 54.78–64.01 °C for Nanbeige.
- RSS was observed through `VmHWM`, with `RssAnon` and `VmSwap` sampled every 50 ms. Each scope's `memory.swap.peak` and OOM counters were checked.

### Interpretation

The largest measured strict gains were **2.18× MiniCPM5 whole-prompt prefill**, **2.73× Nanbeige code decode** and **5.72× Nanbeige warm-edit decode** over the archived baseline.

Three passes provide limited evidence for small differences. Thermal conditions, file residency and divergent continuations affect throughput. Prefill remains strict across modes, so differences in measured prefill rates should not be attributed to relaxed decoding.

## Verification and cleanup

| Check | Result |
|---|---|
| Fresh benchmark and control processes | 20/20 completed |
| Completed requests | 100/100 |
| Strict greedy parity | 780/780 IDs · 30/30 texts |
| Peak swap across all processes | **0 B** |
| OOM kills | **0** |
| Graceful server exits | 20/20 |
| Remaining test servers | 0 |
| Temporary build and generated weight caches | Removed |
| Model downloads | None |
| Git working tree | **Clean** |
| Commits, pushes and PRs | None |
