# Yoga Slim 7x qualification for Snapdragon X

**Hold both PRs.** On this 12-core X Elite, neither [#307](https://github.com/oxstack/oxe/pull/307) nor [#312](https://github.com/oxstack/oxe/pull/312) met the requirement to tie or beat v0.9.0 on every workload. Across 48 medians (three models, two load conditions and eight rates), #307 tied or beat v0.9.0 in 17 and #312 in 21. Against CPU llama.cpp v1.2.0 on the same inputs, #307 won 44/48 comparisons and #312 won 48/48. The two new policies are independently opt-in. These are preview measurements with partial Qwen4 residency. [Raw passes and parity fingerprints](V091-YOGA-ELASTIC.json) accompany the tables.

- With one busy core, #307 improved MiniCPM5 prefill from 296.76 to 326.04 tok/s. Qwen4 warm edit dropped from 42.51 to 28.83 tok/s. Bounded spinning did not guarantee stable performance under contention.
- The rejected 12-thread pilot slowed all three prefill workloads. With one busy core Nanbeige code fell from 18.21 on #307 to 5.42 tok/s. The pilot had one pass per condition. It was withdrawn before repeated timing.
- #312 keeps Qwen4 prefill at eight and allows 12 threads for verification at widths of at least 12. Clean prefill recovered from 51.55 in the pilot to 211.85 tok/s. Busy warm edit reached 45.59, but cold edit fell to 22.97 against 42.72 on v0.9.0. Timing alone does not identify which dispatches used the wider team.
- MiniCPM5 with the one-observation trigger and 64/96/128-step cooldown beat plain code on the busy desktop, 63.21 versus 57.90 tok/s. Decode after 4K missed the plain floor, 35.68 versus 49.57. A cooldown cannot recover the time spent probing a draft, and exact SAM can still run. Plain clean code ranged from 36.4 to 59.2 tok/s. Nanbeige is a negative control for the final switches.
- The measurements were grouped by build. Desktop load, temperature, placement and file cache can affect medians. A lower median fails this promotion gate even when the experiment cannot establish causality.

Rates are tok/s. Each entry is the median over the stated number of fresh servers. The 4K column covers all 4,096 uncached prompt IDs. After 4K covers the subsequent 16-token generation. Other columns cover 96 generated tokens each. Greedy repeats the sampled prose prompt at temperature zero.

## Head-to-head results

Each cell counts the medians that tied or beat the named baseline across the eight rates shown below. The gate for each build is 48/48 against v0.9.0.

| Model | Load | #307 vs v0.9.0 | #307 vs llama.cpp | #312 vs v0.9.0 | #312 vs llama.cpp |
|---|---|---:|---:|---:|---:|
| Qwen4 | clean | 4/8 | 8/8 | 3/8 | 8/8 |
| Qwen4 | busy | 0/8 | 7/8 | 4/8 | 8/8 |
| MiniCPM5 | clean | 3/8 | 7/8 | 3/8 | 8/8 |
| MiniCPM5 | busy | 3/8 | 6/8 | 4/8 | 8/8 |
| Nanbeige | clean | 2/8 | 8/8 | 3/8 | 8/8 |
| Nanbeige | busy | 5/8 | 8/8 | 4/8 | 8/8 |

## Qwen4-35B-A3B-UD-Q4_K_S

### Clean desktop

| Build | Passes | 4K prefill | After 4K | Prose | Code | Cold edit | Warm edit | Seed 42 | Greedy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0 | 3 | 68.05 | 14.52 | 16.14 | 17.02 | 19.11 | 18.42 | 16.13 | 17.73 |
| v0.9.0 | 3 | 220.47 | 33.68 | 18.41 | 22.88 | 48.57 | 50.37 | 19.07 | 28.04 |
| #307 | 3 | 211.22 | 26.35 | 19.49 | 23.78 | 32.50 | 45.40 | 24.21 | 30.03 |
| 12-thread pilot | 1 | 51.55 | 33.15 | 26.19 | 22.21 | 19.98 | 44.02 | 18.77 | 30.53 |
| #312 opt-in | 3 | 211.85 | 38.59 | 17.56 | 22.80 | 33.86 | 44.35 | 23.59 | 29.45 |
| v0.9.0 plain | 1 | 228.10 | 14.90 | 12.81 | 18.78 | 22.22 | 20.03 | 19.39 | 25.04 |

### One busy background thread

| Build | Passes | 4K prefill | After 4K | Prose | Code | Cold edit | Warm edit | Seed 42 | Greedy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0 | 3 | 61.93 | 12.74 | 13.09 | 16.59 | 15.53 | 12.18 | 11.86 | 14.58 |
| v0.9.0 | 3 | 207.13 | 27.52 | 16.44 | 20.63 | 42.72 | 42.51 | 20.99 | 27.15 |
| #307 | 3 | 195.54 | 25.54 | 12.98 | 19.52 | 35.23 | 28.83 | 16.85 | 27.03 |
| 12-thread pilot | 1 | 41.97 | 30.77 | 10.60 | 13.77 | 27.08 | 39.03 | 21.54 | 29.95 |
| #312 opt-in | 3 | 204.94 | 35.85 | 16.54 | 20.54 | 22.97 | 45.59 | 22.16 | 26.28 |
| v0.9.0 plain | 1 | 216.48 | 16.36 | 11.29 | 17.01 | 17.58 | 20.15 | 20.44 | 23.83 |

## MiniCPM5-15B-A2.5B-Q4_K_M

### Clean desktop

| Build | Passes | 4K prefill | After 4K | Prose | Code | Cold edit | Warm edit | Seed 42 | Greedy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0 | 3 | 101.04 | 19.63 | 46.28 | 43.76 | 45.30 | 45.44 | 45.94 | 45.65 |
| v0.9.0 | 3 | 308.02 | 32.91 | 55.91 | 68.74 | 87.66 | 75.34 | 50.45 | 50.43 |
| #307 | 3 | 328.40 | 34.68 | 55.13 | 65.64 | 86.90 | 83.78 | 49.91 | 41.60 |
| 12-thread pilot | 1 | 109.54 | 9.24 | 55.19 | 48.09 | 23.93 | 21.94 | 50.57 | 35.88 |
| #312 opt-in | 3 | 304.08 | 36.40 | 47.43 | 63.03 | 85.82 | 76.77 | 49.32 | 54.71 |
| v0.9.0 plain | 3 | 264.12 | 29.16 | 31.71 | 36.97 | 36.64 | 59.35 | 56.48 | 59.07 |

### One busy background thread

| Build | Passes | 4K prefill | After 4K | Prose | Code | Cold edit | Warm edit | Seed 42 | Greedy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0 | 3 | 94.40 | 18.49 | 45.84 | 42.23 | 42.82 | 43.88 | 45.82 | 43.08 |
| v0.9.0 | 3 | 296.76 | 34.22 | 52.47 | 67.78 | 87.29 | 67.44 | 49.01 | 51.66 |
| #307 | 3 | 326.04 | 32.96 | 55.82 | 67.08 | 75.56 | 69.38 | 42.11 | 39.15 |
| 12-thread pilot | 1 | 96.07 | 12.05 | 52.29 | 68.24 | 17.92 | 15.51 | 50.56 | 26.31 |
| #312 opt-in | 3 | 290.39 | 35.68 | 58.41 | 63.21 | 83.11 | 71.91 | 48.96 | 54.74 |
| v0.9.0 plain | 3 | 304.75 | 49.57 | 58.61 | 57.90 | 57.22 | 58.32 | 57.57 | 51.85 |

## Nanbeige4.3-3B-Q6_K

### Clean desktop

| Build | Passes | 4K prefill | After 4K | Prose | Code | Cold edit | Warm edit | Seed 42 | Greedy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0 | 3 | 56.44 | 5.83 | 12.72 | 13.13 | 10.79 | 11.39 | 11.87 | 11.52 |
| v0.9.0 | 3 | 202.65 | 11.40 | 27.74 | 24.59 | 26.61 | 21.91 | 14.86 | 20.47 |
| #307 | 3 | 201.41 | 9.62 | 27.44 | 23.74 | 25.89 | 29.15 | 16.04 | 16.99 |
| 12-thread pilot | 1 | 94.93 | 5.07 | 9.92 | 9.64 | 8.62 | 8.36 | 12.49 | 9.16 |
| #312 opt-in | 3 | 201.75 | 11.71 | 27.32 | 22.76 | 21.43 | 27.27 | 16.63 | 16.97 |
| v0.9.0 plain | 1 | 215.68 | 13.59 | 16.56 | 13.55 | 15.59 | 16.50 | 16.56 | 16.01 |

### One busy background thread

| Build | Passes | 4K prefill | After 4K | Prose | Code | Cold edit | Warm edit | Seed 42 | Greedy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| llama.cpp v1.2.0 | 3 | 51.41 | 5.17 | 11.30 | 11.10 | 11.66 | 10.42 | 12.48 | 11.37 |
| v0.9.0 | 3 | 189.42 | 8.28 | 24.37 | 20.62 | 18.45 | 19.24 | 14.95 | 16.75 |
| #307 | 3 | 203.31 | 9.97 | 25.80 | 18.21 | 22.76 | 24.56 | 14.62 | 13.21 |
| 12-thread pilot | 1 | 100.65 | 3.10 | 7.12 | 5.42 | 5.80 | 5.98 | 8.15 | 6.65 |
| #312 opt-in | 3 | 183.63 | 11.35 | 24.94 | 20.19 | 20.34 | 25.21 | 14.73 | 14.15 |
| v0.9.0 plain | 1 | 205.17 | 13.36 | 12.86 | 15.10 | 16.60 | 16.56 | 15.84 | 13.98 |

## Strict checks

Each of v0.9.0, #307 and the revised #312 matched its corresponding v0.9.0 plain control on **108/108 greedy requests and 18/18 seeded requests** across the three models and both load conditions. Plain used the same model and load with the companion removed and `--spec-type none`. The check compares SHA-256 of the complete generated ID arrays, with the output counts asserted. A fixed seed tests that schedule only. The llama.cpp comparison uses identical input arrays and checks throughput. Outputs may differ across engines.

- Qwen4 passed `native_mtp_full_row_replay` on all three builds. After repeated 4K Hexagon prefill, every finite FP32 score matched bitwise between dense and checkpoint-replayed argmax verification for widths 2, 4, 8 and 25. That covers 39 × 248,320 logits per build, including discarded lanes, at 0 ULP. All four window hashes, the prefill hash and the state hash agreed across builds. This separate test uses 12 threads, MTP depth three, context 4,608 and 224 experts per layer.
- MiniCPM5 and Nanbeige passed `strict_companion_full_row_replay` on both PRs. The #307 test binary included just the additional test source. After reset, speculative rows matched single-token decoding at 0 ULP for 96 × 130,560 and 96 × 166,144 finite FP32 logits respectively. This CPU test uses the short Rust prompt in [the test](../../crates/server/src/tests_horizon.rs), default CPU pools, context 2,048 and depth seven. These replay checks cover their specified windows, independently of timed HTTP output checks.
- All 88 measured servers, including 18 llama.cpp servers, the pilot and plain controls, exited with status 0. All reported 0 B peak group swap under `MemorySwapMax=0` and 0.00% idle CPU from user plus system ticks over three seconds after one settling second. This measures the server process. The host had existing swap use.

## Reproduction

- Lenovo Yoga Slim 7x, Snapdragon X Elite X1E-80-100, 12 Oryon cores, 32 GiB, Linux aarch64. The busy condition adds one unpinned `yes` process writing to /dev/null for the entire run. Clean means no injected load. Servers ran serially on loopback and received SIGTERM after measurement. Runs shared a swap-disabled scope within each group. The recorded peak is cumulative within that scope.
- Built on oscar-mini with `cargo build --release --locked -p server --bin oxe-server --features flash,flash-npu-device`. The source revisions were [v0.9.0](https://github.com/oxstack/oxe/commit/b1cfb3e8), #307 at `6c7697c7` rebased onto `3871ad10` (tree `d080402cffcdb0c02f7e85f8b70bbd3916f308b8`), [pilot](https://github.com/oxstack/oxe/commit/af0f35e8a00b0e92f237ca8509bb0b109ae446ed) and [revised opt-in](https://github.com/oxstack/oxe/commit/e4eebadfe6f52fbfcbe72c41cd91d269c0375668). Both experiments used `OXE_ELASTIC_TEAM=1` and `OXE_DSPARK_PLAIN_COOLDOWN=1`. The pilot widened prefill too. The revision leaves the generic prefill and verify pool at ten, with eight decode threads.
- Private weight copies and a newly generated expert sidecar. Strict device prefill, installed v73 runtime, idle reprefill off, native Qwen4 MTP depth five, MiniCPM5 DSpark Q8_0 and Nanbeige DFlash2 Q4_K_M depth seven. Full Qwen4 admission was unreliable. After excluding startup trials, all measured oxe Qwen4 runs used `OXE_QWEN4_EXPERT_LIMIT_MIB=16184` with 224/256 verified via health. Requests began at readiness with background prewarm enabled. These runs cannot validate fully resident performance.
- [llama.cpp v1.2.0](https://github.com/ggml-org/llama.cpp/commit/7b923e60af99239b876f33c192b736623ab573cf) was rebuilt with GCC 16.1.1, native CPU Release, no BLAS, no warmup, one slot, no drafter. Wave 1C thread counts were ten decode and batch on Qwen4, eight and ten on the other two. This is an end-to-end comparison against CPU llama-server. The original Wave 1C binary was unavailable.
- Context 5,120, ubatch 2,048, reasoning off, nonstreaming `/completion`, EOS ignored, token IDs returned. Wave 1C inputs in order were 42 through 297 repeated 16 times, prose, code, edit, extended edit, sample and greedy. Text used `/tokenize` without special tokens. Only the extended edit requested prompt caching. Sampling used T=0.6, seed 42, top-k 16, top-p 1, min-p 0. The warm edit reused 46 tokens in oxe and 42 in llama.cpp on Qwen4. Both engines reused 42 on MiniCPM5 and 46 on Nanbeige. The added post-4K decode length and sampling coverage differ from Wave 1C. This suite differs from the chat-templated [v0.9.0 release suite](V090-SNAPDRAGON-X-ELITE-FINAL.md).
- JSON run keys contain zero-based model index, load, build and pass number. `new` is the rejected pilot and `final` the revised opt-in. Row fields are listed in order. Token hashes use Python default JSON array serialization. CPU idle counts are ticks and swap fields are bytes.
