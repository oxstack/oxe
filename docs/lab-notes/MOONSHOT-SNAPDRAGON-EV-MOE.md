# Snapdragon X Plus speculative verification experiments

**Disposition** — Keep both experiments disabled. The source fixes apply unconditionally. Across three available models, all six 24-token prose and code requests plus three warm-ups matched every hashed f32 prediction row in the corrected run. Full-logit runs and 64-token throughput runs are separate experiments. Matching token IDs for the longer runs alone cannot establish 0-ULP equality of those logits.

The first pass showed why a higher decode rate alone is insufficient. MiniCPM5 15B code went from 57.45 to 100.04 tok/s with the panel flag, while the call count went from 63 to 13. That change in proposal activity prevents attributing the gain to panel reuse. Qwen4 also allocated different R4 cache sizes. Nanbeige prose fell from 35.66 to 17.03 tok/s with adaptive depth. No experiment demonstrated a repeatable gain across the required workload and resource checks.

Every benchmark scope reported zero peak swap. Some processes exited with less free CMA than at launch. The corrected Qwen4 process recorded one idle tick during diagnostics and two during timing (1.0% of a core over two seconds at 100 Hz). These measurements cannot certify complete CMA recovery or universal zero idle CPU. There was no independent DRAM traffic measurement, proxy or SSE latency test, or live image shutdown timing. The CPU, HMX emulator and decoder cancellation tests exercise cooperative boundaries. A blocking device invocation still has to return before execution can reach the next check.

Control `e272ed92650a47cc42014942f11a0a2c4c483370`, Linux aarch64, Snapdragon X Plus X1P42100, eight Oryon cores, 32 GiB, `cma=2G`. The installed v73 DSP library had SHA-256 `bce6b743e57d75f063c1c13c03ca596d7fa022cd63d15d1393ea6125022b4edc`. Both builds used the repository release profile and `cargo build --locked --release -p server --bin oxe-server --features flash-npu-device` with the system open FastRPC headers.

## What changed

* `OXE_EV_DEPTH=1` records wall time around the draft and target verification call. The controller estimates the conditional probability of accepting each additional token, stopping after the first rejection. For each measured budget it divides one plus the sum of cumulative survival probabilities by smoothed milliseconds. It probes the maximum budget and smaller widths, then retries the maximum every twelve rounds. The existing drivers can widen to extended SAM or tree proposals at the full budget. Requested budget and physical row count can differ. The observed acceptance length is a proxy for the winning tree path.
* Each request starts with independent estimates. Neural and copy proposals have separate cost curves, split again at 4,096 past tokens. The previous proposer predicts the next. The controller leaves depth overrides, tune tables, sampled decoding, relaxed aliases and packed multi-request verification alone. The batch coordinator restores the full depth after a singleton call. The serial path leaves triple lookahead alone.
* The baseline already buckets routes by expert and dispatches Q4_K, Q6_K and Q8_0 lane kernels. `OXE_VERIFY_PANELS=1` retains a hot expert as one task when its users fit a single panel and there are enough unique experts to occupy the team. The small-panel specialization bounds eight pointer tables to 16 entries each instead of 128. Destinations still use the original (lane, slot) addresses and the reduction order is unchanged. This changes scheduling in the Rust MoE engine. Qwen4 uses its own R4 expert implementation.
* On Qwen4 the panel switch selects an AArch64 GDN tree specialization for non-primary terminal branches. It computes the same journal delta and query fold while omitting the final 2 KiB slab store. The primary leaf and every branch needed by another node keep their state. No GPU or DSP arithmetic was changed. The Wave 3 fixture compared 5,981,672 bytes including replay, deferred trees, convolution and normalization, SHA-256 `6e7981a60cbf50292f7a91467201f1b51180f436d0427a49ab776e7520dabd49`. Separate direct checks compare the leaf attention and journal against the storing kernel.

## Measurement protocol

| Target | Weights | Draft |
|---|---|---|
| Nanbeige4.3-3B | Q6_K | DFlash2 Q4_K_M + SAM |
| MiniCPM5-15B-A2.5B | Q4_K_M | DSpark + SAM |
| Qwen4-35B-A3B | UD-Q4_K_S, R4 sidecar | DFlash2 BF16 file, runtime Q4_K + SAM |

The requested MiniCPM5-8B-A1B and matching DSpark weights were unavailable on the device. The 15B results apply only to that model.

Each server started in a fresh process after a graceful service stop, in a user scope with `MemorySwapMax=0`. Flags included `--ctx-size 4096 --ubatch-size 512 --oxe-npu-prefill device --oxe-cpus 0-7 --no-idle-reprefill` and `--engine qwen4` for Qwen4. The timed and full-row passes set `OXN_ATTENDED=1`, `OXE_PREWARM=0`, `OXE_TIMING_DIAG=1` and `OXE_BATCH_MAX_SEQS=1`. Model loading, the eight-token warm-up on “The capital of France is” and shutdown are outside the reported rates. The OS page cache was retained. Each POST to `/completion` used temperature 0, seed 42, `return_tokens=true`, `ignore_eos=true` and `cache_prompt=false`. All recorded prompts had zero cached tokens and strict mode. Rates come from server timings. ID hashes cover little-endian u32 token IDs. “same” means the actual ID arrays matched the corresponding control in that table.

The two prompts, in order, as JSON strings were

```json
[
  "Explain the role of tides in a coastal ecosystem in three detailed paragraphs. Include an example of a species that benefits from tidal cycles and describe how it adapts to changes in water level.\n",
  "# Implement a Python function that computes the nth Fibonacci number using an iterative algorithm with constant space. Include validation for negative inputs, then write three unit tests.\ndef fibonacci(n: int) -> int:\n    \"\"\"Return the nth Fibonacci number.\"\"\"\n    "
]
```

The idle sample counts process user and system ticks over two seconds after three seconds of settling. Zero ticks gives 0.000% at this resolution. Free CMA comes from the system-wide `/proc/meminfo` counter immediately before launch and within five seconds of SIGTERM and process exit. A later rise in free CMA cannot establish ownership. Scope peak swap covers the entire measurement scope. The host already had unrelated swap in use.

## Corrected controller

`base` is the unmodified control. `v2` enables both experiments. A driver that falls back to ordinary decode now contributes elapsed time and a zero proposal-availability observation for that budget. This avoids repeatedly probing the same width when the driver returns no draft. Conditional acceptance stays unchanged for those rounds.

### 64-token timing

In the reversed run MiniCPM5 15B gained on both prompts. On code it accepted 54 of 57 draft tokens and made 14 engine calls, compared with 42 of 62 and 27 calls for the control. Nanbeige and Qwen4 both slowed down on both prompts. With equal 17 GiB R4 caches, Qwen4 prose took 62 calls against 55 and spent 84.89 ms against 3.50 ms checkpointing. The two Qwen4 runs had opposite outcomes across passes. Each table reports a single observation per cell.

All six candidate token streams matched the controls. The final group of six processes finished with 1,949,040 KiB free CMA against 1,869,284 KiB initially. Individual deficits included 22,472 KiB on Nanbeige and 244 KiB on Qwen4.

| Target | Build | Prompt | In | Out | Prefill tok/s | Decode tok/s | Accepted / drafted | ID SHA-256 |
|---|---|---|---:|---:|---:|---:|---:|---|
| Nanbeige | v2 | prose | 38 | 64 | 80.91 | 30.43 | 40 / 84 | same |
| Nanbeige | v2 | code | 55 | 64 | 112.13 | 30.23 | 43 / 95 | same |
| Nanbeige | base | prose | 38 | 64 | 80.61 | 38.68 | 50 / 121 | `9086d8121d691ba851fe1828a99f3d490aec52b68eb21131bc6a541c7b4dc4fb` |
| Nanbeige | base | code | 55 | 64 | 110.94 | 31.79 | 50 / 120 | `57ec69f5f7d77fb6cb117034e88327c60cd0692106752702da9c9f148ea958ba` |
| MiniCPM5 15B | v2 | prose | 37 | 64 | 129.02 | 62.48 | 23 / 42 | same |
| MiniCPM5 15B | v2 | code | 51 | 64 | 162.11 | 102.66 | 54 / 57 | same |
| MiniCPM5 15B | base | prose | 37 | 64 | 120.82 | 58.50 | 8 / 13 | `9df4fe580cf9279461945f5064ac4155570db625d4afdfb02da4483373dfd3d4` |
| MiniCPM5 15B | base | code | 51 | 64 | 170.80 | 64.39 | 42 / 62 | `88ef505d60ae757d91b2a6b04966412c918590e3e0b5958315aaec8e583563b6` |
| Qwen4 | v2 | prose | 40 | 64 | 16.01 | 7.87 | 1 / 2 | same |
| Qwen4 | v2 | code | 52 | 64 | 14.74 | 10.19 | 36 / 42 | same |
| Qwen4 | base | prose | 40 | 64 | 13.77 | 9.26 | 8 / 14 | `304919b739e9289bad9058246de7f7aebc198913028c5afc37a977684b4a0e0f` |
| Qwen4 | base | code | 52 | 64 | 18.52 | 10.63 | 29 / 45 | `23f24a73e12b239e2176fc9334b344cf413df75d284b374838f7cc337945e0f8` |

| Model | Build | VmHWM KiB | Scope peak swap bytes | Idle ticks | CMA before / after KiB | Exit |
|---|---|---:|---:|---:|---:|---:|
| Nanbeige | v2 | 5604412 | 0 | 0 | 1869284 / 1846812 | 0 |
| Nanbeige | base | 5604040 | 0 | 0 | 1846812 / 1847472 | 0 |
| MiniCPM5 15B | v2 | 10704880 | 0 | 0 | 1847472 / 1949008 | 0 |
| MiniCPM5 15B | base | 10754692 | 0 | 0 | 1949008 / 1949008 | 0 |
| Qwen4 | v2 | 16934408 | 0 | 2 | 1949008 / 1948764 | 0 |
| Qwen4 | base | 16862076 | 0 | 0 | 1948764 / 1949040 | 0 |

| Model | Build | Task | Calls | Mean engine ms/call | Checkpoint ms | Tokenize ms | R4 cache GiB |
|---|---|---|---:|---:|---:|---:|---:|
| nano | v2 | prose | 23 | 91.40 | 0.77 | 0.100 | — |
| nano | v2 | code | 21 | 100.76 | 0.77 | 0.124 | — |
| nano | base | prose | 13 | 127.22 | 0.68 | 0.110 | — |
| nano | base | code | 18 | 111.78 | 1.09 | 0.132 | — |
| mini | v2 | prose | 40 | 25.58 | 0.79 | 0.018 | — |
| mini | v2 | code | 14 | 44.46 | 0.85 | 0.031 | — |
| mini | base | prose | 55 | 19.87 | 0.96 | 0.018 | — |
| mini | base | code | 27 | 36.77 | 0.78 | 0.032 | — |
| qwen | v2 | prose | 62 | 129.85 | 84.89 | 0.034 | 17.00 |
| qwen | v2 | code | 31 | 201.81 | 19.80 | 0.029 | 17.00 |
| qwen | base | prose | 55 | 125.58 | 3.50 | 0.031 | 17.00 |
| qwen | base | code | 34 | 175.38 | 56.49 | 0.027 | 17.00 |

### Prediction-row comparison

`OXE_TRIPLE_AUDIT=1` forces full greedy prediction rows. Each digest covers all concatenated little-endian f32 logits for the stated request. Audit timings include hashing and concurrent compilation or testing and are excluded from speed conclusions. These checks cover the observed strict greedy execution, without a claim about every context length, KV serialization or sampling distribution.

| Target | Build | Prompt | In | Out | Prefill tok/s | Decode tok/s | Accepted / drafted | ID SHA-256 |
|---|---|---|---:|---:|---:|---:|---:|---|
| Nanbeige | base | prose | 38 | 24 | 39.55 | 8.19 | 27 / 56 | `b1423453776cf0be8e50033af6d6b55d706df91b6d684d25fe0baf00660a4d91` |
| Nanbeige | base | code | 55 | 24 | 48.72 | 6.06 | 21 / 64 | `b3b9ad38c837f8da68ca29078f0b9bfc0192e2ac1d763ccf7fde4a2f4bdcb1ad` |
| Nanbeige | v2 | prose | 38 | 24 | 42.66 | 4.80 | 25 / 46 | same |
| Nanbeige | v2 | code | 55 | 24 | 34.69 | 4.96 | 14 / 39 | same |
| MiniCPM5 15B | base | prose | 37 | 24 | 51.86 | 11.37 | 7 / 10 | `a75f36d38bc32cad01371af253b62233ec71fccd1c36bd3af9c78995f00eb81f` |
| MiniCPM5 15B | base | code | 51 | 24 | 61.50 | 18.67 | 22 / 27 | `f5879f3d3e840d1d8b9b275fe02bdec39412d5f74913c1c8098f74f85dd75912` |
| MiniCPM5 15B | v2 | prose | 37 | 24 | 38.69 | 8.08 | 9 / 12 | same |
| MiniCPM5 15B | v2 | code | 51 | 24 | 53.47 | 7.76 | 17 / 19 | same |
| Qwen4 | base | prose | 40 | 24 | 5.60 | 1.79 | 6 / 14 | `b2576cbb8c77faffa6ddb4ddb25969d2dedda072b691c1c05d574727b16d1942` |
| Qwen4 | base | code | 52 | 24 | 5.60 | 2.22 | 15 / 20 | `741c0908ca3495fa23d7562b4935b4429d0afac8c4d8ae8198a3f7213c803ee6` |
| Qwen4 | v2 | prose | 40 | 24 | 6.13 | 2.23 | 8 / 24 | same |
| Qwen4 | v2 | code | 52 | 24 | 5.96 | 2.21 | 8 / 15 | same |

| Model | Build | Rows × vocab | Prose SHA-256 | Code SHA-256 |
|---|---|---|---|---|
| Nanbeige | base | 24 × 166144 | `af17934bdda1ff2a761a3461b775254f03ce793181513d90ee18f06417b93720` | `1ae1f20ac702b1cb20f4361ce10e9901237c00358b9b5599710e68b80f920be5` |
| Nanbeige | v2 | 24 × 166144 | `af17934bdda1ff2a761a3461b775254f03ce793181513d90ee18f06417b93720` | `1ae1f20ac702b1cb20f4361ce10e9901237c00358b9b5599710e68b80f920be5` |
| MiniCPM5 15B | base | 24 × 130560 | `7f5e9ed7afbe79ecbc160fec549a547a6510b5cef7577d935e47147d7d0bd232` | `f3cf982ac5c995cabfee4b8d159f1662ebc85c814ef106bb14cd7c580302ee30` |
| MiniCPM5 15B | v2 | 24 × 130560 | `7f5e9ed7afbe79ecbc160fec549a547a6510b5cef7577d935e47147d7d0bd232` | `f3cf982ac5c995cabfee4b8d159f1662ebc85c814ef106bb14cd7c580302ee30` |
| Qwen4 | base | 24 × 248320 | `ea252831dd3eb74d03016a31fc909658ed2cb62ce5ef489e0caddee6ffa1d299` | `71d60469c2adddc7471551330a572526744a99aa41345b168a9a3ecb36702a9f` |
| Qwen4 | v2 | 24 × 248320 | `ea252831dd3eb74d03016a31fc909658ed2cb62ce5ef489e0caddee6ffa1d299` | `71d60469c2adddc7471551330a572526744a99aa41345b168a9a3ecb36702a9f` |

| Model | Build | VmHWM KiB | Scope peak swap bytes | Idle ticks | CMA before / after KiB | Exit |
|---|---|---:|---:|---:|---:|---:|
| Nanbeige | base | 5579784 | 0 | 0 | 1537156 / 1928576 | 0 |
| Nanbeige | v2 | 5649560 | 0 | 0 | 1928576 / 1860992 | 0 |
| MiniCPM5 15B | base | 10645940 | 0 | 0 | 1860992 / 1906048 | 0 |
| MiniCPM5 15B | v2 | 10738288 | 0 | 0 | 1906048 / 1922432 | 0 |
| Qwen4 | base | 15027344 | 0 | 0 | 1922432 / 1924480 | 0 |
| Qwen4 | v2 | 15038596 | 0 | 1 | 1924480 / 1924480 | 0 |

The corrected full-row checks also matched the warm-up on each model. Each pair below had the same SHA-256 digest.

| Model | Warm-up rows × vocab | Warm-up SHA-256 | Total f32 values compared across all three requests |
|---|---:|---|---:|
| Nanbeige | 8 × 166144 | `20c6bd7a5d6d8fbe3cd99fca08e33c1610a205fc6f873e739d2afd9de09de4dd` | 9,304,064 |
| MiniCPM5 15B | 8 × 130560 | `31042973194f7fb7949255c6b7676eac79319131bb873413c98400d443119030` | 7,311,360 |
| Qwen4 | 8 × 248320 | `72ac5dc2bbfc65177db72a6c6e313a71640c4c9e2eab6a976c6caff1eba1c319` | 13,905,920 |

## First pass and separate component tests

These results predate the fallback-accounting correction. `ev` enables only depth selection, `panel` enables only the engine-specific panel or GDN change, and `both` enables both. Nanbeige is dense, so it has only a depth trial. Compilation was paused during these timings. Qwen4 sized its R4 cache from available RAM at startup. Speculative tree shape and draft acceptance varied even without the new controller. The change in the number of engine calls therefore matters when interpreting tok/s.

| Target | Build | Prompt | In | Out | Prefill tok/s | Decode tok/s | Accepted / drafted | ID SHA-256 |
|---|---|---|---:|---:|---:|---:|---:|---|
| Nanbeige | base | prose | 38 | 64 | 85.03 | 35.66 | 48 / 99 | `9086d8121d691ba851fe1828a99f3d490aec52b68eb21131bc6a541c7b4dc4fb` |
| Nanbeige | base | code | 55 | 64 | 94.27 | 13.58 | 43 / 151 | `57ec69f5f7d77fb6cb117034e88327c60cd0692106752702da9c9f148ea958ba` |
| Nanbeige | ev | prose | 38 | 64 | 73.58 | 17.03 | 7 / 16 | same |
| Nanbeige | ev | code | 55 | 64 | 114.36 | 25.97 | 41 / 89 | same |
| MiniCPM5 15B | base | prose | 37 | 64 | 130.16 | 59.96 | 0 / 0 | `9df4fe580cf9279461945f5064ac4155570db625d4afdfb02da4483373dfd3d4` |
| MiniCPM5 15B | base | code | 51 | 64 | 168.41 | 57.45 | 0 / 17 | `88ef505d60ae757d91b2a6b04966412c918590e3e0b5958315aaec8e583563b6` |
| MiniCPM5 15B | panel | prose | 37 | 64 | 136.77 | 60.03 | 28 / 69 | same |
| MiniCPM5 15B | panel | code | 51 | 64 | 169.37 | 100.04 | 50 / 58 | same |
| MiniCPM5 15B | ev | prose | 37 | 64 | 137.32 | 56.11 | 21 / 40 | same |
| MiniCPM5 15B | ev | code | 51 | 64 | 157.39 | 105.48 | 49 / 52 | same |
| MiniCPM5 15B | both | prose | 37 | 64 | 123.76 | 61.39 | 22 / 46 | same |
| MiniCPM5 15B | both | code | 51 | 64 | 159.33 | 107.55 | 49 / 54 | same |
| Qwen4 | base | prose | 40 | 64 | 17.97 | 7.99 | 2 / 7 | `304919b739e9289bad9058246de7f7aebc198913028c5afc37a977684b4a0e0f` |
| Qwen4 | base | code | 52 | 64 | 14.48 | 8.28 | 14 / 28 | `23f24a73e12b239e2176fc9334b344cf413df75d284b374838f7cc337945e0f8` |
| Qwen4 | panel | prose | 40 | 64 | 18.92 | 8.92 | 26 / 55 | same |
| Qwen4 | panel | code | 52 | 64 | 13.97 | 10.80 | 36 / 55 | same |
| Qwen4 | ev | prose | 40 | 64 | 12.80 | 9.24 | 1 / 2 | same |
| Qwen4 | ev | code | 52 | 64 | 15.80 | 9.96 | 34 / 42 | same |
| Qwen4 | both | prose | 40 | 64 | 18.21 | 8.19 | 13 / 36 | same |
| Qwen4 | both | code | 52 | 64 | 15.86 | 10.27 | 35 / 52 | same |

| Model | Build | VmHWM KiB | Scope peak swap bytes | Idle ticks | CMA before / after KiB | Exit |
|---|---|---:|---:|---:|---:|---:|
| Nanbeige | base | 5603608 | 0 | 0 | 1938816 / 1938816 | 0 |
| Nanbeige | ev | 5605864 | 0 | 0 | 1938816 / 1938816 | 0 |
| MiniCPM5 15B | base | 10749896 | 0 | 0 | 1938816 / 1938816 | 0 |
| MiniCPM5 15B | panel | 10767480 | 0 | 0 | 1938816 / 1920384 | 0 |
| MiniCPM5 15B | ev | 10742384 | 0 | 0 | 1920384 / 1916288 | 0 |
| MiniCPM5 15B | both | 10743940 | 0 | 0 | 1916288 / 1914240 | 0 |
| Qwen4 | base | 16117488 | 0 | 0 | 1914240 / 1938816 | 0 |
| Qwen4 | panel | 16613672 | 0 | 0 | 1938816 / 1937556 | 0 |
| Qwen4 | ev | 16443120 | 0 | 0 | 1937556 / 1906048 | 0 |
| Qwen4 | both | 16562892 | 0 | 0 | 1906048 / 1910144 | 0 |

| Model | Build | Task | Calls | Mean engine ms/call | Checkpoint ms | Tokenize ms | R4 cache GiB |
|---|---|---|---:|---:|---:|---:|---:|
| nano | base | prose | 15 | 119.58 | 0.69 | 0.103 | — |
| nano | base | code | 20 | 235.52 | 2.04 | 0.129 | — |
| nano | ev | prose | 56 | 67.09 | 0.78 | 0.106 | — |
| nano | ev | code | 22 | 111.99 | 0.77 | 0.144 | — |
| mini | base | prose | 63 | 16.93 | 0.77 | 0.018 | — |
| mini | base | code | 63 | 17.67 | 0.79 | 0.041 | — |
| mini | panel | prose | 35 | 30.42 | 1.09 | 0.022 | — |
| mini | panel | code | 13 | 49.15 | 0.75 | 0.035 | — |
| mini | ev | prose | 43 | 26.51 | 0.48 | 0.019 | — |
| mini | ev | code | 14 | 43.27 | 0.86 | 0.034 | — |
| mini | both | prose | 41 | 25.40 | 0.98 | 0.019 | — |
| mini | both | code | 14 | 42.44 | 0.80 | 0.034 | — |
| qwen | base | prose | 61 | 130.05 | 73.84 | 0.036 | 13.83 |
| qwen | base | code | 50 | 153.90 | 31.91 | 0.029 | 13.83 |
| qwen | panel | prose | 37 | 193.72 | 10.72 | 0.033 | 14.53 |
| qwen | panel | code | 27 | 218.23 | 34.35 | 0.028 | 14.53 |
| qwen | ev | prose | 62 | 111.65 | 2.86 | 0.036 | 14.32 |
| qwen | ev | code | 29 | 220.15 | 40.61 | 0.027 | 14.32 |
| qwen | both | prose | 50 | 156.29 | 2.84 | 0.033 | 14.46 |
| qwen | both | code | 28 | 221.54 | 30.16 | 0.028 | 14.46 |

### Initial full-row diagnostics

| Target | Build | Prompt | In | Out | Prefill tok/s | Decode tok/s | Accepted / drafted | ID SHA-256 |
|---|---|---|---:|---:|---:|---:|---:|---|
| Nanbeige | base | prose | 38 | 24 | 26.44 | 10.51 | 26 / 62 | `b1423453776cf0be8e50033af6d6b55d706df91b6d684d25fe0baf00660a4d91` |
| Nanbeige | base | code | 55 | 24 | 30.14 | 4.45 | 22 / 61 | `b3b9ad38c837f8da68ca29078f0b9bfc0192e2ac1d763ccf7fde4a2f4bdcb1ad` |
| Nanbeige | both | prose | 38 | 24 | 21.42 | 3.87 | 11 / 35 | same |
| Nanbeige | both | code | 55 | 24 | 23.41 | 3.44 | 17 / 51 | same |
| MiniCPM5 15B | base | prose | 37 | 24 | 37.85 | 16.81 | 19 / 37 | `a75f36d38bc32cad01371af253b62233ec71fccd1c36bd3af9c78995f00eb81f` |
| MiniCPM5 15B | base | code | 51 | 24 | 53.74 | 31.76 | 19 / 24 | `f5879f3d3e840d1d8b9b275fe02bdec39412d5f74913c1c8098f74f85dd75912` |
| MiniCPM5 15B | both | prose | 37 | 24 | 14.25 | 5.75 | 15 / 27 | same |
| MiniCPM5 15B | both | code | 51 | 24 | 29.41 | 21.12 | 17 / 22 | same |
| Qwen4 | base | prose | 40 | 24 | 11.59 | 6.72 | 1 / 2 | `b2576cbb8c77faffa6ddb4ddb25969d2dedda072b691c1c05d574727b16d1942` |
| Qwen4 | base | code | 52 | 24 | 8.94 | 3.32 | 7 / 17 | `741c0908ca3495fa23d7562b4935b4429d0afac8c4d8ae8198a3f7213c803ee6` |
| Qwen4 | both | prose | 40 | 24 | 12.74 | 6.58 | 1 / 2 | same |
| Qwen4 | both | code | 52 | 24 | 8.28 | 2.29 | 3 / 6 | same |

| Model | Build | Rows × vocab | Prose SHA-256 | Code SHA-256 |
|---|---|---|---|---|
| Nanbeige | base | 24 × 166144 | `af17934bdda1ff2a761a3461b775254f03ce793181513d90ee18f06417b93720` | `1ae1f20ac702b1cb20f4361ce10e9901237c00358b9b5599710e68b80f920be5` |
| Nanbeige | both | 24 × 166144 | `af17934bdda1ff2a761a3461b775254f03ce793181513d90ee18f06417b93720` | `1ae1f20ac702b1cb20f4361ce10e9901237c00358b9b5599710e68b80f920be5` |
| MiniCPM5 15B | base | 24 × 130560 | `7f5e9ed7afbe79ecbc160fec549a547a6510b5cef7577d935e47147d7d0bd232` | `f3cf982ac5c995cabfee4b8d159f1662ebc85c814ef106bb14cd7c580302ee30` |
| MiniCPM5 15B | both | 24 × 130560 | `7f5e9ed7afbe79ecbc160fec549a547a6510b5cef7577d935e47147d7d0bd232` | `f3cf982ac5c995cabfee4b8d159f1662ebc85c814ef106bb14cd7c580302ee30` |
| Qwen4 | base | 24 × 248320 | `ea252831dd3eb74d03016a31fc909658ed2cb62ce5ef489e0caddee6ffa1d299` | `71d60469c2adddc7471551330a572526744a99aa41345b168a9a3ecb36702a9f` |
| Qwen4 | both | 24 × 248320 | `ea252831dd3eb74d03016a31fc909658ed2cb62ce5ef489e0caddee6ffa1d299` | `71d60469c2adddc7471551330a572526744a99aa41345b168a9a3ecb36702a9f` |

| Model | Build | VmHWM KiB | Scope peak swap bytes | Idle ticks | CMA before / after KiB | Exit |
|---|---|---:|---:|---:|---:|---:|
| Nanbeige | base | 5617272 | 0 | 0 | 1922432 / 1932672 | 0 |
| Nanbeige | both | 5651268 | 0 | 0 | 1932672 / 1936768 | 0 |
| MiniCPM5 15B | base | 10754232 | 0 | 0 | 1936768 / 1939896 | 0 |
| MiniCPM5 15B | both | 10761868 | 0 | 0 | 1939896 / 1886920 | 0 |
| Qwen4 | base | 15232016 | 0 | 0 | 1886920 / 1932672 | 0 |
| Qwen4 | both | 14919204 | 0 | 0 | 1932672 / 1910144 | 0 |

The initial audit recorded cumulative NPU GEMM and device time across warm-up and both prompts.

| Target | Calls in each process | Baseline DSP µs | Both DSP µs | Baseline HMX cycles | Both HMX cycles |
|---|---:|---:|---:|---:|---:|
| Nanbeige | 262 | 599973 | 600031 | 8893292 | 8876815 |
| MiniCPM5 15B | 114 | 78435 | 78535 | 1368286 | 1375090 |
| Qwen4 | 516 | 193539 | 193663 | 31959757 | 31658701 |

The device-prefill counters record no NPU verify calls on Nanbeige or MiniCPM5. Qwen4 reported zero device MoE calls in this audit. The measured prefill workload does not establish an advantage for accelerator overlap in decode.

### Earlier diagnostic runs

The initial default batch coordinator bypassed serial full-row hashing for Nanbeige and MiniCPM5. Their entries here are ID controls only. These builds preceded singleton controller integration, so those two models did not exercise the EV switch in this pass. Compilation was concurrent.

| Target | Build | Prompt | In | Out | Prefill tok/s | Decode tok/s | Accepted / drafted | ID SHA-256 |
|---|---|---|---:|---:|---:|---:|---:|---|
| Nanbeige | base | prose | 38 | 24 | 18.53 | 4.62 | 27 / 71 | `b1423453776cf0be8e50033af6d6b55d706df91b6d684d25fe0baf00660a4d91` |
| Nanbeige | base | code | 55 | 24 | 22.52 | 3.14 | 21 / 69 | `b3b9ad38c837f8da68ca29078f0b9bfc0192e2ac1d763ccf7fde4a2f4bdcb1ad` |
| Nanbeige | both | prose | 38 | 24 | 27.15 | 9.51 | 27 / 66 | same |
| Nanbeige | both | code | 55 | 24 | 45.15 | 5.24 | 22 / 102 | same |
| MiniCPM5 15B | base | prose | 37 | 24 | 19.27 | 5.28 | 18 / 27 | `a75f36d38bc32cad01371af253b62233ec71fccd1c36bd3af9c78995f00eb81f` |
| MiniCPM5 15B | base | code | 51 | 24 | 42.28 | 14.94 | 22 / 24 | `f5879f3d3e840d1d8b9b275fe02bdec39412d5f74913c1c8098f74f85dd75912` |
| MiniCPM5 15B | both | prose | 37 | 24 | 38.57 | 15.91 | 17 / 25 | same |
| MiniCPM5 15B | both | code | 51 | 24 | 34.06 | 19.95 | 22 / 27 | same |
| Qwen4 | base | prose | 40 | 24 | 6.83 | 3.61 | 1 / 5 | `b2576cbb8c77faffa6ddb4ddb25969d2dedda072b691c1c05d574727b16d1942` |
| Qwen4 | base | code | 52 | 24 | 5.84 | 3.03 | 7 / 14 | `741c0908ca3495fa23d7562b4935b4429d0afac8c4d8ae8198a3f7213c803ee6` |
| Qwen4 | both | prose | 40 | 24 | 7.99 | 3.98 | 1 / 2 | same |
| Qwen4 | both | code | 52 | 24 | 7.09 | 3.95 | 4 / 5 | same |

| Model | Build | Rows × vocab | Prose SHA-256 | Code SHA-256 |
|---|---|---|---|---|
| Qwen4 | base | 24 × 248320 | `ea252831dd3eb74d03016a31fc909658ed2cb62ce5ef489e0caddee6ffa1d299` | `71d60469c2adddc7471551330a572526744a99aa41345b168a9a3ecb36702a9f` |
| Qwen4 | both | 24 × 248320 | `ea252831dd3eb74d03016a31fc909658ed2cb62ce5ef489e0caddee6ffa1d299` | `71d60469c2adddc7471551330a572526744a99aa41345b168a9a3ecb36702a9f` |

| Model | Build | VmHWM KiB | Scope peak swap bytes | Idle ticks | CMA before / after KiB | Exit |
|---|---|---:|---:|---:|---:|---:|
| Nanbeige | base | 5603584 | 0 | 0 | 1910112 / 1922400 | 0 |
| Nanbeige | both | 5603772 | 0 | 0 | 1922400 / 1922400 | 0 |
| MiniCPM5 15B | base | 10770440 | 0 | 0 | 1922400 / 1922432 | 0 |
| MiniCPM5 15B | both | 10728608 | 0 | 0 | 1922432 / 1922432 | 0 |
| Qwen4 | base | 15193108 | 0 | 0 | 1922432 / 1922432 | 0 |
| Qwen4 | both | 14866668 | 0 | 0 | 1922432 / 1920384 | 0 |

An initial baseline smoke test used default prewarming and batch configuration, shorter prompts, concurrent compilation and no settling delay before idle sampling. The prose prompt ended after “three detailed paragraphs.” and the code prompt began at “def fibonacci”. Qwen4 recorded background activity in this sample.

| Target | Build | Prompt | In | Out | Prefill tok/s | Decode tok/s | Accepted / drafted | ID SHA-256 |
|---|---|---|---:|---:|---:|---:|---:|---|
| Nanbeige | base | prose | 16 | 64 | 29.60 | 7.84 | 49 / 65 | `b6d124e9b3d1cedd5f5d2c5e6d82a54cc0c5731b25c292900f090d334a5beb57` |
| Nanbeige | base | code | 23 | 64 | 20.26 | 6.21 | 54 / 110 | `0b41f2f5d2c8d81a00aca3217f255dad4dee1b6f2712733f0b2999935f6440b9` |
| MiniCPM5 15B | base | prose | 15 | 64 | 26.51 | 7.96 | 34 / 58 | `25dc6616031397ff44f57b8935525e82ab7d568eefe1e97d7e6348eb32912479` |
| MiniCPM5 15B | base | code | 20 | 64 | 34.58 | 10.93 | 40 / 48 | `5a44b9f8ecb30985fa8a315ba2ce16529a48d94f962d2dfaf8f66b3e60ced110` |
| Qwen4 | base | prose | 17 | 64 | 6.03 | 2.97 | 29 / 93 | `a16549a9bfefc0a9a773b690dcea7ca513d336516e057698703519d1d7e6d9e0` |
| Qwen4 | base | code | 20 | 64 | 6.93 | 3.88 | 8 / 15 | `5e04eac7763c2f1c4a6029080e8e47fe5e26162e0d018ff8e228bf1710f25ab8` |

| Model | Build | VmHWM KiB | Scope peak swap bytes | Idle ticks | CMA before / after KiB | Exit |
|---|---|---:|---:|---:|---:|---:|
| Nanbeige | base | 5474692 | 0 | 0 | 1216292 / 1394424 | 0 |
| MiniCPM5 15B | base | 10672436 | 0 | 0 | 1394424 / 1906036 | 0 |
| Qwen4 | base | 17650900 | 0 | 328 | 1906036 / 1885536 | 0 |

## Validation

The audit fixes are in `841b60f`. The experimental code is in `d74f5bf`. The corrected release binary preceded the startup validator registration for the two switches and a test-only change to restore CPU affinity before sizing the next team. Startup diagnostics warned about unknown switches during profiling even though the runtime paths read them. The corrected timing pass ran the candidate first for each model. The first timing pass ran the control first.

* `cargo test --locked --workspace -j4 --no-fail-fast` passed with 1,656 passed and 109 ignored. On an earlier run under concurrent compilation the supervisor's `drop_sends_sigterm_grace_before_sigkill` failed. The same binary, a separate supervisor test run and the complete workspace rerun all passed without changing the supervisor.
* `cargo test --locked -p server --features flash v0511_gap12_adaptive_relax_and_2bit_token_lock_tiers` exercised the Rust walker. The workspace run exercised the C++ Two-Wave self-test with one and eight workers, the delayed scheduler worker, image admission and cancellation, and the expert slot comparisons.
* `cargo fmt --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --locked -p gguf --test env_documented` and `python3 -I tools/ci/scan_tree.py` passed.
* `OXE_VERIFY_PANELS=1 python3 tools/tsunami4/wave3.py` checked the GDN kernels. The FastRPC ownership test used mock dispatch, unmap and close failures. Run it from `npu/oxn/host` with `cc -I/usr/include/fastrpc -I../common test_mapping.c -ldl -pthread -o /tmp/oxe-test-mapping && /tmp/oxe-test-mapping`. The host retains unresolved allocations through session close. If detach and close both fail, it keeps the affected ownership records until process exit.

After restoring the installed service, the unloaded supervisor returned HTTP 200 on port 8090 at `/health`. It used zero CPU ticks over five seconds (0.000% at this resolution), 23,180 KiB VmHWM and 0 KiB VmSwap. The experimental builds ran separately.
