# V011-SILICON-SNAPDRAGON-1

Snapdragon X Elite, 32 GiB, Linux AArch64, Hexagon v73. The shared L2 CPU lists read 0–3, 4–7 and 8–11. The reference is `f7bc2fe7`, including TITAN-1, XPLUS-7C and TRINITY-1.

## Device gates

All physical trials run as attended user services. The supervisor checks the cgroup's 27,917,287,424-byte ceiling and zero swap limit before launching the child. It reads peak swap before service exit. The server receives SIGTERM and the supervisor waits for exit. Automatic SIGKILL is disabled. The CMA measurement is the reserved pool's `available_pages` before launch and two seconds after shutdown. System swap was already in use outside these services.

| Device service | Result | Peak bytes | Swap bytes | CMA pages before / after |
|---|---|---:|---:|---:|
| Queue and Y-column capability | 2 passed | 10,907,648 | 0 | 506640 / 506640 |
| Synthetic four-token OXVD02 | 64 timed iterations after 16 reference steps | 22,179,840 | 0 | 506640 / 506640 |
| Experimental reduction and residency | 4 passed | 25,624,576 | 0 | 506640 / 506640 |

The open LLVM build checked 248 T0 symbols for the reference and 249 for the experimental skeleton. Neither contained HVX instructions on T0. Both used the default 2×2 MoE tile.

## Drafting and reduction

The four-HVX `vd2_probe` measured 1,905 µs median and 1,912 µs p95 per four-token step. Every repeated input returned the same IDs as its reference. The synthetic weights produced a constant token. This checks execution and repeatability only. The residency test preserved the payload checksum and advanced the KV position across a small GDP operation.

The local MiniCPM5 DSpark GGUF declares five DFlash blocks at width 2,048. Its input projection is 10,240 × 2,048 and its Markov tensors are 256 × 130,560. OXVD02 specifies two blocks at width 512, FFN width 1,024 and a 12,800-entry shortlist. A conversion would require a different trained model. No local trained OXVD02 or Klein checkpoint was found.

MiniCPM5 selects 16 of 160 experts. Qwen4 selects 8 of 256. Both have 2,048 output columns. In a temporary build of the reduction from `7f16dfb5`, the reserved 64 bytes in each 128-byte descriptor held a second group of eight offsets and weights. Zero weights skipped the second group for the eight-route case. Each 128-token call reused one synthetic 32-row HMX tile with odd and even rows and a subnormal fixture. The 16-route fixture repeated the first group twice. Every output bit matched a sequential FP32 reference across all 262,144 columns per call.

| Active routes | A1 (8) | B1 (16) | B2 (16) | A2 (8) |
|---|---:|---:|---:|---:|
| Synchronous call, µs | 139583 | 287891 | 287897 | 139652 |

This compares work counts on the experimental scalar implementation. It does not measure an end-to-end speedup. One 16-route reduction alone took 2.25 ms/token per layer. It still reads DDR Y, issues one DMA per active route and serializes each multiply. Live MiniCPM5 can mix CPU rows, column-major Y and multiple waves. Qwen4 can interleave CPU and HMX rows in router order. Reducing just the HMX subset would regroup FP32 operations. The scalar command was rejected before deployment.

## Width and fallback checks

Qwen4's overlap split previously changed from 86% to 80% above eight workers. Without overlap it changed from 72% to 60%. This moves experts between arithmetic implementations. The candidate keeps the eight-worker split across widths. The planner test checks the exact expert indices for staged and mixed-residency plans at 4, 6, 8, 9, 10, 11 and 12 workers.

MiniCPM5 now reports `moe_cpu_retries` in the prefill statistics. A wave that reaches the CPU retry branch increments it once, including non-finite unpack results after a successful RPC. The rollback test injects an infinity in the last row and checks one retry and intact prior sums. Intentional CPU tails do not increment the counter.

## Physical sweep protocol

Offline locked release builds with `flash-npu-device`, required device prefill, 8,192 context, 2,048 microbatch, mask 1021, native experts, echo off and idle reprefill off. Both teams requested the first N entries of `[4,8,1,5,9,2,6,10,3,7,11,0]`. Each arm starts a new process. Widths run in order 12, 8, 9, 10, 11, 11, 10, 9, 8, 12. Selecting any two widths gives A1, B1, B2, A2. The suffixes a and b indicate first and second visits. A comparison with 12 workers changes both width and CPU 0 participation.

Within a process run strict, fast, then turbo. Each mode runs the following requests at temperature zero, repeat penalty one, EOS ignored, 16 generated tokens. Only the edit pair enables prompt caching. The strict audit compares the SHA-256 digest of committed logit rows. IDs and digests are separate checks. The tables show prompt / decode tok/s, including the first generated token in the server's decode accounting. These short instrumented requests cannot establish sustained generation rates. Service peak GiB measures the cgroup charge, which can exclude already cached files.

- Prose starts with “The first time I saw the northern lights, the sky”.
- Code starts with `fn fibonacci(n: usize) -> u64 {\n    match n {`.
- Cold edit prepends “Rewrite this function with clearer names.” and a newline to characters 2000–3099 of `crates/server/src/workspace_sam.rs`.
- Warm edit appends `\nUse iterators. Here is the revised code:\nfn compute(` to that prompt.
- 4K uses the first 4,096 tokenizer IDs from the first 24,000 characters of the same source.

## MiniCPM5-15B-A2.5B Q4_K_M with DSpark

DSpark depth seven with SAM and workspace SAM disabled. The dense percentage override was 75 for all candidate widths. Each strict prose, code and 4K request has a preceding plain control with the same prompt and cache disabled. All 30 paired controls matched on 16/16 IDs and the full logit digest. Both edit prompts matched the first arm across widths. Every warm request reused 330 tokens and evaluated 14 new tokens. All ten arms used three PD sessions, zero CPU wave retries, no first error and complete zero-copy expert counts. M12b reported no draft tokens on turbo code and both turbo edits. Those cells cannot establish DSpark speed.

An initial cache build exhausted the temporary volume quota before inference. Its failed service recorded 10,189,168,640 peak bytes, zero swap and 506640 / 506640 pages. The cache was rebuilt inside the checkout. A reference pilot with SAM enabled and a one-token warm completion used one PD, 12.13 GiB peak, 0 B swap and 506640 / 506640 pages. Exclude that pilot. A separate 12-core reference with the final prompts and the wider dense default of 65 measured strict 4K at 776.8 / 52.79, 3.47 GiB peak, 0 B swap, 506640 / 506640 pages and digest prefix `8c2898f449b9`. It is a single reference, outside the width ABBA.

### MiniCPM5 `:strict`

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| M12a | 163.9 / 57.83 | 208.7 / 90.41 | 370.6 / 62.59 | 73.9 / 82.14 | 782.0 / 52.83 |
| M8a | 156.6 / 63.63 | 189.6 / 84.63 | 410.2 / 62.67 | 78.0 / 74.85 | 851.9 / 53.87 |
| M9a | 164.0 / 64.19 | 198.9 / 85.93 | 401.4 / 64.37 | 80.8 / 76.94 | 718.2 / 50.00 |
| M10a | 143.2 / 51.87 | 210.3 / 62.76 | 338.2 / 43.37 | 36.0 / 34.49 | 748.3 / 40.90 |
| M11a | 177.0 / 66.37 | 197.3 / 61.10 | 287.0 / 55.89 | 76.0 / 68.01 | 801.4 / 57.84 |
| M11b | 166.0 / 59.39 | 191.0 / 94.17 | 373.3 / 65.60 | 83.1 / 75.54 | 817.4 / 52.06 |
| M10b | 171.2 / 63.46 | 211.1 / 88.96 | 412.1 / 64.66 | 75.0 / 77.62 | 818.6 / 56.34 |
| M9b | 163.2 / 63.83 | 201.4 / 98.59 | 390.8 / 60.70 | 77.0 / 72.65 | 725.7 / 19.98 |
| M8b | 157.6 / 63.78 | 188.8 / 89.09 | 402.7 / 64.13 | 78.4 / 76.08 | 828.8 / 52.31 |
| M12b | 47.8 / 27.18 | 27.9 / 61.84 | 335.8 / 59.46 | 74.3 / 59.90 | 787.6 / 52.99 |

### MiniCPM5 `:fast`

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| M12a | 61.2 / 62.36 | 87.1 / 102.75 | 407.8 / 69.64 | 64.4 / 78.84 | 748.5 / 23.08 |
| M8a | 35.0 / 65.32 | 91.5 / 91.83 | 420.6 / 73.07 | 53.7 / 87.29 | 844.8 / 56.87 |
| M9a | 69.8 / 65.84 | 93.8 / 92.72 | 438.9 / 65.83 | 77.3 / 96.50 | 819.5 / 58.37 |
| M10a | 62.9 / 64.06 | 96.4 / 96.20 | 472.0 / 73.85 | 80.8 / 90.74 | 822.2 / 53.81 |
| M11a | 39.6 / 67.54 | 70.1 / 96.54 | 460.6 / 73.63 | 80.2 / 91.75 | 823.6 / 57.54 |
| M11b | 62.0 / 68.67 | 98.6 / 95.49 | 414.2 / 68.80 | 56.6 / 76.40 | 740.7 / 49.52 |
| M10b | 49.7 / 62.94 | 95.7 / 110.31 | 444.4 / 72.37 | 80.6 / 75.45 | 823.7 / 60.23 |
| M9b | 50.0 / 60.89 | 93.4 / 104.95 | 473.3 / 73.75 | 77.4 / 96.96 | 816.8 / 58.51 |
| M8b | 68.8 / 64.31 | 93.2 / 105.69 | 449.6 / 70.96 | 76.9 / 89.47 | 820.6 / 56.84 |
| M12b | 53.0 / 65.02 | 85.6 / 105.68 | 430.8 / 72.93 | 68.5 / 89.52 | 785.3 / 62.60 |

### MiniCPM5 `:turbo`

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| M12a | 34.6 / 19.58 | 28.1 / 78.93 | 370.2 / 26.18 | 18.6 / 21.35 | 737.8 / 34.04 |
| M8a | 48.3 / 69.15 | 63.3 / 98.64 | 409.8 / 31.60 | 34.3 / 66.66 | 813.2 / 73.23 |
| M9a | 71.4 / 76.61 | 94.0 / 104.61 | 464.8 / 83.11 | 79.3 / 74.92 | 821.6 / 75.00 |
| M10a | 71.0 / 76.84 | 97.8 / 106.20 | 477.3 / 81.69 | 78.7 / 76.29 | 821.5 / 77.03 |
| M11a | 63.8 / 71.65 | 88.9 / 106.88 | 463.9 / 88.23 | 80.7 / 75.44 | 814.7 / 103.40 |
| M11b | 71.1 / 73.52 | 84.5 / 100.01 | 403.6 / 18.52 | 35.3 / 51.57 | 774.5 / 103.79 |
| M10b | 70.9 / 76.84 | 97.4 / 106.01 | 464.4 / 82.47 | 71.6 / 74.72 | 787.4 / 39.52 |
| M9b | 69.1 / 76.99 | 94.9 / 106.09 | 467.0 / 84.78 | 78.5 / 75.15 | 817.4 / 75.42 |
| M8b | 67.3 / 69.39 | 91.9 / 104.05 | 459.8 / 78.70 | 77.1 / 74.00 | 857.4 / 74.65 |
| M12b | 63.2 / 31.09 | 88.7 / 55.91 | 442.5 / 57.94 | 70.0 / 53.29 | 786.2 / 102.29 |

| Arm | Peak GiB | CMA pages in/out | Swap B | Strict IDs vs first arm | Audit vs first arm | Strict 4K SHA prefix |
|---|---:|---:|---:|---:|---:|---|
| M12a | 5.91 | 506640 / 506640 | 0 | 5/5 | 8/8 | `8c2898f449b9` |
| M8a | 3.36 | 506640 / 506640 | 0 | 5/5 | 6/8 | `bab3017571a4` |
| M9a | 3.42 | 506640 / 506640 | 0 | 5/5 | 8/8 | `8c2898f449b9` |
| M10a | 3.49 | 506640 / 506640 | 0 | 5/5 | 8/8 | `8c2898f449b9` |
| M11a | 3.49 | 506640 / 506640 | 0 | 5/5 | 8/8 | `8c2898f449b9` |
| M11b | 3.52 | 506640 / 506640 | 0 | 5/5 | 8/8 | `8c2898f449b9` |
| M10b | 3.47 | 506640 / 506640 | 0 | 5/5 | 8/8 | `8c2898f449b9` |
| M9b | 3.46 | 506640 / 506640 | 0 | 5/5 | 8/8 | `8c2898f449b9` |
| M8b | 3.36 | 506640 / 506640 | 0 | 5/5 | 6/8 | `bab3017571a4` |
| M12b | 3.53 | 506640 / 506640 | 0 | 5/5 | 8/8 | `8c2898f449b9` |

### Stage timings

DSpark columns through Total are per-step medians in µs across all profiled requests in the arm. Total is the median of the sums. Unpack, CPU tail and MoE host wait are sums in ms from the retained large prefill trace. These intervals can overlap. Host wait measures FIFO completion latency at the caller and does not isolate spin-barrier time. The reference medians for attention, FFN, LM head and total were 1,227, 2,978, 542 and 5,390 µs. No assembly speedup is inferred from these profiles.

| Arm | Draft steps | Inject | Embed | Attn | FFN | LM + top 64 | Markov | Total | Unpack | Tail | Host wait |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M12a | 103 | 515 | 5 | 1364 | 2973 | 561 | 25 | 5554 | 807.8 | 480.1 | 243.3 |
| M8a | 99 | 334 | 5 | 1419 | 2882 | 609 | 23 | 5265 | 729.4 | 521.3 | 502.7 |
| M9a | 101 | 334 | 5 | 1337 | 2954 | 563 | 23 | 5185 | 687.5 | 449.1 | 584.6 |
| M10a | 102 | 345 | 5 | 1246 | 2968 | 539 | 24 | 5056 | 653.2 | 419.4 | 579.8 |
| M11a | 102 | 346 | 5 | 1197 | 2522 | 535 | 23 | 4658 | 675.5 | 400.4 | 548.1 |
| M11b | 101 | 392 | 5 | 1227 | 2637 | 558 | 24 | 5203 | 758.5 | 452.4 | 410.3 |
| M10b | 101 | 357 | 5 | 1234 | 2917 | 544 | 23 | 5054 | 714.7 | 453.1 | 488.8 |
| M9b | 100 | 337 | 5 | 1322 | 2996 | 546 | 23 | 5186 | 679.1 | 448.9 | 585.7 |
| M8b | 101 | 335 | 5 | 1431 | 2888 | 608 | 23 | 5281 | 677.2 | 489.9 | 588.5 |
| M12b | 118 | 510 | 5 | 1190 | 2951 | 543 | 26 | 5382 | 747.6 | 467.8 | 333.3 |

### Isolating the 4K logit divergence

With eight workers held fixed, A keeps the automatic 500 per mille hybrid attention split. B sets `OXE_NPU_ATTN_HYBRID_GPU_PERMILLE=600`, the wider team's value. The trace reports 1,184 versus 1,376 GPU rows in the second microbatch. The first microbatch stays at 2,048. Only the 4K prompt runs here.

| Arm | Split | Strict | Fast | Turbo | Strict SHA prefix | Peak GiB | Swap B | CMA pages in/out |
|---|---:|---:|---:|---:|---|---:|---:|---:|
| M8c A1 | 500 | 850.5 / 53.37 | 856.8 / 56.81 | 820.4 / 72.45 | `bab3017571a4` | 3.39 | 0 | 506640 / 506640 |
| M8d B1 | 600 | 809.5 / 33.12 | 723.3 / 62.96 | 792.0 / 72.91 | `8c2898f449b9` | 3.41 | 0 | 506640 / 506640 |
| M8e B2 | 600 | 803.3 / 53.18 | 799.4 / 57.03 | 800.3 / 74.62 | `8c2898f449b9` | 3.41 | 0 | 506640 / 506640 |
| M8f A2 | 500 | 853.6 / 52.99 | 814.9 / 27.25 | 756.0 / 33.74 | `bab3017571a4` | 3.39 | 0 | 506640 / 506640 |

Both B digests match the 12-core control. All four paired plain/DSpark digests match within each service and all four report zero wave retries. The 600 split costs roughly 5.4% strict prompt throughput versus 500 on this test. Keep the existing default. In the width sweep, 11 cores averaged 809.43 versus 784.81 strict prompt tok/s at 12 cores, but the gain did not hold for every workload. No new width qualifies.

The earlier TRINITY-2 mask trial changed both dynamic scheduling and bank submission. Submitting the first bank early can prevent coalescing the second bank. The earlier W4A8 trial also allowed cold packing without duplicate slots. Those are plausible sources of overhead. This native sweep leaves both experiments disabled and cannot attribute the earlier regressions to a single cause.

## Qwen4-35B-A3B UD-Q4_K_S

The width build used fixed 86/72 targets and plain decoding. The final build exposes those targets via `OXE_NPU_MOE_PCT=stable`. The ordinary defaults are unchanged. The 15,360 MiB expert limit admitted 212 of 256 experts per layer. Wait for prewarm before starting each arm. The model streams remaining experts locally. Warm edits reused 336 tokens. The ten full width arms each recorded 1,115 device MoE calls and 48,708 expert executions. All 50 strict comparisons matched the fixed-policy control in both IDs and digest. This is a cross-width result for that policy only.

The four-core checks ran between Q11a and Q11b. Q4a and Q4b used [4,8,1,5] and only the strict 4K prompt. Both returned the same 16 IDs and digest as Q12a, with 279 calls and 11,186 experts each.

| Arm | Prompt / decode | Peak GiB | Swap B | CMA pages in/out | Strict SHA prefix |
|---|---:|---:|---:|---:|---|
| Q4a | 250.43 / 10.15 | 21.04 | 0 | 506640 / 506640 | `953a7cde9f8a` |
| Q4b | 264.38 / 18.17 | 19.58 | 0 | 506640 / 506640 | `953a7cde9f8a` |

### Qwen4 `:strict`

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| Q12a | 12.9 / 17.56 | 15.8 / 11.17 | 77.8 / 23.47 | 45.6 / 25.32 | 254.4 / 10.90 |
| Q8a | 8.3 / 13.50 | 14.4 / 16.60 | 84.7 / 25.69 | 82.4 / 25.68 | 362.6 / 21.67 |
| Q9a | 9.1 / 17.27 | 33.4 / 17.88 | 81.4 / 24.56 | 81.0 / 25.22 | 363.0 / 21.36 |
| Q10a | 12.8 / 17.44 | 28.4 / 17.88 | 69.8 / 24.71 | 54.6 / 25.08 | 346.1 / 19.03 |
| Q11a | 11.0 / 16.27 | 22.6 / 13.80 | 51.6 / 25.32 | 64.2 / 25.70 | 263.7 / 15.12 |
| Q11b | 10.1 / 12.85 | 20.9 / 16.98 | 47.1 / 19.07 | 67.4 / 26.11 | 245.0 / 19.92 |
| Q10b | 9.0 / 15.64 | 32.6 / 13.85 | 76.5 / 20.18 | 82.3 / 25.69 | 348.8 / 21.29 |
| Q9b | 10.9 / 17.06 | 34.2 / 17.95 | 77.7 / 25.04 | 46.4 / 25.45 | 366.7 / 21.11 |
| Q8b | 9.4 / 14.58 | 37.9 / 18.25 | 77.5 / 25.56 | 84.3 / 26.76 | 368.2 / 13.14 |
| Q12b | 8.5 / 16.82 | 20.9 / 17.10 | 87.0 / 24.16 | 52.6 / 24.68 | 276.9 / 18.27 |

### Qwen4 `:fast`

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| Q12a | 18.5 / 10.45 | 32.4 / 21.14 | 116.5 / 23.22 | 56.4 / 26.66 | 300.6 / 22.79 |
| Q8a | 36.5 / 26.09 | 60.7 / 23.92 | 147.5 / 28.55 | 90.8 / 29.02 | 364.2 / 25.26 |
| Q9a | 39.1 / 25.49 | 56.5 / 22.69 | 138.7 / 27.54 | 84.2 / 27.48 | 347.5 / 19.24 |
| Q10a | 32.0 / 24.91 | 80.8 / 17.93 | 146.6 / 26.26 | 71.7 / 28.02 | 319.1 / 24.73 |
| Q11a | 26.6 / 24.82 | 52.5 / 21.66 | 103.0 / 25.13 | 63.1 / 28.93 | 252.2 / 24.64 |
| Q11b | 24.0 / 19.39 | 47.1 / 23.39 | 106.5 / 27.07 | 32.5 / 27.14 | 305.6 / 20.38 |
| Q10b | 32.7 / 23.00 | 43.9 / 23.04 | 140.9 / 26.89 | 77.1 / 28.73 | 330.3 / 22.03 |
| Q9b | 38.2 / 24.71 | 70.7 / 23.87 | 143.6 / 26.05 | 84.9 / 28.43 | 330.2 / 24.82 |
| Q8b | 33.7 / 24.09 | 59.6 / 24.99 | 154.0 / 26.90 | 43.0 / 17.02 | 358.9 / 25.91 |
| Q12b | 18.8 / 24.34 | 36.7 / 23.34 | 127.2 / 16.91 | 58.3 / 27.56 | 260.0 / 23.06 |

### Qwen4 `:turbo`

| Arm | Prose | Code | Cold edit | Warm edit | 4K |
|---|---:|---:|---:|---:|---:|
| Q12a | 20.4 / 23.12 | 40.7 / 18.40 | 120.7 / 28.20 | 72.5 / 28.23 | 264.9 / 16.44 |
| Q8a | 35.1 / 24.47 | 67.9 / 28.13 | 159.7 / 30.44 | 81.2 / 30.50 | 335.5 / 28.71 |
| Q9a | 27.6 / 27.55 | 71.1 / 27.78 | 156.2 / 27.45 | 62.9 / 28.90 | 361.0 / 25.23 |
| Q10a | 38.7 / 26.07 | 61.0 / 26.07 | 134.5 / 27.51 | 87.8 / 29.49 | 283.3 / 27.44 |
| Q11a | 24.4 / 19.33 | 63.7 / 26.23 | 112.7 / 28.67 | 59.5 / 26.39 | 235.9 / 25.50 |
| Q11b | 25.6 / 26.82 | 52.0 / 26.69 | 119.6 / 20.52 | 75.8 / 30.97 | 273.0 / 24.93 |
| Q10b | 31.3 / 24.56 | 51.3 / 26.31 | 103.7 / 27.21 | 82.9 / 29.59 | 328.3 / 8.24 |
| Q9b | 35.1 / 27.83 | 69.3 / 26.90 | 137.4 / 28.74 | 94.2 / 30.50 | 292.6 / 28.55 |
| Q8b | 33.1 / 14.76 | 63.5 / 22.09 | 93.4 / 24.41 | 56.0 / 26.52 | 360.6 / 27.22 |
| Q12b | 21.6 / 26.30 | 42.5 / 18.31 | 124.9 / 27.39 | 58.3 / 26.75 | 304.4 / 21.85 |

| Arm | Peak GiB | CMA pages in/out | Swap B | Strict IDs vs first arm | Audit vs first arm | Strict 4K SHA prefix |
|---|---:|---:|---:|---:|---:|---|
| Q12a | 20.82 | 506640 / 506640 | 0 | 5/5 | 5/5 | `953a7cde9f8a` |
| Q8a | 20.48 | 506640 / 506640 | 0 | 5/5 | 5/5 | `953a7cde9f8a` |
| Q9a | 20.20 | 506640 / 506640 | 0 | 5/5 | 5/5 | `953a7cde9f8a` |
| Q10a | 20.50 | 506640 / 506640 | 0 | 5/5 | 5/5 | `953a7cde9f8a` |
| Q11a | 20.86 | 506640 / 506640 | 0 | 5/5 | 5/5 | `953a7cde9f8a` |
| Q11b | 19.84 | 506640 / 506640 | 0 | 5/5 | 5/5 | `953a7cde9f8a` |
| Q10b | 20.69 | 506640 / 506640 | 0 | 5/5 | 5/5 | `953a7cde9f8a` |
| Q9b | 20.18 | 506640 / 506640 | 0 | 5/5 | 5/5 | `953a7cde9f8a` |
| Q8b | 20.16 | 506640 / 506640 | 0 | 5/5 | 5/5 | `953a7cde9f8a` |
| Q12b | 20.37 | 506640 / 506640 | 0 | 5/5 | 5/5 | `953a7cde9f8a` |

### Reference versus fixed policy at 12 workers

A uses the reference release build of the main branch. B uses the fixed-policy width build. The other widths run between B1 and B2. This table shows 4K only.

| Arm | Strict | Fast | Turbo | Peak GiB | Swap B | CMA pages in/out | Strict SHA prefix |
|---|---:|---:|---:|---:|---:|---:|---|
| Q12o A1 | 292.47 / 11.71 | 250.40 / 10.31 | 283.44 / 23.47 | 19.74 | 0 | 506640 / 506640 | `bda0fa3bb99a` |
| Q12a B1 | 254.36 / 10.90 | 300.56 / 22.79 | 264.86 / 16.44 | 20.82 | 0 | 506640 / 506640 | `953a7cde9f8a` |
| Q12b B2 | 276.92 / 18.27 | 260.00 / 23.06 | 304.43 / 21.85 | 20.37 | 0 | 506640 / 506640 | `953a7cde9f8a` |
| Q12p A2 | 255.13 / 19.45 | 311.10 / 15.74 | 272.34 / 23.36 | 20.92 | 0 | 506640 / 506640 | `bda0fa3bb99a` |

Both reference passes recorded 945 MoE calls and 37,794 experts. The fixed policy matched the reference on 16/16 IDs for prose, code and cold edit, 8/16 on warm edit and 4/16 on 4K. Cold edit logits differed too. Reject this as a transparent default change. Switching policies selects a different target arithmetic schedule. The final build keys Qwen4 state and arithmetic identities on the resolved split and keeps the existing defaults. MiniCPM5 NPU state keys include both team widths and microbatch size.

Within the fixed policy, eight quiet cores averaged 365.42, 361.54 and 348.07 prompt tok/s on strict, fast and turbo 4K. The 12-core means were 265.64, 280.28 and 284.65. The gains of 37.6%, 29.0% and 22.3% are specific to this profile. Strict prose decode lost 18.3% and fast warm-edit decode lost 15.1%. Keep the current pool defaults.

A separate profiled 12-core reference recorded strict 4K at 299.46 / 18.23 with the reference digest, 20.59 GiB peak, zero swap and 506640 / 506640 pages. Its largest reported prompt intervals included HMX MoE collection (1,808.7 ms), MoE tail (1,133.4 ms), GDN (1,067.9 ms), attention (1,016.4 ms) and MoE preparation (898.6 ms). The profiler changes graph caching. These observations do not isolate a slow SMMLA or SDOT instruction sequence. Native device calls and the retry counter cannot prove every individual assembly dispatch.

## Final binary verification

The final build exposes the fixed policy as an explicit choice. Q12g and Q12h leave it unset. Q4c, Q12c, Q12d and Q4d set it to `stable` and form an independent strict 4K ABBA. The four-worker placement here is [1,2,5,9], matching the earlier trial. M12g rechecks the MiniCPM5 candidate settings with plain then DSpark. Each row compares all 16 IDs and the full audit digest against the named control.

| Arm | Control | Prompt / decode | Peak GiB | Swap B | CMA pages in/out | IDs | Strict SHA prefix |
|---|---|---:|---:|---:|---:|---:|---|
| Q12g | Q12o | 219.97 / 18.12 | 20.21 | 0 | 506640 / 506640 | 16/16 | `bda0fa3bb99a` |
| Q4c | Q8a | 265.20 / 18.12 | 19.62 | 0 | 506640 / 506640 | 16/16 | `953a7cde9f8a` |
| Q12c | Q8a | 229.63 / 19.06 | 19.12 | 0 | 506640 / 506640 | 16/16 | `953a7cde9f8a` |
| Q12d | Q8a | 261.08 / 18.00 | 19.51 | 0 | 506640 / 506640 | 16/16 | `953a7cde9f8a` |
| Q4d | Q8a | 237.38 / 17.70 | 19.06 | 0 | 506640 / 506640 | 16/16 | `953a7cde9f8a` |
| Q12h | Q12o | 262.61 / 17.90 | 19.61 | 0 | 506640 / 506640 | 16/16 | `bda0fa3bb99a` |
| M12g | M12a | 727.79 / 51.53 | 12.20 | 0 | 506640 / 506640 | 16/16 | `8c2898f449b9` |

These four-core repeats did not reproduce the historical outlier. They cannot rule out intermittent failures. All 38 completed model services and three component services recorded zero peak swap and returned all 506,640 reserved CMA pages. No 12-core scheduling default, assembly kernel, DSP reducer or W4A8 admission change was promoted.

## Checks

Both release builds used offline locked dependencies. Formatting, Clippy on the device server with warnings denied, 162 oxn unit tests, 26 model MoE tests, 13 Qwen4 MoE tests, the quiet team test, the NPU state identity test and both environment documentation checks passed. The repository provides `python3 -I tools/ci/scan_tree.py` in place of the absent shell wrapper. It reported zero findings.
