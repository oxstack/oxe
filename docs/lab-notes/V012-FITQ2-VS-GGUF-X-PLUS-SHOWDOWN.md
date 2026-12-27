# Snapdragon X Plus · Qwen4-35B-A3B · FITQ 2.0 and UD-Q4_K_S

Measured 27 December 2026 on an eight-core Snapdragon X Plus (`X1P-42-100`), 32 GiB RAM, Hexagon v73 HMX. Commit `5f303dbb358409ed2c1970acda3196235705f714`. Same locked release binary (`flash-npu-device`, Rust 1.100.1, Oryon CPU flags, LTO off, 8 codegen units) throughout.

All runs used one loopback server at a time, 8,192 context, 2,048 microbatch, strict device prefill (`OXE_NPU_STRICT=1`), temperature zero, thinking off and a single active request. Token arrays come from the same rendered chat prompts for both engines. The raw 4K prompt is the first 4,096 IDs of `57dc4979:crates/server/src/workspace_sam.rs`. Cold means zero reused prompt tokens (`cache_prompt=false` for cold passes; warm edit reuses all 985 prompt tokens). Startup and tokenization are excluded from server timings. Shard verification read weights into the OS cache; there was no global cache flush.

FITQ 2.0 (3 bpw BF16-calibrated checkpoint) validated its sidecar `lm_head.svd256.fqsv`. Native checkpoint selection set MTP depth five. The default CPU draft path used seven Oryon workers and prefill used eight. Adreno was unavailable in this feature set. Plain FITQ used depth zero on the same two-session backend with stage profiling. The GGUF `UD-Q4_K_S` server was explicitly set to native MTP-5.

**UD-Q4_K_S led all five speed medians (1.84–3.00× vs FITQ 1-PD; 1.87–4.15× vs FITQ 2-PD) and scored 4/5 on the five-item quality probe. FITQ 2.0 scored 3/5 and matched plain decoding on all 1,758 output IDs across the ten scored and timed cases.** The main two-session FITQ run used **15.90 GiB** peak process RSS (`256/256` resident experts/layer), compared with **19.31 GiB** for GGUF (`210/256` resident experts/layer). All six temporary servers stopped cleanly on SIGTERM with **0 B** cgroup swap and unchanged CMA page availability (`490,336` pages).

## Throughput

Whole prompt for 4K, generated tokens for the other rows. Rates are in tokens per second. Wall time includes HTTP handling, prefill and decode. A single observation is shown for each diagnostic control (`FITQ 1 PD`, `Plain FITQ 2 PD`). The three-pass medians include the first run.

| Server | Workload | Prompt / cached / out | Individual rates | Median rate | Median wall ms | Read MiB per request |
| --- | --- | --- | --- | --- | --- | --- |
| FITQ 2 PD | 4K prefill | 4096 / 0 / 16 | 67.54, 93.52, 98.78 | 93.52 | 44,970.5 | —, 160.65, 114.36 |
| FITQ 2 PD | Prose | 44 / 0 / 128 | 13.04, 15.39, 13.42 | 13.42 | 10,306.3 | —, 54.15, 63.32 |
| FITQ 2 PD | Rust | 53 / 0 / 192 | 15.15, 16.73, 16.49 | 16.49 | 12,563.6 | —, 11.77, 0.00 |
| FITQ 2 PD | Cold edit | 985 / 0 / 192 | 32.07, 43.38, 41.71 | 41.71 | 15,839.7 | —, 0.11, 0.00 |
| FITQ 2 PD | Warm edit | 985 / 985 / 192 | 27.20, 52.74, 27.52 | 27.52 | 6,985.0 | —, 0.00, 96.54 |
| FITQ 1 PD | 4K prefill | 4096 / 0 / 16 | 96.51 | 96.51 | 43,658.8 | 152.95 |
| FITQ 1 PD | Prose | 44 / 0 / 128 | 16.27 | 16.27 | 8,670.4 | 39.50 |
| FITQ 1 PD | Rust | 53 / 0 / 192 | 16.45 | 16.45 | 12,608.4 | 22.93 |
| FITQ 1 PD | Cold edit | 985 / 0 / 192 | 42.27 | 42.27 | 14,576.8 | 3.88 |
| FITQ 1 PD | Warm edit | 985 / 985 / 192 | 54.64 | 54.64 | 3,523.1 | 0.00 |
| UD-Q4_K_S | 4K prefill | 4096 / 0 / 16 | 247.37, 298.07, 289.46 | 289.46 | 14,594.0 | 15144.51, 12024.97, 10750.53 |
| UD-Q4_K_S | Prose | 44 / 0 / 128 | 36.70, 37.79, 36.84 | 36.84 | 4,473.7 | 2319.46, 1969.75, 1794.63 |
| UD-Q4_K_S | Rust | 53 / 0 / 192 | 36.96, 38.62, 39.89 | 38.62 | 5,600.1 | 1503.45, 1232.60, 1065.31 |
| UD-Q4_K_S | Cold edit | 985 / 0 / 192 | 73.06, 77.98, 78.78 | 77.98 | 6,656.2 | 6205.50, 5941.35, 5581.72 |
| UD-Q4_K_S | Warm edit | 985 / 985 / 192 | 115.86, 114.07, 85.01 | 114.07 | 1,693.9 | 57.59, 111.66, 109.88 |
| Plain FITQ 2 PD | 4K prefill | 4096 / 0 / 16 | 92.89 | 92.89 | 45,658.7 | 143.33 |
| Plain FITQ 2 PD | Prose | 44 / 0 / 128 | 14.16 | 14.16 | 10,006.5 | 10.32 |
| Plain FITQ 2 PD | Rust | 53 / 0 / 192 | 11.83 | 11.83 | 17,489.6 | 332.44 |
| Plain FITQ 2 PD | Cold edit | 985 / 0 / 192 | 9.79 | 9.79 | 32,494.7 | 1073.43 |
| Plain FITQ 2 PD | Warm edit | 985 / 985 / 192 | 12.85 | 12.85 | 14,946.1 | 0.00 |

Read MiB comes from the server process I/O counters over the whole request. A dash indicates no exact per-request sample for the initial cold pass.

Median server time to first token on the 4K input was **43.802 s** for FITQ 2 PD and **14.152 s** for UD-Q4_K_S. The warm edit reused all 985 prompt tokens on every pass. Each warm replay accepted all 187 SAM proposals. Pass two had zero major page faults at 52.74 tok/s, while pass three had 24,998 major faults and 96.54 MiB of reads at 27.52 tok/s.

## Draft accounting

Counters use successive `/status` snapshots for each request. FITQ combines WorkspaceSam, live SAM and ContextCopy in one SAM counter. Counts exclude correction and bonus tokens. Across the two native API tool requests (`/v1/responses` and `/v1/messages`), ToolSam accepted **30/44 (68.2%)** on FITQ and **32/49 (65.3%)** on GGUF.

| Server | Workload | MTP accepted / proposed | SAM accepted / proposed | ToolSam accepted / proposed |
| --- | --- | --- | --- | --- |
| FITQ 2 PD | 4K prefill | 30/30 (100.0%) | 3/6 (50.0%) | — |
| FITQ 2 PD | Prose | 126/249 (50.6%) | — | — |
| FITQ 2 PD | Rust | 180/339 (53.1%) | 6/57 (10.5%) | — |
| FITQ 2 PD | Cold edit | 21/39 (53.8%) | 525/543 (96.7%) | — |
| FITQ 2 PD | Warm edit | — | 561/561 (100.0%) | — |
| FITQ 2 PD | Five workloads | 357/657 (54.3%) | 1095/1167 (93.8%) | — |
| FITQ 2 PD | Responses | 20/20 (100.0%) | 9/39 (23.1%) | 15/22 (68.2%) |
| FITQ 2 PD | Messages | 20/20 (100.0%) | 9/39 (23.1%) | 15/22 (68.2%) |
| FITQ 1 PD | Five workloads | 119/219 (54.3%) | 365/389 (93.8%) | — |
| UD-Q4_K_S | 4K prefill | 13/13 (100.0%) | 17/20 (85.0%) | — |
| UD-Q4_K_S | Prose | 200/292 (68.5%) | — | — |
| UD-Q4_K_S | Rust | 285/424 (67.2%) | 10/35 (28.6%) | — |
| UD-Q4_K_S | Cold edit | 29/69 (42.0%) | 486/488 (99.6%) | — |
| UD-Q4_K_S | Warm edit | — | 549/549 (100.0%) | — |
| UD-Q4_K_S | Five workloads | 527/798 (66.0%) | 1062/1092 (97.3%) | — |
| UD-Q4_K_S | Responses | 16/18 (88.9%) | 8/13 (61.5%) | 17/27 (63.0%) |
| UD-Q4_K_S | Messages | 21/24 (87.5%) | 6/8 (75.0%) | 15/22 (68.2%) |

## Five-item quality probe

One point for each correct result, with all ten cases required for the Python interval-merge task. This is a small five-item deterministic probe and does not establish general model quality.

| Task | FITQ 2.0 3 bpw | UD-Q4_K_S | Check |
| --- | --- | --- | --- |
| Merge intervals | Fail (7/10) | Pass (10/10) | FITQ merged intervals separated by one, including `[1,4]` and `[5,6]`. |
| Seat order | Pass | Pass | Unique valid ordering among 120 permutations. |
| Kit proceeds | Pass | Pass | `666` dollars, `13` bolts left. |
| Latest event JSON | Fail | Fail | Both retained an inactive record. |
| Stock lookup (tool call) | Pass | Pass | Typed `lookup_stock` arguments matched on both `/v1/responses` and `/v1/messages`. |
| **Correct** | **3/5** | **4/5** | Final result |
| **Correct and format compliant** | **1/5** | **2/5** | All formatting instructions |

## Plain versus speculative strict parity (FITQ 2.0)

Every generated token ID and stop reason was compared against plain depth-0 FITQ 2.0. Raw token hashes use unsigned 32-bit little-endian token IDs.

| Workload | Generated IDs | Equal to plain | SHA-256 |
| --- | ---: | --- | --- |
| 4K prefill | 16 | True | `4e6652ffd336f50921f37e5da1de67296ec568be8dcea8699939bb6d8ac9fc54` |
| Prose | 128 | True | `53a4b2c16f7b056e79f934d505454e723924208b0ed1f75b64329c55435464d6` |
| Rust | 192 | True | `61aab054ffcf98e6c2ea1d52a256a4c50e31dd62b188eed2c299a52cafd6dfdd` |
| Cold edit | 192 | True | `374e6115264531ff22dcd551a3ff6ab4cf51882f828d4308ee75852e3e40f6c3` |
| Warm edit | 192 | True | `374e6115264531ff22dcd551a3ff6ab4cf51882f828d4308ee75852e3e40f6c3` |
| Merge intervals | 119 | True | `f912cec2b14ff2b1ac33d445f0d9015a9be8007438293d24ae5d9b5cf9fe0479` |
| Seat order (long) | 676 | True | `4bf08daed30df985f53f4c60d25bb35a08b516d342bf3804fba4a5250e960b17` |
| Kit proceeds (long) | 170 | True | `cef98602e000d9d30d12091634d45c0e93dda2f1831806ef7ddebf0189b16fa2` |
| Latest event JSON | 17 | True | `3b3f56c2add9e9c7db86b1cd64833802b9f9e864fbae0f3f0be219ab8b7b6af3` |
| Stock, fixed IDs | 56 | True | `45849450c244eab68dc6002180d7845009516cb17ae1b2dba4ee3c7698718f0a` |

All **720/720** output IDs on the five-workload speed suite matched plain FITQ across all three two-session speculative passes and the one-session check. Across the ten length-matched speed, quality and fixed-tool cases, **1,758/1,758** IDs matched.

## Resource accounting

Each server ran in a user cgroup v2 scope with `MemorySwapMax=0`, no `SIGKILL` escalation and unlimited shutdown grace (`MemoryMax=19 GiB` for FITQ, `24 GiB` for GGUF to leave its larger expert arena room for automatic admission).

| Server | Expert quota | RSS peak KiB (`wait4`) | Highest sampled `VmHWM` KiB | Cgroup peak B | Swap peak B | CMA pages before / low / after | SIGTERM exit |
| --- | --- | ---: | ---: | ---: | ---: | --- | ---: |
| FITQ 2 PD | 256/256 | 16,669,772 (15.90 GiB) | 16,670,760 | 7,657,738,240 | 0 | 490,336 / 490,336 / 490,336 | 0 |
| FITQ 1 PD | 256/256 | 17,741,348 (16.92 GiB) | 17,742,232 | 3,781,222,400 | 0 | 490,336 / 490,336 / 490,336 | 0 |
| UD-Q4_K_S | 210/256 | 20,245,232 (19.31 GiB) | 20,245,656 | 20,887,040,000 | 0 | 490,336 / 490,336 / 490,336 | 0 |
| Plain FITQ 2 PD | 256/256 | 16,398,232 (15.64 GiB) | 16,398,532 | 4,286,418,944 | 0 | 490,336 / 490,336 / 490,336 | 0 |

## Profile of the plain FITQ 4K request

Exclusive logged stage times across the two 2,048-token prefill chunks (total 44.094 s prompt):

| Stage | Chunk 1 ms | Chunk 2 ms | Total ms | Fraction of prompt |
| --- | ---: | ---: | ---: | ---: |
| GDN | 1,682 | 1,693 | 3,375 | 7.7% |
| QSA | 1,693 | 3,915 | 5,608 | 12.7% |
| BF16 | 5,966 | 6,109 | 12,075 | 27.4% |
| Packed | 7,001 | 7,068 | 14,069 | 31.9% |
| Experts | 3,036 | 3,227 | 6,263 | 14.2% |
| PLE | 114 | 84 | 198 | 0.4% |
| Head | 6 | 11 | 17 | 0.0% |

Packed (`31.9%`) and `BF16` (`27.4%`) projections account for **59.3%** (`26.144 s`) of the 4K prompt time.
